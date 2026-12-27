#!/usr/bin/env python
"""Cached teacher targets (Random Sampling KD, arXiv:2503.16870): the draws are unbiased and independent of row order,
the sparse loss equals full forward KL on an exact target and keeps its expected gradient on sampled ones, the collator
places each row's targets at its supervised positions, and the cache attaches only to the rows it was drawn for."""

import dataclasses
import json
import types
from collections.abc import Callable
from unittest import mock

import numpy as np
import pytest
import torch
from datasets import Dataset, arrow_dataset, load_from_disk
from torch.nn.functional import log_softmax, softmax

from halo.configs.distillation import (
    TEACHER_TARGET_DISTILL_LOSSES,
    TeacherDistillationConfig,
    TeacherDistillScriptArguments,
    TeacherTargetScoringArguments,
)
from halo.data.collators.teacher_targets import TeacherTargetsCollator
from halo.data.pipeline.coordinated_map import coordinated_map_and_filter
from halo.data.pipeline.map_cache_key import dataset_identity_key
from halo.entrypoints import teacher_target_scoring
from halo.entrypoints.distillation_teacher import build_text_distill_collator
from halo.entrypoints.teacher_target_scoring import (
    _generation_shards,
    _merge_split_stats,
    _reject_per_node_output,
    _score_rows,
    _score_shard,
)
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.trainers.distillation.divergences import (
    SAMPLED_TARGET_DIVERGENCES,
    forward_kl_loss,
    sampled_forward_kl_loss,
    sampled_soft_cross_entropy_loss,
    softened_log_probs,
)
from halo.trainers.distillation.teacher_distillation import DistributedTeacherDistillationTrainer
from halo.trainers.distillation.teacher_targets import (
    TEACHER_TARGETS_FORMAT,
    TEACHER_TARGETS_VERSION,
    TeacherTargets,
    TeacherTargetShardWriter,
    TokenRowDigests,
    attach_teacher_targets,
    draw_teacher_targets,
    load_teacher_targets,
    reject_unservable_by_teacher_targets,
    resolve_teacher_targets_vocab_width,
    row_draw_seed,
    teacher_target_settings,
    token_ids_digest,
    token_row_digest,
    verify_teacher_targets_temperature,
    write_teacher_targets_manifest,
)
from halo.trainers.reference_logps import token_digest
from tests.common.gloo import gloo_rank_results
from tests.common.preference_precompute import collate_token_sums, precompute_trainer
from tests.common.tiny_models import word_level_tokenizer

VOCAB = 7
TEMPERATURE = 2.0
SETTINGS = {"distill_temperature": 1.0, "max_length": 8, "logprob_precision": "torch.float32"}
# Token 2 opens the assistant span, token 1 closes it and also pads. The last row has no assistant turn.
SCORED_ROWS = Dataset.from_dict({"input_ids": [[4, 5, 2, 3, 1], [2, 1], [6, 4, 3, 2, 5, 1], [4, 6, 1]]})
DRAW = {"vocab_width": VOCAB, "temperature": TEMPERATURE, "num_samples": 50, "seed": 0, "device": torch.device("cpu")}


def _logits(rows: int, seed: int = 0) -> torch.Tensor:
    return torch.randn(rows, VOCAB, generator=torch.Generator().manual_seed(seed)) * 2


def _dense(ids: torch.Tensor, counts: torch.Tensor, lengths: torch.Tensor, num_samples: int) -> torch.Tensor:
    """``[P, VOCAB]`` probabilities ``count / N`` from the flat draws, spelled independently of the collator."""
    probs = torch.zeros(lengths.numel(), VOCAB, dtype=torch.float64)
    rows = torch.repeat_interleave(torch.arange(lengths.numel()), lengths)
    probs[rows, ids.long()] = counts.double() / num_samples
    return probs


def _assert_within_sampling_error(mean, expected, draws, probs=None):
    """Five standard errors of a mean of ``draws`` categorical samples: loose enough for any seed, tight enough
    to catch a biased draw."""
    probs = expected if probs is None else probs
    bound = 5 * (probs.double() * (1 - probs.double()) / draws).sqrt() + 1e-6
    assert ((mean.double() - expected.double()).abs() <= bound).all(), (mean - expected).abs().max()


def test_draws_are_sorted_unique_ids_whose_counts_sum_to_n_and_average_to_the_teacher():
    logits = _logits(3)
    total = torch.zeros(3, VOCAB, dtype=torch.float64)
    repeats = 4000
    generator = torch.Generator().manual_seed(0)
    for _ in range(repeats):
        ids, counts, lengths = draw_teacher_targets(softmax(logits / TEMPERATURE, -1), 50, generator)
        assert ids.dtype == torch.int32 and counts.dtype == torch.uint8
        for position in torch.split(ids, lengths.tolist()):
            assert torch.equal(position, position.unique(sorted=True))
        assert torch.equal(torch.segment_reduce(counts.float(), "sum", lengths=lengths), torch.full((3,), 50.0))
        total += _dense(ids, counts, lengths, 50)
    _assert_within_sampling_error(total / repeats, softmax(logits.double() / TEMPERATURE, -1), 50 * repeats)


def test_a_rows_draws_follow_its_tokens_not_its_place_and_the_seed_changes_them():
    row = [5, 1, 4, 1]
    digest = token_row_digest(row)
    assert digest == token_row_digest(np.asarray(row, dtype=np.int32))
    assert row_draw_seed(0, digest) != row_draw_seed(1, digest)
    assert row_draw_seed(0, digest) != row_draw_seed(0, token_row_digest(row[::-1]))
    assert row_draw_seed(0, digest) == 2242051816087895574, "a published cache's draws must reproduce"
    logits = _logits(4)

    def draw(seed):
        generator = torch.Generator().manual_seed(row_draw_seed(seed, digest))
        return draw_teacher_targets(softmax(logits, -1), 50, generator)

    assert all(torch.equal(a, b) for a, b in zip(draw(0), draw(0), strict=True))
    assert not torch.equal(draw(0)[0], draw(1)[0]) or not torch.equal(draw(0)[1], draw(1)[1])


def test_counts_past_uint8_are_refused():
    with pytest.raises(ValueError, match="uint8"):
        draw_teacher_targets(softmax(_logits(1), -1), 256, torch.Generator())


def test_the_sparse_loss_on_an_exact_target_is_full_forward_kl_and_soft_ce_differs_by_its_entropy():
    student = _logits(5, seed=1).requires_grad_()
    teacher = _logits(5, seed=2)
    ids = torch.arange(VOCAB).expand(5, VOCAB)
    probs = softmax(teacher / TEMPERATURE, -1)
    sparse = sampled_forward_kl_loss(student, ids, probs, TEMPERATURE)
    full = forward_kl_loss(student, teacher, TEMPERATURE).sum(-1)
    torch.testing.assert_close(sparse, full)
    soft = sampled_soft_cross_entropy_loss(student, ids, probs, TEMPERATURE)
    entropy = -(probs * probs.log()).sum(-1) * TEMPERATURE**2
    torch.testing.assert_close(soft - entropy, sparse)
    (grad_kl,) = torch.autograd.grad(sparse.sum(), student)
    (grad_ce,) = torch.autograd.grad(soft.sum(), student)
    torch.testing.assert_close(grad_kl, grad_ce)


def test_the_expected_gradient_over_draws_is_full_kds_while_top_k_targets_miss_it():
    student = _logits(4, seed=3).requires_grad_()
    teacher = _logits(4, seed=4)
    (full,) = torch.autograd.grad(forward_kl_loss(student, teacher, 1.0).sum(), student)
    mean = torch.zeros_like(full)
    generator, repeats = torch.Generator().manual_seed(1), 3000
    for _ in range(repeats):
        ids, counts, lengths = draw_teacher_targets(softmax(teacher, -1), 8, generator)
        dense = _dense(ids, counts, lengths, 8).float()
        loss = sampled_forward_kl_loss(student, torch.arange(VOCAB).expand(4, VOCAB), dense, 1.0)
        mean += torch.autograd.grad(loss.sum(), student)[0] / repeats
    # The gradient is p_student - t, so its mean misses full KD's by t's own sampling error.
    _assert_within_sampling_error(mean, full, 8 * repeats, probs=softmax(teacher, -1))
    top = softmax(teacher, -1).topk(2, -1)
    truncated = sampled_forward_kl_loss(student, top.indices, top.values / top.values.sum(-1, keepdim=True), 1.0)
    (biased,) = torch.autograd.grad(truncated.sum(), student)
    assert (biased - full).abs().max() > 0.05


def _collate(labels, rows, attention_mask=None):
    def inner(examples):
        batch = {"input_ids": torch.tensor([row["input_ids"] for row in examples]), "labels": labels[: len(examples)]}
        if attention_mask is not None:
            batch["attention_mask"] = attention_mask[: len(examples)]
        return batch

    return TeacherTargetsCollator(inner)(rows)


def test_the_collator_places_each_rows_targets_at_its_supervised_shifted_labels():
    labels = torch.tensor(
        [[LABEL_IGNORE_INDEX, LABEL_IGNORE_INDEX, 3, 4], [LABEL_IGNORE_INDEX, 6, LABEL_IGNORE_INDEX, 0]]
    )
    rows = [
        {
            "input_ids": [1, 2, 3, 4],
            "teacher_target_ids": [[3], [1, 4]],
            "teacher_target_counts": [[5], [2, 3]],
            "teacher_target_positions": [1, 2],
        },
        {
            "input_ids": [5, 6, 7, 0],
            "teacher_target_ids": [[6, 2], []],
            "teacher_target_counts": [[1, 4], []],
            "teacher_target_positions": [0, 2],
        },
    ]
    batch = _collate(labels, rows)
    assert batch["teacher_target_ids"].shape == (2, 3, 2) and batch["teacher_target_counts"].dtype == torch.uint8
    assert batch["teacher_target_ids"][0].tolist() == [[0, 0], [3, 0], [1, 4]]
    assert batch["teacher_target_counts"][0].tolist() == [[0, 0], [5, 0], [2, 3]]
    assert batch["teacher_target_ids"][1].tolist() == [[6, 2], [0, 0], [0, 0]]
    assert "teacher_target_positions" not in batch
    rows[1]["teacher_target_ids"].append([1])
    rows[1]["teacher_target_counts"].append([5])
    rows[1]["teacher_target_positions"].append(1)
    with pytest.raises(ValueError, match="supervises 2 positions after collation, other than the 3"):
        _collate(labels, rows)


def test_targets_drawn_at_other_positions_of_the_same_count_are_refused():
    """A changed assistant marker can move the supervised span and keep its length: the user turn [1, 2] scored, the
    assistant turn [4, 5] trained."""
    labels = torch.tensor([[LABEL_IGNORE_INDEX] * 4 + [4, 5, 6]])
    row = {
        "input_ids": [0, 1, 2, 3, 4, 5, 6],
        "teacher_target_ids": [[1], [2], [3]],
        "teacher_target_counts": [[4], [4], [4]],
        "teacher_target_positions": [0, 1, 2],
    }
    with pytest.raises(ValueError, match="other than the 3 its cached teacher targets were drawn at"):
        _collate(labels, [row])
    row["teacher_target_positions"] = [3, 4, 5]
    assert _collate(labels, [row])["teacher_target_ids"][0, 3:, 0].tolist() == [1, 2, 3]


def test_a_left_padded_row_matches_the_positions_of_its_unpadded_self():
    labels = torch.tensor([[LABEL_IGNORE_INDEX, LABEL_IGNORE_INDEX, LABEL_IGNORE_INDEX, 7]])
    row = {
        "input_ids": [0, 0, 6, 7],
        "teacher_target_ids": [[7]],
        "teacher_target_counts": [[2]],
        "teacher_target_positions": [0],
    }
    batch = _collate(labels, [row], attention_mask=torch.tensor([[0, 0, 1, 1]]))
    assert batch["teacher_target_ids"][0, 2, 0] == 7


class _StubTeacher(torch.nn.Module):
    """Logits that depend on the current token alone: ``table[input_ids]``."""

    def __init__(self, table: torch.Tensor):
        super().__init__()
        self.table = table

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        return types.SimpleNamespace(logits=self.table[input_ids])


@pytest.fixture
def live_collator():
    tokenizer = word_level_tokenizer(["assistant", "a", "b", "c", "d"])
    args = types.SimpleNamespace(train_on_completions_only=True, assistant_message_template="assistant")
    return build_text_distill_collator(args, tokenizer, None, None)


def _scored_cache(
    directory, world: int, teacher, collator, vocab_width=VOCAB, *, num_samples=DRAW["num_samples"]
) -> TeacherTargets:
    shards = _generation_shards(["train"], world)["train"]
    for rank in range(world):
        _score_shard(
            teacher,
            SCORED_ROWS,
            collator,
            path=str(directory / shards[rank]),
            rank=rank,
            world=world,
            **{**DRAW, "vocab_width": vocab_width, "num_samples": num_samples},
        )
    entry = {
        "num_rows": len(SCORED_ROWS),
        "token_digests": {"input_ids": token_digest(SCORED_ROWS, "input_ids")},
        "settings": SETTINGS,
        "shards": shards,
    }
    manifest = {
        "format": TEACHER_TARGETS_FORMAT,
        "version": TEACHER_TARGETS_VERSION,
        "num_samples": num_samples,
        "splits": {"train": entry},
    }
    return TeacherTargets(str(directory), manifest)


@pytest.mark.parametrize("vocab_width", [None, VOCAB], ids=["full", "trimmed"])
def test_scored_rows_round_trip_through_shards_attach_and_a_padded_batch(tmp_path, live_collator, vocab_width):
    """A peaked teacher draws its argmax N times, so each target's mode must be the live argmax at the position the
    live collator supervises."""
    table = torch.full((VOCAB, VOCAB), -30.0)
    table[torch.arange(VOCAB), (torch.arange(VOCAB) * 3 + 1) % VOCAB] = 30.0
    teacher_logits = table if vocab_width is None else torch.cat([table, torch.full((VOCAB, 1), 100.0)], dim=-1)
    cache = _scored_cache(tmp_path, 2, _StubTeacher(teacher_logits), live_collator, vocab_width)
    attached = attach_teacher_targets(SCORED_ROWS, "train", cache, SETTINGS, TokenRowDigests())
    assert attached["teacher_target_positions"] == [[1, 2, 3], [0], [2, 3, 4], []]
    batch = TeacherTargetsCollator(live_collator)(list(attached))
    live = live_collator(list(SCORED_ROWS))
    supervised = live["labels"][:, 1:] != LABEL_IGNORE_INDEX
    live_argmax = table[live["input_ids"][:, :-1]].argmax(-1)
    assert supervised.sum() == 7
    assert torch.equal(batch["teacher_target_ids"][..., 0][supervised], live_argmax[supervised])
    assert (batch["teacher_target_counts"][..., 0][supervised] == DRAW["num_samples"]).all()
    assert not batch["teacher_target_counts"][~supervised].any()


class _RowsWriter:
    def __init__(self):
        self.rows = []

    def add_row(self, ids, counts, lengths, positions):
        self.rows.append((ids, counts, lengths, positions))


def test_scored_draws_average_to_the_teacher_softened_at_distill_temperature(live_collator):
    table = torch.randn(VOCAB, VOCAB, generator=torch.Generator().manual_seed(3)) * 2
    teacher = _StubTeacher(table)
    seeds = 300
    total = None
    for seed in range(seeds):
        writer = _RowsWriter()
        with torch.no_grad():
            _score_rows(teacher, SCORED_ROWS, live_collator, writer, **{**DRAW, "seed": seed})
        dense = torch.cat(
            [_dense(ids, counts, lengths, DRAW["num_samples"]) for ids, counts, lengths, _ in writer.rows]
        )
        total = dense if total is None else total + dense
    expected = torch.cat(
        [
            softened_log_probs(table[torch.tensor(row["input_ids"][:-1])][positions], TEMPERATURE).exp()
            for row, (*_, positions) in zip(SCORED_ROWS, writer.rows, strict=True)
        ]
    )
    assert expected.size(0) == 7
    _assert_within_sampling_error(total / seeds, expected, DRAW["num_samples"] * seeds)


def test_one_two_and_three_ranks_write_the_same_rows_at_any_chunk_size(tmp_path, live_collator, monkeypatch):
    """One chunk per row at the default size; chunks of 2 split every supervised row, and on CPU one generator
    drawing through the chunks gives the rows a single chunk gives."""
    teacher = _StubTeacher(torch.randn(VOCAB, VOCAB, generator=torch.Generator().manual_seed(4)))
    whole = _scored_cache(tmp_path / "whole", 1, teacher, live_collator).split_rows("train").to_dict()

    def draw_chunk(probs, num_samples, generator):
        assert probs.size(0) <= 2
        return draw_teacher_targets(probs, num_samples, generator)

    monkeypatch.setattr(teacher_target_scoring, "logit_chunk_rows", lambda _: 2)
    monkeypatch.setattr(teacher_target_scoring, "draw_teacher_targets", draw_chunk)
    rows = {
        world: _scored_cache(tmp_path / str(world), world, teacher, live_collator).split_rows("train").to_dict()
        for world in (1, 2, 3)
    }
    assert rows[1] == whole
    assert rows[1] == rows[2]
    assert rows[1] == rows[3]


def test_overwriting_a_cache_keeps_an_open_readers_shards(tmp_path, live_collator):
    teacher = _StubTeacher(_logits(VOCAB))
    old = _scored_cache(tmp_path, 2, teacher, live_collator, num_samples=5)
    write_teacher_targets_manifest(str(tmp_path), old.manifest)
    reader = load_teacher_targets(str(tmp_path))

    replacement = _scored_cache(tmp_path, 2, teacher, live_collator, num_samples=20)
    with pytest.raises(TypeError):
        write_teacher_targets_manifest(str(tmp_path), {**replacement.manifest, "unserializable": object()})
    assert load_teacher_targets(str(tmp_path)).manifest == reader.manifest
    write_teacher_targets_manifest(str(tmp_path), replacement.manifest)

    for cache, expected in ((reader, 5), (load_teacher_targets(str(tmp_path)), 20)):
        counts = cache.split_rows("train")["teacher_target_counts"]
        assert cache.num_samples == expected
        assert [sum(position) for row in counts for position in row] == [expected] * 7


@pytest.mark.parametrize(
    ("lengths", "positions"),
    [([1, 1], [0]), ([2], [0, 1])],
    ids=["more_targets_than_positions", "fewer_targets_than_positions"],
)
def test_a_row_whose_targets_and_positions_differ_in_count_is_refused(tmp_path, lengths, positions):
    match = f"targets for {len(lengths)} positions and {len(positions)} supervised positions"
    with TeacherTargetShardWriter(str(tmp_path / "s.arrow")) as writer, pytest.raises(ValueError, match=match):
        writer.add_row(
            torch.tensor([1, 2], dtype=torch.int32),
            torch.tensor([3, 4], dtype=torch.uint8),
            torch.tensor(lengths),
            torch.tensor(positions),
        )


def test_a_failed_write_leaves_no_file_behind(tmp_path):
    with pytest.raises(RuntimeError, match="scoring failed"), TeacherTargetShardWriter(str(tmp_path / "s.arrow")) as w:
        w.add_row(
            torch.tensor([1], dtype=torch.int32),
            torch.tensor([5], dtype=torch.uint8),
            torch.tensor([1]),
            torch.tensor([0]),
        )
        raise RuntimeError("scoring failed")
    with pytest.raises(TypeError):
        write_teacher_targets_manifest(str(tmp_path), {"unserializable": object()})
    assert list(tmp_path.iterdir()) == []


def test_node_local_output_across_nodes_is_refused_before_scoring(monkeypatch):
    monkeypatch.setattr(teacher_target_scoring, "get_num_nodes", lambda: 2)
    monkeypatch.setattr(teacher_target_scoring, "is_output_shared_filesystem", lambda: True)
    _reject_per_node_output("/cache")
    monkeypatch.setattr(teacher_target_scoring, "is_output_shared_filesystem", lambda: False)
    with pytest.raises(ValueError, match="DIST_OUTPUT_SHARED_FILESYSTEM=0"):
        _reject_per_node_output("/cache")
    monkeypatch.setattr(teacher_target_scoring, "get_num_nodes", lambda: 1)
    _reject_per_node_output("/cache")


def _args(**overrides):
    defaults = {f.name: f.default for f in dataclasses.fields(TeacherDistillationConfig)}
    return types.SimpleNamespace(**{**defaults, "bf16": False, "fp16": False, **overrides})


def test_the_split_settings_read_the_training_config(tmp_path):
    config = TeacherDistillationConfig(output_dir=str(tmp_path), distill_temperature=2.0, max_length=64)
    assert teacher_target_settings(config) == {
        "distill_temperature": 2.0,
        "max_length": 64,
        "logprob_precision": "torch.float32",
    }
    assert teacher_target_settings(_args(bf16=True))["logprob_precision"] == "torch.bfloat16"


def _cache(tmp_path, dataset: Dataset, settings: dict, *, rows=None, temperature=1.0, max_id=VOCAB - 1, tokens=None):
    """Write a two-shard cache for ``dataset`` the way the producer does: one row of targets per dataset row."""
    split = tmp_path / "train"
    split.mkdir(parents=True, exist_ok=True)
    count = len(dataset) if rows is None else rows
    shards = []
    for shard, (start, stop) in enumerate(((0, count // 2), (count // 2, count))):
        name = f"train/shard-{shard:05d}-of-00002.arrow"
        with TeacherTargetShardWriter(str(tmp_path / name)) as writer:
            for row in range(start, stop):
                writer.add_row(
                    torch.tensor([row % VOCAB], dtype=torch.int32),
                    torch.tensor([7], dtype=torch.uint8),
                    torch.tensor([1]),
                    torch.tensor([0]),
                )
        shards.append(name)
    entry = {
        "num_rows": len(dataset),
        "token_digests": {"input_ids": token_digest(dataset, "input_ids")},
        "settings": settings,
        "shards": shards,
    }
    write_teacher_targets_manifest(
        str(tmp_path),
        {
            "format": TEACHER_TARGETS_FORMAT,
            "version": TEACHER_TARGETS_VERSION,
            "num_samples": 7,
            "temperature": temperature,
            "teacher": {"model": "stub", "vocab_size": VOCAB, "token_ids_sha256": token_ids_digest(tokens)},
            "vocab_width": None,
            "max_target_id": max_id,
            "splits": {"train": entry},
        },
    )
    return TeacherTargets(str(tmp_path), json.loads((tmp_path / "teacher_targets.json").read_text()))


class _Tokenizer:
    def __init__(self, vocab):
        self.vocab = vocab

    def get_vocab(self):
        return dict(self.vocab)

    def __len__(self):
        return len(self.vocab)


TOKENS = _Tokenizer({f"t{i}": i for i in range(VOCAB)})


def _rows(n=5):
    return Dataset.from_dict({"input_ids": [[i, i + 1] for i in range(n)], "attention_mask": [[1, 1]] * n})


def test_the_cache_attaches_by_row_order_to_the_rows_it_was_drawn_for(tmp_path):
    dataset = _rows()
    attached = attach_teacher_targets(
        dataset, "train", _cache(tmp_path, dataset, SETTINGS, tokens=TOKENS), SETTINGS, TokenRowDigests()
    )
    assert attached["input_ids"] == dataset["input_ids"]
    assert attached["teacher_target_ids"] == [[[row % VOCAB]] for row in range(5)]
    assert attached["teacher_target_counts"] == [[[7]]] * 5
    assert attached["teacher_target_positions"] == [[0]] * 5


def test_filtered_rows_attach_in_order_without_copying_the_cache(tmp_path, monkeypatch):
    """A filter leaves an indices mapping, and concatenating an indexed dataset would flatten the cache too."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "datasets"))
    dataset = _rows(7).filter(lambda row: row["input_ids"][0] % 3 != 0)
    attached = attach_teacher_targets(
        dataset, "train", _cache(tmp_path, dataset, SETTINGS, tokens=TOKENS), SETTINGS, TokenRowDigests()
    )
    assert attached["input_ids"] == dataset["input_ids"]
    assert attached["teacher_target_ids"] == [[[row % VOCAB]] for row in range(len(dataset))]
    assert sorted(path.name for path in (tmp_path / "train").iterdir()) == [
        "shard-00000-of-00002.arrow",
        "shard-00001-of-00002.arrow",
    ]


def _token_row(row: dict) -> dict:
    """Rows 2k and 2k + 1 hold the same tokens and differ in ``twin``; every tenth row is a rejection row."""
    if row["i"] % 10 == 9:
        return {"input_ids": [0], "attention_mask": [0], "twin": 0}
    ids = [row["i"] // 2 % VOCAB, 1, 2]
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "twin": row["i"] % 2}


def _token_rows(source: str, num_proc: int) -> Dataset:
    """COLLECTIVE: the rows as the training script maps them, an indices mapping over the map's files."""
    rows = coordinated_map_and_filter(load_from_disk(source), _token_row, num_proc=num_proc, remove_columns=["i"])
    assert rows._indices is not None, "control: rows without an indices mapping are never flattened"
    return rows


def _attach_targets(rows: Dataset, directory: str, _resumes: bool) -> Dataset:
    return attach_teacher_targets(rows, "train", load_teacher_targets(directory), SETTINGS, TokenRowDigests())


def _target_columns(rows: Dataset) -> dict:
    return {
        "teacher_target_ids": [[[row % VOCAB]] for row in range(len(rows))],
        "teacher_target_counts": [[[7]]] * len(rows),
        "teacher_target_positions": [[0]] * len(rows),
    }


def _attach_dpo_references(rows: Dataset, directory: str, resumes: bool) -> Dataset:
    """Swept on the first launch and saved, restored from that save on a resume."""
    context = {"resume_checkpoint": directory, "policy_from_checkpoint": True} if resumes else {}
    trainer = precompute_trainer("dpo", **context)
    trainer._signature_columns = ["input_ids"]
    attached = trainer._precompute_ref_logps(rows, "train", 2)
    trainer._persist_trainer_sidecars(directory)
    return attached


def _reference_columns(rows: Dataset) -> dict:
    token_sums = collate_token_sums(list(rows))
    return {"ref_chosen_logps": (-token_sums).tolist(), "ref_rejected_logps": (-(100 + token_sums)).tolist()}


def _attach_on_a_shared_cache(
    _rank: int, attach: Callable[[Dataset, str, bool], Dataset], directory: str, source: str
) -> list[dict]:
    """Attach twice, as a launch and its resume at another worker count would; returns what this rank saw and wrote."""
    launches = []
    for num_proc, resumes in ((4, False), (2, True)):
        rows = _token_rows(source, num_proc)
        with mock.patch.object(arrow_dataset, "ArrowWriter", wraps=arrow_dataset.ArrowWriter) as writer:
            attached = attach(rows, directory, resumes)
        launches.append(
            {"fingerprint": rows._fingerprint, "files_written": writer.call_count, "rows": attached.to_dict()}
        )
    return launches


@pytest.mark.parametrize(
    ("attach", "attached_columns"),
    [(_attach_targets, _target_columns), (_attach_dpo_references, _reference_columns)],
    ids=["teacher_targets", "dpo_references"],
)
def test_the_load_rank_alone_writes_the_flattened_rows(tmp_path, attach, attached_columns):
    """The fingerprint ``datasets`` names a flattened file by differs between the rank that ran the map and those that
    loaded it, so under that name every other rank writes the whole split again."""
    source = str(tmp_path / "source")
    Dataset.from_dict({"i": list(range(40))}).save_to_disk(source)
    expected = Dataset.from_list([_token_row({"i": i}) for i in range(40) if i % 10 != 9])
    _cache(tmp_path, expected, SETTINGS, tokens=TOKENS)
    datasets_cache = tmp_path / "datasets"
    env = {"HF_DATASETS_CACHE": str(datasets_cache)}
    results = gloo_rank_results(_attach_on_a_shared_cache, 3, attach, str(tmp_path), source, env=env)
    first, second = zip(*results, strict=True)
    assert len({launch["fingerprint"] for launch in first}) > 1, "control: the ranks must hold other fingerprints"
    assert [launch["files_written"] for launch in first] == [1, 0, 0]
    assert [launch["files_written"] for launch in second] == [0, 0, 0]
    assert len(list(datasets_cache.glob("flattened-*"))) == 1
    assert all(launch["rows"] == expected.to_dict() | attached_columns(expected) for launch in first + second)


@pytest.mark.parametrize(
    "select",
    [
        lambda rows, twin: rows.filter(lambda row: row["twin"] == twin),
        lambda rows, twin: rows.select([row for row, value in enumerate(rows["twin"]) if value == twin]),
    ],
    ids=["filter", "select"],
)
def test_equal_length_selections_of_one_split_never_share_a_flattened_file(tmp_path, monkeypatch, select):
    """Both selections hold the same tokens under the same cache key, so only the content of ``twin`` tells them
    apart, and a shared file would hand the second the first one's rows."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "datasets"))
    source = str(tmp_path / "source")
    Dataset.from_dict({"i": [i for i in range(40) if i % 10 < 8]}).save_to_disk(source)
    rows = _token_rows(source, 4)
    selections = [select(rows, twin) for twin in (0, 1)]
    assert len({dataset_identity_key(selection) for selection in selections}) == 1, "control: one cache key"
    assert selections[0]["input_ids"] == selections[1]["input_ids"], "control: the same tokens"
    for twin, selection in enumerate(selections):
        cache = _cache(tmp_path / f"targets{twin}", selection, SETTINGS, tokens=TOKENS)
        assert attach_teacher_targets(selection, "train", cache, SETTINGS, TokenRowDigests())["twin"] == [twin] * 16
    assert len(list((tmp_path / "datasets").glob("flattened-*"))) == 2


@pytest.mark.parametrize("difference", ["tokens", "a column's name"])
def test_rows_that_differ_only_in_one_part_of_the_file_name_never_share_a_flattened_file(
    tmp_path, monkeypatch, difference
):
    """A shared file would hand the second rows the first one's tokens or column."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "datasets"))
    source = Dataset.from_dict(
        {"input_ids": [[i % VOCAB, 1, 2] for i in range(20)], "attention_mask": [[1, 1, 1]] * 20, "kind": [0] * 20}
    )
    first = source.select(range(0, 20, 2))
    second = source.select(range(1, 20, 2)) if difference == "tokens" else first.rename_column("kind", "sort")
    for name, rows in (("first", first), ("second", second)):
        assert rows._indices is not None, "control: rows without an indices mapping are never flattened"
        attached = attach_teacher_targets(
            rows, "train", _cache(tmp_path / name, rows, SETTINGS, tokens=TOKENS), SETTINGS, TokenRowDigests()
        )
        assert attached.select_columns(rows.column_names).to_dict() == rows.to_dict()
    assert len(list((tmp_path / "datasets").glob("flattened-*"))) == 2


@pytest.mark.parametrize(
    ("rows", "settings", "match"),
    [
        (_rows(4), SETTINGS, "saved for 5 rows and this dataset has 4"),
        (Dataset.from_dict({"input_ids": [[i, i + 2] for i in range(5)]}), SETTINGS, r"\['input_ids'\] differ"),
        (_rows(), {**SETTINGS, "max_length": 16}, "computed under"),
    ],
    ids=["rows", "tokens", "settings"],
)
def test_the_cache_refuses_other_rows_or_settings(tmp_path, rows, settings, match):
    cache = _cache(tmp_path, _rows(), SETTINGS, tokens=TOKENS)
    with pytest.raises(ValueError, match=match):
        attach_teacher_targets(rows, "train", cache, settings, TokenRowDigests())
    with pytest.raises(ValueError, match="holds no 'test' split"):
        attach_teacher_targets(_rows(), "test", cache, SETTINGS, TokenRowDigests())


@pytest.mark.parametrize(
    ("teacher_rows", "saved_width", "student_rows", "expected_width", "error"),
    [
        (8, None, 8, None, None),
        (8, 7, 7, 7, None),
        (7, None, 8, 7, None),
        (7, 7, 7, None, None),
        (8, 7, 8, None, "sampled over 7 logits, but this student compares 8"),
        (8, None, 7, None, "sampled over 8 logits, but this student compares 7"),
    ],
)
def test_cached_draws_require_the_same_effective_vocab_width(
    teacher_rows, saved_width, student_rows, expected_width, error
):
    cache = TeacherTargets(
        "cache",
        {
            "teacher": {"vocab_size": teacher_rows, "token_ids_sha256": token_ids_digest(TOKENS)},
            "vocab_width": saved_width,
            "max_target_id": 6,
        },
    )
    config = types.SimpleNamespace(get_text_config=lambda: types.SimpleNamespace(vocab_size=student_rows))
    if error is not None:
        with pytest.raises(ValueError, match=error):
            resolve_teacher_targets_vocab_width(cache, config, TOKENS)
    else:
        assert resolve_teacher_targets_vocab_width(cache, config, TOKENS) == expected_width


def test_another_temperature_another_vocabulary_and_out_of_range_ids_are_refused(tmp_path):
    cache = _cache(tmp_path, _rows(), SETTINGS, temperature=2.0, max_id=VOCAB, tokens=TOKENS)
    with pytest.raises(ValueError, match="cannot be re-tempered"):
        verify_teacher_targets_temperature(cache, 1.0)
    config = types.SimpleNamespace(get_text_config=lambda: types.SimpleNamespace(vocab_size=VOCAB))
    with pytest.raises(ValueError, match="outside the student's 7 compared logit rows"):
        resolve_teacher_targets_vocab_width(cache, config, TOKENS)
    swapped = _Tokenizer({**TOKENS.vocab, "t1": 2, "t2": 1})
    with pytest.raises(ValueError, match="maps tokens to other ids"):
        resolve_teacher_targets_vocab_width(cache, config, swapped)


@pytest.mark.parametrize(
    "overrides",
    [
        {"distill_loss": "reverse_kl"},
        {"distill_topk": 3},
        {"apply_hard_labels": True},
        {"use_chunked_distillation_loss": True},
    ],
)
def test_configs_a_sampled_cache_cannot_serve_are_refused(overrides):
    reject_unservable_by_teacher_targets(_args(distill_loss="soft_cross_entropy"))
    with pytest.raises(ValueError, match="cannot train from teacher_targets"):
        reject_unservable_by_teacher_targets(_args(**overrides))


def test_the_sampled_losses_are_exactly_the_cacheable_ones():
    assert set(SAMPLED_TARGET_DIVERGENCES) == TEACHER_TARGET_DISTILL_LOSSES


def test_script_args_take_exactly_one_teacher_source():
    with pytest.raises(ValueError, match="exactly one of teacher_model"):
        TeacherDistillScriptArguments()
    with pytest.raises(ValueError, match="exactly one of teacher_model"):
        TeacherDistillScriptArguments(teacher_model="t", teacher_targets="c")
    with pytest.raises(ValueError, match="teacher_model_revision"):
        TeacherDistillScriptArguments(teacher_targets="c", teacher_model_revision="abc")
    assert TeacherDistillScriptArguments(teacher_targets="c").teacher_targets == "c"


def test_draw_counts_and_seeds_are_bounded():
    with pytest.raises(ValueError, match="teacher_target_samples"):
        TeacherTargetScoringArguments(teacher_target_samples=256)
    with pytest.raises(ValueError, match="teacher_target_seed"):
        TeacherTargetScoringArguments(teacher_target_seed=2**63)


def test_the_trainer_scores_the_cached_target_as_the_alpha_mix_of_pooled_token_means():
    torch.manual_seed(0)
    table = torch.randn(VOCAB, VOCAB)
    input_ids = torch.tensor([[1, 4, 2, 6], [5, 5, 3, 0]])
    labels = torch.tensor(
        [[LABEL_IGNORE_INDEX, LABEL_IGNORE_INDEX, 2, 6], [LABEL_IGNORE_INDEX, 5, 3, LABEL_IGNORE_INDEX]]
    )
    ids = torch.zeros(2, 3, 2, dtype=torch.long)
    counts = torch.zeros(2, 3, 2, dtype=torch.uint8)
    ids[0, 1], counts[0, 1] = torch.tensor([2, 3]), torch.tensor([3, 1])
    ids[0, 2], counts[0, 2] = torch.tensor([6, 0]), torch.tensor([4, 0])
    ids[1, 0], counts[1, 0] = torch.tensor([5, 1]), torch.tensor([2, 2])
    ids[1, 1], counts[1, 1] = torch.tensor([3, 0]), torch.tensor([4, 0])
    trainer = object.__new__(DistributedTeacherDistillationTrainer)
    trainer.model = types.SimpleNamespace(training=True)
    model = lambda input_ids, attention_mask=None, use_cache=None: types.SimpleNamespace(logits=table[input_ids])  # noqa: E731
    trainer.args = types.SimpleNamespace(
        distill_alpha=0.3,
        distill_temperature=TEMPERATURE,
        apply_hard_labels=False,
        use_chunked_distillation_loss=False,
    )
    trainer._aligned_groups = False
    trainer._teacher_targets = types.SimpleNamespace(num_samples=4)
    trainer.distillation_loss_fn = SAMPLED_TARGET_DIVERGENCES["kl_divergence"]
    trainer._vocab_width = None
    trainer._peft_has_been_casted_to_bf16 = False
    trainer.accelerator = types.SimpleNamespace(device=torch.device("cpu"))
    trainer._warned_empty_labels = True
    trainer.eval_split_rows = lambda rows: rows
    trainer.store_batch_metrics = lambda *a, **k: None
    inputs = {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
        "labels": labels,
        "teacher_target_ids": ids,
        "teacher_target_counts": counts,
    }
    loss = trainer.compute_loss(model, inputs)

    student = table[input_ids][:, :-1].double()
    target = labels[:, 1:]
    kept = target != LABEL_IGNORE_INDEX
    logp = log_softmax(student / TEMPERATURE, -1)
    probs = torch.zeros_like(logp).scatter_add(-1, ids, counts.double() / 4)
    per_token = (torch.xlogy(probs, probs) - probs * logp).sum(-1) * TEMPERATURE**2
    clm = torch.nn.functional.cross_entropy(student[kept], target[kept])
    torch.testing.assert_close(loss.double(), 0.3 * per_token[kept].mean() + 0.7 * clm, rtol=1e-5, atol=1e-6)


def test_the_trainer_builds_no_teacher_and_needs_one_source(tmp_path):
    with pytest.raises(ValueError, match="exactly one of teacher_model"):
        DistributedTeacherDistillationTrainer(
            student_model=object(), teacher_model=None, args=_args(), processing_class=TOKENS
        )
    cache = _cache(tmp_path, _rows(), SETTINGS, tokens=TOKENS)
    with pytest.raises(ValueError, match="exactly one of teacher_model"):
        DistributedTeacherDistillationTrainer(
            student_model=object(),
            teacher_model=torch.nn.Linear(2, 2),
            teacher_targets=cache,
            args=_args(),
            processing_class=TOKENS,
        )


def test_the_trainer_attaches_train_and_test_and_refuses_what_the_cache_cannot_serve(tmp_path):
    dataset = _rows()
    cache = _cache(tmp_path, dataset, SETTINGS, tokens=TOKENS)
    args = _args(max_length=8)
    train, evaluation = DistributedTeacherDistillationTrainer._attach_teacher_targets(cache, args, dataset, None, None)
    assert evaluation is None and train["teacher_target_counts"] == [[[7]]] * 5
    with pytest.raises(ValueError, match="holds no 'test' split"):
        DistributedTeacherDistillationTrainer._attach_teacher_targets(cache, args, dataset, dataset, None)
    with pytest.raises(ValueError, match="one map-style train Dataset by row order, got IterableDataset"):
        DistributedTeacherDistillationTrainer._attach_teacher_targets(
            cache, args, dataset.to_iterable_dataset(), None, None
        )
    with pytest.raises(ValueError, match="cannot be re-tempered"):
        DistributedTeacherDistillationTrainer._attach_teacher_targets(
            cache, _args(max_length=8, distill_temperature=2.0), dataset, None, None
        )


def test_the_split_log_reads_percentiles_off_the_unique_count_histogram():
    parts = [
        {
            "unique_counts": [0, 6, 2, 0, 1],
            "entropy": 3.0,
            "top1": 6.0,
            "max_target_id": 9,
            "rows": 2,
            "draw_variance": 4.0,
        },
        {
            "unique_counts": [0, 2, 0, 0, 1],
            "entropy": 1.0,
            "top1": 2.0,
            "max_target_id": 11,
            "rows": 1,
            "draw_variance": 2.0,
        },
    ]
    stats = _merge_split_stats(parts)
    assert stats["supervised_positions"] == 12
    assert stats["unique_per_position_p50"] == 1 and stats["unique_per_position_p90"] == 4
    assert stats["unique_per_position_max"] == 4 and stats["max_target_id"] == 11
    assert stats["positions_single_token_fraction"] == pytest.approx(8 / 12)
    assert stats["supervised_positions_per_row"] == 4 and stats["teacher_draw_variance_mean"] == 0.5
    assert stats["unique_per_position_mean"] == pytest.approx((8 * 1 + 2 * 2 + 2 * 4) / 12)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
