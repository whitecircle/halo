#!/usr/bin/env python
"""``DistributedTeacherDistillationTrainer`` built from a cache the producer wrote, with an evaluation split: it trains,
evaluates to a float64 oracle's value over the compared width, saves only the student with the cache's pin, and a
resume from the middle ends on the uninterrupted run's weights; the cache scored again at the same N and teacher stops
that resume. An image run trains its vision tower from a cache the same way."""

import datetime
import json
import os
import shutil
import types
from functools import partial
from unittest.mock import patch

import pytest
import torch
from datasets import Dataset
from safetensors.torch import load_file
from torch.distributed.tensor import DTensor
from torch.nn.functional import cross_entropy, log_softmax
from transformers import AutoModelForCausalLM

from halo.callbacks.teacher_targets_checkpoint import TeacherTargetsCheckpointCallback, find_saved_teacher_targets
from halo.configs.distillation import TeacherDistillationConfig
from halo.data.collators.teacher_targets import TeacherTargetsCollator
from halo.data.collators.vlm import VLMDataCollator
from halo.data.turn_markers import resolve_eos_token_ids
from halo.distributed import fsdp, mesh
from halo.entrypoints.distillation_teacher import build_text_distill_collator
from halo.entrypoints.teacher_target_scoring import run_teacher_target_scoring, write_teacher_targets
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.trainers.distillation.teacher_distillation import DistributedTeacherDistillationTrainer
from halo.trainers.distillation.teacher_targets import (
    TEACHER_TARGETS_MANIFEST,
    TeacherTargets,
    load_teacher_targets,
    teacher_target_label_settings,
    teacher_target_settings,
    verify_resumed_teacher_targets,
    verify_teacher_target_label_settings,
)
from tests.common.gloo import run_gloo_ranks
from tests.common.offline_grpo import OFFLINE_VOCAB, make_offline_tokenizer
from tests.common.parallelism import make_parallelism_config
from tests.common.tiny_image_rows import image_rows, png_bytes, sized_image_processor, stored
from tests.common.tiny_models import TINY_DENSE_FAMILY, TINY_QWEN3_5_COMPOSITE_FAMILY, tiny_family_model

TOKENS = len(OFFLINE_VOCAB)
# Head rows past the tokenizer on both sides, unequal, so the loss compares the tokenizer's ids only.
STUDENT_ROWS = TOKENS + 8
TEACHER_ROWS = TOKENS + 3
NUM_SAMPLES = 8
TEMPERATURE = 2.0
ALPHA = 0.3
MAX_LENGTH = 16
MAX_STEPS = 4
SAVE_STEP = 2
EVAL_ROWS = 3
PG_TIMEOUT = datetime.timedelta(seconds=240)
LABEL_ARGS = types.SimpleNamespace(train_on_completions_only=False, assistant_message_template=None)


def _rows(count: int, seed: int) -> Dataset:
    generator = torch.Generator().manual_seed(seed)
    lengths = torch.randint(5, MAX_LENGTH, (count,), generator=generator).tolist()
    ids = [torch.randint(3, TOKENS, (length,), generator=generator).tolist() + [1] for length in lengths]
    return Dataset.from_dict({"input_ids": ids, "attention_mask": [[1] * len(row) for row in ids]})


TRAIN_ROWS = _rows(16, seed=0)
TEST_ROWS = _rows(EVAL_ROWS, seed=1)
IMAGE_MAX_LENGTH = 128
# As many rows as an evaluation batch, each of another length.
IMAGE_ROWS = image_rows(
    ("Describe the image .", "A square of noise .", (stored(png_bytes(0, 64, 64)),)),
    ("Describe the square .", "noise .", (stored(png_bytes(1, 128, 64)),)),
    ("Describe the noise .", "A square .", (stored(png_bytes(2, 64, 96)),)),
)


class _Teacher(torch.nn.Module):
    def __init__(self, seed: int, rows: int = TEACHER_ROWS):
        super().__init__()
        self.table = torch.randn(rows, rows, generator=torch.Generator().manual_seed(seed)) * 2

    def forward(self, input_ids, **_):
        return types.SimpleNamespace(logits=self.table[input_ids])


def _student():
    torch.manual_seed(0)
    return tiny_family_model(
        TINY_DENSE_FAMILY,
        overrides={"num_hidden_layers": 2, "vocab_size": STUDENT_ROWS, "pad_token_id": 0, "eos_token_id": 1},
    )


def _config(output_dir: str) -> TeacherDistillationConfig:
    return TeacherDistillationConfig(
        output_dir=output_dir,
        use_cpu=True,
        bf16=False,
        max_length=MAX_LENGTH,
        distill_loss="kl_divergence",
        distill_alpha=ALPHA,
        distill_temperature=TEMPERATURE,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=EVAL_ROWS,
        gradient_accumulation_steps=2,
        max_steps=MAX_STEPS,
        learning_rate=1e-2,
        logging_steps=1,
        save_strategy="steps",
        save_steps=SAVE_STEP,
        eval_strategy="no",
        dataloader_num_workers=0,
        report_to="none",
        disable_tqdm=True,
        seed=0,
    )


def _collator(tokenizer, model_config):
    return build_text_distill_collator(LABEL_ARGS, tokenizer, model_config, None)


def _write_cache(directory: str, *, seed: int = 0, train_rows: Dataset = TRAIN_ROWS) -> None:
    """COLLECTIVE: score both splits through the producer's own scoring and publish."""
    tokenizer = make_offline_tokenizer()
    student_config = _student().config
    write_teacher_targets(
        _Teacher(0),
        {"train": train_rows, "test": TEST_ROWS},
        _collator(tokenizer, student_config),
        directory,
        teacher_name="stub/teacher",
        teacher_revision=None,
        teacher_vocab_size=TEACHER_ROWS,
        teacher_tokenizer=tokenizer,
        vocab_width=TOKENS,
        settings=teacher_target_settings(_config(directory)),
        label_settings=teacher_target_label_settings(
            LABEL_ARGS, resolve_eos_token_ids(tokenizer, student_config, None)
        ),
        temperature=TEMPERATURE,
        num_samples=NUM_SAMPLES,
        seed=seed,
        device=torch.device("cpu"),
    )


def _trainer(output_dir: str, cache_dir: str, callbacks=None) -> DistributedTeacherDistillationTrainer:
    tokenizer = make_offline_tokenizer()
    student = _student()
    targets = load_teacher_targets(cache_dir)
    with patch.object(fsdp, "build_dp_mesh", partial(mesh.build_dp_mesh, device_type="cpu")):
        return DistributedTeacherDistillationTrainer(
            student_model=student,
            teacher_model=None,
            teacher_targets=targets,
            args=_config(output_dir),
            train_dataset=TRAIN_ROWS,
            eval_dataset=TEST_ROWS,
            data_collator=TeacherTargetsCollator(_collator(tokenizer, student.config)),
            processing_class=tokenizer,
            parallelism_config=make_parallelism_config(world_size=1, gpus_per_node=1, rank=0),
            callbacks=callbacks,
        )


def _weights(model) -> dict[str, torch.Tensor]:
    return {
        key: (value.full_tensor() if isinstance(value, DTensor) else value).detach().clone()
        for key, value in model.state_dict().items()
    }


def _image_train_worker(rank: int, root: str) -> None:
    """Scores image rows, evaluates, trains and evaluates again; the oracle reads the untrained student directly."""
    processor = sized_image_processor()
    torch.manual_seed(0)
    student = tiny_family_model(TINY_QWEN3_5_COMPOSITE_FAMILY, processor.tokenizer)
    student.config.image_token_id = processor.image_token_id
    vocab = student.config.get_text_config().vocab_size
    collator = VLMDataCollator(processor, processor.tokenizer, IMAGE_MAX_LENGTH, train_on_completions_only=False)
    config = _config(f"{root}/out")
    config.max_length = IMAGE_MAX_LENGTH
    write_teacher_targets(
        _Teacher(0, vocab),
        {"train": IMAGE_ROWS, "test": IMAGE_ROWS},
        collator,
        f"{root}/cache",
        teacher_name="stub/teacher",
        teacher_revision=None,
        teacher_vocab_size=vocab,
        teacher_tokenizer=processor.tokenizer,
        vocab_width=None,
        settings=teacher_target_settings(config),
        label_settings={},
        temperature=TEMPERATURE,
        num_samples=NUM_SAMPLES,
        seed=0,
        device=torch.device("cpu"),
    )
    targets = load_teacher_targets(f"{root}/cache")
    student.eval()
    batch = collator(list(IMAGE_ROWS))
    with torch.no_grad():
        logits = student(**{key: value for key, value in batch.items() if key != "labels"}).logits
    oracle = _cached_loss(logits.double(), batch["labels"], targets.split_rows("test"))
    before = {name: param.detach().clone() for name, param in student.named_parameters()}
    with patch.object(fsdp, "build_dp_mesh", partial(mesh.build_dp_mesh, device_type="cpu")):
        trainer = DistributedTeacherDistillationTrainer(
            student_model=student,
            teacher_model=None,
            teacher_targets=targets,
            args=config,
            train_dataset=IMAGE_ROWS,
            eval_dataset=IMAGE_ROWS,
            data_collator=TeacherTargetsCollator(collator),
            processing_class=processor,
            parallelism_config=make_parallelism_config(world_size=1, gpus_per_node=1, rank=0),
        )
    first = trainer.evaluate()["eval_loss"]
    trainer.train()
    after = _weights(trainer.model)
    trained = [name for name, value in before.items() if not torch.equal(after[name], value)]
    result = {"oracle": oracle, "first": first, "last": trainer.evaluate()["eval_loss"], "trained": trained}
    with open(f"{root}/result.json", "w", encoding="utf-8") as handle:
        json.dump(result, handle)


def _train_worker(rank: int, root: str) -> None:
    """Scores the cache, trains without a break and evaluates, and resumes the middle checkpoint. Then scores the cache
    again under another seed and resumes the same checkpoint onto it."""
    cache = f"{root}/cache"
    _write_cache(cache)
    shutil.copy(os.path.join(cache, TEACHER_TARGETS_MANIFEST), f"{root}/first_manifest.json")
    whole = _trainer(f"{root}/whole", cache)
    whole.train()
    result = {"eval_loss": whole.evaluate()["eval_loss"], "teacher_model": whole.teacher_model is None}
    resumed = _trainer(f"{root}/resumed", cache)
    resumed.train(resume_from_checkpoint=f"{root}/whole/checkpoint-{SAVE_STEP}")
    _write_cache(cache, seed=1)
    rescored = _trainer(f"{root}/rescored", cache)
    before = _weights(rescored.model)
    try:
        rescored.train(resume_from_checkpoint=f"{root}/whole/checkpoint-{SAVE_STEP}")
    except ValueError as exc:
        result["rescored_resume"] = str(exc)
    after = _weights(rescored.model)
    result["refused_resume_kept_weights"] = before.keys() == after.keys() and all(
        torch.equal(before[key], after[key]) for key in before
    )
    with open(f"{root}/result.json", "w", encoding="utf-8") as handle:
        json.dump(result, handle)


def _first_cache(root) -> TeacherTargets:
    """The cache as first scored: scoring again keeps the earlier generation's shards."""
    return TeacherTargets(str(root / "cache"), json.loads((root / "first_manifest.json").read_text()))


def _cached_loss(logits: torch.Tensor, batch_labels: torch.Tensor, rows: Dataset) -> float:
    """A right-padded batch's loss from the student's float64 logits and the cache's rows, spelled out."""
    student, labels = logits[:, :-1], batch_labels[:, 1:]
    targets = torch.zeros_like(student)
    for row, (ids, counts, positions) in enumerate(
        zip(rows["teacher_target_ids"], rows["teacher_target_counts"], rows["teacher_target_positions"], strict=True)
    ):
        for position, position_ids, position_counts in zip(positions, ids, counts, strict=True):
            targets[row, position, position_ids] = torch.tensor(position_counts, dtype=torch.float64) / NUM_SAMPLES
    kept = labels != LABEL_IGNORE_INDEX
    assert torch.equal(targets.sum(-1) > 0, kept), "premise: the cache covers exactly the supervised positions"
    logp = log_softmax(student / TEMPERATURE, -1)
    per_token = (torch.xlogy(targets, targets) - targets * logp).sum(-1) * TEMPERATURE**2
    return float(ALPHA * per_token[kept].mean() + (1 - ALPHA) * cross_entropy(student[kept], labels[kept]))


def _oracle_eval_loss(checkpoint: str, cache: TeacherTargets) -> float:
    """The evaluation batch's loss from the saved student in float64, spelled from the cache's rows directly."""
    model = AutoModelForCausalLM.from_pretrained(checkpoint, dtype=torch.float64).eval()
    batch = _collator(make_offline_tokenizer(), model.config)(list(TEST_ROWS))
    with torch.no_grad():
        logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
    return _cached_loss(logits[..., :TOKENS], batch["labels"], cache.split_rows("test"))


def test_a_trainer_built_from_a_producer_cache_trains_evaluates_saves_and_resumes(tmp_path):
    run_gloo_ranks(_train_worker, 1, str(tmp_path), pg_timeout=PG_TIMEOUT)
    result = json.loads((tmp_path / "result.json").read_text())
    final = tmp_path / "whole" / f"checkpoint-{MAX_STEPS}"
    first = _first_cache(tmp_path)
    assert result["teacher_model"], "no teacher is held"
    assert result["eval_loss"] == pytest.approx(_oracle_eval_loss(str(final), first), rel=1e-4)
    student_keys = set(_student().state_dict())
    whole, resumed = (
        load_file(path / f"checkpoint-{MAX_STEPS}" / "model.safetensors")
        for path in (
            tmp_path / "whole",
            tmp_path / "resumed",
        )
    )
    assert set(whole) <= student_keys and not any("teacher" in key for key in whole)
    assert set(whole) == set(resumed)
    for key, tensor in whole.items():
        torch.testing.assert_close(resumed[key], tensor, rtol=0, atol=0, msg=key)
    assert find_saved_teacher_targets(str(final)) == first.pin, "the trainer pins its cache without being asked"
    tokenizer = make_offline_tokenizer()
    verify_teacher_target_label_settings(
        first, teacher_target_label_settings(LABEL_ARGS, resolve_eos_token_ids(tokenizer, _student().config, None))
    )
    verify_resumed_teacher_targets(str(final), first)
    rescored = load_teacher_targets(str(tmp_path / "cache")).pin
    assert {k: v for k, v in rescored.items() if k != "manifest_sha256"} == {
        k: v for k, v in first.pin.items() if k != "manifest_sha256"
    }, "premise: scored again at the same N under the same teacher"
    assert "was scored again since" in result.get("rescored_resume", "")
    assert result["refused_resume_kept_weights"], "the refused checkpoint's weights must not load"
    assert not (tmp_path / "rescored" / f"checkpoint-{MAX_STEPS}").exists()


def test_an_image_run_trains_its_vision_tower_from_a_producer_cache(tmp_path):
    run_gloo_ranks(_image_train_worker, 1, str(tmp_path), pg_timeout=PG_TIMEOUT)
    result = json.loads((tmp_path / "result.json").read_text())
    assert result["first"] == pytest.approx(result["oracle"], rel=1e-4)
    assert result["last"] < result["first"]
    assert any("visual" in name for name in result["trained"]) and any("layers" in name for name in result["trained"])


def test_a_cached_resume_of_a_checkpoint_without_a_pin_is_refused(tmp_path):
    _write_cache(str(tmp_path / "cache"))
    targets = load_teacher_targets(str(tmp_path / "cache"))
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "trainer_state.json").write_text(json.dumps({"stateful_callbacks": {}}))
    with pytest.raises(ValueError, match="records no teacher targets"):
        verify_resumed_teacher_targets(str(checkpoint), targets)
    verify_resumed_teacher_targets(None, targets)


def test_a_caller_supplied_pin_callback_is_refused(tmp_path):
    _write_cache(str(tmp_path / "cache"))
    pin = load_teacher_targets(str(tmp_path / "cache")).pin
    with pytest.raises(ValueError, match="the trainer adds its own from teacher_targets"):
        _trainer(str(tmp_path / "out"), str(tmp_path / "cache"), callbacks=[TeacherTargetsCheckpointCallback(pin)])


def _other_rows_worker(rank: int, root: str) -> None:
    rows = TRAIN_ROWS
    if rank == 1:
        # Same lengths and supervised positions, one token changed.
        ids = [list(row) for row in TRAIN_ROWS["input_ids"]]
        ids[-1][0] = 3 if ids[-1][0] != 3 else 4
        rows = Dataset.from_dict({"input_ids": ids, "attention_mask": TRAIN_ROWS["attention_mask"]})
    try:
        _write_cache(os.path.join(root, "cache"), train_rows=rows)
    except RuntimeError as exc:
        with open(os.path.join(root, f"rank-{rank}.refusal"), "w", encoding="utf-8") as handle:
            handle.write(str(exc))


def test_the_producer_refuses_to_publish_when_ranks_hold_other_rows(tmp_path):
    """Each rank scores its slice of its own copy, so a copy that differs past the replica check's sample would put
    another row's targets in its shard under a manifest naming rank 0's rows."""
    run_gloo_ranks(_other_rows_worker, 2, str(tmp_path), pg_timeout=PG_TIMEOUT)
    for rank in range(2):
        assert "Ranks [1] hold other rows than rank 0" in (tmp_path / f"rank-{rank}.refusal").read_text()
    assert not (tmp_path / "cache" / TEACHER_TARGETS_MANIFEST).exists()


def _own_directory_worker(rank: int, root: str) -> None:
    try:
        _write_cache(os.path.join(root, f"rank-{rank}"))
    except RuntimeError as exc:
        with open(os.path.join(root, f"rank-{rank}.refusal"), "w", encoding="utf-8") as handle:
            handle.write(str(exc))


def test_rank_0_publishes_no_manifest_over_a_shard_it_cannot_see(tmp_path):
    """Each rank writes under its own directory, as on node-local storage, so rank 0 cannot see rank 1's shard."""
    run_gloo_ranks(_own_directory_worker, 2, str(tmp_path), pg_timeout=PG_TIMEOUT)
    for rank in range(2):
        assert "Rank 0 cannot see" in (tmp_path / f"rank-{rank}.refusal").read_text()
    assert not (tmp_path / "rank-0" / TEACHER_TARGETS_MANIFEST).exists()


def test_the_producer_refuses_a_yaml_that_sets_teacher_targets_before_the_run_starts():
    config = types.SimpleNamespace(
        distill_loss="kl_divergence",
        distill_topk=None,
        apply_hard_labels=False,
        use_chunked_distillation_loss=False,
        resume_from_checkpoint=None,
    )
    started = AssertionError("the producer started the run")
    with patch("halo.entrypoints.teacher_target_scoring.init_training_script", side_effect=started) as init:
        with pytest.raises(ValueError, match="The producer scores with teacher_model"):
            run_teacher_target_scoring(types.SimpleNamespace(teacher_targets="cache"), config, None, None, None)
    init.assert_not_called()


def _unreadable_state_worker(rank: int, root: str) -> None:
    try:
        verify_resumed_teacher_targets(os.path.join(root, f"rank-{rank}"), None)
    except ValueError as exc:
        with open(os.path.join(root, f"rank-{rank}.refusal"), "w", encoding="utf-8") as handle:
            handle.write(str(exc))


def test_a_live_teacher_resume_of_a_pinned_checkpoint_is_refused(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    pin = {"directory": "cache", "manifest_sha256": "0" * 64, "num_samples": 8, "teacher": "teacher"}
    state = {"stateful_callbacks": {TeacherTargetsCheckpointCallback.__name__: {"args": {"pin": pin}}}}
    (checkpoint / "trainer_state.json").write_text(json.dumps(state))
    with pytest.raises(ValueError, match="distills from a live teacher_model"):
        verify_resumed_teacher_targets(str(checkpoint), None)
    (checkpoint / "trainer_state.json").write_text(json.dumps({"stateful_callbacks": {}}))
    verify_resumed_teacher_targets(str(checkpoint), None)


def test_a_state_only_one_rank_cannot_read_is_refused_on_every_rank(tmp_path):
    """Rank 1 alone reads an unreadable state; a raise there alone would strand rank 0 in the next collective."""
    for rank, state in enumerate((json.dumps({"stateful_callbacks": {}}), "{")):
        (tmp_path / f"rank-{rank}").mkdir()
        (tmp_path / f"rank-{rank}" / "trainer_state.json").write_text(state)
    run_gloo_ranks(_unreadable_state_worker, 2, str(tmp_path), pg_timeout=PG_TIMEOUT)
    for rank in range(2):
        assert "JSONDecodeError: " in (tmp_path / f"rank-{rank}.refusal").read_text()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
