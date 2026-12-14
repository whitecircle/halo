#!/usr/bin/env python
"""``DistributedTeacherDistillationTrainer`` built from a cache the producer wrote, with an evaluation split: it trains,
evaluates to a float64 oracle's value over the compared width, saves only the student with the cache's pin, and a
resume from the middle ends on the uninterrupted run's weights; a cache scored again stops that resume."""

import datetime
import json
import os
import types
from functools import partial
from unittest.mock import patch

import pytest
import torch
from datasets import Dataset
from safetensors.torch import load_file
from torch.nn.functional import cross_entropy, log_softmax
from transformers import AutoModelForCausalLM

from halo.callbacks.teacher_targets_checkpoint import TeacherTargetsCheckpointCallback, find_saved_teacher_targets
from halo.configs.distillation import TeacherDistillationConfig
from halo.data.collators.teacher_targets import TeacherTargetsCollator
from halo.data.turn_markers import resolve_eos_token_ids
from halo.distributed import fsdp, mesh
from halo.entrypoints.distillation_teacher import build_text_distill_collator
from halo.entrypoints.teacher_target_scoring import _generation_shards, _score_shard
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.trainers.distillation.teacher_distillation import DistributedTeacherDistillationTrainer
from halo.trainers.distillation.teacher_targets import (
    TEACHER_TARGETS_FORMAT,
    TEACHER_TARGETS_VERSION,
    load_teacher_targets,
    teacher_target_label_settings,
    teacher_target_settings,
    token_ids_digest,
    verify_resumed_teacher_targets,
    write_teacher_targets_manifest,
)
from halo.trainers.reference_logps import token_digest
from tests.common.gloo import run_gloo_ranks
from tests.common.offline_grpo import OFFLINE_VOCAB, make_offline_tokenizer
from tests.common.parallelism import make_parallelism_config
from tests.common.tiny_models import TINY_DENSE_FAMILY, tiny_family_model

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


class _Teacher(torch.nn.Module):
    def __init__(self, seed: int):
        super().__init__()
        self.table = torch.randn(TEACHER_ROWS, TEACHER_ROWS, generator=torch.Generator().manual_seed(seed)) * 2

    def forward(self, input_ids, attention_mask=None, use_cache=False):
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


def _write_cache(directory, *, teacher_seed: int = 0, num_samples: int = NUM_SAMPLES) -> None:
    """Score both splits as the producer does on one rank and publish the manifest it writes."""
    tokenizer = make_offline_tokenizer()
    student_config = _student().config
    collator = _collator(tokenizer, student_config)
    shards = _generation_shards(["train", "test"], 1)
    splits = {}
    for name, rows in (("train", TRAIN_ROWS), ("test", TEST_ROWS)):
        stats = _score_shard(
            _Teacher(teacher_seed),
            rows,
            collator,
            path=os.path.join(directory, shards[name][0]),
            rank=0,
            world=1,
            vocab_width=TOKENS,
            temperature=TEMPERATURE,
            num_samples=num_samples,
            seed=0,
            device=torch.device("cpu"),
        )
        splits[name] = {
            "num_rows": len(rows),
            "token_digests": {"input_ids": token_digest(rows, "input_ids")},
            "settings": teacher_target_settings(_config(str(directory))),
            "shards": shards[name],
            "max_target_id": stats["max_target_id"],
        }
    write_teacher_targets_manifest(
        str(directory),
        {
            "format": TEACHER_TARGETS_FORMAT,
            "version": TEACHER_TARGETS_VERSION,
            "mode": "sampled",
            "num_samples": num_samples,
            "seed": 0,
            "temperature": TEMPERATURE,
            "teacher": {
                "model": f"stub/teacher-{teacher_seed}",
                "revision": None,
                "vocab_size": TEACHER_ROWS,
                "token_ids_sha256": token_ids_digest(tokenizer),
            },
            "vocab_width": TOKENS,
            "max_target_id": max(entry.pop("max_target_id") for entry in splits.values()),
            "label_settings": teacher_target_label_settings(
                LABEL_ARGS, resolve_eos_token_ids(tokenizer, student_config, None)
            ),
            "splits": splits,
        },
    )


def _trainer(output_dir: str, cache_dir: str) -> DistributedTeacherDistillationTrainer:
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
            callbacks=[TeacherTargetsCheckpointCallback(targets.pin)],
        )


def _train_worker(rank: int, root: str) -> None:
    """Trains without a break and evaluates, then a second run resumes the first one's middle checkpoint."""
    whole = _trainer(f"{root}/whole", f"{root}/cache")
    whole.train()
    result = {"eval_loss": whole.evaluate()["eval_loss"], "teacher_model": whole.teacher_model is None}
    resumed = _trainer(f"{root}/resumed", f"{root}/cache")
    resumed.train(resume_from_checkpoint=f"{root}/whole/checkpoint-{SAVE_STEP}")
    with open(f"{root}/result.json", "w", encoding="utf-8") as handle:
        json.dump(result, handle)


def _oracle_eval_loss(checkpoint: str, cache_dir: str) -> float:
    """The evaluation batch's loss from the saved student in float64, spelled from the cache's rows directly."""
    model = AutoModelForCausalLM.from_pretrained(checkpoint, dtype=torch.float64).eval()
    rows = load_teacher_targets(cache_dir).split_rows("test")
    batch = _collator(make_offline_tokenizer(), model.config)(list(TEST_ROWS))
    with torch.no_grad():
        logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
    student = logits[:, :-1, :TOKENS]
    labels = batch["labels"][:, 1:]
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
    clm = cross_entropy(student[kept], labels[kept])
    return float(ALPHA * per_token[kept].mean() + (1 - ALPHA) * clm)


def test_a_trainer_built_from_a_producer_cache_trains_evaluates_saves_and_resumes(tmp_path):
    _write_cache(tmp_path / "cache")
    run_gloo_ranks(_train_worker, 1, str(tmp_path), pg_timeout=PG_TIMEOUT)
    result = json.loads((tmp_path / "result.json").read_text())
    final = tmp_path / "whole" / f"checkpoint-{MAX_STEPS}"
    assert result["teacher_model"], "no teacher is held"
    assert result["eval_loss"] == pytest.approx(_oracle_eval_loss(str(final), str(tmp_path / "cache")), rel=1e-4)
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
    pin = load_teacher_targets(str(tmp_path / "cache")).pin
    assert find_saved_teacher_targets(str(final)) == pin
    verify_resumed_teacher_targets(str(final), load_teacher_targets(str(tmp_path / "cache")))


def test_a_resume_onto_a_cache_scored_again_is_refused(tmp_path):
    """The same rows scored again at another N under another teacher keep every identity check passing."""
    _write_cache(tmp_path / "cache")
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    pin = load_teacher_targets(str(tmp_path / "cache")).pin
    state = {"stateful_callbacks": {TeacherTargetsCheckpointCallback.__name__: {"args": {"pin": pin}}}}
    (checkpoint / "trainer_state.json").write_text(json.dumps(state))
    verify_resumed_teacher_targets(str(checkpoint), load_teacher_targets(str(tmp_path / "cache")))
    _write_cache(tmp_path / "cache", teacher_seed=1, num_samples=20)
    with pytest.raises(ValueError, match="was scored again since"):
        verify_resumed_teacher_targets(str(checkpoint), load_teacher_targets(str(tmp_path / "cache")))
    (checkpoint / "trainer_state.json").write_text(json.dumps({"stateful_callbacks": {}}))
    with pytest.raises(ValueError, match="records no teacher targets"):
        verify_resumed_teacher_targets(str(checkpoint), load_teacher_targets(str(tmp_path / "cache")))
    verify_resumed_teacher_targets(None, load_teacher_targets(str(tmp_path / "cache")))


def test_a_live_teacher_resume_of_a_pinned_checkpoint_and_an_unreadable_state_are_refused(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    pin = {"directory": "cache", "manifest_sha256": "0" * 64, "num_samples": 8, "teacher": "teacher"}
    state = {"stateful_callbacks": {TeacherTargetsCheckpointCallback.__name__: {"args": {"pin": pin}}}}
    (checkpoint / "trainer_state.json").write_text(json.dumps(state))
    with pytest.raises(ValueError, match="distills from a live teacher_model"):
        verify_resumed_teacher_targets(str(checkpoint), None)
    (checkpoint / "trainer_state.json").write_text(json.dumps({"stateful_callbacks": {}}))
    verify_resumed_teacher_targets(str(checkpoint), None)
    # A read failure joins the collective as a reason, which names its type; a raw raise would strand the peers.
    (checkpoint / "trainer_state.json").write_text("{")
    with pytest.raises(ValueError, match="^JSONDecodeError: "):
        verify_resumed_teacher_targets(str(checkpoint), None)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
