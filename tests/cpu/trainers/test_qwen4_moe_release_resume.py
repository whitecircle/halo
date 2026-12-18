#!/usr/bin/env python
"""Qwen4's tiny release (``tests/common/qwen4_moe_release.json``) through the SFT entry script, its text tower loaded
from the composite with the ``tokenizer-compat`` tokenizer, which alone renders the conversations: a run stopped at its
middle save and resumed writes the bytes and losses of one that never stopped, on one process and on two FSDP2 gloo
ranks, and each save carries the n-gram table."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from halo.models.upstream.qwen4_processor import RELEASE_TOKENIZER_SUBFOLDER
from tests.common.mtp_heads import run_entry, saved_tensors, write_entry_corpus
from tests.common.qwen4_exp import NGRAM_TABLE_PATH
from tests.common.qwen4_moe import build_tiny_qwen4_release
from tests.common.qwen4_moe_release import TEXT_SIZES

_MIDDLE, _LAST = 2, 4
_RUN = {
    "text_only_model": True,
    "tokenizer_subfolder": RELEASE_TOKENIZER_SUBFOLDER,
    "attn_implementation": "sdpa",
    "max_length": 48,
    "train_on_completions_only": False,
    "per_device_train_batch_size": 2,
    "learning_rate": 1e-3,
    "lr_scheduler_type": "constant",
    "logging_steps": 1,
    "max_steps": _LAST,
    "save_strategy": "steps",
    "save_steps": _MIDDLE,
    "bf16": False,
    "use_cpu": True,
    "use_liger_kernel": False,
    "gradient_checkpointing": False,
    "report_to": "none",
    "disable_tqdm": True,
    "full_determinism": True,
    "seed": 42,
    "max_grad_norm": 0,
    # The release's router_aux_loss_coef makes ``auto`` resolve to aux_loss, whose resume is not exact on any family.
    "moe_balancing": "none",
}
_TABLE = f"{NGRAM_TABLE_PATH}.shard_"


@pytest.fixture(scope="module")
def release(tmp_path_factory) -> Path:
    return build_tiny_qwen4_release(tmp_path_factory.mktemp("qwen4_release"))


@pytest.fixture(scope="module")
def corpus(tmp_path_factory) -> str:
    return write_entry_corpus(tmp_path_factory.mktemp("corpus") / "rows")


def _trained(target: Path, release: Path, corpus: str, *, ranks: int, **fields) -> None:
    config = target / "config.yaml"
    run = {"model_name_or_path": str(release), "dataset": corpus, "output_dir": str(target / "run"), **_RUN, **fields}
    config.write_text(yaml.safe_dump(run))
    done = run_entry(config, ranks=ranks)
    assert done.returncode == 0, (done.stderr + done.stdout)[-4000:]


def _losses(checkpoint: Path) -> list[float]:
    state = json.loads((checkpoint / "trainer_state.json").read_text())
    return [entry["loss"] for entry in state["log_history"] if "loss" in entry]


@pytest.mark.parametrize(
    ("ranks", "fields"),
    [(1, {}), (2, {}), (2, {"gradient_checkpointing": True})],
    ids=["one_process", "fsdp2", "fsdp2_reentrant_checkpointing"],
)
def test_a_resumed_run_writes_the_uninterrupted_runs_bytes(release, corpus, tmp_path, ranks, fields):
    _trained(tmp_path, release, corpus, ranks=ranks, **fields)
    run = tmp_path / "run"
    middle, straight = saved_tensors(run / f"checkpoint-{_MIDDLE}"), saved_tensors(run / f"checkpoint-{_LAST}")
    losses = _losses(run / f"checkpoint-{_LAST}")
    for saved in (middle, straight):
        assert sum(key.startswith(_TABLE) for key in saved) == TEXT_SIZES["split_ngram_parts"], "a save lost the table"
    assert len(losses) == _LAST and all(np.isfinite(losses))
    moved = [key for key in straight if not torch.equal(straight[key], middle[key])]
    assert moved, "premise: the last two steps moved the weights"
    shutil.rmtree(run / f"checkpoint-{_LAST}")

    _trained(tmp_path, release, corpus, ranks=ranks, resume_from_checkpoint=True, **fields)

    resumed = saved_tensors(run / f"checkpoint-{_LAST}")
    assert resumed.keys() == straight.keys()
    differing = [key for key in straight if not torch.equal(straight[key], resumed[key])]
    assert not differing, f"{len(differing)} tensor(s) left the uninterrupted run's bytes: {differing[:4]}"
    assert _losses(run / f"checkpoint-{_LAST}") == losses


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
