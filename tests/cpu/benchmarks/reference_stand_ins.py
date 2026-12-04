"""The stand-in rows, trees, repositories and RL results the reference kit's tests share."""

import hashlib
import importlib.util
import marshal
import os
import subprocess
from pathlib import Path

from scripts.benchmarks.reference import provenance
from scripts.benchmarks.reference.rows import RL_CHECKS

DATASET = {"id": "HuggingFaceH4/ultrachat_200k", "revision": "def"}
# The kit file that scores an RL launch, as the stand-in checkouts hold it.
SCORER = f"{provenance.KIT_PATH}/rl_metrics.py"
SAMPLE = {
    "id": "HuggingFaceFW/fineweb-edu",
    "config": "sample-10BT",
    "split": "train",
    "revision": "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9",
    "file": "sample/10BT/000_00000.parquet",
    "rows": 100,
    "text_sha256": "c" * 64,
}
PREPARATION_CONFIG = (
    "input: ${REF_DATA}\noutput: ${REF_OUTPUT_DIR}/prepared\nmodel_name_or_path: ${REF_MODEL_DIR}\nmode: text\n"
    "pack_sequences: true\nmax_length: 4096\n"
)


def _row(**overrides) -> dict:
    row = {
        "id": "r",
        "category": "step-time",
        "method": "sft",
        "recipe": "examples/sft/qwen3/qwen3-4b-ultrachat.yaml",
        "script": "scripts/training/sft.py",
        "config": "configs/r.yaml",
        "launcher": "python",
        "nproc": 1,
        "dp": 1,
        "unit": "tokens",
        "model": {"id": "Qwen/Qwen3-4B", "revision": "abc"},
        "dataset": DATASET,
        "points": [{"seq": 1024, "batch": 1}],
        "steps": 25,
        "max_batch_probe": 6,
        "checks": ["batch_digests"],
        "fits": [],
        "status": "ready",
        "notes": "",
    }
    return row | overrides


def _rl_row(**overrides) -> dict:
    return (
        _row(
            id="rl",
            category="rl",
            method="grpo-online",
            config="configs/rl.yaml",
            launcher="compose",
            nproc=2,
            dp=2,
            unit="samples",
            points=[],
            steps=20,
            checks=list(RL_CHECKS),
            status="manual",
        )
        | overrides
    )


def _rl_result(rate: float, commit: str | None = None, **values) -> dict:
    """What rl_metrics.py writes for one launch of the stand-in RL row, with ``values`` replacing its own."""
    result = {
        "method": "grpo-online",
        "num_steps": 20,
        "measured_from_step": 3,
        "gpus": 3,
        "samples_per_step": 8,
        "samples_per_second_per_gpu": rate,
        "seconds_per_sync": 2.0,
        "reward_window_mean": 0.5,
        "logprob_gap_window_mean": 0.01,
        "generation_length_window_mean": 300.0,
        "config_sha256": "c",
        "training_args": {"seed": 42, "learning_rate": 1e-6},
        "halo_commit": commit,
        "kit_sha256": {SCORER: hashlib.sha256(b"SCORER = 1\n").hexdigest()},
        "result_file": "/results/launch.json",
    }
    return result | values


def _tree(tmp_path: Path, configs: dict[str, str]) -> Path:
    (tmp_path / "scripts" / "training").mkdir(parents=True)
    (tmp_path / "scripts" / "training" / "sft.py").write_text("")
    (tmp_path / "configs").mkdir()
    for name, text in configs.items():
        (tmp_path / "configs" / name).write_text(text)
    return tmp_path


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=repo, check=True, capture_output=True
    )


def _bytecode_cache(source: Path, text: str, flags: int) -> Path:
    """Write the bytecode cache Python reads for ``source``: ``text`` compiled, under the header of ``flags`` (0 a
    timestamp cache, 0b11 a checked and 0b01 an unchecked hash-based one) Python accepts for ``source`` as it is."""
    cache = Path(importlib.util.cache_from_source(source))
    cache.parent.mkdir(exist_ok=True)
    stat = source.stat()
    stamp = b"".join((value & 0xFFFFFFFF).to_bytes(4, "little") for value in (int(stat.st_mtime), stat.st_size))
    header = importlib.util.source_hash(source.read_bytes()) if flags & 0b01 else stamp
    code = compile(text, str(source), "exec", dont_inherit=True)
    cache.write_bytes(importlib.util.MAGIC_NUMBER + flags.to_bytes(4, "little") + header + marshal.dumps(code))
    return cache


def _calls(tmp_path: Path) -> int:
    calls = tmp_path / "calls"
    return len(calls.read_text().splitlines()) if calls.exists() else 0


def _apply_affinity(cpus: set[int]) -> None:
    """Hold every thread of this process, and so every process it starts, to ``cpus``."""
    for thread in os.listdir("/proc/self/task"):
        try:
            os.sched_setaffinity(int(thread), cpus)
        except ProcessLookupError:
            continue


def _preparation_row(**overrides) -> dict:
    return (
        _row(
            id="p",
            category="data-processing",
            method="data-processing",
            recipe=None,
            script="scripts/before_training/prepare_dataset.py",
            config="configs/p.yaml",
            launcher="preparation",
            nproc=0,
            dp=0,
            unit="rows",
            dataset=SAMPLE,
            points=[],
            steps=0,
            max_batch_probe=0,
            checks=["batch_digests"],
            env={"HALO_DATASET_NUM_PROC": "2"},
        )
        | overrides
    )


def _preparation_tree(path: Path) -> Path:
    tree = _tree(
        path,
        {
            "p.yaml": PREPARATION_CONFIG,
            "seq.yaml": PREPARATION_CONFIG + "packing_length: ${REF_SEQ}\n",
            "model_dir.yaml": "model_name_or_path: ${REF_MODEL_DIR}\n",
        },
    )
    (tree / "scripts" / "before_training").mkdir()
    (tree / "scripts" / "before_training" / "prepare_dataset.py").write_text("")
    return tree
