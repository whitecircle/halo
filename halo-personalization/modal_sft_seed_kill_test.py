"""Residual-seed Halo SFT kill test — completion-only leaf from residual LoRA.

Trains u1/u2 with ``HALO_SEED_ADAPTER`` = ``export/cw-stb-{user}-residual-r8`` (not shared),
matching the GD leaf recipe (r=8, 320 steps, seed 31, train_on_completions_only). Verifies
step-0 weights match the residual seed, scores residual-style four-way on hard holdout, and
writes ``export/sft_seed_four_way.json`` on the volume.

  modal deploy modal_sft_seed_kill_test.py
  python -c "import modal; modal.Function.from_name('halo-sft-seed-kill-test', 'sft_seed_both').spawn()"
  modal run modal_sft_seed_kill_test.py --from-volume
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import modal
import yaml
from modal_support import (
    EXPORT_ROOT,
    HALO_ECR_IMAGE,
    MERGED_EXPORT,
    SHARED_EXPORT,
    debian_wsp_image,
    halo_ecr_image,
    native_runs_volume,
    residual_seed_dir,
)

APP_NAME = "halo-sft-seed-kill-test"
LOCAL_ROOT = Path(__file__).resolve().parent
DATA = LOCAL_ROOT / "data"
LEAF_CFG = LOCAL_ROOT / "configs" / "cw-stb-u-leaf-halo-modal.yaml"
SEED_LAUNCHER = LOCAL_ROOT / "halo_sft_seed_adapter.py"
SRC = LOCAL_ROOT / "src"
CASES = LOCAL_ROOT / "data" / "holdout_hard.jsonl"
LOCAL_REPORT = LOCAL_ROOT / "runs" / "wse" / "clean_shared_split"

VOLUME_REPORT = EXPORT_ROOT / "sft_seed_four_way.json"
SEED_RANK = 8
MAX_STEPS = 320
TRAIN_SEED = 31

volume = native_runs_volume()

train_image = halo_ecr_image(
    local_dirs=((DATA, "/pkg/data"),),
    local_files=(
        (LEAF_CFG, "/pkg/configs/cw-stb-u-leaf-halo-modal.yaml"),
        (SEED_LAUNCHER, "/pkg/halo_sft_seed_adapter.py"),
    ),
)

score_image = debian_wsp_image(
    src=SRC,
    extra_env={"PYTHONPATH": "/pkg/src:/pkg"},
    extra_pip=("datasets",),
    local_files=((CASES, "/pkg/data/test.jsonl"),),
)

app = modal.App(APP_NAME, image=train_image)


def _sft_export_dir(user: str) -> Path:
    return EXPORT_ROOT / f"cw-stb-{user}-sft-seed-r{SEED_RANK}"


def _latest_adapter(output_dir: Path) -> Path:
    configs = sorted(output_dir.rglob("adapter_config.json"))
    if not configs:
        raise FileNotFoundError(f"no adapter_config.json under {output_dir}")
    return configs[-1].parent


def _adapter_max_abs_diff(left: Path, right: Path) -> float:
    from safetensors.torch import load_file  # noqa: PLC0415

    a = load_file(str(left / "adapter_model.safetensors"))
    b = load_file(str(right / "adapter_model.safetensors"))
    if set(a) != set(b):
        missing = set(a) ^ set(b)
        raise ValueError(f"adapter keys differ: {sorted(missing)[:8]}…")
    return max(float((a[k].float() - b[k].float()).abs().max()) for k in a)


def _write_leaf_config(
    user: str,
    out_yaml: Path,
    *,
    output_dir: Path,
    max_steps: int,
    learning_rate: float,
) -> None:
    cfg = yaml.safe_load(Path("/pkg/configs/cw-stb-u-leaf-halo-modal.yaml").read_text())
    cfg["dataset"] = [f"/pkg/data/train_{user}.jsonl"]
    cfg["output_dir"] = str(output_dir)
    cfg["max_steps"] = max_steps
    cfg["seed"] = TRAIN_SEED
    cfg["learning_rate"] = learning_rate
    cfg["save_steps"] = max(1, max_steps)
    out_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False))


def _copy_dir(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


@app.function(
    gpu="H100",
    timeout=4 * 3600,
    memory=65536,
    retries=1,
    volumes={"/mnt/halo": volume},
)
def sft_seed_train(user: str, base_model: str = "Qwen/Qwen3-0.6B") -> dict:
    """Zero-step seed check (lr=0) then 320-step residual-seed SFT; reuses a finished export."""
    import os  # noqa: PLC0415
    import subprocess  # noqa: PLC0415

    vol_out = _sft_export_dir(user)
    meta_path = vol_out / "sft_seed_meta.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text())
        if meta.get("max_steps") == MAX_STEPS and meta.get("train_seed") == TRAIN_SEED:
            return meta

    residual = residual_seed_dir(user, SEED_RANK)
    if not (residual / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(f"missing residual seed at {residual}")

    for subdir in ("hf", "hf/datasets", "tmp", "outputs", "export"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    os.environ["HALO_SEED_ADAPTER"] = str(residual)

    # lr=0 + one step: optimizer must not move weights away from the seeded residual.
    train_out = Path(f"/mnt/halo/outputs/cw-stb-{user}-sft-seed")
    step0_dump = Path(f"/tmp/sft_seed_step0_dump_{user}")
    step0_verify_out = Path(f"/mnt/halo/outputs/cw-stb-{user}-sft-seed-verify")
    for path in (step0_dump, step0_verify_out):
        if path.exists():
            shutil.rmtree(path)
    step0_yaml = Path(f"/tmp/sft_seed_step0_{user}.yaml")
    _write_leaf_config(user, step0_yaml, output_dir=step0_verify_out, max_steps=0, learning_rate=0.0)
    verify_env = {**os.environ, "HALO_DUMP_SEED_AFTER_RESTORE": str(step0_dump)}
    proc = subprocess.run(
        ["python", "/pkg/halo_sft_seed_adapter.py", str(step0_yaml)],
        cwd="/workspace",
        capture_output=False,
        env=verify_env,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"{user} step-0 verify failed rc={proc.returncode}")
    if not (step0_dump / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(f"step-0 dump missing adapter at {step0_dump}")
    step0_adapter = step0_dump
    max_diff = _adapter_max_abs_diff(step0_adapter, residual)
    zero_step = {"equals_seed": max_diff == 0.0, "max_abs_diff_vs_seed": max_diff}
    if not zero_step["equals_seed"]:
        raise RuntimeError(
            f"seeded SFT init differs from residual for {user} (max |Δ| {max_diff:.3e})"
        )

    leaf_yaml = Path(f"/tmp/sft_seed_{user}.yaml")
    _write_leaf_config(user, leaf_yaml, output_dir=train_out, max_steps=MAX_STEPS, learning_rate=1e-4)
    if train_out.exists():
        shutil.rmtree(train_out)
    proc = subprocess.run(
        ["python", "/pkg/halo_sft_seed_adapter.py", str(leaf_yaml)],
        cwd="/workspace",
        capture_output=False,
        env=os.environ.copy(),
    )
    if proc.returncode != 0:
        raise RuntimeError(f"{user} sft-seed train failed rc={proc.returncode}")
    trained = _latest_adapter(train_out)
    _copy_dir(trained, vol_out)
    meta = {
        "user": user,
        "base_model": base_model,
        "seed_adapter": str(residual),
        "adapter_out": str(vol_out),
        "max_steps": MAX_STEPS,
        "train_seed": TRAIN_SEED,
        "train_on_completions_only": True,
        "lora_r": SEED_RANK,
        "learning_rate": 1e-4,
        "zero_step": zero_step,
        "halo_image": HALO_ECR_IMAGE,
        "gpu": "H100",
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    volume.commit()
    return meta


@app.function(
    gpu="A10G",
    timeout=90 * 60,
    memory=32768,
    retries=2,
    volumes={"/mnt/halo": volume},
    image=score_image,
)
def sft_seed_four_way(user: str, base_model: str = "Qwen/Qwen3-0.6B") -> dict:
    """Residual-style four-way on the user's sft-seed adapter."""
    sys.path.insert(0, "/pkg")
    sys.path.insert(0, "/pkg/src")
    from halo_pers.eval.four_way import run_residual_candidate_four_way  # noqa: PLC0415
    from halo_pers.io import read_jsonl  # noqa: PLC0415

    vol_adapter = _sft_export_dir(user)
    report = vol_adapter / "four_way.json"
    if report.is_file():
        return json.loads(report.read_text())
    if not (MERGED_EXPORT / "config.json").is_file():
        raise FileNotFoundError(f"missing merged shared at {MERGED_EXPORT}")
    cases = [c for c in read_jsonl("/pkg/data/test.jsonl") if c.get("user") == user]
    four = run_residual_candidate_four_way(
        base_model=base_model,
        shared_adapter=SHARED_EXPORT,
        residual_adapter=vol_adapter,
        merged_shared=MERGED_EXPORT,
        cases=cases,
        random_dir=Path(f"/tmp/sft_seed_random_{user}"),
    )
    result = {
        "n_cases": len(cases),
        "arms": four["arms"],
        "four_way": four["four_way"],
        "cases": four["cases"],
    }
    report.write_text(json.dumps(result, indent=2) + "\n")
    volume.commit()
    return result


@app.function(timeout=360 * 60, volumes={"/mnt/halo": volume})
def sft_seed_both(base_model: str = "Qwen/Qwen3-0.6B") -> dict:
    out: dict = {
        "base_model": base_model,
        "recipe": "halo_sft_residual_seed",
        "max_steps": MAX_STEPS,
        "train_seed": TRAIN_SEED,
        "train_on_completions_only": True,
        "users": {},
    }
    for user in ("u1", "u2"):
        meta = sft_seed_train.remote(user, base_model)
        four = sft_seed_four_way.remote(user, base_model)
        out["users"][user] = {**meta, **four}
    volume.reload()
    VOLUME_REPORT.write_text(json.dumps(out, indent=2) + "\n")
    volume.commit()
    return out


def _summary_payload(result: dict) -> dict:
    summary: dict = {}
    for user, payload in result["users"].items():
        pref = {arm: payload["arms"][arm]["preferred"] for arm in ("baseline", "placebo", "candidate", "random")}
        by_slice = (payload.get("four_way") or {}).get("preferred_by_slice", {})
        cand_slice = (by_slice.get("candidate") or {}) if isinstance(by_slice, dict) else {}
        policy_pt = (cand_slice.get("policy_tradeoff") or {}).get("preferred")
        summary[user] = {
            "preferred": pref,
            "headline_preferred": float(pref["candidate"]),
            "policy_tradeoff_preferred": policy_pt,
            "preferred_by_slice": by_slice,
            "zero_step": payload.get("zero_step"),
            "adapter_out": payload.get("adapter_out"),
        }
    return summary


@app.local_entrypoint()
def main(from_volume: bool = False) -> None:
    for path in (CASES, DATA / "train_u1.jsonl", DATA / "train_u2.jsonl", LEAF_CFG, SEED_LAUNCHER):
        if not path.exists():
            raise SystemExit(f"missing {path}")
    if from_volume:
        result = json.loads(b"".join(volume.read_file(str(VOLUME_REPORT.relative_to("/mnt/halo")))))
    else:
        result = sft_seed_both.remote()
    LOCAL_REPORT.mkdir(parents=True, exist_ok=True)
    report_path = LOCAL_REPORT / "sft_seed_four_way.json"
    report_path.write_text(json.dumps(result, indent=2) + "\n")
    summary = _summary_payload(result)
    summary_path = LOCAL_REPORT / "sft_seed_four_way_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    sys.stdout.write(f"wrote {report_path}\n")
    sys.stdout.write(f"wrote {summary_path}\n")
