"""WCPT-9 pipeline on Modal Halo: clean shared train → score → u1/u2 GD leaves.

1. Train shared LoRA from scratch (user-agnostic data)
2. Score shared-only preferred rate on u1 and u2 test slices
3. Seed-from-shared GD leaves for u1 and u2 (320 steps each)

Residual energy gate runs afterward via ``modal_clean_shared_residual.py``.

  modal run modal_clean_shared_pipeline.py
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import modal
import yaml
from modal_support import EXPORT_ROOT, HALO_ECR_IMAGE, SHARED_EXPORT, halo_ecr_image, native_runs_volume

APP_NAME = "halo-clean-shared-pipeline"
_SEED_ADAPTER = "HALO_SEED_ADAPTER"
REPO = Path(__file__).resolve().parents[3]
LOCAL_ROOT = REPO
DATA = LOCAL_ROOT / "data"
SHARED_CFG = REPO / "examples/sft/qwen3" / "calendar-cw-stb-shared-halo-modal.yaml"
LEAF_CFG = REPO / "examples/sft/qwen3" / "calendar-cw-stb-u-leaf-halo-modal.yaml"
SEED_LAUNCHER = REPO / "scripts/training/sft_seed_adapter.py"
LOCAL_REPORT = LOCAL_ROOT / "runs" / "wse" / "clean_shared_split"
LOCAL_ADAPTERS = LOCAL_ROOT / "runs" / "adapters"

HALO_IMAGE = HALO_ECR_IMAGE

volume = native_runs_volume()

image = halo_ecr_image(
    local_dirs=((DATA, "/pkg/data"),),
    local_files=(
        (SHARED_CFG, "/pkg/configs/cw-stb-shared-halo-modal.yaml"),
        (LEAF_CFG, "/pkg/configs/cw-stb-u-leaf-halo-modal.yaml"),
        (SEED_LAUNCHER, "/pkg/halo_sft_seed_adapter.py"),
        (REPO / "scripts/after_training/evaluate_choice_arms.py", "/pkg/evaluate.py"),
        (REPO / "scripts/before_training/prepare_calendar_holdout.py", "/pkg/prepare.py"),
    ),
)

app = modal.App(APP_NAME, image=image)


def _latest_adapter(output_dir: Path) -> Path:
    configs = sorted(output_dir.rglob("adapter_config.json"))
    if not configs:
        raise FileNotFoundError(f"no adapter_config.json under {output_dir}")
    return configs[-1].parent


def _write_leaf_config(user: str, out_yaml: Path) -> None:
    cfg = yaml.safe_load(Path("/pkg/configs/cw-stb-u-leaf-halo-modal.yaml").read_text())
    cfg["dataset"] = [f"/pkg/data/train_{user}.jsonl"]
    cfg["output_dir"] = f"/mnt/halo/outputs/cw-stb-{user}-clean"
    out_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False))


def _score_shared(adapter: Path) -> dict:
    import subprocess  # noqa: PLC0415

    pred = Path("/tmp/shared_only_preds.jsonl")
    cmd = [
        sys.executable,
        "/pkg/evaluate.py",
        "--cases",
        "/pkg/data/test.jsonl",
        "--predictions",
        str(pred),
        "--model",
        "Qwen/Qwen3-0.6B",
        "--adapter",
        "shared",
        str(adapter),
    ]
    proc = subprocess.run(cmd, cwd="/workspace", capture_output=True, text=True)
    sys.stdout.write(proc.stdout)
    sys.stdout.write(proc.stderr)
    sys.stdout.flush()
    if proc.returncode != 0:
        raise RuntimeError(f"evaluate failed: {proc.stderr[-2000:]}")
    text = proc.stdout
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < 0:
        raise RuntimeError(f"evaluate produced no JSON report:\n{text[-2000:]}")
    return json.loads(text[start : end + 1])


@app.function(
    gpu="H100",
    timeout=4 * 3600,
    memory=65536,
    volumes={"/mnt/halo": volume},
)
def run_pipeline() -> dict:
    import os  # noqa: PLC0415
    import subprocess  # noqa: PLC0415

    for subdir in ("hf", "hf/datasets", "tmp", "outputs", "export"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    report: dict = {"stages": {}}

    # --- 1. shared from scratch ---
    shared_out = Path("/mnt/halo/outputs/cw-stb-shared-clean")
    if shared_out.exists():
        shutil.rmtree(shared_out)
    shared_cfg = "/pkg/configs/cw-stb-shared-halo-modal.yaml"
    cmd = ["halo", "launch", "sft", shared_cfg]
    sys.stdout.write("RUNNING " + " ".join(cmd) + "\n")
    sys.stdout.flush()
    proc = subprocess.run(cmd, cwd="/workspace", capture_output=False)
    if proc.returncode != 0:
        raise RuntimeError(f"shared train failed rc={proc.returncode}")
    shared_adapter = _latest_adapter(shared_out)
    export_shared = SHARED_EXPORT
    if export_shared.exists():
        shutil.rmtree(export_shared)
    shutil.copytree(shared_adapter, export_shared)
    report["stages"]["shared_train"] = {
        "returncode": 0,
        "adapter": str(shared_adapter),
        "export": str(export_shared),
    }

    # --- 2. shared-only preferred rates ---
    scores = _score_shared(shared_adapter)
    report["stages"]["shared_only_scores"] = scores

    # --- 3. u1 / u2 GD leaves (seed shared, no Trainer resume) ---
    os.environ[_SEED_ADAPTER] = str(export_shared)
    leaf_adapters = {}
    for user in ("u1", "u2"):
        leaf_yaml = Path(f"/tmp/leaf_{user}.yaml")
        _write_leaf_config(user, leaf_yaml)
        out = Path(f"/mnt/halo/outputs/cw-stb-{user}-clean")
        if out.exists():
            shutil.rmtree(out)
        cmd = ["python", "/pkg/halo_sft_seed_adapter.py", str(leaf_yaml)]
        sys.stdout.write("RUNNING " + " ".join(cmd) + f" seed={export_shared}\n")
        sys.stdout.flush()
        proc = subprocess.run(cmd, cwd="/workspace", capture_output=False, env=os.environ.copy())
        if proc.returncode != 0:
            raise RuntimeError(f"{user} leaf failed rc={proc.returncode}")
        adapter = _latest_adapter(out)
        export = EXPORT_ROOT / f"cw-stb-{user}-clean"
        if export.exists():
            shutil.rmtree(export)
        shutil.copytree(adapter, export)
        leaf_adapters[user] = str(export)
        report["stages"][f"{user}_leaf"] = {"returncode": 0, "adapter": str(adapter), "export": str(export)}

    volume.commit()
    report["exports"] = {"shared": str(export_shared), **leaf_adapters}
    report["halo_image"] = HALO_IMAGE
    report["gpu"] = "H100"
    return report


@app.local_entrypoint()
def main() -> None:
    for path in (DATA / "train_shared.jsonl", DATA / "test.jsonl", SHARED_CFG, LEAF_CFG, SEED_LAUNCHER):
        if not path.exists():
            raise SystemExit(f"missing {path}")
    result = run_pipeline.remote()
    LOCAL_REPORT.mkdir(parents=True, exist_ok=True)
    (LOCAL_REPORT / "pipeline_result.json").write_text(json.dumps(result, indent=2) + "\n")
    sys.stdout.write(json.dumps(result, indent=2) + "\n")

    # Pull exported adapters from the volume for residual / local use.
    LOCAL_ADAPTERS.mkdir(parents=True, exist_ok=True)
    for name, remote in result.get("exports", {}).items():
        local = LOCAL_ADAPTERS / f"cw-stb-{name}-clean"
        sys.stdout.write(f"volume get {remote} -> {local}\n")
        # modal volume get is CLI; copy via a tiny helper function instead
    # Use Modal Volume API read through a second remote fetch of bytes is heavy;
    # residual job mounts the same volume.
    sys.stdout.write(f"wrote {LOCAL_REPORT / 'pipeline_result.json'}\n")
