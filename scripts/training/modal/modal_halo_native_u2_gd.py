"""Halo-native u2 GD on Modal: Halo ECR image + seeded SFT (no Trainer resume).

Single-leaf debug launcher. Prefer ``modal_clean_shared_pipeline.py`` for the
full shared→u1/u2 clean-split train. Uses ``halo:hopper-1.3.0`` on H100; shared
LoRA seeds a fresh PEFT wrap via ``restore_adapters``.

  modal run modal_halo_native_u2_gd.py
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import modal
from modal_support import HALO_ECR_IMAGE, halo_ecr_image, native_runs_volume

APP_NAME = "halo-native-u2-gd"
REPO = Path(__file__).resolve().parents[3]
LOCAL_ROOT = REPO
SHARED = LOCAL_ROOT / "runs" / "adapters" / "cw-stb-shared-256"
U2_DATA = LOCAL_ROOT / "data" / "train_u2.jsonl"
CONFIG = REPO / "examples/sft/qwen3" / "calendar-cw-stb-u2-halo-modal.yaml"
SEED_LAUNCHER = REPO / "scripts/training/sft_seed_adapter.py"
LOCAL_REPORT = LOCAL_ROOT / "runs" / "wse" / "halo_native_u2_gd"

HALO_IMAGE = HALO_ECR_IMAGE
SHARED_SRC = "/pkg/adapters/shared"
SEED_SCRIPT = "/pkg/halo_sft_seed_adapter.py"
CFG_REMOTE = "/pkg/configs/cw-stb-u2-halo-modal.yaml"

volume = native_runs_volume()

image = halo_ecr_image(
    pythonpath="/workspace",
    extra_env={"HALO_SEED_ADAPTER": SHARED_SRC},
    local_dirs=((SHARED, SHARED_SRC),),
    local_files=(
        (CONFIG, CFG_REMOTE),
        (U2_DATA, "/pkg/data/train_u2.jsonl"),
        (SEED_LAUNCHER, SEED_SCRIPT),
    ),
)

app = modal.App(APP_NAME, image=image)


@app.function(
    gpu="H100",
    timeout=3 * 3600,
    memory=65536,
    volumes={"/mnt/halo": volume},
)
def train_u2_gd() -> dict:
    import os  # noqa: PLC0415
    import subprocess  # noqa: PLC0415

    for subdir in ("hf", "hf/datasets", "tmp", "outputs"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    out = Path("/mnt/halo/outputs/cw-stb-u2-halo")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    cmd = ["python", SEED_SCRIPT, CFG_REMOTE]
    sys.stdout.write("RUNNING " + " ".join(cmd) + "\n")
    from halo.env import env_str  # noqa: PLC0415

    seed_adapter = env_str("HALO_SEED_ADAPTER")
    sys.stdout.write(f"HALO_SEED_ADAPTER={seed_adapter}\n")
    sys.stdout.flush()
    proc = subprocess.run(cmd, cwd="/workspace", capture_output=False)
    volume.commit()

    adapters = list(out.rglob("adapter_config.json")) if out.exists() else []
    return {
        "returncode": proc.returncode,
        "cmd": cmd,
        "config": CFG_REMOTE,
        "seed_adapter": seed_adapter,
        "resume_from_checkpoint": None,
        "output_dir": str(out),
        "adapter_configs": [str(p) for p in adapters],
        "halo_image": HALO_IMAGE,
        "gpu": "H100",
        "env_HF_HOME": os.environ.get("HF_HOME"),
    }


@app.local_entrypoint()
def main() -> None:
    for path in (SHARED, U2_DATA, CONFIG, SEED_LAUNCHER):
        if not path.exists():
            raise SystemExit(f"missing {path}")
    result = train_u2_gd.remote()
    LOCAL_REPORT.mkdir(parents=True, exist_ok=True)
    report = LOCAL_REPORT / "launch_result.json"
    report.write_text(json.dumps(result, indent=2) + "\n")
    sys.stdout.write(json.dumps(result, indent=2) + "\n")
    sys.stdout.write(f"wrote {report}\n")
    if result.get("returncode") != 0:
        raise SystemExit(result["returncode"])
