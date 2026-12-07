"""Halo-native u2 GD on Modal: Halo ECR image + seeded SFT (no Trainer resume).

Uses ``public.ecr.aws/whitecircle/halo:hopper-1.3.0`` on H100. Shared LoRA
weights seed the fresh PEFT wrap via ``restore_adapters``; optimizer and
schedule start from zero for a full 320-step u2 leaf.

  modal run modal_halo_native_u2_gd.py
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import modal

APP_NAME = "halo-native-u2-gd"
LOCAL_ROOT = Path(__file__).resolve().parent
SHARED = LOCAL_ROOT / "runs" / "adapters" / "cw-stb-shared-256"
U2_DATA = LOCAL_ROOT / "data" / "train_u2.jsonl"
CONFIG = LOCAL_ROOT / "configs" / "cw-stb-u2-halo-modal.yaml"
SEED_LAUNCHER = LOCAL_ROOT / "halo_sft_seed_adapter.py"
LOCAL_REPORT = LOCAL_ROOT / "runs" / "wse" / "halo_native_u2_gd"

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
SHARED_SRC = "/pkg/adapters/shared"
SEED_SCRIPT = "/pkg/halo_sft_seed_adapter.py"
CFG_REMOTE = "/pkg/configs/cw-stb-u2-halo-modal.yaml"

volume = modal.Volume.from_name("halo-native-runs", create_if_missing=True, version=2)

image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .run_commands(
        "pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'"
    )
    .env(
        {
            "HALO_IN_CONTAINER": "1",
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
            "HALO_SEED_ADAPTER": SHARED_SRC,
            "HALO_SFT_SCRIPT": "/workspace/scripts/training/sft.py",
        }
    )
    .add_local_file(str(CONFIG), remote_path=CFG_REMOTE)
    .add_local_file(str(U2_DATA), remote_path="/pkg/data/train_u2.jsonl")
    .add_local_file(str(SEED_LAUNCHER), remote_path=SEED_SCRIPT)
    .add_local_dir(str(SHARED), remote_path=SHARED_SRC)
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
    sys.stdout.write(f"HALO_SEED_ADAPTER={os.environ.get('HALO_SEED_ADAPTER')}\n")
    sys.stdout.flush()
    proc = subprocess.run(cmd, cwd="/workspace", capture_output=False)
    volume.commit()

    adapters = list(out.rglob("adapter_config.json")) if out.exists() else []
    return {
        "returncode": proc.returncode,
        "cmd": cmd,
        "config": CFG_REMOTE,
        "seed_adapter": os.environ.get("HALO_SEED_ADAPTER"),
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
