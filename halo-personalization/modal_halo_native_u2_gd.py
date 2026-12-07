"""Halo-native u2 GD on Modal: Halo ECR image + ``halo launch sft`` (single GPU).

Uses ``public.ecr.aws/whitecircle/halo:hopper-1.3.0`` on H100 (documented Modal
pairing). Remaps personalization data/adapters off ``/bucket`` onto ``/pkg``.

Continue-from-shared: Halo's resume gate requires ``trainer_state.json``. The
shared PEFT dir is PEFT-only, so this job copies it into a Halo-complete
adapter checkpoint under ``/mnt/halo/inputs/shared-resume`` with a minimal
``trainer_state.json`` (``global_step: 0``) and ``allow_optimizer_warm_restart``.
Adapters then restore through ``restore_adapters``.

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
LOCAL_REPORT = LOCAL_ROOT / "runs" / "wse" / "halo_native_u2_gd"

# Pinned release; ~45GB first pull, then cached on Modal.
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
SHARED_SRC = "/pkg/adapters/shared"
SHARED_RESUME = "/mnt/halo/inputs/shared-resume"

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
        }
    )
    .add_local_file(str(CONFIG), remote_path="/pkg/configs/cw-stb-u2-halo-modal.yaml")
    .add_local_file(str(U2_DATA), remote_path="/pkg/data/train_u2.jsonl")
    .add_local_dir(str(SHARED), remote_path=SHARED_SRC)
)

app = modal.App(APP_NAME, image=image)


def _wrap_shared_as_halo_resume(src: Path, dst: Path) -> None:
    """Copy PEFT-only shared adapters into a Halo-complete resume directory.

    Halo ``resolve_resume_checkpoint`` treats a path as complete only when
    ``trainer_state.json`` is present; adapter weights then reload via
    ``restore_adapters``. ``global_step: 0`` keeps ``max_steps: 320`` as a full
    leaf (same length as the debian continue-from-shared recipe).
    """
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        path = src / name
        if not path.is_file():
            raise FileNotFoundError(f"shared adapter missing {path}")
        shutil.copy2(path, dst / name)
    # transformers compare_trainer_and_checkpoint_args divides train_batch_size by n_gpu.
    state = {
        "epoch": 0.0,
        "global_step": 0,
        "max_steps": 320,
        "logging_steps": 1,
        "eval_steps": 500,
        "save_steps": 320,
        "train_batch_size": 1,
        "num_train_epochs": 1,
        "num_input_tokens_seen": 0,
        "total_flos": 0.0,
        "log_history": [],
        "best_metric": None,
        "best_model_checkpoint": None,
        "is_local_process_zero": True,
        "is_world_process_zero": True,
        "is_hyper_param_search": False,
    }
    (dst / "trainer_state.json").write_text(json.dumps(state, indent=2) + "\n")


@app.function(
    gpu="H100",
    timeout=3 * 3600,
    memory=65536,
    volumes={"/mnt/halo": volume},
)
def train_u2_gd() -> dict:
    import os  # noqa: PLC0415
    import subprocess  # noqa: PLC0415

    for subdir in ("hf", "hf/datasets", "tmp", "outputs", "inputs"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    _wrap_shared_as_halo_resume(Path(SHARED_SRC), Path(SHARED_RESUME))

    # Fresh leaf output so a prior failed attempt does not confuse resume auto-detect.
    out = Path("/mnt/halo/outputs/cw-stb-u2-halo")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    cfg = "/pkg/configs/cw-stb-u2-halo-modal.yaml"
    cmd = ["halo", "launch", "sft", cfg]
    sys.stdout.write("RUNNING " + " ".join(cmd) + "\n")
    sys.stdout.write(f"SHARED_RESUME={SHARED_RESUME} files={sorted(p.name for p in Path(SHARED_RESUME).iterdir())}\n")
    sys.stdout.flush()
    proc = subprocess.run(cmd, cwd="/workspace", capture_output=False)
    volume.commit()

    adapters = list(out.rglob("adapter_config.json")) if out.exists() else []
    return {
        "returncode": proc.returncode,
        "cmd": cmd,
        "config": cfg,
        "shared_resume": SHARED_RESUME,
        "shared_resume_files": sorted(p.name for p in Path(SHARED_RESUME).iterdir()),
        "output_dir": str(out),
        "adapter_configs": [str(p) for p in adapters],
        "halo_image": HALO_IMAGE,
        "gpu": "H100",
        "env_HF_HOME": os.environ.get("HF_HOME"),
    }


@app.local_entrypoint()
def main() -> None:
    for path in (SHARED, U2_DATA, CONFIG):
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
