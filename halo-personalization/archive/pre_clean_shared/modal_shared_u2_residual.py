"""Modal: continue shared→u2 LoRA, then residual extract + energy gate.

Mirrors the u1 recipe (320 continue steps from ``cw-stb-shared-256``).

  modal run modal_shared_u2_residual.py
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import modal

APP_NAME = "halo-shared-u2-residual"
LOCAL_ROOT = Path(__file__).resolve().parent
SHARED = LOCAL_ROOT / "runs" / "adapters" / "cw-stb-shared-256"
U2_DATA = LOCAL_ROOT / "data" / "train_u2.jsonl"
CONTINUE = LOCAL_ROOT / "continue_lora_sft.py"
SRC = LOCAL_ROOT / "src"
LOCAL_U2_OUT = LOCAL_ROOT / "runs" / "adapters" / "cw-stb-u2-320"
LOCAL_REPORT = LOCAL_ROOT / "runs" / "wse" / "residual_u2_modal"

volume = modal.Volume.from_name("halo-pers-u2", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install(
        "torch",
        "transformers>=4.51.0",
        "peft",
        "accelerate",
        "safetensors",
        "huggingface_hub",
        "datasets",
        "trl",
    )
    .run_commands("git clone --depth 1 https://github.com/FiveTechSoft/weights.git /opt/wsp-weights")
    .env({"WSP_WEIGHTS_ROOT": "/opt/wsp-weights"})
    .add_local_dir(str(SRC), remote_path="/pkg/src")
    .add_local_dir(str(SHARED), remote_path="/pkg/adapters/shared")
    .add_local_file(str(U2_DATA), remote_path="/pkg/data/train_u2.jsonl")
    .add_local_file(str(CONTINUE), remote_path="/pkg/continue_lora_sft.py")
)

app = modal.App(APP_NAME, image=image)


@app.function(gpu="A10G", timeout=90 * 60, memory=32768, volumes={"/vol": volume})
def train_u2_and_residual(
    base_model: str = "Qwen/Qwen3-0.6B",
    max_steps: int = 320,
    rank: int = 8,
    gate_rank: int = 16,
    min_kept: float = 0.70,
) -> dict:
    import subprocess  # noqa: PLC0415

    sys.path.insert(0, "/pkg/src")
    from halo_pers.wsp.residual import export_residual_lora  # noqa: PLC0415

    u2_dir = Path("/vol/adapters/cw-stb-u2-320")
    if not (u2_dir / "adapter_config.json").is_file():
        work = Path("/tmp/u2_train")
        if work.exists():
            shutil.rmtree(work)
        subprocess.check_call(
            [
                sys.executable,
                "/pkg/continue_lora_sft.py",
                "--base",
                base_model,
                "--adapter",
                "/pkg/adapters/shared",
                "--data",
                "/pkg/data/train_u2.jsonl",
                "--output",
                str(work),
                "--max-steps",
                str(max_steps),
            ]
        )
        ckpt = work / f"checkpoint-{max_steps}"
        u2_dir.mkdir(parents=True, exist_ok=True)
        for name in ("adapter_config.json", "adapter_model.safetensors", "README.md"):
            src = ckpt / name
            if src.is_file():
                shutil.copy2(src, u2_dir / name)
        volume.commit()

    payload = export_residual_lora(
        base_model=base_model,
        shared_adapter="/pkg/adapters/shared",
        user_adapter=str(u2_dir),
        work_dir="/tmp/residual_u2",
        rank=rank,
        wsp_root=Path("/opt/wsp-weights"),
        min_kept_at=min_kept,
        gate_rank=gate_rank,
    )
    return {
        "user": "u2",
        "adapter_out": payload.get("adapter_out"),
        "u2_adapter": str(u2_dir),
        "verdict": payload.get("verdict"),
        "kept_weighted": payload.get("kept_weighted"),
        "kept_weighted_at": payload.get("kept_weighted_at"),
        "delta_norm": payload.get("delta_norm"),
        "gate": payload.get("gate"),
        "energy": payload.get("energy"),
        "rank": payload.get("rank"),
        "max_steps": max_steps,
    }


@app.local_entrypoint()
def main() -> None:
    if not SHARED.is_dir() or not U2_DATA.is_file():
        raise SystemExit(f"need {SHARED} and {U2_DATA}")
    result = train_u2_and_residual.remote()
    LOCAL_REPORT.mkdir(parents=True, exist_ok=True)
    report_path = LOCAL_REPORT / "energy_report.json"
    report_path.write_text(json.dumps(result, indent=2) + "\n")
    summary = {k: result[k] for k in result if k != "energy"}
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    sys.stdout.write(f"wrote {report_path}\n")
    sys.stdout.write(f"pull adapter with: modal volume get halo-pers-u2 /adapters/cw-stb-u2-320 {LOCAL_U2_OUT}\n")
