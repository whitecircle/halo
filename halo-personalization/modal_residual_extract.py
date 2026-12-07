"""One-shot Modal job: shared→u1 residual LoRA + energy gate.

Run from this directory after ``modal token set`` (or env ``MODAL_TOKEN_ID`` /
``MODAL_TOKEN_SECRET``):

  modal run modal_residual_extract.py

Needs a GPU (A10G). Pulls Qwen/Qwen3-0.6B from the Hub and clones WSP-Lang into
the image. Adapters come from ``runs/adapters/`` in this package.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import modal

APP_NAME = "halo-residual-extract"
LOCAL_ROOT = Path(__file__).resolve().parent
SHARED = LOCAL_ROOT / "runs" / "adapters" / "cw-stb-shared-256"
USER = LOCAL_ROOT / "runs" / "adapters" / "cw-stb-u1-320"
SRC = LOCAL_ROOT / "src"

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
    )
    .run_commands("git clone --depth 1 https://github.com/FiveTechSoft/weights.git /opt/wsp-weights")
    .env({"WSP_WEIGHTS_ROOT": "/opt/wsp-weights"})
    .add_local_dir(str(SRC), remote_path="/pkg/src")
    .add_local_dir(str(SHARED), remote_path="/pkg/adapters/shared")
    .add_local_dir(str(USER), remote_path="/pkg/adapters/user")
)

app = modal.App(APP_NAME, image=image)


@app.function(gpu="A10G", timeout=45 * 60, memory=32768)
def residual_extract(
    base_model: str = "Qwen/Qwen3-0.6B",
    rank: int = 8,
    gate_rank: int = 16,
    min_kept: float = 0.70,
) -> dict:
    # Remote image only: halo_pers is mounted under /pkg/src.
    sys.path.insert(0, "/pkg/src")
    from halo_pers.wsp.residual import export_residual_lora  # noqa: PLC0415

    work = Path("/tmp/residual_u1")
    payload = export_residual_lora(
        base_model=base_model,
        shared_adapter="/pkg/adapters/shared",
        user_adapter="/pkg/adapters/user",
        work_dir=work,
        rank=rank,
        wsp_root=Path("/opt/wsp-weights"),
        min_kept_at=min_kept,
        gate_rank=gate_rank,
    )
    energy_path = Path(payload["adapter_out"]) / "energy.json"
    spectrum = json.loads(energy_path.read_text()) if energy_path.is_file() else None
    return {
        "adapter_out": payload.get("adapter_out"),
        "verdict": payload.get("verdict"),
        "kept_weighted": payload.get("kept_weighted"),
        "kept_weighted_at": payload.get("kept_weighted_at"),
        "delta_norm": payload.get("delta_norm"),
        "gate": payload.get("gate"),
        "energy": payload.get("energy"),
        "spectrum_keys": len(spectrum) if isinstance(spectrum, dict) else 0,
        "rank": payload.get("rank"),
    }


@app.local_entrypoint()
def main() -> None:
    if not SHARED.is_dir() or not USER.is_dir():
        raise SystemExit(f"missing adapters under {SHARED} or {USER}")
    result = residual_extract.remote()
    report = json.dumps(result, indent=2)
    out = LOCAL_ROOT / "runs" / "wse" / "residual_u1_modal"
    out.mkdir(parents=True, exist_ok=True)
    report_path = out / "energy_report.json"
    report_path.write_text(report)
    sys.stdout.write(report + "\n")
    sys.stdout.write(f"wrote {report_path}\n")
