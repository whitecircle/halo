"""Residual energy gate for clean-split shared→u1/u2 leaves (post-hoc).

Reads adapters from Modal volume ``halo-native-runs`` exports written by
``modal_clean_shared_pipeline.py``.

  modal run modal_clean_shared_residual.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import modal

APP_NAME = "halo-clean-shared-residual"
LOCAL_ROOT = Path(__file__).resolve().parent
SRC = LOCAL_ROOT / "src"
LOCAL_REPORT = LOCAL_ROOT / "runs" / "wse" / "clean_shared_split"

volume = modal.Volume.from_name("halo-native-runs", create_if_missing=True, version=2)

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
)

app = modal.App(APP_NAME, image=image)


@app.function(gpu="A10G", timeout=90 * 60, memory=32768, volumes={"/mnt/halo": volume})
def residual_both(
    base_model: str = "Qwen/Qwen3-0.6B",
    rank: int = 8,
    gate_rank: int = 16,
    min_kept: float = 0.70,
) -> dict:
    sys.path.insert(0, "/pkg/src")
    from halo_pers.wsp.residual import export_residual_lora  # noqa: PLC0415

    shared = Path("/mnt/halo/export/cw-stb-shared-clean")
    if not (shared / "adapter_config.json").is_file():
        raise FileNotFoundError(f"missing shared export at {shared}")

    out: dict = {"users": {}}
    for user in ("u1", "u2"):
        user_dir = Path(f"/mnt/halo/export/cw-stb-{user}-clean")
        if not (user_dir / "adapter_config.json").is_file():
            raise FileNotFoundError(f"missing {user} export at {user_dir}")
        payload = export_residual_lora(
            base_model=base_model,
            shared_adapter=str(shared),
            user_adapter=str(user_dir),
            work_dir=f"/tmp/residual_{user}",
            rank=rank,
            wsp_root=Path("/opt/wsp-weights"),
            min_kept_at=min_kept,
            gate_rank=gate_rank,
        )
        out["users"][user] = {
            "verdict": payload.get("verdict"),
            "kept_weighted": payload.get("kept_weighted"),
            "kept_weighted_at": payload.get("kept_weighted_at"),
            "delta_norm": payload.get("delta_norm"),
            "gate": payload.get("gate"),
            "energy": payload.get("energy"),
            "adapter_out": payload.get("adapter_out"),
            "rank": payload.get("rank"),
        }
    return out


@app.local_entrypoint()
def main() -> None:
    result = residual_both.remote()
    LOCAL_REPORT.mkdir(parents=True, exist_ok=True)
    path = LOCAL_REPORT / "residual_gate.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    sys.stdout.write(json.dumps(result, indent=2) + "\n")
    sys.stdout.write(f"wrote {path}\n")
