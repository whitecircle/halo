"""Wrap FiveTechSoft WSP-Lang `delta_to_lora` for PEFT LoRA donors.

Pipeline: base HF model + PEFT adapter → merge → truncated-SVD LoRA export + energy.json.
Uses the upstream `engine.lora_export` / `engine.weight_diff` code (no reimplementation).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

# .../halo-personalization/src/halo_pers/wsp → parents[3]=halo-personalization, [4]=halo-private
DEFAULT_WSP_ROOT = Path(__file__).resolve().parents[4] / "wsp-weights"


def _ensure_wsp(wsp_root: Path | None = None) -> Path:
    root = Path(wsp_root) if wsp_root else Path(__import__("os").environ.get("WSP_WEIGHTS_ROOT", DEFAULT_WSP_ROOT))
    if not (root / "engine" / "lora_export.py").is_file():
        raise FileNotFoundError(
            f"WSP-Lang engine not found at {root}; clone "
            "https://github.com/FiveTechSoft/weights and set WSP_WEIGHTS_ROOT"
        )
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def transfer_verdict(kept_weighted_at: dict[str, float], delta_norm: float | None = None) -> str:
    _ensure_wsp()
    from engine.wsplang import transfer_verdict as _tv  # noqa: PLC0415

    return _tv(kept_weighted_at, delta_norm)


def merge_peft_to_dir(
    *,
    base_model: str,
    adapter_path: Path | str,
    out_dir: Path | str,
    torch_dtype: str = "bfloat16",
) -> Path:
    """Merge PEFT LoRA into base and save HF weights (safetensors) for delta_to_lora."""
    import torch  # noqa: PLC0415
    from peft import PeftModel  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    out = Path(out_dir)
    if out.exists():
        raise FileExistsError(f"merge out exists (refusing overwrite): {out}")
    out.mkdir(parents=True)

    dtype = getattr(torch, torch_dtype)
    tok = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=dtype, trust_remote_code=True)
    model = PeftModel.from_pretrained(model, str(adapter_path))
    merged = model.merge_and_unload()
    merged.save_pretrained(out, safe_serialization=True)
    tok.save_pretrained(out)
    return out


def export_delta_lora(
    *,
    base_dir: Path | str,
    donor_dir: Path | str,
    out_dir: Path | str,
    rank: int = 16,
    wsp_root: Path | None = None,
) -> dict[str, Any]:
    """Run upstream truncated-SVD export: donor − base → PEFT adapter + energy.json."""
    _ensure_wsp(wsp_root)
    from engine import lora_export as le  # noqa: PLC0415
    from engine import weight_diff as wd  # noqa: PLC0415
    from engine.wsplang import transfer_verdict as _tv  # noqa: PLC0415

    base_p, donor_p, out_p = Path(base_dir), Path(donor_dir), Path(out_dir)
    if out_p.exists():
        raise FileExistsError(f"delta_to_lora out exists (refusing overwrite): {out_p}")

    base_r = wd.Renamed(wd.LocalSafetensors(base_p), wd.text_model_name)
    model_r = wd.Renamed(wd.LocalSafetensors(donor_p), wd.text_model_name)
    result = le.export_lora(base_r, model_r, rank, out_p, base_label=str(base_p))
    result["verdict"] = _tv(result["kept_weighted_at"], result["delta_norm"])
    result["base"] = str(base_p)
    result["donor"] = str(donor_p)
    (out_p / "halo_export_meta.json").write_text(json.dumps(result, indent=2))
    return result


def delta_to_lora_from_peft(
    *,
    base_model: str,
    adapter_path: Path | str,
    work_dir: Path | str,
    rank: int = 16,
    merge_dirname: str = "merged_donor",
    out_dirname: str | None = None,
    wsp_root: Path | None = None,
    keep_merged: bool = False,
) -> dict[str, Any]:
    """
    Full Halo path: PEFT adapter → merge beside work_dir → delta_to_lora adapter.

    Writes under work_dir; never overwrites existing out/.
    """
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    merged = work / merge_dirname
    out = work / (out_dirname or f"delta_lora_r{rank}")

    # Materialize base once under work/base if missing (HF cache also fine via snapshot).
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    base_dir = Path(snapshot_download(base_model, allow_patterns=["*.safetensors", "*.json", "*.txt", "tokenizer*"]))

    if not merged.exists():
        merge_peft_to_dir(base_model=base_model, adapter_path=adapter_path, out_dir=merged)

    result = export_delta_lora(base_dir=base_dir, donor_dir=merged, out_dir=out, rank=rank, wsp_root=wsp_root)
    result["merged_donor"] = str(merged)
    result["adapter_out"] = str(out)
    if not keep_merged:
        # Keep merged for audit by default on first runs; caller can delete.
        result["merged_kept"] = True
    return result
