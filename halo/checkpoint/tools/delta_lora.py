"""Truncated-SVD LoRA of a weight difference, plus PEFT directory reads and writes."""

from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import snapshot_download
from peft import PeftModel
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_WSP_ROOT = Path(__file__).resolve().parents[3] / "wsp-weights"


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


def energy_gate(energy: dict[str, Any], *, rank: int = 16, min_kept: float = 0.70) -> dict[str, Any]:
    kept = (energy.get("kept_weighted_at") or {}).get(str(rank))
    if kept is None:
        return {"ok": False, "rank": rank, "min_kept": min_kept, "kept": None, "reason": "missing"}
    kept_f = float(kept)
    ok = kept_f >= min_kept
    return {
        "ok": ok,
        "rank": rank,
        "min_kept": min_kept,
        "kept": kept_f,
        "reason": "pass" if ok else f"kept {kept_f:.4f} < {min_kept}",
    }


def residual_gate_fields(payload: dict[str, Any]) -> dict[str, Any]:
    """Compact residual report used by Modal / CLI entrypoints."""
    return {
        "verdict": payload.get("verdict"),
        "kept_weighted": payload.get("kept_weighted"),
        "kept_weighted_at": payload.get("kept_weighted_at"),
        "delta_norm": payload.get("delta_norm"),
        "gate": payload.get("gate"),
        "energy": payload.get("energy"),
        "adapter_out": payload.get("adapter_out"),
        "rank": payload.get("rank"),
    }


def export_residual_lora(
    *,
    base_model: str,
    shared_adapter: Path | str,
    user_adapter: Path | str,
    work_dir: Path | str,
    rank: int = 8,
    wsp_root: Path | None = None,
    torch_dtype: str = "bfloat16",
    min_kept_at: float = 0.70,
    gate_rank: int = 16,
) -> dict[str, Any]:
    """Merge shared + user, then delta_to_lora(donor=user, base=shared). No overwrite."""
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    shared_m, user_m = work / "merged_shared", work / "merged_user"
    out = work / f"residual_r{rank}"

    if not shared_m.exists():
        merge_peft_to_dir(
            base_model=base_model, adapter_path=shared_adapter, out_dir=shared_m, torch_dtype=torch_dtype
        )
    if not user_m.exists():
        merge_peft_to_dir(base_model=base_model, adapter_path=user_adapter, out_dir=user_m, torch_dtype=torch_dtype)

    result = export_delta_lora(base_dir=shared_m, donor_dir=user_m, out_dir=out, rank=rank, wsp_root=wsp_root)
    # Upstream energy.json is per-matrix spectra; the gate reads the export summary.
    summary = {
        "kept_weighted_at": result.get("kept_weighted_at") or {},
        "kept_weighted": result.get("kept_weighted"),
        "delta_norm": result.get("delta_norm"),
        "verdict": result.get("verdict"),
    }
    gate = energy_gate(summary, rank=gate_rank, min_kept=min_kept_at)
    payload = {
        **result,
        "kind": "residual",
        "base_model": base_model,
        "shared_adapter": str(shared_adapter),
        "user_adapter": str(user_adapter),
        "merged_shared": str(shared_m),
        "merged_user": str(user_m),
        "adapter_out": str(out),
        "energy": summary,
        "gate": gate,
    }
    (work / "residual_meta.json").write_text(json.dumps(payload, indent=2))
    return payload


def _lora_state(adapter_dir: Path) -> dict:
    st = adapter_dir / "adapter_model.safetensors"
    if st.is_file():
        return load_file(str(st))
    bin_path = adapter_dir / "adapter_model.bin"
    if bin_path.is_file():
        return torch.load(bin_path, map_location="cpu")
    raise FileNotFoundError(f"no adapter weights in {adapter_dir}")


def frobenius_norm_lora(adapter_dir: Path | str) -> float:
    state = _lora_state(Path(adapter_dir))
    return math.sqrt(sum(float(torch.linalg.vector_norm(t.float()).item() ** 2) for t in state.values()))


def write_matched_random_lora(*, template_adapter: Path | str, out_dir: Path | str, seed: int = 0) -> Path:
    """Same PEFT shape as template; Gaussian noise scaled to template ||Δ||_F."""
    src, out = Path(template_adapter), Path(out_dir)
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    for name in ("adapter_config.json", "README.md"):
        if (src / name).is_file():
            shutil.copy2(src / name, out / name)

    state = _lora_state(src)
    target = frobenius_norm_lora(src)
    g = torch.Generator().manual_seed(seed)
    noise = {k: torch.randn(v.shape, generator=g, dtype=torch.float32) for k, v in state.items()}
    cur = math.sqrt(sum(float(t.pow(2).sum()) for t in noise.values()))
    scale = (target / cur) if cur else 0.0
    save_file({k: (v * scale).to(state[k].dtype) for k, v in noise.items()}, str(out / "adapter_model.safetensors"))
    return out


def load_adapter_state(adapter_dir: Path | str) -> dict[str, torch.Tensor]:
    path = Path(adapter_dir)
    st = path / "adapter_model.safetensors"
    if st.is_file():
        return dict(load_file(str(st)))
    bin_path = path / "adapter_model.bin"
    if bin_path.is_file():
        raw = torch.load(bin_path, map_location="cpu", weights_only=False)
        if not isinstance(raw, dict):
            raise ValueError(f"unexpected adapter bin payload in {bin_path}")
        return {k: v for k, v in raw.items() if torch.is_tensor(v)}
    raise FileNotFoundError(f"no adapter weights in {path}")


def load_adapter_config(adapter_dir: Path | str) -> dict[str, Any]:
    path = Path(adapter_dir) / "adapter_config.json"
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text())


def write_theta_adapter(
    state: dict[str, torch.Tensor],
    *,
    out_dir: Path | str,
    adapter_config: dict[str, Any],
    overwrite: bool = False,
) -> Path:
    out = Path(out_dir)
    if out.exists():
        if not overwrite:
            raise FileExistsError(out)
        for name in ("adapter_model.safetensors", "adapter_model.bin", "adapter_config.json"):
            path = out / name
            if path.is_file():
                path.unlink()
    else:
        out.mkdir(parents=True)
    (out / "adapter_config.json").write_text(json.dumps(adapter_config, indent=2) + "\n")
    # Match seed dtypes when possible (bf16/fp16 adapters stay compact).
    packed = {k: v.contiguous() for k, v in state.items()}
    save_file(packed, str(out / "adapter_model.safetensors"))
    return out
