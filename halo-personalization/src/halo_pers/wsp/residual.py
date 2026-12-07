"""Residual personalization: Δ = merge(user) − merge(shared) → LoRA + energy gate."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any

from halo_pers.wsp.delta_to_lora import export_delta_lora, merge_peft_to_dir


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
    import torch  # noqa: PLC0415
    from safetensors.torch import load_file  # noqa: PLC0415

    st = adapter_dir / "adapter_model.safetensors"
    if st.is_file():
        return load_file(str(st))
    bin_path = adapter_dir / "adapter_model.bin"
    if bin_path.is_file():
        return torch.load(bin_path, map_location="cpu")
    raise FileNotFoundError(f"no adapter weights in {adapter_dir}")


def frobenius_norm_lora(adapter_dir: Path | str) -> float:
    import torch  # noqa: PLC0415

    state = _lora_state(Path(adapter_dir))
    return math.sqrt(sum(float(torch.linalg.vector_norm(t.float()).item() ** 2) for t in state.values()))


def write_matched_random_lora(*, template_adapter: Path | str, out_dir: Path | str, seed: int = 0) -> Path:
    """Same PEFT shape as template; Gaussian noise scaled to template ||Δ||_F."""
    import torch  # noqa: PLC0415
    from safetensors.torch import save_file  # noqa: PLC0415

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
