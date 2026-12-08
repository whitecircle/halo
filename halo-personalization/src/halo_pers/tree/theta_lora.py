"""Theta weight-space autoencoder → PEFT AdapterPatch leaf (LoRA A/B).

Uses ``weightspacelabs/theta-200M`` (``wsl-theta``) to encode a seed LoRA
adapter, then decode with optional preference ``description`` conditioning.
Custom PEFT keys need explicit LAPE vectors (name+shape embeddings).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from halo_pers.tree.editor import USER_RULES

DEFAULT_THETA_REPO = "weightspacelabs/theta-200M"
DEFAULT_BASE_MODEL = "Qwen/Qwen3-0.6B"
# Local ≥512-d producer; WSL trains LAPE with Qwen3-Embedding-8B (OOD noted in meta).
DEFAULT_LAPE_EMBED_MODEL = "sentence-transformers/all-mpnet-base-v2"
LAPE_DIM = 512


class AdapterWeightModule(nn.Module):
    """Expose PEFT tensors under their exact state-dict keys for Theta."""

    def __init__(self, state: dict[str, torch.Tensor]):
        super().__init__()
        self._state = {k: v.detach().float().contiguous().cpu() for k, v in state.items()}

    def state_dict(self, *args: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
        return {k: v.clone() for k, v in self._state.items()}

    def load_state_dict(self, state_dict: dict[str, torch.Tensor], strict: bool = True):  # type: ignore[override]
        missing = [k for k in self._state if k not in state_dict]
        unexpected = [k for k in state_dict if k not in self._state]
        if strict and (missing or unexpected):
            raise RuntimeError(f"load_state_dict mismatch missing={missing[:3]} unexpected={unexpected[:3]}")
        for key, value in state_dict.items():
            if key in self._state:
                self._state[key] = value.detach().float().contiguous().cpu()
        return torch.nn.modules.module._IncompatibleKeys(missing, unexpected)


def load_adapter_state(adapter_dir: Path | str) -> dict[str, torch.Tensor]:
    from safetensors.torch import load_file  # noqa: PLC0415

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


def frobenius_norm_state(state: dict[str, torch.Tensor]) -> float:
    return math.sqrt(sum(float(t.float().pow(2).sum()) for t in state.values()))


def relative_frobenius_error(
    reference: dict[str, torch.Tensor],
    candidate: dict[str, torch.Tensor],
) -> float:
    num = 0.0
    den = 0.0
    for key, ref in reference.items():
        if key not in candidate:
            raise KeyError(f"decoded state missing key {key!r}")
        diff = candidate[key].float() - ref.float()
        num += float(diff.pow(2).sum())
        den += float(ref.float().pow(2).sum())
    if den <= 0:
        return 0.0
    return math.sqrt(num / den)


def embed_texts(texts: list[str], *, model_id: str = DEFAULT_LAPE_EMBED_MODEL) -> list[torch.Tensor]:
    """Embed strings to ≥512-d vectors (Theta normalizes the first 512)."""
    from sentence_transformers import SentenceTransformer  # noqa: PLC0415

    encoder = SentenceTransformer(model_id)
    vectors = encoder.encode(texts, normalize_embeddings=False)
    out: list[torch.Tensor] = []
    for row in vectors:
        tensor = torch.as_tensor(row, dtype=torch.float32).reshape(-1)
        if tensor.numel() < LAPE_DIM:
            # Repeat-pad so callers with short embedders still clear Theta's floor.
            reps = (LAPE_DIM + tensor.numel() - 1) // tensor.numel()
            tensor = tensor.repeat(reps)[:LAPE_DIM]
        out.append(tensor.contiguous())
    return out


def build_lape(
    state: dict[str, torch.Tensor],
    *,
    embed_model: str = DEFAULT_LAPE_EMBED_MODEL,
) -> dict[str, torch.Tensor]:
    """LAPE dict: embed ``LAYER_PROMPT + name/shape`` per floating tensor."""
    from theta.lape import LAYER_PROMPT, layer_string  # noqa: PLC0415

    keys = [k for k, v in state.items() if v.is_floating_point() and v.numel()]
    if not keys:
        raise ValueError("adapter state has no floating-point tensors for LAPE")
    prompts = [LAYER_PROMPT + layer_string(k, tuple(state[k].shape)) for k in keys]
    vectors = embed_texts(prompts, model_id=embed_model)
    return {key: vec for key, vec in zip(keys, vectors, strict=True)}


def write_theta_adapter(
    state: dict[str, torch.Tensor],
    *,
    out_dir: Path | str,
    adapter_config: dict[str, Any],
) -> Path:
    from safetensors.torch import save_file  # noqa: PLC0415

    out = Path(out_dir)
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    (out / "adapter_config.json").write_text(json.dumps(adapter_config, indent=2) + "\n")
    # Match seed dtypes when possible (bf16/fp16 adapters stay compact).
    packed = {k: v.contiguous() for k, v in state.items()}
    save_file(packed, str(out / "adapter_model.safetensors"))
    return out


def export_theta_lora(
    *,
    work_dir: Path | str,
    seed_adapter: Path | str,
    user: str | None = None,
    description: str | None = None,
    base_model: str = DEFAULT_BASE_MODEL,
    theta_repo: str = DEFAULT_THETA_REPO,
    embed_model: str = DEFAULT_LAPE_EMBED_MODEL,
    device: str = "cuda",
    batch_size: int = 8,
) -> dict[str, Any]:
    """Encode seed LoRA with Theta-200M, decode with preference description → PEFT leaf."""
    from theta import WeightSpacePipeline  # noqa: PLC0415

    if user is not None:
        if user not in USER_RULES:
            raise ValueError(f"unknown user {user!r}; expected one of {sorted(USER_RULES)}")
        description = description or USER_RULES[user]["description"]
    if description is None:
        raise ValueError("export_theta_lora needs user= or description=")

    seed = Path(seed_adapter)
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    out = work / "theta_leaf"

    seed_state = load_adapter_state(seed)
    adapter_config = load_adapter_config(seed)
    if base_model:
        adapter_config = {**adapter_config, "base_model_name_or_path": base_model}

    lape = build_lape(seed_state, embed_model=embed_model)
    desc_vec = embed_texts([description], model_id=embed_model)[0]

    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("Theta spike requires CUDA (no local GPU); run on Modal")

    pipeline = WeightSpacePipeline.from_pretrained(theta_repo).to(device)
    module = AdapterWeightModule(seed_state)
    encoded = pipeline.encode(module, lape=lape, batch_size=batch_size)
    decoded = pipeline.decode(encoded, lape=lape, description=desc_vec, batch_size=batch_size)
    decoded_state = {k: v.detach().cpu().contiguous() for k, v in decoded.state_dict.items()}

    # Cast back toward seed dtype for PEFT loaders.
    typed: dict[str, torch.Tensor] = {}
    for key, tensor in decoded_state.items():
        ref = seed_state[key]
        typed[key] = tensor.to(dtype=ref.dtype)

    write_theta_adapter(typed, out_dir=out, adapter_config=adapter_config)
    rel_err = relative_frobenius_error(seed_state, typed)
    delta_norm = frobenius_norm_state(typed)
    energy = {
        "delta_norm": delta_norm,
        "verdict": "theta",
        "kept_weighted": None,
        "kept_weighted_at": {},
        "rel_frobenius_vs_seed": rel_err,
    }
    gate = {
        "ok": True,
        "rank": adapter_config.get("r"),
        "min_kept": None,
        "kept": None,
        "reason": "theta_decoded",
    }
    payload = {
        "kind": "theta",
        "method": "theta",
        "base_model": base_model,
        "theta_repo": theta_repo,
        "embed_model": embed_model,
        "lape_note": "local embedder; WSL LAPE trained with Qwen3-Embedding-8B",
        "seed_adapter": str(seed),
        "user": user,
        "description": description,
        "adapter_out": str(out),
        "n_tensors": len(typed),
        "n_params": int(sum(t.numel() for t in typed.values())),
        "rel_frobenius_vs_seed": rel_err,
        "energy": energy,
        "gate": gate,
        "delta_norm": delta_norm,
    }
    (work / "theta_meta.json").write_text(json.dumps(payload, indent=2) + "\n")
    return payload
