"""Theta tensor packing and the frozen decoder of a packed LoRA seed."""

from __future__ import annotations

import math
import os
from typing import Any

import torch
import torch.nn as nn
from openai import OpenAI
from sentence_transformers import SentenceTransformer

from halo.models.lora_factors import frobenius_norm_state

DEFAULT_THETA_REPO = "weightspacelabs/theta-200M"

DEFAULT_LAPE_EMBED_MODEL = "Qwen/Qwen3-Embedding-8B"

NEBIUS_EMBED_MODELS = frozenset({"Qwen/Qwen3-Embedding-8B"})

NEBIUS_BASE_URL = "https://api.tokenfactory.nebius.com/v1/"

NEBIUS_EMBED_BATCH = 32

LAPE_DIM = 512

THETA_TOKEN_SIZE = 256

THETA_PACK_MAX_ROW_WIDTH = 2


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


def should_transpose_for_theta(tensor: torch.Tensor) -> bool:
    """True when Theta's wide-row pack would pad almost every token.

    ``lora_B`` is ``(out, r)`` with ``r`` in (2, 256): wide mode emits one
    near-empty token per output row. Transposing to ``(r, out)`` matches
    ``lora_A`` density. Width ≤ ``THETA_PACK_MAX_ROW_WIDTH`` already uses
    Theta's dense flatten path; width ≥ token size is already dense per row.
    """
    if tensor.ndim != 2:
        return False
    rows, cols = int(tensor.shape[0]), int(tensor.shape[1])
    if cols <= THETA_PACK_MAX_ROW_WIDTH:
        return False
    if cols >= THETA_TOKEN_SIZE:
        return False
    return rows > cols


def packing_token_count(tensor: torch.Tensor) -> int:
    """Token count Theta would emit for one floating tensor (CPU, no model)."""
    flat = tensor.reshape(1 if tensor.ndim <= 1 else tensor.shape[0], -1)
    rows, cols = int(flat.shape[0]), int(flat.shape[1])
    if cols <= THETA_PACK_MAX_ROW_WIDTH:
        return math.ceil(flat.numel() / THETA_TOKEN_SIZE)
    tokens_per_row = math.ceil(cols / THETA_TOKEN_SIZE)
    return rows * tokens_per_row


def packing_density(tensor: torch.Tensor) -> float:
    tokens = packing_token_count(tensor)
    if tokens <= 0:
        return 0.0
    return float(tensor.numel()) / float(tokens * THETA_TOKEN_SIZE)


def pack_state_for_theta(
    state: dict[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], dict[str, bool]]:
    """Transpose skinny LoRA matrices so Theta's wide-row pack stays dense."""
    packed: dict[str, torch.Tensor] = {}
    transposed: dict[str, bool] = {}
    for key, tensor in state.items():
        flip = should_transpose_for_theta(tensor)
        transposed[key] = flip
        value = tensor.transpose(0, 1).contiguous() if flip else tensor.contiguous()
        packed[key] = value
    return packed, transposed


def unpack_state_from_theta(
    packed: dict[str, torch.Tensor],
    transposed: dict[str, bool],
) -> dict[str, torch.Tensor]:
    """Undo ``pack_state_for_theta`` after decode."""
    out: dict[str, torch.Tensor] = {}
    for key, tensor in packed.items():
        if transposed.get(key):
            out[key] = tensor.transpose(0, 1).contiguous()
        else:
            out[key] = tensor.contiguous()
    return out


def match_tensor_scales(
    reference: dict[str, torch.Tensor],
    candidate: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Rescale each decoded tensor to the seed's Frobenius norm (keep direction)."""
    out: dict[str, torch.Tensor] = {}
    for key, ref in reference.items():
        if key not in candidate:
            raise KeyError(f"decoded state missing key {key!r}")
        tensor = candidate[key].float()
        ref_f = ref.float()
        ref_norm = float(ref_f.norm())
        ten_norm = float(tensor.norm())
        if ref_norm > 0 and ten_norm > 0:
            tensor = tensor * (ref_norm / ten_norm)
        out[key] = tensor.contiguous()
    return out


def state_cosine(
    reference: dict[str, torch.Tensor],
    candidate: dict[str, torch.Tensor],
) -> float:
    dot = 0.0
    for key, ref in reference.items():
        if key not in candidate:
            raise KeyError(f"decoded state missing key {key!r}")
        dot += float((candidate[key].float() * ref.float()).sum())
    ref_n = frobenius_norm_state(reference)
    cand_n = frobenius_norm_state(candidate)
    if ref_n <= 0 or cand_n <= 0:
        return 0.0
    return dot / (ref_n * cand_n)


def packing_report(
    seed: dict[str, torch.Tensor],
    packed: dict[str, torch.Tensor],
    transposed: dict[str, bool],
) -> dict[str, Any]:
    before = sum(packing_token_count(t) for t in seed.values() if t.is_floating_point() and t.numel())
    after = sum(packing_token_count(t) for t in packed.values() if t.is_floating_point() and t.numel())
    n_flip = sum(1 for v in transposed.values() if v)
    dens_before = [packing_density(t) for t in seed.values() if t.is_floating_point() and t.numel()]
    dens_after = [packing_density(t) for t in packed.values() if t.is_floating_point() and t.numel()]
    return {
        "token_size": THETA_TOKEN_SIZE,
        "pack_max_row_width": THETA_PACK_MAX_ROW_WIDTH,
        "n_transposed": n_flip,
        "tokens_before": before,
        "tokens_after": after,
        "density_before_mean": (sum(dens_before) / len(dens_before)) if dens_before else 0.0,
        "density_after_mean": (sum(dens_after) / len(dens_after)) if dens_after else 0.0,
    }


def _embed_nebius(texts: list[str], model_id: str) -> list[list[float]]:
    api_key = os.environ.get("NEBIUS_API_KEY")
    if not api_key:
        raise RuntimeError(f"{model_id} LAPE is served by Nebius; set NEBIUS_API_KEY")
    client = OpenAI(base_url=NEBIUS_BASE_URL, api_key=api_key)
    vectors: list[list[float]] = []
    for start in range(0, len(texts), NEBIUS_EMBED_BATCH):
        chunk = texts[start : start + NEBIUS_EMBED_BATCH]
        response = client.embeddings.create(model=model_id, input=chunk)
        vectors.extend(item.embedding for item in sorted(response.data, key=lambda item: item.index))
    return vectors


def embed_texts(
    texts: list[str], *, model_id: str = DEFAULT_LAPE_EMBED_MODEL, device: str | None = None
) -> list[torch.Tensor]:
    """Embed strings to ≥512-d vectors (Theta normalizes the first 512), unnormalized."""
    if model_id in NEBIUS_EMBED_MODELS:
        vectors = _embed_nebius(texts, model_id)
    else:
        vectors = SentenceTransformer(model_id, device=device).encode(texts, normalize_embeddings=False)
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
    device: str | None = None,
) -> dict[str, torch.Tensor]:
    """LAPE dict: embed ``LAYER_PROMPT + name/shape`` per floating tensor.

    ``state`` must already be in the layout Theta will tokenize (post-pack).
    """
    from theta.lape import LAYER_PROMPT, layer_string  # noqa: PLC0415

    keys = [k for k, v in state.items() if v.is_floating_point() and v.numel()]
    if not keys:
        raise ValueError("adapter state has no floating-point tensors for LAPE")
    prompts = [LAYER_PROMPT + layer_string(k, tuple(state[k].shape)) for k in keys]
    vectors = embed_texts(prompts, model_id=embed_model, device=device)
    return dict(zip(keys, vectors, strict=True))


class ThetaLatentDecoder:
    """Frozen Theta as a differentiable map ``z → dec(z) / K`` in PEFT layout, with ``z0 = enc(K · seed)``."""

    def __init__(
        self,
        pipeline: Any,
        seed_state: dict[str, torch.Tensor],
        *,
        lape: dict[str, torch.Tensor],
        prescale: float,
        batch_size: int,
    ):
        if prescale <= 0:
            raise ValueError(f"prescale must be positive, got {prescale}")
        self.pipeline = pipeline
        self.prescale = prescale
        self.batch_size = batch_size
        self.lape = lape
        self.packed, self.transposed = pack_state_for_theta({k: v.float() * prescale for k, v in seed_state.items()})
        missing = sorted(set(self.packed) - set(lape))
        if missing:
            raise ValueError(f"LAPE missing packed keys {missing[:3]}; build it with build_lape on the packed seed")
        pipeline.model.requires_grad_(False)
        self.windows = pipeline.prepare_state(self.packed, lape)
        self.positions = torch.stack([w.pos for w in self.windows])
        self.signals = {name: torch.stack([w.signals[name] for w in self.windows]) for name in self.windows[0].signals}
        encoded = pipeline.encode(AdapterWeightModule(self.packed), lape=lape, batch_size=batch_size)
        self.z0 = torch.stack(encoded.latents).float().clone()
        with torch.no_grad():
            self.base = self.decode(self.z0)

    def decode(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        """``dec(z) / K`` unpacked to PEFT shapes; differentiable in ``z``."""
        from theta.windowing import Window, to_state_dict  # noqa: PLC0415

        tokens = self.pipeline.model.decode(z, self.positions, signals=self.signals, batch_size=z.shape[0])
        packed = to_state_dict(
            [Window(t, w.mask, w.pos) for t, w in zip(tokens, self.windows, strict=True)],
            self.packed,
            self.pipeline.tokenizer,
        )
        return {k: v / self.prescale for k, v in unpack_state_from_theta(packed, self.transposed).items()}

    def delta(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        """``(dec(z) − dec(z0)) / K``; exactly zero at ``z0`` on a deterministic decode."""
        decoded = self.decode(z)
        return {k: decoded[k] - self.base[k] for k in decoded}


def latent_shell_report(z: torch.Tensor) -> dict[str, float]:
    """Token L2 against ``sqrt(dim)``, the shell a unit-RMS code sits on."""
    flat = z.detach().float().reshape(-1, z.shape[-1])
    norms = flat.norm(dim=-1)
    radius = float(flat.shape[-1]) ** 0.5
    rel = (norms - radius).abs() / radius
    return {
        "radius": radius,
        "norm_mean": float(norms.mean()),
        "norm_max": float(norms.max()),
        "norm_min": float(norms.min()),
        "max_rel_dev": float(rel.max()),
        "frac_off_shell": float((rel > 0.01).float().mean()),
    }
