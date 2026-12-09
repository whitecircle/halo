"""Theta weight-space autoencoder → PEFT AdapterPatch leaf (LoRA A/B).

Uses ``weightspacelabs/theta-200M`` (``wsl-theta``) to encode a seed LoRA
adapter, then decode it back. Custom PEFT keys need explicit LAPE vectors.

Theta tokenizes each floating tensor as rows of width ``tokensize`` (256). Rows
narrower than that are zero-padded per row when width > ``PACK_MAX_ROW_WIDTH``
(2). PEFT ``lora_B`` is ``(out, r)`` with ``r=8``, so naive packing yields ~3%
dense tokens and destroys reconstruction. This module transposes skinny
matrices before encode and transposes back after decode.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from halo_pers.tree.editor import DEFAULT_BASE_MODEL, USER_RULES, frobenius_norm_state, lora_delta_norm
from halo_pers.tree.gd import GD_LR, GD_MAX_STEPS, GD_SEED, train_gd_leaf

DEFAULT_THETA_REPO = "weightspacelabs/theta-200M"
# Theta's ``lape_config.json`` pins the 8B producer; the 0.6B model is a different
# embedding space, not a prefix of it. The 8B model is served remotely.
DEFAULT_LAPE_EMBED_MODEL = "Qwen/Qwen3-Embedding-8B"
NEBIUS_EMBED_MODELS = frozenset({"Qwen/Qwen3-Embedding-8B"})
NEBIUS_BASE_URL = "https://api.tokenfactory.nebius.com/v1/"
NEBIUS_EMBED_BATCH = 32
LAPE_DIM = 512
# Mirror ``theta.tokenizer`` (wsl-theta 1.0.1) so packing tests run without CUDA Theta.
THETA_TOKEN_SIZE = 256
THETA_PACK_MAX_ROW_WIDTH = 2
DEFAULT_REFINE_STEPS = 50
DEFAULT_REFINE_LR = 0.05
# The roundtrip SFT polish runs the GD leaf's budget.
DEFAULT_PREFERRED_STEPS = GD_MAX_STEPS
DEFAULT_PREFERRED_PASSES = 4
DEFAULT_PREFERRED_LR = GD_LR
DEFAULT_PREFERRED_SEED = GD_SEED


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
    from openai import OpenAI  # noqa: PLC0415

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


def embed_texts(texts: list[str], *, model_id: str = DEFAULT_LAPE_EMBED_MODEL) -> list[torch.Tensor]:
    """Embed strings to ≥512-d vectors (Theta normalizes the first 512), unnormalized."""
    if model_id in NEBIUS_EMBED_MODELS:
        vectors = _embed_nebius(texts, model_id)
    else:
        from sentence_transformers import SentenceTransformer  # noqa: PLC0415

        vectors = SentenceTransformer(model_id).encode(texts, normalize_embeddings=False)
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
    """LAPE dict: embed ``LAYER_PROMPT + name/shape`` per floating tensor.

    ``state`` must already be in the layout Theta will tokenize (post-pack).
    """
    from theta.lape import LAYER_PROMPT, layer_string  # noqa: PLC0415

    keys = [k for k, v in state.items() if v.is_floating_point() and v.numel()]
    if not keys:
        raise ValueError("adapter state has no floating-point tensors for LAPE")
    prompts = [LAYER_PROMPT + layer_string(k, tuple(state[k].shape)) for k in keys]
    vectors = embed_texts(prompts, model_id=embed_model)
    return dict(zip(keys, vectors, strict=True))


def write_theta_adapter(
    state: dict[str, torch.Tensor],
    *,
    out_dir: Path | str,
    adapter_config: dict[str, Any],
    overwrite: bool = False,
) -> Path:
    from safetensors.torch import save_file  # noqa: PLC0415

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


def _release_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def encode_decode_state(
    pipeline: Any,
    state: dict[str, torch.Tensor],
    *,
    lape: dict[str, torch.Tensor],
    description: torch.Tensor | None,
    transposed: dict[str, bool],
    shape_reference: dict[str, torch.Tensor],
    scale_reference: dict[str, torch.Tensor] | None = None,
    batch_size: int,
    refine_steps: int = 0,
    refine_lr: float = DEFAULT_REFINE_LR,
) -> dict[str, torch.Tensor]:
    """Pack → encode → optional recon refine → decode → unpack → scale-match.

    ``lape`` must match the packed layout (same keys/shapes as ``pack_state_for_theta``).
    ``transposed`` is the flag map from that pack of the seed / current PEFT state.
    Scale-match uses ``scale_reference`` when set (preference-polished norms on
    feedback passes); otherwise ``shape_reference``.
    """
    packed_state, flags = pack_state_for_theta(state)
    if flags != transposed:
        # Feedback passes must keep the seed's transpose map so LAPE keys/shapes stay valid.
        packed_state = {}
        for key, tensor in state.items():
            flip = bool(transposed.get(key))
            packed_state[key] = tensor.transpose(0, 1).contiguous() if flip else tensor.contiguous()
    module = AdapterWeightModule(packed_state)
    encoded = pipeline.encode(module, lape=lape, batch_size=batch_size)
    if refine_steps > 0:
        encoded = refine_latents(
            pipeline,
            encoded,
            lape=lape,
            description=description,
            steps=refine_steps,
            lr=refine_lr,
            windows_per_batch=batch_size,
        )
    decoded = pipeline.decode(encoded, lape=lape, description=description, batch_size=batch_size)
    decoded_packed = {k: v.detach().cpu().contiguous() for k, v in decoded.state_dict.items()}
    decoded_state = unpack_state_from_theta(decoded_packed, transposed)
    for key, tensor in decoded_state.items():
        ref = shape_reference[key]
        if tuple(tensor.shape) != tuple(ref.shape):
            raise RuntimeError(f"decoded shape mismatch for {key}: got {tuple(tensor.shape)} want {tuple(ref.shape)}")
    scale_src = scale_reference if scale_reference is not None else shape_reference
    scaled = match_tensor_scales(scale_src, decoded_state)
    return {key: scaled[key].to(dtype=shape_reference[key].dtype) for key in scaled}


def preferred_multipass_through_theta(
    *,
    pipeline: Any,
    initial_state: dict[str, torch.Tensor],
    adapter_config: dict[str, Any],
    work_dir: Path,
    merged_shared: Path | str,
    train_data: Path | str,
    lape: dict[str, torch.Tensor],
    description: torch.Tensor | None,
    transposed: dict[str, bool],
    seed_state: dict[str, torch.Tensor],
    preferred_steps: int,
    preferred_passes: int,
    preferred_lr: float,
    preferred_seed: int,
    batch_size: int,
    device: str,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Preference SFT on the decoded residual, re-encoded through Theta between passes.

    Total SFT steps match the GD leaf budget. Each non-final pass projects the
    polished adapter back through the frozen hypernet (encode/decode).
    """
    if preferred_steps <= 0:
        raise ValueError("preferred_multipass_through_theta needs preferred_steps > 0")
    if preferred_passes <= 0:
        raise ValueError("preferred_multipass_through_theta needs preferred_passes > 0")

    steps_base, rem = divmod(preferred_steps, preferred_passes)
    if steps_base <= 0 and rem <= 0:
        raise ValueError("preferred_steps too small for the requested pass count")

    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    current = work / "theta_init"
    write_theta_adapter(initial_state, out_dir=current, adapter_config=adapter_config, overwrite=True)

    pass_logs: list[dict[str, Any]] = []
    for pass_i in range(preferred_passes):
        n_steps = steps_base + (rem if pass_i == preferred_passes - 1 else 0)
        if n_steps <= 0:
            continue
        # Free Theta activations before loading the LM + residual for SFT.
        pipeline.model.to("cpu")
        _release_cuda()
        polished = train_gd_leaf(
            base_model=str(merged_shared),
            parent_adapter=current,
            train_data=train_data,
            out_dir=work / f"pref_gd_pass_{pass_i}",
            max_steps=n_steps,
            lr=preferred_lr,
            seed=preferred_seed + pass_i,
        )
        polished_state = load_adapter_state(polished)
        rel_vs_seed = relative_frobenius_error(seed_state, polished_state)
        cos_vs_seed = state_cosine(seed_state, polished_state)
        entry = {
            "pass": pass_i,
            "sft_steps": n_steps,
            "adapter": str(polished),
            "rel_frobenius_vs_seed": rel_vs_seed,
            "cosine_vs_seed": cos_vs_seed,
            "hypernet_feedback": pass_i < preferred_passes - 1,
        }
        if pass_i < preferred_passes - 1:
            pipeline.model.to(device)
            _release_cuda()
            # No recon refine on feedback passes: preference GD already moved weights.
            roundtripped = encode_decode_state(
                pipeline,
                polished_state,
                lape=lape,
                description=description,
                transposed=transposed,
                shape_reference=seed_state,
                scale_reference=polished_state,
                batch_size=batch_size,
                refine_steps=0,
            )
            current = work / f"theta_feedback_{pass_i}"
            write_theta_adapter(roundtripped, out_dir=current, adapter_config=adapter_config, overwrite=True)
            entry["feedback_adapter"] = str(current)
            entry["rel_frobenius_after_feedback"] = relative_frobenius_error(seed_state, roundtripped)
            entry["cosine_after_feedback"] = state_cosine(seed_state, roundtripped)
        else:
            current = polished
        pass_logs.append(entry)

    final_state = load_adapter_state(current)
    meta = {
        "preferred_steps": preferred_steps,
        "preferred_passes": preferred_passes,
        "preferred_lr": preferred_lr,
        "merged_shared": str(merged_shared),
        "train_data": str(train_data),
        "final_adapter": str(current),
        "passes": pass_logs,
    }
    return final_state, meta


def refine_latents(
    pipeline: Any,
    encoded: Any,
    *,
    lape: dict[str, torch.Tensor],
    description: torch.Tensor | None,
    steps: int,
    lr: float = DEFAULT_REFINE_LR,
    windows_per_batch: int = 8,
) -> Any:
    """Adam-refine encoder latents toward the packed seed tokens (Theta frozen)."""
    from theta import EncodedModel  # noqa: PLC0415

    if steps <= 0:
        return encoded

    device = next(pipeline.model.parameters()).device
    windows = pipeline.prepare_state(encoded.state_dict, lape, description)
    refined: list[torch.Tensor] = []
    pipeline.model.requires_grad_(False)

    for start in range(0, len(windows), windows_per_batch):
        batch = windows[start : start + windows_per_batch]
        # batch_decode returns CPU weights; keep targets on CPU (WSL refine notebook).
        tokens = torch.stack([window.tokens for window in batch]).float()
        mask = torch.stack([window.mask for window in batch])
        positions = torch.stack([window.pos for window in batch])
        signals = {name: torch.stack([window.signals[name] for window in batch]) for name in batch[0].signals}
        z = (
            torch.stack([latent.float() for latent in encoded.latents[start : start + windows_per_batch]])
            .to(device)
            .requires_grad_()
        )
        optimizer = torch.optim.Adam([z], lr=lr)
        for _ in range(steps):
            decoded = pipeline.model.decode(z, positions, signals=signals)
            denom = ((tokens**2) * mask).sum((1, 2)).clamp_min(1e-8)
            errors = ((decoded - tokens) ** 2 * mask).sum((1, 2)) / denom
            loss = errors.sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        refined.extend(z.detach().cpu().unbind(0))

    return EncodedModel(latents=refined, state_dict=encoded.state_dict)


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
    condition_on_description: bool = True,
    refine_steps: int = DEFAULT_REFINE_STEPS,
    refine_lr: float = DEFAULT_REFINE_LR,
    preferred_steps: int = DEFAULT_PREFERRED_STEPS,
    preferred_passes: int = DEFAULT_PREFERRED_PASSES,
    preferred_lr: float = DEFAULT_PREFERRED_LR,
    preferred_seed: int = DEFAULT_PREFERRED_SEED,
    merged_shared: Path | str | None = None,
    train_data: Path | str | None = None,
) -> dict[str, Any]:
    """Encode seed LoRA with Theta-200M and decode back to a PEFT leaf.

    Packs skinny ``lora_B`` for dense tokens, builds LAPE on the packed shapes,
    optionally Adam-refines latents (recon MSE), then unpacks to PEFT layout.
    When ``preferred_steps > 0``, refines the decoded residual against the GD
    leaf preference SFT objective (~320 steps) with multi-pass Theta re-encode
    feedback. Description conditioning defaults on for the clean full-stack path
    (preference text via LAPE AdaLN); set ``condition_on_description=False`` for
    an unconditional roundtrip of a seed that already carries the preference.
    """
    from theta import WeightSpacePipeline  # noqa: PLC0415

    if user is not None:
        if user not in USER_RULES:
            raise ValueError(f"unknown user {user!r}; expected one of {sorted(USER_RULES)}")
        description = description or USER_RULES[user]["description"]
    if description is None and condition_on_description:
        raise ValueError("export_theta_lora needs user= or description= when conditioning")
    if description is None and user is None:
        # Identity roundtrip still needs a stable work label in meta.
        description = ""
    if preferred_steps > 0 and (merged_shared is None or train_data is None):
        raise ValueError("export_theta_lora preferred polish needs merged_shared= and train_data=")
    if preferred_steps > 0:
        assert merged_shared is not None and train_data is not None

    seed = Path(seed_adapter)
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    out = work / "theta_leaf"

    seed_state = load_adapter_state(seed)
    adapter_config = load_adapter_config(seed)
    if base_model:
        adapter_config = {**adapter_config, "base_model_name_or_path": base_model}

    packed_state, transposed = pack_state_for_theta(seed_state)
    pack_meta = packing_report(seed_state, packed_state, transposed)
    lape = build_lape(packed_state, embed_model=embed_model)
    desc_vec = None
    if condition_on_description:
        desc_vec = embed_texts([description], model_id=embed_model)[0]

    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("Theta spike requires CUDA (no local GPU); run on Modal")

    pipeline = WeightSpacePipeline.from_pretrained(theta_repo).to(device)
    module = AdapterWeightModule(packed_state)
    encoded = pipeline.encode(module, lape=lape, batch_size=batch_size)
    if refine_steps > 0:
        encoded = refine_latents(
            pipeline,
            encoded,
            lape=lape,
            description=desc_vec,
            steps=refine_steps,
            lr=refine_lr,
            windows_per_batch=batch_size,
        )
    decoded = pipeline.decode(encoded, lape=lape, description=desc_vec, batch_size=batch_size)
    decoded_packed = {k: v.detach().cpu().contiguous() for k, v in decoded.state_dict.items()}
    decoded_state = unpack_state_from_theta(decoded_packed, transposed)

    for key, tensor in decoded_state.items():
        ref = seed_state[key]
        if tuple(tensor.shape) != tuple(ref.shape):
            raise RuntimeError(f"decoded shape mismatch for {key}: got {tuple(tensor.shape)} want {tuple(ref.shape)}")

    rel_raw = relative_frobenius_error(seed_state, decoded_state)
    cos_raw = state_cosine(seed_state, decoded_state)
    scaled = match_tensor_scales(seed_state, decoded_state)
    typed: dict[str, torch.Tensor] = {key: scaled[key].to(dtype=seed_state[key].dtype) for key in scaled}

    preferred_meta: dict[str, Any] | None = None
    if preferred_steps > 0:
        typed, preferred_meta = preferred_multipass_through_theta(
            pipeline=pipeline,
            initial_state=typed,
            adapter_config=adapter_config,
            work_dir=work / "preferred",
            merged_shared=merged_shared,
            train_data=train_data,
            lape=lape,
            description=desc_vec,
            transposed=transposed,
            seed_state=seed_state,
            preferred_steps=preferred_steps,
            preferred_passes=preferred_passes,
            preferred_lr=preferred_lr,
            preferred_seed=preferred_seed,
            batch_size=batch_size,
            device=device,
        )

    write_theta_adapter(typed, out_dir=out, adapter_config=adapter_config, overwrite=True)
    rel_err = relative_frobenius_error(seed_state, typed)
    cos_err = state_cosine(seed_state, typed)
    delta_norm = lora_delta_norm(typed, adapter_config)
    factor_norm = frobenius_norm_state(typed)
    energy = {
        "delta_norm": delta_norm,
        "factor_norm": factor_norm,
        "verdict": "theta",
        "kept_weighted": None,
        "kept_weighted_at": {},
        "rel_frobenius_vs_seed": rel_err,
        "cosine_vs_seed": cos_err,
    }
    gate = {
        "ok": True,
        "rank": adapter_config.get("r"),
        "min_kept": None,
        "kept": None,
        "reason": "theta_preferred" if preferred_steps > 0 else "theta_decoded",
    }
    payload = {
        "kind": "theta",
        "method": "theta",
        "base_model": base_model,
        "theta_repo": theta_repo,
        "embed_model": embed_model,
        "lape_note": "LAPE strings use packed shapes.",
        "condition_on_description": condition_on_description,
        "refine_steps": refine_steps,
        "preferred_steps": preferred_steps,
        "preferred_passes": preferred_passes,
        "preferred_lr": preferred_lr,
        "preferred": preferred_meta,
        "packing": pack_meta,
        "seed_adapter": str(seed),
        "merged_shared": str(merged_shared) if merged_shared else None,
        "train_data": str(train_data) if train_data else None,
        "user": user,
        "description": description,
        "adapter_out": str(out),
        "n_tensors": len(typed),
        "n_params": int(sum(t.numel() for t in typed.values())),
        "rel_frobenius_vs_seed": rel_err,
        "rel_frobenius_vs_seed_raw": rel_raw,
        "cosine_vs_seed": cos_err,
        "cosine_vs_seed_raw": cos_raw,
        "scale_matched": True,
        "energy": energy,
        "gate": gate,
        "delta_norm": delta_norm,
        "factor_norm": factor_norm,
        "broke": (
            "Prior spike fed PEFT lora_B (out, r=8) straight into Theta wide-row packing: "
            "~3% token density, ~18x more tokens than packed layout, rel_frobenius_vs_seed "
            "~0.96-0.99. Fixed by transpose-before-encode; LAPE now uses packed shapes and "
            f"{embed_model}; decode defaults unconditional + latent refine + per-tensor "
            "Frobenius scale match to the seed. Preferred-loss GD (leaf YAML ~320 steps) then "
            "polishes the decoded residual on preference SFT with multi-pass Theta re-encode."
        ),
    }
    (work / "theta_meta.json").write_text(json.dumps(payload, indent=2) + "\n")
    return payload
