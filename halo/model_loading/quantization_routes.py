"""The decode route of a quantized checkpoint: the quantization a checkpoint declares or stores, read before any weight,
and the refusal of a model load whose scheme no declared route turns into the weights it encodes."""

from __future__ import annotations

import math
import os
from collections.abc import Iterator
from dataclasses import dataclass

from huggingface_hub import try_to_load_from_cache
from huggingface_hub.errors import HFValidationError
from safetensors import safe_open
from transformers import AutoConfig, FineGrainedFP8Config
from transformers.conversion_mapping import get_checkpoint_conversion_mapping
from transformers.utils import CONFIG_NAME

from halo.checkpoint.format import HF_QUANT_CONFIG_FILE
from halo.checkpoint.reading import (
    FP8_HEADER_DTYPE,
    SAFETENSORS_FLOAT_DTYPES,
    iter_checkpoint_shard_entries,
    read_checkpoint_config,
    resolve_checkpoint_weights,
)
from halo.kernels.lowp.block_fp8 import SCALE_SUFFIX
from halo.kernels.lowp.static_fp8 import is_static_fp8_quantization
from halo.model_loading.lazy_safetensors.conversion import dequantizes_loop_experts
from halo.models.families.qwen4_exp.releases import FLASH_NEXT_QUANTIZED_REFUSAL, find_flash_next_classes
from halo.models.introspection.config_access import config_model_types
from halo.models.moe.family_specs import MODELOPT_QUANT_METHOD, MoEFamilySpec, find_moe_family_spec_for_config

# Packed 4-bit codes, e8m0 scales or int8-packed experts, read as a payload only beside a ModelOpt manifest.
_PACKED_HEADER_DTYPES = frozenset({"U8", "I8"})
_BITSANDBYTES_QUANT_METHOD = "bitsandbytes"
_FP8_QUANT_METHOD = "fp8"
_MXFP4_QUANT_METHOD = "mxfp4"
_FP8_REMEDY = (
    "Dequantize it to BF16 once with a streaming converter: scripts/before_training/convert_glm5_bf16.py --model_id "
    "<checkpoint> reads any block-wise fp8 release (weight_block_size set), convert_mistral4_bf16.py one with "
    "per-matrix scales and convert_deepseek_v4_bf16.py DeepSeek-V4; or load the release's BF16 sibling."
)
_STATIC_FP8_EP_REMEDY = (
    " Mistral Small 4's static-FP8 release also loads as published under an EP group (expert_parallel_size or "
    "expert_tensor_parallel_size above 1) outside pipeline parallelism with ep_lazy_loading: true (the default), "
    "whose lazy loader decodes it. A run with that layout reaches this load only when the lazy loader's gate refused "
    "the release, with the reason logged before this."
)
_BF16_REMEDY = (
    "Load the release's BF16 sibling, or the BF16 checkpoint a quantize_to_lowp export was written from (an export is "
    "a serving artifact)."
)


@dataclass(frozen=True)
class QuantizationClaim:
    """A checkpoint's quantization as read before any weight: the ``quantization_config`` it declares (``settings``
    and its ``method``, empty and ``None`` where only its stored tensors show one) and ``evidence``, what shows it, for
    a refusal to quote."""

    method: str | None
    settings: dict
    evidence: str


def get_quant_method(quantization_config) -> str | None:
    """The ``quant_method`` a config's ``quantization_config`` names, as a ``config.json`` dict or a transformers
    quantization config, as its plain string (transformers' configs hold a str-valued enum)."""
    if isinstance(quantization_config, dict):
        method = quantization_config.get("quant_method")
    else:
        method = getattr(quantization_config, "quant_method", None)
    return getattr(method, "value", method)


def is_native_mxfp4(spec: MoEFamilySpec | None, quantization_config) -> bool:
    """Whether ``quantization_config`` names MXFP4 on a family whose spec sets ``lazy_decodes_mxfp4`` (gpt-oss's
    ``openai/gpt-oss-*`` releases), which the lazy EP and PP loaders decode while reading and transformers' MXFP4
    quantizer dequantizes on a whole-model load."""
    return (
        spec is not None and spec.lazy_decodes_mxfp4 and get_quant_method(quantization_config) == _MXFP4_QUANT_METHOD
    )


def is_native_static_fp8(spec: MoEFamilySpec | None, quantization_config) -> bool:
    """Whether ``quantization_config`` names static FP8 (``fp8`` in e4m3 with no block grid) on a family whose spec sets
    ``lazy_decodes_static_fp8`` (Mistral Small 4's ``mistralai/Mistral-Small-4-*`` releases), which the lazy EP loader
    decodes while reading and no whole-model load decodes."""
    return (
        spec is not None
        and spec.lazy_decodes_static_fp8
        and is_static_fp8_quantization(_settings(quantization_config))
    )


def _settings(quantization_config) -> dict:
    """A ``quantization_config`` as a ``config.json`` dict, from a dict or a transformers quantization config."""
    if not quantization_config:
        return {}
    return quantization_config if isinstance(quantization_config, dict) else quantization_config.to_dict()


def _local_checkpoint_dir(model_name_or_path: str, revision: str | None) -> str | None:
    """The directory holding the checkpoint's files on this host: the path itself, else its cached Hub snapshot."""
    if os.path.isdir(model_name_or_path):
        return model_name_or_path
    try:
        cached = try_to_load_from_cache(model_name_or_path, CONFIG_NAME, revision=revision)
    except HFValidationError:
        return None
    return os.path.dirname(cached) if isinstance(cached, str) else None


def _stored_dtypes(checkpoint_dir: str) -> Iterator[tuple[str, str]]:
    """``(key, safetensors dtype)`` of each tensor in the directory's shards this host holds, headers only."""
    weights = resolve_checkpoint_weights(checkpoint_dir)
    for shard in weights.shard_files:
        path = weights.path(shard)
        if not os.path.isfile(path):
            continue
        with safe_open(path, framework="pt") as reader:
            for key in reader.keys():  # noqa: SIM118 - safe_open has .keys() but is not a mapping
                yield key, reader.get_slice(key).get_dtype()


def _declared_claim(settings: dict, where: str) -> QuantizationClaim:
    """The claim of a ``quantization_config`` ``where`` declares, quoted by its method and ModelOpt's algorithm."""
    method = get_quant_method(settings)
    algorithm = settings.get("quant_algo")
    evidence = f"{where} declares quantization_config quant_method {method!r}"
    return QuantizationClaim(method, settings, evidence + (f" ({algorithm})" if algorithm else ""))


def _is_float_code(dtype: str) -> bool:
    """Whether a safetensors dtype is a float narrower than 16 bits (``F8_*``, ``F6_*``, ``F4``): a code a scale
    stored apart decodes, never a value."""
    return dtype.startswith("F") and dtype not in SAFETENSORS_FLOAT_DTYPES


def _undeclared_payload(checkpoint_dir: str) -> QuantizationClaim | None:
    """The claim of a checkpoint that declares no ``quantization_config`` yet stores float codes, or packed tensors
    beside a ModelOpt manifest, which a dequantized save copied across over float weights does not count as."""
    manifest = read_checkpoint_config(checkpoint_dir, missing_ok=True, filename=HF_QUANT_CONFIG_FILE)
    packed = _PACKED_HEADER_DTYPES if manifest is not None else frozenset()
    for key, dtype in _stored_dtypes(checkpoint_dir):
        if not (_is_float_code(dtype) or dtype in packed):
            continue
        evidence = f"{key!r} is stored as {dtype} and config.json declares no quantization_config"
        if manifest is not None:
            scheme = manifest.get("quant_method") or (manifest.get("quantization") or {}).get("quant_algo")
            evidence += f" ({HF_QUANT_CONFIG_FILE} names {scheme!r}, an older ModelOpt export's layout)"
        return QuantizationClaim(None, {}, evidence)
    return None


def find_quantization_claim(
    model_name_or_path: str | None, *, config=None, revision: str | None = None
) -> QuantizationClaim | None:
    """The quantization a checkpoint declares (``config``'s ``quantization_config``, else its ``config.json``'s) or,
    declaring none, stores (float codes, or packed ones beside an ``hf_quant_config.json``); ``None`` for neither.
    Reads a local directory or this host's cached Hub snapshot at ``revision``, headers only; a Hub repo this host has
    not cached, or a ``None`` path, is judged on ``config`` alone."""
    declared = _settings(getattr(config, "quantization_config", None))
    if declared:
        return _declared_claim(declared, "its config")
    local = None if model_name_or_path is None else _local_checkpoint_dir(model_name_or_path, revision)
    if local is None:
        return None
    declared = _settings((read_checkpoint_config(local, missing_ok=True) or {}).get("quantization_config"))
    if declared:
        return _declared_claim(declared, "its config.json")
    return _undeclared_payload(local)


def _read_fp8_headers(source: str) -> tuple[dict[str, list[int]], frozenset[str]]:
    """The shape of each fp8 tensor in ``source``'s shards, and every key the shards store. Headers only."""
    shapes: dict[str, list[int]] = {}
    keys: set[str] = set()
    for _shard, reader, key in iter_checkpoint_shard_entries(source):
        keys.add(key)
        header = reader.get_slice(key)
        if header.get_dtype() == FP8_HEADER_DTYPE:
            shapes[key] = header.get_shape()
    return shapes, frozenset(keys)


def _fp8_scale_keys(key: str) -> tuple[str, ...]:
    """The keys transformers' dequantizing load reads the scale of an fp8 ``key`` from: ``<key>_scale_inv`` for a name
    ending in ``weight``, and for ``<stem>.weight`` also the ``<stem>.scale`` and ``<stem>.qscale_weight`` its
    ``FineGrainedFP8HfQuantizer`` renames to ``<stem>.weight_scale_inv``. It decodes no fp8 tensor of any other name."""
    if not key.endswith("weight"):
        return ()
    stem = key.removesuffix(".weight")
    renamed = () if stem == key else (f"{stem}.scale", f"{stem}.qscale_weight")
    return (key + SCALE_SUFFIX, *renamed)


def reject_unpaired_fp8_tensors(source: str) -> None:
    """Refuse an fp8 tensor transformers' dequantizing load would cast by value into its bf16 parameter with no error:
    one stored beside none of the scale keys it reads (:func:`_fp8_scale_keys`), or a bank of more than two dimensions,
    which it decodes only where the family's conversion collects the bank with its scale, a pairing the headers do not
    show. Headers only, across every shard; it reads key names and replays no family conversion, so a matrix that a
    conversion renames apart from its scale still passes."""
    shapes, keys = _read_fp8_headers(source)
    for key, shape in shapes.items():
        if len(shape) > 2:
            raise ValueError(
                f"{key}: an fp8 expert bank of shape {shape}. transformers' dequantizing load decodes a bank only where "
                f"a conversion collects it with its scale under a name ending in weight, and casts any other by value "
                f"into the bf16 parameter with no error: a fused bank stored under its parameter's name, and "
                f"Step-3.7-Flash-FP8's down_proj banks, which the family's conversion renames to a name that does not "
                f"end in weight. The headers do not show which banks a conversion collects, so a load that dequantizes "
                f"FP8 refuses every fp8 bank. Load the release's BF16 sibling."
            )
        scales = _fp8_scale_keys(key)
        if keys.isdisjoint(scales):
            where = f"none of {', '.join(scales)} is stored" if scales else "it decodes only a name ending in weight"
            raise ValueError(
                f"{key}: an fp8 tensor with no scale transformers' dequantizing load pairs with it ({where}). The load "
                f"would cast its codes by value into the bf16 parameter with no error. Load the release's BF16 sibling, "
                f"or a checkpoint that stores each fp8 weight's scale beside it."
            )


def reject_uneven_fp8_blocks(source: str, block_shape: tuple[int, int]) -> None:
    """Refuse an fp8 tensor whose scale grid transformers would misapply: ``Fp8Dequantize`` splits into
    ``rows // grid`` equal pieces, so a dimension neither one block nor a block multiple shifts every scale. Headers
    only."""
    shapes, _keys = _read_fp8_headers(source)
    for key, shape in shapes.items():
        for dim, block in zip(shape[-2:], block_shape, strict=True):
            if math.ceil(dim / block) > 1 and dim % block:
                raise ValueError(
                    f"{key}: dimension {dim} is neither one block nor a multiple of the {block}-wide fp8 "
                    f"block, and transformers' dequantizer would scale its blocks off by the tail. "
                    f"Convert this checkpoint with a block-wise streaming dequantizer instead: {_FP8_REMEDY}"
                )


def _has_dequantizing_conversion(config) -> bool:
    """Whether a transformers conversion for one of ``config``'s model types dequantizes a ModelOpt release's experts
    into the bf16 weights (Inkling-2-Mini's)."""
    conversions = (
        entry
        for model_type in config_model_types(config)
        for entry in get_checkpoint_conversion_mapping(model_type) or ()
    )
    return any(map(dequantizes_loop_experts, conversions))


def _holds_frozen_slots(config, method: str | None) -> bool:
    """Whether ``config``'s family keeps a release of ``method`` packed in frozen expert banks."""
    spec = find_moe_family_spec_for_config(config)
    return spec is not None and method in {slot.sidecars.quant_method for slot in spec.frozen_expert_slots}


def _config_label(config) -> str:
    """How a refusal names a checkpoint judged on its config alone: its ``model_type``, else its config class, as a
    ``config.json`` transformers' own save wrote for a remote-code class that declares none carries no type."""
    if config.model_type:
        return repr(config.model_type)
    return f"{type(config).__name__} (its config.json names no model_type)"


def _loads_dequantized(claim: QuantizationClaim, quantization_config) -> bool:
    """Whether a load passing ``quantization_config`` dequantizes the claim: transformers overwrites the checkpoint's
    loading attributes with the passed config's ``get_loading_attributes()``, which carry ``dequantize`` where its
    ``to_dict`` (``Mxfp4Config``'s) drops it."""
    loading = getattr(quantization_config, "get_loading_attributes", None)
    passed = loading() if loading is not None else _settings(quantization_config)
    return bool(passed.get("dequantize", claim.settings.get("dequantize", False)))


def reject_undecodable_quantization(
    model_name_or_path: str | None,
    *,
    config=None,
    quantization_config=None,
    revision: str | None = None,
    trust_remote_code: bool = False,
    lazy_ep_load: bool = False,
) -> None:
    """Refuse, before any weight is read, a load of a checkpoint whose :func:`find_quantization_claim` no declared route
    decodes; ``quantization_config`` is the ``from_pretrained`` argument the load passes, and ``None`` for the path
    judges ``config`` alone. A Qwen3.8-Flash-Next config (Qwen4's included) takes no route. The routes: bitsandbytes,
    whose packed storage the run keeps; MXFP4 on a family whose spec sets ``lazy_decodes_mxfp4``, under ``dequantize``
    on a load by path; ModelOpt where a transformers conversion for the family dequantizes the experts; static FP8 on a
    family whose spec sets ``lazy_decodes_static_fp8``, under ``lazy_ep_load``, a run whose model the lazy EP loader
    reads, and on no other load, ``dequantize`` included (its family is read from the path when no ``config`` is
    passed); and fine-grained FP8 under ``dequantize`` (the passed config's, else ``config.json``'s), where every fp8
    tensor of the local files must be a matrix stored beside a scale transformers pairs with it, on a block grid that
    tiles it."""
    claim = find_quantization_claim(model_name_or_path, config=config, revision=revision)
    if claim is None:
        return
    method = claim.method
    name = model_name_or_path or _config_label(config)
    if config is not None and find_flash_next_classes(config) is not None:
        raise ValueError(f"{name}: {claim.evidence}. {FLASH_NEXT_QUANTIZED_REFUSAL}")
    if method == _BITSANDBYTES_QUANT_METHOD:
        return
    if method == _FP8_QUANT_METHOD:
        if config is None and model_name_or_path is not None and is_static_fp8_quantization(claim.settings):
            # A load by path alone still has to tell a static-FP8 release, which no dequantize decodes, by its family.
            config = AutoConfig.from_pretrained(
                model_name_or_path, revision=revision, trust_remote_code=trust_remote_code
            )
        if config is not None and is_native_static_fp8(find_moe_family_spec_for_config(config), claim.settings):
            if lazy_ep_load:
                return
            raise ValueError(
                f"{name}: {claim.evidence}, static FP8 (one scale per matrix and per expert of a fused bank, no block "
                f"grid), which only the lazy EP loader decodes, and this load does not go through it. No whole-model "
                f'load decodes it, "dequantize": true included: transformers decodes only an fp8 weight its '
                f"conversion pairs with a scale and leaves each fused expert bank unscaled with no error. "
                f"{_FP8_REMEDY}{_STATIC_FP8_EP_REMEDY}"
            )
        if not _loads_dequantized(claim, quantization_config):
            raise ValueError(
                f"{name}: {claim.evidence}, and no load decodes fine-grained FP8 unless its quantization_config sets "
                f'"dequantize": true: on an SM 8.9+ GPU transformers keeps the weights as FP8Linear modules, whose '
                f"float8 weights a cast or an optimizer reads by value, and elsewhere it dequantizes them with a block "
                f"split that misplaces the scales of a dimension neither one block nor a block multiple. {_FP8_REMEDY} "
                f'Or add "dequantize": true to the quantization_config in its config.json: a whole-model load then '
                f"dequantizes it once this check finds every fp8 tensor a matrix beside its scale, on an even block "
                f"grid. transformers casts any other by value with no error, so a release that stores fp8 expert banks "
                f"loads from its BF16 sibling."
            )
        if model_name_or_path is None:
            return
        local = _local_checkpoint_dir(model_name_or_path, revision)
        if local is None:
            raise ValueError(
                f"{name}: a load that dequantizes fine-grained FP8 checks the scale and block grid of every fp8 tensor "
                f"first. This host holds no copy of the checkpoint to read: download it and load the local directory."
            )
        block = claim.settings.get("weight_block_size") or FineGrainedFP8Config().weight_block_size
        reject_unpaired_fp8_tensors(local)
        reject_uneven_fp8_blocks(local, tuple(block))
        return
    if method not in (_MXFP4_QUANT_METHOD, MODELOPT_QUANT_METHOD):
        mechanism = (
            "It stores quantized tensors under no scheme, which transformers reads as plain floats: each code is cast "
            "by value into the bf16 parameter and its scale dropped"
            if method is None
            else f"Halo declares no decode route for quant_method {method!r}: transformers either lacks it and casts "
            f"the stored codes by value into the bf16 parameters, or builds quantized modules no Halo load casts, "
            f"trains or saves as floats"
        )
        raise ValueError(f"{name}: {claim.evidence}. {mechanism}. {_BF16_REMEDY}")
    if config is None:
        config = AutoConfig.from_pretrained(model_name_or_path, revision=revision, trust_remote_code=trust_remote_code)
    if method == _MXFP4_QUANT_METHOD:
        if not is_native_mxfp4(find_moe_family_spec_for_config(config), claim.settings):
            raise ValueError(
                f"{name}: {claim.evidence}, and transformers' MXFP4 decode reads gpt-oss's expert layout only, not "
                f"that of {_config_label(config)}. {_BF16_REMEDY}"
            )
        if model_name_or_path is not None and not _loads_dequantized(claim, quantization_config):
            raise ValueError(
                f"{name}: {claim.evidence}, and this load passes transformers no MXFP4 dequantize: wherever kernels "
                f"imports, transformers keeps the experts as MXFP4 modules, which no Halo trainer, EP layer or save "
                f"takes. from_pretrained_verified passes Mxfp4Config(dequantize=True) to a load that names no "
                f"quantization_config, and one that names its own must set dequantize=True. Or load the BF16 mirror "
                f"(unsloth/gpt-oss-20b-BF16, unsloth/gpt-oss-120b-BF16)."
            )
        return
    if _has_dequantizing_conversion(config):
        return
    remedy = _BF16_REMEDY
    if _holds_frozen_slots(config, method):
        remedy = (
            "frozen_quantized_experts: true keeps the routed experts packed on the lazy EP loader "
            "(expert_parallel_size >= 2, use_peft: true with a LoRA target outside the routed experts). No reference, "
            "teacher or reward model loads the release. Such a run saves its adapters: export_engine_adapter.py writes "
            "them for an engine that serves them beside the release, and merge_peft_adapters.py --streaming folds "
            "into it those that rewrite no packed tensor."
        )
    raise ValueError(
        f"{name}: {claim.evidence}, and transformers has no ModelOpt quantizer: it skips the scheme and casts every "
        f"stored code by value into the bf16 parameters (a packed 4-bit weight fails on its shape instead), dropping "
        f"the scales, and no transformers conversion for {list(config_model_types(config)) or _config_label(config)} "
        f"dequantizes them. {remedy}"
    )
