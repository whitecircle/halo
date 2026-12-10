"""Checkpoint-coverage gate: refuse a load that leaves live weights randomly initialized, or reads a quantized
checkpoint no route decodes. ``from_pretrained`` reports re-initialized keys only through the transformers logger,
which ``configure_training_run`` silences off the logging rank."""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Iterable, Iterator
from contextlib import contextmanager

import torch.nn as nn
from transformers import Mxfp4Config, PretrainedConfig, PreTrainedModel
from transformers.utils import CONFIG_NAME
from transformers.utils.quantization_config import QuantizationMethod

from halo.checkpoint.format import ADAPTER_CONFIG_FILE
from halo.env import env_flag, env_pinned
from halo.model_loading.quantization_routes import get_quant_method, reject_undecodable_quantization
from halo.model_loading.remote_code import reject_untieable_list_ties
from halo.models.attention.selection import resolve_build_attn_implementation
from halo.models.introspection.config_access import config_sources, drop_toolkit_stamps
from halo.models.upstream.conversion_overrides import verify_conversion_overrides_intact

logger = logging.getLogger(__name__)

ALLOW_MISSING_CHECKPOINT_KEYS_ENV = "HALO_ALLOW_MISSING_CHECKPOINT_KEYS"
# accelerate's switch under an FSDP launch for materializing weights on each node's local rank 0 only; transformers
# reads it inside ``from_pretrained``.
_FSDP_CPU_RAM_EFFICIENT_LOADING = "FSDP_CPU_RAM_EFFICIENT_LOADING"
# The ``from_pretrained`` arguments that pick which ``config.json`` the load reads.
_CONFIG_FILE_KWARGS = ("revision", "subfolder")


def unexpected_missing_keys(
    model: nn.Module, missing_keys: Iterable[str], *, excuse_task_head: bool = True
) -> list[str]:
    """The ``missing_keys`` that cannot be legitimate. Excused, off the model: a tie, a task head outside
    ``base_model_prefix`` (unless ``excuse_task_head=False``, for a caller consuming a head it cannot train), and
    ``_keys_to_ignore_on_load_missing``."""
    missing = set(missing_keys)
    if not missing:
        return []

    # keep_vars so a tie is the same object under both names: ``state_dict()`` detaches, which would
    # hide the sharing and report a tied shadow as an absence.
    state = model.state_dict(keep_vars=True)
    loaded_tensor_ids = {id(tensor) for key, tensor in state.items() if key not in missing}
    prefix = getattr(model, "base_model_prefix", "")
    backbone_prefix = f"{prefix}." if prefix and hasattr(model, prefix) else ""
    # The instance attribute: ``post_init`` unions the children's into it, which a composite's own class never lists.
    declared_ignores = tuple(getattr(model, "_keys_to_ignore_on_load_missing", None) or ())

    unexpected: list[str] = []
    for key in sorted(missing):
        if key in state and id(state[key]) in loaded_tensor_ids:
            continue
        if any(re.search(pattern, key) for pattern in declared_ignores):
            continue
        if excuse_task_head and backbone_prefix and not key.startswith(backbone_prefix):
            continue
        unexpected.append(key)
    return unexpected


def verify_checkpoint_coverage(
    model: nn.Module, missing_keys: Iterable[str], *, source: str, excuse_task_head: bool = True
) -> None:
    """Raise when ``missing_keys`` holds an absence not legitimate; ``source`` names the checkpoint or caller."""
    unexpected = unexpected_missing_keys(model, missing_keys, excuse_task_head=excuse_task_head)
    if not unexpected:
        return

    detail = (
        f"{source}: {len(unexpected)} tensor(s) of {type(model).__name__} are absent from the "
        f"checkpoint and were randomly initialized. First few: {unexpected[:8]}"
    )
    if env_flag(ALLOW_MISSING_CHECKPOINT_KEYS_ENV):
        logger.warning(f"{ALLOW_MISSING_CHECKPOINT_KEYS_ENV} is set — accepting random weights. {detail}")
        return
    excused = (
        "A task head the architecture adds on top of a base checkpoint is excused automatically; "
        if excuse_task_head
        else "This caller consumes the task head rather than training it, so its absence is not excused; "
    )
    raise RuntimeError(
        f"{detail}. Whatever runs next would use random weights for these, with no other symptom "
        f"than results that look plausible. The usual cause is a truncated, partially uploaded or "
        f"wrong-architecture checkpoint directory. {excused}set "
        f"{ALLOW_MISSING_CHECKPOINT_KEYS_ENV}=1 to accept these absences deliberately."
    )


@contextmanager
def full_weights_on_every_rank() -> Iterator[None]:
    """Turn ``FSDP_CPU_RAM_EFFICIENT_LOADING`` off for the scope. Under an accelerate FSDP launch transformers loads
    the checkpoint's tensors on every rank, but leaves a key the checkpoint lacks (a task head on a base checkpoint) on
    the meta device off each node's local rank 0 and marks it initialized; only a broadcast from rank 0 would fill
    it."""
    with env_pinned(_FSDP_CPU_RAM_EFFICIENT_LOADING, "false"):
        yield


def reject_adapter_directory(model_name_or_path: str) -> None:
    """Refuse a local directory holding a PEFT adapter: transformers applies it to the model beside it, else to the
    base it names, and returns only the adapter load's report, so the coverage gate would pass every base tensor the
    checkpoint lacks."""
    if not os.path.isfile(os.path.join(model_name_or_path, ADAPTER_CONFIG_FILE)):
        return
    if not os.path.isfile(os.path.join(model_name_or_path, CONFIG_NAME)):
        raise ValueError(
            f"{model_name_or_path} holds a PEFT adapter and no {CONFIG_NAME}, so there is no model to load from it. "
            f"Load it onto its base with PeftModel.from_pretrained(base, path), or merge it first with "
            f"scripts/after_training/merge_peft_adapters.py."
        )
    raise ValueError(
        f"{model_name_or_path} holds a PEFT adapter ({ADAPTER_CONFIG_FILE}) beside a model's {CONFIG_NAME}: "
        f"transformers would apply the adapter to those weights and report only the adapter's loading info, so a base "
        f"tensor the checkpoint lacks would load as random init without an error. Move the adapter files to a "
        f"directory of their own, from which scripts/after_training/merge_peft_adapters.py folds them into this "
        f"checkpoint."
    )


def _declares_mxfp4(model_name_or_path: str, kwargs: dict) -> bool:
    """Whether the ``quantization_config`` the load reads names MXFP4: a passed ``config``'s, else the checkpoint's
    ``config.json``'s, at its root or on its text config, where ``from_pretrained`` looks for one."""
    config = kwargs.get("config")
    if config is not None:
        declared = [getattr(part, "quantization_config", None) for part in config_sources(config)]
    else:
        stored, _ = PretrainedConfig.get_config_dict(
            model_name_or_path, **{key: kwargs[key] for key in _CONFIG_FILE_KWARGS if key in kwargs}
        )
        declared = [stored.get("quantization_config"), (stored.get("text_config") or {}).get("quantization_config")]
    return any(get_quant_method(claim) == QuantizationMethod.MXFP4 for claim in declared)


def from_pretrained_verified(
    model_class, model_name_or_path: str | None, *, excuse_task_head: bool = True, source: str | None = None, **kwargs
) -> PreTrainedModel:
    """``from_pretrained`` with its missing-key report gated, inside :func:`full_weights_on_every_rank`, and never
    kernelized: transformers' default ``use_kernels`` swaps layer forwards for kernel-hub builds fetched at the load. A
    passed ``config`` carries this run's stamps and is kept; one read from the checkpoint takes
    :func:`drop_toolkit_stamps`. ``model_name_or_path`` ``None`` loads the ``state_dict`` keyword in place of a
    checkpoint (a keyed random init), which ``source`` names in the coverage report. An ``attn_implementation`` a
    passed ``config``'s tower refuses is narrowed per sub-model (:func:`resolve_build_attn_implementation`). A
    checkpoint declaring MXFP4 loads dequantized to bf16 unless the call names a ``quantization_config``.
    :func:`reject_undecodable_quantization` then judges the checkpoint's claim under the loading attributes
    transformers receives, that dequantize included."""
    if model_name_or_path is not None:
        reject_adapter_directory(model_name_or_path)
        # Wherever ``kernels`` imports beside a GPU, transformers keeps the experts in MXFP4, which no Halo trainer, EP
        # layer or save takes.
        if kwargs.get("quantization_config") is None and _declares_mxfp4(model_name_or_path, kwargs):
            kwargs["quantization_config"] = Mxfp4Config(dequantize=True)
        reject_undecodable_quantization(
            model_name_or_path,
            config=kwargs.get("config"),
            quantization_config=kwargs.get("quantization_config"),
            revision=kwargs.get("revision"),
            trust_remote_code=kwargs.get("trust_remote_code", False),
        )
    if "attn_implementation" in kwargs:
        kwargs["attn_implementation"] = resolve_build_attn_implementation(
            kwargs.get("config"), kwargs["attn_implementation"]
        )
    with full_weights_on_every_rank():
        model, loading_info = model_class.from_pretrained(
            model_name_or_path, output_loading_info=True, use_kernels=False, **kwargs
        )
    if kwargs.get("config") is None:
        drop_toolkit_stamps(model.config)
    reject_untieable_list_ties(model)
    # Ahead of the coverage gate, which would blame the checkpoint for the keys a replaced mapping misplaced.
    verify_conversion_overrides_intact(model)
    verify_checkpoint_coverage(
        model, loading_info["missing_keys"], source=source or model_name_or_path, excuse_task_head=excuse_task_head
    )
    return model
