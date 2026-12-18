"""The modules a LoRA config's targets name on a model, read by PEFT's own matcher as the targets are written, before
the transformers v5 rewrite PEFT's injection applies to a fused-expert MoE."""

import copy

import torch
from peft.tuners.tuners_utils import _maybe_include_all_linear_layers, check_target_module_exists

from halo.models.introspection.unwrapping import CP_ATTENTION_INNER_ATTR, strip_cp_attention_level


def _scan_config(model: torch.nn.Module, peft_config):
    """A copy of ``peft_config`` with ``all-linear`` resolved, which PEFT does only at injection, so the caller's config
    keeps the sentinel."""
    return _maybe_include_all_linear_layers(copy.deepcopy(peft_config), model)


def lora_target_paths(model: torch.nn.Module, peft_config) -> set[str]:
    """The module paths PEFT's matcher takes ``peft_config``'s targets to, preset exclusions left out."""
    scan_config = _scan_config(model, peft_config)
    return {name for name, _ in model.named_modules() if name and check_target_module_exists(scan_config, name)}


def reject_lora_targets_hidden_by_cp(model: torch.nn.Module, peft_config) -> None:
    """Raise where ``peft_config``'s targets match a module by its hub path but not by the path a Ulysses attention
    wrapper gives it, one ``original_attention`` level down: PEFT matches the live path, so the module would train no
    adapter and nothing would say so. Rank-local and alike on every rank, as it reads only the module tree."""
    scan_config = _scan_config(model, peft_config)
    hidden = sorted(
        name
        for name, _ in model.named_modules()
        if f".{CP_ATTENTION_INNER_ATTR}." in name
        and check_target_module_exists(scan_config, strip_cp_attention_level(name))
        and not check_target_module_exists(scan_config, name)
    )
    if hidden:
        raise ValueError(
            f"lora_target_modules={peft_config.target_modules!r} matches {len(hidden)} module(s) by their path without "
            f"context parallelism and misses them under it (e.g. {hidden[0]}): the Ulysses attention wrapper holds the "
            f"attention it replaces one '{CP_ATTENTION_INNER_ATTR}' level down, and PEFT matches the path a module "
            f"holds, so those modules would train no adapter. Let the pattern take the level, as in "
            f"'self_attn\\.({CP_ATTENTION_INNER_ATTR}\\.)?(q_proj|k_proj|v_proj|o_proj)'."
        )
