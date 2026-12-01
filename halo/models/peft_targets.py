"""The modules a LoRA config's targets name on a model, read by PEFT's own matcher as the targets are written, before
the transformers v5 rewrite PEFT's injection applies to a fused-expert MoE."""

import copy

import torch
from peft.tuners.tuners_utils import _maybe_include_all_linear_layers, check_target_module_exists


def lora_target_paths(model: torch.nn.Module, peft_config) -> set[str]:
    """The module paths PEFT's matcher takes ``peft_config``'s targets to, preset exclusions left out. PEFT resolves
    ``all-linear`` at injection, so a copy is resolved and the caller's config keeps the sentinel."""
    scan_config = _maybe_include_all_linear_layers(copy.deepcopy(peft_config), model)
    return {name for name, _ in model.named_modules() if name and check_target_module_exists(scan_config, name)}
