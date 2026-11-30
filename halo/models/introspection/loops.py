"""Looped decoders (Inkling-2-Mini): a span of decoder layers runs once per pass, several passes per forward. Read off
transformers' loop fields on the text config (``loop_layer_index_start`` / ``_end``, ``loop_num_passes``), so the FLOPs
model, the expert-load record and the attention layout count every call a layer makes, not every layer."""

from __future__ import annotations

import torch.nn as nn

from halo.models.introspection.config_access import text_config
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers, layer_module_index

# The submodules of a looped layer that only the passes after the first run: they mix in the previous pass.
_MESSAGE_GATE_SUFFIX = "_message_gate"
# The backbone's learned-query read of the previous pass, once per looped layer per later pass.
_MESSAGE_INPUT_ATTR = "message_input"


def layer_passes(config) -> tuple[int, ...]:
    """Each decoder layer's calls per forward, by layer index: ``loop_num_passes`` inside the looped span, 1 outside
    it and on every layer of a model that loops nothing. Empty for a config declaring no depth."""
    text = text_config(config)
    depth = getattr(text, "num_hidden_layers", None)
    if not isinstance(depth, int):
        return ()
    passes = getattr(text, "loop_num_passes", None) or 1
    start, end = getattr(text, "loop_layer_index_start", None), getattr(text, "loop_layer_index_end", None)
    if passes <= 1 or start is None or end is None:
        return (1,) * depth
    return tuple(passes if start <= index < end else 1 for index in range(depth))


def is_looped(config) -> bool:
    return any(passes > 1 for passes in layer_passes(config))


def module_calls(model: nn.Module) -> dict[int, int]:
    """``id(module)`` → how many times one forward uses each parameter the module holds, for every module of a looped
    model where that is not once: a looped layer's modules once per pass and its message gates once per later pass,
    which is each one's calls, and the backbone's message read once per later pass, though it runs once per looped
    layer in each, as each run reads that layer's slice of its queries alone. Empty for a model that loops nothing."""
    config = getattr(model, "config", None)
    passes = layer_passes(config) if config is not None else ()
    if not any(count > 1 for count in passes):
        return {}
    backbone = backbone_with_layers(model)
    layers = decoder_layers(backbone) if backbone is not None else None
    calls: dict[int, int] = {}
    for position, layer in enumerate(layers or ()):
        index = layer_module_index(layer, position)
        count = passes[index] if index < len(passes) else 1
        if count == 1:
            continue
        for name, module in layer.named_modules():
            in_gate = any(part.endswith(_MESSAGE_GATE_SUFFIX) for part in name.split("."))
            calls[id(module)] = count - 1 if in_gate else count
    message_input = getattr(backbone, _MESSAGE_INPUT_ATTR, None)
    if isinstance(message_input, nn.Module):
        for module in message_input.modules():
            calls[id(module)] = max(passes) - 1
    return {key: count for key, count in calls.items() if count != 1}


def parameter_calls(model: nn.Module) -> dict[int, int]:
    """``id(parameter)`` → its uses per forward where that is not one, as :func:`module_calls` counts them for the
    module directly holding it."""
    by_module = module_calls(model)
    if not by_module:
        return {}
    calls: dict[int, int] = {}
    for module in model.modules():
        count = by_module.get(id(module))
        if count is None:
            continue
        for param in module.parameters(recurse=False):
            calls[id(param)] = count
    return calls
