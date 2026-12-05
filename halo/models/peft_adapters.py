"""PEFT adapter parameters a tuner layer holds beside the module it wraps, the adapters that split a tied embedding
pair or give it one copy, and the LoRA merge reproduced out of place. Rank-local; a sharded fold lives in
``halo.distributed.lora_fold``."""

from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext

import torch
from peft.tuners.lora.layer import Conv1d, Conv2d, Conv3d, Embedding, Linear, LoraLayer, ParamWrapper
from peft.tuners.lora.variants import (
    DoraConv1dVariant,
    DoraConv2dVariant,
    DoraConv3dVariant,
    DoraEmbeddingVariant,
    DoraLinearVariant,
)
from peft.tuners.tuners_utils import BaseTunerLayer
from peft.utils import ModulesToSaveWrapper

from halo.models.introspection.module_tree import embedding_module, find_module_path

# Exact types, as a subclass (torchao, Intel Neural Compressor) overrides the merge.
_FOLDABLE_LORA_LAYERS = (Linear, Embedding, Conv1d, Conv2d, Conv3d, ParamWrapper)

_CONV_LORA_LAYERS = (Conv1d, Conv2d, Conv3d)

# ``id`` of each base tensor a LoRA merge rewrites → the layers folding into it (:func:`lora_fold_targets`).
LoraFolds = dict[int, list[LoraLayer]]


def has_adapter_layers(model: torch.nn.Module) -> bool:
    """Detect injected PEFT layers without mistaking a backbone's own ``lora_`` weights for adapters."""
    return any(isinstance(module, BaseTunerLayer) for module in model.modules())


def tuner_adapter_param_ids(model: torch.nn.Module) -> set[int]:
    """Structural, so a backbone's own ``lora_A`` stays base."""
    adapters: set[int] = set()
    for module in model.modules():
        if isinstance(module, BaseTunerLayer):
            base = {id(param) for param in module.get_base_layer().parameters()}
            adapters.update(id(param) for param in module.parameters() if id(param) not in base)
    return adapters


def _lora_weight(layer: LoraLayer) -> torch.nn.Parameter:
    return layer.get_param() if isinstance(layer, ParamWrapper) else layer.get_base_layer().weight


def _adapters_to_fold(layer: LoraLayer) -> list[str]:
    """Active ones not merged already (PEFT's ``check_adapters_to_merge``), that this layer carries."""
    merged = set(layer.merged_adapters)
    return [
        adapter
        for adapter in layer.active_adapters
        if adapter not in merged and (adapter in layer.lora_A or adapter in layer.lora_embedding_A)
    ]


def _unfoldable(layer: BaseTunerLayer) -> str | None:
    if type(layer) not in _FOLDABLE_LORA_LAYERS:
        return f"tuner layer {type(layer).__name__}"
    if isinstance(layer, _CONV_LORA_LAYERS) and layer.get_base_layer().groups > 1:
        return f"grouped {type(layer).__name__}"
    variants = [layer.lora_variant[adapter] for adapter in _adapters_to_fold(layer) if adapter in layer.lora_variant]
    foldable = (DoraLinearVariant, DoraEmbeddingVariant, DoraConv1dVariant, DoraConv2dVariant, DoraConv3dVariant)
    unknown = [variant for variant in variants if not isinstance(variant, foldable)]
    return f"{type(unknown[0]).__name__} adapter" if unknown else None


def adapter_base_module(module: torch.nn.Module) -> torch.nn.Module:
    """The module holding the weight ``module`` computes from with its adapters off: a tuner layer's base layer, a
    ``modules_to_save`` wrapper's original, else ``module`` itself."""
    if isinstance(module, BaseTunerLayer):
        return module.get_base_layer()
    if isinstance(module, ModulesToSaveWrapper):
        return module.original_module
    return module


def _computed_weight(module: torch.nn.Module) -> object:
    """What ``module`` computes with: the LoRA layer itself where it folds a delta into its base weight, the active
    ``modules_to_save`` copy's weight, else its base weight."""
    if isinstance(module, LoraLayer) and _adapters_to_fold(module):
        return module
    if isinstance(module, ModulesToSaveWrapper):
        copies = [module.modules_to_save[name] for name in module.active_adapters if name in module.modules_to_save]
        if copies:
            return copies[0].weight
    return adapter_base_module(module).weight


def _tied_embedding_halves(model: torch.nn.Module) -> dict[str, torch.nn.Module]:
    """Role (``input embedding``, ``output head``) → module of ``model``'s embedding pair where their adapter-free
    weights are one tensor; empty when the model has no output head or the pair is untied."""
    # The head first: transformers answers None for it where get_input_embeddings raises (CLIPModel, Wav2Vec2Model).
    head = embedding_module(model, "output")
    if head is None:
        return {}
    halves = {"input embedding": embedding_module(model, "input"), "output head": head}
    if halves["input embedding"] is None:
        return {}
    embedding, head_weight = (getattr(adapter_base_module(module), "weight", None) for module in halves.values())
    return halves if embedding is not None and embedding is head_weight else {}


def adapted_tied_embeddings(model: torch.nn.Module) -> dict[str, str]:
    """Module path → role (``input embedding``, ``output head``) of each half of ``model``'s tied embedding pair that an
    adapter makes compute with a weight the other half does not: a LoRA layer adds its delta to one half's weight, a
    ``modules_to_save`` copy replaces it. Empty when the model has no output head, the pair is untied, no adapter
    touches it, or both halves compute with one copy."""
    halves = _tied_embedding_halves(model)
    if not halves:
        return {}
    base = adapter_base_module(halves["input embedding"]).weight
    computed = {role: _computed_weight(module) for role, module in halves.items()}
    if computed["input embedding"] is computed["output head"]:
        return {}
    return {find_module_path(model, halves[role]): role for role in halves if computed[role] is not base}


def copy_sharing_tied_embeddings(model: torch.nn.Module) -> dict[str, str]:
    """Module path → role of both halves of ``model``'s tied embedding pair when they compute with one
    ``modules_to_save`` copy in place of their shared weight (PEFT's ``ensure_weight_tying``); empty otherwise."""
    halves = _tied_embedding_halves(model)
    if not halves or not all(isinstance(module, ModulesToSaveWrapper) for module in halves.values()):
        return {}
    embedding_copy, head_copy = (_computed_weight(module) for module in halves.values())
    if embedding_copy is not head_copy or embedding_copy is adapter_base_module(halves["input embedding"]).weight:
        return {}
    return {find_module_path(model, module): role for role, module in halves.items()}


def lora_adapted_tied_embeddings(model: torch.nn.Module) -> dict[str, str]:
    """The halves :func:`adapted_tied_embeddings` names that a LoRA layer adapts, module path → role; a
    ``modules_to_save`` copy is left out."""
    return {
        path: role
        for path, role in adapted_tied_embeddings(model).items()
        if isinstance(model.get_submodule(path), LoraLayer)
    }


def _reject_lora_on_tied_embeddings(model: torch.nn.Module) -> None:
    lora = lora_adapted_tied_embeddings(model)
    if lora:
        leaves = ", ".join(sorted({path.rpartition(".")[2] for path in lora}))
        raise ValueError(
            f"LoRA adapts the {' and '.join(lora.values())} ({', '.join(lora)}) of a tied embedding pair "
            f"(tie_word_embeddings): training computes the two halves with different weights, but they share one "
            f"base tensor, and the out-of-place fold writes that tensor once, so the folded weights would carry the "
            f"delta in both halves. Remove {leaves} from lora_target_modules. For a merged save "
            f"(merge_expert_lora_on_save), list {leaves} in lora_modules_to_save instead: that save writes the full "
            f"copy and the other half under their own keys and the config untied."
        )


def lora_fold_targets(model: torch.nn.Module) -> LoraFolds:
    """In merge order, keyed by identity, so a weight two modules share gets every delta whichever name lists it. Raises
    for a layer the fold cannot reproduce, and for a LoRA layer on either half of a tied embedding pair, whose delta the
    shared tensor would give the other half too."""
    _reject_lora_on_tied_embeddings(model)
    targets: LoraFolds = {}
    for name, module in model.named_modules():
        if not isinstance(module, BaseTunerLayer):
            continue
        unfoldable = _unfoldable(module)
        if unfoldable:
            raise ValueError(
                f"{name}: {unfoldable} cannot be folded out of place, which is implemented for plain and DoRA "
                f"adapters on {[cls.__name__ for cls in _FOLDABLE_LORA_LAYERS]} only, so its delta would not reach "
                f"the merged weights. Use a plain LoraConfig (use_dora allowed) on unquantized linear, "
                f"embedding or ungrouped conv modules in lora_target_modules."
            )
        adapters = _adapters_to_fold(module)
        if not adapters:
            continue
        if len(adapters) > 1 and any(adapter in module.lora_variant for adapter in adapters):
            raise ValueError(
                f"{name}: folds {len(adapters)} active adapters {adapters}, one with a LoRA variant (DoRA). PEFT's "
                f"merge computes a variant against the layer's base weight with the adapters merged before it taken "
                f"out, where an out-of-place fold hands it the running sum, so the folded weights would differ from "
                f"the merge. Keep one adapter active on the layer (set_adapter), or merge the others into the base "
                f"first."
            )
        targets.setdefault(id(_lora_weight(module)), []).append(module)
        bias = getattr(module.get_base_layer(), "bias", None)
        if bias is not None and any(module.lora_bias.get(adapter) for adapter in adapters):
            targets.setdefault(id(bias), []).append(module)
    return targets


@contextmanager
def adapter_tensors_replaced(
    layer: LoraLayer, adapter: str, replace: Callable[[torch.Tensor], torch.Tensor]
) -> Iterator[None]:
    """``adapter``'s B bias, A and B weights and DoRA magnitude seen through ``replace`` inside the block, as PEFT's
    delta and merge read them."""
    holders = [(layer.lora_A[adapter], "weight"), (layer.lora_B[adapter], "weight"), (layer.lora_B[adapter], "bias")]
    if adapter in layer.lora_variant:
        holders.append((layer.lora_magnitude_vector[adapter], "weight"))
    originals = [(module, name, getattr(module, name)) for module, name in holders]
    for module, name, original in originals:
        if original is not None:
            setattr(module, name, torch.nn.Parameter(replace(original.detach()), requires_grad=False))
    try:
        yield
    finally:
        for module, name, original in originals:
            setattr(module, name, original)


@contextmanager
def _base_weight_replaced(layer: LoraLayer, weight: torch.Tensor) -> Iterator[None]:
    base = layer.get_base_layer()
    original = base.weight
    base.weight = torch.nn.Parameter(weight, requires_grad=False)
    try:
        yield
    finally:
        base.weight = original


@torch.no_grad()
def lora_folded(
    param: torch.nn.Parameter,
    layers: list[LoraLayer],
    *,
    base: torch.Tensor | None = None,
    adapter_scope: Callable[[LoraLayer, str], AbstractContextManager[None]] | None = None,
) -> torch.Tensor:
    """A new tensor holding what PEFT's merge would write into ``param``, starting from ``base`` when given. Every
    adapter's delta is computed inside ``adapter_scope(layer, adapter)``."""
    folded = (param if base is None else base).detach().clone()
    for layer in layers:
        folds_weight = param is _lora_weight(layer)
        for adapter in _adapters_to_fold(layer):
            with adapter_scope(layer, adapter) if adapter_scope else nullcontext():
                if not folds_weight:
                    if layer.lora_bias.get(adapter):
                        folded += layer.lora_B[adapter].bias * layer.scaling[adapter]
                elif adapter in layer.lora_variant:
                    # A variant merges from the layer's own base weight, so the running fold stands in for it. Its
                    # merge caches what an unmerge needs, re-caching the adapters merged before it as it merges them
                    # again, and there is no unmerge here.
                    cached = dict(layer._caches)
                    with _base_weight_replaced(layer, folded):
                        folded = layer.lora_variant[adapter].merge_safe(layer, adapter, folded)
                    layer._caches.clear()
                    layer._caches.update(cached)
                else:
                    delta = layer.get_delta_weight(adapter)
                    # Embedding casts the delta first, as its merge does; the other layers add it in its own dtype.
                    folded += delta.to(folded.dtype) if isinstance(layer, Embedding) else delta
    return folded


def is_conv_lora_layer(layer: LoraLayer) -> bool:
    return isinstance(layer, _CONV_LORA_LAYERS)
