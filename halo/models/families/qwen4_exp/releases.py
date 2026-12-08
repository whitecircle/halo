"""The transformers modules that build the Qwen3.8-Flash-Next text classes: ``qwen4_exp``, the preview, and
``qwen4_moe``, the Qwen4 release, whose classes transformers generates as renamed copies. One class set each, which
every family patch installs on, and what the Qwen4 release refuses."""

from __future__ import annotations

from dataclasses import dataclass
from types import ModuleType

import transformers.models.qwen4_exp.modeling_qwen4_exp as qwen4_exp_modeling
import transformers.models.qwen4_moe.modeling_qwen4_moe as qwen4_moe_modeling
from torch import nn

from halo.models.introspection.config_access import config_model_types

# Why no Qwen4 run trains through the multimodal class; set to None once a GPU run trains its image rows.
COMPOSITE_TRAINING_REFUSAL: str | None = "no GPU run has trained Qwen4's image rows"
# Why neither class set takes a quantized checkpoint.
FLASH_NEXT_QUANTIZED_REFUSAL = (
    "The Qwen3.8-Flash-Next classes, Qwen4's included, train from no quantized checkpoint: the host n-gram table "
    "attaches the stored table parts without their scales, whatever the load decodes, so a quantization_config "
    'setting "dequantize": true does not help. Train from the BF16 release (Qwen4: Qwen/Qwen4-35B-A3B).'
)


@dataclass(frozen=True)
class FlashNextClasses:
    """One modeling module's Flash-Next classes, and the composite and text ``model_type`` its configs declare."""

    model_types: tuple[str, str]
    pretrained: type[nn.Module]
    model: type[nn.Module]
    layer: type[nn.Module]
    attention: type[nn.Module]
    indexer: type[nn.Module]
    ple: type[nn.Module]
    ngram_embedding: type[nn.Module]
    gated_residual: type[nn.Module]
    vision: type[nn.Module]


def _class_set(module: ModuleType, prefix: str) -> FlashNextClasses:
    def named(suffix: str) -> type:
        return getattr(module, f"{prefix}{suffix}")

    return FlashNextClasses(
        model_types=(named("Config").model_type, named("TextConfig").model_type),
        pretrained=named("PreTrainedModel"),
        model=named("TextModel"),
        layer=named("TextDecoderLayer"),
        attention=named("TextAttention"),
        indexer=named("TextQSAIndexer"),
        ple=named("TextPLELayer"),
        ngram_embedding=named("TextNGramEmbedding"),
        gated_residual=named("TextGatedResidual"),
        vision=named("VisionModel"),
    )


QWEN4_EXP_CLASSES = _class_set(qwen4_exp_modeling, "Qwen4Exp")
QWEN4_MOE_CLASSES = _class_set(qwen4_moe_modeling, "Qwen4Moe")
FLASH_NEXT_CLASS_SETS = (QWEN4_EXP_CLASSES, QWEN4_MOE_CLASSES)


def find_flash_next_classes(config) -> FlashNextClasses | None:
    """The class set ``config`` (a composite or its text tower) builds; ``None`` for any other family."""
    model_types = set(config_model_types(config))
    return next((classes for classes in FLASH_NEXT_CLASS_SETS if model_types & set(classes.model_types)), None)


def require_flash_next_classes(config) -> FlashNextClasses:
    """The class set ``config`` builds; raises for a config of any other family."""
    classes = find_flash_next_classes(config)
    if classes is None:
        raise ValueError(
            f"{type(config).__name__} (model_type {config_model_types(config)}) builds no Qwen3.8-Flash-Next class "
            f"set: the family's types are {[t for c in FLASH_NEXT_CLASS_SETS for t in c.model_types]}."
        )
    return classes


def named_flash_next_classes(model: nn.Module) -> list[tuple[str, FlashNextClasses]]:
    """``(name, class set)`` of every Flash-Next text model inside ``model``."""
    return [
        (name, classes)
        for name, module in model.named_modules()
        for classes in FLASH_NEXT_CLASS_SETS
        if isinstance(module, classes.model)
    ]


def reject_quantized_flash_next(config) -> None:
    """Refuse a Flash-Next config carrying a ``quantization_config`` (Qwen4's -FP8 release) before any weight is
    read: the host n-gram table attaches the stored codes without their scales."""
    if getattr(config, "quantization_config", None) is None or find_flash_next_classes(config) is None:
        return
    raise ValueError(f"{type(config).__name__} carries a quantization_config. {FLASH_NEXT_QUANTIZED_REFUSAL}")


def reject_qwen4_composite_training(model: nn.Module) -> None:
    """Refuse a policy holding Qwen4's vision tower while :data:`COMPOSITE_TRAINING_REFUSAL` stands. A frozen
    reference or teacher trains nothing, so it may load the composite, whose forward on text rows is the tower's."""
    if COMPOSITE_TRAINING_REFUSAL is None or not any(
        isinstance(module, QWEN4_MOE_CLASSES.vision) for module in model.modules()
    ):
        return
    raise ValueError(
        f"Qwen4 (model_type qwen4_moe) loads for training only through its text tower: {COMPOSITE_TRAINING_REFUSAL}. "
        f"Set text_only_model: true for the policy. reattach_vision_tower.py restores the vision tower and the MTP "
        f"head on an export."
    )


def reject_qwen4_image_rows(config) -> None:
    """Refuse an image run's rows for a frozen Qwen4 model (a distillation teacher, a separate reference) while
    :data:`COMPOSITE_TRAINING_REFUSAL` stands: the policy trains on what that model scores."""
    if COMPOSITE_TRAINING_REFUSAL is None or find_flash_next_classes(config) is not QWEN4_MOE_CLASSES:
        return
    raise ValueError(
        f"This run's rows carry images, and its frozen teacher or reference is Qwen4 (model_type "
        f"{config.model_type}), which scores text rows only: {COMPOSITE_TRAINING_REFUSAL}. Use a teacher or "
        f"reference of another family for image rows, or train on text rows."
    )
