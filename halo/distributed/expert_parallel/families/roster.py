"""The EP family roster: one import per family layer, the HF MoE block each one replaces, and the layer lookups."""

from halo.distributed.expert_parallel.families.bailing import EPBailingMoELayer  # noqa: F401
from halo.distributed.expert_parallel.families.cohere2_moe import EPCohere2MoELayer  # noqa: F401
from halo.distributed.expert_parallel.families.deepseek_v4 import EPDeepseekV4MoELayer  # noqa: F401
from halo.distributed.expert_parallel.families.gemma4 import EPGemma4MoELayer  # noqa: F401
from halo.distributed.expert_parallel.families.glm4 import EPGlm4MoELayer  # noqa: F401
from halo.distributed.expert_parallel.families.glm5_next import EPGlm5NextMoELayer  # noqa: F401
from halo.distributed.expert_parallel.families.gpt_oss import EPGptOssMoELayer  # noqa: F401
from halo.distributed.expert_parallel.families.inkling import EPInklingMoELayer  # noqa: F401
from halo.distributed.expert_parallel.families.inkling2 import (  # noqa: F401
    EPInkling2LoopMoELayer,
    EPInkling2MoELayer,
)
from halo.distributed.expert_parallel.families.laguna import EPLagunaMoELayer  # noqa: F401
from halo.distributed.expert_parallel.families.lfm2 import EPLfm2MoELayer  # noqa: F401
from halo.distributed.expert_parallel.families.mistral4 import EPMistral4MoELayer  # noqa: F401
from halo.distributed.expert_parallel.families.muse_spark import EPMuseSparkMoELayer  # noqa: F401
from halo.distributed.expert_parallel.families.nemotron_h import EPNemotronHMoELayer  # noqa: F401
from halo.distributed.expert_parallel.families.qwen3 import EPQwen3MoELayer  # noqa: F401
from halo.distributed.expert_parallel.families.qwen3_5 import EPQwen3_5MoELayer  # noqa: F401
from halo.distributed.expert_parallel.families.qwen3_next import EPQwen3NextMoELayer  # noqa: F401
from halo.distributed.expert_parallel.families.qwen4_exp import EPQwen4ExpMoELayer  # noqa: F401
from halo.distributed.expert_parallel.families.step3p7 import EPStep3p7MoELayer  # noqa: F401
from halo.distributed.expert_parallel.families.zaya import EPZayaMoELayer  # noqa: F401
from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.models.moe.family_specs import MoEFamilySpec, find_moe_family_spec_for_config
from halo.subclass_registry import build_class_claim_map, iter_subclasses

# Walks the subclass tree the imports above populate; raises on an HF class name two families claim.
MOE_LAYER_MAP: dict[str, type[EPMoELayerBase]] = build_class_claim_map(EPMoELayerBase, "HF MoE class name")


def ep_layer_classes() -> list[type[EPMoELayerBase]]:
    return iter_subclasses(EPMoELayerBase)


def ep_layer_classes_for_config(config) -> list[type[EPMoELayerBase]]:
    """The EP layer classes of ``config``'s family, read through its text tower
    (:func:`~halo.models.moe.family_specs.find_moe_family_spec_for_config`), for gates that run without a live layer."""
    spec = find_moe_family_spec_for_config(config)
    return [cls for cls in ep_layer_classes() if spec is not None and vars(cls).get("FAMILY") is spec]


def frozen_bank_families() -> tuple[MoEFamilySpec, ...]:
    """The families whose EP layer holds frozen quantized expert banks (``SUPPORTS_FROZEN_BANKS``)."""
    return tuple(dict.fromkeys(cls.FAMILY for cls in ep_layer_classes() if cls.SUPPORTS_FROZEN_BANKS))
