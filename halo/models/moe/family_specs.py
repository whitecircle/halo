"""Every MoE family's facts, declared once as a frozen :class:`MoEFamilySpec` and read by ``config.model_type``."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, replace
from functools import lru_cache

from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX
from halo.models.introspection.config_access import config_model_types, text_config
from halo.models.introspection.loops import MESSAGE_GATE_SUFFIX
from halo.models.moe.config_fields import has_routed_experts
from halo.models.moe.expert_layout import (
    GLU_PROJECTIONS,
    INTERLEAVED_GLU_ROOTS,
    SEPARATE_GLU_PROJECTIONS,
    W_GLU_PROJECTIONS,
    ExpertLayout,
    ExpertLayoutKind,
)

UNVALIDATED_FP8_ROLLOUT = "no GPU row has validated block-FP8 rollouts for the family"


@dataclass(frozen=True)
class NativeBalancingSlot:
    """``attrs`` are the dotted paths the slot answers to, live and hub. ``config_flag`` is the field an engine reads
    to decide whether to apply the tensor at all (LFM-2's ``use_expert_bias``)."""

    attrs: tuple[str, ...]
    config_flag: str | None = None


@dataclass(frozen=True)
class CompositeTextLayout:
    """Where a composite checkpoint stores what its text-only export keeps at the root: the tower's keys under
    ``composite_tower``, the head's under ``composite_head``, an ``mtp.*`` tail under ``composite_mtp_tail``. The
    defaults are transformers' multimodal wrapper layout."""

    tower: str = "model."
    composite_tower: str = "model.language_model."
    head: str = "lm_head."
    composite_head: str = "lm_head."
    mtp_tail: str = "mtp."
    composite_mtp_tail: str = "mtp."

    def to_composite_key(self, key: str) -> str:
        for own, composite in (
            (self.tower, self.composite_tower),
            (self.head, self.composite_head),
            (self.mtp_tail, self.composite_mtp_tail),
        ):
            if key.startswith(own):
                return composite + key[len(own) :]
        return key


@dataclass(frozen=True)
class EngineLoadedBuffers:
    """Hub tensors the trainer holds as buffers and an engine loads beside the parameters of one module, so a weight
    push must carry them. ``config_flag`` is the field that creates them on the engine, whose loader refuses the name
    without it."""

    attrs: tuple[str, ...]
    config_flag: str


@dataclass(frozen=True)
class FrozenSidecarScheme:
    """How a packed release stores a projection's sidecars, each a suffix on the weight's checkpoint key: the block
    scales, which load as ``<weight><block_scale_target>``; NVFP4's global scale, loaded as ``<hub_stem><global_scale>``
    and divided by ``<hub_stem><global_denominator>`` where the release stores one; and the sidecars a weight-only
    dequantization never reads. ``quant_method`` is the one the release's ``quantization_config`` declares."""

    quant_method: str
    block_scale: str
    block_scale_target: str
    global_scale: str
    global_denominator: str | None = None
    unread: tuple[str, ...] = ()


# The ``quant_method`` of NVIDIA ModelOpt's exports, which Inkling 2's and Muse Spark's releases declare.
MODELOPT_QUANT_METHOD = "modelopt"
# Inkling 2's: the block scales under transformers' ``_scale_inv`` conversion target, the global as an amax over a
# scalar denominator.
AMAX_DENOMINATOR_SIDECARS = FrozenSidecarScheme(
    MODELOPT_QUANT_METHOD, "_scale", "_scale_inv", "_amax", global_denominator="_outer_scale_denominator"
)
# ModelOpt's export: the global stored as it multiplies (``amax / 2688``), and a static activation scale beside it.
MODELOPT_SIDECARS = FrozenSidecarScheme(
    MODELOPT_QUANT_METHOD, "_weight_scale", "_weight_scale", "_weight_scale_2", unread=("_input_scale",)
)


@dataclass(frozen=True)
class FrozenExpertSlot:
    """One projection of a release's packed (NVFP4/MXFP8) expert layout: the live weight name, which the packed data
    takes, the release's stem for the global-scale sidecars, and how the release stores the sidecars."""

    weight: str
    hub_stem: str
    sidecars: FrozenSidecarScheme

    @property
    def scale(self) -> str:
        return f"{self.weight}{self.sidecars.block_scale_target}"

    @property
    def global_scale(self) -> str:
        return f"{self.hub_stem}{self.sidecars.global_scale}"

    @property
    def global_denominator(self) -> str | None:
        denominator = self.sidecars.global_denominator
        return None if denominator is None else f"{self.hub_stem}{denominator}"


@dataclass(frozen=True, eq=False)
class MoEFamilySpec:
    """Identity-compared, as each family has exactly one spec constant."""

    # The family's own first, then the composite wrappers and sibling spellings that carry it.
    model_types: tuple[str, ...]
    balancing_slot: NativeBalancingSlot | None = None
    # No pinned engine reads transformers' serialization of this config, so exports carry the source repo's
    # ``config.json`` and ``auto_map`` modules.
    exports_source_config_schema: bool = False
    # ``(live module, hub)`` spellings transformers renames only inside ``from_pretrained``.
    export_key_renames: tuple[tuple[str, str], ...] = ()
    expert_layout: ExpertLayout = ExpertLayout()
    # Every expert-weight attribute the EP layer may hold across its layouts (fused, separate, ETP).
    expert_weight_roots: tuple[str, ...] = GLU_PROJECTIONS
    # Tried in order.
    experts_container_attrs: tuple[str, ...] = ("experts",)
    shared_expert_attrs: tuple[str, ...] = ()
    # Reduction axis of the fused expert tensors as the family writes them: -1 = ``F.linear`` ``[E, N, K]``.
    fused_contraction_axis: int = -1
    # transformers' conversion-mapping keys for a vendor-namespace hub checkpoint.
    hub_conversion_keys: tuple[str, ...] = ()
    # The release's packed expert layout, one slot per projection, which ``frozen_quantized_experts`` keeps: the lazy
    # loader fills the slots and the EP layer builds its frozen banks from them.
    frozen_expert_slots: tuple[FrozenExpertSlot, ...] = ()
    # Why expert adapters trained over those frozen banks have no export, which refuses expert LoRA targets there.
    frozen_expert_lora_refusal: str | None = None
    # A composite transformers' CausalLM mapping does not name: ``text_only_model`` builds its text sub-config's class.
    text_only_layout: CompositeTextLayout | None = None
    supports_lazy_loading: bool = True
    # The release stores its experts in MXFP4 (``<proj>_blocks`` / ``<proj>_scales``), which the lazy loaders decode
    # to bf16 while reading (``Mxfp4Decode``). Checkpoint-native quantization neither flag admits takes
    # ``from_pretrained``.
    lazy_decodes_mxfp4: bool = False
    # The release stores its weights in static FP8 (``quant_method: fp8``, no block grid: one ``<name>_scale_inv``
    # per matrix, one per expert of a fused bank), which the lazy loaders decode to bf16 while reading
    # (``StaticFp8Decode``).
    lazy_decodes_static_fp8: bool = False
    supports_fp32_non_ep_params: bool = True
    supports_routing_replay: bool = True
    supports_gradient_checkpointing: bool = True
    # Its routed experts are the bias-free SwiGLU ``moe_backend: mok`` computes, proven by a GPU equivalence row.
    supports_mok: bool = False
    # Why expert TP computes another function for the family: it sums the partial outputs of an expert's
    # intermediate-axis shards after the combine, which holds only while the expert is linear past its activation.
    expert_tp_refusal: str | None = None
    # The special token that ends a rendered tool call, declared where it is no eos of the family's own
    # ``generation_config``, so a served turn runs past the call unless a request stops on it.
    tool_call_terminator: str | None = None
    # Why no online weight sync into the family's served model is validated.
    weight_sync_refusal: str | None = None
    # The rollout backends an engine run validated ``rollout_adapter_sync`` on for the family: its adapters load beside
    # the launch base, which lifts ``weight_sync_refusal`` and the engine client's ``ADAPTER_SYNC_REFUSAL`` there.
    adapter_sync_backends: tuple[str, ...] = ()
    # (path component suffix, reason) where an otherwise servable linear sits inside a module the engine cannot adapt.
    adapter_module_refusals: tuple[tuple[str, str], ...] = ()
    # Dense text towers (their ``model_type``) under the family's composite spelling that a full-weight sync takes, as
    # both engines did in a GPU row. ``rollout_adapter_sync`` still refuses them.
    synced_dense_towers: tuple[str, ...] = ()
    # Why no block-FP8 rollout server is validated for the family; None where a GPU row passed.
    fp8_rollout_refusal: str | None = UNVALIDATED_FP8_ROLLOUT
    # vLLM's reload rebuilds a module that received part of its tensors from uninitialized storage
    # (agent-docs/infrastructure/rollout-servers.md#partly-loaded-layers).
    engine_loaded_buffers: EngineLoadedBuffers | None = None
    # Why TRL's own vision collator and loss (DPO, KTO) do not train the family on images.
    refuses_trl_image_rows: str | None = None
    # Why no method trains the family on images: its composite's vision inputs reach no validated row.
    image_rows_refusal: str | None = None
    # Why the composite of the family's own remote modeling file does not train, where transformers' class does.
    remote_composite_refusal: str | None = None
    # Why its EP layer needs the release's own modeling file: transformers' class builds a block no EP layer claims.
    ep_layer_needs_remote_code: str | None = None
    # Why the family runs eager attention only.
    eager_only_attention: str | None = None
    # The toolkit's attention implementation the family runs on CUDA in place of the requested one (eager elsewhere).
    toolkit_attention: str | None = None
    # Its forward passes no ``position_ids`` into mask construction, so a packed row on a dense backend runs as
    # one causal sequence.
    dense_packing_leaks: bool = False
    # Its attention reads a token's row index, not only relative distance, so a left-padded row scores as another row.
    # A llama-4 query scale is read off the tower's rope parameters instead (:func:`attention_reads_row_positions`).
    attention_reads_row_positions: bool = False
    # The sequence mixer its forward reaches with no segment marker, so it carries every document of a
    # multi-document row into the next on every backend, named for the refusal.
    unmarked_sequence_mixer: str | None = None
    # The buffer its routers index by token id, one frozen expert assignment per row, which gives a new token no row.
    token_indexed_table: str | None = None

    def to_hub_key(self, key: str) -> str:
        for module_spelling, hub_spelling in self.export_key_renames:
            if module_spelling in key:
                return key.replace(module_spelling, hub_spelling, 1)
        return key


_E_SCORE_CORRECTION_BIAS = NativeBalancingSlot(("gate.e_score_correction_bias",))

# Ling-mini-2.0, Ring-mini-linear-2.0 and Ling-3.0 share one MoE block.
BAILING = MoEFamilySpec(
    model_types=("bailing_moe", "bailing_moe_linear", "bailing_hybrid"),
    dense_packing_leaks=True,
    expert_layout=ExpertLayout(ExpertLayoutKind.SEPARATE_GLU, SEPARATE_GLU_PROJECTIONS),
    balancing_slot=NativeBalancingSlot(("gate.expert_bias",)),
    shared_expert_attrs=("shared_experts",),
    engine_loaded_buffers=EngineLoadedBuffers(("gate.expert_bias",), config_flag="moe_router_enable_expert_bias"),
    ep_layer_needs_remote_code=(
        "transformers' own Ling 3.0 class builds BailingHybridMoE, and EPBailingMoELayer claims only the sparse MoE "
        "blocks of the release's modeling file"
    ),
)
COHERE2_MOE = MoEFamilySpec(
    model_types=("cohere2_moe", "cohere2_vision"),
    expert_layout=ExpertLayout(per_expert_keys=SEPARATE_GLU_PROJECTIONS),
    shared_expert_attrs=("shared_experts",),
    # No lazy load of the Command A+ checkpoint has been checked against from_pretrained.
    supports_lazy_loading=False,
    weight_sync_refusal=(
        "no end-to-end weight sync has been validated for the Cohere2 MoE family on either pinned "
        "rollout engine (agent-docs/models/cohere2-moe.md)"
    ),
)
DEEPSEEK_V4 = MoEFamilySpec(
    model_types=("deepseek_v4",),
    expert_layout=ExpertLayout(per_expert_keys=W_GLU_PROJECTIONS),
    balancing_slot=_E_SCORE_CORRECTION_BIAS,
    shared_expert_attrs=("shared_experts",),
    hub_conversion_keys=("deepseek_v4",),
    token_indexed_table="gate.tid2eid",
    attention_reads_row_positions=True,
    eager_only_attention=(
        "its head_dim=512 exceeds every flash kernel, SDPA and flex cannot carry its sink column, and its "
        "compressor concatenates KV entries after the mask is built"
    ),
)
GEMMA4 = MoEFamilySpec(
    model_types=("gemma4", "gemma4_text"),
    expert_layout=ExpertLayout(key_prefix=""),
    # Documented to fail at the first dispatch (agent-docs/models/gemma4.md); refused at load instead.
    supports_fp32_non_ep_params=False,
    # The sibling router passes only pre-weighted (indices, weights), with nothing to re-derive.
    supports_routing_replay=False,
)
# The remote-code revisions spell the expert container ``routed_experts`` and the shared expert in the singular.
GLM4 = MoEFamilySpec(
    model_types=("glm4_moe_lite",),
    expert_layout=ExpertLayout(ExpertLayoutKind.FUSED_SPLIT_PER_EXPERT, SEPARATE_GLU_PROJECTIONS),
    balancing_slot=_E_SCORE_CORRECTION_BIAS,
    experts_container_attrs=("experts", "routed_experts"),
    shared_expert_attrs=("shared_experts", "shared_expert"),
)
GLM5_NEXT = MoEFamilySpec(
    model_types=("glm5_next", "glm5_next_text"),
    dense_packing_leaks=True,
    expert_layout=ExpertLayout(ExpertLayoutKind.FUSED_SPLIT_PER_EXPERT, SEPARATE_GLU_PROJECTIONS),
    balancing_slot=_E_SCORE_CORRECTION_BIAS,
    shared_expert_attrs=("shared_experts",),
    hub_conversion_keys=("glm5_next",),
)
GPT_OSS = MoEFamilySpec(
    model_types=("gpt_oss",),
    tool_call_terminator="<|call|>",
    dense_packing_leaks=True,
    expert_layout=ExpertLayout(ExpertLayoutKind.INTERLEAVED_GLU),
    # The router's own logit-space bias, which vLLM and SGLang both load and route with.
    balancing_slot=NativeBalancingSlot(("router.bias",)),
    expert_weight_roots=INTERLEAVED_GLU_ROOTS,
    # Matmul convention [E, H, 2M] / [E, M, H]: nothing is transposed on the way out.
    fused_contraction_axis=1,
    lazy_decodes_mxfp4=True,
)
INKLING = MoEFamilySpec(
    # The composite config spells it ``inkling_mm_model``; no bare ``inkling`` spelling exists.
    model_types=("inkling_text", "inkling_mm_model"),
    balancing_slot=_E_SCORE_CORRECTION_BIAS,
    shared_expert_attrs=("shared_experts",),
    hub_conversion_keys=("inkling_mm_model",),
    # InklingShortConvolution reads seq_idx, but its call sites forward no kwargs.
    unmarked_sequence_mixer="depthwise causal short convolutions (on the projected K/V and around each sublayer)",
    weight_sync_refusal=(
        "no end-to-end weight sync into this family's served model has been validated on either pinned rollout engine"
    ),
)
# Inkling 2: 384 sigmoid-routed experts, no shared expert, softcapped SwiGLU. The composite spells ``inkling2``, the
# text tower ``inkling2_text``.
INKLING2 = MoEFamilySpec(
    model_types=("inkling2", "inkling2_text"),
    balancing_slot=_E_SCORE_CORRECTION_BIAS,
    # Declared so the absent slot registers as None (the block ships none), as LFM-2.
    shared_expert_attrs=("shared_experts",),
    hub_conversion_keys=("inkling2",),
    # ``w13_weight`` is the interleaved gate/up, ``w2_weight`` the down projection.
    frozen_expert_slots=(
        FrozenExpertSlot("gate_up_proj", "w13_weight", AMAX_DENOMINATOR_SIDECARS),
        FrozenExpertSlot("down_proj", "w2_weight", AMAX_DENOMINATOR_SIDECARS),
    ),
    # Every attention layer adds a learned relative-logits bias and a query-conditioned sink, which only the eager
    # path and this kernel carry. The short convolutions read the document starts of a packed row through the
    # family's patches (halo/models/families/inkling2.py).
    toolkit_attention=INKLING2_RELATIVE_FLEX,
    weight_sync_refusal=(
        "no end-to-end weight sync into this family's served model has been validated on either pinned rollout engine"
    ),
    # Attention LoRA over the release's frozen experts, the adapters loaded by vLLM beside its launch base.
    adapter_sync_backends=("vllm",),
)
# Inkling-2-Mini: Inkling 2's layers, a span of them looped (``loop_config``: each pass restarts from the pre-loop
# states and reads the previous pass through four message gates per layer). Its checkpoint keeps Inkling 2's
# expert layout. vLLM serves its attention adapters; a replayed selection would need one per pass.
INKLING2_LOOP = replace(
    INKLING2,
    model_types=("inkling2_loop", "inkling2_loop_text"),
    hub_conversion_keys=("inkling2_loop",),
    adapter_sync_backends=("vllm",),
    adapter_module_refusals=(
        (
            MESSAGE_GATE_SUFFIX,
            "the engine's controllers are plain parameters and serve no LoRA on loop message-gate modules. "
            "Use attention projection targets instead",
        ),
    ),
    supports_routing_replay=False,
)
# Inkling 2's attention linears, each in a projection module of its own since transformers 5.24, so LoRA targets the
# ``linear`` under it: a recipe's attention targets and what vLLM serves.
INKLING2_ATTENTION_LINEARS = (
    "q_proj.linear",
    "k_proj.linear",
    "v_proj.linear",
    "relative_position_bias.linear",
    "o_proj.linear",
)
# Each Inkling 2 attention linear as Halo 1.3.0rc2, which shipped transformers 5.23, named it under ``self_attn``, and
# its path since.
INKLING2_PRE_524_ATTENTION_NAMES = {
    "q_proj": "q_proj.linear",
    "k_proj": "k_proj.linear",
    "v_proj": "v_proj.linear",
    "r_proj": "relative_position_bias.linear",
    "o_proj": "o_proj.linear",
    "gate_proj": "o_proj.gate_proj",
}
# A whole decoder-layer attention path (PEFT's ``base_model.model.`` prefix optional), under the composite's
# ``language_model`` or the text class's ``model``: the vision tower's ``self_attn.{q,k,v}_proj`` stay plain linears.
_INKLING2_DECODER_ATTENTION = re.compile(
    r"(?:base_model\.model\.)?(?:model\.)?(?:language_model\.)?layers\.\d+\.self_attn\.(\w+)"
)


def inkling2_pre_524_adapter_reason(model_type: str | None, module_paths: Iterable[str]) -> str | None:
    """Why an Inkling 2 adapter addressing ``module_paths`` was saved on Halo 1.3.0rc2, which shipped transformers 5.23
    and its plain attention linears, or ``None`` for another family or the current layout."""
    if find_moe_family_spec(model_type) is not INKLING2:
        return None
    old = sorted(
        path
        for path in module_paths
        if (match := _INKLING2_DECODER_ATTENTION.fullmatch(path)) and match[1] in INKLING2_PRE_524_ATTENTION_NAMES
    )
    if not old:
        return None
    renames = ", ".join(f"{name} to {path}" for name, path in INKLING2_PRE_524_ATTENTION_NAMES.items())
    return (
        f"it was saved on Halo 1.3.0rc2, which shipped transformers 5.23 and kept Inkling 2's attention projections as "
        f"plain linears (e.g. {old[0]}). Since transformers 5.24 each is inside a projection module ({renames}), "
        f"so its keys name no linear on this release. Load, merge or export it on the 1.3.0rc2 image "
        f"(public.ecr.aws/whitecircle/halo:hopper-1.3.0rc2 or public.ecr.aws/whitecircle/halo:blackwell-1.3.0rc2), "
        f"or train it again here with the attention targets {', '.join(INKLING2_ATTENTION_LINEARS)}"
    )


# GLM-4 MoE Lite's layout under a hub spelling of its own, pinned to transformers' ``laguna`` WeightRenaming entries.
LAGUNA = MoEFamilySpec(
    model_types=("laguna",),
    expert_layout=ExpertLayout(ExpertLayoutKind.FUSED_SPLIT_PER_EXPERT, SEPARATE_GLU_PROJECTIONS),
    balancing_slot=NativeBalancingSlot(("gate.e_score_correction_bias", "experts.e_score_correction_bias")),
    export_key_renames=(
        ("gate.e_score_correction_bias", "experts.e_score_correction_bias"),
        ("shared_experts.", "shared_expert."),
    ),
    experts_container_attrs=("experts", "routed_experts"),
    shared_expert_attrs=("shared_experts", "shared_expert"),
)
LFM2 = MoEFamilySpec(
    model_types=("lfm2_moe", "lfm2_vl"),
    expert_layout=ExpertLayout(ExpertLayoutKind.FUSED_SPLIT_PER_EXPERT, W_GLU_PROJECTIONS),
    balancing_slot=NativeBalancingSlot(("expert_bias",), config_flag="use_expert_bias"),
    shared_expert_attrs=("shared_experts",),
)
MISTRAL4 = MoEFamilySpec(
    # The published Mistral-Small-4 checkpoints are composite: ``mistral3`` wrapping a ``mistral4`` text tower. The
    # root spelling stays for the lookups that read the root type alone; a dense ``ministral3`` or ``mistral`` tower
    # under it resolves to no family (:func:`find_moe_family_spec_for_config`).
    model_types=("mistral4", "mistral3"),
    shared_expert_attrs=("shared_experts",),
    # mistralai/Mistral-Small-4-119B-2603, as published.
    lazy_decodes_static_fp8=True,
    # Ministral 3 (tests/gpu/trainers/grpo/test_weight_push_exact.py --family mistral3, Ministral 3 3B). Devstral Small 2
    # is the same tower, admitted by type with no row run on it.
    synced_dense_towers=("ministral3",),
)
# Muse Spark: 256 sigmoid-routed experts on a latent, no shared expert. The composite spells ``muse_spark``, the text
# tower ``muse_spark_text``; transformers ships no text-only CausalLM for it. Neither engine client takes it
# (``UNSERVABLE_MODEL_TYPES``), which refuses online RL before any family refusal could.
MUSE_SPARK = MoEFamilySpec(
    model_types=("muse_spark", "muse_spark_text"),
    balancing_slot=_E_SCORE_CORRECTION_BIAS,
    # The NVFP4 release: gate_up's global scale is per expert and half. Its first and last layers keep bf16 experts.
    frozen_expert_slots=(
        FrozenExpertSlot("gate_up_proj", "gate_up_proj", MODELOPT_SIDECARS),
        FrozenExpertSlot("down_proj", "down_proj", MODELOPT_SIDECARS),
    ),
    frozen_expert_lora_refusal=(
        "no merge folds a delta into the packed experts and no pinned engine serves the family's adapters, so expert "
        "adapters trained over them could not leave Halo"
    ),
    expert_tp_refusal=(
        "each expert's output passes experts.post_expert_norm, an RMS norm over the whole latent, before its routing "
        "weight, so a norm over one expert-TP shard's partial output is not the norm of their sum"
    ),
    image_rows_refusal=(
        "no row has carried MuseSparkProcessor's pixel inputs through Halo's VLM collator to its vision tower and "
        "projector, so nothing shows an image row would train the function the release computes"
    ),
)
# Muse Spark's text-tower attention, which its recipes target by pattern: the vision tower names q/k/v_proj too, and
# ``gate_proj`` alone names the expert gate.
MUSE_SPARK_ATTENTION_TARGETS = r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj|gate_proj)"
# Gateless experts on a latent, stored per expert; no ``per_expert_keys``, as there is no gate half to name. Both engines
# parse the release's own config schema (``llm_config``, ``vit_hidden_size``), which transformers absorbs at load.
NEMOTRON_H = MoEFamilySpec(
    model_types=("nemotron_h", "nemotron_h_omni"),
    expert_layout=ExpertLayout(ExpertLayoutKind.SEPARATE_MLP),
    balancing_slot=_E_SCORE_CORRECTION_BIAS,
    exports_source_config_schema=True,
    shared_expert_attrs=("shared_experts",),
    text_only_layout=CompositeTextLayout(
        tower="backbone.",
        composite_tower="language_model.backbone.",
        composite_head="language_model.lm_head.",
        composite_mtp_tail="language_model.mtp.",
    ),
    weight_sync_refusal=(
        "both pinned rollout engines serve the release, and no online update into either has been validated end to "
        "end (agent-docs/models/nemotron-h.md#rl-weight-sync says what lifts this)"
    ),
    refuses_trl_image_rows=(
        "TRL's vision path computes no reference ahead of training, so a full fine-tune holds the unsharded frozen "
        "reference on every GPU beside the policy, and neither method has been validated on this family's images"
    ),
    remote_composite_refusal=(
        "its forward hands the text tower no segment marker, so packed documents would cross the Mamba layers, reads "
        "no image_grid_hw, and trains Radio's layer scale, which no engine reads"
    ),
)
QWEN3 = MoEFamilySpec(
    model_types=("qwen3_moe",),
    expert_layout=ExpertLayout(ExpertLayoutKind.SEPARATE_GLU, SEPARATE_GLU_PROJECTIONS),
    supports_mok=True,
)
# Qwen3.6 ships under these same types.
QWEN3_5 = MoEFamilySpec(
    model_types=("qwen3_5_moe", "qwen3_5_moe_text"),
    expert_layout=ExpertLayout(per_expert_keys=SEPARATE_GLU_PROJECTIONS),
    shared_expert_attrs=("shared_expert",),
    fp8_rollout_refusal=None,
    supports_mok=True,
)
# Qwen3.5-MoE's block with a router that renormalizes only under ``norm_topk_prob``; the hub stores the experts
# one tensor per expert, which transformers fuses on load.
QWEN3_NEXT = MoEFamilySpec(
    model_types=("qwen3_next",),
    expert_layout=ExpertLayout(ExpertLayoutKind.FUSED_SPLIT_PER_EXPERT, SEPARATE_GLU_PROJECTIONS),
    shared_expert_attrs=("shared_expert",),
    weight_sync_refusal=(
        "both pinned rollout engines register Qwen3NextForCausalLM and load the per-expert keys the gather emits, "
        "but no online update into either has been validated end to end"
    ),
)
# Qwen3.8-Flash-Next: Qwen3-Next's router over Qwen3.5-MoE's block, its experts fused on the hub too. Qwen4
# (qwen4_moe), whose classes transformers generates as renamed copies of Flash-Next's, ships the same block and layout.
QWEN4_EXP = MoEFamilySpec(
    model_types=("qwen4_exp", "qwen4_exp_text", "qwen4_moe", "qwen4_moe_text"),
    expert_layout=ExpertLayout(per_expert_keys=SEPARATE_GLU_PROJECTIONS),
    shared_expert_attrs=("shared_expert",),
)
STEP3P7 = MoEFamilySpec(
    model_types=("step3p7", "step3p5"),
    balancing_slot=_E_SCORE_CORRECTION_BIAS,
    # The pinned server reads the family only through the release's own config.json and auto_map modules.
    exports_source_config_schema=True,
    shared_expert_attrs=("shared_experts",),
    hub_conversion_keys=("step3p7", "step3p5_vision"),
)
ZAYA = MoEFamilySpec(
    model_types=("zaya",),
    # The gate's cross-layer EDA state leaves replay undefined and re-wraps under per-layer recompute.
    supports_routing_replay=False,
    supports_gradient_checkpointing=False,
)

MOE_FAMILY_SPECS: tuple[MoEFamilySpec, ...] = (
    BAILING,
    COHERE2_MOE,
    DEEPSEEK_V4,
    GEMMA4,
    GLM4,
    GLM5_NEXT,
    GPT_OSS,
    INKLING,
    INKLING2,
    INKLING2_LOOP,
    LAGUNA,
    LFM2,
    MISTRAL4,
    MUSE_SPARK,
    NEMOTRON_H,
    QWEN3,
    QWEN3_5,
    QWEN3_NEXT,
    QWEN4_EXP,
    STEP3P7,
    ZAYA,
)


def _index_by_model_type(specs: tuple[MoEFamilySpec, ...]) -> dict[str, MoEFamilySpec]:
    by_model_type: dict[str, MoEFamilySpec] = {}
    for spec in specs:
        for model_type in spec.model_types:
            if by_model_type.setdefault(model_type, spec) is not spec:
                raise ValueError(f"model_type {model_type!r} is claimed by two MoE family specs")
    return by_model_type


_SPECS_BY_MODEL_TYPE = _index_by_model_type(MOE_FAMILY_SPECS)


def find_moe_family_spec(model_type: str | None) -> MoEFamilySpec | None:
    return _SPECS_BY_MODEL_TYPE.get(model_type or "")


def moe_model_types() -> frozenset[str]:
    return frozenset(_SPECS_BY_MODEL_TYPE)


def find_moe_family_spec_for_config(config) -> MoEFamilySpec | None:
    """The family of ``config``'s text tower, the root's own type where it has none. A composite spelling
    (``mistral3``, ``lfm2_vl``, ``cohere2_vision``) names a family only through a tower of that family, as the same
    spelling also wraps dense towers (``ministral3``, ``mistral``, ``lfm2``, ``cohere2``). The lookups that read a
    checkpoint's root type alone (the sharded EP save and its merge, the expert-adapter merge) take
    :func:`find_moe_family_spec`."""
    if config is None:
        return None
    return find_moe_family_spec(
        getattr(text_config(config), "model_type", None) or getattr(config, "model_type", None)
    )


def moe_family_spellings(config) -> frozenset[MoEFamilySpec]:
    """Every family a ``model_type`` of ``config`` spells, the composite's root included: what a dense tower under a
    family's composite spelling (:func:`find_moe_family_spec_for_config` names none) is refused by."""
    return frozenset(spec for model_type in config_model_types(config) if (spec := find_moe_family_spec(model_type)))


def llama_4_scaling_beta(config) -> float:
    """The beta of the llama-4 query scale the text tower applies past its ``original_max_position_embeddings``
    (Mistral 4, Ministral 3), read from its ``rope_parameters``; 0 for a tower with none."""
    tower = text_config(config) if config is not None else None
    rope = getattr(tower, "rope_parameters", None) or {}
    return float(rope.get("llama_4_scaling_beta") or 0.0)


def llama_4_query_scale_start(config) -> int | None:
    """The first position the text tower's llama-4 query scale moves (its ``original_max_position_embeddings``), ``None``
    for a tower that scales no query (:func:`llama_4_scaling_beta` of 0)."""
    if llama_4_scaling_beta(config) <= 0:
        return None
    tower = text_config(config)
    start = (getattr(tower, "rope_parameters", None) or {}).get("original_max_position_embeddings")
    if not start:
        raise ValueError(
            f"The {getattr(tower, 'model_type', None)} text tower sets llama_4_scaling_beta but no "
            f"original_max_position_embeddings in rope_parameters, where its attention reads the scale's start. Add "
            f"the release's value there."
        )
    return int(start)


def composite_text_layout(spec: MoEFamilySpec | None) -> CompositeTextLayout:
    """Where a multimodal checkpoint keeps its text tower: the family's ``text_only_layout``, else transformers'
    ``model.language_model.``."""
    return (spec.text_only_layout if spec is not None else None) or CompositeTextLayout()


def attention_reads_row_positions(config) -> bool:
    """Whether the text tower's attention reads a token's row index: its family says so, or it scales queries by
    position (a nonzero llama-4 beta). Read off the tower, since a composite also wraps dense towers."""
    spec = find_moe_family_spec_for_config(config)
    return (spec is not None and spec.attention_reads_row_positions) or llama_4_scaling_beta(config) > 0


def wraps_experts(config, *, ep_layers_requested: bool) -> bool:
    """Only a family with a spec has an EP layer to put in place (Mixtral keeps the stock experts)."""
    return ep_layers_requested and has_routed_experts(config) and find_moe_family_spec_for_config(config) is not None


@lru_cache(maxsize=1)
def expert_weight_roots() -> frozenset[str]:
    return frozenset(root for spec in MOE_FAMILY_SPECS for root in spec.expert_weight_roots)


@lru_cache(maxsize=1)
def shared_expert_attrs() -> frozenset[str]:
    """Replicated, and free to name raw parameters like the routed ones (Inkling's ``shared_experts.gate_proj``), so an
    expert-weight grouping leaves it out."""
    return frozenset(attr for spec in MOE_FAMILY_SPECS for attr in spec.shared_expert_attrs)


@lru_cache(maxsize=1)
def experts_container_attrs() -> tuple[str, ...]:
    """Longest first, so a matcher trying them in order never shadows a longer spelling with one it contains."""
    attrs = {attr for spec in MOE_FAMILY_SPECS for attr in spec.experts_container_attrs}
    return tuple(sorted(attrs, key=lambda attr: (-len(attr), attr)))


@lru_cache(maxsize=1)
def frozen_expert_sidecar_attrs() -> tuple[str, ...]:
    """The per-expert sidecars of every declared frozen slot (block scales, NVFP4's global scale), which shard on the
    expert axis with their weight; a scalar denominator replicates."""
    slots = (slot for spec in MOE_FAMILY_SPECS for slot in spec.frozen_expert_slots)
    return tuple(dict.fromkeys(name for slot in slots for name in (slot.scale, slot.global_scale)))


@lru_cache(maxsize=1)
def per_expert_layouts() -> tuple[tuple[str, str, str], ...]:
    """What a fused-to-per-expert conversion may emit and what the lazy loader may fuse back."""
    return tuple(dict.fromkeys(keys for spec in MOE_FAMILY_SPECS if (keys := spec.expert_layout.per_expert_keys)))


@lru_cache(maxsize=1)
def per_expert_hub_model_types() -> tuple[str, ...]:
    """What ``unfuse_moe_experts.py`` may convert."""
    return tuple(
        sorted(mt for spec in MOE_FAMILY_SPECS if spec.expert_layout.per_expert_keys for mt in spec.model_types)
    )


@lru_cache(maxsize=1)
def per_expert_fusion_map() -> dict[str, tuple[str, int]]:
    """``{"<name>.weight": (fusion_group, position)}``. Two families spelling one name at different positions raise, as
    the lazy load would fuse one family's gate/up halves swapped, at identical shapes."""
    fusion: dict[str, tuple[str, int]] = {}
    claimed_by: dict[str, str] = {}
    for spec in MOE_FAMILY_SPECS:
        if spec.expert_layout.per_expert_keys is None:
            continue
        gate, up, down = spec.expert_layout.per_expert_keys
        for name, slot in ((gate, ("gate_up", 0)), (up, ("gate_up", 1)), (down, ("down", 0))):
            key = f"{name}.weight"
            if fusion.setdefault(key, slot) != slot:
                raise ValueError(
                    f"per-expert projection '{key}' is claimed as {fusion[key]} by {claimed_by[key]} and as {slot} "
                    f"by {spec.model_types[0]}; one of the two families' experts would be fused with its gate/up "
                    f"halves swapped."
                )
            claimed_by.setdefault(key, spec.model_types[0])
    return fusion
