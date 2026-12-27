"""The parallelism flags a script parses (``ParallelismArguments``) and the ``ParallelismConfig`` they build."""

import logging
import math
from dataclasses import dataclass, field, fields

from halo.config_validation import ValidatedConfig, present, require_int
from halo.distributed.expert_parallel.config import EPBufferBackend, MoEBackend
from halo.distributed.parallelism_config import ParallelismConfig
from halo.distributed.parallelism_rules import AXES, EPScope, PPSchedule, reject_cross_domain_determinism
from halo.env import env_str
from halo.kernels.lowp.spec import (
    LowpActivationPrecision,
    LowpBackend,
    LowpBackwardPrecision,
    LowpPrecision,
    LowpSpec,
)
from halo.models.moe.expert_lora_spec import ExpertLoraSpec, expert_target_projections
from halo.models.moe.family_specs import INKLING2_PRE_524_ATTENTION_NAMES, MUSE_SPARK_ATTENTION_TARGETS
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)


@dataclass
class ParallelismArguments(ValidatedConfig):
    """The YAML/CLI spelling of every ``ParallelismConfig`` knob; that class validates ranges and combinations, this
    one refuses only a size that is not an int."""

    expert_parallel_size: int = field(
        default=ParallelismConfig.ep_size,
        metadata={
            "help": "Expert-parallel size: the ranks one DeepEP all-to-all spans, each holding num_experts / "
            "expert_parallel_size experts (> 1 enables EP on a MoE model). The EP group of expert_parallel_size × "
            "expert_tensor_parallel_size ranks must divide the NVLink domain when node-local, or world_size when "
            "cross-node. See agent-docs/parallelism/expert-parallelism.md#ep-grouping."
        },
    )
    ep_scope: EPScope = field(
        default=ParallelismConfig.ep_scope,
        metadata={
            "help": "Where EP groups sit: 'node' keeps each inside one NVLink domain, 'global' spans domains over "
            "RDMA, and 'auto' picks 'node' when the EP group (expert_parallel_size × expert_tensor_parallel_size) "
            "fits the domain. See agent-docs/parallelism/expert-parallelism.md#ep-grouping."
        },
    )
    merge_expert_lora_on_save: bool = field(
        default=ParallelismConfig.merge_expert_lora_on_save,
        metadata={
            "help": "Fold the native expert LoRA delta, and any attention adapters, into the base on save so each "
            "checkpoint is a merged, servable HF model; the frozen base itself never changes. Training checkpoints "
            "also keep the unmerged adapter in resume_adapter/ for resume, and false writes a standalone adapter "
            "file instead. See agent-docs/reference/checkpoints.md#merge-on-save-checkpoints."
        },
    )
    fp32_router: bool = field(
        default=ParallelismConfig.ep_fp32_router,
        metadata={
            "help": "Keep EP router weights as FP32 masters with an FP32 routing matmul, except where FSDP2 wraps an "
            "ep_group_size == 1 router under fsdp_shard_ep1_experts and its BF16 param policy owns the compute dtype, "
            "unless the family upcasts at use. "
            "fp32_non_ep_params implies it; Gemma 4 ignores it with a warning, and a run building no EP layers refuses "
            "it. "
            "See agent-docs/parallelism/expert-parallelism.md#precision-control."
        },
    )
    fp32_experts: bool = field(
        default=ParallelismConfig.ep_fp32_experts,
        metadata={
            "help": "Keep EP expert weights as FP32 masters; compute stays BF16 under autocast. Skipped with a "
            "warning at ep_group_size == 1 under fsdp_shard_ep1_experts, where FSDP2's BF16 param policy casts the "
            "replicated experts anyway: set fsdp_shard_ep1_experts: false for FP32 experts there. A run building no "
            "EP layers refuses it. "
            "See agent-docs/parallelism/expert-parallelism.md#precision-control."
        },
    )
    fp32_non_ep_params: bool = field(
        default=ParallelismConfig.fp32_non_ep_params,
        metadata={
            "help": "Keep non-expert (dense) parameters as FP32 masters for stable optimizer updates; compute stays "
            "BF16 under autocast. See agent-docs/reference/configuration-reference.md#parallelismconfig."
        },
    )
    fp32_grad_reduce: bool = field(
        default=ParallelismConfig.fp32_grad_reduce,
        metadata={
            "help": "Reduce gradients across ranks in FP32 while parameters stay BF16 (the FSDP2 reduce dtype and "
            "the EP, TP and QLoRA reductions), at about twice the bandwidth on that collective. Independent of "
            "fp32_non_ep_params, which implies it for the FSDP2 reduce dtype only. "
            "See agent-docs/optimization/bf16-optimizer.md#master-weight-and-grad-reduce-options."
        },
    )
    bf16_optimizer: bool | None = field(
        default=ParallelismConfig.bf16_optimizer,
        metadata={
            "help": "Use AdamWBF16 (BF16 master weights with stochastic rounding, 6 B/param); unset = auto, on under "
            "bf16 with the default AdamW and off under replicated DDP. False builds the stock AdamW over the "
            "parameters as loaded, BF16 under bf16. See agent-docs/optimization/bf16-optimizer.md#usage."
        },
    )
    use_grouped_gemm: bool = field(
        default=ParallelismConfig.use_grouped_gemm,
        metadata={
            "help": "Run MoE expert matmuls through F.grouped_mm on SM90+ hardware, wrapping the MoE layers even at "
            "expert_parallel_size 1, so an MoE model under accelerate launch is rejected at load: launch with "
            "torchrun or set this false. "
            "See agent-docs/optimization/grouped-gemm.md#standalone-grouped-gemm-mode."
        },
    )
    lowp_precision: LowpPrecision = field(
        default=LowpSpec.precision,
        metadata={
            "help": "Low-precision forward GEMM operands for dense MLP and MoE expert matmuls over BF16/FP32 masters, "
            "parameters and checkpoints unchanged: 'bf16' (off), 'fp8' (mxfp8), 'fp4' (nvfp4) or 'mxfp4'. SFT and "
            "teacher distillation (on the student) only. "
            "See agent-docs/optimization/low-precision-moe-kernels.md#usage."
        },
    )
    lowp_backend: LowpBackend = field(
        default=LowpSpec.backend,
        metadata={
            "help": "'simulated' (the block-scaled fake-quant QAT oracle, any GPU) or 'native' (the MoE experts on "
            "DeepGEMM's fp8 kernels: FP8 x FP8 for 'fp8', FP8 activations x MXFP4 weights for 'mxfp4'; Blackwell "
            "image, lowp_apply_dense_mlp false). Under moe_backend 'mok' it runs MoK's MXFP8 kernels, with "
            "lowp_precision 'fp8' and lowp_backward_precision 'fp8'. "
            "See agent-docs/optimization/low-precision-moe-kernels.md#deepgemm-the-native-fp8fp4-path."
        },
    )
    lowp_backward_precision: LowpBackwardPrecision = field(
        default=LowpSpec.backward_precision,
        metadata={
            "help": "Precision of the expert backward GEMMs (dgrad and wgrad): 'bf16' or 'fp8' (e4m3, the gradient "
            "cast per 1x128 for the dgrad and per 128x1 for the wgrad; lowp_backend 'native' only). Under "
            "moe_backend 'mok', 'fp8' is MoK's MXFP8 backward (e4m3 with an e8m0 scale per 32 elements)."
        },
    )
    lowp_activation_precision: LowpActivationPrecision = field(
        default=LowpSpec.activation_precision,
        metadata={
            "help": "The low-precision GEMMs' activation operand: 'match' (the weight's own format, W8A8 or W4A4), "
            "'bf16' (unquantized, W8A16 or W4A16, the numerics a weight-only export serves) or 'fp8' (e4m3 with a "
            "power-of-two scale per 1x128 block, the cast native DeepGEMM gives its activations: W4A8 for 'fp4' and "
            "'mxfp4'). 'fp8' is refused beside lowp_precision 'fp8', 'bf16' under lowp_backend 'native'. "
            "See agent-docs/optimization/low-precision-moe-kernels.md#activation-precision."
        },
    )
    lowp_apply_dense_mlp: bool = field(
        default=LowpSpec.apply_dense_mlp,
        metadata={
            "help": "Apply lowp_precision to dense MLP projections (gate/up/down). Set False to keep "
            "dense MLPs in bf16 (e.g. low precision on MoE experts only)."
        },
    )
    lowp_apply_moe_experts: bool = field(
        default=LowpSpec.apply_moe_experts,
        metadata={"help": "Apply lowp_precision to MoE expert grouped GEMMs; false keeps the experts in bf16."},
    )
    lowp_keep_first_blocks: int = field(
        default=LowpSpec.keep_first_blocks,
        metadata={
            "help": "Leading transformer blocks kept in bf16 under lowp_precision (the NVFP4 recipe: the first "
            "blocks are the most precision-sensitive)."
        },
    )
    lowp_keep_last_blocks: int = field(
        default=LowpSpec.keep_last_blocks,
        metadata={
            "help": "Trailing transformer blocks kept in bf16 under lowp_precision (NVFP4 recipes keep about 15% of "
            "the blocks, mostly the last ones)."
        },
    )
    max_concurrent_loading: int | None = field(
        default=ParallelismConfig.max_concurrent_loading,
        metadata={
            "help": "Most ranks per node loading the model, or reading and writing optimizer shards, at once; unset "
            "derives half the node width, capped at 4. An explicit value is used verbatim: 1 goes one at a time on "
            "CPU-RAM-constrained hosts, 0 all at once. "
            "See agent-docs/parallelism/multi-node.md#model-loading."
        },
    )
    ep_lazy_loading: bool = field(
        default=ParallelismConfig.ep_lazy_loading,
        metadata={
            "help": "Load an EP model by lazy safetensors slicing, each rank reading only its own expert slice "
            "(meta init, low CPU RAM); false loads with from_pretrained and patches EP afterwards. "
            "See agent-docs/parallelism/expert-parallelism.md#model-loading."
        },
    )
    frozen_quantized_experts: bool = field(
        default=ParallelismConfig.frozen_quantized_experts,
        metadata={
            "help": "Keep a block-scaled release's routed experts in their shipped NVFP4/MXFP8 layout as a frozen "
            "base, dequantized per expert GEMM, instead of a bf16 copy. "
            "See agent-docs/optimization/low-precision-moe-kernels.md#frozen-expert-banks."
        },
    )
    ep_buffer_backend: EPBufferBackend = field(
        default=ParallelismConfig.ep_buffer_backend,
        metadata={
            "help": "DeepEP all-to-all transport: 'auto'/'elastic' is the ElasticBuffer over NCCL Gin (cross-node "
            "capable), 'legacy' the CUDA-IPC Buffer (numerically identical, intranode only). Pick 'legacy' for "
            "long-context ep8, where elastic at about 64k tokens/rank or more deadlocks its combine against FSDP2. "
            "See agent-docs/infrastructure/deepep.md#transport-backend."
        },
    )
    moe_backend: MoEBackend = field(
        default=ParallelismConfig.moe_backend,
        metadata={
            "help": "Routed-expert path: 'deepep' (DeepEP dispatch, grouped GEMMs, combine) or 'mok' (Mixture-of-Kittens' "
            "fused dispatch + SwiGLU experts + combine megakernels over NVLink; Blackwell image, families that "
            "declare it, ep_size 1, 4 or 8 in one NVLink domain, a declared row length). "
            "See agent-docs/parallelism/expert-parallelism.md#mixture-of-kittens-backend."
        },
    )
    context_parallel_size: int = field(
        default=ParallelismConfig.cp_size,
        metadata={
            "help": "Context-parallel (Ulysses) size: each sequence is split across this many ranks of one NVLink "
            "domain. Not compatible with tensor parallelism, expert-tensor parallelism, pipeline parallelism or the "
            "padding-free collator, and refused by a trainer that does not declare it. "
            "See agent-docs/parallelism/context-parallelism.md#requirements."
        },
    )
    tensor_parallel_size: int = field(
        default=ParallelismConfig.tp_size,
        metadata={
            "help": "Tensor-parallel size (> 1 enables TP): attention, MLP and the lm_head's vocab dim (a tied "
            "embedding's too) on a dense model, attention only on a MoE; it must divide "
            "the NVLink domain, and FSDP2 data-parallelizes across the TP groups. Not compatible with context, "
            "expert-tensor or pipeline parallelism, or with any LoRA."
        },
    )
    expert_tensor_parallel_size: int = field(
        default=ParallelismConfig.expert_tp_size,
        metadata={
            "help": "Expert-FFN tensor-parallel size: shards each expert's gate_up_proj and down_proj across this "
            "many ranks of one NVLink domain, cutting per-rank expert memory by the same factor. Combines with "
            "expert_parallel_size (the EP group is their product), not with tensor or context parallelism. "
            "See agent-docs/parallelism/expert-tensor-parallelism.md#validation-rules."
        },
    )
    pipeline_parallel_size: int = field(
        default=ParallelismConfig.pp_size,
        metadata={
            "help": "Pipeline-parallel size: splits the decoder layers into contiguous stages, each a whole number "
            "of NVLink domains, and divides data_parallel_size by it. Needs fixed input shapes and a trainer that "
            "supports PP; every other script rejects a value > 1. "
            "See agent-docs/parallelism/pipeline-parallelism.md#launching."
        },
    )
    pipeline_microbatches: int = field(
        default=ParallelismConfig.pp_microbatches,
        metadata={
            "help": "Microbatches per optimizer step under pipeline parallelism, the pipeline's own gradient "
            "accumulation; 0 = gradient_accumulation_steps, raised to pipeline_parallel_size where 1f1b needs it. "
            "per_device_train_batch_size must be divisible by it, and a non-default value is rejected without PP."
        },
    )
    pipeline_schedule: PPSchedule = field(
        default=ParallelismConfig.pp_schedule,
        metadata={
            "help": "Pipeline schedule: '1f1b' (lowest activation memory, needs pipeline_microbatches >= "
            "pipeline_parallel_size) or 'gpipe' (all forwards then all backwards, no microbatch-count constraint). "
            "A non-default value is rejected without PP."
        },
    )
    pipeline_split: list[int] | None = field(
        default=ParallelismConfig.pp_split,
        metadata={
            "help": "Per-stage decoder-layer counts under pipeline parallelism, like [19, 17] for 36 layers at two "
            "stages, summing to the layer count with boundaries on the layer_types period. Unset = the "
            "head-weighted split, which shrinks the last stage by the lm_head's layer-equivalent cost; a value is "
            "rejected without PP."
        },
    )
    nvlink_domain_size: int = field(
        default=ParallelismConfig.nvlink_domain_size,
        metadata={
            "help": "GPUs one NVLink domain spans, the locality unit of node-local EP/CP/TP/ETP groups; 0 reads "
            "NVLINK_DOMAIN_SIZE, else gpus_per_node. Set the rack's partition size (72 on GB200/GB300 NVL72) to "
            "group NVLink-wide across OS nodes. "
            "See agent-docs/parallelism/multi-node.md#gb200gb300-nvl72-multi-node-nvlink."
        },
    )
    fsdp_reshard_after_forward: bool = field(
        default=ParallelismConfig.fsdp_reshard_after_forward,
        metadata={
            "help": "False (ZeRO-2) keeps FSDP2 params gathered from forward to backward, faster at a higher peak "
            "memory; true (ZeRO-3) reshards them after forward. Torchrun only, and rejected with an "
            "expert-distribution group (ep_group_size > 1), TP at data_parallel_size > 1, or PP. "
            "See agent-docs/parallelism/data-parallelism.md#zero-2-vs-zero-3-reshard_after_forward."
        },
    )
    fsdp_reshard_after_backward: bool = field(
        default=ParallelismConfig.fsdp_reshard_after_backward,
        metadata={
            "help": "False keeps FSDP2 params unsharded across a gradient-accumulation window's microsteps, one "
            "re-all-gather per optimizer step instead of one per microstep, at unchanged peak memory. Torchrun "
            "DP/CP/EP only; rejected with fsdp_reshard_after_forward, TP or PP. "
            "See agent-docs/parallelism/data-parallelism.md#zero-2-vs-zero-3-reshard_after_forward."
        },
    )
    fsdp_defer_grad_sync: bool = field(
        default=ParallelismConfig.fsdp_defer_grad_sync,
        metadata={
            "help": "Skip FSDP2's gradient reduce-scatter on a gradient-accumulation window's microsteps 1..n-1, "
            "reducing once per optimizer step at the cost of one unsharded gradient copy per GPU held across the "
            "window. Torchrun FSDP2 only; rejected under PP, TP at data_parallel_size 1, QLoRA and "
            "fsdp_reshard_after_forward. "
            "See agent-docs/parallelism/data-parallelism.md#deferred-gradient-reduce-fsdp_defer_grad_sync."
        },
    )
    fsdp_shard_ep1_experts: bool = field(
        default=ParallelismConfig.fsdp_shard_ep1_experts,
        metadata={
            "help": "At ep_group_size == 1, where the experts are truly replicated, FSDP-shard them so their "
            "reduce-scatter is the sole gradient sync, freeing memory that grows with DP at unchanged gradients. "
            "False keeps a full expert copy per rank; no effect at ep_group_size > 1, pure ETP included. "
            "See agent-docs/parallelism/data-parallelism.md#ep1-expert-sharding."
        },
    )
    use_hsdp: bool = field(
        default=ParallelismConfig.use_hsdp,
        metadata={
            "help": "Hybrid sharded data parallel on the pure DP/CP path: shard within each NVLink domain and "
            "replicate across domains, so only one gradient all-reduce crosses RDMA per step. Trades a per-domain "
            "parameter replica for inter-node bandwidth; rejected with EP, TP, Expert-TP, PP or QLoRA, and a no-op "
            "on one domain. See agent-docs/parallelism/data-parallelism.md#hsdp-hybrid-sharded-data-parallel."
        },
    )
    init_from_scratch: bool = field(
        default=False,
        metadata={
            "help": "Build the model from model_name_or_path's config with freshly initialized random weights, "
            "reusing its tokenizer, instead of loading the pretrained weights. SFT only, and refused with use_peft. "
            "Every layout it runs on draws the same keyed weights for one seed. Pair it with max_steps and a "
            "warmup-plus-decay schedule. "
            "See agent-docs/training-methods/pretraining.md#random-initialization."
        },
    )

    def _validate_fields(self) -> None:
        super()._validate_fields()
        # ParallelismConfig's range checks read a bool as 0 or 1 and pass a fraction into the rank math.
        require_int(
            type(self).__name__,
            **present(
                expert_parallel_size=self.expert_parallel_size,
                expert_tensor_parallel_size=self.expert_tensor_parallel_size,
                context_parallel_size=self.context_parallel_size,
                tensor_parallel_size=self.tensor_parallel_size,
                pipeline_parallel_size=self.pipeline_parallel_size,
                pipeline_microbatches=self.pipeline_microbatches,
                nvlink_domain_size=self.nvlink_domain_size,
                lowp_keep_first_blocks=self.lowp_keep_first_blocks,
                lowp_keep_last_blocks=self.lowp_keep_last_blocks,
                max_concurrent_loading=self.max_concurrent_loading,
            ),
        )
        for layers in self.pipeline_split or ():
            require_int(type(self).__name__, pipeline_split=layers)


def _reject_unsupported_lowp(lowp: LowpSpec, trainer_cls) -> None:
    """Refuse a low-precision setting a trainer without ``SUPPORTS_LOWP_PRECISION`` would parse and ignore."""
    if lowp.precision != "bf16":
        raise ValueError(
            f"lowp_precision={lowp.precision!r} is not supported by {trainer_cls.__name__}, which would train in "
            f"bf16. Remove lowp_precision from the config, or use a trainer that sets SUPPORTS_LOWP_PRECISION."
        )
    ignored = lowp.non_default_shape_fields()
    if ignored:
        raise ValueError(
            f"{', '.join(ignored)} are not supported by {trainer_cls.__name__} and would be silently dropped. "
            "Remove them from the config, or use a trainer that sets SUPPORTS_LOWP_PRECISION."
        )


def _declared_forward_budget(
    trainer_cls, training_config, row_sources: tuple, *, every_forward: bool = False
) -> tuple[int, int]:
    """``(rows per forward, row length)`` the run declares to the EP dispatch gate; ``(0, 0)`` for a config with no
    ``max_length`` field unless the trainer's rows are generation-shaped. Length 0 is unbounded: the gate then judges
    the model's context window. A generation-shaped run, or one whose MoE buffers must hold ``every_forward``, also
    sizes the rows of an evaluation it runs."""
    generation_shaped = trainer_cls.GENERATION_SHAPED_ROWS
    if not (generation_shaped or hasattr(training_config, "max_length")):
        return 0, 0
    batch_sizes = [int(getattr(training_config, "per_device_train_batch_size", 0) or 0)]
    eval_batch = int(getattr(training_config, "per_device_eval_batch_size", 0) or 0)
    if (generation_shaped or every_forward) and (
        getattr(training_config, "eval_strategy", "no") not in ("no", None)
        or getattr(training_config, "eval_on_start", False)
    ):
        batch_sizes.append(eval_batch)
    if every_forward and getattr(training_config, "precompute_ref_log_probs", False):
        # TRL sweeps the train split and any eval split it is handed at these sizes, whatever eval_strategy says.
        batch_sizes.append(int(getattr(training_config, "precompute_ref_batch_size", None) or eval_batch))
    rows = trainer_cls.FORWARD_ROWS_PER_EXAMPLE * max(batch_sizes)
    return rows, trainer_cls.declared_row_length(training_config, *row_sources) or 0


def reject_frozen_experts_without_peft_adapters(dist_args, model_config) -> None:
    """``frozen_quantized_experts`` trains a PEFT adapter, with or without expert adapters beside it: no save exports
    the frozen banks, so a full fine-tune over them would fail at its first checkpoint, and expert adapters alone are
    served by no engine and merged into no packed expert. Runs before ``split_expert_lora_targets`` peels the
    expert targets."""
    if not dist_args.frozen_quantized_experts:
        return
    if not getattr(model_config, "use_peft", False):
        raise ValueError(
            "frozen_quantized_experts needs use_peft: true with LoRA targets: the frozen expert banks are exported by "
            "no save, so a full fine-tune over them fails at its first checkpoint, while an adapter run saves its "
            "adapters alone."
        )
    targets = model_config.lora_target_modules
    if targets is not None and all(
        expert_target_projections(target) for target in ([targets] if isinstance(targets, str) else targets)
    ):
        raise ValueError(
            "frozen_quantized_experts needs a LoRA target outside the routed experts, and lora_target_modules "
            f"{targets!r} names none: expert targets train as native expert adapters with no PEFT model beside them, "
            "which adapter sync and the export-engine-adapter tool serve only beside an attention adapter, and no "
            "merge folds a delta into the packed experts. Add an attention target as the family's recipes name it: "
            f"{INKLING2_PRE_524_ATTENTION_NAMES['o_proj']} on Inkling 2, '{MUSE_SPARK_ATTENTION_TARGETS}' on Muse "
            "Spark, which takes no expert target over its packed experts."
        )


def reject_peft_adapters_under_init_from_scratch(dist_args, model_config) -> None:
    """Refuse ``use_peft`` beside ``init_from_scratch``, whatever the targets (attention, expert or both). The saved
    adapter records ``model_name_or_path`` as its base, so the merges fold the delta into the pretrained weights and
    an engine serving it applies it over them, never over the random draw it trained against."""
    if dist_args.init_from_scratch and model_config.use_peft:
        raise ValueError(
            "use_peft: true is refused under init_from_scratch: the saved adapter records model_name_or_path as its "
            "base, so the merge tools and every engine would apply it to the pretrained weights instead of the random "
            "weights it trained over. Set use_peft: false for a full fine-tune of the random weights, drop "
            "init_from_scratch to train adapters over the pretrained checkpoint, or, for adapters over random "
            "weights, save the draw with build_keyed_model and set model_name_or_path to that directory without "
            "init_from_scratch."
        )


def parallelism_config_from_args(
    dist_args,
    *,
    trainer_cls,
    training_config=None,
    supports_init_from_scratch: bool = False,
    expert_lora: ExpertLoraSpec | None = None,
    row_sources: tuple = (),
) -> ParallelismConfig:
    """The ``ParallelismConfig`` the parsed arguments describe. Refuses here, before any model loads, a CP/PP size
    ``trainer_cls`` rejects, a set ``HALO_DEEPGEMM_NATIVE``, ``lowp_*`` without ``SUPPORTS_LOWP_PRECISION``, the native
    backend without ``SUPPORTS_NATIVE_LOWP``, ``init_from_scratch`` without ``supports_init_from_scratch``, and
    ``full_determinism`` on an EP group spanning NVLink domains. ``training_config`` also declares the token budget
    the DeepEP dispatch-ceiling gate judges, with ``row_sources`` the script's other objects that carry a row-length
    bound (the script arguments, the rollout config). ``expert_lora`` is passed here, not assigned onto the result:
    only construction runs its PP and expert-TP refusals, and ``ep_config()`` caches the ``EPConfig``."""
    if (env_str("HALO_DEEPGEMM_NATIVE") or "").strip():
        raise ValueError(
            "HALO_DEEPGEMM_NATIVE is set and nothing reads it: a run that relied on it would train on the simulated "
            "numerics. Set lowp_backend: native in the config and unset the variable."
        )
    lowp = LowpSpec(**{f.name: getattr(dist_args, f"lowp_{f.name}") for f in fields(LowpSpec)})
    if not trainer_cls.SUPPORTS_LOWP_PRECISION:
        _reject_unsupported_lowp(lowp, trainer_cls)
    elif lowp.native and not trainer_cls.SUPPORTS_NATIVE_LOWP:
        # MoK's one low-precision recipe is the native one, so the simulated backend is no remedy there.
        kernels, remedy = (
            ("MoK's MXFP8 kernels", "Remove the lowp_* settings to train MoK's bf16 kernels")
            if dist_args.moe_backend == "mok"
            else ("DeepGEMM's kernels", "Set lowp_backend='simulated'")
        )
        raise ValueError(
            f"lowp_backend='native' is not supported by {trainer_cls.__name__}: no test trains it on {kernels}. "
            f"{remedy}, or train with the SFT script."
        )

    # Only SFT threads init_from_scratch into the loader; elsewhere the run would fine-tune pretrained weights.
    if not supports_init_from_scratch and dist_args.init_from_scratch:
        raise ValueError(
            "init_from_scratch is only supported by the SFT script (scripts/training/sft.py); "
            "this script would silently ignore it and train pretrained weights."
        )

    trainer_cls.reject_undeclared_axes(
        cp_size=dist_args.context_parallel_size, pp_size=dist_args.pipeline_parallel_size
    )

    # MoK sizes its buffers once, so an evaluation forward must fit them too.
    mok = dist_args.moe_backend == "mok"
    rows_per_forward, row_length = _declared_forward_budget(
        trainer_cls, training_config, row_sources, every_forward=mok
    )
    train_rows, _ = _declared_forward_budget(trainer_cls, training_config, row_sources)
    if mok and (uncounted := trainer_cls.uncounted_row_tokens(training_config, *row_sources)):
        raise ValueError(
            f"moe_backend='mok' sizes its buffers once from the declared budget, and {trainer_cls.__name__}'s rows "
            f"carry {uncounted}. Use moe_backend='deepep', whose buffer grows."
        )
    if mok and rows_per_forward > train_rows > 0 and is_global_main_process():
        logger.warning(
            f"moe_backend='mok' pads every forward to one token count, here the largest batch's among an evaluation's "
            f"and a reference precompute's ({rows_per_forward} rows against {train_rows} in training): each training "
            f"step computes {rows_per_forward / train_rows:.1f}x its own tokens through the experts. Set "
            f"per_device_eval_batch_size and precompute_ref_batch_size to the training batch's rows to avoid it."
        )

    # Fields both dataclasses spell identically forward themselves; only renames and derivations stay explicit.
    kwargs = {
        f.name: getattr(dist_args, f.name) for f in fields(ParallelismConfig) if f.init and hasattr(dist_args, f.name)
    }
    kwargs.update({axis.size_field: getattr(dist_args, axis.flag) for axis in AXES})
    kwargs.update(
        pp_schedule=dist_args.pipeline_schedule,
        pp_microbatches=dist_args.pipeline_microbatches,
        pp_split=dist_args.pipeline_split,
        ep_fp32_router=dist_args.fp32_router,
        ep_fp32_experts=dist_args.fp32_experts,
        expert_lora=expert_lora,
        lowp=lowp,
        ep_rows_per_device=rows_per_forward,
        ep_declared_max_length=row_length,
        ep_row_length_field=trainer_cls.row_length_field(training_config, *row_sources),
    )
    config = ParallelismConfig(**kwargs)
    # An open-ended generation-shaped row has only the context window to be judged by, which every node-local run
    # exceeds; the Gin ceiling it can hit on a cross-domain group is the one worth refusing at load.
    if trainer_cls.GENERATION_SHAPED_ROWS and not row_length and not config.requires_rdma:
        config.ep_rows_per_device = 0
    if config.pp_size > 1:
        # One MoE forward carries one microbatch, not the whole step.
        microbatches = config.pp_microbatch_count(getattr(training_config, "gradient_accumulation_steps", 1) or 1)
        config.ep_rows_per_device = math.ceil(config.ep_rows_per_device / microbatches)
    reject_cross_domain_determinism(config, bool(getattr(training_config, "full_determinism", False)))
    return config
