# Supported Models

Any HuggingFace `AutoModelForCausalLM` trains with standard FSDP, which loads the whole model onto every GPU first, so it must fit one ([Data Parallelism](../parallelism/data-parallelism.md#fsdp2-strategy-by-mode)). Packed rows keep documents apart on the families named in [Collators](../data/collators.md#document-isolation-under-packing). On other families a document can reach the next one, so train those without packing. The matrix below is about the parallelism Halo adds: EP for MoE routing, ETP for expert FFN sharding, CP for long sequences, TP for weight sharding and PP for depth across NVLink domains. It is the one family table; `tests/cpu/parallelism/test_docs_limitation_tables.py` derives every EP/ETP/CP/TP/PP cell from the code, keyed on the row's `model_type`.

The TP column tracks the Halo-side path. A dense model takes HF-native `tp_plan="auto"`, Yes when its config's `base_model_tp_plan` shards more than the embedding and head; a plan that shards no decoder parameter is refused at load. A MoE model takes selective TP: attention only, with embeddings and `lm_head` replicated and the experts left to EP.

The registries behind the matrix: the family specs (`MOE_FAMILY_SPECS`, `halo/models/moe/family_specs.py`) and their EP layers under `halo/distributed/expert_parallel/families/`; the Ulysses wrappers (`ULYSSES_ATTENTION_MAP`, `halo/distributed/context_parallel/families.py`) less the sequence-axis layers CP refuses (`halo/distributed/context_parallel/model_rules.py`); `TP_SHARDABLE_ATTENTION_CLASSES` (`halo/distributed/tensor_parallel/parallelize_attention.py`); `PP_FAMILY_SPECS` (`halo/distributed/pipeline_parallel/families.py`).

## Compatibility matrix

| Model Family | `model_type` | EP | ETP | CP | TP | PP | Training Configs |
|---|---|:--:|:--:|:--:|:--:|:--:|:--|
| [Qwen3 (dense)](qwen3.md) | `qwen3` | — | — | Yes | Yes | Yes ¹ | `examples/sft/qwen3/*` |
| [Qwen3 MoE](qwen3.md#qwen3-moe) | `qwen3_moe` | Yes | Yes | Yes | Yes | Yes ¹³ | — |
| [Qwen3-VL (text)](qwen3.md#qwen3-vl) | `qwen3_vl_text` | — | — | Yes ² | No | No | — |
| [Qwen3.5 / Qwen3.6 / Qwen3.8-27B (dense)](qwen3_5.md) | `qwen3_5_text` | — | — | Yes (CP2 SFT) ¹⁶ | Yes | Yes ⁴ | `examples/*/qwen3_5/*9b*` |
| [Qwen3.5 / Qwen3.6 MoE](qwen3_5.md) | `qwen3_5_moe` | Yes | Yes | No | Yes ³ | Yes ⁴ | `examples/sft/qwen3_5/*-a*b-*` |
| [Qwen3-Next](qwen3-next.md) | `qwen3_next` | Yes ¹¹ | Yes ¹¹ | No | No | No | `examples/sft/qwen3_next/*` |
| [Qwen3.8-Flash-Next](qwen4_exp.md) | `qwen4_exp` | Yes ¹² | Yes ¹² | No | No | Yes ¹⁰ ¹³ ¹⁴ | `examples/sft/qwen4_exp/*`, `examples/grpo/environmental/qwen4_exp/*/*` |
| [Qwen4-35B-A3B](qwen4_exp.md#qwen4-35b-a3b) | `qwen4_moe` | Yes ²² | Yes ²³ | No | No | Yes ¹⁴ ²⁴ | `examples/sft/qwen4/*`, `examples/grpo/environmental/qwen4/*/*`, `examples/grpo/online/qwen4/*` |
| [GPT-OSS](gpt-oss.md) | `gpt_oss` | Yes | Yes | Yes | Yes | Yes | `examples/sft/gptoss/*` |
| [GLM-4 MoE Lite](glm4.md) | `glm4_moe_lite` | Yes | Yes | Yes | Yes ⁵ | Yes ¹³ | `examples/sft/glm4/*` |
| [Laguna S / XS 2.1](laguna.md) | `laguna` | Yes | Yes ⁶ | No | No | Yes ¹³ | `examples/sft/laguna/*` |
| [Inkling-Small](inkling.md) | `inkling_text` | Yes | Yes | No | No | Yes ¹⁰ ¹³ | `examples/sft/inkling/*` |
| [Inkling-2-Small](inkling2.md) | `inkling2_text` | Yes ¹⁷ | Yes ⁶ ¹⁷ | No | No | No | `examples/grpo/environmental/inkling2/vllm/*` |
| [Inkling-2-Mini](inkling2.md#inkling-2-mini) | `inkling2_loop_text` | Yes ¹⁸ | Yes ⁶ ¹⁸ | No | No | No | `examples/sft/inkling2/*` |
| [Gemma 4 MoE](gemma4.md) | `gemma4` | Yes | Yes | No | No | No | `examples/sft/gemma4/*` |
| [Bailing MoE / Ling](bailing.md) | `bailing_moe` | Yes | Yes | Yes ⁷ | No | No | `examples/sft/bailing/*` |
| [LFM-2 MoE](lfm2.md) | `lfm2_moe` | Yes | Yes | No | Yes | No | `examples/sft/lfm2/*` |
| [Mistral4 MoE](mistral4.md) | `mistral4` | Yes | Yes | Yes ⁸ | Yes | No | `examples/sft/mistral4/*` |
| [Ministral 3 (dense)](ministral3.md) | `ministral3` | — | — | No | Yes ¹⁹ | No | `examples/*/ministral3/*`, `examples/grpo/offline/ministral3/*` |
| [Muse Glimmer (dense)](muse-glimmer.md) | `muse_glimmer` | — | — | Yes ²⁰ | Yes ²⁰ | Yes ²⁰ | `examples/*/muse_glimmer/*`, `examples/grpo/*/muse_glimmer/*`, `examples/grpo/environmental/muse_glimmer/*/*` |
| [DeepSeek-V4](deepseek-v4.md) | `deepseek_v4` | Yes | Yes ⁶ | No | No | Yes | `examples/sft/deepseek_v4/*` |
| [Nemotron-H (Nemotron 3.5 Super VL, Lightning)](nemotron-h.md) | `nemotron_h` | Yes ¹⁵ | Yes ¹⁵ | No | No | Yes ¹⁰ ¹³ | `examples/sft/nemotron_h/*` |
| [Zaya (ZAYA1)](zaya.md) | `zaya` | Yes ⁹ | Yes ⁹ | No | No | No | `examples/sft/zaya/*` |
| [Command A+ (Cohere2 MoE)](cohere2-moe.md) | `cohere2_moe` | Yes | Yes ⁶ | Yes ⁶ | Yes ⁶ | No | `examples/sft/cohere2_moe/*` |
| [GLM-5 Next (GLM-5.3-Flash)](glm5-next.md) | `glm5_next` | Yes | Yes | No | No | Yes ¹⁰ | `examples/sft/glm5_next/*` |
| [Step-3.7 Flash](step3p7.md) | `step3p7` | Yes | Yes | No | No | Yes ¹⁰ | `examples/sft/step3p7/*` |
| [Muse Spark Open](muse-spark.md) | `muse_spark` | Yes ²¹ | No | No | No | No | `examples/sft/muse_spark/*`, `examples/grpo/offline/muse_spark/*` |
| Any other HF model with a `tp_plan` (Llama, Mistral, Phi, …) | — | — | — | No | Yes | No | — |

The combined modes follow the columns: EP+CP runs where EP and CP both do, EP+TP where EP and TP do, EP+ETP where ETP does; their topology rules are in [Supported combinations](../parallelism/README.md#supported-combinations). Why a family drops an axis is on its page; trainer support is in [Trainer Compatibility](../reference/trainer-architecture.md#trainer-compatibility).

LoRA adapters train under FSDP/DP and on every axis a row runs, with a dense SFT-only exception for pure TP with DP=1; EP+TP, PP and hybrid CP reject adapters, as do trainers outside SFT under TP. Expert adapters are also refused at `expert_tp_size > 1` ([PEFT](../optimization/peft.md)). GPU rows train every MoE family's adapters under EP (`ep1` and `ep2`) and, where CP runs, EP+CP. Pure-ETP LoRA is verified on every EP family except Command A+, Inkling, Inkling 2, Mistral4, Nemotron-H and Qwen3-Next; Muse Spark takes no expert TP.

LoRA ran on release checkpoints for GPT-OSS 20B, Qwen3-30B, Qwen3-0.6B, Qwen3.6-35B-A3B, Ring-mini-linear-2.0, Gemma 4 26B, Nemotron 3.5 Super VL, GLM-5.3-Flash, Muse Glimmer 30B, Muse Spark Open (at EP8) and Inkling-2-Small (over its frozen quantized experts). It also ran for 14 steps at a time on the Qwen3.8-Flash-Next release, for 30 steps at EP8 and 10 on one GPU on Qwen4-35B-A3B, and for one step on Step-3.7 Flash's experts. The other families' LoRA ran on tiny models.

¹ The tied 0.6B, 1.7B and 4B checkpoints are refused by the tie gate; 8B and up split.

² Text rows only: SFT and SMPO refuse an image run under CP at startup, and the wrapper raises on a batch carrying `pixel_values`.

³ `tensor_parallel_size` must divide the KV heads: at most 2 on 35B-A3B.

⁴ Text towers (`text_only_model: true` for the multimodal checkpoints); packed rows run on the GatedDeltaNet segment markers each stage rebuilds. The MoE tower has no bias slot and the split severs `aux_loss`, so it trains with `moe_balancing: none`.

⁵ Only the MLA expansion projections shard.

⁶ Tiny-model verified only. Laguna and DeepSeek-V4 ETP: pure ETP and EP+ETP train, save and resume in the precompute-resume suites. Command A+: only EP8 ran on the full checkpoint, on Halo 1.0.0 or earlier.

⁷ Ling 2.0 only; Ring-mini-linear-2.0 and Ling 3.0 are refused. EP+CP's only GPU test is a tiny-model LoRA row.

⁸ EP+CP's only GPU test is a tiny-model LoRA row.

⁹ Without gradient checkpointing, in every mode.

¹⁰ Text tower only: image data is refused.

¹¹ Tiny-model GPU tests only: no Qwen3-Next checkpoint is trained at full scale here.

¹² Experimental: EP, pure ETP and EP+ETP pass GPU tests on tiny models, and a GPU test trains, exactly resumes and exports the release cut to four layers under EP8. At full depth only the EP8 LoRA and full fine-tuning recipes have run, 14 steps at a time, and `pp2 × ep8` full fine-tuning for 13 steps on the text tower. It trains on text rows; Halo's QSA forward keeps each document of a packed row apart, on the block-sparse kernel by default and on the tiled path otherwise. The n-gram table stays in host memory and every gathered save writes it ([Qwen3.8-Flash-Next](qwen4_exp.md#n-gram-table)).

¹³ Tiny-model GPU tests. On release checkpoints, PP ran a 20-step Qwen3-30B-A3B correctness smoke at `pp2 × ep4` and 13 steps of `pp2 × ep8` full fine-tuning on the text towers of Qwen3.8-Flash-Next and Nemotron 3.5 Super VL; GLM-4 MoE Lite, Laguna and Inkling ran PP on tiny models only. The measured PP runs of the other rows, GLM-5.3-Flash's `pp2 × ep8` among them: [Measured throughput](../parallelism/pipeline-parallelism.md#measured-throughput). Per-family balancing under PP: [Model support](../parallelism/pipeline-parallelism.md#model-support).

¹⁴ Full fine-tuning with `moe_balancing: none`: PP refuses adapters, the split severs `aux_loss`, and the router has no bias slot ([Qwen3.8-Flash-Next](qwen4_exp.md#pipeline-parallelism)).

¹⁵ `ep8` recipes, images included, ran 5–20 steps on Super VL on 8× B300, with an exact resume at a 9-layer cut. Lightning ran 20 steps at `ep8`, with an exact resume at a 9-layer cut and a byte-identical full export. Pure ETP and EP+ETP run on tiny models, and ¹³ has the PP run ([Nemotron-H](nemotron-h.md#status)).

¹⁶ [Dense hybrid SFT](../parallelism/context-parallelism.md#dense-hybrid-sft) restrictions apply.

¹⁷ The release ships its routed experts only as NVFP4/MXFP8, so it trains as LoRA (attention, alone or beside the experts) over frozen quantized experts at `expert_parallel_size` ≥ 2 ([Inkling 2](inkling2.md#frozen-quantized-experts)), where ETP is refused; full fine-tuning and ETP run on tiny bf16 models only.

¹⁸ `from_pretrained` dequantizes the release's experts to bf16, so LoRA trains at EP1 on one card ([One card](inkling2.md#inkling-2-mini)), and over frozen quantized experts at `expert_parallel_size` ≥ 2 as Inkling-2-Small does. ETP runs on tiny bf16 models only.

¹⁹ From the text config's `base_model_tp_plan`. TP has not run on a Ministral 3 release; its recipes train under FSDP2.

²⁰ CP and TP stop at 2, the release's KV heads. On GPU, CP=2, TP=2 and a pp2 split each match the unsplit tiny model. On the release, the cp2 and tp2 recipes each ran once for 20 steps. A pp2 split ran once for 10 steps on one B300 host as two agents of two GPUs, and its first step matched the unsplit model ([Muse Glimmer](muse-glimmer.md#parallelism)).

²¹ LoRA on the text tower's attention at `expert_parallel_size: 8`, SFT and offline GRPO, ran twice each on one 8× B300 node ([Measured on the release](muse-spark.md#measured-on-the-release)). ETP, image rows and online RL are refused, and a full fine-tune runs out of memory on one node ([Muse Spark](muse-spark.md#what-is-refused)). The NVFP4 release loads only under `frozen_quantized_experts`, attention adapters only; its recipe trains at `expert_parallel_size: 4` as a four-GPU job, which ran once for 10 steps on four B300s ([NVFP4 release](muse-spark.md#nvfp4-release)).

²² Experimental, on transformers' own `qwen4_moe` classes, which Halo's Flash-Next patches cover as they cover `qwen4_exp`'s. Text rows train the text tower (`text_only_model: true`, `tokenizer_subfolder: tokenizer-compat`), and image rows the composite ([Image rows](qwen4_exp.md#image-rows)). On one 8× B300 node the EP8 full fine-tuning and LoRA recipes each trained the release for 30 steps and resumed, and stock transformers 5.26.0 loads an untrained full-depth export. EP passes GPU tests on tiny models, at the release's 256 experts and top-8 too ([Qwen4-35B-A3B](qwen4_exp.md#qwen4-35b-a3b)). Environment and online GRPO run against vLLM ([Environment GRPO on vLLM](qwen4_exp.md#environment-grpo-on-vllm)), and environment GRPO against SGLang's image ([Environment GRPO on SGLang](qwen4_exp.md#environment-grpo-on-sglang)); a frozen reference or teacher loads the composite ([Frozen references and teachers](qwen4_exp.md#frozen-references-and-teachers)).

²³ On tiny models only: the EP+ETP layer matches the reference model, and the reentrant SFT row passes under pure ETP and EP+ETP, the partners of each expert-TP group routing on one copy of the layer input ([Expert Tensor Parallelism → Forward path](../parallelism/expert-tensor-parallelism.md#forward-path)).

²⁴ Pipeline parallelism runs Qwen4's backbone, `Qwen4MoeTextModel`, on Flash-Next's stage spec, and has run on tiny models only ([Qwen4-35B-A3B](qwen4_exp.md#qwen4-35b-a3b)).

## MoE knobs

Every MoE family shares three settings:

- **Distribution.** [EP](../parallelism/expert-parallelism.md) (DeepEP, or Mixture-of-Kittens on Qwen3 and Qwen3.5/3.6 MoE under [`moe_backend: mok`](../parallelism/expert-parallelism.md#mixture-of-kittens-backend)) shards experts across GPUs, orthogonal to data parallelism. Add [ETP](../parallelism/expert-tensor-parallelism.md) (expert-FFN sharding) or [TP](../parallelism/tensor-parallelism.md) (attention) for more headroom.
- **Expert compute.** [Grouped GEMM](../optimization/grouped-gemm.md) (`use_grouped_gemm`, SM90+) batches the per-expert matmuls.
- **Load balancing.** `moe_balancing` picks the router balancing mode, and `auto` resolves per family ([Callbacks → MoE balancing modes](../training-methods/callbacks.md#moe-balancing-modes)). Which families export an explicit `bias_update` is the slot table under [BalancingBiasCallback](../training-methods/callbacks.md#balancingbiascallback).

For a composite (multimodal) family (Qwen3.5/3.6-MoE, Gemma 4, Mistral-4 under its VLM wrapper), every expert and router config field lives on the text sub-config: the expert count, the top-k spelling, `router_aux_loss_coef` and `output_router_logits`. `PreTrainedConfig` does not delegate attribute reads, so Halo resolves these through `get_config_field` / `set_config_field` over both `config` and `config.get_text_config()`. Read one field off the wrapper alone and balancing plus `moe/*` metrics silently disappear.

Families spell the count and the width differently (`num_experts`, `num_local_experts`, `num_routed_experts`, `num_moe_experts`, `moe_num_experts`; `num_experts_per_tok`, `top_k_experts`, `moe_router_topk`, …). `resolve_expert_count` and `resolve_router_topk` in `halo/models/moe/config_fields.py` read them for every caller. Under EP, `detect_num_experts` reads the count off the live expert container instead.

[MoEMetricsCallback](../training-methods/callbacks.md#moemetricscallback) logs per-layer expert load (`enable_moe_metrics`).

## Load precision

The training and scoring loaders cast floating parameters to the run dtype after `from_pretrained`
and before parallel wrappers (`cast_parameters_to_run_dtype` in `halo/model_loading/dtype.py`, applied by
the whole-model loads through `load_whole_model`; lazy loaders cast per tensor). This overrides transformers' FP32 module pins (DeepSeek-V4's norms and
hyper-connections, GLM-5 Next's KDA state, Inkling's short convolutions), so FSDP2 sees one dtype
within each shard group. Persistent buffers have a separate policy: a family-pinned buffer stays
FP32 on every loader, including the lazy EP loader's `e_score_correction_bias`, and Zaya's balancing
biases are FP32 by design.

Configured FP32 parameter masters are the exception. The shared selector in
`halo/model_loading/parallel/fp32_masters.py` preserves non-EP weights under `fp32_non_ep_params`
and the EP layer's selected router/expert weights under their flags. Eager construction streams
those checkpoint values back before wrapping; lazy EP construction reads and fuses them at FP32
directly. Native dense TP rebuilds its existing TP shards at FP32 before the DP wrap, preserving tied
aliases and never moving a full FP32 matrix onto each GPU. This holds under every parallelism mode,
for a new training run started from a checkpoint and for a resume alike. A full-fine-tune resume
requires every configured master to be restored. See
[Checkpoint precision](../reference/checkpoints.md#what-gets-saved) and the
[eager EP memory/read cost](../parallelism/expert-parallelism.md#model-loading).

A quantized base keeps packed bnb `Params4bit` storage, including floating `bnb_4bit_quant_storage`;
it is never a parameter master. Any other quantized checkpoint is decoded to bf16 or refused before a weight is read:
gpt-oss's MXFP4 and Inkling-2-Mini's ModelOpt experts decode, and every scheme without a route is refused with its
remedy. Fine-grained FP8 under `"dequantize": true` is the one route the guard does not fully check. It loads once its
block grid tiles every fp8 tensor, but an fp8 weight transformers does not pair with its scale, such as a fused expert
bank, loads unscaled with no error, so load such a release's BF16 sibling
([Checkpoints → Quantized checkpoints](../reference/checkpoints.md#quantized-checkpoints)).
Under `frozen_quantized_experts` the lazy EP loader keeps a release's NVFP4/MXFP8 experts packed as frozen buffers,
which no cast reaches ([Frozen expert banks](../optimization/low-precision-moe-kernels.md#frozen-expert-banks)). Three loads skip the
cast: the conversion tools, which keep the original pins; the deduplication embeddings tool, which
loads at the checkpoint's dtype; and the dense TP loader, which loads straight into DTensors (no dense
family pins a parameter). The reward-scoring tool casts the whole model, buffers included, to its
`--rm_dtype`.

A MoE router would pick other experts than its release once its logits, its scores or its selection
bias are rounded to bf16. The stock block (every frozen reference or teacher, and a run without EP
under `use_grouped_gemm: false`) computes them as the release does, through `apply_family_patches`
and, for Ling and Ring, the remote-class hook (`halo/models/router_precision.py`):

- fp32 logits off the bf16 weight where the release computes them so: DeepSeek-V4, Inkling, Inkling 2, Step-3.7.
- fp32 scores over bf16 logits where the engines score so: LFM-2, Mistral 4.
- Autocast off around a router that upcasts its own matmul: GLM-4.7 Lite, GLM-5 Next, Ling and Ring,
  Muse Spark, Nemotron-H. SMPO, offline GRPO, teacher distillation and classification run a QLoRA
  forward under bf16 autocast, which picks another expert set there for 6 to 43% of random inputs on
  the releases' gate weights.
- The bias pinned to FP32 where the release stores it so and transformers does not pin it: Ling and
  Ring, LFM-2, Step-3.7. The conversion, merge and vocabulary tools load through the same pins.

Muse Spark's release stores the router weight in fp32 as well, and a run casts that weight to bf16, which
picks another expert set for about 2% of random inputs unless an EP run sets `fp32_router`
([Muse Spark](muse-spark.md)).

## MTP heads

Qwen3.5/3.6, Qwen3.8-27B, Qwen3-Next, GLM-4 MoE Lite and Nemotron-H train the head their release ships under `mtp_loss_weight` ([MTP heads](../optimization/mtp-heads.md)); other tail-bearing families refuse by name. Without it, every family drops its tail at load and exports carry none, so vLLM's MTP drafting (`method=mtp` in `VLLM_SPECULATIVE_CONFIG`) refuses them, except Ling-3.0-flash, whose remote class builds and re-exports its tail ([Bailing](bailing.md#mtp-tail)). `convert_to_bf16` and `patch_vocab` write a stored head of these families back; any other family's tail drops, with a warning naming the config field its output keeps. `reattach_vision_tower.py` carries the base's head at its weights, or keeps the one a text-only export trained.

## Per-family pages

Each family page covers its model-specific caveats (attention quirks, checkpoint variants, balancing) and why it drops an axis.

- [Qwen3](qwen3.md): dense and MoE; reference platform for trainers and tests.
- [Qwen3.5 / Qwen3.6 MoE](qwen3_5.md): hybrid linear/full attention; the shipped EP config trains 35B-A3B. The dense Qwen3.8-27B runs the dense path, Qwen3.8-2.4T-A95B the MoE one.
- [Qwen3-Next](qwen3-next.md): Qwen3.5-MoE's block and hybrid attention under a router with a configurable renormalization; per-expert hub checkpoints.
- [Qwen3.8-Flash-Next](qwen4_exp.md): Qwen3-Next's router over hyper-connection streams, sparse QSA attention and a 95 GiB n-gram table held in host memory (experimental).
- [Qwen4-35B-A3B](qwen4_exp.md#qwen4-35b-a3b): the Qwen4 release, trained on transformers' copy of the Flash-Next classes, text rows on its text tower and image rows on the composite (experimental).
- [GPT-OSS](gpt-oss.md): 20B/120B, GLU experts and attention sinks.
- [GLM-4 MoE Lite](glm4.md): LoRA-style attention compression, 64 routed + shared experts.
- [Laguna](laguna.md): Poolside MoE; its EP layer subclasses GLM-4 MoE Lite's, differing in the top-k weight default and the key spellings between hub and module.
- [Inkling-2-Mini](inkling2.md#inkling-2-mini): Inkling 2 at 24 layers and 128 experts with layers 6–17 looped three times per forward. Its EP layer, expert counts and FLOPs count every pass.
- [Inkling](inkling.md): Thinking Machines multimodal MoE; joint routed+shared router normalization forces a standalone wrapper, and its shipped config runs multi-node EP16.
- [Inkling 2](inkling2.md): Thinking Machines multimodal MoE, 384 sigmoid-routed experts, relative-logits attention on Halo's FlexAttention kernel; the quantized-only release trains as LoRA over frozen NVFP4/MXFP8 experts.
- [Gemma 4 MoE](gemma4.md): router outside the EP-wrapped module.
- [Bailing MoE / Ling](bailing.md): softmax GQA + shared experts; needs `trust_remote_code`.
- [LFM-2 MoE](lfm2.md): sigmoid routing with optional expert-bias buffer.
- [Mistral4 MoE](mistral4.md): Mistral3 VLM text backbone, MLA attention.
- [Ministral 3](ministral3.md): dense `mistral3` composites (Pixtral + `ministral3`), loaded whole; LoRA targets the language model by regex.
- [Muse Glimmer](muse-glimmer.md): Meta's dense composite, sliding RoPE layers and full NoPE ones over two KV heads, an attention output gate and a scaled, capped head; loaded whole, LoRA targets the language model by regex. Each of its SFT, preference, reward, classification and offline GRPO recipes ran once for 20 steps on the release, those past SFT on 4 GPUs with local copies of their datasets; the reward run's collapse is not explained ([Known limits](muse-glimmer.md#known-limits)).
- [DeepSeek-V4](deepseek-v4.md): hash-routing bootstrap + top-k MoE, compressed sparse attention, eager-only.
- [Nemotron-H](nemotron-h.md): NVIDIA Nemotron 3.5 Super VL, a composite VLM with a text-only route, whose text model mixes Mamba-2, MoE and attention layers and runs gateless experts on a latent. Nemotron 3.5 Lightning is the text class alone, with no latent.
- [Zaya](zaya.md): CCA-augmented MoE with cross-layer router state.
- [Cohere2 MoE](cohere2-moe.md): Command A+ VLM text backbone; interleaved sliding/NoPE attention, averaged shared expert.
- [GLM-5 Next](glm5-next.md): GLM-5.3-Flash composite VLM; KDA + DeepSeek sparse attention, hyper-connections, 288 routed experts.
- [Step-3.7 Flash](step3p7.md): StepFun composite VLM; full/sliding attention interleave with per-layer head counts and per-head sigmoid gates, 288 routed experts.
- [Muse Spark Open](muse-spark.md): Meta's composite with vision and audio towers; 256 sigmoid-routed experts on a latent, each expert's output normalized before its routing weight. LoRA on the text attention at EP8; its SFT and offline GRPO recipes ran twice each on one 8× B300 node.
- [Adding a new model](adding-a-model.md): per-mode checklists for EP, CP, TP, or vendoring.

Which layout to pick per sequence length and memory budget: [Parallelism → Recommendations](../parallelism/README.md#recommendations).

Parallelism and kernel vocabulary: [Reference Glossary](../reference/glossary.md).
