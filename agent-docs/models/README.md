# Supported Models

The standard FSDP path trains any `AutoModelForCausalLM` from HuggingFace, but it loads the full model onto each GPU before sharding, so the model must fit on a single GPU ([Data Parallelism](../parallelism/data-parallelism.md#fsdp2-strategy-by-mode)).

Packed rows keep documents separate on the families listed in [Collators](../data/collators.md#document-isolation-under-packing). On other families, a document can reach the next one, so train those without packing.

The matrix below shows the parallelism Halo adds on top of FSDP. EP is for MoE routing, ETP for sharding the expert FFN, CP for long sequences, TP for sharding weights and PP for depth across NVLink domains. This is the one family table, and `tests/cpu/parallelism/test_docs_limitation_tables.py` derives every EP/ETP/CP/TP/PP cell from the code, keyed on the row's `model_type`.

The path that the TP column tracks is the one on the Halo side.

For dense models, Halo uses the HF-native `tp_plan="auto"`. In this case, a cell is Yes if the config's `base_model_tp_plan` shards more than the embedding and head. A plan that shards no decoder parameter is refused at load.

For MoE models, Halo uses selective TP, which shards attention only. Embeddings and `lm_head` are replicated, and experts are left to EP.

These registries are behind the matrix:

- the family specs (`MOE_FAMILY_SPECS`, `halo/models/moe/family_specs.py`) and their EP layers under `halo/distributed/expert_parallel/families/`
- the Ulysses wrappers (`ULYSSES_ATTENTION_MAP`, `halo/distributed/context_parallel/families.py`), less the sequence-axis layers CP refuses (`halo/distributed/context_parallel/model_rules.py`)
- `TP_SHARDABLE_ATTENTION_CLASSES` (`halo/distributed/tensor_parallel/parallelize_attention.py`)
- `PP_FAMILY_SPECS` (`halo/distributed/pipeline_parallel/families.py`)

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

You can read the combined modes off the columns. EP+CP works wherever both EP and CP run, EP+TP wherever both EP and TP run, and EP+ETP wherever ETP runs. [Supported combinations](../parallelism/README.md#supported-combinations) has the topology rules for each. If a family drops an axis, its page explains why, and [Trainer Compatibility](../reference/trainer-architecture.md#trainer-compatibility) covers trainer support.

LoRA adapters can be trained under FSDP/DP and on every axis a row runs, except that EP+TP, PP and hybrid CP reject adapters. TP accepts them only for dense SFT, with pure TP at DP=1. When `expert_tp_size > 1`, expert adapters are refused too ([PEFT](../optimization/peft.md)).

GPU rows train the adapters of every MoE family under EP (`ep1` and `ep2`), and under EP+CP where CP runs. Pure-ETP LoRA is verified on every EP family except Command A+, Inkling, Inkling 2, Mistral4, Nemotron-H and Qwen3-Next. Muse Spark does not support expert TP.

On release checkpoints, LoRA has been run for GPT-OSS 20B, Qwen3-30B, Qwen3-0.6B, Qwen3.6-35B-A3B, Ring-mini-linear-2.0, Gemma 4 26B, Nemotron 3.5 Super VL, GLM-5.3-Flash, Muse Glimmer 30B, Muse Spark Open (at EP8), Inkling-2-Mini (on one GPU) and Inkling-2-Small (over its frozen quantized experts). On the Qwen3.8-Flash-Next release it ran for 14 steps at a time. On Qwen4-35B-A3B it ran for 30 steps at EP8 and 10 on one GPU, and on Step-3.7 Flash's experts it ran for one step. The remaining families have run LoRA on tiny models.

¹ The tied 0.6B, 1.7B and 4B checkpoints are refused by the tie gate. Checkpoints of 8B and up split.

² Only text rows run. SFT and SMPO refuse an image run under CP at startup, and the wrapper also raises on a batch carrying `pixel_values`.

³ `tensor_parallel_size` must divide the KV heads, so it is at most 2 on 35B-A3B.

⁴ PP splits text towers, with `text_only_model: true` for the multimodal checkpoints. Packed rows run on the GatedDeltaNet segment markers that each stage rebuilds. The MoE tower has no bias slot and the split severs `aux_loss`, so it is trained with `moe_balancing: none`.

⁵ Only the MLA expansion projections shard.

⁶ Verified on tiny models only. Laguna and DeepSeek-V4 train, save and resume under pure ETP and EP+ETP in the precompute-resume suites. For Command A+, only EP8 ran on the full checkpoint, on Halo 1.0.0 or earlier.

⁷ CP is only supported for Ling 2.0, and Ring-mini-linear-2.0 and Ling 3.0 are refused. The only GPU test of EP+CP is a
tiny-model LoRA row.

⁸ EP+CP's GPU tests are tiny-model rows.

⁹ Every mode runs only with gradient checkpointing off.

¹⁰ PP takes the text tower only, and image data is refused.

¹¹ Only tiny-model GPU tests cover it. No Qwen3-Next checkpoint is trained at full scale here.

¹² Experimental. EP, pure ETP and EP+ETP pass GPU tests on tiny models, and a GPU test trains, exactly resumes and exports the release cut to four layers under EP8. At full depth, only the EP8 LoRA and full fine-tuning recipes have run, 14 steps at a time, and `pp2 × ep8` full fine-tuning for 13 steps on the text tower. It trains on text rows. Halo's QSA forward keeps each document of a packed row separate, using the block-sparse kernel by default and the tiled path otherwise. The n-gram table stays in host memory, and every gathered save writes it ([Qwen3.8-Flash-Next](qwen4_exp.md#n-gram-table)).

¹³ Tiny-model GPU tests cover PP on these rows. On release checkpoints, PP has run a 20-step Qwen3-30B-A3B correctness smoke at `pp2 × ep4` and 13 steps of `pp2 × ep8` full fine-tuning on the text towers of Qwen3.8-Flash-Next and Nemotron 3.5 Super VL. GLM-4 MoE Lite, Laguna and Inkling have only been run with PP on tiny models. [Measured throughput](../parallelism/pipeline-parallelism.md#measured-throughput) has the measured PP runs of the other rows, including GLM-5.3-Flash's `pp2 × ep8`, and [Model support](../parallelism/pipeline-parallelism.md#model-support) gives the balancing of each family under PP.

¹⁴ PP refuses adapters, so it trains full fine-tunes. They run with `moe_balancing: none`, because the split severs `aux_loss` and the router has no bias slot ([Qwen3.8-Flash-Next](qwen4_exp.md#pipeline-parallelism)).

¹⁵ On 8× B300, the `ep8` recipes were run for 5–20 steps on Super VL, including the images, with an exact resume at a 9-layer cut. Lightning was run for 20 steps at `ep8`, with an exact resume at a 9-layer cut and a byte-identical full export. Pure ETP and EP+ETP were run on tiny models. See footnote ¹³ for the PP run ([Nemotron-H](nemotron-h.md#status)).

¹⁶ The [Dense hybrid SFT](../parallelism/context-parallelism.md#dense-hybrid-sft) restrictions apply.

¹⁷ The release only provides its routed experts as NVFP4/MXFP8, so training is LoRA on top of frozen quantized experts, on attention alone or beside the experts. It runs at `expert_parallel_size` ≥ 2 ([Inkling 2](inkling2.md#frozen-quantized-experts)), where ETP is refused. Full fine-tuning and ETP run on tiny bf16 models only.

¹⁸ With `from_pretrained`, the release's experts are dequantized to bf16, so you can train LoRA at EP1 on a single card ([One card](inkling2.md#inkling-2-mini)), or over frozen quantized experts at `expert_parallel_size` ≥ 2, as Inkling-2-Small does. ETP runs on tiny bf16 models only.

¹⁹ The cell comes from the text config's `base_model_tp_plan`. TP has not been run on a Ministral 3 release, and its recipes train under FSDP2.

²⁰ CP and TP stop at 2, the number of KV heads in the release. On GPU, CP=2, TP=2 and a pp2 split each match the unsplit tiny model. On the release, the cp2 and tp2 recipes each ran once for 20 steps. A pp2 split also ran once, for 10 steps on one B300 host as two agents of two GPUs, and its first step matched the unsplit model ([Muse Glimmer](muse-glimmer.md#parallelism)).

²¹ LoRA on the text tower's attention ran at `expert_parallel_size: 8` for SFT and offline GRPO, twice each on one 8× B300 node ([Measured on the release](muse-spark.md#measured-on-the-release)). ETP, image rows and online RL are refused, and a full fine-tune runs out of memory on one node ([Muse Spark](muse-spark.md#what-is-refused)). The NVFP4 release only loads under `frozen_quantized_experts`, with attention adapters only. Its recipe trains at `expert_parallel_size: 4` as a four-GPU job, which was run once for 10 steps on four B300s ([NVFP4 release](muse-spark.md#nvfp4-release)).

²² Experimental. Halo trains it through transformers' own `qwen4_moe` classes, which the Flash-Next patches cover along with `qwen4_exp`'s. Text rows train the text tower (`text_only_model: true`, `tokenizer_subfolder: tokenizer-compat`), and image rows the composite ([Image rows](qwen4_exp.md#image-rows)). On one 8× B300 node, the EP8 full fine-tuning and LoRA recipes each trained the release for 30 steps and resumed, and stock transformers 5.26.0 loads an untrained full-depth export. EP passes GPU tests on tiny models, including at the release's 256 experts and top-8 ([Qwen4-35B-A3B](qwen4_exp.md#qwen4-35b-a3b)). Environment and online GRPO run against vLLM ([Environment GRPO on vLLM](qwen4_exp.md#environment-grpo-on-vllm)), and environment GRPO against SGLang's image ([Environment GRPO on SGLang](qwen4_exp.md#environment-grpo-on-sglang)). A frozen reference or teacher loads the composite ([Frozen references and teachers](qwen4_exp.md#frozen-references-and-teachers)).

²³ ETP runs on tiny models only. The EP+ETP layer matches the reference model, and the reentrant SFT row passes under pure ETP and EP+ETP. The partners of each expert-TP group route on one copy of the layer input ([Expert Tensor Parallelism → Forward path](../parallelism/expert-tensor-parallelism.md#forward-path)).

²⁴ Pipeline parallelism runs Qwen4's backbone, `Qwen4MoeTextModel`, on Flash-Next's stage spec, and has run on tiny models only ([Qwen4-35B-A3B](qwen4_exp.md#qwen4-35b-a3b)).

## MoE knobs

Every MoE family shares three settings:

- **Distribution.** [EP](../parallelism/expert-parallelism.md) (DeepEP, or Mixture-of-Kittens on Qwen3 and Qwen3.5/3.6 MoE under [`moe_backend: mok`](../parallelism/expert-parallelism.md#mixture-of-kittens-backend)) shards experts across GPUs, orthogonal to data parallelism. Add [ETP](../parallelism/expert-tensor-parallelism.md) (expert-FFN sharding) or [TP](../parallelism/tensor-parallelism.md) (attention) for more headroom.
- **Expert compute.** [Grouped GEMM](../optimization/grouped-gemm.md) (`use_grouped_gemm`, SM90+) batches the per-expert matmuls.
- **Load balancing.** `moe_balancing` picks the router balancing mode, and `auto` resolves per family ([Callbacks → MoE balancing modes](../training-methods/callbacks.md#moe-balancing-modes)). The slot table under [BalancingBiasCallback](../training-methods/callbacks.md#balancingbiascallback) lists the families that export an explicit `bias_update`.

For a composite (multimodal) family (Qwen3.5/3.6-MoE, Gemma 4, Mistral-4 under its VLM wrapper), all of the expert and router config fields live on the text sub-config, not on the wrapper. That includes the expert count, the top-k spelling, `router_aux_loss_coef` and `output_router_logits`.

`PreTrainedConfig` does not delegate attribute reads, so Halo reads and writes these fields through `get_config_field` and `set_config_field`, over both `config` and `config.get_text_config()`. If you read a field off the wrapper alone, you silently lose balancing and the `moe/*` metrics.

The families also spell the count and the width differently. The count can be `num_experts`, `num_local_experts`, `num_routed_experts`, `num_moe_experts` or `moe_num_experts`, and the width `num_experts_per_tok`, `top_k_experts` or `moe_router_topk`, among others. `resolve_expert_count` and `resolve_router_topk` in `halo/models/moe/config_fields.py` are the functions that read these fields for every caller. Under EP, `detect_num_experts` reads the count from the live expert container instead.

[MoEMetricsCallback](../training-methods/callbacks.md#moemetricscallback) logs per-layer expert load (`enable_moe_metrics`).

## Load precision

The training and scoring loaders cast floating parameters to the run dtype after `from_pretrained`, but before the parallel wrappers are applied. This is done by `cast_parameters_to_run_dtype` in `halo/model_loading/dtype.py`. The whole-model loads call this through `load_whole_model`. The lazy loaders do it per tensor.

This overrides the FP32 pins that transformers puts on some modules: the norms and hyper-connections in DeepSeek-V4, the KDA state in GLM-5 Next and the short convolutions in Inkling. This way, FSDP2 sees one dtype within each shard group.

Persistent buffers are handled separately. A buffer pinned by its family stays FP32 on every loader, including the `e_score_correction_bias` buffer in the lazy EP loader. Zaya's balancing biases are also FP32 by design.

The exception to the cast is configured FP32 parameter masters. The shared selector in `halo/model_loading/parallel/fp32_masters.py` keeps the non-EP weights under `fp32_non_ep_params` and the selected router/expert weights of the EP layer under their flags. Eager construction streams those checkpoint values back before the model is wrapped. Lazy EP construction reads and fuses them at FP32 directly. Native dense TP rebuilds its existing TP shards at FP32 before the DP wrap. It preserves tied aliases and never moves a full FP32 matrix onto each GPU.

This applies under all parallelism modes, both for a new training run started from a checkpoint and for a resume. A full-fine-tune resume requires all configured masters to be restored. See [Checkpoint precision](../reference/checkpoints.md#what-gets-saved) and the [eager EP memory/read cost](../parallelism/expert-parallelism.md#model-loading).

A quantized base is never a parameter master. It stays in its packed bnb `Params4bit` storage, including a floating `bnb_4bit_quant_storage`. Any other quantized checkpoint is dequantized to bf16 or refused before any weight is read.

gpt-oss's MXFP4 and Inkling-2-Mini's ModelOpt experts are dequantized, and any scheme without a route is refused with its remedy. Fine-grained FP8 under `"dequantize": true` is dequantized if every fp8 tensor is a matrix that has a scale next to it that transformers pairs with it, and the scale is on a block grid that tiles the matrix. A release that stores fp8 expert banks is refused, and loads from its BF16 sibling ([Checkpoints → Quantized checkpoints](../reference/checkpoints.md#quantized-checkpoints)).

Under `frozen_quantized_experts`, the lazy EP loader keeps a release's NVFP4 or MXFP8 experts packed as frozen buffers, which no cast reaches ([Frozen expert banks](../optimization/low-precision-moe-kernels.md#frozen-expert-banks)).

Three loads skip the cast: the conversion tools keep the original pins, the deduplication embeddings tool loads at the checkpoint's dtype, and the dense TP loader loads directly into DTensors (no dense family has a parameter pin). The reward-scoring tool casts the whole model, buffers included, to its `--rm_dtype`.

A MoE router would pick different experts than its release once its logits, its scores or its selection bias
are rounded to bf16. Every frozen reference or teacher runs the stock block, and so does a run without EP
under `use_grouped_gemm: false`. The stock block computes these router values as the release does, through
`apply_family_patches` and, for Ling and Ring, the remote-class hook (`halo/models/router_precision.py`):

- The logits are computed in fp32 off the bf16 weight, where the release computes them so: DeepSeek-V4,
  Inkling, Inkling 2, Step-3.7.
- The scores are computed in fp32 over bf16 logits, where the engines score so: LFM-2, Mistral 4.
- Autocast is turned off around a router that upcasts its own matmul: GLM-4.7 Lite, GLM-5 Next, Ling and Ring,
  Muse Spark, Nemotron-H. SMPO, offline GRPO, teacher distillation and classification run a QLoRA forward
  under bf16 autocast, which picks another expert set there for 6 to 43% of random inputs on the releases'
  gate weights.
- The bias is pinned to FP32, where the release stores it so and transformers does not pin it: Ling and Ring,
  LFM-2, Step-3.7. The conversion, merge and vocabulary tools load through the same pins.

Muse Spark's release stores the router weight in fp32 as well, and a run casts that weight to bf16, which
picks another expert set for about 2% of random inputs unless an EP run sets `fp32_router`
([Muse Spark](muse-spark.md)).

## MTP heads

Qwen3.5/3.6, Qwen3.8-27B, Qwen3-Next, GLM-4 MoE Lite and Nemotron-H train the head their release ships when you set `mtp_loss_weight` ([MTP heads](../optimization/mtp-heads.md)). Other tail-bearing families refuse by name.

If you don't set `mtp_loss_weight`, every family drops its tail at load, so exports carry none, and vLLM's MTP drafting (`method=mtp` in `VLLM_SPECULATIVE_CONFIG`) refuses them. The one exception is Ling-3.0-flash, because its remote class builds and re-exports its tail ([Bailing](bailing.md#mtp-tail)).

For the families that can train one, `convert_to_bf16` and `patch_vocab` write a stored head back. Any other family's tail is dropped, with a warning that names the config field its output keeps. `reattach_vision_tower.py` carries the base's head at its weights, or keeps the one a text-only export trained.

## Per-family pages

Each family page covers its model-specific caveats (attention quirks, checkpoint variants, balancing) and why it drops an axis.

- [Qwen3](qwen3.md) is the reference platform for trainers and tests. It covers both dense and MoE models.
- [Qwen3.5 / Qwen3.6 MoE](qwen3_5.md) uses hybrid linear and full attention. The EP config that ships trains 35B-A3B. The dense model Qwen3.8-27B is trained with the dense path, and the MoE model Qwen3.8-2.4T-A95B is trained with the MoE path.
- [Qwen3-Next](qwen3-next.md) is Qwen3.5-MoE's block and hybrid attention, with a router that supports configurable renormalization. It has per-expert hub checkpoints.
- [Qwen3.8-Flash-Next](qwen4_exp.md) is Qwen3-Next's router over hyper-connection streams, with sparse QSA attention and a 95 GiB n-gram table that is kept in host memory (experimental).
- [Qwen4-35B-A3B](qwen4_exp.md#qwen4-35b-a3b) is the Qwen4 release, trained on the copy of the Flash-Next classes that is in transformers. Text rows are run on the text tower and image rows on the composite (experimental).
- [GPT-OSS](gpt-oss.md) covers 20B and 120B. It has GLU experts and attention sinks.
- [GLM-4 MoE Lite](glm4.md) has LoRA-style attention compression and 64 routed + shared experts.
- [Laguna](laguna.md) is Poolside's MoE. Its EP layer is a subclass of GLM-4 MoE Lite's, and it differs in the default top-k weight and the key spellings between hub and module.
- [Inkling-2-Mini](inkling2.md#inkling-2-mini) is Inkling 2 with 24 layers and 128 experts, with layers 6–17 looped three times per forward. Its EP layer, expert counts and FLOPs count every pass.
- [Inkling](inkling.md): Thinking Machines multimodal MoE. It needs a standalone wrapper because of its joint routed+shared router normalization, and its shipped config runs multi-node EP16.
- [Inkling 2](inkling2.md): Thinking Machines multimodal MoE, 384 sigmoid-routed experts, relative-logits attention on Halo's FlexAttention kernel. The quantized-only release trains as LoRA over frozen NVFP4/MXFP8 experts.
- [Gemma 4 MoE](gemma4.md): router outside the EP-wrapped module.
- [Bailing MoE / Ling](bailing.md): softmax GQA + shared experts. It needs `trust_remote_code`.
- [LFM-2 MoE](lfm2.md): sigmoid routing with optional expert-bias buffer.
- [Mistral4 MoE](mistral4.md): Mistral3 VLM text backbone, MLA attention.
- [Ministral 3](ministral3.md): dense `mistral3` composites (Pixtral + `ministral3`), loaded whole; LoRA targets the language model by regex.
- [Muse Glimmer](muse-glimmer.md): Meta's dense composite, with sliding RoPE layers and full NoPE ones over two KV heads, an attention output gate and a scaled, capped head. Halo loads it whole, and LoRA targets the language model by regex. Its SFT, preference, reward, classification and offline GRPO recipes each ran once for 20 steps on the release, those past SFT on 4 GPUs with local copies of their datasets. The reward run's collapse is not explained ([Known limits](muse-glimmer.md#known-limits)).
- [DeepSeek-V4](deepseek-v4.md): hash-routing bootstrap + top-k MoE, compressed sparse attention, eager-only.
- [Nemotron-H](nemotron-h.md): NVIDIA Nemotron 3.5 Super VL, a composite VLM with a text-only route, whose text model mixes Mamba-2, MoE and attention layers and runs gateless experts on a latent. Nemotron 3.5 Lightning is the text class alone, with no latent.
- [Zaya](zaya.md): CCA-augmented MoE with cross-layer router state.
- [Cohere2 MoE](cohere2-moe.md): Command A+ VLM text backbone, with interleaved sliding/NoPE attention and an averaged shared expert.
- [GLM-5 Next](glm5-next.md): GLM-5.3-Flash composite VLM, with KDA and DeepSeek sparse attention, hyper-connections and 288 routed experts.
- [Step-3.7 Flash](step3p7.md): StepFun composite VLM. It interleaves full and sliding attention with per-layer head counts and per-head sigmoid gates, and has 288 routed experts.
- [Muse Spark Open](muse-spark.md): Meta's composite with vision and audio towers. Its 256 sigmoid-routed experts run on a latent, and each expert's output is normalized before its routing weight is applied. LoRA trains on the text attention at EP8, and the SFT and offline GRPO recipes each ran twice on one 8× B300 node.
- [Adding a new model](adding-a-model.md): per-mode checklists for EP, CP, TP, or vendoring.

[Parallelism → Recommendations](../parallelism/README.md#recommendations) says which layout to pick per sequence length and memory budget.

The [Reference Glossary](../reference/glossary.md) defines the parallelism and kernel vocabulary.
