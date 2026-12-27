# Supported models

Any HuggingFace `AutoModelForCausalLM` trains out of the box on Halo's data-parallel path. Point
`model_name_or_path` at it and launch.

The families below also support expert, context, tensor or pipeline parallelism
([which, per family](supported-matrix.md#model-families)), come with a tuned recipe and have
GPU-validated coverage, except where a row says otherwise.

| Family | Hub example | Kind | What to know |
| --- | --- | --- | --- |
| [Qwen3 MoE](cookbooks/halo-qwen3-moe-cookbook.md) | `Qwen/Qwen3-30B-A3B-Instruct-2507` | MoE | the reference MoE; no recipe ships, the cookbook carries the config |
| [Qwen3.5 / Qwen3.6 MoE](cookbooks/halo-qwen3.5-qwen3.6-moe-cookbook.md) | `Qwen/Qwen3.5-35B-A3B` | MoE | hybrid linear attention; [`Qwen/Qwen3.8-2.4T-A95B`](../agent-docs/models/qwen3_5.md#qwen38-24t-a95b) ↗ takes the same path, with no recipe and no GPU run |
| [GPT-OSS](cookbooks/halo-gpt-oss-cookbook.md) | `unsloth/gpt-oss-20b-BF16` | MoE | attention sinks; FA2 refused for on-policy RL |
| [GLM-4 MoE Lite](cookbooks/halo-glm-4.7-flash-cookbook.md) | `zai-org/GLM-4.7-Flash` | MoE | compressed (MLA) attention |
| [Gemma 4 MoE](cookbooks/halo-gemma4-moe-cookbook.md) | `google/gemma-4-26B-A4B-it` | MoE | no flash kernel (SDPA, FlexAttention on sliding layers); no router balancing |
| [Mistral 4 MoE](cookbooks/halo-mistral4-moe-cookbook.md) | `mistralai/Mistral-Small-4-119B-2603` | MoE | EP reads the fp8 release; convert it to bf16 for a run without EP |
| [Ministral 3](cookbooks/halo-ministral-3-cookbook.md) | `mistralai/Ministral-3-8B-Instruct-2512-BF16` | dense | composite VLM loaded whole; LoRA targets the language model by regex; the recipes run unpacked |
| [Muse Glimmer](cookbooks/halo-muse-glimmer-cookbook.md) | `meta-models/Muse-Glimmer-30B` | dense | composite VLM loaded whole; TP and CP stop at 2; each SFT, preference, reward, classification and offline GRPO recipe ran once for 20 steps, those past SFT on 4 GPUs; the reward run's loss collapsed after one update, not explained; environmental GRPO is not validated |
| [Laguna 2.1](cookbooks/halo-laguna-2.1-cookbook.md) | `poolside/Laguna-S-2.1` | MoE | SDPA through `trust_remote_code: true`, and a flash pin is refused |
| [LFM-2 MoE](cookbooks/halo-lfm2-moe-cookbook.md) | `LiquidAI/LFM2.5-8B-A1B`, `LiquidAI/LFM2-24B-A2B` | MoE | hybrid short-convolution layers |
| [ZAYA1](cookbooks/halo-zaya1-cookbook.md) | `Zyphra/ZAYA1-8B` | MoE | trains without gradient checkpointing, always |
| [Command A+](cookbooks/halo-command-a-plus-cookbook.md) | `CohereLabs/command-a-plus-05-2026-bf16` | MoE | 200B+; pinned revision |
| [Nemotron 3.5](cookbooks/halo-nemotron-3.5-super-cookbook.md) | `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16` | MoE | Mamba-2 layers; EP8 on B300; the text-only `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` has its own recipes |
| [Bailing / Ling](cookbooks/halo-ling-cookbook.md) | `inclusionAI/Ling-mini-2.0` | MoE | needs `trust_remote_code` |
| [Inkling](cookbooks/halo-inkling-cookbook.md) | `thinkingmachines/Inkling-Small` | MoE | multimodal; SDPA; the tokenizer ships no pad token |
| [Inkling-2-Mini](cookbooks/halo-inkling-2-cookbook.md) | `thinkingmachines/Inkling-2-Mini` | MoE | layers 6–17 run three times per forward; its NVFP4/MXFP8 experts load as bf16, so it can be LoRA trained on a single card at EP1. On a B300 capped at 94 GiB, a 96 GB card's budget, rows of 12,800 tokens fit ([recipe](../examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml)). It can also be trained over frozen quantized experts at EP ≥ 2 |
| [Inkling 2](cookbooks/halo-inkling-2-cookbook.md) | `thinkingmachines/Inkling-2-Small` | MoE | its own FlexAttention kernel on CUDA, chosen automatically; NVFP4/MXFP8 experts only, so LoRA over frozen quantized experts at EP ≥ 2; environmental GRPO serves it as an adapter from its own vLLM tag (`make build-vllm-inkling2`, `make up-vllm-inkling2`, `make train-inkling2`) |
| [DeepSeek-V4](cookbooks/halo-deepseek-v4-cookbook.md) | `deepseek-ai/DeepSeek-V4-Flash` | MoE | eager attention only; one document per row (`packing` and `padding_free` refused); convert to bf16 first |
| [GLM-5 Next](cookbooks/halo-glm-5.3-flash-cookbook.md) | `zai-org/GLM-5.3-Flash` | MoE | convert fp8 to bf16 first; SDPA only; LoRA fits one 8-GPU machine, a full fine-tune takes two |
| [Step-3.7 Flash](cookbooks/halo-step-3.7-flash-cookbook.md) | `stepfun-ai/Step-3.7-Flash` | MoE | composite VLM; SDPA only |
| [Muse Spark Open](cookbooks/halo-muse-spark-cookbook.md) | `unsloth/Muse-Spark-Open-816B-A42B` | MoE | bf16 experts fit only at EP8 on one 8× B300 node, so the recipes train LoRA on the text tower's attention there. Both ran twice on the release. The Hub example is the public mirror of the gated `meta-models` release, under the Muse Model License. The NVFP4 release loads only under `frozen_quantized_experts`, with attention adapters only. Its recipe trains at EP4 as a four-GPU job, which ran once for 10 steps on four B300s |
| [Qwen3-Next](cookbooks/halo-qwen3-next-cookbook.md) | `Qwen/Qwen3-Next-80B-A3B-Instruct` | MoE | hybrid linear attention; tiny-model GPU tests only |
| [Qwen3.8-Flash-Next](cookbooks/halo-qwen3.8-flash-next-cookbook.md) | `Qwen/Qwen3.8-Flash-Next` | MoE | experimental: text tower under EP, ETP and PP; 95 GiB n-gram table in host memory |
| [Qwen4-35B-A3B](cookbooks/halo-qwen4-cookbook.md) | `Qwen/Qwen4-35B-A3B` | MoE | experimental: text rows go to the text tower (`tokenizer_subfolder: tokenizer-compat`) and image rows to the whole model ([image rows](../agent-docs/models/qwen4_exp.md#image-rows) ↗); the EP8 full fine-tuning and LoRA recipes each ran 30 steps on a single 8× B300 node; environmental and online GRPO run against this repo's vLLM image, and environmental GRPO against its SGLang image |
| [Qwen3.8-27B](../agent-docs/models/qwen3_5.md#qwen38-27b) ↗ | `Qwen/Qwen3.8-27B` | dense | the Qwen3.5 dense path; one environmental GRPO recipe, no SFT recipe |
| [Qwen3 dense](../agent-docs/models/qwen3.md) ↗ | `Qwen/Qwen3-4B-Instruct-2507` | dense | the reference dense family |
| Any other HF causal LM | Llama, Mistral, Phi, … | dense | FSDP2 by default; TP needs a `tp_plan` |

The last column shows the main constraint for each family. The
[Supported matrix](supported-matrix.md) shows the modes and rollout engines each family supports,
and it wins over a recipe when they disagree.

## Cookbooks

If a family's name links to a [cookbook](cookbooks/README.md), it has a worked path from
`docker pull` to a served checkpoint. It includes the exact `halo launch` commands and the LoRA and
RL variants the family supports. If your family has a cookbook, start there. The index also has a
list of [which cookbook shows a feature](cookbooks/README.md#find-a-feature).

## Multimodal checkpoints

Gemma 4, Mistral 4, Ministral 3, Muse Glimmer, Command A+, Inkling, Inkling 2, GLM-5 Next, Step-3.7
Flash, Nemotron 3.5 Super VL, Qwen3.5/3.6, Qwen3.8-Flash-Next and Qwen3-VL are natively multimodal.
Halo loads the full model, vision and text together, and uses the data path that matches your
dataset, not the checkpoint:

- If your dataset has images, the whole run trains with the VLM pipeline, which uses standard padding.
  You can't pack it.
- If your dataset is text-only, then it trains on the same checkpoint with the text pipeline, and
  you can pack.

Some multimodal checkpoints have a text-only variant: Qwen3.5/3.6, Qwen3.8-Flash-Next, Qwen4-35B-A3B,
Nemotron 3.5 Super VL and Llama 4. To use it, set `text_only_model: true`, as the Qwen3.8-Flash-Next,
Qwen4-35B-A3B and Nemotron 3.5 Super VL recipes do. The other multimodal checkpoints refuse it. If you
do not set `text_only_model`, SFT and distillation train Qwen4-35B-A3B's image rows on the whole model,
which is experimental ([image rows](../agent-docs/models/qwen4_exp.md#image-rows) ↗).

Muse Spark Open is also multimodal, but it refuses both image rows and `text_only_model`. It loads whole
and trains on text rows, with its vision and audio towers frozen.

You can use image data with SFT, DPO, KTO, SMPO, offline GRPO and both distillation trainers.
PaliGemma accepts images for SFT and distillation only, and Nemotron-H refuses them for DPO and KTO.
You can also do reward modeling on images, but only if the checkpoint has a multimodal
sequence-classification head, like Gemma 4 and Qwen3.5/3.6. Classification, online GRPO, async GRPO
and embedding are text-only.

## Adding a family

If your family trains under plain FSDP2, you don't need to write any code. If you want context
parallelism, you write one wrapper class, which registers itself. If you want expert parallelism,
you write one EP layer file and the family's spec, and add an import to the roster.

See [Model integration cost](model-integration-cost.md) for what an EP layer costs and
[Adding a Model](../agent-docs/models/adding-a-model.md) ↗ for the procedure.
