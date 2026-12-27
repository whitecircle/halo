# Halo

Halo is an LLM training toolkit built on HuggingFace TRL, Transformers, and Accelerate. It provides Expert,
Context, Tensor, Expert-Tensor, and Pipeline parallelism (EP / CP / TP / ETP / PP) for MoE and dense models,
as well as pre-training and post-training methods: SFT, preference optimization (SMPO, DPO, KTO), GRPO,
distillation, reward modeling, classification and embedding. GRPO can be run offline, online (RLVR), or
async with environments, and distillation can be run as teacher, self, or online SDPG. SFT can also train
the multi-token-prediction head that a release ships ([MTP heads](optimization/mtp-heads.md),
`mtp_loss_weight`).

Because the trainers are subclasses of TRL and Transformers trainers, you can train any model on the Hub with
the same `TrainingArguments`, Accelerate FSDP configs, and PEFT/LoRA. The only checkpoint conversion is a
one-time BF16 dequantization of the FP8 releases: always for DeepSeek-V4 and GLM-5 Next, and for Mistral 4
only when you train it without expert parallelism ([Models](models/README.md)).

Start with [Installation](../human-docs/installation.md), [Quickstart](../human-docs/quickstart.md) and
[Choosing a method](../human-docs/choosing-a-method.md), or open the reference for your task directly:

| Task | Direct pages | Section index |
|---|---|---|
| Config fields, `HALO_*` / `DIST_*` env vars, `--key=value` CLI rules | [Configuration Reference](reference/configuration-reference.md) ([env vars](reference/configuration-reference.md#environment-variables), [CLI overrides](reference/configuration-reference.md#cli-overrides)) | [Reference](reference/README.md) |
| `halo launch` / `halo run` scripts, host `whitehalo` CLI and Python SDK | [Scripts Reference](reference/scripts-reference.md), [`whitehalo` SDK](../human-docs/whitehalo.md), [Launch Recipes](parallelism/launch-recipes.md) | [Infrastructure](infrastructure/README.md) |
| SFT, DPO / SMPO / KTO, distillation, offline / online / async GRPO, callbacks | [Callbacks](training-methods/callbacks.md), [Async GRPO](training-methods/async-grpo/README.md), [Offline GRPO](training-methods/grpo/offline.md) | [Training Methods](training-methods/README.md) |
| EP, CP, TP, ETP, PP, FSDP2, LoRA / QLoRA and model family support | [Supported Models](models/README.md), [PEFT / LoRA](optimization/peft.md), [Adding a Model](models/adding-a-model.md) | [Parallelism](parallelism/README.md), [Models](models/README.md) |
| Dataset columns, `dataset_num_proc` sharing, collator turn masking, shared vs local storage | [Dataset Formats](data/dataset-formats.md), [Collators](data/collators.md), [Filesystem Handling](data/filesystem-handling.md) | [Data](data/README.md) |
| Checkpoints, striped or sharded EP saves, resume, rollout servers, errors | [Checkpoints](reference/checkpoints.md), [Rollout Servers](infrastructure/rollout-servers.md), [Troubleshooting](reference/troubleshooting.md) | [Optimization](optimization/README.md), [Contributing](contributing/README.md) |

Before you start tuning, read [GPU Training Theory](reference/gpu-training-theory.md). It explains the limits a training step hits on one GPU and across many, and it gives the measurements behind each optimization lever.

[Why this framework](reference/why-this-framework.md) gives the design rationale and explains how Halo relates to TRL, Accelerate, Unsloth, Axolotl, MS-SWIFT, veRL, and Megatron-LM.
