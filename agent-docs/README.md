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

Start with the guides below, or jump to [Training Methods](training-methods/README.md), [Parallelism](parallelism/README.md), [Models](models/README.md), [Data](data/README.md), [Optimization](optimization/README.md), [Infrastructure](infrastructure/README.md), [Contributing](contributing/README.md), or the [Reference](reference/README.md).

- [Installation](../human-docs/installation.md): pull or build the Blackwell or Hopper image, the supported
  path with everything compiled in, and start a container.
- [Quickstart](../human-docs/quickstart.md): launch an example config, watch it, use the result.
- [Choosing a method](../human-docs/choosing-a-method.md): match the data you have to a trainer.
- [Configuration Reference](reference/configuration-reference.md): the YAML parser, CLI overrides, every field and environment variable.

Before you start tuning, read [GPU Training Theory](reference/gpu-training-theory.md). It explains the limits a training step hits on one GPU and across many, and it gives the measurements behind each optimization lever.

[Why this framework](reference/why-this-framework.md) gives the design rationale and explains how Halo relates to TRL, Accelerate, Unsloth, Axolotl, MS-SWIFT, veRL, and Megatron-LM.
