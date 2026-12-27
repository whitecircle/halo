# Halo user guide

Halo is a distributed training toolkit for large language models. It is built on top of the
HuggingFace stack (Transformers, TRL, Accelerate) and adds expert, context, tensor, expert-tensor
and pipeline parallelism to native HuggingFace models.

Halo covers supervised fine-tuning through asynchronous multi-turn RL, on dense models and the MoE
families in the [Supported matrix](supported-matrix.md#model-families). You start with a HuggingFace
model and end with a model that loads with `from_pretrained`.

Read the guide in order for a first run, or jump to the section you need. Links marked ↗ go to
[`agent-docs/`](../agent-docs/README.md), the detailed reference written for the AI agents that
maintain the repo, which is worth reading if you want to understand the mechanism.

## Get started

- [Installation](installation.md): pull or build the image, start a container,
  set up `.env` and the caches.
- [`whitehalo` launcher and SDK](whitehalo.md): `pip install whitehalo` if you want to launch from a
  host without PyTorch, on Docker or rootless Podman. It runs preflight checks, sets up images and
  can be driven from Python or by an agent.
- [Quickstart](quickstart.md): launch an example config and watch it train.
- [Choosing a method](choosing-a-method.md): match the data you have to a
  trainer.

## Train

- [Training methods](training-methods/README.md): every method, the data it
  trains on and its `halo launch` name.
- [SFT](training-methods/sft.md): supervised fine-tuning, including VLMs and
  continued pretraining.
- [Preference](training-methods/preference.md): DPO, SMPO and KTO.
- [Reward and classification](training-methods/reward-and-classification.md):
  Bradley-Terry scorers and sequence-level labels.
- [Distillation](training-methods/distillation.md): teacher, self and online
  SDPG.
- [Embedding](training-methods/embedding.md): retrieval and similarity tuning
  with SentenceTransformers losses.
- [Offline GRPO](training-methods/offline-grpo.md): RL from completions you
  already scored.
- [Online GRPO](training-methods/online-grpo.md): RLVR, where the model
  generates and verifiable rewards score it.
- [Async GRPO with Environments](training-methods/async-grpo-environments.md):
  multi-turn, tool-using RL with Ray actors and overlapped rollouts.
- [GRPO rewards](training-methods/rewards.md): choosing and setting up the reward
  terms the GRPO methods share, from rules to LLM judges, reward models and
  White Circle policies.

## Configure

- [Writing a config](configuration.md): the blocks, the keys that matter, CLI
  overrides, and what the parser refuses.
- [Datasets](data.md): the columns each method reads, mixing sources, and
  offline tokenize, pack and shard.
- [Environment variables](environment-variables.md): the few you set. The image already sets the
  ones that are easy to get wrong.
- [The `halo` CLI](cli.md): `halo launch` for training, `halo run` for every
  other tool.

## Serve rollouts

- [Rollout servers](rollout-servers.md): the vLLM or SGLang container the RL
  methods generate with, and the NCCL weight sync.

## Scale

- [Parallelism](parallelism.md): EP, CP, TP, ETP and PP, plus the rules that reject an invalid
  layout before it wastes a run.
- [Clusters and multi-node](clusters.md): one torchrun per node, fabric,
  storage, SkyPilot, RunPod, Nomad.
- [Hugging Face Jobs](huggingface-jobs.md): run Halo on managed HF GPUs
  (`h200`, `rtx-pro-6000`) with Storage Buckets and Network Groups.
- [Modal](modal.md): run Halo on Modal GPUs (`B200`, `H200`, `H100`) with
  `whitehalo`, Volumes v2, and multi-node clusters.
- [Daytona](daytona.md): run Halo in one Daytona GPU sandbox, and send
  environmental GRPO's code execution to Daytona sandboxes.
- [Performance](performance.md): what throughput to expect, what moves it and what doesn't.
- [Supported matrix](supported-matrix.md): model family × mode, runtime
  versions, what is validated and the standing limits.

## Operate

- [Checkpoints](checkpoints.md): save, resume, merge, quantize, serve, upload.
- [Monitoring](monitoring.md): the log file, W&B or ClearML, and the opt-in
  metrics.
- [Troubleshooting](troubleshooting.md): OOM, rejected configs, hangs, and
  RL-specific failures.

## Models

- [Supported models](models.md): every family at a glance, and what to know
  about each.
- [Model cookbooks](cookbooks/README.md): end-to-end recipes per family, from
  `docker pull` to a trained checkpoint.
- [Model integration cost](model-integration-cost.md): what it takes to support
  a new family.

## Contribute

- [Contributing](contributing.md): the issue-first, approval-gated process and
  the bar a PR has to clear.
- [AI tooling](ai-tooling.md): the repo-aware agent skills that ship with the
  images.

[GPU Training Theory](../agent-docs/reference/gpu-training-theory.md) ↗ explains
the limits a training step hits on one GPU and across many, with measurements
on B300 GPUs, and how to find which one your step is hitting.
