# Training Methods

Each method runs a script under `scripts/training/`, which `halo launch` finds by name. Pre-training
uses the SFT script, and online SDPG uses the online GRPO one. Every method takes a YAML config, a
HuggingFace checkpoint and a dataset, and writes a HuggingFace checkpoint. If you are unsure which to
use, [Choosing a Method](../choosing-a-method.md) maps your data to the right trainer.

| Method | Trains on | `halo launch` | Page |
| --- | --- | --- | --- |
| SFT | conversations, text or image | `sft` | [Supervised fine-tuning](sft.md) |
| Pre-training | raw text, or a random-init model | `sft` | [Supervised fine-tuning](sft.md#run) |
| SMPO | `prompt` / `chosen` / `rejected`, no reference model | `smpo` | [Preference](preference.md) |
| DPO | `prompt` / `chosen` / `rejected`, against a reference | `dpo` | [Preference](preference.md) |
| KTO | `prompt` / `completion` / boolean `label` | `kto` | [Preference](preference.md) |
| Reward modeling | preference pairs, output is a scalar scorer | `reward/reward-model` | [Reward & classification](reward-and-classification.md) |
| Classification | text plus a single- or multi-label `label` | `classification` | [Reward & classification](reward-and-classification.md) |
| Offline GRPO | prompts with completions you already scored | `grpo/offline` | [Offline GRPO](offline-grpo.md) |
| Online GRPO (RLVR) | prompts with a verifiable answer, generated live | `grpo/online` | [Online GRPO](online-grpo.md) |
| Async GRPO with Environments | multi-turn, tool-using trajectories | `grpo/environmental` | [Async GRPO](async-grpo-environments.md) |
| Teacher distillation | conversations, plus a second frozen model | `teacher-distill` | [Distillation](distillation.md) |
| Self-distillation | conversations with gold answers, one model | `self-distill` | [Distillation](distillation.md) |
| Online SDPG | prompts with an answer, generated live | `grpo/online --use_sdpg=true` | [Distillation](distillation.md#online-sdpg) |
| Embedding | text pairs, triplets or scored pairs | `embedding` | [Embedding](embedding.md) |

Online and Async GRPO use the same reward terms to score completions, and `halo run score-offline-grpo` uses them
to write the rewards for an offline GRPO dataset. [GRPO Rewards](rewards.md) covers how to choose a rule, an LLM
judge, a reward model or White Circle policies, and how to set each up.

## What every method shares

- **Config.** A config is a flat YAML file of trainer fields. You can override most of them on
  the command line after the config path, but `dataset`, `rewards` and a few other
  structured fields stay in the YAML ([Writing a config](../configuration.md#overriding-on-the-command-line)).
- **Data.** Datasets come from the Hub, a local path or `s3://` through the same `dataset:` field,
  and you can mix them in a list ([Datasets](../data.md)). Each method reads different columns.
- **Parallelism.** Expert, tensor and expert-tensor parallelism are supported on every trainer.
  Check the [Supported matrix](../supported-matrix.md#training-methods) for which ones also take
  context or pipeline parallelism.
- **Checkpoints.** You can load them with `from_pretrained` and push them to the Hub without their
  training state ([Uploading](../checkpoints.md#uploading-to-the-huggingface-hub)). Some MoE families
  need a conversion before vLLM or SGLang can serve them. For LoRA, you can merge the adapter with one
  command, including expert LoRA under EP, or set `merge_expert_lora_on_save: true` to fold it into the
  weights at save time. An Inkling 2 adapter on the quantized release's experts does not merge, so use
  `halo run export-engine-adapter` to write it for vLLM to serve. See
  [Checkpoints & Export](../checkpoints.md).

Every hyperparameter and refusal per method is in the
[training-methods reference](../../agent-docs/training-methods/README.md) ↗.
