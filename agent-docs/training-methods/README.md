# Training Methods

Every method is YAML-driven and runs through the same distributed parallelism system, with example configs under
`examples/`.

## Methods at a glance

| Method | Trainer | Dataset columns | When to use |
|---|---|---|---|
| [SFT](sft.md) | `DistributedSFTTrainer` | `prompt` (message list) | Instruction tuning, text or vision-language; also [pre-training](pretraining.md), same trainer and script, and a release's [MTP head](../optimization/mtp-heads.md) (`mtp_loss_weight`) |
| [DPO](preference/dpo.md) | `DistributedDPOTrainer` | `prompt`, `chosen`, `rejected` | Paired preference data, against a reference model; 15 TRL `loss_type` values, combinable |
| [KTO](preference/kto.md) | `DistributedKTOTrainer` | `prompt`, `completion`, `label` | Unpaired binary feedback — one completion, thumbs up or down |
| [SMPO](preference/smpo.md) | `SMPOTrainer` | `prompt`, `chosen`, `rejected` | Preference tuning with no reference model to hold in memory |
| [Offline GRPO](grpo/offline.md) | `OfflineGRPOTrainer` | `prompt`, `completions`, `rewards` (+ optional `images`) | Completions already generated and scored, text or vision-language |
| [Online GRPO (RLVR)](grpo/online.md) | `DistributedOnlineGRPOTrainer` | `prompt`, `answer` | Single-turn verifiable rewards (math, format) against a live vLLM server |
| [Async GRPO with Environments](async-grpo/README.md) | `DistributedAsyncEnvironmentalGRPOTrainer` | `prompt` (+ `answer` where the environment grades against one) | Multi-turn RL with tools, sandboxes or a judge, on vLLM or SGLang |
| [Reward modeling](reward-modeling.md) | `DistributedRewardTrainer` | `chosen`, `rejected` | A Bradley-Terry scorer to rank completions |
| [Classification](classification.md) | `ClassificationTrainer` | `prompt` or `text_field`, `label` | Single- and multi-label sequence classification |
| [Distillation](distillation/README.md) | `DistributedTeacherDistillationTrainer`, `DistributedSelfDistillationTrainer`, `DistributedSDPGTrainer` | SFT conversations (`conversation_field`), or `prompt`, `answer` (online SDPG) | Compress a teacher, or self-distill from a privileged hint (offline or online SDPG) |
| [Embedding](embedding.md) | `EmbeddingTrainer` | text pairs or triplets, optional `label` / `score` | Retrieval and similarity models, 10 SBERT losses and Matryoshka |

The [Preference](preference/README.md) and [GRPO](grpo/README.md) pages give an overview of each family.

For the column types and per-script defaults, see
[Dataset Formats](../data/dataset-formats.md#required-columns-by-method), and for the scripts and their
flags, see the [Scripts Reference](../reference/scripts-reference.md). If you have not yet chosen a method,
see [Choosing a method](../../human-docs/choosing-a-method.md).

## Vision-language support

SFT, DPO, KTO, SMPO, offline GRPO and both off-policy distillation scripts all take images, as does reward
modeling on families with a sequence-classification head. PaliGemma takes images only through SFT and
distillation. Classification, embedding and the rest of the GRPO family are text-only. One script handles
both modalities, and a text-only dataset on a multimodal checkpoint trains through the text pipeline.

[Modality support](../reference/trainer-architecture.md#modality-support) gives the rules per method.
`text_only_model: true` loads a multimodal checkpoint through its text-only sibling
([field reference](../reference/configuration-reference.md#model-checkpoint-and-from-scratch-flags)).

## Parallelism support

No trainer refuses EP, TP or ETP. CP and PP are declare-to-enable per trainer (`SUPPORTS_CP`, `PP_REFUSAL`). [Trainer Compatibility](../reference/trainer-architecture.md#trainer-compatibility) lists which trainers allow each and their limits.

## Experiment tracking

Every script reports to the backend named by `report_to` and logs loss, learning rate and gradient norm
automatically. Halo's callbacks add throughput, MoE expert load, eval-time generations and parameter stats
([Training Callbacks](callbacks.md)).

```yaml
report_to: wandb        # wandb | clearml | tensorboard | none
run_name: my-sft-run    # optional; names the run in the tracker
```
