# Choosing a method

Pick the method that fits the data you have and what you want the model to do. Every method uses the
same YAML format and parallelism stack, so you can switch by changing the config. The last column is
the name you pass to `halo launch` ([Quickstart](quickstart.md)).

| Method | Use when | Data | `halo launch` |
| --- | --- | --- | --- |
| SFT | Teach format, behavior or a domain from example conversations | conversations (`prompt`) | `sft` |
| SFT (VLM) | Same, with images. `sft` takes the VLM path when a multimodal checkpoint meets image data | image conversations | `sft` |
| Classification | Predict a sequence-level label (safety, topic, toxicity) | conversation (`prompt`) or raw text, + `label` | `classification` |
| Reward modeling | Train a Bradley-Terry scorer to use later | `chosen` / `rejected` pairs | `reward/reward-model` |
| DPO | Align on preference pairs, held close to a reference model by a KL term | `chosen`, `rejected` (+ optional `prompt`) | `dpo` |
| SMPO | Align on preference pairs without a reference model | `chosen`, `rejected` (+ optional `prompt`) | `smpo` |
| KTO | Your feedback is unpaired thumbs-up / thumbs-down, not pairs | `prompt`, `completion`, `label` | `kto` |
| [Offline GRPO](training-methods/offline-grpo.md) | You already have scored completions; no live generation | `prompt`, `completions`, `rewards` | `grpo/offline` |
| [Online GRPO (RLVR)](training-methods/online-grpo.md) | The model generates and earns rule-based, verifiable rewards (math, format) | `prompt`, `answer` | `grpo/online` |
| [Async GRPO with Environments](training-methods/async-grpo-environments.md) | Multi-turn, tool-using, agentic trajectories | `prompt`, plus `answer` where the environment grades one | `grpo/environmental` |
| Teacher distillation | Compress a separate, larger teacher into a smaller student | conversations | `teacher-distill` |
| Self-distillation | Improve the model with a privileged answer hint, no second model | conversations + answer | `self-distill` |
| Online SDPG | On-policy self-distillation | `prompt`, `answer` | `grpo/online --use_sdpg=true` |
| Embedding | Tune for retrieval, similarity or clustering | pairs, triplets or scored pairs | `embedding` |

## Similar methods compared

- DPO, SMPO and KTO all train on preference data. DPO scores against a frozen reference model, which
  means a second copy in memory unless you train LoRA or, under EP, ETP, TP or PP, precompute the
  reference log-probs. SMPO needs no reference model: its bounded loss stops pushing a pair once it
  is well separated, and an SFT term protects generation quality. KTO takes unpaired thumbs-up /
  thumbs-down labels and keeps a reference model under the same rules as DPO.
- Preference training and reward modeling both read the same pairs. DPO, SMPO and KTO change the
  policy, while `reward/reward-model` trains a scorer you can use later, for rejection sampling or
  as a GRPO reward.
- Offline GRPO trains on pre-scored completions and generates nothing, while online GRPO (RLVR)
  generates single-turn completions and scores them with verifiable rewards. Async GRPO with
  environments adds multi-turn tool use and can overlap rollouts with training. Each scores against
  a reference only when its KL term is on: `kl_beta` for offline, `beta` for online and async.
- `teacher-distill` learns from a separate, larger model, while self-distillation uses the same
  model as its own teacher (given the answer as a hint), either offline (`self-distill`) or
  on-policy (`grpo/online --use_sdpg=true`).

The [Supported matrix](supported-matrix.md#training-methods) shows which trainer works in which
parallelism mode.

## Pretraining

Pretraining is `sft` on raw text, which you need to tokenize offline first
(`halo run prepare-dataset --mode text`). Set `init_from_scratch: true` to train from random
weights.

A from-scratch run starts from the same weights on every layout for a given `seed`. Some layouts build
the whole model in each rank's host memory first, so if the model does not fit there, create the
random-init checkpoint in a separate step and train from it.
[Pretraining](../agent-docs/training-methods/pretraining.md#random-initialization) ↗ lists the layouts.

## Extra infrastructure

Online GRPO and online SDPG use a separate vLLM server for generation. Async GRPO with environments
can use vLLM or SGLang ([Rollout servers](rollout-servers.md)). All other methods train without a
rollout server or Ray.

Async GRPO also uses Ray rollout actors. If you have two or more servers, or a single server that
opts in, it uses a prefetch queue to overlap rollouts with training. To use SGLang for generation,
set `rollout_backend: sglang`, subject to the limits in the
[Supported matrix](supported-matrix.md#rollout-engines).

Every hyperparameter, per method, is in the
[training methods reference](../agent-docs/training-methods/README.md) ↗.
