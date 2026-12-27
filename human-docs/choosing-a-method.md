# Choosing a method

The right choice depends on the data you have and what you want the model to do. You can switch
between methods by changing the config, because they all use the same YAML format and the same
parallelism stack. The last column is the name you pass to `halo launch`
([Quickstart](quickstart.md)).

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

- DPO, SMPO and KTO all use preference data. SMPO doesn't need a reference model. Its bounded loss
  stops pushing on a pair once it's well separated, and an SFT term protects generation quality. DPO
  needs a frozen reference model to score against, which means another copy in memory, unless you
  train LoRA or, under EP, ETP, TP or PP, precompute the reference log-probs. KTO keeps a reference
  model under the same rules as DPO, but it uses unpaired thumbs-up / thumbs-down labels.
- Preference training is similar to reward modeling in that they both read the same pairs. DPO, SMPO
  and KTO change the policy, while `reward/reward-model` trains a scorer. You can use that later,
  for rejection sampling or as a reward for GRPO.
- Offline GRPO uses pre-scored completions, and doesn't generate anything. Online GRPO (RLVR)
  generates single-turn completions and scores them with verifiable rewards. Async GRPO with
  environments adds multi-turn tool use, and can overlap rollouts with training. A reference is only
  used when the KL term of the method is on: `kl_beta` for offline, `beta` for online and async.
- `teacher-distill` uses a separate, larger model as the teacher. In self-distillation, the same
  model is its own teacher (given the answer as a hint), either offline (`self-distill`) or
  on-policy (`grpo/online --use_sdpg=true`).

The [Supported matrix](supported-matrix.md#training-methods) shows which trainer works in which
parallelism mode.

## Pretraining

Pretraining is `sft` on raw text, but you need to tokenize your data offline first
(`halo run prepare-dataset --mode text`). To train from random weights, set `init_from_scratch: true`.

For a given `seed`, a from-scratch run starts from the same weights on every layout. But some layouts
first build the whole model in the host memory of each rank, so if the model doesn't fit there, create
the random-init checkpoint in a separate step and then train from that. See
[Pretraining](../agent-docs/training-methods/pretraining.md#random-initialization) ↗ for the list of
layouts.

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
