# Distillation

Distillation trains a student to match a teacher's next-token distribution rather than hard labels,
which carries more signal per token than plain [SFT](sft.md). Halo has three variants, which differ
in where the teacher comes from and whether the data is fixed or generated live.

| Variant | Teacher | Needs a second model | Needs a rollout server | `halo launch` |
| --- | --- | :--: | :--: | --- |
| Teacher distillation | a separate frozen model | yes | no | `teacher-distill` |
| Self-distillation | the student, shown the answer | no | no | `self-distill` |
| Online SDPG | the student, shown the answer | no | yes (vLLM) | `grpo/online --use_sdpg=true` |

The student can use expert, tensor or expert-tensor parallelism in all three. None of them supports
context or pipeline parallelism. The MoE recipes are in `examples/distillation/gptoss/` and
`examples/distillation/gemma4/`.

## Teacher distillation

The data is in SFT conversation format, read from the `messages` column by default (`conversation_field`). Both models
are loaded on every rank, the teacher as weights only, so memory is the limiting factor and every shipped teacher
recipe uses LoRA on the student. A run from
[cached teacher targets](../../agent-docs/training-methods/distillation/teacher-distillation.md#cached-teacher-targets)
only holds the student. A teacher whose tokenizer maps every token to the same id as the student can use any
`distill_loss` except `uld` and `uld_hybrid`. A teacher with a different tokenizer can only use those two losses, which
compare the two models on groups of tokens that spell the same text. The script checks this before any teacher weight
is loaded. `examples/distillation/lfm2/distill-lfm2.5-1.2b-from-qwen3-4b-uld.yaml` distills LFM2.5-1.2B from Qwen3-4B
in this way, and `examples/distillation/lfm2/distill-lfm2.5-1.2b-from-qwen3-4b-tools-uld-hybrid.yaml` does the same
with `uld_hybrid` on multi-turn tool calls.

```bash
halo launch teacher-distill \
    examples/distillation/qwen3_5/distill-qwen3.5-9b-from-qwen3.6-35b-a3b.yaml -n 8
```

`distill_alpha` weights the divergence against the cross-entropy term, and `distill_loss` picks the
divergence. `cosine_similarity` tolerates a teacher whose logit scale differs, and `jensen_shannon`
moves from forward KL (`distill_jsd_beta: 0`) to reverse KL (`1`).

## Self-distillation

Self-distillation needs no second model and generates nothing. It runs the same weights twice per step, once on the
prompt and once on the prompt plus a hint that reveals the gold answer. The hinted forward is the teacher, and the
student is pulled toward it on top of an ordinary SFT loss. Use this when you don't have anything stronger than your own
model, but you do have answers in the dataset. Conversations are read from the `prompt` column by default, and
`conversation_field` names another.

```bash
halo launch self-distill examples/distillation/qwen3_5/self-distill-qwen3.5-9b.yaml -n 8
```

- Leave headroom for the hint in `max_length`. Neither branch is truncated, so an over-length row raises.
- `assistant_message_template` must byte-match what the chat template renders, and
  `train_on_completions_only` must stay on while the distillation term is.
- Setting `reference_kl_coef: 0` avoids loading a reference model. Raising it means a second model
  resident in memory, a full unsharded copy on every rank.

## Online SDPG

SDPG is [Online GRPO](online-grpo.md) plus the same answer-hinted teacher term. Use it when the policy
solves too few prompts for GRPO's group signal to work on its own. It needs everything the online
trainer does: a running [rollout server](../rollout-servers.md) and the `{"prompt", "answer"}` dataset.
No shipped config turns it on, so start from the template, which has the block commented out:

```bash
# trainer on GPUs 0-6, the vLLM server holding GPU 7
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6 halo launch grpo/online \
    examples/grpo/online/rlvr-online-grpo-template.yaml -n 7 \
    --use_sdpg=true --sdpg_beta_base=1.0
```

SDPG adds a no-grad teacher forward on the longer hinted sequence. By default it keeps both the student
and teacher logits alive until backward, so it runs out of memory at batch sizes where Online GRPO would
fit. Set `use_chunked_grpo_logprobs: true` to avoid building either.

## What to watch

- **Teacher distillation:** `distillation_loss` should fall while `sft_loss` stays sane. If you get an
  OOM on the first step, both models and their logits did not fit. Set
  `use_chunked_distillation_loss: true` first, then cut `max_length` or move the student to LoRA.
- **Self-distillation and SDPG:** watch `opd_loss` against the live `opd_beta` coefficient. If the
  coefficient is pinned at zero, the schedule never ramped.
- **Self-distillation:** if you OOM on the first step, the student's logits, the hinted teacher's and
  the reference's did not fit. Set `use_chunked_distillation_loss: true` first, then cut `max_length`.
- **SDPG:** an `opd_loss` of exactly zero means no rollout in the batch had a positive advantage. It
  happens now and then, but if it persists, the verifier is broken.

Each variant has a reference page with every knob, loss and refusal:
[Teacher](../../agent-docs/training-methods/distillation/teacher-distillation.md) ↗,
[Self](../../agent-docs/training-methods/distillation/self-distillation.md) ↗ and
[Online SDPG](../../agent-docs/training-methods/distillation/online-sdpg.md) ↗.
