# Distillation

Distillation trains a student to match the teacher's distribution over the next token, rather than
hard labels. This carries more signal per token than plain [SFT](sft.md).

Halo has three variants of distillation, which differ in the source of the teacher and whether the
data is fixed or generated on the fly.

| Variant | Teacher | Needs a second model | Needs a rollout server | `halo launch` |
| --- | --- | :--: | :--: | --- |
| Teacher distillation | a separate frozen model | yes | no | `teacher-distill` |
| Self-distillation | the student, shown the answer | no | no | `self-distill` |
| Online SDPG | the student, shown the answer | no | yes (vLLM) | `grpo/online --use_sdpg=true` |

The student can use expert, tensor or expert-tensor parallelism in all three. None of them supports
context or pipeline parallelism. The MoE recipes are in `examples/distillation/gptoss/` and
`examples/distillation/gemma4/`.

## Teacher distillation

The data is in SFT conversation format, read from the `messages` column by default (`conversation_field`).
Both models are loaded on every rank, the teacher as weights only, so memory is the limiting factor and every
shipped teacher recipe uses LoRA on the student. A run from
[cached teacher targets](../../agent-docs/training-methods/distillation/teacher-distillation.md#cached-teacher-targets)
only holds the student.

The `distill_loss` you can use depends on the teacher's tokenizer. If it maps every token to the same id as
the student, you can use any loss except `uld` and `uld_hybrid`. If it is a different tokenizer, you can only
use those two losses, which compare the two models on groups of tokens that spell the same text. The script
checks this before any teacher weight is loaded.

`examples/distillation/lfm2/distill-lfm2.5-1.2b-from-qwen3-4b-uld.yaml` distills LFM2.5-1.2B from Qwen3-4B
with `uld`, and `examples/distillation/lfm2/distill-lfm2.5-1.2b-from-qwen3-4b-tools-uld-hybrid.yaml` does the
same with `uld_hybrid` on multi-turn tool calls.

```bash
halo launch teacher-distill \
    examples/distillation/qwen3_5/distill-qwen3.5-9b-from-qwen3.6-35b-a3b.yaml -n 8
```

`distill_alpha` is the weight of the divergence relative to the cross-entropy term, and the
divergence itself is selected with `distill_loss`. `cosine_similarity` tolerates a teacher that has
a different logit scale. `jensen_shannon` interpolates from forward KL (`distill_jsd_beta: 0`) to
reverse KL (`1`).

## Self-distillation

Self-distillation needs no second model and generates nothing. The same weights run twice per step: once on
the prompt, and once on the prompt with a hint that shows the gold answer. The hinted pass is the teacher, and
the student is pulled toward it, in addition to an ordinary SFT loss.

If you don't have anything stronger than your own model, but you do have answers in your dataset, this is the
variant to use. Conversations are read from the `prompt` column by default, but `conversation_field` can name
another one.

```bash
halo launch self-distill examples/distillation/qwen3_5/self-distill-qwen3.5-9b.yaml -n 8
```

- Leave some room for the hint in `max_length`. Neither branch gets truncated, so a row that is too long
  raises.
- `assistant_message_template` must match byte-for-byte what the chat template renders.
  `train_on_completions_only` must also stay enabled for as long as the distillation term is on.
- If you set `reference_kl_coef: 0`, no reference model is loaded. If you raise it, a second model stays
  in memory, and it is not sharded. You get a full copy on every rank.

## Online SDPG

SDPG is [Online GRPO](online-grpo.md) with the answer-hinted teacher term from self-distillation added.
It is useful when the policy solves too few of the prompts for GRPO's group signal to work on its own.

It requires everything the online trainer does: a running [rollout server](../rollout-servers.md) and
the `{"prompt", "answer"}` dataset. No configs ship with it turned on, so start from the template,
which has the block commented out:

```bash
# trainer on GPUs 0-6, the vLLM server holding GPU 7
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6 halo launch grpo/online \
    examples/grpo/online/rlvr-online-grpo-template.yaml -n 7 \
    --use_sdpg=true --sdpg_beta_base=1.0
```

SDPG also does a no-grad forward pass with the teacher, on the longer hinted sequence. By default this
keeps both the student and teacher logits alive until backward, so you run out of memory at batch sizes
where Online GRPO would fit. To avoid building either, set `use_chunked_grpo_logprobs: true`.

## What to watch

- **Teacher distillation:** You should see `distillation_loss` go down, while `sft_loss` stays sane.
  If you get an OOM on the first step, it means that both models and their logits did not fit. First
  try setting `use_chunked_distillation_loss: true`. If that doesn't work, reduce `max_length` or move
  the student to LoRA.
- **Self-distillation and SDPG:** Watch `opd_loss` against the live `opd_beta` coefficient. If you see
  the coefficient pinned at zero, the schedule never ramped.
- **Self-distillation:** If you get an OOM on the first step, it means the student's logits, the
  hinted teacher's and the reference's did not fit. First try setting
  `use_chunked_distillation_loss: true`. If that doesn't work, reduce `max_length`.
- **SDPG:** If you see that `opd_loss` is exactly zero, no rollout in the batch had a positive
  advantage. This happens every now and then, but if it persists, the verifier is broken.

Each variant has a reference page with every knob, loss and refusal:
[Teacher](../../agent-docs/training-methods/distillation/teacher-distillation.md) ↗,
[Self](../../agent-docs/training-methods/distillation/self-distillation.md) ↗ and
[Online SDPG](../../agent-docs/training-methods/distillation/online-sdpg.md) ↗.
