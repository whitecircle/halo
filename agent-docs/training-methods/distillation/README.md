# Distillation

Fit a student to a teacher's token-level output distribution. The three methods differ in where the teacher comes from and whether training is on- or off-policy.

| Aspect | [Teacher](teacher-distillation.md) | [Self](self-distillation.md) | [Online SDPG](online-sdpg.md) |
|---|---|---|---|
| Teacher | A separate frozen model | The student, given a hint | The student, given a hint |
| Policy | Off-policy, fixed dataset | Off-policy, fixed responses | On-policy, student rollouts |
| Generation | None | None | vLLM rollouts |
| Objective | `distill_alpha·L_distill + (1−distill_alpha)·L_clm` | `L_sft + beta(k)·L_OPD + alpha·L_ref` | `L_GRPO + beta(k)·L_OPD` |
| Trainer | `DistributedTeacherDistillationTrainer` | `DistributedSelfDistillationTrainer` | `DistributedSDPGTrainer` |
| Script | `distillation/teacher_distill.py` | `distillation/self_distill.py` | `grpo/online.py --use_sdpg` |
| Modality | Text + VLM | Text + VLM | Text only |

Use [teacher distillation](teacher-distillation.md) when a separate, stronger teacher is available. With one model and gold answers in the dataset but no generation budget, use [self-distillation](self-distillation.md); with one model, a verifier and a vLLM rollout budget, use [online SDPG](online-sdpg.md).

All three take EP, TP, ETP, EP+TP and EP+ETP on the student. None takes CP or PP: each needs a second whole-model forward that neither the sequence split nor the stage split can reproduce.

Every divergence, the gold-token gate and the hard-label cross-entropy score the logits one token chunk at a time under a checkpoint (`token_divergence` in `halo/trainers/distillation/divergences.py`). The backward therefore holds each forward's logits and no fp32 `[tokens, vocab]` plane, and those logits planes are the peak beyond the models. `use_chunked_distillation_loss` builds no logits plane in teacher distillation ([Chunked loss](teacher-distillation.md#chunked-loss)) or self-distillation ([Chunked loss](self-distillation.md#chunked-loss)), and `use_chunked_grpo_logprobs` builds none for online SDPG's OPD term ([Chunked OPD term](online-sdpg.md#chunked-opd-term)).

## Dataset

Teacher distillation and self-distillation read the SFT conversation format under `conversation_field`. Its default is `messages` for teacher distillation and `prompt` for self-distillation, so set it to match your data.

```jsonl
{"messages": [{"role": "user", "content": "Explain gravity."}, {"role": "assistant", "content": "Gravity is a fundamental force..."}]}
```

Self-distillation also reads a gold-answer column (`sdpg_answer_field`, default `answer`) to build the teacher's hint. Online SDPG reads the online-GRPO `{"prompt", "answer"}` format, where the answer feeds both the verifier reward and the hint.
