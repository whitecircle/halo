# Distillation

Distillation trains a student model to match a teacher's token-level output distribution. The three methods differ in where the teacher comes from and whether training is on- or off-policy.

| Aspect | [Teacher](teacher-distillation.md) | [Self](self-distillation.md) | [Online SDPG](online-sdpg.md) |
|---|---|---|---|
| Teacher | A separate frozen model | The student, given a hint | The student, given a hint |
| Policy | Off-policy, fixed dataset | Off-policy, fixed responses | On-policy, student rollouts |
| Generation | None | None | vLLM rollouts |
| Objective | `distill_alpha·L_distill + (1−distill_alpha)·L_clm` | `L_sft + beta(k)·L_OPD + alpha·L_ref` | `L_GRPO + beta(k)·L_OPD` |
| Trainer | `DistributedTeacherDistillationTrainer` | `DistributedSelfDistillationTrainer` | `DistributedSDPGTrainer` |
| Script | `distillation/teacher_distill.py` | `distillation/self_distill.py` | `grpo/online.py --use_sdpg` |
| Modality | Text + VLM | Text + VLM | Text only |

If you have a separate, stronger teacher, use [teacher distillation](teacher-distillation.md). If you have one model and gold answers in your dataset but no generation budget, use [self-distillation](self-distillation.md). If you have one model, a verifier and a vLLM rollout budget, use [online SDPG](online-sdpg.md).

All three take EP, TP, ETP, EP+TP and EP+ETP on the student. None takes CP or PP, because each needs a second
whole-model forward that neither the sequence split nor the stage split can reproduce.

Every divergence, the gold-token gate and the hard-label cross-entropy score the logits in token chunks
under a checkpoint (`token_divergence` in `halo/trainers/distillation/divergences.py`). The backward
therefore holds the logits from each forward, which are the peak memory beyond the models, but no fp32
`[tokens, vocab]` plane. `use_chunked_distillation_loss` avoids the logits plane in teacher distillation
([Chunked loss](teacher-distillation.md#chunked-loss)) and self-distillation
([Chunked loss](self-distillation.md#chunked-loss)), and `use_chunked_grpo_logprobs` avoids it for online
SDPG's OPD term ([Chunked OPD term](online-sdpg.md#chunked-opd-term)).

## Dataset

Teacher distillation and self-distillation expect rows in the SFT conversation format. The column they read is set by `conversation_field`, which is `messages` by default for teacher distillation and `prompt` for self-distillation. Set it to match your data.

```jsonl
{"messages": [{"role": "user", "content": "Explain gravity."}, {"role": "assistant", "content": "Gravity is a fundamental force..."}]}
```

Self-distillation also reads a column with the gold answer (`sdpg_answer_field`, default `answer`), and it uses that to build the hint for the teacher. For online SDPG, the format is the same as for online GRPO, `{"prompt", "answer"}`. There the answer is used both for the verifier reward and for the hint.
