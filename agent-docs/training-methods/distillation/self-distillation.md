# Self-Distillation

One model is used for both roles. The student sees the prompt, and the teacher sees the same prompt plus a hint that reveals the gold answer. Training distills the student toward the teacher on the shared response tokens, in addition to the SFT objective.

Use this when you have no stronger teacher but your dataset has gold answers. If you have a separate teacher, use [teacher distillation](teacher-distillation.md). If you have a verifier and a rollout budget, use [online SDPG](online-sdpg.md).

The trainer is `DistributedSelfDistillationTrainer`, which extends `DistributedSFTTrainer`. The script is `scripts/training/distillation/self_distill.py`, for text and VLM runs. EP, TP and ETP are supported, but CP and PP are rejected, because the teacher forward runs a second, longer sequence through the whole model ([matrix](../../reference/trainer-architecture.md#trainer-compatibility)).

The loss is `L_sft + beta(k)·L_OPD + alpha·L_ref`. The teacher forward reuses the trainable model in `eval()` under `torch.no_grad()`, so no second model is held.

## Configuration

The config class is TRL's `SFTConfig`, so `max_length` defaults to `1024`; set it explicitly.

```yaml
model_name_or_path: Qwen/Qwen3.5-9B
dataset: open-r1/OpenR1-Math-220k:default   # raw SFT conversations + a gold-answer column
conversation_field: messages
sdpg_answer_field: answer
test_size: 0.02

sdpg_loss: reverse_kl
sdpg_beta_base: 1.0
sdpg_beta_warmup_steps: 50                  # ramp OPD in after SFT settles
sdpg_beta_decay_steps: 100                  # phase OPD out near the end
opd_exclude_eos: true
reference_kl_coef: 0.0

train_on_completions_only: true
assistant_message_template: "<|im_start|>assistant\n"   # required; must byte-match the template
per_device_train_batch_size: 1
gradient_accumulation_steps: 16
learning_rate: 1.0e-05
max_length: 16384
gradient_checkpointing: true
output_dir: checkpoints/self-distill-qwen3.5-9b
```

The hint (`sdpg_hint_template`) is appended to the last user turn for the teacher forward only. The `{answer}` and `{solution}` slots are filled from the `sdpg_answer_field` and `privileged_solution_field` columns. A row with a blank named slot gets no hint, and a prep-time warning counts these rows. The OPD coefficient follows `beta(k) = base · min(1, k/T_warm) · min(1, (T−k)/T_decay)`. Every OPD loss is scaled by `T²` at `sdpg_temperature`, and `jensen_shannon` runs at `sdpg_jsd_beta` ([Generalized JSD](teacher-distillation.md#generalized-jsd)). `sdpg_beta_base: 0` builds no teacher branch and skips the teacher forward. `opd_exclude_eos` excludes EOS/stop tokens from OPD but not from SFT.

On Blackwell, if you leave `attn_implementation` unset, a softcapped student (Gemma 2) gets FA2 if a training or evaluation batch has more than one row, because its padded batches reach FA4's varlen kernels and softcapped attention is kept off those. If you pin `flash_attention_4` and the load keeps it for such batches, the run raises before any weights are loaded ([Flash Attention](../../optimization/flash-attention.md#model-specific-handling)). This applies to Gemma 2 27B, since the resolver moves a head_dim-256 pin to FA2.

`reference_kl_coef` adds a KL anchor to `reference_model_name_or_path`, or to the student's init weights when that is not set. The reference is loaded on the student's attention request and with the run's added special tokens, as a preference reference is. A separate repo is loaded at its own main, never at the policy's `model_revision`. Its tokenizer is read from `reference_tokenizer_subfolder` if set, as a Qwen4 release requires. If that tokenizer maps any token to a different id than the policy repo's does, the run is refused before the reference's weights are loaded.

The reference resolves the attention request against its own config, so a pinned `flash_attention_4` that it keeps on padded rows for softcapped attention raises before any weight loads too. A Gemma 2 27B reference does this even when the student is a Gemma 2 9B, whose own load moves the pin to FA2. An image run refuses a separate Qwen4 reference ([Qwen4](../../models/qwen4_exp.md#frozen-references-and-teachers)). Under EP, ETP or TP, Halo warns that the reference is a whole dense replica on every rank, experts included, so budget for its memory. Its log-probs match the policy's up to kernel numerics.

`confidence_field` weights each row by `conf**confidence_power`, divided by its mean over the train split so it works at any batch size. `confidence_weight_opd` applies this to OPD as well as SFT. See [SelfDistillScriptArguments](../../reference/configuration-reference.md#selfdistillscriptarguments) for the types, defaults and bounds.

These combinations raise:

- With `sdpg_beta_base: 0`, a non-default `sdpg_*` knob, `sdpg_answer_field`, `privileged_solution_field`, `confidence_weight_opd` or `opd_exclude_eos` raises. `sdpg_temperature` is still allowed with `reference_kl_coef > 0`, since the anchor reads it.
- With `reference_kl_coef <= 0`, a non-default `reference_model_name_or_path` or `reference_kl_loss` raises.
- Without a `confidence_field`, a non-default `confidence_power` or `confidence_weight_opd` raises.
- A `confidence_field` over a presharded dataset raises, because each rank would divide by its own shard's mean.

OPD pairs the k-th supervised token of the student branch with the k-th of the teacher's, so you must keep `train_on_completions_only` on while `sdpg_beta_base > 0`. If you supervise the prompt, the hint shifts every pair after it onto a different token. `assistant_message_template` has no default and is required whenever `train_on_completions_only` is on, and the collator raises at construction without it. Both collators also probe the chat template as `select_data_collator` does (`reject_untrainable_completions`), under the self-distillation span policy and the run's terminators. They refuse a marker the template never renders, and a marker that matches the probed conversations while none of its spans would train a token ([Collators → Constraints](../../data/collators.md#constraints)). Only the per-row warning catches a marker whose text renders but whose tokens never match.

Neither branch is ever truncated, because the teacher branch is longer by the hint and right-truncating it would cut response tokens the student keeps. On the text path a row over `max_length` raises and names the branch, and a row whose two branches do not supervise the same token sequence raises too. Both checks run when the row is encoded at prep, so every rank raises together instead of one rank raising and hanging its peers. Leave headroom for the hint when you size `max_length`.

On the text path, each row's student and hinted teacher branches are rendered, tokenized and labeled once at prep time by `encode_self_distill_row` (cached under the collator's render knobs and the encoder's source), and the collator only pads them. The VLM collator tokenizes at collation time. The script refuses any inherited SFT knob that cannot reach these collators: `packing`, `padding_free`, `eval_packing`, `completion_only_loss`, `assistant_only_loss`, `dataset_text_field`, `dataset_kwargs` and `chat_template_path` (which is applied after the rows are rendered). It also refuses a `loss_type` other than `nll` or `chunked_nll`, because the trainer computes its own cross-entropy. The SFT script's `train_on_last_assistant_only`, `tree_*`, `allow_cross_document_linear_attention`, `generate_eval_examples` and `num_eval_examples` are not keys of this script.

## Launch

```bash
torchrun --nproc_per_node=8 scripts/training/distillation/self_distill.py \
    examples/distillation/qwen3_5/self-distill-qwen3.5-9b.yaml
```

`halo launch self-distill <config> --nproc 8` builds the same line. That model is dense, so it runs plain FSDP2 data parallel; the MoE recipes (`gptoss`, `gemma4`) pin `expert_parallel_size: 8` themselves.

## Vision-language

The data path follows the run, so a multimodal student trained on text-only rows takes the text path. An image run maps raw conversations into `history`/`images` through the shared `prepare_vlm_dataset`, keeping the privileged columns, and collates with `SelfDistillVLMDataCollator`.

A VLM run drops at prep the rows whose hinted teacher text alone is over `max_length`, and its audit refuses a misaligned row there, on every rank at once. Neither check counts image tokens, so a branch they push over still raises at collation. Keep some headroom under `max_length` for the hint.

The hint is text-only, so the image grid is unchanged and the teacher forward shares the student's image features. For `lfm2_vl`, these are cached and replayed to skip a vision-tower re-encode while the OPD term is on, with or without adapters. A dropout in the tower or projector forces the re-encode, since the teacher pass runs in eval mode. An adapter's `lora_dropout` there counts, as does the vision config's `attention_dropout`. Rank 0 logs whether the replay is on, and the reason when it is off.

## Chunked loss

`use_chunked_distillation_loss: true` computes every term without a `[tokens, vocab]` logits plane, by the mechanism of [teacher distillation's chunked loss](teacher-distillation.md#chunked-loss): the same LoRA delta on `lm_head`, head transform, refusals and TP handling. These parts differ:

- One forward call of the student runs its backbone, then the privileged teacher pass through the same backbone, in eval mode and with no gradient. The student pass comes first, so the [image-feature reuse](#vision-language) still works: the teacher pass replays the features the student pass cached. One read of the output embedding projects both, the teacher's rows with the adapter dropout off.
- As with the full-logits path, the k-th supervised position in the student branch is paired with the k-th in the teacher branch, and a row whose branches supervise different counts raises the same error. `opd_exclude_eos` masks EOS and stop positions out of the OPD mean, but not out of the cross-entropy's.
- The reference runs no-grad before that call and is projected at the student's positions, at the width it is
  compared at.
- Each term is averaged over the tokens of each sample. SFT keeps its confidence weight, and so does OPD when `confidence_weight_opd` is set. The reference term has no confidence weight.

Without the flag, construction compares `rows × max_length × vocab` to the memory free on the device once the reference is placed, and warns if it exceeds half. It counts one plane in the run's precision for the student's logits, one for their gradient, one for the teacher's while `sdpg_beta_base > 0` and one for the reference's while `reference_kl_coef > 0`. `max_length` bounds the teacher branch too, since no branch is truncated.

## Testing a setup

```bash
torchrun --nproc_per_node=2 scripts/training/distillation/self_distill.py <config> \
    --max_steps=5 --save_strategy=no --report_to=none
```

The covering CPU tests are `pytest tests/cpu/trainers tests/cpu/data/test_self_distill_collator.py -m cpu`. The GPU scripts are `tests/gpu/trainers/other/test_self_distillation_text.py`, `test_self_distillation_vlm.py` and `tests/gpu/trainers/lora/test_lora_self_distill.py`, each also run with `--chunked` for the chunked loss. Under `--chunked` the last one also checks that the first step's loss equals the full-logits loss of the same batch.

## What to watch

| Signal | Reading |
|---|---|
| `sft_loss` | The hard-label term; the run's base objective |
| `opd_loss` | Student-to-teacher divergence; falls as the hint stops changing the distribution |
| `opd_beta` | The schedule's current coefficient; check it is not pinned at 0 |
| `reference_kl` | Logged only with `reference_kl_coef > 0`; drift from the anchor |

Failure signatures:

- An over-length error names the student or the teacher branch. Raise `max_length`, since the hint needs headroom.
- If a run raises because a row's student and teacher branches supervise different token sequences, the labels reach into the prompt, or the chat template renders an assistant turn differently once the hint is in the user turn.
- If every row is masked and the loss is flat, `assistant_message_template` does not match the rendered
  prefix.
- The run raises if a column the template names (`{answer}`, `{solution}`) is unset or missing and `sdpg_beta_base > 0`, so it never distills toward a teacher that is told the answer is nothing.
- A collator that builds no `teacher_*` branch while `sdpg_beta_base != 0`, or a trainer built with `reference_kl_coef > 0` and no `reference_model`, raises at construction instead of dropping the term from the loss.
