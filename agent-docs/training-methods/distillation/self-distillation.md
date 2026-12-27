# Self-Distillation

One model is used for both roles. The student sees the prompt, and the teacher sees the same prompt plus a hint that reveals the gold answer. Training distills the student toward the teacher on the shared response tokens, in addition to the SFT objective.

Use this when you have no stronger teacher but your dataset has gold answers. If you have a separate teacher, use [teacher distillation](teacher-distillation.md). If you have a verifier and a rollout budget, use [online SDPG](online-sdpg.md).

The trainer is `DistributedSelfDistillationTrainer`, which extends `DistributedSFTTrainer`. The script is `scripts/training/distillation/self_distill.py`, for text and VLM runs. EP, TP and ETP are supported, but CP and PP are rejected, because the teacher forward runs a second, longer sequence through the whole model ([matrix](../../reference/trainer-architecture.md#trainer-compatibility)).

The full loss is `L_sft + beta(k)·L_OPD + alpha·L_ref`. The teacher forward runs on the same model that is being trained, in `eval()` mode and under `torch.no_grad()`, so no second model is held.

## Configuration

The config class is TRL's `SFTConfig`, whose `max_length` defaults to `1024`. Set it explicitly.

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

The hint (`sdpg_hint_template`) is appended to the last user turn, for the teacher forward only. You can use `{answer}` and `{solution}` slots in the template, which are filled in with the values in the `sdpg_answer_field` and `privileged_solution_field` columns. If a row has a blank value for one of the named slots, it does not get a hint, and you get a prep-time warning that tells you how many such rows there are.

The OPD coefficient is given by the formula `beta(k) = base · min(1, k/T_warm) · min(1, (T−k)/T_decay)`. All OPD losses are scaled by `T²` at `sdpg_temperature`. If you're using `jensen_shannon`, then the JSD is evaluated at `sdpg_jsd_beta` ([Generalized JSD](teacher-distillation.md#generalized-jsd)).

If you set `sdpg_beta_base: 0`, then the teacher branch is not built, and the teacher forward is skipped.

`opd_exclude_eos` excludes the EOS/stop tokens from the OPD loss. It does not exclude them from the SFT loss.

If you are training a softcapped student (Gemma 2) on Blackwell, and you don't specify `attn_implementation`, you get FA2 if there is a training or evaluation batch with more than one row. That is because the padded batches are passed to FA4's varlen kernels, and softcapped attention is kept off those. If you pin `flash_attention_4` and the load keeps it for these batches, the run raises before any weights are loaded ([Flash Attention](../../optimization/flash-attention.md#model-specific-handling)). This applies to Gemma 2 27B, because the resolver changes a head_dim-256 pin to FA2.

The `reference_kl_coef` setting adds a KL anchor to the reference model at `reference_model_name_or_path`, or to the student's initial weights if you do not specify that path. The reference model is loaded with the same attention request as the student and with the run's added special tokens, the same as a preference reference. A separate repo is loaded at its own main, never at the policy's `model_revision`.

If you specify `reference_tokenizer_subfolder`, the reference tokenizer is read from that subfolder, which a Qwen4 release requires. If the reference tokenizer maps any token to a different id than the policy repo's tokenizer, the run is refused before the reference's weights are loaded.

The reference resolves the attention request against its own config, so a pinned `flash_attention_4` that it keeps on padded rows for softcapped attention also raises before any weight loads. A Gemma 2 27B reference does this even when the student is a Gemma 2 9B, whose own load moves the pin to FA2. An image run refuses a separate Qwen4 reference ([Qwen4](../../models/qwen4_exp.md#frozen-references-and-teachers)).

Under EP, ETP or TP, Halo warns that the reference is held whole and dense on every rank, experts included, so budget for this memory. The log-probs from the reference match those from the policy, up to kernel numerics.

With `confidence_field`, you can weight each row by `conf**confidence_power`, divided by its mean over the train split, so it works at any batch size. `confidence_weight_opd` applies this to OPD as well as SFT. The types, defaults and bounds are in [SelfDistillScriptArguments](../../reference/configuration-reference.md#selfdistillscriptarguments).

Halo raises an error for the following configurations:

- `sdpg_beta_base: 0` with any non-default `sdpg_*` knob, or with `sdpg_answer_field`, `privileged_solution_field`, `confidence_weight_opd` or `opd_exclude_eos`. You can still set `sdpg_temperature` when `reference_kl_coef > 0`, since the anchor uses that.
- `reference_kl_coef <= 0` with a non-default `reference_model_name_or_path` or `reference_kl_loss`.
- A non-default `confidence_power` or `confidence_weight_opd` without a `confidence_field`.
- A `confidence_field` with a presharded dataset, because in that case each rank would divide by the mean of its own shard.

You must keep `train_on_completions_only` on when you have `sdpg_beta_base > 0`. If you don't, the supervised tokens of the student no longer line up with those of the teacher. OPD pairs the k-th supervised token of the student with the k-th supervised token of the teacher. Therefore, if you supervise the prompt, the hint shifts every pair after it onto a different token.

`assistant_message_template` has no default. If you have `train_on_completions_only` on, you must set it. If you don't, the collator raises when it is constructed.

Both collators also do a chat template probe, like `select_data_collator` does (`reject_untrainable_completions`), and refuse a marker that the template never renders, or that matches the probed conversations although none of its spans would train a token under the self-distillation span policy and the run's terminators ([Collators → Constraints](../../data/collators.md#constraints)). Only the per-row warning catches a marker whose text renders but whose tokens never match.

The text path encodes each row's student and hinted teacher branches once at prep time. `encode_self_distill_row` renders, tokenizes and labels them (it is cached under the collator's render knobs and the encoder's source), and the collator only pads them. The VLM collator tokenizes at collation time.

Neither branch is ever truncated, because the teacher branch is longer by the hint, and right-truncating it would cut response tokens that the student keeps. On the text path, a row over `max_length` raises, with the branch named, and a row also raises if its two branches do not supervise the same token sequence. Both checks run when the row is encoded at prep, so every rank raises together, instead of one rank raising and hanging its peers. Leave headroom for the hint when you set `max_length`.

The script refuses any inherited SFT knob that cannot reach these collators: `packing`, `padding_free`, `eval_packing`, `completion_only_loss`, `assistant_only_loss`, `dataset_text_field`, `dataset_kwargs` and `chat_template_path`, which is applied after the rows are rendered. It also refuses a `loss_type` other than `nll` or `chunked_nll`, because the trainer computes its own cross-entropy. The SFT script's `train_on_last_assistant_only`, `tree_*`, `allow_cross_document_linear_attention`, `generate_eval_examples` and `num_eval_examples` are not keys of this script.

## Launch

```bash
torchrun --nproc_per_node=8 scripts/training/distillation/self_distill.py \
    examples/distillation/qwen3_5/self-distill-qwen3.5-9b.yaml
```

You can also use `halo launch self-distill <config> --nproc 8` to get the same line. That model is dense, so it runs plain FSDP2 data parallel. The MoE recipes (`gptoss`, `gemma4`) set `expert_parallel_size: 8` themselves.

## Vision-language

The data path is decided by the run, so a multimodal student that is trained on text-only rows takes the text path. For an image run, the raw conversations are mapped into `history`/`images` with the shared `prepare_vlm_dataset`, which keeps the privileged columns. The batch is then collated with `SelfDistillVLMDataCollator`.

At prep time, a VLM run drops any row whose hinted teacher text alone is longer than `max_length`, and its audit refuses a misaligned row there, on every rank at once. Neither check counts image tokens, so a branch that they push over still raises at collation time. Leave some headroom below `max_length` for the hint.

Because the hint is text-only, the image grid is unchanged and the teacher forward shares the student's image features. For `lfm2_vl`, the image features are cached and replayed while the OPD term is on, with or without adapters, and this skips a vision-tower re-encode. The teacher pass runs in eval mode, so a dropout in the tower or projector forces the re-encode. That includes the `lora_dropout` of an adapter there and the vision config's `attention_dropout`. Rank 0 logs whether the replay is on, and the reason if it isn't.

## Chunked loss

`use_chunked_distillation_loss: true` computes every term without a `[tokens, vocab]` logits plane, by the mechanism of [teacher distillation's chunked loss](teacher-distillation.md#chunked-loss): the same LoRA delta on `lm_head`, head transform, refusals and TP handling. These parts differ:

- One forward call of the student runs its backbone, then the privileged teacher pass through the same backbone, in eval mode and with no gradient. The student pass comes first, so the [image-feature reuse](#vision-language) still works: the teacher pass replays the features the student pass cached. One read of the output embedding projects both, the teacher's rows with the adapter dropout off.
- As with the full-logits path, the k-th supervised position in the student branch is paired with the k-th in the teacher branch, and a row whose branches supervise different counts raises the same error. `opd_exclude_eos` masks EOS and stop positions out of the OPD mean, but not out of the cross-entropy's.
- The reference runs no-grad before that call and is projected at the student's positions, at the width it is
  compared at.
- Each term is averaged over the tokens of each sample. SFT keeps its confidence weight, and so does OPD when `confidence_weight_opd` is set. The reference term has no confidence weight.

Without the flag, construction checks the memory free on the device once the reference is placed, and warns if `rows × max_length × vocab` exceeds half of it. The student's logits count as one plane in the run's precision and their gradient counts as one more. The teacher's logits add one if `sdpg_beta_base > 0`, and the reference's add one if `reference_kl_coef > 0`.

`max_length` bounds the teacher branch too, because no branch is truncated.

## Testing a setup

```bash
torchrun --nproc_per_node=2 scripts/training/distillation/self_distill.py <config> \
    --max_steps=5 --save_strategy=no --report_to=none
```

To run the covering CPU tests, use `pytest tests/cpu/trainers tests/cpu/data/test_self_distill_collator.py -m cpu`. The GPU scripts are `tests/gpu/trainers/other/test_self_distillation_text.py`, `test_self_distillation_vlm.py` and `tests/gpu/trainers/lora/test_lora_self_distill.py`. Each of them is also run with `--chunked` for the chunked loss, and in that mode the last one also checks that the loss on the first step equals the full-logits loss of the same batch.

## What to watch

| Signal | Reading |
|---|---|
| `sft_loss` | The hard-label term; the run's base objective |
| `opd_loss` | Student-to-teacher divergence; falls as the hint stops changing the distribution |
| `opd_beta` | The schedule's current coefficient; check it is not pinned at 0 |
| `reference_kl` | Logged only with `reference_kl_coef > 0`; drift from the anchor |

Failure signatures:

- An over-length error tells you whether the student or the teacher branch is the problem. Raise `max_length`, because the hint needs headroom.
- A run raises if a row's student and teacher branches supervise different token sequences. Then either the labels reach into the prompt, or the chat template renders an assistant turn differently once the hint is in the user turn.
- If every row is masked and the loss is flat, `assistant_message_template` does not match the prefix that is rendered.
- If the template names a column (`{answer}`, `{solution}`) that is unset or missing and `sdpg_beta_base > 0`, the run raises, so it never distills toward a teacher that is told the answer is nothing.
- A collator that does not build a `teacher_*` branch raises at construction if `sdpg_beta_base != 0`, and so does a trainer built with `reference_kl_coef > 0` and no `reference_model`, instead of dropping the term from the loss.
