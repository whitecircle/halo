# Self-Distillation

One model plays both roles: the student sees the prompt, the teacher sees the same prompt plus a hint revealing the gold answer. Training distills the student toward the teacher on the shared response tokens, on top of an SFT objective.

Use it when no stronger teacher exists but the dataset carries gold answers. With a separate teacher use [teacher distillation](teacher-distillation.md); with a verifier and a rollout budget use [online SDPG](online-sdpg.md).

Trainer `DistributedSelfDistillationTrainer` (extends `DistributedSFTTrainer`), script `scripts/training/distillation/self_distill.py` (text or VLM). EP, TP and ETP apply. CP and PP are rejected because the teacher forward runs a second, longer sequence through the whole model ([matrix](../../reference/trainer-architecture.md#trainer-compatibility)).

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

The hint (`sdpg_hint_template`) is appended to the last user turn for the teacher forward only. Its `{answer}` and `{solution}` slots are filled from the `sdpg_answer_field` and `privileged_solution_field` columns, and a row with a blank named slot gets no hint (counted in a prep-time warning). The OPD coefficient follows `beta(k) = base · min(1, k/T_warm) · min(1, (T−k)/T_decay)`. Every OPD loss scales by `T²` at `sdpg_temperature`, and `jensen_shannon` runs at `sdpg_jsd_beta` ([Generalized JSD](teacher-distillation.md#generalized-jsd)). `sdpg_beta_base: 0` builds no teacher branch and skips the teacher forward. `opd_exclude_eos` keeps EOS/stop tokens out of OPD but not out of SFT.

With `attn_implementation` unset, a softcapped student (Gemma 2) at more than one row per batch, in training or evaluation, takes FA2 on Blackwell. Its padded batches reach FA4's varlen kernels, which a softcap stays off. A pinned `flash_attention_4` that the load keeps there (Gemma 2 27B, since the resolver moves a head_dim-256 pin to FA2) is refused before any weight loads ([Flash Attention](../../optimization/flash-attention.md#model-specific-handling)).

`reference_kl_coef` adds a KL anchor to `reference_model_name_or_path` (the student's init weights when unset). The reference loads on the student's attention request like a preference reference, the run's added special tokens included. A separate repo loads at its own main, never at the policy's `model_revision`, and a tokenizer (read from `reference_tokenizer_subfolder` where set, as a Qwen4 release needs) that maps any token to another id than the policy repo's is refused before its weights load. It resolves the request against its own config, so a pinned `flash_attention_4` it keeps on padded rows for a softcapped attention (a Gemma 2 27B reference beside a Gemma 2 9B student, whose own load moves the pin to FA2) is refused before any weight loads too. An image run refuses a separate Qwen4 reference ([Qwen4](../../models/qwen4_exp.md#frozen-references-and-teachers)). Under EP, ETP or TP the reference is a whole dense replica on every rank, experts included, and a warning says so. Its log-probs match the policy's up to kernel numerics; budget for its memory.

`confidence_field` weights each row by `conf**confidence_power`, divided by its mean over the train split so it weights rows at any batch size; `confidence_weight_opd` applies it to OPD as well as SFT. Types, defaults and bounds: [SelfDistillScriptArguments](../../reference/configuration-reference.md#selfdistillscriptarguments).

These combinations raise:

- With `sdpg_beta_base: 0`, a non-default `sdpg_*` knob, `sdpg_answer_field`, `privileged_solution_field`, `confidence_weight_opd` or `opd_exclude_eos` raises. `sdpg_temperature` stays legal beside `reference_kl_coef > 0`, whose anchor reads it.
- With `reference_kl_coef <= 0`, a non-default `reference_model_name_or_path` or `reference_kl_loss` raises.
- Without a `confidence_field`, a non-default `confidence_power` or `confidence_weight_opd` raises.
- A `confidence_field` over a presharded dataset raises, because each rank would divide by its own shard's mean.

OPD pairs the k-th supervised token of the student branch with the k-th of the teacher's, so `train_on_completions_only` must stay on while `sdpg_beta_base > 0`: with the prompt supervised, the hint shifts every pair after it onto a different token. `assistant_message_template` has no default and is required whenever `train_on_completions_only` is on, and the collator refuses the pair without it at construction. Both collators also probe the chat template as `select_data_collator` does (`reject_untrainable_completions`), under the self-distillation span policy and the run's terminators. They refuse a marker the template never renders, and a marker that matches the probed conversations while none of its spans would train a token ([Collators → Constraints](../../data/collators.md#constraints)). Only the per-row warning catches a marker whose text renders but whose tokens never match.

Neither branch is ever truncated. The teacher branch is longer by the hint, so right-truncation would cut response tokens the student keeps. On the text path a row over `max_length` raises and names the branch, and so does a row whose two branches do not supervise the same token sequence. Both checks run when the row is encoded at prep, so those raises are world-uniform instead of hanging the peers of one rank. Size `max_length` with headroom for the hint.

On the text path each row's student and hinted teacher branches are rendered, tokenized and labeled once at prep (`encode_self_distill_row`, cached under the collator's render knobs and the encoder's source), and collation only pads them. The VLM collator tokenizes at collation time. The script refuses each inherited SFT knob that cannot reach these collators: `packing`, `padding_free`, `eval_packing`, `completion_only_loss`, `assistant_only_loss`, `dataset_text_field`, `dataset_kwargs`, `chat_template_path` (applied after the rows are rendered), and a `loss_type` other than `nll` / `chunked_nll`, since the trainer computes its own cross-entropy. The SFT script's `train_on_last_assistant_only`, `tree_*`, `allow_cross_document_linear_attention`, `generate_eval_examples` and `num_eval_examples` are no keys here.

## Launch

```bash
torchrun --nproc_per_node=8 scripts/training/distillation/self_distill.py \
    examples/distillation/qwen3_5/self-distill-qwen3.5-9b.yaml
```

`halo launch self-distill <config> --nproc 8` builds the same line. That model is dense, so it runs plain FSDP2 data parallel; the MoE recipes (`gptoss`, `gemma4`) pin `expert_parallel_size: 8` themselves.

## Vision-language

The data path follows the run, so a multimodal student trained on text-only rows takes the text path. An image run maps raw conversations into `history`/`images` through the shared `prepare_vlm_dataset`, keeping the privileged columns, and collates with `SelfDistillVLMDataCollator`.

A VLM run drops at prep the rows whose hinted teacher text alone is over `max_length`, and its audit refuses a misaligned row there, world-uniform. Image tokens, which neither check counts, still raise at collation when they push a branch over. Keep `max_length` headroom for the hint.

The hint is text-only and does not change the image grid, so the teacher forward shares the student's image features. For `lfm2_vl` they are cached and replayed to skip a vision-tower re-encode while the OPD term is on, with adapters or without. A dropout in the tower or projector keeps the re-encode, since the teacher pass runs in eval mode: an adapter's `lora_dropout` there counts, and so does the vision config's `attention_dropout`. Rank 0 logs whether the replay is on, and the reason when it is off.

## Chunked loss

`use_chunked_distillation_loss: true` computes every term without a `[tokens, vocab]` logits plane, by the mechanism of [teacher distillation's chunked loss](teacher-distillation.md#chunked-loss): the same LoRA delta on `lm_head`, head transform, refusals and TP handling. What differs here:

- One forward call of the student runs its backbone, then the privileged teacher pass through the same backbone, in eval mode and with no gradient. The student pass comes first, so the [image-feature reuse](#vision-language) still works: the teacher pass replays the features the student pass cached. One read of the output embedding projects both, the teacher's rows with the adapter dropout off.
- The k-th supervised position of the student branch pairs with the k-th of the teacher's, the pairing of the full-logits path; a row whose branches supervise different counts raises the same error. `opd_exclude_eos` masks the EOS and stop positions out of the OPD mean, not the cross-entropy's.
- The reference runs no-grad before that call and is projected at the student's positions at its compared width.
- Each term keeps its per-sample token mean. SFT keeps its confidence weight, and OPD keeps it when `confidence_weight_opd` is set. The reference term takes no confidence weight.

With the flag off, construction weighs `rows × max_length × vocab` against the device memory free once the reference is placed, and warns past half of it. It counts one plane in the run's precision for the student's logits, one for their gradient, one for the teacher's while `sdpg_beta_base > 0` and one for the reference's while `reference_kl_coef > 0`. `max_length` bounds the teacher branch too, as no branch is truncated.

## Testing a setup

```bash
torchrun --nproc_per_node=2 scripts/training/distillation/self_distill.py <config> \
    --max_steps=5 --save_strategy=no --report_to=none
```

Covering tests: `pytest tests/cpu/trainers tests/cpu/data/test_self_distill_collator.py -m cpu`, and the GPU scripts `tests/gpu/trainers/other/test_self_distillation_text.py`, `test_self_distillation_vlm.py` and `tests/gpu/trainers/lora/test_lora_self_distill.py`, each also run with `--chunked` for the chunked loss. Under `--chunked` the last one also checks that the first step's loss equals the full-logits loss of the same batch.

## What to watch

| Signal | Reading |
|---|---|
| `sft_loss` | The hard-label term; the run's backbone |
| `opd_loss` | Student-to-teacher divergence; falls as the hint stops changing the distribution |
| `opd_beta` | The schedule's current coefficient; check it is not pinned at 0 |
| `reference_kl` | Logged only with `reference_kl_coef > 0`; drift from the anchor |

Failure signatures:

- An over-length raise naming the student or teacher branch: raise `max_length`, since the hint needs headroom.
- A raise that a row's student and teacher branches supervise different token sequences means the labels reach into the prompt, or the chat template renders an assistant turn differently once the hint is in the user turn.
- Every row masked and a flat loss mean `assistant_message_template` does not match the rendered prefix.
- A column the template names (`{answer}`, `{solution}`) that is unset or missing while `sdpg_beta_base > 0` makes the run raise, so it never distills toward a teacher told the answer is nothing.
- A collator that builds no `teacher_*` branch while `sdpg_beta_base != 0`, or a trainer built with `reference_kl_coef > 0` and no `reference_model`, raises at construction instead of dropping the term from the loss.
