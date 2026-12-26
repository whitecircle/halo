# Offline GRPO

Offline GRPO trains on pre-collected, off-policy data, with multiple completions per prompt and a pre-computed reward for each. The trainer is `OfflineGRPOTrainer`, the script is `scripts/training/grpo/offline.py` and the config is `OfflineGRPOConfig` ([field reference](../../reference/configuration-reference.md#offlinegrpoconfig)).

- **Models:** Only decoder-only models are supported, so an encoder-decoder model is refused at construction. Image groups need a multimodal checkpoint ([Images](#images)).
- **Parallelism:** EP, TP, EP+TP, EP+ETP, pure ETP (`ep_size=1`), CP, EP+CP, PP, PP+EP and PP+ETP.
- **CP:** Only full fine-tuning is supported. PEFT and native expert LoRA are rejected under CP, even
  with `kl_beta: 0`.
- **PP:** Only full fine-tuning is supported, with both `max_prompt_length` and `max_completion_length` set, and rows pad to the sum of the two caps. `use_chunked_grpo_logprobs`, `compute_metrics` and PEFT are refused ([Trainer support](../../parallelism/pipeline-parallelism.md#trainer-support)).

![Offline GRPO pipeline: per-group advantages at tokenization, then a floored per-token loss with optional k3 KL, normalized by loss_type](../../assets/diagrams/offline_grpo_pipeline.png)

## Dataset

The dataset has three conversational columns. A group is one row, so every completion of a prompt goes in the same row, and two rows with the same prompt stay two groups.

| Column | Type | Contents |
|---|---|---|
| `prompt` | `list[dict]` | Message list (`{"role", "content"}`) |
| `completions` | `list[list[dict]]` | One message list per completion (typically 4–16) |
| `rewards` | `list[float]` | One reward per completion |

```jsonl
{"prompt": [{"role": "user", "content": "What is 2+2?"}], "completions": [[{"role": "assistant", "content": "4"}], [{"role": "assistant", "content": "5"}]], "rewards": [1.0, -0.5]}
```

- Whatever method you use, a group with a single completion, or one whose rewards are exactly tied, has advantage 0. The same is true of any group with IQR 0 under `robust`, such as one success among seven failures.
- If the lengths of `completions` and `rewards` do not match, a prompt tokenizes to nothing or a reward is non-finite, the run raises and names the row or group.
- Strict templates such as Qwen3.5's work, because the script renders `prompt + completion` and then strips the prompt.
- A `tools_field` column is passed as `tools=`, and a `reasoning_effort_field` column as `reasoning_effort=`.
- Every split, including the one you pass to `evaluate()`, must be a map-style `datasets.Dataset`, because the sampler cuts rows by group. Anything else raises.

`scripts/inference/reward_model/rejection_sample.py` produces this shape with `--output_format offline_grpo`. `scripts/before_training/score_offline_grpo.py` fills in `rewards` for rows that have only `prompt` and `completions`, with any reward terms, including a `whitecircle` one ([Offline GRPO](rewards/whitecircle.md#offline-grpo)).

### Images

If the checkpoint is multimodal and the dataset has image data, the run is an image run, which is decided the same way as for SMPO. In that case the images are image parts in `prompt`, or they are in the `images` or `image` column (or the one `images_field` names), and the entries of the column fill in the `{"type": "image"}` parts of the prompt in order.

- Images go in the prompt, which is shared by all the completions in a group. A completion with an image part raises an error.
- The map expands the prompt of each group once through the processor and stores the expanded ids. `max_prompt_length` is applied to this expanded prompt, so it counts the image tokens. If a group exceeds it, it is dropped, not truncated, because truncating it would split the image placeholders. You can lower the number of image tokens by lowering `max_pixels`. The log shows how many groups were kept, and if a split ends up with no groups, an error is raised on every rank. The image processor's settings are used as a key for the map's cache, so changing `max_pixels` or `min_pixels` causes the split to be mapped again.
- The map stores each image the same way as the SFT map (see [Dataset Formats → SFT-VLM](../../data/dataset-formats.md#sft-vlm)). If the row provides a source file, that is what is stored. Otherwise, a lossless copy of the pixels is stored. This way, the collator, the forward and the reference all read the same pixels.
- The collator runs the processor again alongside the pixels and raises an error if the ids are different from the ones that were stored. It also pads the per-token types (`mm_token_type_ids` and `token_type_ids`) over the completion. Gemma 4's vision block and Qwen3-VL's positions read them that way.
- Both log-prob paths accept images. The [per-row scorer](#row-positions) cannot split a batch's `pixel_values`, which are row-major. An image run is therefore refused before the model load if its chunked path would forward a batch of two or more rows one row at a time (FA4, or a row-position family). Either set both batch sizes to 1 and raise `gradient_accumulation_steps`, or turn off `use_chunked_grpo_logprobs` where the family allows it.
- `freeze_vision_tower` and adapters on the tower work the same way as in [SFT](../sft.md#vision-language-models). As in SFT, a text-only batch is refused where FSDP2's reduces cannot pair.
- Set `generate_eval_examples: false`. The generation prompts are text-only, so the default `true` is refused.
- CP, PP, the template columns (`tools_field`, `reasoning_effort_field`) and a preprocessed `pixel_values` column, which the map would skip, are all refused in an image run. Under `use_chunked_grpo_logprobs`, so is a backbone whose forward does not accept `pixel_values`. Image runs also refuse a prefix LM (PaliGemma), whose `token_type_ids` of 0 mark the bidirectional prefix. The collator fills the completion with 0, so each completion token would see its own target.
- The run-start [reference](#reference-model) also uses a hash of the images as part of each row's key, so two groups with the same tokens but different images never share a score.
- When a micro-batch contains repeated image lists, each distinct list is only encoded once. The rows in a group share a hash of their images, and for such a batch the collator processes each distinct list once more. The forward then encodes those and indexes the features into slot order as `mm_encoder_outputs`. The batch's own `pixel_values` and grids are kept for the positions. The run-start reference sweep encodes the same way.
- With the repeats only encoded once, the fp32 loss and gradients are the same as if each row were encoded separately, up to the order in which a trained tower sums the gradient terms of its slots. In bf16, however, the kernels used in the tower round the smaller batch differently, which changes a row's mean log-prob by about 1e-3 on Qwen3-VL-2B.
- In the first forward of a batch that repeats an image, the model encodes every row and checks that the family's features have one entry per image. A batch with lists of one image each gives no signal, because one entry per image and one entry per row (Idefics3) look the same and index the same there. The first batch that repeats a longer list then checks again. A batch with as many rows as images cannot tell them apart either, because a text-only row has an empty entry, so the check waits for a later batch. The check also waits if every image encodes to one token, because one entry per image and one entry per token (Inkling) look the same there. If a family's features hold a different layout, the forward keeps encoding every row, and the log says so once. Every forward also encodes every row while dropout runs in the image path.
- The row shuffle rarely puts two rows from the same group in a micro-batch. If you set `group_contiguous_batches: true`, the groups are shuffled instead, so a step of 16 rows from groups of 8 contains 2 or 3 groups, not up to 16.
- When a reference is scored live with the adapters off, it reuses the image features from the policy pass (`mm_encoder_outputs`) and skips the image encoder. An adapter run therefore does half as many forwards of the image encoder. The reference encodes the images again if the two encodes would differ or the family cannot take the features, and the log at construction names the cause:
  - an adapter or `modules_to_save` on the input embeddings, which Apertus 1.5 uses to embed its images, or anywhere outside the language model and the head (a tower, a projector, Idefics' connector)
  - a multimodal model that names no language model other than itself (Chameleon)
  - a family whose forward does not accept `mm_encoder_outputs`, which also means every row's images are encoded
- If the family's forward does not return `image_outputs`, as is the case for Emu3 and Granite 4 Vision, the reference encodes the images again from its first image forward, which logs it. It also re-encodes the images on any training pass where dropout is active outside the language model, whether that comes from a dropout layer or a float rate.

## Configuration

```yaml
model_name_or_path: Qwen/Qwen3.6-35B-A3B
dataset:
  - path/to/gsm8k_<model>_offline_grpo.jsonl
advantage_method: quantile_norm
loss_type: dapo
kl_beta: 0.0
initial_min_log_prob: -0.5
max_prompt_length: 512
max_completion_length: 6144
expert_parallel_size: 8
learning_rate: 5.0e-06
```

The per-token loss is `-(π·A)` with the default `policy_gradient_formulation: prob_weighted`, and `-(log π·A)` with `reinforce`. `min_log_prob` is a value below 0 that floors the log-probs of rows with a negative advantage, and only those. If you set `initial_min_log_prob`, the floor starts at that value and ramps linearly. Setting it without a floor to ramp toward is refused. `kl_beta` is the coefficient of the k3 KL, which is Schulman's KL estimator ([Reference model](#reference-model)). See [OfflineGRPOConfig](../../reference/configuration-reference.md#offlinegrpoconfig) for the types and defaults.

- The shipped recipes use `learning_rate: 5.0e-06`, the top of the SFT full-FT learning rate range. It helps to use a wider batch ([sizing](../sft.md#learning-rate-and-global-batch-size)).
- Both of the length settings truncate. An image run is the one exception. It drops the group if the prompt is too long for `max_prompt_length` ([Images](#images)). The tokenizer's window is only pinned when both are bounded. A completion that is cut off at its cap does not get an EOS added, so the model is never taught to stop at that point.

### Advantages

Rewards map to advantages per group at preprocessing, then clip to `[-10, 10]`.

| `advantage_method` | Formula | Best for |
|---|---|---|
| `quantile_norm` (default) | inverse normal CDF of ranks | ordinal or outlier-heavy rewards |
| `z_norm` | `(r - mean) / (std + ε)` | normal reward distributions |
| `minmax` | `2(r - min)/(max - min) - 1` | bounded `[-1, +1]` advantages |
| `quantile_uniform` | uniform from ranks | most outlier-tolerant |
| `robust` | `(r - median) / IQR` | extreme outliers |

- `best_completion_emphasis` takes `0.0` (off), a float above `1.0` (`2.0` = 2× weight) or `"auto"` (`3.0 + 2.0·std/(1.0 + std)`); any other value raises.
- `drop_degenerate_groups: true` raises if it empties the dataset. Near-ties are kept at full scale under the rank methods.

### Loss types

The weight that each row carries is `w = 1/group_size`. The loss is divided by a single denominator that covers all the rows in the optimizer step: all micro-batches from gradient accumulation, on all data-parallel ranks, including a shorter last window. That way the weight of a row does not depend on how `per_device_train_batch_size`, `gradient_accumulation_steps` and the data-parallel ranks split up the rows of the step.

In the table, `T` is the number of supervised tokens in a row. The sums run over all the rows in the optimizer step.

| `loss_type` | Row weight in the step | Use |
|---|---|---|
| `dapo` (default) | `w·T / Σ w·T`: every token of the step at its row's `w` | the token-level form, TRL's `dapo` without importance ratios |
| `grpo` | `w / Σ w`, over the row's mean token loss | completions of very different lengths, each counting alike |
| `dr_grpo` | `w·T / (Σ w × max_completion_length)` | no length bias from the denominator; a `null` cap raises at init |

- Groups are only approximately equally weighted. The sampler deals a group's rows across steps, and each step divides by the weights of its own rows, so a group's weight depends on how many of its rows end up in the same step. With group sizes of 4 to 16, a simulation put the largest groups about 27% above the smallest at 8 rows per step, and about 3% above at 64.
- `loss_type: bnpo` raises when the config is built, from a YAML, a CLI flag or Python, and names the two forms to choose from: `dapo`, the step-wide token mean, and `grpo`, every completion alike whatever its length.
- A step that contains no supervised tokens has a zero `dapo` numerator and divides by 1. A weighted token count below 1 is a valid denominator.
- Evaluation keeps per-batch normalization: each evaluation batch divides by its own rows, so `eval_loss` depends on `per_device_eval_batch_size` and is not the same estimator as the train loss.

### Row positions

DeepSeek-V4 and the towers that scale queries by position (Mistral 4, Ministral 3 and Devstral Small 2) use a token's row index in attention. For DeepSeek-V4, the compressors cut KV windows at fixed indices. For the other towers, the llama-4 query scale steps at a position. A left-padded row would be scored as if it were some other row, so these models always use the chunked scorer, which forwards each row individually, trimmed to its real tokens.

`attention_reads_row_positions` decides whether a model is one of these. It reads the family spec's flag, or a nonzero `llama_4_scaling_beta` in the tower's `rope_parameters`.

At `per_device_train_batch_size` greater than 1, the chunked scorer means one forward per row before each backward. The PP stages forward the collated batch whole, so DeepSeek-V4 is refused under PP above one row per batch.

### Chunked log-probs

The default path materializes `[B, T_completion, vocab]` logits, which is the memory peak on wide vocabularies with long completions (and happens twice per micro-batch when the reference is scored live). Set `use_chunked_grpo_logprobs: true` to instead compute the same log-probs from `last_hidden_state` using a vocab-chunked softmax.

The chunked path is always used with CP, and also with the [row-position families](#row-positions). See [Chunked log-probs](../async-grpo/performance.md#chunked-log-probs) for its limits.

### MoE balancing

`moe_balancing: aux_loss` warns and does nothing, because a policy-gradient loss does not add a router aux term. When `output_router_logits` is on and `router_aux_loss_coef` is positive, it raises at construction instead. `bias_update` works for a family that exports its bias (see [Callbacks](../callbacks.md#balancingbiascallback)). The recipes set `none`.

### Reference model

Whenever `kl_beta > 0`, the loss also includes a k3 KL to a reference policy. The log-ratio is
capped at 5 nats.

| Policy | Reference scoring |
|---|---|
| Full fine-tuning | One sweep of the run-start policy over the train and evaluation splits before the first update; no second resident model. Same lifecycle under CP |
| Full fine-tuning with a frozen `ref_model` (outside CP) | That model is swept once and released |
| PEFT (outside CP) | Live at every step with the adapters disabled; no sweep, no sidecar |
| Native expert-only LoRA | Live at every step against a required frozen base `ref_model`, which the script loads from `model_name_or_path` (never the resume checkpoint) with the policy's revision, attention and sinks settings |

If you pass a reference, it is moved to the policy's device and frozen in eval mode. In a run without KL, a
`ref_model` that is not used is rejected.

#### The sweep

- It only works with finite unsharded `datasets.Dataset` splits. The script refuses a pre-sharded dataset, or one that already has a `ref_per_token_logps` column, before loading the model, and the trainer refuses the same at construction. These restrictions do not apply with KL disabled or when using PEFT or expert LoRA, in which case unused reference columns are dropped.
- It completes before step 1 and does not rerun on resume.
- Global rank 0 writes the scores to shared storage, and each node's local rank 0 writes them to node-local storage. Every rank then memory-maps the merged file. If any rank fails to write, merge or map the file, it raises on every rank.
- DPO and KTO share this persistence and resume lifecycle ([Checkpoints](../../reference/checkpoints.md#what-gets-saved)).

#### Resume

Every checkpoint also saves the raw completion-token scores in a sidecar file called `reference_logps.pt`. When you resume, Halo restores these as the original anchor, and applies the `min_log_prob` clamp live.

- The resume must match the original run's token digests, row counts, reference settings and scoring precision (fp32 on the chunked and CP paths, the compute dtype on the full-logits path). A bf16 or fp16 resume off CP that also toggles `use_chunked_grpo_logprobs` is refused, with instructions on how to regenerate.
- Non-finite scores or rank-divergent reference values raise.
- From Python, pass the resolved `resume_checkpoint` at trainer construction and the same path to `train()`.

A KL checkpoint without its sidecar cannot be resumed, because rescoring would anchor to the trained weights. The refusal gives the recovery flags, and there are two ways to recover:

- copy `reference_logps.pt` from a complete checkpoint, or
- run one step of the same tokenized splits and configuration from the exact original model and revision into a scratch output, and copy its `checkpoint-1/reference_logps.pt` over (to each node, with node-local storage). Supplied scores and pre-sharded KL datasets are refused here too.

#### Scratch cache

The mapped files live under `_reference_cache/<launch>/` in `output_dir` for the whole run (a resume maps a hard link or copy of the sidecar). Hub uploads, export copies and the fresh-output-dir check skip it.

- Each new cache only removes the scratch of the other launches whose `_reference_cache/<launch>.lock` it can take, so it removes the scratch of a finished run and leaves a running job's alone. On a mount without locks it removes nothing.
- Host-local locks (NFS `nolock`, Lustre `localflock`, most FUSE mounts) cannot see a job on another host, so give that job its own `output_dir`.

#### Evaluating new rows

`evaluate(new_tokenized_dataset)` reuses the scores it already has from the original policy for token-identical rows, and keeps the scores of new rows for the run. Unseen rows can only be scored with the exact original frozen policy:

- If you are not using CP, pass the run-start weights as `original_reference_model`, fully frozen and in eval mode.
- If you are using CP, declare the evaluation splits before training.

## Launch

```bash
torchrun --nproc_per_node=8 scripts/training/grpo/offline.py \
    examples/grpo/offline/qwen3_5/offline-grpo-qwen3.6-35b-a3b-gsm8k.yaml --expert_parallel_size=8
```

You can also use `halo launch grpo/offline <config> --nproc 8` to build the same line. If you are running from Python, load the model through `load_distributed_model` and pass the same `ParallelismConfig` to the trainer.

## Testing a setup

Run `max_steps: 10` with `save_strategy: "no"` on a slice of the data first. A bad `loss_type`, `advantage_method` or `policy_gradient_formulation` fails when the config is parsed.

The CPU tests are `pytest tests/cpu/grpo -m cpu`. The GPU tests are under `tests/gpu/`:

- `trainers/grpo/test_offline_grpo*.py` and `trainers/lora/test_lora_offline_grpo*.py`
- `parallelism/{cp,combined}/test_*cp_grpo_scoring.py`, which compares CP1 with CP2 and CP4
- `parallelism/pp/test_pp_offline_grpo*.py` for pipeline parallelism, and `parallelism/pp/test_pp_trainer_checkpoints.py --trainer offline_grpo` or `offline_grpo_kl` for its save, exact resume and export

## What to watch

Per-sample diagnostics are split by advantage sign and logged once per log step:

- `{positive,negative}/{logps,pg_objective,kl,ref_logps}_{mean,std,min,max,range}`, plus the pre-clamp `negative/*_unclamped_*`. `kl` and `ref_logps` exist only at `kl_beta > 0`.
- `min_log_prob_restriction` is the live clamp floor.
- Evaluation prefixes every key with `eval_`.

Read `positive/logps_mean` (stable or rising), `negative/logps_mean` (falling) and `positive/pg_objective_mean`.

| Symptom | Cause | Fix |
|---|---|---|
| Loss NaN or exploding | Low-probability tokens on negative-advantage rows | Raise `min_log_prob` toward 0, or lower `max_grad_norm` below its `1.0` default |
| `positive/pg_objective_mean` falls through training | Distribution shift from the offline data | Add `kl_beta: 0.05`, lower the learning rate |
| `Batch-count equalization left 0 full batches` | The split is too small for this world size | Lower `per_device_train_batch_size`, shrink the world |
| OOM | Full-vocab logits over long completions | `use_chunked_grpo_logprobs: true`, lower the batch or `max_completion_length`, or raise EP size |

## Related pages

[Online GRPO (RLVR)](online.md) · [Async GRPO with Environments](../async-grpo/README.md) · [Pipeline Parallelism](../../parallelism/pipeline-parallelism.md) · [Trainer Architecture](../../reference/trainer-architecture.md)
