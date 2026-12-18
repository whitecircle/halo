# Offline GRPO

Offline GRPO trains on pre-collected, off-policy data: several completions per prompt, each with a pre-computed reward. Trainer `OfflineGRPOTrainer`, script `scripts/training/grpo/offline.py`, config `OfflineGRPOConfig` ([field reference](../../reference/configuration-reference.md#offlinegrpoconfig)).

- **Models:** decoder-only. An encoder-decoder model is refused at construction. Image groups train on a multimodal checkpoint ([Images](#images)).
- **Parallelism:** EP, TP, EP+TP, EP+ETP, pure ETP (`ep_size=1`), CP, EP+CP, PP, PP+EP and PP+ETP.
- **CP:** full fine-tuning only. PEFT and native expert LoRA are rejected under CP, even at `kl_beta: 0`.
- **PP:** full fine-tuning with both `max_prompt_length` and `max_completion_length` set; rows pad to the two caps' sum. `use_chunked_grpo_logprobs`, `compute_metrics` and PEFT are refused ([Trainer support](../../parallelism/pipeline-parallelism.md#trainer-support)).

![Offline GRPO pipeline: per-group advantages at tokenization, then a floored per-token loss with optional k3 KL, normalized by loss_type](../../assets/diagrams/offline_grpo_pipeline.png)

## Dataset

Three conversational columns. A group is one **row**: put every completion of a prompt in one row, since two rows with the same prompt stay two groups.

| Column | Type | Contents |
|---|---|---|
| `prompt` | `list[dict]` | Message list (`{"role", "content"}`) |
| `completions` | `list[list[dict]]` | One message list per completion (typically 4–16) |
| `rewards` | `list[float]` | One reward per completion |

```jsonl
{"prompt": [{"role": "user", "content": "What is 2+2?"}], "completions": [[{"role": "assistant", "content": "4"}], [{"role": "assistant", "content": "5"}]], "rewards": [1.0, -0.5]}
```

- A singleton or exactly-tied group gets advantage 0 under every method, and so does any group whose IQR is 0 under `robust` (one success among seven failures).
- A `completions`/`rewards` length mismatch, an empty tokenized prompt, or a non-finite reward raises, naming the row or group.
- Strict templates (Qwen3.5) work: the script renders `prompt + completion` and strips the prompt.
- A `tools_field` column is passed as `tools=`, and a `reasoning_effort_field` column as `reasoning_effort=`.
- Every split, one passed to `evaluate()` included, must be a map-style `datasets.Dataset`: the sampler cuts rows by group, and anything else raises.

`scripts/inference/reward_model/rejection_sample.py` emits this shape with `--output_format offline_grpo`. `scripts/before_training/score_offline_grpo.py` writes the `rewards` of rows that carry only `prompt` and `completions` with any reward terms, a `whitecircle` term included ([Offline GRPO](rewards/whitecircle.md#offline-grpo)).

### Images

A multimodal checkpoint with image data runs as an image run, resolved as for SMPO: image parts inside `prompt`, or an `images` / `image` column (`images_field` names another), whose entries fill the prompt's `{"type": "image"}` parts in order.

- Images belong in the prompt, which every completion of the group shares; an image part in a completion raises.
- The map expands each group's prompt once through the processor and stores the expanded ids, so `max_prompt_length` counts the image tokens. A group over it is dropped, not cut, since a cut would split the placeholders; the log reports the kept count, and a split left empty raises on every rank. A lower `max_pixels` lowers the count. The image processor's settings key the map's cache, so a changed `max_pixels` or `min_pixels` maps the split again.
- The map stores each image as the SFT map does ([Dataset Formats → SFT-VLM](../../data/dataset-formats.md#sft-vlm)): its source file where the row gives one, a lossless copy of the pixels otherwise. The collator, the forward and the reference therefore read the same pixels.
- The collator runs the processor again beside the pixels and raises if the ids differ from the stored ones. The per-token types (`mm_token_type_ids`, `token_type_ids`) are padded over the completion, which is how Gemma 4's vision block and Qwen3-VL's positions read them.
- Both log-prob paths take the pixels. The [per-row scorer](#row-positions) cannot cut a batch's row-major `pixel_values`, so an image run whose chunked path would forward a batch of two or more rows one row at a time (FA4, or a row-position family) is refused before the model load; set both batch sizes to 1 and raise `gradient_accumulation_steps`, or turn `use_chunked_grpo_logprobs` off where the family allows it.
- `freeze_vision_tower`, adapters on the tower, and the refusal of a text-only batch where FSDP2's reduces cannot pair work as in [SFT](../sft.md#vision-language-models).
- Set `generate_eval_examples: false`: the generation prompts are text-only, so the default `true` is refused.
- Refused: CP, PP, a prefix LM (PaliGemma, whose `token_type_ids` of 0 mark the bidirectional prefix: the collator fills the completion with 0, so each completion token would see its own target), the template columns (`tools_field`, `reasoning_effort_field`), a preprocessed `pixel_values` column, which the map would skip, and a backbone whose forward takes no `pixel_values` under `use_chunked_grpo_logprobs`.
- The run-start [reference](#reference-model) keys each row on a hash of its images too, so two groups with the same tokens and other images never share a score.
- A micro-batch encodes each distinct image list once. The collator processes the lists the batch repeats once more (rows of one group share a hash of their images), and the forward encodes those and indexes the features into slot order as `mm_encoder_outputs`, with the batch's own `pixel_values` and grids kept for the positions. The run-start reference sweep encodes the same way. In fp32 the loss and gradients are the per-row encode's, up to the order a trained tower's gradient sums its slots' terms in; in bf16 the tower's kernels round the smaller batch differently, about 1e-3 on a row's mean log-prob on Qwen3-VL-2B. The first forward of a batch that repeats an image encodes every row and checks that the family's features hold one entry per image. Lists of one image each cannot tell that from an entry per row (Idefics3), which index alike there, so the first batch repeating a longer list checks again. A batch with as many rows as images cannot tell them apart either, as a text-only row's entry is empty, so the check waits for a later batch, as it does where every image encodes to one token, whose entry an entry per token (Inkling) holds alike. A family whose features hold another layout keeps encoding every row, which the log says once, and so does every forward while dropout runs in the image path. The row shuffle rarely puts two rows of one group in a micro-batch: `group_contiguous_batches: true` shuffles groups instead, so a step of 16 rows from groups of 8 holds 2 or 3 groups, not up to 16.
- A reference scored live with the adapters off takes the policy pass's image features (`mm_encoder_outputs`) and skips the image encoder, which halves the encoder's forwards on an adapter run. It encodes again where the two encodes would differ or the family cannot take the features, and the log at construction names the cause: an adapter or `modules_to_save` anywhere outside the language model and the head (a tower, a projector, Idefics' connector) or on the input embeddings, which Apertus 1.5 embeds its images with; a multimodal model that names no language model apart from itself (Chameleon); or a family whose forward takes no `mm_encoder_outputs` (which also encodes every row's images). A family whose forward returns no `image_outputs` (Emu3, Granite 4 Vision) encodes again from its first image forward, which logs it. A training pass with dropout active outside the language model, a dropout layer or a float rate, also encodes again.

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

Per token the default `policy_gradient_formulation: prob_weighted` trains `-(π·A)`, and `reinforce` trains `-(log π·A)`. `min_log_prob` floors the log-probs of negative-advantage rows only, below 0, ramped linearly from `initial_min_log_prob` when that is set (refused with no floor to ramp toward). `kl_beta` is the k3 KL coefficient (Schulman's KL estimator, [Reference model](#reference-model)). Types and defaults: [OfflineGRPOConfig](../../reference/configuration-reference.md#offlinegrpoconfig).

- The shipped recipes run `learning_rate: 5.0e-06`, the top of the SFT full-FT band; a wider batch helps ([sizing](../sft.md#learning-rate-and-global-batch-size)).
- Both length knobs truncate, except that an image run drops a group whose prompt is over `max_prompt_length` ([Images](#images)). The tokenizer's window is pinned only when both are bounded. A completion cut at its cap gets no EOS, so it is never taught to stop there.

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

Each row carries the weight `w = 1/group_size`, and the loss divides by one denominator over every row of the optimizer step: all accumulation micro-batches on every data-parallel rank, a shorter last window included. How `per_device_train_batch_size`, `gradient_accumulation_steps` and the data-parallel ranks split the step's rows changes no row's weight. With `T` a row's supervised tokens and the sums over the step's rows:

| `loss_type` | Row weight in the step | Use |
|---|---|---|
| `dapo` (default) | `w·T / Σ w·T`: every token of the step at its row's `w` | the token-level form, TRL's `dapo` without importance ratios |
| `grpo` | `w / Σ w`, over the row's mean token loss | completions of very different lengths, each counting alike |
| `dr_grpo` | `w·T / (Σ w × max_completion_length)` | no length bias from the denominator; a `null` cap raises at init |

- A group counts equally only approximately. The sampler deals a group's rows across steps, and each step divides by the weights of the rows it holds, so a group's share follows how many of its rows share a step. With group sizes 4 to 16, a simulation put the largest groups about 27% above the smallest at 8 rows per step and about 3% at 64.
- `loss_type: bnpo` raises when the config is built, from a YAML, a CLI flag or Python, and names the two forms to choose from: `dapo`, the step-wide token mean, and `grpo`, every completion alike whatever its length.
- A step whose rows hold no supervised token divides its zero `dapo` numerator by 1; a weighted token count below 1 is a real denominator.
- Evaluation keeps per-batch normalization: each evaluation batch divides by its own rows, so `eval_loss` depends on `per_device_eval_batch_size` and is not the estimator the train loss is.

### Row positions

DeepSeek-V4 and the towers that scale queries by position (Mistral 4, Ministral 3 and Devstral Small 2) read a token's row index in attention. DeepSeek-V4's compressors cut KV windows at fixed indices, and the llama-4 query scale steps at a position. A left-padded row would score as another row, so these models always take the chunked scorer, which forwards each row alone, trimmed to its real tokens. `attention_reads_row_positions` decides it: the family spec's flag, or a nonzero `llama_4_scaling_beta` in the tower's `rope_parameters`. At `per_device_train_batch_size` above 1 that is one forward per row before each backward. PP's stages forward the collated batch whole, so DeepSeek-V4 under PP is refused above one row per batch.

### Memory: chunked log-probs

The default path materializes `[B, T_completion, vocab]` logits, the memory peak on wide vocabularies with long completions (twice per micro-batch where the reference is scored live). `use_chunked_grpo_logprobs: true` computes the same log-probs from `last_hidden_state` with a vocab-chunked softmax. CP always takes this path, as do the [row-position families](#row-positions). Limits: [Chunked log-probs](../async-grpo/performance.md#chunked-log-probs).

### MoE balancing

`moe_balancing: aux_loss` warns and does nothing (a policy-gradient loss adds no router aux term), or raises at construction with `output_router_logits` on and a positive `router_aux_loss_coef`. `bias_update` works on a family whose bias exports ([Callbacks](../callbacks.md#balancingbiascallback)). The recipes set `none`.

### Reference model

At `kl_beta > 0` the loss adds a k3 KL to a reference policy (log-ratio capped at 5 nats).

| Policy | Reference scoring |
|---|---|
| Full fine-tuning | One sweep of the run-start policy over the train and evaluation splits before the first update; no second resident model. Same lifecycle under CP |
| Full fine-tuning with a frozen `ref_model` (outside CP) | That model is swept once and released |
| PEFT (outside CP) | Live at every step with the adapters disabled; no sweep, no sidecar |
| Native expert-only LoRA | Live at every step against a required frozen base `ref_model`, which the script loads from `model_name_or_path` (never the resume checkpoint) with the policy's revision, attention and sinks settings |

A supplied reference is moved to the policy's device and frozen in eval mode. A run without KL rejects an unused `ref_model`.

#### The sweep

- It needs finite, unsharded `datasets.Dataset` splits. A pre-sharded dataset or a supplied `ref_per_token_logps` column is refused by the script before the model loads and by the trainer at construction. With KL off, PEFT or expert LoRA, neither restriction applies and unused reference columns are dropped.
- It finishes before step 1 and does not rerun on resume.
- Global rank 0 writes the scores on shared storage, each node's local rank 0 on node-local storage; every rank memory-maps the merged file. A write, merge or mapping failure on any rank raises on every rank.
- DPO and KTO share this persistence and resume lifecycle ([Checkpoints](../../reference/checkpoints.md#what-gets-saved)).

#### Resume

Every checkpoint carries the raw completion-token scores in `reference_logps.pt`, which a resume restores as the original anchor (the `min_log_prob` clamp is applied live).

- Token digests, row counts, reference settings and scoring precision must match: fp32 on the chunked and CP paths, the compute dtype on the full-logits path. A bf16 or fp16 resume off CP that toggles `use_chunked_grpo_logprobs` is refused with the regeneration steps.
- Non-finite scores or rank-divergent reference values raise.
- From Python, pass the resolved `resume_checkpoint` at trainer construction and the same path to `train()`.

A KL checkpoint without its sidecar cannot resume, since rescoring would anchor to the trained weights. The refusal gives the recovery flags. Either:

- copy `reference_logps.pt` from a complete checkpoint, or
- run one step of the same tokenized splits and configuration from the exact original model and revision into a scratch output, and copy its `checkpoint-1/reference_logps.pt` over (to each node, with node-local storage). Supplied scores and pre-sharded KL datasets are refused here too.

#### Scratch cache

The mapped files live under `_reference_cache/<launch>/` in `output_dir` for the whole run (a resume maps a hard link or copy of the sidecar). Hub uploads, export copies and the fresh-output-dir check skip it.

- Each new cache removes only the other launches' scratch whose `_reference_cache/<launch>.lock` it can take: a finished run's goes, a still-running job's stays. A mount without locks removes nothing.
- Host-local locks (NFS `nolock`, Lustre `localflock`, most FUSE mounts) cannot see a job on another host; give that job its own `output_dir`.

#### Evaluating new rows

`evaluate(new_tokenized_dataset)` reuses the original scores for token-identical rows and keeps new rows' scores for the run. Unseen rows need the exact original frozen policy:

- outside CP, pass the run-start weights as `original_reference_model`, fully frozen and in eval mode;
- under CP, declare evaluation splits before training.

## Launch

```bash
torchrun --nproc_per_node=8 scripts/training/grpo/offline.py \
    examples/grpo/offline/qwen3_5/offline-grpo-qwen3.6-35b-a3b-gsm8k.yaml --expert_parallel_size=8
```

`halo launch grpo/offline <config> --nproc 8` builds the same line. From Python, load the model through `load_distributed_model` and pass the same `ParallelismConfig` to the trainer.

## Testing a setup

Run `max_steps: 10` with `save_strategy: "no"` on a slice of the data first. A bad `loss_type`, `advantage_method` or `policy_gradient_formulation` fails when the config is parsed.

- CPU: `pytest tests/cpu/grpo -m cpu`.
- GPU, under `tests/gpu/`: `trainers/grpo/test_offline_grpo*.py`, `parallelism/{cp,combined}/test_*cp_grpo_scoring.py` (CP1 vs CP2/CP4), `trainers/lora/test_lora_offline_grpo*.py`; under pipeline parallelism `parallelism/pp/test_pp_offline_grpo*.py` and, for save, exact resume and export, `parallelism/pp/test_pp_trainer_checkpoints.py --trainer offline_grpo` / `offline_grpo_kl`.

## What to watch

Per-sample diagnostics, split by advantage sign, once per log step:

- `{positive,negative}/{logps,pg_objective,kl,ref_logps}_{mean,std,min,max,range}`, plus the pre-clamp `negative/*_unclamped_*`. `kl` and `ref_logps` exist only at `kl_beta > 0`.
- `min_log_prob_restriction`: the live clamp floor.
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
