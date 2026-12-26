# Smooth Margin Preference Optimization (SMPO)

SMPO trains on pairwise preferences with a scheduled-margin loss and a built-in SFT anchor. It does not need a reference model, so it keeps one model in memory instead of two. The default `smooth_lower_bound` margin term is exactly zero once the mean-token log-prob gap clears the current margin, and the SFT anchors keep training both completions. [DPO](dpo.md) uses a sigmoid, which keeps pushing past that point, and that is what causes its log-prob collapse.

The trainer is `SMPOTrainer`, the config is `SMPOConfig` (`halo/configs/preference.py`) and the script is `scripts/training/preference/smpo.py`. The objective is in `SMPOObjective` (`halo/trainers/preference/smpo_objective.py`), which handles the margin losses (keyed by `loss_type`), the log-prob clip, the CP-global reductions and the metric folds. If you use PP, `SMPOPipelineLoss` (`smpo_pipeline_loss.py`) computes it over interleaved pairs. SMPO runs on every axis set in the [allowlist](../../parallelism/README.md#supported-combinations).

```text
logits  = mean_token log p(chosen) − mean_token log p(rejected) − margin(step)
L_total = loss_fn(beta · logits) + chosen_sft_ratio · CE(chosen) + (1 − chosen_sft_ratio) · CE(rejected)
```

![SMPO on one preference pair: one forward over the 2N concatenated rows gives per-token log-probs; the percentile clip (rejected tail at the 2% token quantile, optional chosen-side cap, min_log_prob floor) trims the margin path only, whose per-sequence mean feeds the smooth_lower_bound term relu(−β·z)² against the scheduled margin, while the SFT anchors take the pre-clip NLL of both sides; the total is the mean margin loss plus chosen_sft_ratio-weighted cross-entropy, with no reference model](../../assets/diagrams/smpo_pipeline.png)

All the paths, padded and `padding_free`, get their per-token log-probs from the same chunked fp32 log-softmax, `next_token_logprobs` in `halo/kernels/logprobs.py`, so the tokens of a bf16 model are scored with fp32 precision.

The concat is `concatenate_pairs` in `halo/data/collators/smpo.py`. This function rolls every row left by its number of leading pads, and it does so without a host sync, on every path. The leading prompt pads that the collator inserts then go after the completion, so the real tokens of each row are in the same positions and the same indices as they would be without padding. A padded row therefore scores the same as it would on its own.

This is true even if attention reads absolute positions, like Mistral4's llama-4 query scale, or if it pools KV over windows that are cut at fixed indices, like DeepSeek-V4's compressors. CP attention ignores the mask, but it never reaches a pad from a real token, so a batch of any size trains the same objective as without CP.

Under CP, the per-sequence sums and counts are all-reduced across the CP group before taking the mean. The all-reduce of the sums is autograd-aware, and its backward pass sums the gradient over the group. That undoes the `1/cp_size` average that FSDP2 applies, so the loss has no `cp_size` factor, and it logs the same value whether or not CP is used.

## Configuration

```yaml
model_name_or_path: unsloth/gpt-oss-20b-BF16
attn_implementation: flash_attention_4   # the padded scripts' unset pick on Blackwell; sinks stay reset
dataset: allenai/llama-3.1-tulu-3-8b-preference-mixture
expert_parallel_size: 8

beta: 1.0
target_margin: 0.4
initial_margin: 0.2
chosen_sft_ratio: 0.75
loss_type: smooth_lower_bound

per_device_train_batch_size: 1
gradient_accumulation_steps: 8
learning_rate: 5.0e-06             # the shipped recipes' value
max_length: 4096
max_prompt_length: 2048
gradient_checkpointing: false
output_dir: checkpoints/smpo-gptoss-20b-tulu3-prefmix-ep
```

`beta` scales the margin logit before the loss is computed. `target_margin` is the log-ratio gap that a pair must reach. If `use_margin_schedule` is enabled, the margin is ramped linearly from `initial_margin` to `target_margin` over the run. If the schedule is disabled, setting `initial_margin` to anything other than its default raises.

`chosen_sft_ratio` controls the split of the SFT anchor between the chosen and rejected cross-entropy. The margin term alone clips the bottom `lower_clip_percentile` of the rejected log-probs and the chosen log-probs above their `upper_clip_percentile` quantile (the top 1% when `upper_clip_percentile` is `0.99`), and then floors the rejected tokens at `min_log_prob`.

You can see the types, defaults and bounds of all of these in [SMPOConfig](../../reference/configuration-reference.md#smpoconfig).

| `loss_type` | `loss_fn(z)` | Behavior |
|---|---|---|
| `smooth_lower_bound` | `max(0, -z)²` | Squared hinge: smooth gradient, zero past the margin |
| `hinge` | `max(0, -z)` | Zero past the margin, discontinuous gradient |
| `sigmoid` | `-log_sigmoid(z)` | Never reaches zero (DPO-like) |
| `ipo` | `z²` | Targets the margin exactly, penalizing overshoot |

`max_length` is the total budget. If it is `null` or non-positive, it is resolved to the context window. [SMPOConfig](../../reference/configuration-reference.md#smpoconfig) explains how it is split into the prompt and completion shares and how each one is truncated.

`padding_free` is SMPO's only multi-document row, so `allow_cross_document_linear_attention` without it raises. It needs a varlen Flash Attention kernel and raises on anything else, `sdpa` included. Under `reset_sinks: true` and outside CP, `sdpa` is the script's default on any GPU other than Blackwell, and on Blackwell for a remote-code checkpoint. `padding_free` is also incompatible with CP, PP and VLM runs.

Under PP the percentile clips are refused, since a quantile over the whole batch half changes with the microbatch split. Set `lower_clip_percentile: null` and leave `upper_clip_percentile` unset. `min_log_prob` still applies. PP also rejects VLM runs and PEFT ([Rejected combinations](../../parallelism/pipeline-parallelism.md#rejected-combinations)).

Attention isolates each row of the flattened batch through `position_ids`, as does Zaya's CCA. The conv and linear-attention mixers of LFM-2 and GatedDeltaNet (Qwen3-Next) read the segment markers the SFT collators emit, and a GatedDeltaNet model is refused without the `causal_conv1d` / `fla` kernels that read them. Ring's Lightning Attention-2 layers read no marker, so they would carry state from each row into the next, across the chosen / rejected split too. The trainer therefore refuses `padding_free` on such layers unless `allow_cross_document_linear_attention: true`, as the SFT collators do. See [Document isolation under packing](../../data/collators.md#document-isolation-under-packing).

## Launch

```bash
torchrun --nproc_per_node=8 scripts/training/preference/smpo.py \
    examples/preference/gptoss/smpo-gptoss-20b-tulu3-prefmix-ep.yaml \
    --expert_parallel_size=8
```

`halo launch smpo <config> --nproc 8 --expert_parallel_size=8` builds the same line, and everything after the config is passed through to the script.

From Python, you pass a `SMPOConfig` as `args`, the tokenizer or processor as `processing_class`, the `ParallelismConfig` the model was loaded with, and LoRA as `peft_config`. `is_vlm` decides which data path to use, and defaults to the modality of the `processing_class`.

## Vision-language

The model class is determined by the checkpoint. If the config is multimodal, Halo loads the model with `AutoModelForImageTextToText` and, if the checkpoint has a processor, it also loads that ([SFT → Vision-language models](../sft.md#vision-language-models)). The checkpoints that your run saves then have the same `processor_config.json`, unless `text_only_model` forced the text class.

The data path is determined by the dataset. You get a VLM run only if the dataset declares images in an `images` or `image` column. If you have text pairs on a multimodal checkpoint, you have a text run, so you can use CP and `padding_free`.

A dataset that only has images in its messages is treated as text. The renderer then refuses it, because it would train on image placeholders with no pixels. A prefix-LM checkpoint (PaliGemma) is also refused on image rows, before the model load ([Modality support](../../reference/trainer-architecture.md#modality-support)). To train one on images, use SFT or distillation.

A VLM run drops the pairs with an empty reply, and hands the rest to the trainer untemplated ([Dataset Formats](../../data/dataset-formats.md#preference-dposmpo)). The trainer templates them and uses `DataCollatorForVLMSMPO`, which processes the images at collation time, so the pixels do not end up in the Arrow cache.

You can mix image and text-only rows in one dataset, because the row map pins its Arrow schema. The dataset is treated as already prepared only if it has all the columns the row map writes, including `prompt_overlap`. If one is missing, and the dataset does not also have the raw `chosen` and `rejected` columns to re-tokenize from, the trainer raises and names the missing columns.

Completions are split off the prompt jointly, the same way as on the text path. If a token straddles the boundary, then the row's `prompt_overlap` value counts the prompt tokens the completions start with, and the collator ends the prompt before them. The completions must be text-only.

The prompt is never truncated, so if it is expanded to more than `max_prompt_length`, an error is raised. Truncating the expanded prompt would desync the placeholders from `pixel_values`.

## Testing a setup

```bash
torchrun --nproc_per_node=2 scripts/training/preference/smpo.py <config> \
    --max_steps=5 --save_strategy=no --report_to=none
```

The covering tests are `pytest tests/cpu/trainers -m cpu`, `tests/gpu/parallelism/cp/test_cp_smpo_logprobs.py` and `tests/gpu/trainers/preference/test_smpo_*.py`. The last set covers FSDP2, EP, CP, TP, VLM, padding-free and its per-document isolation, text-on-VLM and TP resume. Under pipeline parallelism, `tests/gpu/parallelism/pp/test_pp_smpo.py` covers training and `test_pp_trainer_checkpoints.py --trainer smpo` covers save, exact resume and export.

## What to watch

| Signal | Reading |
|---|---|
| `rewards/margins` | Mean `beta ×` (chosen − rejected) log-prob gap; rises toward `beta ×` the current scheduled margin |
| `rewards/accuracies` | Share of pairs scoring chosen above rejected (chance is 0.5) |
| `logps/chosen` / `logps/rejected` | Post-clip per-sequence means: chosen rises and the gap approaches the scheduled margin; the rejected CE anchor holds its side up |
| `sft_loss/chosen` | The anchor; a steady climb means the preference term overpowers it |

Failure signatures:

- If you get a NaN or exploding loss, keep `min_log_prob` and `lower_clip_percentile` at their defaults, which
  floor outlier tokens.
- If you get degraded outputs with rising margins, increase `chosen_sft_ratio`, or decrease the LR or `beta`.
- If the margin stalls, `target_margin` is too high or the LR is too low. You can start from an easier
  `initial_margin`.
