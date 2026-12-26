# KTO

Kahneman-Tversky Optimization trains on **unpaired** binary feedback: each row is one completion labeled desirable or not. Use it for thumbs-up/down labels. For chosen/rejected pairs use [DPO](dpo.md) or [SMPO](smpo.md), and for several scored completions per prompt use [Offline GRPO](../grpo/offline.md).

The trainer is `DistributedKTOTrainer`, and the script is `scripts/training/preference/kto.py`, for text and VLM runs. EP, TP, ETP and PP are supported. CP is not, because TRL's loss path is not CP-aware. TRL's `use_liger_kernel` is turned off at construction, because it selects TRL's chunked log-prob path, which rejects the router aux loss. Liger kernels still apply at the model level.

## Dataset

```jsonl
{"prompt": [{"role": "user", "content": "What is 2+2?"}], "completion": [{"role": "assistant", "content": "4"}], "label": true}
```

`prompt` / `completion` can be plain strings or message lists, and TRL templates them itself. You can also train on text `chosen` / `rejected` pairs, with or without a `prompt` column. The trainer unpairs each into a desirable and an undesirable row, as TRL would, under column types that hold both replies ([Dataset maps](../../data/dataset-formats.md#dataset-maps)). A pair with no `prompt` column raises if its replies share no leading message. TRL's `extract_prompt` compares whole messages, so replies stored under struct types with different keys share none, and Parquet files and `save_to_disk` can store replies that way.

`completion_field` and `label_field` rename the `completion` and `label` columns. Naming a column the dataset does not have raises before training. `tools_field`, `reasoning_effort_field` and `log_decoded_samples` are refused: TRL templates the raw columns and reads tools and a reasoning level only from its own `tools` and `chat_template_kwargs` columns, and Halo hands it the rows untokenized.

## Configuration

```yaml
model_name_or_path: Qwen/Qwen3.5-9B
dataset: trl-lib/kto-mix-14k
beta: 0.1
desirable_weight: 1.0
undesirable_weight: 1.0
loss_type: kto

per_device_train_batch_size: 2     # > 1 is required by the `kto` loss
gradient_accumulation_steps: 4
learning_rate: 5.0e-07
max_length: 4096
gradient_checkpointing: true
output_dir: checkpoints/kto-qwen3.5-9b
```

`beta` bounds how far the policy can move from the reference. `desirable_weight` and `undesirable_weight` re-weight the two classes when the label counts are skewed. With `loss_type: apo_zero_unpaired` there is no KL term. `max_length` truncates the prompt and completion together, keeping the start. See [KTOConfig](../../reference/configuration-reference.md#ktoconfig-for-distributedktotrainer) for the types and defaults.

The default `kto` loss builds the KL completion for each row from its neighboring rows in a fixed-order batch. So TRL raises at `per_device_train_batch_size: 1`, or if `train_sampling_strategy` is anything other than the default `sequential`. The only exception is `apo_zero_unpaired`. KTO also has no prompt cap, so if a prompt is long, there are fewer tokens of `max_length` left for the completion.

The reference model follows the same rules as in [DPO](dpo.md#reference-model): PEFT, precompute under EP/TP, or a frozen copy. If you use a frozen copy under EP/TP, it is a whole dense replica per rank, and it loads with a warning. A [precompute resume](dpo.md#resuming-a-precompute-run) also follows DPO's rules. The trainer sums the policy, reference and KL sequence log-probs in fp32. However, if your dataset supplies reference columns, they keep their own precision ([DPO → Log-prob precision](dpo.md#log-prob-precision)).

Under the default `kto` loss, the saved digest covers the KL completions. The pairing of these completions depends on `per_device_train_batch_size` and `dataset_num_proc`. If you resume with a different value for either of these, and the policy was built from the checkpoint and there is no separate reference, the resume raises. Any other resume (an adapter or merge-on-save checkpoint, a frozen reference copy) sweeps instead.

KTO supports only `loss_type: apo_zero_unpaired` under pipeline parallelism, because the default `kto` loss needs a world-global KL baseline, which no microbatch can compute. The run is text-only and requires `precompute_ref_log_probs: true`. The train and every eval split must already contain a `ref_logps` column. A live `ref_model` and `compute_metrics` are refused ([Rejected combinations](../../parallelism/pipeline-parallelism.md#rejected-combinations)).

## Launch

```bash
torchrun --nproc_per_node=8 scripts/training/preference/kto.py \
    examples/preference/qwen3_5/kto-qwen3.5-9b-kto-mix-14k.yaml
```

You can also use `halo launch kto <config> --nproc 8`, which builds the same line. This recipe is dense, so it uses plain FSDP2 data parallel. Add `--expert_parallel_size=8` for an MoE checkpoint. If you don't specify `attn_implementation`, it uses the padded scripts' default ([Flash Attention → Model-specific handling](../../optimization/flash-attention.md#model-specific-handling)).

## Vision-language

To train a VLM checkpoint on `{prompt, completion, label, images}` rows, add an `images` or `image` column to the dataset, or name the column with `images_field`. A family that declares `refuses_trl_image_rows` (Nemotron-H) raises before the load. If the data is text-only, a multimodal checkpoint stays on the text path. A prefix-LM checkpoint (PaliGemma) is refused on image rows before the model is loaded ([Modality support](../../reference/trainer-architecture.md#modality-support)). To train one on images, use SFT or distillation.

On a text run, which has no image column, a `{"type": "image"}` part in any row of `prompt`, `chosen`, `rejected` or the completion column raises before the model is loaded. Otherwise TRL would template the part as text, which expands it into placeholder tokens with no pixels. Move the images into an `images` column, or remove the parts. The check also covers the other non-text parts of the text renderers ([SFT-VLM](../../data/dataset-formats.md#sft-vlm)).

Vision KTO is only supported unpaired. A `chosen`/`rejected` column alongside the images raises, so unpair the dataset first. `precompute_ref_log_probs` is also rejected on vision rows. Under EP, that leaves PEFT adapters or a frozen copy as the reference. TP rejects PEFT, so there the frozen copy is the only option.

## Testing a setup

```bash
torchrun --nproc_per_node=2 scripts/training/preference/kto.py <config> \
    --max_steps=5 --save_strategy=no --report_to=none
```

The covering tests are `pytest tests/cpu/trainers tests/cpu/config -m cpu`, `tests/gpu/trainers/preference/test_kto.py` and `test_kto_fsdp_multi_gpu.py`. `tests/gpu/parallelism/pp/test_pp_preference_precompute.py --trainer kto` covers pipeline parallelism on precomputed reference log-probs, and `test_pp_trainer_checkpoints.py --trainer kto` its save, exact resume and export.

## What to watch

| Signal | Reading |
|---|---|
| `rewards/chosen`, `rewards/rejected` | Desirable rows should rise, undesirable fall |
| `rewards/margins` | Their difference, the separation KTO trains for |
| `kl` | World-gathered mean, clamped at ≥ 0; constant `0.0` under `apo_zero_unpaired`. A runaway climb means `beta` is too low for the LR |

Failure signatures:

- On "Actual (not effective) batch size must be > 1", raise `per_device_train_batch_size` and halve `gradient_accumulation_steps`.
- If one class dominates the gradient, set `desirable_weight` and `undesirable_weight` to the inverse label ratio.
