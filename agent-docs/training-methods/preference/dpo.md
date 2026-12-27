# Direct Preference Optimization (DPO)

DPO fits the policy to pairwise preferences against a frozen reference model, with no reward model. Use it on `prompt` / `chosen` / `rejected` rows when a reference fits the budget. For the same data without a reference use [SMPO](smpo.md), and for unpaired thumbs-up/down rows use [KTO](kto.md).

The trainer is `DistributedDPOTrainer` and the script is `scripts/training/preference/dpo.py`, for text and VLM runs. EP, TP, ETP and [PP](#pipeline-parallelism) apply. CP does not, because TRL's loss path is not CP-aware ([matrix](../../reference/trainer-architecture.md#trainer-compatibility)).

## Configuration

```yaml
model_name_or_path: Qwen/Qwen3.5-9B
dataset: allenai/llama-3.1-tulu-3-8b-preference-mixture
test_size: 0.005
beta: 0.1
loss_type: sigmoid                 # normalizes to ["sigmoid"]
max_length: 4096
per_device_train_batch_size: 1
gradient_accumulation_steps: 8
learning_rate: 5.0e-07             # the shipped recipes' value
gradient_checkpointing: true       # bf16 and Liger are toolkit defaults
use_peft: false                    # true makes the adapter-free base the reference
output_dir: checkpoints/dpo-qwen3.5-9b
```

`beta` scales the gap in implicit rewards that the loss is based on. Setting it to `0` makes the objective flat. `max_length` truncates prompt and completion together, keeping the start. `generation_max_prompt_length` caps the length of prompts in the eval generation split only. The types and defaults are in [DPOConfig](../../reference/configuration-reference.md#trl-trainer-configs) and [DPOScriptArguments](../../reference/configuration-reference.md#other-script-arguments).

`loss_type` takes any of the losses in TRL ([values](../../reference/configuration-reference.md#trl-trainer-configs)). You can pass a list to combine several losses, and then `loss_weights` gives a weight to each. If you don't set `loss_weights`, it defaults to `1.0` for each loss. With `[sigmoid, sft]`, for example, an SFT anchor is added to the preference term.

There is no cap on the prompt length on the training side, so a long prompt leaves fewer tokens of `max_length` for the completion. Under `keep_start`, a text row whose prompt fills `max_length` gets dropped, and a map-style split logs how many rows were dropped. A row with a shorter prompt trains on whatever completion is left, so filter long prompts in your dataset ([sequence length](../../reference/configuration-reference.md#sequence-length-caps-vs-generation-budgets)).

## Text rows

The script renders each row through the chat template into `prompt`, `chosen` and `rejected` strings. The trainer then tokenizes these the same way as SMPO, using `tokenize_preference_row`, and not through TRL's string path. Only the template writes special tokens, so if your template writes its own BOS (Gemma 3, LFM2, ZAYA1), the prompt starts with one. A completion gets the tokenizer's eos only if it does not end with a terminator from the [resolved set](../../data/collators.md#eos-pad-and-the-response-template).

TRL's path tokenizes with special tokens on, which writes a second BOS on those families. It also appends `eos_token` to every completion whose text does not end with it. That adds a second terminator after `<|im_end|>\n` (Qwen3, Qwen3.5, LFM2), Gemma 3's `<end_of_turn>\n` or Gemma 4's `<turn|>\n`, and two more on ZAYA1.

Message rows handed to the trainer directly keep TRL's path. A text row needs a `prompt` column, which marks where its completions start, and a split without one is refused. If you pass the policy as a model id, the trainer takes the terminator set from that checkpoint's config and generation config. An iterable split is tokenized like a map-style one, but lazily, and a split that already holds `prompt_ids` / `chosen_ids` / `rejected_ids` is used as it is.

A `reference_logps.pt` saved from TRL's ids carries their digests, so on those families every saved split mismatches on token ids at resume and is handled as [Resuming a precompute run](#resuming-a-precompute-run) describes. Reference columns a dataset carries are not checked against any ids, so compute them on the ids this trainer tokenizes.

## Log-prob precision

The trainer sums sequence log-probs in fp32, but TRL's `selective_log_softmax` keeps the per-token log-probs of bf16 logits in bf16 and sums them in bf16. At `|logp|` in [8192, 16384) that grid is 64 nats, so a long completion's margin carries tens of nats of rounding.

`TRLPreferenceMixin` (`halo/trainers/preference/trl_preference.py`) swaps that function out while TRL's loss and reference pass run. The replacement is a chunked fp32 log-softmax (`halo/kernels/logprobs.py`) that never builds a full fp32 `[B, T, V]` plane. TRL sums its output in fp32, so these are fp32:

- every loss term built on the sequence log-probs, and the `ld_alpha` split;
- the log-prob term of the WPO weights;
- the `logps/*` and `rewards/*` metrics.

Terms TRL takes from the logits directly keep TRL's precision: the `sft` loss type's cross-entropy, WPO's normalizer, and the `entropy`, `logits/*` and `mean_token_accuracy` metrics. Reference columns the dataset supplies keep the precision they were computed in.

Every run uses the fp32 path. The trainer turns off TRL's `use_liger_kernel` at construction because it selects TRL's chunked log-prob path, which refuses the router aux loss and skips the family's head transform. Liger kernels applied at load are unaffected.

### Bounded head scoring

With `use_chunked_dpo_logprobs: true`, both the policy and the precomputed reference are scored from the completion hidden states, using the shared `HeadProjector.logprobs` and its bounded head kernel. A full `[B, T, V]` logits plane is never materialized. The family's verified head transform is applied inside the wrapped root forward, where FSDP2 has the output head gathered. Sequence sums and reference columns stay in fp32. See [DPOScriptArguments](../../reference/configuration-reference.md#other-script-arguments) for the types and defaults.

On CUDA, construction warms the reference and training scorer forms, including backward, after distributed wrapping. The head kernels are therefore not compiled during the first optimizer step. The same applies when you resume a run and the reference log-probs are restored without a scoring sweep.

This path supports padded text full fine-tuning with the `sigmoid` loss and `reverse_kl` divergence. It works with Halo-managed dense FSDP2 or Qwen3-MoE EP2, with no active router aux loss.

It requires `precompute_ref_log_probs`. It refuses TP, ETP, CP, PP, Accelerate-managed wrapping, DeepSpeed, quantized weights, adapters, multimodal composites, other losses, weighting, length reshaping and nonzero label smoothing. For Qwen3-MoE, set `moe_balancing: none` or `bias_update`. `auto` selects `aux_loss`, which this path cannot score.

Evaluation on this path is loss-only. You get the rewards, log-probs, entropy and token counts, but raw-logit metrics and `compute_metrics` are unavailable. If you pass the trainer's held eval split explicitly, this path reuses the columns it already scored. It refuses externally supplied reference columns, because they don't come with a scorer identity, so remove any such columns and let this path do its own sweep.

The path's `reference_logps.pt` records the scorer, so a resume cannot take a file that was saved by the full-logits path, or the other way around. If you have a separate frozen reference, a mismatch triggers a fresh sweep. If the policy you're resuming is the only reference, use the regeneration procedure [below](#resuming-a-precompute-run).

## Reference model

`load_reference_model_for_preference` (`halo/model_loading/parallel/frozen_models.py`) picks one of three shapes:

- **PEFT** (`use_peft: true`): no second model is loaded. The script provides a LoRA config, so the reference is the base model with the adapter disabled. If you create the trainer yourself, and the policy is already wrapped in a `PeftModel`, you get a frozen `ref` adapter copy instead.
- **EP / TP with `precompute_ref_log_probs: true`**: no reference model is loaded either. The log-probs are computed from the untrained policy before step 1. On resume, they are restored from the checkpoint (see [below](#resuming-a-precompute-run)).
- **A frozen copy**: used by every other run, including precompute on plain data parallelism. It is loaded the same way as the policy (same revision, attention validator and sink policy) and is kept in memory for the entire run.

The frozen copy is never parallelized. Under EP or TP this means that every rank holds a whole dense replica, including the experts. It is run through the model's own MoE forward. Its log-probs match the policy's up to kernel numerics, so the run loads it, with a warning about its memory.

Precompute scores the same reference once and is both exact and cheaper, and PEFT avoids the replica too. But TP rejects PEFT, so there you are left with either precompute or the frozen copy.

With expert-only native EP LoRA you need precompute, because there is no `PeftModel` and so no way to switch the adapters off. If you have a mixed attention and expert adapter, it keeps the implicit reference, since `disable_adapter()` also drops the expert adapters.

A reference whose attention sinks differ from the policy's is refused in every mode, even on a single GPU. If you're using the script's frozen copy, it uses the same `reset_sinks` as the policy, so it also passes when the policy has live sinks (`reset_sinks: false`).

A reference that TRL builds itself does not neutralize anything. GPT-OSS uses eager attention by default, which applies the pretrained sinks, so such a reference is refused if the policy uses neutralized sinks (`reset_sinks: true`, the default).

### Resuming a precompute run

TRL's constructor only records each split. The sweep happens at the end of the trainer's `__init__`, which is after the parallel-mode wrap, so it computes at the dtype of the training forward. Without the wrap, fp32 masters would reach DeepEP's combine as fp32. When there is no separate reference, the policy is the model that is scored. Every rank attaches the gathered columns in memory, so per-node storage does not require a shared cache file.

A [Path-B resume](../../reference/checkpoints.md#resuming-training) builds the policy from the checkpoint before the sweep would run. If you swept at that point, you would be scoring the trained weights, and all the log-ratios would be zero. Every checkpoint of a sweeping run therefore also contains the columns in `reference_logps.pt`, with one entry per split, `train` first and then each eval dataset by name. Each entry contains the number of rows in the split, a digest of each token-id column the reference read, and the settings that shape the values. These are `max_length` and the [log-prob precision](#log-prob-precision), and for DPO also `truncation_mode` and `ld_alpha`.

The script passes the resume checkpoint to the trainer, and the shared lifecycle then attaches the saved columns instead of doing the sweep (`halo/trainers/reference_logps.py`).

- If the policy was built from the checkpoint's weights and there is no separate reference, the resume raises for a split that has no saved entry. It also raises if the split's row count, token ids, settings or columns (a KL column the run's KTO loss needs) don't match the run's. Any other resume sweeps the untrained weights for such a split and continues. With an adapter or merge-on-save checkpoint, the policy is built from the base. With a frozen reference copy, the copy itself is swept.
- A split is also a mismatch if its settings record a different log-prob precision, or none, because the values have been rounded to that precision. The error names the one-step regeneration below.
- Splits that the resumed run does not precompute (an eval dataset that is switched off) are carried unchanged into its checkpoints. A later resume can then use them again.
- If a checkpoint is missing the file, you can regenerate it by running the same config for one step from the base with `--output_dir=<scratch> --max_steps=1 --save_strategy=steps --save_steps=1 --save_only_model=true --resume_from_checkpoint=null`. The scratch directory must not be inside the run's `output_dir`, because the rotation there could delete the checkpoint. The error names a path for the scratch directory. Then copy `checkpoint-1/reference_logps.pt` from the scratch directory into the checkpoint, on every node if the checkpoints are node-local. The resume validates the file the same way as its own. If a save stopped before it wrote the file, you can copy the file from the previous checkpoint, because it has the same values.
- The default full-logits path reads columns that the dataset already has, and doesn't persist them. [Bounded head scoring](#bounded-head-scoring) needs its own columns, either swept or restored.

## Launch

```bash
# Plain FSDP2 data parallel
torchrun --nproc_per_node=8 scripts/training/preference/dpo.py \
    examples/preference/qwen3_5/dpo-qwen3.5-9b-tulu3-prefmix.yaml

# MoE, expert parallel (that recipe is LoRA, so the adapters are the reference)
torchrun --nproc_per_node=8 scripts/training/preference/dpo.py \
    examples/preference/gptoss/dpo-gptoss-20b-tulu3-prefmix-ep.yaml --expert_parallel_size=8
```

You can also use `halo launch dpo <config> --nproc 8`, which builds the same line. Any field can be overridden (`--beta=0.05`).

`accelerate launch` only supports plain data parallelism, and EP, CP and TP all reject it.

## Pipeline parallelism

With `pipeline_parallel_size > 1`, DPO is precompute-only and text-only. No stage holds the whole model, so you can't pass a `ref_model`. Instead, set `precompute_ref_log_probs: true`, with `ref_chosen_logps` and `ref_rejected_logps` already in the train split and every eval split.

The last stage re-implements `sigmoid`, `hinge` and `ipo`, alone or in combination. Every other `loss_type` is refused (`aot`, `aot_unpaired` and `sft` couple the whole batch). `use_weighting`, `ld_alpha`, `compute_metrics` and any `f_divergence_type` other than `reverse_kl` are refused too. [Rejected combinations](../../parallelism/pipeline-parallelism.md#rejected-combinations) lists the refusals that every PP trainer shares, including PEFT.

## Vision-language

`dpo.py` can train a VLM checkpoint on image+text pairs. The model class is decided by the checkpoint, and the data path is decided by the dataset. So text-only pairs on a natively multimodal model use the text pipeline, including hub-shape normalization.

If the dataset has an `images` or `image` column, TRL is put into vision mode and uses `DataCollatorForVisionPreference`. The exception is a family that declares `refuses_trl_image_rows` (Nemotron-H), which is refused before the load. The trainer first shapes each image message pair to the contract ([Preference](../../data/dataset-formats.md#preference-dposmpo)). `tools_field` and `reasoning_effort_field` are refused, because the vision render does not pass `tools=` and only reads a level from TRL's own `chat_template_kwargs` column. On image rows, a prefix-LM checkpoint (PaliGemma) is refused before the model load ([Modality support](../../reference/trainer-architecture.md#modality-support)). To train one on images, use SFT or distillation.

If your dataset stores images under a different name, set `images_field: <column>`. The script renames the column to `images`, which is what TRL looks for, before the dispatch. If that column is missing from the splits, the run raises during dataset preparation, after the policy and reference have been loaded.

TRL rejects `precompute_ref_log_probs` on vision datasets, so under EP the vision reference has to be standard PEFT adapters or a frozen copy. But TP rejects PEFT, so that leaves you with the frozen copy.

## Testing a setup

```bash
torchrun --nproc_per_node=2 scripts/training/preference/dpo.py <config> \
    --max_steps=5 --save_strategy=no --report_to=none
```

These tests cover DPO:

- `pytest tests/cpu/trainers -m cpu`
- `tests/gpu/trainers/preference/test_dpo.py`, `test_dpo_vlm.py` and `test_pref_ep_expert_lora_reference.py`
- `tests/cpu/trainers/test_chunked_dpo.py` covers bounded scoring on CPU
- `tests/gpu/trainers/preference/test_dpo_chunked_equivalence.py` holds bounded scoring to a full FP32 head on dense DP2 and Qwen3-MoE EP2. It compares token scores, references, every parameter gradient, two SGD updates and a zero-target rank. The dense runs keep FP32 masters with FP32 or BF16 compute, and the EP runs ordinary BF16 parameters.
- `test_dpo_chunked_lifecycle.py` beside it covers train, eval, save, resume and stock HF export
- `tests/gpu/parallelism/pp/test_pp_preference_precompute.py --trainer dpo` covers pipeline parallelism on precomputed reference log-probs, and `test_pp_trainer_checkpoints.py --trainer dpo` its save, exact resume and export
- `tests/gpu/parallelism/ep/test_ep_preference_precompute_resume.py` covers the precompute resume, over `tests/common/preference_precompute_e2e.py`. The core tier runs Qwen3-MoE and the dense model. The full tier runs every other EP family, with TP and EP+TP where its attention has a TP plan, and EP+ETP on four ranks for every EP family whose spec admits expert TP. It also runs Qwen3-MoE on `moe_backend: mok` at EP 4, with and without attention LoRA, its token budget derived from the DPO config.

## What to watch

| Signal | Reading |
|---|---|
| `rewards/accuracies` | Share of pairs scoring chosen above rejected (chance is 0.5) |
| `rewards/margins` | `beta ×` the log-ratio gap; rises as pairs separate |
| `logps/chosen`, `logps/rejected` | Both falling together is log-prob collapse: lower the LR, raise `beta`, or add `sft` |

Failure signatures:

- If you get a reference-model error with a live-sinks policy, set `use_peft: true`, or precompute under EP/TP. Setting `beta: 0` does not help, because it changes the loss and not whether a reference is loaded.
- If you are using EP or TP and you see a host OOM while the frozen reference is being loaded, or a CUDA OOM when the trainer places it, the dense replica does not fit next to the sharded policy. Set `precompute_ref_log_probs: true`, or `use_peft: true` under EP (TP rejects PEFT).
- If you get "Cannot resume precompute_ref_log_probs", the checkpoint's `reference_logps.pt` is missing or it does not have that split. You can recover it with the one-step run [above](#resuming-a-precompute-run), or put the reference columns (computed on the base model) in the dataset. Bounded scoring does not accept supplied reference columns.
- If you get "does not belong to this '`<split>`' dataset" when resuming, the data or reference settings are different from those of the run that saved the checkpoint (dataset, split, chat template, tokenizer, `max_length`, `truncation_mode`, `ld_alpha`). Resume with the data and settings of that run, or regenerate the file with the one-step run [above](#resuming-a-precompute-run).
- "Regenerate the '`<split>`' reference log-probs for this run" on resume means the saved split was summed at a different [log-prob precision](#log-prob-precision). There is no setting that selects the precision. Run the one-step regeneration that the message names.
- "Regenerate the '`<split>`' reference log-probs for this scorer" means the saved columns were computed with a different scorer than the current run uses. This can happen in either direction, and the columns of the two scorers cannot be mixed. Run the one-step regeneration [above](#resuming-a-precompute-run) with the current scorer.
