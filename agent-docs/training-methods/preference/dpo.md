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

`beta` scales the implicit-reward gap in the loss, and `0` flattens the objective. `max_length` truncates prompt + completion, keeping the start. `generation_max_prompt_length` caps prompts of the eval generation split only. [DPOConfig](../../reference/configuration-reference.md#trl-trainer-configs) and [DPOScriptArguments](../../reference/configuration-reference.md#other-script-arguments) list the types and defaults.

`loss_type` takes TRL's losses ([values](../../reference/configuration-reference.md#trl-trainer-configs)), and a list combines several under `loss_weights` (unset: `1.0` each), so `[sigmoid, sft]` adds an SFT anchor to the preference term.

There is no prompt cap on the training side, so a long prompt leaves fewer tokens of `max_length` for the completion. Under `keep_start`, a text row whose prompt fills `max_length` is dropped, and a map-style split logs how many. A row with a shorter prompt trains on whatever completion is left, so filter long prompts in the dataset ([sequence length](../../reference/configuration-reference.md#sequence-length-caps-vs-generation-budgets)).

## Text rows

The script renders each row through the chat template to `prompt` / `chosen` / `rejected` strings, and the trainer tokenizes them the way SMPO does (`tokenize_preference_row`), not on TRL's string path. Only the template writes special tokens, so a template that writes its own BOS (Gemma 3, LFM2, ZAYA1) starts the prompt with one. A completion gets the tokenizer's eos only where it ends on no terminator of the [resolved set](../../data/collators.md#eos-pad-and-the-response-template). TRL's path tokenizes with special tokens on, which writes a second BOS on those families. It also appends `eos_token` to every completion whose text does not end with it, which adds a second terminator after `<|im_end|>\n` (Qwen3, Qwen3.5, LFM2), Gemma 3's `<end_of_turn>\n` or Gemma 4's `<turn|>\n`, and two more on ZAYA1.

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

`use_chunked_dpo_logprobs: true` scores the policy and precomputed reference from completion hidden states through the shared `HeadProjector.logprobs` and its bounded head kernel, without materializing a full `[B, T, V]` logits plane. It applies the family's verified head transform inside the wrapped root forward, where FSDP2 has the output head gathered. Sequence sums and reference columns remain fp32. See [DPOScriptArguments](../../reference/configuration-reference.md#other-script-arguments) for types and defaults.

On CUDA, construction warms the reference and training scorer forms, including backward, after distributed wrapping, so the head kernels are not compiled during the first optimizer step. This also applies when a resume restores the reference log-probs without running a scoring sweep.

This path supports padded text full fine-tuning with the `sigmoid` loss and `reverse_kl` divergence, on Halo-managed dense FSDP2 or Qwen3-MoE EP2, with no active router aux loss. It requires `precompute_ref_log_probs`, and it refuses TP, ETP, CP, PP, Accelerate-managed wrapping, DeepSpeed, quantized weights, adapters, multimodal composites, other losses, weighting, length reshaping and nonzero label smoothing.

For Qwen3-MoE, set `moe_balancing: none` or `bias_update`; `auto` selects `aux_loss`, which this path cannot score.

Loss-only evaluation keeps rewards, log-probs, entropy and token counts, but raw-logit metrics and `compute_metrics` are unavailable. If you pass the trainer's held eval split explicitly, this path reuses its already-scored columns. It refuses externally supplied reference columns because they carry no scorer identity, so remove them and let this path sweep. Its `reference_logps.pt` records the scorer, so a resume cannot take a file the full-logits path saved, or the other way round. With a separate frozen reference, a mismatch triggers a fresh sweep. If the resumed policy is the only reference, use the regeneration procedure [below](#resuming-a-precompute-run).

## Reference model

`load_reference_model_for_preference` (`halo/model_loading/parallel/frozen_models.py`) picks one of three shapes:

- **PEFT** (`use_peft: true`) loads no second model. The script passes a LoRA config, so the reference is the base with the adapter disabled. If you build the trainer by hand around an already-wrapped `PeftModel`, you get a frozen `ref` adapter copy instead.
- **EP / TP with `precompute_ref_log_probs: true`** loads no reference either. Log-probs come from the untrained policy before step 1, and a resume restores them from the checkpoint ([below](#resuming-a-precompute-run)).
- **A frozen copy** is used by every other run, including precompute on plain data parallelism. It mirrors the policy load (same revision, attention validator, sink policy) and stays resident for the run.

The frozen copy is never parallelized, so under EP or TP it is a whole dense replica on every rank, experts included, run through the model's own MoE forward. Its log-probs match the policy's up to kernel numerics, so it loads, with a warning about its memory. Precompute scores the same reference once and is both exact and cheaper, and PEFT avoids the replica too. TP rejects PEFT, so there you have precompute or the frozen copy. Expert-only native EP LoRA needs precompute, because without a `PeftModel` there is no way to switch the adapters off. A mixed attention + expert adapter keeps the implicit reference, since `disable_adapter()` drops the expert adapters too.

A reference model whose attention sinks differ from the policy's is refused in every mode, including single GPU. The script's frozen copy uses the policy's `reset_sinks`, so it passes with live sinks (`reset_sinks: false`) too. A reference TRL builds itself does not neutralize anything. GPT-OSS uses eager attention by default, which applies its pretrained sinks, so such a reference is refused beside neutralized ones (`reset_sinks: true`, the default).

### Resuming a precompute run

TRL's constructor only records each split, and the sweep runs at the end of the trainer's `__init__`, after the parallel-mode wrap, so it computes at the training forward's dtype. Without the wrap, fp32 masters would reach DeepEP's combine as fp32. The sweep scores the policy when there is no separate reference, and every rank attaches the gathered columns in memory, so per-node storage needs no shared cache file.

A [Path-B resume](../../reference/checkpoints.md#resuming-training) builds the policy from the checkpoint before the sweep would run, so sweeping there would score the trained weights and zero every log-ratio. Every checkpoint of a sweeping run therefore carries the columns in `reference_logps.pt`, with one entry per split (`train`, then each eval dataset by name). An entry holds the split's row count, a digest of each token-id column the reference read, and the settings that shape the values: `max_length` and the [log-prob precision](#log-prob-precision), plus `truncation_mode` and `ld_alpha` for DPO. The script passes the resume checkpoint to the trainer, and the shared lifecycle attaches the saved columns instead of sweeping (`halo/trainers/reference_logps.py`).

- If the policy was built from the checkpoint's weights and there is no separate reference, a split with no saved entry raises, as does a split whose row count, token ids, settings or columns (a KL column the run's KTO loss needs) differ from the run's. Any other resume sweeps untrained weights for such a split and continues: an adapter or merge-on-save checkpoint builds the policy from the base, and a frozen reference copy is swept itself.
- A split is a mismatch if its settings record a different log-prob precision, or none, because its values carry that precision's rounding. The error names the one-step regeneration below.
- Splits the resumed run does not precompute (an eval dataset switched off) are carried unchanged into its checkpoints, for a later resume that uses them again.
- If a checkpoint lacks the file, you can regenerate it by running the same config for one step from the base with `--output_dir=<scratch> --max_steps=1 --save_strategy=steps --save_steps=1 --save_only_model=true --resume_from_checkpoint=null`. The scratch directory must be outside the run's `output_dir`, whose rotation could otherwise delete the checkpoint, and the error names a path for it. Then copy `checkpoint-1/reference_logps.pt` from the scratch directory into the checkpoint, on every node when checkpoints are node-local. The resume validates the file like its own. If a checkpoint's save stopped before the file was written, you can copy the file from the previous checkpoint, which holds the same values.
- The default full-logits path reads columns the dataset already carries without persisting them. [Bounded head scoring](#bounded-head-scoring) requires its own swept or restored columns.

## Launch

```bash
# Plain FSDP2 data parallel
torchrun --nproc_per_node=8 scripts/training/preference/dpo.py \
    examples/preference/qwen3_5/dpo-qwen3.5-9b-tulu3-prefmix.yaml

# MoE, expert parallel (that recipe is LoRA, so the adapters are the reference)
torchrun --nproc_per_node=8 scripts/training/preference/dpo.py \
    examples/preference/gptoss/dpo-gptoss-20b-tulu3-prefmix-ep.yaml --expert_parallel_size=8
```

`halo launch dpo <config> --nproc 8` builds the same line; any field is overridable (`--beta=0.05`). `accelerate launch` serves plain data parallelism only, and EP, CP and TP reject it.

## Pipeline parallelism

DPO is precompute-only and text-only under `pipeline_parallel_size > 1`. No stage holds the whole model, so set `precompute_ref_log_probs: true` and pass no `ref_model`, with `ref_chosen_logps` / `ref_rejected_logps` already in the train and every eval split. The last stage re-implements `sigmoid`, `hinge` and `ipo`, alone or combined. Every other `loss_type` is refused (`aot`, `aot_unpaired` and `sft` couple the whole batch), and so are an `f_divergence_type` other than `reverse_kl`, `use_weighting`, `ld_alpha` and `compute_metrics`. [Rejected combinations](../../parallelism/pipeline-parallelism.md#rejected-combinations) lists the refusals every PP trainer shares, PEFT included.

## Vision-language

`dpo.py` trains a VLM checkpoint on image+text pairs. The model class follows the checkpoint and the data path follows the dataset, so text-only pairs on a natively multimodal model take the text pipeline, hub-shape normalization included.

An `images`/`image` column puts TRL into vision mode with `DataCollatorForVisionPreference`, except on a family that declares `refuses_trl_image_rows` (Nemotron-H), which is refused before the load. The trainer first shapes each image message pair to the contract ([Preference](../../data/dataset-formats.md#preference-dposmpo)). `tools_field` and `reasoning_effort_field` are refused because the vision render passes no `tools=` and reads a level only from TRL's own `chat_template_kwargs` column. A prefix-LM checkpoint (PaliGemma) is refused on image rows before the model load ([Modality support](../../reference/trainer-architecture.md#modality-support)), so train it on images with SFT or distillation.

Set `images_field: <column>` if the dataset stores images under a different name. The script renames it to `images`, the name TRL looks for, before the dispatch. If the splits do not have that column, the run raises during dataset preparation, after the policy and reference have loaded.

TRL rejects `precompute_ref_log_probs` on vision datasets, so under EP the vision reference is standard PEFT adapters or a frozen copy. TP rejects PEFT, which leaves the frozen copy.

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

- On a reference-model error with a live-sinks policy, set `use_peft: true`, or precompute under EP/TP. `beta: 0` does not help, since it changes the loss and not whether a reference loads.
- Under EP or TP, a host OOM while the frozen reference loads, or a CUDA OOM when the trainer places it, means the dense replica does not fit beside the sharded policy. Set `precompute_ref_log_probs: true`, or `use_peft: true` under EP (TP rejects PEFT).
- "Cannot resume precompute_ref_log_probs" means the checkpoint's `reference_logps.pt` is missing or lacks that split. Recover it with the one-step run [above](#resuming-a-precompute-run), or put the reference columns (computed on the base model) in the dataset. Bounded scoring does not accept supplied reference columns.
- "does not belong to this '`<split>`' dataset" on resume means the resumed data or reference settings differ from the saving run's (dataset, split, chat template, tokenizer, `max_length`, `truncation_mode`, `ld_alpha`). Resume with the saving run's data and settings, or regenerate the file with the one-step run [above](#resuming-a-precompute-run).
- "Regenerate the '`<split>`' reference log-probs for this run" on resume means the saved split was summed at another [log-prob precision](#log-prob-precision), which no setting selects. Run the one-step regeneration the message names.
- "Regenerate the '`<split>`' reference log-probs for this scorer" means the saved columns use a different scorer than the current run, in either direction. Run the one-step regeneration [above](#resuming-a-precompute-run) with the current scorer; the two scorers' columns cannot be mixed.
