# Direct Preference Optimization (DPO)

DPO fits the policy to pairwise preferences against a frozen reference model, with no reward model. Use it on `prompt` / `chosen` / `rejected` rows when a reference fits the budget; for the same data without one use [SMPO](smpo.md), for unpaired thumbs-up/down rows [KTO](kto.md).

Trainer `DistributedDPOTrainer`, script `scripts/training/preference/dpo.py` (text or VLM). EP, TP, ETP and [PP](#pipeline-parallelism) apply. CP does not, because TRL's loss path is not CP-aware ([matrix](../../reference/trainer-architecture.md#trainer-compatibility)).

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

`beta` scales the implicit-reward gap inside the loss (`0` flattens the objective), `max_length` truncates prompt + completion keeping the start, and `generation_max_prompt_length` caps prompts of the eval generation split only. Types and defaults: [DPOConfig](../../reference/configuration-reference.md#trl-trainer-configs) and [DPOScriptArguments](../../reference/configuration-reference.md#other-script-arguments).

`loss_type` takes TRL's losses ([values](../../reference/configuration-reference.md#trl-trainer-configs)), and a list combines several under `loss_weights` (unset: `1.0` each), so `[sigmoid, sft]` adds an SFT anchor to the preference term.

No training-side prompt cap exists, so a long prompt leaves its completion fewer tokens of `max_length`. Under `keep_start` a text row whose prompt fills `max_length` is dropped (a map-style split logs how many), and a shorter one trains on whatever completion is left, so filter long prompts in the dataset ([sequence length](../../reference/configuration-reference.md#sequence-length-caps-vs-generation-budgets)).

## Text rows

The script renders each row through the chat template to `prompt` / `chosen` / `rejected` strings, and the trainer tokenizes them as SMPO does (`tokenize_preference_row`) instead of on TRL's string path. Only the template writes special tokens, so a template that writes its own BOS (Gemma 3, LFM2, ZAYA1) starts the prompt with one. A completion takes the tokenizer's eos only where it ends on no terminator of the [resolved set](../../data/collators.md#eos-pad-and-the-response-template). TRL's path tokenizes with special tokens on, which writes a second BOS on those families. It also appends `eos_token` to every completion whose text does not end with it: a second terminator after `<|im_end|>\n` (Qwen3, Qwen3.5, LFM2), Gemma 3's `<end_of_turn>\n` or Gemma 4's `<turn|>\n`, and two more on ZAYA1.

Message rows handed to the trainer directly keep TRL's path. A text row needs a `prompt` column, which marks where its completions start, and a split without one is refused. A policy handed to the trainer as a model id takes the terminator set from that checkpoint's config and generation config. An iterable split tokenizes as a map-style one, lazily, and a split already holding `prompt_ids` / `chosen_ids` / `rejected_ids` is used as it is.

A `reference_logps.pt` saved from TRL's ids carries their digests, so on those families every saved split is a token-id mismatch on resume, handled as [Resuming a precompute run](#resuming-a-precompute-run) describes. Reference columns a dataset carries are checked against no ids, so compute them on the ids this trainer tokenizes.

## Log-prob precision

The trainer sums sequence log-probs in fp32. TRL's own `selective_log_softmax` keeps the per-token log-probs of bf16 logits in bf16, and sums them in bf16. At `|logp|` in [8192, 16384) that grid is 64 nats, so a long completion's margin carries tens of nats of rounding.

`TRLPreferenceMixin` (`halo/trainers/preference/trl_preference.py`) swaps that function out while TRL's loss and reference pass run. The replacement is a chunked fp32 log-softmax (`halo/kernels/logprobs.py`) that never builds a full fp32 `[B, T, V]` plane. TRL sums its output in fp32, so these are fp32:

- every loss term built on the sequence log-probs, and the `ld_alpha` split;
- the log-prob term of the WPO weights;
- the `logps/*` and `rewards/*` metrics.

Terms TRL takes from the logits directly keep TRL's precision: the `sft` loss type's cross-entropy, WPO's normalizer, and the `entropy`, `logits/*` and `mean_token_accuracy` metrics. Reference columns the dataset supplies keep the precision they were computed in.

Every run takes the fp32 path. The trainer turns TRL's `use_liger_kernel` off at construction: the flag selects TRL's chunked log-prob path, which refuses the router aux loss and skips the family's head transform. Liger kernels applied at load are unaffected.

### Bounded head scoring

`use_chunked_dpo_logprobs: true` scores the policy and precomputed reference from completion hidden states through the shared `HeadProjector.logprobs` and its bounded head kernel, without a full `[B, T, V]` logits plane. It applies the family's verified head transform inside the wrapped root forward, where FSDP2 holds the output head gathered. Sequence sums and reference columns stay fp32. Types and defaults: [DPOScriptArguments](../../reference/configuration-reference.md#other-script-arguments).

On CUDA, construction warms the reference and training scorer forms, including backward, after distributed wrapping. This avoids compiling the head kernels during the first optimizer step, including when a resume restores references without a sweep.

This path supports padded text full fine-tuning, `sigmoid` with `reverse_kl`, on Halo-managed dense FSDP2 or Qwen3-MoE EP2 with no active router aux loss. It requires `precompute_ref_log_probs`. TP, ETP, CP, PP, Accelerate-managed wrapping, DeepSpeed, quantized weights, adapters, multimodal composites, other losses, weighting, length reshaping and nonzero label smoothing are refused.

For Qwen3-MoE, set `moe_balancing: none` or `bias_update`; `auto` selects `aux_loss`, which this path cannot score.

Loss-only evaluation keeps rewards, log-probs, entropy and token counts; raw-logit metrics and `compute_metrics` are unavailable. Passing the trainer's held eval split explicitly reuses its already-scored columns. Externally supplied reference columns are refused because they carry no scorer identity: remove them and let this path sweep. Its sidecar records the scorer, and a resume cannot substitute a full-logits sidecar or vice versa. With a separate frozen reference, a mismatch triggers a fresh sweep; if the resumed policy is the only reference, use the regeneration procedure [below](#resuming-a-precompute-run).

## Reference model

Three shapes, decided by `load_reference_model_for_preference` (`halo/model_loading/parallel/frozen_models.py`):

- **PEFT** (`use_peft: true`) loads no second model. The script passes a LoRA config, so the reference is the base with the adapter disabled. A trainer built by hand around an already-wrapped `PeftModel` gets a frozen `ref` adapter copy instead.
- **EP / TP with `precompute_ref_log_probs: true`** loads no reference either. Log-probs come from the untrained policy before step 1, and a resume restores them from the checkpoint ([below](#resuming-a-precompute-run)).
- **A frozen copy** serves every other shape, precompute on plain data parallelism included. It mirrors the policy load (same revision, attention validator, sink policy) and stays resident for the run.

The frozen copy is never parallelized. Under EP or TP that makes it a whole dense replica on every rank, experts included, run through the model's own MoE forward. Its log-probs match the policy's up to kernel numerics, so it loads, with a warning about its memory: precompute scores the same reference once and is both exact and cheaper, and PEFT avoids it too. TP rejects PEFT, leaving precompute or the frozen copy. Expert-only native EP LoRA needs precompute: with no `PeftModel` nothing switches the adapters off. A mixed attention + expert adapter keeps the implicit reference, since `disable_adapter()` drops the expert adapters too.

A reference model whose attention sinks differ from the policy's is refused in every mode, single GPU included. The script's frozen copy takes the policy's `reset_sinks`, so it passes with live sinks (`reset_sinks: false`) too. A reference TRL builds itself neutralizes nothing, and GPT-OSS's default attention (eager) applies its pretrained sinks, so it is refused beside neutralized ones (`reset_sinks: true`, the default).

### Resuming a precompute run

TRL's constructor only records each split, and the sweep runs at the end of the trainer's `__init__`, after the parallel-mode wrap. It then computes at the training forward's dtype: unwrapped, fp32 masters would reach DeepEP's combine as fp32. It scores the policy when no separate reference exists, and every rank attaches the gathered columns in memory, so per-node storage needs no shared cache file.

A [Path-B resume](../../reference/checkpoints.md#resuming-training) builds the policy from the checkpoint before that, so a sweep there would score the trained weights and zero every log-ratio. Every checkpoint of a sweeping run therefore carries the columns in `reference_logps.pt`: one entry per split (`train`, then each eval dataset by name) with its row count, a digest of each token-id column the reference read, and the settings that shape the values (`max_length` and the [log-prob precision](#log-prob-precision), plus `truncation_mode` and `ld_alpha` for DPO). The script hands the trainer the resume checkpoint, and the shared lifecycle attaches the saved columns instead of sweeping (`halo/trainers/reference_logps.py`).

- When the policy was built from the checkpoint's weights and no separate reference exists, a split with no saved entry raises, and so does one whose row count, token ids, settings or columns (a KL column the run's KTO loss needs) differ from the run's. Any other resume (an adapter or merge-on-save checkpoint builds the policy from the base; a frozen reference copy) sweeps untrained weights for such a split and proceeds.
- A split whose settings record another log-prob precision, or none, is such a mismatch: its values carry that precision's rounding. The refusal names the one-step regeneration below.
- Splits the resumed run does not precompute (an eval dataset switched off) ride unchanged into its checkpoints, for a later resume that uses them again.
- To give a checkpoint without the file one, run the same config for one step from the base into a scratch directory outside the run's `output_dir`, whose rotation could otherwise delete the checkpoint (`--output_dir=<scratch> --max_steps=1 --save_strategy=steps --save_steps=1 --save_only_model=true --resume_from_checkpoint=null`; the refusal names a scratch path), and copy its `checkpoint-1/reference_logps.pt` into the checkpoint, on every node when checkpoints are node-local; the resume validates it like its own. A checkpoint whose save stopped before the file can take the previous checkpoint's copy, which holds the same values.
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

Under `pipeline_parallel_size > 1` DPO is precompute-only and text-only: no stage holds the whole model, so set `precompute_ref_log_probs: true` with `ref_chosen_logps` / `ref_rejected_logps` already in the train and every eval split, and pass no `ref_model`. The last stage re-implements `sigmoid`, `hinge` and `ipo`, alone or combined; every other `loss_type` is refused (`aot`, `aot_unpaired` and `sft` couple the whole batch), as are an `f_divergence_type` other than `reverse_kl`, `use_weighting`, `ld_alpha` and `compute_metrics`. The refusals every PP trainer shares, PEFT included: [Rejected combinations](../../parallelism/pipeline-parallelism.md#rejected-combinations).

## Vision-language

`dpo.py` trains a VLM checkpoint on image+text pairs. The model class follows the checkpoint, the data path follows the **dataset**: text-only pairs on a natively multimodal model take the text pipeline, hub-shape normalization included.

An `images`/`image` column puts TRL in vision mode with `DataCollatorForVisionPreference`, except on a family declaring `refuses_trl_image_rows` (Nemotron-H), refused before the load. The trainer first shapes each image message pair to the contract ([Preference](../../data/dataset-formats.md#preference-dposmpo)). `tools_field` and `reasoning_effort_field` are refused: the vision render passes no `tools=` and reads a level only from TRL's own `chat_template_kwargs` column. A prefix-LM checkpoint (PaliGemma) is refused on image rows before the model load ([Modality support](../../reference/trainer-architecture.md#modality-support)); train it on images with SFT or distillation.

Set `images_field: <column>` when the dataset stores images under another name. The script renames it to `images`, the spelling TRL probes for, before the dispatch. A name the splits do not carry raises at dataset preparation, after the policy and the reference have loaded.

TRL rejects `precompute_ref_log_probs` on vision datasets, so under EP the vision reference is standard PEFT adapters or a frozen copy, and under TP, where PEFT is rejected, a frozen copy.

## Testing a setup

```bash
torchrun --nproc_per_node=2 scripts/training/preference/dpo.py <config> \
    --max_steps=5 --save_strategy=no --report_to=none
```

Covering tests:

- `pytest tests/cpu/trainers -m cpu`
- `tests/gpu/trainers/preference/test_dpo.py`, `test_dpo_vlm.py` and `test_pref_ep_expert_lora_reference.py`
- bounded scoring: `tests/cpu/trainers/test_chunked_dpo.py`; dense DP2 and Qwen3-MoE EP2 token scores, references, every parameter gradient, two SGD updates and a zero-target rank against a full FP32 head in `tests/gpu/trainers/preference/test_dpo_chunked_equivalence.py` (dense FP32 masters with FP32 or BF16 compute; ordinary BF16 EP parameters); train, eval, save, resume and stock HF export in `test_dpo_chunked_lifecycle.py` beside it
- pipeline parallelism on precomputed reference log-probs: `tests/gpu/parallelism/pp/test_pp_preference_precompute.py --trainer dpo`, and its save, exact resume and export: `test_pp_trainer_checkpoints.py --trainer dpo`
- precompute resume, over `tests/common/preference_precompute_e2e.py`: `tests/gpu/parallelism/ep/test_ep_preference_precompute_resume.py` (Qwen3-MoE and the dense model in the core tier; every other EP family, with TP and EP+TP where its attention has a TP plan, EP+ETP on four ranks for every EP family whose spec admits expert TP, and Qwen3-MoE on `moe_backend: mok` at EP 4, its token budget derived from the DPO config, with and without attention LoRA, in the full tier)

## What to watch

| Signal | Reading |
|---|---|
| `rewards/accuracies` | Share of pairs scoring chosen above rejected (chance is 0.5) |
| `rewards/margins` | `beta ×` the log-ratio gap; rises as pairs separate |
| `logps/chosen`, `logps/rejected` | Both falling together is log-prob collapse: lower the LR, raise `beta`, or add `sft` |

Failure signatures:

- A reference-model raise on a live-sinks policy: set `use_peft: true`, or precompute under EP/TP. `beta: 0` does not help, since it changes the loss and not whether a reference loads.
- A host OOM while the frozen reference loads, or a CUDA OOM when the trainer places it, under EP or TP: the dense replica does not fit beside the sharded policy. Set `precompute_ref_log_probs: true`, or `use_peft: true` under EP (TP rejects PEFT).
- "Cannot resume precompute_ref_log_probs" means the checkpoint's `reference_logps.pt` is missing or lacks that split. Recover it with the one-step run [above](#resuming-a-precompute-run), or put the reference columns (computed on the base model) in the dataset. Bounded scoring does not accept supplied reference columns.
- "does not belong to this '`<split>`' dataset" on resume means the resumed data or reference settings differ from the saving run's (dataset, split, chat template, tokenizer, `max_length`, `truncation_mode`, `ld_alpha`). Resume with the saving run's data and settings, or regenerate the file with the one-step run [above](#resuming-a-precompute-run).
- "Regenerate the '`<split>`' reference log-probs for this run" on resume means the saved split was summed at another [log-prob precision](#log-prob-precision), which no setting selects. Run the one-step regeneration the message names.
- "Regenerate the '`<split>`' reference log-probs for this scorer" means the saved columns use a different scorer than the current run, in either direction. Run the one-step regeneration [above](#resuming-a-precompute-run) with the current scorer; the two scorers' columns cannot be mixed.
