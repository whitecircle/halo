# Trainer Architecture

All distributed trainers inherit from `DistributedTrainerMixin` (`halo/trainers/distributed_trainer.py`).
It sits next to a base trainer class (`SFTTrainer`, `Trainer`, `GRPOTrainer`), overrides the methods that
are sensitive to the parallelism and delegates the rest. The mixin's own module contains the construction
(`_init_distributed_config`), the post-wrap orchestration (`_configure_distributed_modes`), the HF
overrides (`training_step`, `prediction_step`, `log`, `create_optimizer`, `get_total_train_batch_size`,
`_move_model_to_device`) and the reference-model hooks. The remaining logic is split into modules by
concern:

| Module | Owns |
|---|---|
| `construction/accelerator.py` | `AcceleratorMixin`: the plain `Accelerator` on the mixin-managed path (`build_plain_accelerator`, no DDP wrapping) and the training loop's no-wrap `prepare`; `accelerate_manages_fsdp` / `accelerate_manages_ddp` say when an `accelerate launch` owns the wrap |
| `construction/optimizer_selection.py` | `resolve_bf16_optimizer` and `build_optimizer` ([below](#optimizer-construction)) |
| `construction/training_args_overrides.py` | The TRL/HF `TrainingArguments` fields Halo writes or reads before or around the TRL/HF constructor: `align_save_on_each_node`, `disable_trl_liger`, `keep_all_dataset_columns`, `uses_evaluation` |
| `construction/ctor_slots.py` | Positional ctor slots of a TRL/HF base, read off its installed signature (`resolve_ctor_positions`, `get_ctor_arg`, `get_ctor_config`, `get_ctor_model_and_config`) |
| `loop/checkpointing.py` | `CheckpointingMixin`: save / resume over an explicit `CheckpointContext`, the LR-scheduler and router-balancing-bias sidecars and a per-trainer sidecar hook |
| `loop/dataloaders.py` | `DataParallelLoaderMixin`: the parallelism-aware DP-sharded train / eval / test loaders and the pre-sharded length equalization |
| `loop/evaluation.py` | `EvaluationMixin`: `evaluate` / `evaluation_loop`, the unequal-batch escape hatch, the DP-scoped evaluation gather and the final round's padding cut (`eval_split_rows`) |
| `metrics/token_metrics.py` | `TokenMetricsMixin`: the loss-token counter behind `num_unmasked_output_tokens_seen`, HF's input-token count (`include_num_input_tokens_seen: all`), the per-document attention-work accumulator that the MFU attention term reads, HF's `total_flos` estimate, and `effective_loss_mask`. Both token counts are summed on the device and then over the world in one all-reduce per log; `count_attended_tokens` counts the input tokens as attended tokens. The input tokens are also summed before each save and at each step the [EfficiencyCallback](../training-methods/callbacks.md#efficiencycallback) measures, where the step's data-wait seconds are included in the same all-reduce. That wait is the host time of every `next` the train loop makes, timed in `NonFiniteStepGuardMixin.get_batch_samples`, the one seam every trainer draws its window through. `total_flos` walks its parameter count once per model, and is summed in the log's all-reduce and on its own at a save and at the end of training (`store_flos`) |
| `parallelism/mode_setup.py` | `ModeSetupMixin`: the mode ladder (`_wrap_for_parallel_mode`), every per-mode FSDP2 wrap and the QLoRA sync install, `_fsdp_excluded_params`, the CP wrapper adoption, `reject_unsynced_trainable_params` (COLLECTIVE) |
| `parallelism/ep_layers.py` | `EPLayersMixin`: the model's EP layers (`_ep_layers()`), their parameter-id sets (one `_param_id_caches` store, cleared after the wrap), EP-safe gradient checkpointing; `resolve_use_reentrant`, and `apply_checkpointing_args`, which writes the checkpoint kwargs under both `gradient_checkpointing*` and `activation_checkpointing*` |
| `parallelism/grad_sync.py` | `GradientSyncMixin`: the grad-accum window, the QLoRA / deferred-EP / TP-replicated grad sweeps and their step-pre-hooks |
| `parallelism/grad_clipping.py` | `GradientClippingMixin`: the EP / TP / QLoRA `clip_grad_norm_` replacements and the EP/DTensor-aware global norm they reduce; `pp_clip_grad_norm` and the clip primitives |
| `parallelism/pipeline_trainer.py` | `PipelineTrainerMixin`: the PP split, setup, schedule-driven step and eval, inert unless `pp_size > 1` |
| `parallelism/tp_leader.py` | `TPLeaderBroadcastMixin`: object and tensor broadcasts from the TP/ETP-group leader (the GRPO generation paths) |
| `loop/step_guard.py` | `NonFiniteStepGuardMixin`: the optimizer step a non-finite global gradient norm would take, skipped or raised on ([Non-finite steps](#non-finite-steps)) |
| `construction/trainer_rules.py`, `parallelism/pipeline_rules.py`, `parallelism/adapter_rules.py` | Every construction refusal as a pure `reject_*` over explicit inputs; `pipeline_rules.py` holds the PP ones, and the adapter rules cover LoRA, PEFT and native expert LoRA under the parallelism modes |

Each mixin is a class because it reads live trainer state, but the methods a test or a caller calls
as `DistributedTrainerMixin.<name>` still resolve through the MRO as usual. The zero-arg `super()`
calls in the HF overrides (the checkpoint methods, `evaluate`, `create_accelerator_and_postprocess`,
`_inner_training_loop`) must reach the base Trainer, and
`tests/cpu/trainers/test_mixin_composition.py` fails if a sibling base intercepts one.

Three mixins in `halo/trainers/` are not part of that composition. The first is `StoredMetricsMixin`
(`metrics/stored_metrics.py`), which SMPO, teacher and self distillation, and SDPG mix in directly for
buffered per-step metric logging. Its `log` reports the row-weighted world mean of each metric through one
`WorldMetrics` flush per call, and ranks that stored different keys raise on every rank.
`store_metrics(..., rows=n)` weights a value by the real rows it averages. Every eval store passes
`rows=eval_split_rows(n)` (pairs for SMPO) and computes its values over those rows. The distillation and SDPG
trainers do this through `store_batch_metrics`, which gives a train micro-batch a weight of 1. The eval losses
read the same rows, except for SDPG's GRPO term, which TRL computes over the whole batch.

TRL's DPO, KTO and reward trainers log through their own `_metrics` and accelerate's gather instead, so their
eval metrics keep the final round's padding. They also keep TRL's loss call and its metric reductions, which
gather each metric across the world and read it back to the host for every micro-batch. That is about 15
gathers for DPO, 14 for KTO and 4 for reward. TRL's GRPO loss, which online and async GRPO and SDPG run, has
about 8 reductions per micro-batch. The added latency grows with the rank count. SFT and the trainers that mix
in `StoredMetricsMixin` fold theirs once per log.

The offline GRPO trainer, the embedding trainer, and the online and async GRPO trainers keep their own
`log`. The offline GRPO trainer reads the train/eval bucket off `model.training`, where the mixin
tests `"loss" in logs`. The embedding trainer puts its eval metrics in `output.metrics` for best-model
tracking. Its `eval_embed/*` values are row-weighted world means. They are reduced inside `evaluation_loop`,
because transformers compares checkpoints on every rank, and they count the repeated rows of a padded final
round ([Embedding](../training-methods/embedding.md#what-to-watch)). The two on-policy trainers decouple the
completions table from the metric drain.

`WorldMetrics` (`metrics/world_metrics.py`) is the one cross-rank metric accumulator. `StoredMetricsMixin`,
the SFT loss metrics, the embedding trainer's eval metrics, offline GRPO's sign metrics and the GRPO step and
rollout metrics all record rank-local sums into it. A flush folds each column where it was recorded (a tensor's on its device, using the same
arithmetic Python's `sum`, `max` and `min` use on a list), then reduces over the `(key, kind)` layout the
ranks agreed on last. A single float64 SUM all-reduce carries each rank's fit verdict, the keys it holds and
the summed columns. A single MAX all-reduce carries the maxes and negated mins. One host read brings both
back. The number and width of these reductions and their host work do not grow with the rank count.

One object gather is used instead in three cases: when a key is outside the layout, when ranks hold different keys under
a key check, and for the raw values of a `percentile`. At the first flush every key is outside the layout, and later so
is a key behind a data-dependent gate when a rank first reaches it. The gather's host work does grow with the rank count
on NCCL, and the next flush reuses the union. The async GRPO rollout metrics run that gather every round for
`episode/generation_tokens_p90`. `world_sums` is the one-shot form for a value read outside a window (the trust-region
breaker, the KL clamp fraction, the prefetch and routing-replay counters, the token counters).

`ModeSetupMixin` dispatches on method, not on mode string. The mode ladder (`_wrap_for_parallel_mode`) calls
`_apply_ep_fsdp2`, `_apply_cp_fsdp2` and `_apply_ep_tp_fsdp2` directly. The EP path derives the FSDP
ignored-module set in a single module-tree walk and passes it to `_apply_ep_aware_dp_fsdp2`.

`TRLDatasetPrepMixin` (`trl_dataset_prep.py`) is mixed into DPO, KTO and the reward trainer directly, ahead
of TRL, and runs TRL's dataset preparation once per filesystem scope
([Filesystem handling](../data/filesystem-handling.md)). DPO takes this path for message rows only and
tokenizes its rendered text rows itself ([DPO → Text rows](../training-methods/preference/dpo.md#text-rows)).

`ReferenceLogpsMixin` (`reference_logps.py`) is mixed in by DPO/KTO precompute and offline GRPO. It
handles reference identity checks, resume attachment and atomic sidecar persistence, while each
trainer is responsible for its own score payload and sweep
([Checkpoints](checkpoints.md#what-gets-saved)). Both record the log-prob precision each split was
scored in (`LOGPROB_PRECISION_KEY`;
[DPO](../training-methods/preference/dpo.md#resuming-a-precompute-run),
[offline GRPO](../training-methods/grpo/offline.md#reference-model)).

DPO and KTO share a `TRLPreferenceMixin` (`preference/trl_preference.py`), placed before their distributed and TRL
bases. It runs their construction, rebinds TRL's log-prob functions to fp32 ones, and runs the reference sweep on the DP
axis. Construction disables TRL's Liger path, sets up the reference resume and the distributed config, runs the
reference gates, and skips TRL's construction-time reference hash. Because the mixin comes before
`DistributedTrainerMixin`, its sidecar hook wins over the checkpointing default, and because it comes before the TRL
base, its rebinds wrap TRL's loss and reference pass. A subclass declares `REFERENCE_COLUMNS` and its Liger reason;
`CTOR_POSITIONS` is derived from the TRL base's signature per subclass. The construction refusals for SMPO, DPO and KTO
are pure functions in `preference/preference_rules.py`. DPO's opt-in `ChunkedDPOScoringMixin` precedes this mixin and
replaces policy and reference scoring inside the wrapped root forward, while the shared reference lifecycle stays
unchanged ([bounded head scoring](../training-methods/preference/dpo.md#bounded-head-scoring)). Offline GRPO's
`reference_cache.py` streams current-batch scores to filesystem-aware writers and maps the ordered ragged token values;
its reference mixin attaches those buffers without repacking them
([Reference model](../training-methods/grpo/offline.md#reference-model)).

## Trainer compatibility

| Trainer | Base Class | CP | PP |
|---------|-----------|:--:|:--:|
| `DistributedSFTTrainer` | `SFTTrainer` | Yes | Yes |
| `SMPOTrainer` | `Trainer` | Yes | Yes (no VLM / `padding_free` / clip percentile / PEFT) |
| `OfflineGRPOTrainer` | `Trainer` | Yes (full fine-tuning) | Yes (full fine-tuning, bounded prompt and completion lengths, no chunked log-probs; `kl_beta > 0` via a construction-time reference sweep) |
| `DistributedDPOTrainer` | `DPOTrainer` | No | Yes (precompute-only; `sigmoid`/`hinge`/`ipo`) |
| `DistributedKTOTrainer` | `KTOTrainer` | No | Yes (`apo_zero_unpaired`, precompute-only) |
| `DistributedRewardTrainer` | `RewardTrainer` | No | Yes |
| `ClassificationTrainer` | `Trainer` | No | Yes |
| `DistributedOnlineGRPOTrainer` | `GRPOTrainer` | No | No |
| `DistributedSDPGTrainer` | `DistributedOnlineGRPOTrainer` | No | No |
| `DistributedAsyncEnvironmentalGRPOTrainer` | `GRPOTrainer` | No | No |
| `DistributedTeacherDistillationTrainer` | `Trainer` | No | No |
| `DistributedSelfDistillationTrainer` | `DistributedSFTTrainer` | No | No |
| `EmbeddingTrainer` | `SentenceTransformerTrainer` | No | No |

No trainer refuses EP, TP or ETP. GPU rows run all three under SFT, DPO, offline, online and async GRPO, SDPG, reward, classification, SMPO and teacher and self distillation; KTO and embedding are verified under EP and TP. A trainer marked **No** for PP is refused at config time, see [Pipeline Parallelism](../parallelism/pipeline-parallelism.md). `DistributedSDPGTrainer` declares its teacher prompt as a second entry of `ROUND_PROMPT_ROWS`, so the round's rank balance carries it.

A trainer declares its capabilities as public class constants on `DistributedTrainerMixin`.
`SUPPORTS_CP` and `PP_REFUSAL` are read by `reject_undeclared_axes(cp_size=, pp_size=)`, which
`parallelism_config_from_args` runs before any model is loaded and `_init_distributed_config` runs
again when the trainer is constructed. `SUPPORTS_HYBRID_CP` is read by `reject_hybrid_cp_training`
on the concrete trainer class:

| ClassVar | Default | Meaning |
|---|---|---|
| `SUPPORTS_CP` | `False` | CP admitted |
| `SUPPORTS_TP_LORA` | `False` | native PEFT LoRA under pure TP with DP=1 admitted only by dense SFT; subclasses must declare their own support |
| `SUPPORTS_HYBRID_CP` | `False` | dense hybrid CP admitted only when declared on the concrete SFT trainer; subclasses must opt in separately ([restrictions](../parallelism/context-parallelism.md#dense-hybrid-sft)) |
| `PP_REFUSAL` | a generic refusal | the mechanism the PP refusal names; `None` where PP is supported |
| `FORWARD_ROWS_PER_EXAMPLE` | `1` | rows one model call carries per example (`2` for the chosen ⧺ rejected concat of DPO, SMPO and the BT reward trainer); the EP dispatch-ceiling gate multiplies by it |
| `GENERATION_SHAPED_ROWS` | `False` | rows come from generation, so the config has no `max_length`: the EP dispatch-ceiling gate takes the row length from `declared_row_length` (online and async GRPO, SDPG) |
| `SUPPORTS_LOWP_PRECISION` | `False` | the `lowp_*` knobs apply (SFT, and teacher distillation on the student) |
| `SUPPORTS_NATIVE_LOWP` | `False` | `lowp_backend: native` applies (SFT) |
| `POLICY_GRADIENT_LOSS` | `False` | the loss runs outside the forward with no labels (the GRPO family): it never adds the router aux loss, and an applied Liger FLCE draws a warning |
| `SYNCS_TO_EXTERNAL_GENERATOR` | `False` | on-policy RL that syncs weights to a rollout engine (online and async GRPO, SDPG) |
| `ROUTER_AUX_LOSS_ADDED_BY` | `None` | what adds the router aux loss: `"model_forward"` (SFT's `labels` forward), `"trl_loss"` (DPO, KTO; TRL is handed the balancing mode's coefficient, every other trainer `0.0`), or nothing, where `moe_balancing: aux_loss` is refused and `auto` turns the router logits back off |
| `LOSS_IS_OWN_MEAN` | `False` | `compute_loss` normalizes its own loss, so HF keeps its `/gradient_accumulation_steps` division and applies none of its loss-kwargs scaling ([below](#training-loop-integration)) |
| `REFERENCE_ALTERNATIVES` | the preference text | the trainer's way around holding a frozen reference, named by every reference warning and refusal |

The refusal messages are
`<Trainer> does not support Context Parallelism (CP). Use Expert Parallelism (EP) and/or Tensor Parallelism (TP) instead, or remove context_parallel_size.`
and
`<Trainer> does not support Pipeline Parallelism (PP): <PP_REFUSAL>. Use ... or remove pipeline_parallel_size.`

Each trainer that refuses PP declares its own `PP_REFUSAL` text.

**CP** is only supported when the loss can be computed from a sequence chunk. All other trainers keep
the default `SUPPORTS_CP = False`.

The reason CP is not supported depends on the trainer:

- Async GRPO with Environments uses `logits_to_keep`.
- DPO and KTO require global log-probability sums.
- Classification, reward and embedding pool over the full sequence.
- Distillation wraps two models.
- Self distillation, SDPG and online GRPO run a rollout or privileged-teacher sequence of a separate
  length.

Offline GRPO runs the chunked head over boundary-aligned local hidden states, and reduces its token objective
across CP with the shared autograd SUM. Its CP path rejects adapters. Its
[full-FT reference](../training-methods/grpo/offline.md#reference-model) is persisted so that a resume does
not recompute it from trained weights.

**PP** requires a single-forward objective on the logits of one stage. The conditions in the rows above are
checked in the constructor and are not class attributes.

`PipelineTrainerMixin._split_pipeline_stage` rejects the same general blockers on every trainer
(`halo/trainers/parallelism/pipeline_rules.py`): an unset `max_length`, `save_sharded_ep`, reentrant gradient
checkpointing, `peft_config` or a model that is already PEFT-wrapped (a `PeftModel`, or a model with PEFT
tuner layers), TRL's `activation_offloading`, `torch_compile`, image-bearing data on a multimodal checkpoint,
an eval batch size different from train, and `push_to_hub` on a per-node output filesystem across nodes.
Padding-free collation is also rejected, but at the collator wrap, because the flattened width varies every
step. Packing is allowed at one packed row per microbatch, except on a model whose sequence mixers do not read
document boundaries ([PP packing](../parallelism/pipeline-parallelism.md#packing)).

The preference and offline-GRPO wrappers have extra refusals of their own, which are also in
`pipeline_rules.py` and go through the `_reject_unsupported_pp_options` hook or the wrapper's own gate.
These cover a live `ref_model`, missing precomputed reference columns, and `compute_metrics` (no PP
reduction reproduces their non-PP prediction convention). Later, the model split
(`halo/distributed/pipeline_parallel/model_rules.py`) rejects a tied-embedding checkpoint, live MTP tail
layers, a family that is refused or not registered in `PP_FAMILY_SPECS`, and aux-loss MoE balancing. See
[Pipeline Parallelism](../parallelism/pipeline-parallelism.md).

## Modality support

The way modality is routed differs by method. The SFT, SMPO, DPO, reward modeling, offline GRPO and
distillation scripts route on the run (`is_vlm_run_across_ranks`). The VLM data path requires a multimodal
checkpoint and declared image data. Text-only rows on a natively multimodal model (Qwen3.5/3.6, Gemma 4,
Inkling) therefore go through the text path, and packing is available (see
[declaration rules](../data/dataset-formats.md#sft-vlm)).

KTO's data path depends on the dataset (TRL's own column probe), as `scripts/training/preference/kto.py` says.

The model class always follows the checkpoint. For SFT, DPO, KTO, SMPO and distillation, the processing class
is loaded according to the rule in [SFT — VLMs](../training-methods/sft.md#vision-language-models). For reward
modeling and offline GRPO, the processor is loaded only for an image run.

| Method | Vision | Notes |
|---|---|---|
| SFT | Yes | Conversation-embedded images or an `images_field` column; packing/padding-free rejected on the VLM path; CP is text-only (the CP wrapper raises on a batch carrying `pixel_values`). See [SFT — VLMs](../training-methods/sft.md#vision-language-models) |
| DPO / KTO | Yes | `images`/`image` column routes to TRL's vision collators. Vision excludes `precompute_ref_log_probs`, so EP vision DPO takes standard-PEFT adapters or a frozen copy. A family whose frozen copy does not fit declares `refuses_trl_image_rows` and is refused before the load (Nemotron-H). Refused on a prefix-LM checkpoint (PaliGemma) before the model load (`reject_prefix_lm_image_preference`): the collators mark no completion as its causal suffix, and TRL's calls the PaliGemma processor without images |
| SMPO | Yes | `DataCollatorForVLMSMPO` processes images at collation; CP and padding-free are text-only; a prefix-LM checkpoint (PaliGemma) is refused as for DPO. See [SMPO — VLMs](../training-methods/preference/smpo.md) |
| Teacher distillation | Yes | Student and teacher share the processor's vision geometry; over-length rows pre-filtered; `uld` and `uld_hybrid` refuse an image run ([Cross-tokenizer](../training-methods/distillation/teacher-distillation.md#cross-tokenizer)) |
| Self-distillation (SDPG offline) | Yes | Privileged hint appended to the last user turn; teacher branch fails loud on overflow |
| Reward | Yes, on score-headed families | `DataCollatorForVLMPreference` expands images into the shared prompt at collation. Refused before the load on a multimodal family with no sequence-classification head. See [Reward — VLMs](../training-methods/reward-modeling.md#vision-language) |
| Classification | No | Same head roster as reward modeling, but the classification script has no vision data path; multimodal architectures still train on text |
| Offline GRPO | Yes | Images in the prompt only; each group's prompt is expanded at map time and an over-budget group dropped. CP, PP and a prefix-LM checkpoint (PaliGemma) are refused before the model load. See [Offline GRPO — Images](../training-methods/grpo/offline.md#images) |
| GRPO (online / async) | No | Text rollouts |
| Embedding | No | Text towers only |

All of these methods use the same data contract. Conversations have typed content parts
(`{"type": "text" | "image", ...}`). Each modality has its own top-level column, which is injected
into the conversation at map time, and the model's processor expands the placeholders. Media is
extracted based on the part type. To add support for a new modality, add a part type and a column
field.

## Lifecycle

```python
# Slots of the base the *args are forwarded to, read off its installed signature.
_CTOR_POSITIONS = resolve_ctor_positions(SomeBaseTrainer, "model", "args")


class MyDistributedTrainer(DistributedTrainerMixin, SomeBaseTrainer):
    SUPPORTS_CP = True  # declare only what differs from the mixin's defaults
    PP_REFUSAL = "the loss couples the whole batch, which no pipeline microbatch sees"

    def __init__(self, *args, **kwargs):
        # Extract the parallelism kwargs; a positional model/config is read through the table.
        kwargs = self._init_distributed_config(kwargs, ctor_args=args, ctor_positions=_CTOR_POSITIONS)
        super().__init__(*args, **kwargs)    # base init: accelerator, model, optimizer
        self._configure_distributed_modes()  # apply parallelism after the model exists
```

**`_init_distributed_config(kwargs, training_args=None, ctor_args=(), ctor_positions=None, **explicit)`**
removes Halo's own kwargs before the base trainer sees them. `parallelism_config` is expected to be a
`ParallelismConfig`, and if it is `None`, a `ValueError` is raised. The others are the checkpoint knobs
`save_sharded_ep`, `save_max_shard_size` and `allow_optimizer_warm_restart`, `max_consecutive_nonfinite_steps`
(the limit of the [step guard](#non-finite-steps)), `moe_balancing`, `dataset_presharded` and
`bf16_optimizer`.

After that, `_apply_training_args_overrides` runs. The mixin owns sharding, so it sets `fsdp = ""` on the
training args. It also gives the router aux-loss coefficient to TRL, and reconciles `save_on_each_node`, the
Liger config and the GC `use_reentrant` kwarg with the requested mode and the model
([reentrant rule](../optimization/flash-attention.md#usage)).

Finally, `_init_distributed_config` runs the construction refusals (`reject_undeclared_axes`,
`reject_pp_named_optimizer`, `reject_custom_parallelism_under_accelerate`, the determinism gates) and the PP
split. The bundle that every entry script passes is `distributed_trainer_kwargs`
(`halo/entrypoints/script.py`).

A trainer that forwards `**kwargs` calls it as above. SMPO, Classification, offline GRPO and teacher
distillation name those parameters in their `__init__` and pass them through `**explicit` instead. If a value
comes in both ways, the kwargs-style one takes precedence over the explicit one.

By default, the model and `training_args` are the ctor's `model` / `args`, which come from `kwargs` or, if
they were passed as positionals, from their slots in `ctor_positions` (positionals without the table raise).
Online and async GRPO resolve the training args first and also pass `training_args=`. The `config` of a
`SentenceTransformer` is its backbone's, so `EmbeddingTrainer` passes a synthetic
`{"model": model, "args": args}`.

`ParallelismConfig` validates the combination and exposes a set of mode-flag properties: `has_ep_group`,
`is_cp_mode`, `is_tp_mode`, `is_expert_tp_mode` and `is_pp_mode`. `has_ep_group` is `ep_group_size > 1`,
which includes both EP and pure ETP.

**`create_accelerator_and_postprocess()`** (`AcceleratorMixin`) is overridden during base init, but only on
the custom path. If `_needs_custom_accelerator()` is false, then it delegates to the base.
`build_plain_accelerator` sets bf16/fp16 autocast. It does not wrap the model in DDP, because gradient
synchronization is done manually, and it sets `gradient_accumulation_steps=1`, because the Trainer drives
accumulation.

The fp32 logits upcast can cost many GB at long sequence, so on both paths the trainer clears
`accelerator.native_amp`, which removes it. Under `fp16`, `native_amp` stays, since there it also gates
GradScaler unscaling and clearing it would clip and step on scaled gradients.

**`_configure_distributed_modes()`** undoes the changes TRL makes at construction time
(`_restore_trl_overrides`) and runs the pre-wrap gates (adapters under TP, inert router logits,
`load_best_model_at_end`). It then aligns the PEFT and fp32-master dtypes and wraps the model. After the wrap
it runs the post-wrap gates (`reject_unsynced_trainable_params`, the expert-LoRA rules), and then the installs
(`_configure_wrapped_model`).

The wrap is `ModeSetupMixin._wrap_for_parallel_mode()`, which dispatches on the mode flags in this order:

```text
is_pp_mode                 -> _configure_pipeline_parallel()  # stage-scoped (EP-aware) FSDP, runner, clip
has_ep_group + TP          -> EP clip, loader mesh, EP+TP FSDP2
has_ep_group + CP          -> adopt the CP wrapper, EP clip, EP FSDP2
is_cp_mode                 -> adopt the CP wrapper, CP FSDP2
is_tp_mode                 -> _apply_tp_fsdp2() + TP clip     # FSDP2 on the DP axis (TP applied at load)
has_ep_group, or EP layers -> EP clip, EP FSDP2               # EP, pure ETP, EP+ETP, grouped-GEMM ep1
accelerate-managed         -> accelerate FSDP / DDP           # refuses EP layers
else                       -> plain DP FSDP2 (QLoRA: the DP sweep)
```

TP and CP come before the EP branch, because `use_grouped_gemm` defaults to True even for a dense model. If
they didn't, a TP-only dense model would fall through to the EP branch and get the wrong DP size.

If the config doesn't declare a model's EP layers, then the EP branch only takes the model if you are not
using `accelerate launch`. So if you are using `accelerate launch`, a dense model is never moved to the
mixin's FSDP2, and an MoE whose experts are already wrapped raises.

The EP branch also patches gradient clipping and installs the EP gradient sync, which applies FSDP2 with EP
modules in `ignored_params`, except when FSDP2 manages the experts (see
[Gradient synchronization](#gradient-synchronization)).

CP requires the model to already be a `UlyssesModel`, wrapped at load time (`require_ulysses_model`).

FSDP2 (`fully_shard`, `reshard_after_forward` from `fsdp_reshard_after_forward`) is used for the non-EP
gradient sync when DP > 1. With pure TP or EP+TP at DP=1, the wrap is skipped entirely. The wrap excludes
frozen parameters of a dtype that no trainable parameter has, and raises if it would exclude a trainable
parameter that nothing else syncs (see
[Data Parallelism](../parallelism/data-parallelism.md#fsdp2-strategy-by-mode)).

QLoRA does not use FSDP2 on the plain-DP path or the CP path. That is because `fully_shard` cannot wrap
bnb's `Params4bit`, which are not floating point.

Instead of installing per-parameter hooks, which would fire per rank and thus hang a job whose microbatch
touches different adapters on each rank, `_install_qlora_grad_sync` sets a flag.

It also gives every floating-point parameter the copy from rank 0. The sync only averages gradients, and
without this the adapters that the ranks drew from their own RNG streams would stay apart for the whole
run.

The sync is a single bucketed all-reduce over all the trainable gradients, done once per optimizer step. It
uses a gradient-presence mask to agree on the membership, so that no rank reduces alone. It runs before the
clip, because otherwise each rank would clip by its own coefficient. A step-pre-hook runs it for a step
that does not reach the clip.

## Parallelism modes

| Mode | DP effect | Gradient sync | Model loader |
|------|-----------|---------------|--------------|
| EP | none (orthogonal) | non-expert via FSDP2 (`ignored_params`); router via in-backward hooks, expert via the DeepEP combine (MoK's backward under `moe_backend: mok`) within the EP group and one post-backward divide (`runs_post_backward_sweep`), except where FSDP2 manages the experts (`experts_fsdp_managed`) and shards them too. **Any multi-EP-group topology** (`sweep_reduces_across_replicas`, single-domain included) drops the router hooks too and averages everything in one post-backward sweep (`_run_deferred_grad_sweep`); **across NVLink domains** without expert TP (`is_deferred_dp`) the non-expert FSDP shards over the EP group as well | `load_ep_model()` / `load_distributed_model()` |
| CP | `world / cp_size` | FSDP2 across all ranks (each holds a partial gradient from its chunk) | `load_cp_model()` |
| TP | `world / tp_size` | FSDP2 `fully_shard` on the DP dimension (DTensor weights) | dense: `from_pretrained(distributed_config=DistributedConfig(tp_plan="auto"))`; MoE: `load_tp_moe_model` (attention-only TP — the auto plan mis-shards expert biases) |
| EP+CP | `world / cp_size` | EP sync for routers and experts (as EP) + FSDP2 for non-experts | `load_ep_cp_model()` |
| EP+TP | `world / tp_size` | DTensor (TP) + EP sync (routers and experts) + FSDP2 per-TP-position DP groups | `load_distributed_model()` |
| ETP (pure, `ep_size=1`) | `world / expert_tp_size` | EP sync with expert-TP sub-group aggregation + FSDP2 | `load_distributed_model()` |
| [PP](../parallelism/pipeline-parallelism.md) | `world / pp_size` | stage-scoped FSDP2 (EP-aware) inside each stage; P2P for boundary activations | `load_distributed_model()`, split per stage |

See [Supported combinations](../parallelism/README.md#supported-combinations) for which combinations may
run and the domain-locality rules for each. Multi-domain multi-group EP+TP is rejected because the
deferred cross-replica average assumes FSDP shards over the EP group, while EP+TP shards over the
`(dp, tp)` mesh.

## Gradient synchronization

The mixin bypasses HuggingFace's DDP and handles sync itself, as shown in the table above. The one
exception to the expert/non-expert split is `experts_fsdp_managed`, which is active under
`fsdp_shard_ep1_experts` (default `true`) at `ep_group_size == 1`, the default shape of every `ep_size: 1`
MoE run. In that case the `ignored_params` list is emptied, FSDP2 shards the experts, and its
reduce-scatter is their only sync. The EP layer skips its own hooks, and the sweep skips the experts.

In CP-only mode each rank computes partial gradients from its chunk and FSDP averaging yields the
correct global mean (`effective_grad = (1/cp_size) * sum(partial_grad_i)`). In EP+TP with DP=1,
DTensor and the EP sync are enough; with DP>1, FSDP2 syncs non-EP parameters across nodes.

The clipping and sync paths read the TP and DP mesh groups from the accessors `tp_group` and `dp_group` in
`halo/distributed/mesh.py`, and the dispatch-EP, expert-TP and expert-replica groups from `EPConfig`, so
no call site re-derives these.

### EP-aware gradient clipping

A local norm is wrong when expert parameters are sharded, so the mixin patches
`accelerator.clip_grad_norm_` to reconstruct the global norm from separate expert and non-expert
norms. The EP and TP clips share one norm, `_compute_global_grad_norm`:

- DTensor parameters (TP, EP+TP): take the local shard via `._local_tensor` and all-reduce shard norms
  over the group that tiles them into the non-expert norm.
- ETP: all-reduce expert shard norms within `expert_tp_group` first.
- All EP topologies: all-reduce expert norms within the dispatch (sub-EP) group.
- With multiple EP groups there is no replica reduce. Every multi-group topology defers, and the
  clip runs the deferred sweep before the norm, so the replicas already hold identical expert
  gradients.

`global_norm = sqrt(expert_norm_sq + other_norm_sq)` then sets the clip. Every clip derives one device-resident
coefficient, `clip_coefficient` (`halo/trainers/parallelism/grad_clipping.py`), and refuses any `norm_type` but 2
(`require_l2`). The EP clip refuses to install on a model with no EP layers. The TP clip and the EP clip under any
other optimizer scale every local gradient by the coefficient in place (`scale_shards_to_max_norm_`). Under EP the
clip instead gives the coefficient to the optimizer (`defer_grad_scale`) when it is AdamWBF16 and steps exactly the
clipped parameters that hold gradients. The optimizer then multiplies the coefficient into each gradient inside its
fused step, and the gradients stay unscaled until then.

## Optimizer construction

Every optimizer module under `halo/optimizers/` has its own builder. Each builder takes the model,
args and decay parameters, and returns an optimizer, without touching any trainer state.
`create_optimizer` picks the builder and assigns `self.optimizer`:

| Condition | Optimizer |
|---|---|
| `bf16_optimizer` | `AdamWBF16` (stochastic rounding) |
| `args.optim` present in the `NAMED_OPTIMIZER_BUILDERS` registry (`halo/optimizers/registry.py`; Muon, FlashAdamW) | That builder |
| `fp32_non_ep_params` (or `optim: sgd` on a model with EP layers, or native LoRA under TP) | Param groups are split by `(weight_decay, dtype, is_dtensor)`. Each group is fused under `optim: adamw_torch_fused` and single-tensor otherwise. `foreach` is disabled, because a single foreach or fused update cannot mix DTensor and plain-tensor parameters, and torch refuses foreach beside fused |
| else | The base Trainer optimizer |

`build_optimizer` in `halo/trainers/construction/optimizer_selection.py` returns `None` for the last row. The
stock build is checked first, by `reject_stock_adamw_on_mixed_params`.

When the stock optimizer is fused or foreach AdamW, this check raises if `ep_group_size > 1`, or if the EP
layers hold the experts and FSDP2 does not (that is, `experts_fsdp_managed` is false). Otherwise you would get
a "mixed torch.Tensor and DTensor" error from `aten._fused_adamw_` on that parameter set at the first step.
The message explains that the two supported shapes are AdamWBF16 and `fp32_non_ep_params`.

If you pass an optimizer with `optimizers=`, it is built before the trainer sets up the model. It can
therefore hold a parameter that is later replaced by the FSDP2 wrap, or by the dtype cast of tensor-parallel
LoRA factors. If so, it would update a parameter that is no longer live (and the live parameter would be left
untrained), and construction raises (`reject_optimizer_over_replaced_params`). Use `args.optim` instead. A
single-process run is the exception, and it keeps the optimizer.

If a trainer's constructor takes `optimizer_cls_and_kwargs`, then it builds that class when all three of these
are true: `bf16_optimizer=False` is set, `optim` is one of transformers' own, and the run has no expert
parallelism, tensor-parallel LoRA or `fp32_non_ep_params`. Otherwise, under `bf16` and a stock AdamW `optim`,
the trainer builds AdamWBF16 and ignores the class. If you pass an `optim` that names one of Halo's builders,
then it also ignores the class.

The gradient sweeps happen inside the patched `clip_grad_norm_`. When `max_grad_norm <= 0`, transformers does
not clip, but it still calls the function each step to get the unclipped norm. It passes an infinite
threshold, which `is_clipping_enabled` treats as no clipping, so no gradient is rescaled. The non-finite step
guard uses that norm.

`create_optimizer` also registers three step-pre-hooks (`_register_grad_sync_step_hooks`) as a safety net for
a step that misses the call: the TP replicated-gradient sync, the deferred EP sweep
(`runs_post_backward_sweep`), and the QLoRA DP sweep.

Each sweep is marked as having run once per step, so a hook only acts if the clip did not already run that
sweep. The TP hook does nothing if `max_grad_norm > 0`. The EP hook does not check `max_grad_norm`, only
whether the sweep already ran this step.

All the hooks skip the zero-LR step torch does to materialize an empty optimizer's state, which happens on a
shard restore and on a shard save for an optimizer that does not keep any state (plain SGD). Running a sweep
on that step would consume the mark that is meant for the next real step. See
[BF16 Optimizer](../optimization/bf16-optimizer.md).

## Non-finite steps

An optimizer step whose global gradient norm is NaN or inf is never applied
(`halo/trainers/loop/step_guard.py`). Without this guard, one such step would write NaN into all the
parameters and both Adam moments, and the model would be NaN from the next forward on.

Halo's clips pass a NaN norm through as coefficient 1.0, and torch's multiplies it into every gradient. The
norm transformers computes right before `optimizer.step()` is all-reduced by every clip path, so all ranks
arrive at the same verdict. How the verdict is applied depends on the optimizer:

| Optimizer | Skip | Host read of the norm |
|---|---|---|
| AdamWBF16 and Muon (`DeviceStepSkipMixin`, `halo/optimizers/step_skip.py`) | On the device: the step runs under a 0-dim flag. If the norm is non-finite, the flag is set and the step's kernels do not write to any parameter or moment. transformers' per-step `zero_grad` then drops the gradients | Late, without a stall: the norm is copied non-blocking to pinned memory and read at the first of the next step's norm, a step that logs, evaluates or saves, the end of training, and the next `train()` call |
| Any other: torch's, and FlashAdamW, whose third-party kernel takes no flag | On the host: the step is not called, and its gradients are discarded through the optimizer's `zero_grad` | Before every step |

| Step | Outcome |
|---|---|
| Finite norm | Applied. |
| Non-finite norm, finite weights | Skipped: weights, moments and the optimizer's step counts stay as they were (a device skip rolls its step counts and any state its step created back when the host reads the verdict), and the trainer's step counter, LR schedule and data move on. Rank 0 warns naming the step, and the logs carry `nonfinite_steps_skipped` (counted since launch). |
| Non-finite norm, non-finite weights | Raised on every rank, naming the parameters: they went bad before this step's gradients, and a skip cannot repair them. |
| More than `max_consecutive_nonfinite_steps` in a row | Raised on every rank. `0` raises at the first. |

On the device path, the warning and both raises surface at the late read, at the latest before the next
step's update. No later step is applied, and a final non-finite step is reported before training ends. On 8×
B300 at s4096 (1.2.0), this path measures +0.88% for `tp2`, +0.31% for `ep1`, +0.69% for `ep2` and −0.96%
for `cp2` against no guard, over six rounds with overlapping ranges. A host read before every step costs
`tp2` 3.26% and `ep2` 42 ms of sync wait per step there.

The skip is installed in `create_optimizer` on the optimizer that steps (the one inside accelerate's wrapper), so
it reaches every trainer. Normally it goes on before the LR scheduler wraps the optimizer's `step`. If you pass a
pre-built pair (`optimizers=(optimizer, scheduler)`), it goes over the scheduler's wrapper instead, and a skipped
step still counts as taken for the scheduler. The zero-LR step that materializes optimizer state for a shard
restore or save always steps.

A skipped step's loss is discarded along with its gradients. transformers' loss accumulator is restored to its
value before the step's first micro-batch (via a device-side select on the device path). None of the step's
micro-batches, finite ones included, are then added to the window's logged `loss` or to the run's `train_loss`,
whatever the logging strategy, and later windows remain finite. Both divide by the number of applied steps only, so
each is the mean over the steps that were applied. A window none of whose steps was applied logs `loss: nan`, even
with `logging_nan_inf_filter` on, and so does `train_loss` for a run none of whose steps was applied.

A step that saves reads the unread verdict first, so the optimizer state in a checkpoint only counts the
applied steps. If a run was interrupted before a verdict was read, the next call to `train()` reads it before
loading any checkpoint, and the warning or raise happens there. No other part of the guard is checkpointed, so
a resumed run starts with no streak.

Router balancing biases (the [BalancingBiasCallback](../training-methods/callbacks.md#balancingbiascallback)
used by the bias-update modes) still get updated on a skipped step. The update does not read the gradient. It
is a sign step of at most `router_balancing_rate` per bias, based on the expert-load counts that the step's
forward pass recorded, which are finite token counts no matter what the gradients held. A skipped step can
therefore move a bias no further than an applied one, and cannot make it non-finite.

Under fp16, accelerate's optimizer wrapper steps through the loss scaler, which handles overflow steps,
so the guard takes no verdict. Halo's no-wrap prepare keeps the raw optimizer, so no scaler steps it
there and the guard stays active. Async GRPO's trust-region
[breaker](../training-methods/async-grpo/objective.md#breaker) can also skip a step by discarding the
gradients in `on_pre_optimizer_step`, after the guard's verdict. If either one discards them, the step is
skipped.

## DataLoader and data parallelism

Ranks in the same TP, CP or ETP group or pipeline chain get the same data. For this, `DataParallelLoaderMixin`
overrides `get_train_dataloader()`, `get_eval_dataloader()` and `get_test_dataloader()` (the eval body, used
by `predict()`) to build dataloaders with a custom DP size and rank. The custom path is used when more than
one rank sees each batch (TP, CP, ETP or PP, `non_dp_replication_factor > 1`), or when the dataset is
pre-sharded per DP rank. EP alone does not trigger it, because EP is orthogonal to DP.

Some trainers do this differently. SMPO sets custom tokenized signature columns, and Classification sets
`remove_unused_columns=False` by default. In online and async GRPO, the batch is scaled by
`steps_per_generation` and TRL's `RepeatSampler` is rebuilt at the DP consumption rate
([batch geometry](../training-methods/grpo/online.md#data-flow-and-batch-construction)). Offline GRPO uses
`MultiGroupSampler`.

`ParallelismConfig` computes the DP size as `data_parallel_size`
([Stacking the dimensions](../parallelism/README.md#stacking-the-dimensions)) and the shard index of each rank
for each mode in `get_data_parallel_rank()` ([per-mode derivation](../parallelism/data-loading.md)).

`_prepare_dataloader()` passes the computed size and rank to `accelerate.prepare_data_loader()` as
`num_processes` and `process_index`. If the dataset is already sharded per DP rank, it passes `1` and `0`
instead, so that accelerate places the batches on the device without re-sharding and dropping `(N-1)/N` of
each slice. Offline GRPO does the same thing, since its `MultiGroupSampler` has already sharded the dataset.

accelerate's dispatching loader (its default for an iterable dataset) ignores both arguments. It slices the
batches of rank 0 by global rank, so a loader that is sharded fewer ways than the world never dispatches.

An iterable dataset is sharded by DP rank instead, and an explicit `accelerator_config.dispatch_batches: true`
raises. The final round of an iterable eval split that is sharded in this way repeats the first rows of the
split. There is no length to count them by, so the metrics include them and the eval loader warns.

With `even_batches`, accelerate fills every rank's last eval batch with the split's first rows, so that every
rank runs the same rounds. Without it, the last batch is short, but HF still repeats the scalar loss of each
rank `eval_batch_size` times.

The split's own rows fill that final round in rank order. Their number is given by the `BatchSamplerShard` of
the loader. It is the number of rows its sampler draws (`num_generations` per prompt for TRL's
`RepeatSampler`), modulo one round (`final_round_split_rows`).

Halo only trusts this number for torch's `BatchSampler` iteration over a sampler whose length is its rows.
This is true for the sequential, random, subset and group-by-length samplers and for `RepeatSampler`, and it
is what sentence-transformers' default batch sampler does. A batch sampler that has its own iteration is
counted from its dataset, but only if its trainer declares in `DATASET_DRAWING_BATCH_SAMPLERS` that it draws
every row once. The embedding trainer declares its no-duplicates sampler, whose count is exact as long as only
its last batch is short. Any other batch sampler is not counted, so nothing is cut. For example,
group-by-label draws fewer rows than its dataset holds.

`eval_split_rows(n)` gives a rank its share of a batch of `n`, which is the same on every rank that shares the
batch.

The evaluation gather that is installed on every trainer cuts the gathered final round by the same geometry,
per rank. If the loader is DP-sharded, the gather first keeps one chunk per DP rank. Then it keeps only the
head of each rank's chunk, which is the part for that rank's own real rows, rounded up. A rank that has any
real row therefore keeps its loss, even in the case where HF's loss repeat is narrower than the loader batch.
A loader sharded any other number of ways (one built around `get_eval_dataloader` / `get_test_dataloader`)
raises on its first batch.

The object gather (`eval_use_gather_object`, or a non-tensor input) keeps the same ranks and cuts each rank's
entries the same way. accelerate's own `remainder` counts the dataset instead. That is wrong for a
`RepeatSampler`, and it also trims real rows from a one-process loader (pre-sharded data, offline GRPO).

A half-padded rank still averages its scalar loss over its padding, unless the eval loss reads
`eval_split_rows`, which is the case for SMPO, classification, and teacher and self distillation. SFT's eval
loss comes out of the model's forward, and packing and padding-free collation flatten the rows across
examples there, so no row cut reaches it.

Outside CP and PP, for a model that takes a target count (`model_accepts_loss_kwargs`), SFT divides each
rank's target sum by the target count of the whole round and multiplies it by the number of data-parallel
ranks. The average over a full round is then the mean over its targets, and `eval_loss` is the mean of the
rounds, each weighted by its rows.

The target count of the last round includes the padding rows, but the gather drops the ranks that hold nothing
else. On several ranks, `eval_loss` is therefore skewed when the split is not a multiple of
`per_device_eval_batch_size` × the data-parallel size. The skew is smaller on a larger split.

If the eval dataloader gives a different number of batches per rank, or has no length, `evaluate()` replaces
the per-step metric gather with the identity and keeps the token counts local too, since a per-batch gather
could block a rank after a peer finishes. It warns that the eval loss and the `compute_metrics` values it logs
are then those of rank 0's shard, not the global value. If you pass a dict of named splits, this is checked
per split, and `average_tokens_across_devices` is restored after each split.

## Training loop integration

HuggingFace's `_inner_training_loop` calls `accelerator.prepare(model)`, which normally wraps the model in
DDP. `AcceleratorMixin` replaces `prepare()` with `no_wrap_prepare` for the model, optimizer and scheduler
when
`_fsdp_wrapped or _qlora_grad_sync or _mixin_manages_ep_layers or is_tp_mode or is_expert_tp_mode or is_pp_mode`.

`_mixin_manages_ep_layers` is `needs_ep_layers and not accelerate-managed`. `needs_ep_layers` alone defaults
to True even for dense models, so the second half is what prevents the mixin from taking over an
accelerate-managed DDP or FSDP launch.

HuggingFace sets `model_accepts_loss_kwargs` from `model.accepts_loss_kwargs`. If the model does not have that
attribute, HuggingFace checks whether its `forward` accepts `**kwargs`. With the flag on, the trainer passes
the step's target count as `num_items_in_batch` and does not divide the loss by `gradient_accumulation_steps`.

In CP mode, `DistributedSFTTrainer` sets `model_accepts_loss_kwargs = False`, which disables HuggingFace's
`num_items_in_batch` loss scaling. The CP ranks process chunks of the same sequence, so FSDP averaging already
produces correct gradients. With the loss scaling enabled, both the loss and `grad_norm` would be inflated by
`cp_size`.

Outside CP, `DistributedSFTTrainer._restore_trl_overrides` turns the flag on for the built-in Transformers
classes that set `accepts_loss_kwargs = False` but shift the labels for their loss (`_loss_shifts_labels`).

A trainer that normalizes the loss itself in `compute_loss` (a batch mean, or offline GRPO's share of the
optimizer step's normalizer) declares `LOSS_IS_OWN_MEAN`, which the base trainer applies last. It sets both
`model_accepts_loss_kwargs` and `loss_is_scaled_for_ga` to `False`, so HuggingFace divides by
`gradient_accumulation_steps` even with a `compute_loss_func`.

## SFT loss and metrics

`DistributedSFTTrainer` calls the base `Trainer.compute_loss`, not `SFTTrainer.compute_loss`. The latter gathers
and reads its metrics on every micro-batch and assumes the logits cover the whole sequence. `DistributedSFTTrainer`
forwards the inputs TRL's version prepares (`_add_trl_forward_inputs`;
`tests/cpu/trainers/test_sft_trl_loss_inputs.py` pins them to the installed TRL). `_record_loss_metrics` records
accuracy and entropy over the supervised tokens, Liger's fused token accuracy, the attended tokens and the router
aux loss into a per-mode `WorldMetrics` window that flushes once per log.

Under CP, `UlyssesModel.forward()` handles the boundary and the globally-normalized sum loss ([the two corrections](../parallelism/context-parallelism.md)), and the recorder mirrors the boundary handling on the rank's chunk. With CP's [fused head loss](../parallelism/context-parallelism.md#fused-head-loss), it weights the chunk's `token_accuracy` by the chunk's own supervised targets. A run with an [MTP head](../optimization/mtp-heads.md#objective) also records `ntp_ce` and `mtp_ce`, and at an evaluation [its acceptance](../optimization/mtp-heads.md#acceptance). Every rank records its whole batch's attended tokens, and the flush divides the world sum by the number of ranks sharing a batch (`non_dp_replication_factor`). A subclass whose own loss records none of these sets `RECORDS_LOSS_METRICS = False` and skips the flush (self-distillation, which stores its terms through `StoredMetricsMixin`).

## Trainer-specific notes

| Trainer | Notes |
|---|---|
| `SMPOTrainer` | Margin scheduling through `VariableSchedulerCallback`; under CP the log-prob sums and token counts are all-reduced across ranks ([SMPO](../training-methods/preference/smpo.md)) |
| `OfflineGRPOTrainer` | `LogprobScoringMixin` (`logprob_scoring.py`) owns its log-prob path ([Offline GRPO](../training-methods/grpo/offline.md)) |
| `DistributedDPOTrainer` | The frozen reference copy is never parallelized: under EP or TP it is a whole dense replica per rank, which precompute or PEFT avoids ([DPO → Reference model](../training-methods/preference/dpo.md#reference-model)) |
| `DistributedTeacherDistillationTrainer` | The teacher forward runs under `torch.no_grad()` in `eval()` mode ([Teacher distillation](../training-methods/distillation/teacher-distillation.md)) |
| `DistributedAsyncEnvironmentalGRPOTrainer` | Ray rollout actors against vLLM or SGLang servers (`rollout_backend`), generation overlapping training; `environment_type` resolves the environment through `halo/environments/registry.py` ([Async GRPO](../training-methods/async-grpo/README.md)) |

The `halo/trainers/grpo/` package keeps the online trainer (`online.py`), the `offline/` and `environmental/`
packages, and, at the top level, `early_stop.py` and the shared modules below.

- `on_policy.py` holds the constructor spine (`OnPolicyGRPOInitMixin`) and generation-round geometry
  (`GenerationRoundMixin`) both on-policy trainers compose. `grpo_rules.py` holds their construction refusals as pure
  `reject_*` functions called ahead of TRL's constructor.
- The on-policy trainers compose two mixins ahead of `DistributedTrainerMixin`. `PhaseTimedMixin` in
  `phase_timing.py` holds the phase spans and their report at each log, and `RowSpanStashMixin` in
  `row_span_stash.py` the round's row spans.
- Both on-policy trainers use `rounds/packed_rounds.py`, `rounds/packed_rules.py`,
  `rounds/microbatch_plan.py` and `rounds/row_order.py`. The first holds `PackedRoundMixin`, which
  plans the packed micro-batches, lays out their slots and scores them bin by bin, and the second holds
  their refusals. `rounds/row_order.py` holds the row permutation and the loss types that allow a
  regrouping of rows.
- `logprob_scoring.py` holds the log-prob scoring that every GRPO trainer composes: the chunked sweep over
  `halo/kernels/head_logprobs.py` via the `HeadProjector` from `halo/trainers/head_projection.py`, the full-logits
  memory guard on the shared `halo/trainers/full_logits_memory.py`, the protected-token entropy mask, and
  `_reference_policy`, the model the KL reference forward runs (a held `ref_model`, otherwise the PEFT policy with
  its adapters disabled).

The support code is split between `objective/`, which contains the pure loss-side functions, and `rollout/`,
which contains `trl_vllm_client.py` and five more modules:

- `weight_push.py`: the push and its construction gate
- `adapter_sync.py`: the adapter-only sync of a LoRA run, and its refusals
- `push_parity.py`: the parity probe after the first weight push
- `engine_preflight.py`: the COLLECTIVE rollout-server preflights
- `completions_logging.py`: `DecoupledCompletionsLogMixin`. Both on-policy trainers compose this mixin to
  write the completions record under `save_completions`, and the console table under TRL's `log_completions`

`offline/` holds `trainer.py`, `group_sampler.py`, `pipeline_loss.py` and four more modules:

- `offline_rules.py`: its construction refusals
- `group_rows.py`: one tokenized row per stored completion, carrying its advantage
- `reference.py`: the reference mode, the run-start sweep, the checkpoint payload and evaluation reuse
- `reference_cache.py`: the storage of its frozen-reference scores

Its image runs encode through the shared `halo/trainers/image_encodes.py`, which encodes each
distinct image of a micro-batch once and reuses the policy pass's features for a reference scored with the adapters off.

`environmental/` holds the async GRPO trainer, one concern per module:

- `trainer.py`: `DistributedAsyncEnvironmentalGRPOTrainer`, with construction, the round entry, `compute_loss`
  and `log`
- `environmental_rules.py`: the pure `reject_*` construction refusals
- `step_batch.py`: `StepBatchMixin`, with `_build_training_tensors` as named phases in their collective order,
  and `TrajectoryRowMap`, `StepRows`, `StepScores` and the `BatchBuildFence`
- `loss/importance_sampling.py`: `ImportanceSamplingMixin`, with the engine-to-trainer ratio, its mask stages,
  the engine re-score and the trust-region breaker
- `reasoning.py`: `ReasoningBudgetMixin`, with the per-level thinking contract and the rollout rewards with the
  reasoning length terms charged
- `routing_replay.py`: the routing-replay injector and `RoutingReplayMixin`
- `rollout_routing.py`: the round's ragged per-row routing, captured under R2 and the engine's under R3
- `async_rollouts.py`: `AsyncRolloutMixin`, with the Ray actors, the prefetch thread and the engine weight sync
- `trajectory_tokenize.py` and `trajectory_spans.py`: `TrajectoryTokenizeMixin`, the training rows built from a
  trajectory
- `rollout_metrics.py`: `RolloutMetricsMixin`, with completion logs and per-episode diagnostics

### Online GRPO vLLM weight sync

`DistributedOnlineGRPOTrainer._install_weight_sync` replaces TRL's `VLLMGeneration.sync_weights`
with `_distributed_sync_weights` when the trainer is constructed, raising if TRL did not build a
`vllm_generation` (server-mode vLLM is required). Before it runs, the init spine that both on-policy
trainers go through (`OnPolicyGRPOInitMixin._finish_on_policy_init`) calls `reject_unsyncable_model`
on the trainer's engine. TRL builds `TrlVLLMClient`
(`halo/trainers/grpo/rollout/trl_vllm_client.py`), TRL's `generate` contract over the vLLM
weight-sync client, instead of its own `VLLMClient`, which would import the vLLM package
([generation](../training-methods/grpo/online.md#server-mode-only)).

By default TRL only unfolds DTensors under `is_fsdp_enabled` (an accelerate `fsdp_plugin`). Here FSDP2 is
applied manually with `fully_shard`, with accelerate in MULTI_GPU mode, so the default would pass DTensors
through as they are. The `torch.cat` in the sync's `pack_tensors` would then trigger a DTensor dispatch that
deadlocks against the trainer-to-vLLM NCCL group.

`_generate_single_turn` broadcasts the per-rank rollout result from the TP-group leader. Without this, TRL
slices the broadcast by `process_index`. Each TP rank then ends up with different completions, and the first
forward deadlocks on its first all-reduce.

`_distributed_sync_weights` calls `sync_trainer_weights` (`halo/trainers/grpo/rollout/weight_push.py`). This
function gathers the weights, sends them, and closes the engine's update with `finish_weight_update`.
[The gather](../training-methods/grpo/online.md#weight-sync) explains what it collects. After the first push,
`verify_first_push_parity` checks the model being served against the trainer's own log-probs.

EP layers are found via `isinstance(module, EPMoELayerBase)`, and not by checking for an `ep_config`
attribute, because PEFT `modules_to_save` wrappers forward `__getattr__` and would match that check. A
PEFT/LoRA adapter is folded out of place into each base weight as it is sent, so the frozen base is not
written. The tensors are sent under base-model parameter names
([PEFT](../optimization/peft.md#weight-sync-to-the-rollout-server-in-online-rl)).

## FSDP2 output capturing

Transformers models use a `capture_outputs` decorator that is keyed off `_CAN_RECORD_REGISTRY` to capture auxiliary outputs (router logits, hidden states, attention weights). The registry takes the model, computes `str(class)` from it and maps that key to a set of flags for the outputs that can be recorded. At wrap time FSDP2 `fully_shard` swaps in a dynamic subclass (`GptOssModel` becomes `FSDPGptOssModel`), which is not in the registry. An unregistered subclass captures nothing, so a `router_logits` request comes back empty and the aux loss is the int 0.

`_register_output_capturing_for_fsdp()` walks the wrapped model's backbone and registers the modules with `_can_record_outputs` that are not registered yet. It runs from `_configure_distributed_modes()` only when `_fsdp_wrapped=True` (the torchrun path). Accelerate-managed FSDP2 wraps the model inside `train()`, after this point, and registers nothing.

## Checkpoint save and load

The save flow, the saver ladder, the on-disk formats and all the resume paths are documented in
[Checkpoints & Resume](checkpoints.md). On the trainer side, the only place that reads a saver's trainer state
is `_checkpoint_context`. The ladder reads rank-uniform state only, so every rank picks the same saver. If it
picks `None`, the save falls through to `Trainer.save_model`.

Weight resume goes through `load_resume_weights()`, over `_weights_load_context()`. If it declines,
`_load_weights_through_base` runs the base Trainer's own load. The per-rank optimizer shards are loaded
through `OptimizerShardStore` (`halo/checkpoint/parallel/`), over `_checkpoint_load_context()`.
`_load_best_model` also goes through `_load_from_checkpoint`. If a trainer's saves write the names of a
sub-module, it overrides the two weight-load hooks, `_weights_load_context()` and
`_load_weights_through_base`. The embedding trainer does that. Its overrides load the backbone and call
sentence-transformers' own reload.

The mixin also takes care of the non-weight parts of a checkpoint. `_save_checkpoint` delays
`save_total_limit` rotation until the new checkpoint is complete, and leaves the base's `optimizer.pt` out of
a save whose shard store writes per-rank shards. The LR-scheduler and `router_balancing_biases.pt` sidecars
are in `halo/checkpoint/parallel/sidecars.py`.

`_persist_trainer_sidecars` is a trainer's own hook. It runs on every rank, before rotation.
`_restore_trainer_sidecars` reads the files back, on every rank of a resume but never on a best-model load.
For `reference_logps.pt`, the shared reference mixin of DPO/KTO and offline GRPO overrides the write. DPO/KTO
read that file back during TRL's `__init__`, and offline GRPO restores it during construction, not via the
resume hook. The async GRPO rollout mixin overrides both the write and the read for its active scored
round, its pending prefetch rounds and its halting counters.

In its bases, each trainer lists the overriding mixin ahead of `DistributedTrainerMixin`. Each override calls
`super()` first, so the default behavior still runs, which is to write and read back
`moe_expert_token_counts.json`
([Callbacks](../training-methods/callbacks.md#expert-token-counts-over-the-run)).

`load_best_model_at_end` is refused at construction for every shape whose end-of-run reload is guaranteed
to be refused: `cp_size > 1`, a MoE with EP layers (including plain FSDP2 with `ep_size: 1`, since
`use_grouped_gemm` defaults on), and `tp_size > 1` with `data_parallel_size > 1`. Otherwise the run would
train to the end, then fail to reload, and export the last weights.

Adapter-only runs are exempt, because they reload in place. The exception is `merge_expert_lora_on_save`,
which folds the adapter into a full base checkpoint that the loader refuses like any other.

## Related pages

- [Checkpoints & Resume](checkpoints.md) · [Pipeline Parallelism](../parallelism/pipeline-parallelism.md)
- [Expert](../parallelism/expert-parallelism.md) · [Tensor](../parallelism/tensor-parallelism.md) · [Context](../parallelism/context-parallelism.md) Parallelism
- [SMPO](../training-methods/preference/smpo.md) · [Offline GRPO](../training-methods/grpo/offline.md) · [RLVR Online GRPO](../training-methods/grpo/online.md) · [Async GRPO](../training-methods/async-grpo/README.md)
