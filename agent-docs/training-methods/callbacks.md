# Training Callbacks

Callbacks extend `transformers.TrainerCallback` to log metrics, generate samples, schedule hyperparameters and balance MoE routers. They are in `halo/callbacks/`.

The callbacks are wired up by the scripts in `configure_balancing_and_build_callbacks(...)` (`halo/entrypoints/script.py`). First `configure_moe_balancing` (`halo/callbacks/balancing.py`, collective) resolves, agrees and applies `moe_balancing`, then `build_run_callbacks` (`halo/callbacks/factory.py`) builds the callback roster for that mode.

`run_trainer` then moves HF's report-to integrations to the end. HF fires its integrations before user callbacks, so without this reorder, every key added via `logs.update(...)` is lost.

## Built-in callbacks

| Callback | What it does | Enable |
|---|---|---|
| `ParameterStatsCallback` | Param counts, modules, dtypes at train begin | Always, on toolkit scripts |
| `GenerateExamplesCallback` | Eval-time sample generations | `generate_eval_examples: true` |
| `EfficiencyCallback` | tokens/s/GPU, step time, memory | `enable_efficiency_metrics: true` |
| `MoEMetricsCallback` | `moe/*` per-expert load | `enable_moe_metrics: true` (default) |
| `BalancingBiasCallback` | DeepSeek-V3 bias update, plus `moe/*` | a `bias_update` mode |
| `TorchProfilerCallback` | Per-rank traces, memory timeline | `enable_torch_profiler: true` ([Debugging](../reference/debugging.md)) |
| `PhaseTimerCallback` | The `reduce` and `optimizer` phases and the step boundary of the on-policy GRPO [phase times](async-grpo/monitoring.md#phase-times) | `log_phase_times: true`, registered by the trainer |
| `GradientCheckpointingPlanCallback` | Relaxes gradient checkpointing to what the memory budget needs | `gradient_checkpointing_plan: auto` |
| `VariableSchedulerCallback` | Schedules a model attribute | Added by SMPO (`use_margin_schedule`) and offline GRPO (`initial_min_log_prob`) |
| `MtpAcceptanceGate` | Fails a head fit whose held-out acceptance fell | `mtp_train_scope: head_only` with `mtp_min_acceptance_gain` set ([MTP heads](../optimization/mtp-heads.md#acceptance)) |
| `TokenMixCheckpointCallback` | Writes the token mix's fingerprint into each checkpoint's `trainer_state.json` for the resume check | Added by `scripts/training/sft.py` on a `token_sources` run ([Pre-training](pretraining.md#training-from-datatrove-token-folders)) |
| `TeacherTargetsCheckpointCallback` | Writes the pin of the teacher-target cache a run trains on into each checkpoint's `trainer_state.json` for the resume check | Added by `DistributedTeacherDistillationTrainer` when it trains from `teacher_targets` ([Teacher distillation](distillation/teacher-distillation.md#cached-teacher-targets)) |

### ParameterStatsCallback

On `on_train_begin`, the main process prints the parameter counts. It also prints a breakdown by module, and a table with the dtypes and memory. In the breakdown, it replaces numeric layer indices with `X`, so that identical layers are grouped together.

All counts here are local to this rank (`local_numel`). The callback runs after the model is wrapped, so a plain `numel()` would return a global count for FSDP2 and TP DTensors, and a local count for FSDP-ignored EP expert tensors, and summing them would mix the two scopes.

### GenerateExamplesCallback

The callback generates text samples on `on_evaluate` and logs them as a table (`Prompt`, `Completion`, and `Chosen` / `Rejected` on preference rows) to the first backend in `report_to`, `wandb` or `clearml`.

Scripts build it via `GenerateExamplesCallback.from_config(...)`, which returns `None` unless `generate_eval_examples` is set and the generate split has tokenized `input_ids` (not the case for the VLM path).

Under DDP, the samples are split across ranks and gathered on rank 0. Under FSDP2 and EP/ETP, every rank generates together, always greedily, because ranks that reach EOS at different times would hang the collective. TP, CP and PP skip generation, since sharded DTensors, Ulysses attention and partial stages cannot decode. Gradient checkpointing is restored module by module.

### EfficiencyCallback

The callback keeps track of token throughput, step time and GPU memory. The headline metric is tokens/s/GPU. It also computes MFU, S-MFU and achieved TFLOPS every step, but doesn't log them unless you set `report_mfu_diagnostics: true`. You can still look at them in `efficiency_cb.mfu`, `.smfu`, `.tps` and `.memory`.

`.measured_step_times` holds the unrounded time of every measured step, in seconds. The first two steps are warmup.

| Key (each as `step_*` and `avg_*`) | Meaning |
|---|---|
| `tokens_per_second` | `cluster_tokens_per_second` / world size: the headline number, comparable across parallel layouts of one model on the same rows |
| `cluster_tokens_per_second` | Unique cluster tokens over step time: each data-parallel replica's batch once, however many TP, expert-TP, CP or pipeline ranks share it |
| `step_time_seconds` | Optimizer-step time from the end of the previous step to the end of this one, between CUDA events on the current stream. It includes the host time between steps (the log, the next batch's fetch), so the steps sum to the wall clock they span, and nothing drains the device for it. The run's first step, and the first step of each epoch or after an evaluation or a save, is measured from its own start |
| `data_wait_seconds` | Seconds the step spent blocked fetching its micro-batches from the train loader (host `perf_counter` around each `next`, no device sync), the mean over ranks from the step's one existing all-reduce, logged as `step_data_wait_seconds` and `avg_data_wait_seconds`. Near zero when the loader keeps ahead of the GPU; with `dataloader_num_workers: 0` the collation itself shows here |
| `mfu_percent`, `tflops_per_sec` | Against the MFU reference peak in `halo/hardware.py`, a registry value per GPU and precision: bf16 2,250 TFLOP/s on a B300, above the sustained GEMM peak measured on one ([GPU Training Theory → MFU](../reference/gpu-training-theory.md#mfu)); `0.0`, with a startup warning, for an undetected GPU or a GPU/precision pair it lacks |
| `smfu_percent`, `smfu_tflops_per_sec` | MoE-aware twin, crediting only the experts that fire; sparse models only |

Memory keys are unprefixed: `allocated_gb`, `reserved_gb`, `peak_allocated_gb` and `training_peak_allocated_gb`. If `num_full_model_params` is set, you also get `distributed_efficiency`.

MFU is misleading for multi-sequence trainers, because DPO, SMPO and reward process both chosen and rejected, and distillation also runs the teacher. The callback is therefore off by default.

If you do enable it, the callback sets `include_num_input_tokens_seen="all"`. That makes each micro-batch add its attended tokens on the device. Then the callback sums the step over the world at the end of the step, in the same host read as the step's attention work and data wait. HF's own count gathers and syncs on every micro-batch instead. Without this callback, the count is summed at each log and before each save, so it is exact in the logs and in `trainer_state.json`, but it lags between them in the state that callbacks see.

Only the native path makes the reference peak depend on `lowp_precision`. The `mxfp4` kernel multiplies an fp8 activation by the fp4 weight, and DeepGEMM issues that MMA at the fp8 rate, so native `mxfp4` is scored against the fp8 peak, the same as native `fp8`. The simulated path runs bf16 matmuls and is scored against the bf16 reference peak. S-MFU scales the expert term by `(top_k / num_experts) × ep_size`, and `expert_tp_size` already divides the local expert parameters.

Throughput is computed from attended tokens, never from padding (`count_attended_tokens` in `halo/trainers/metrics/token_metrics.py`). A token group is either `input_ids` or any `<group>_input_ids`, such as SMPO's prompt, chosen and rejected or the embedding columns, and its count is the sum of the `attention_mask`. If there is no mask, it is the sum of the `row_lengths` that a packing collator emits for rows it keeps apart under pipeline parallelism. Failing that, it is the last `cu_seq_lens_q` offset, and failing that, the element count.

SMPO counts a prompt once, even though the same prompt is forwarded with both completions. The online GRPO loader yields prompts, so TRL adds the prompt and completion tokens that are attended to in the round to `num_input_tokens_seen` in the step that builds the round. The teacher forward pass in SDPG is not counted.

A step has no usable count if there is no counter, if the delta is implausible, or if the step doesn't build a round because `steps_per_generation` is greater than `gradient_accumulation_steps`. The step then logs an estimate based on the padded length, `per_device_train_batch_size × gradient_accumulation_steps × max_seq × 0.8`, and warns once.

There are three cumulative token counters, and they nest:

- `num_input_tokens_seen` is the count of attended tokens under `include_num_input_tokens_seen: all`, which is
  the mode EfficiencyCallback uses.
- `num_attended_tokens_seen` is kept by SFT, DPO, KTO and reward, and counts each batch once across its
  TP/ETP/CP group.
- `num_unmasked_output_tokens_seen` is the count of tokens where `labels != -100`, or of the completion mask.

If you resume a run, only the first one survives, through `trainer_state.json`. It is also what is used to calculate throughput. A `trainer_state.json` written when this counter included padding is taken as it is, and the run continues from the saved value.

### MoEMetricsCallback

This callback tracks per-expert load, and it works for any MoE model with a declared router. It puts a forward hook on each router to count the experts it selected, accumulates these counts over the micro-batches, all-reduces them and then injects the `moe/*` keys. It is on by default, and on dense models it is a no-op.

| Metric (`moe/`) | Meaning |
|---|---|
| `load_max` | Max per-expert share, normalized to uniform routing (>1 = hot expert) |
| `load_min` | Min per-expert share (→0 = dead or cold expert) |
| `load_cv` | Coefficient of variation across experts; 0 = perfect balance |
| `dead_frac` | Fraction of experts that got zero tokens this step |
| `load_max_first` / `load_max_last` | Max-load ratio for the first / last MoE layer |

The callback counts the router's own selection and not `topk(router_logits)`. The two can differ, because a DeepSeek-style router selects over biased scores inside an `n_group` mask but publishes raw logits.

To find the routers, it uses transformers' `_can_record_outputs["router_logits"]` declaration. If a router returns logits alone, it re-ranks them and warns once.

The counters are zeroed every step, after they have been added into the run's totals ([below](#expert-token-counts-over-the-run)). `log_every_n_steps` follows `logging_steps`.

You won't see any metrics from this callback in three cases:

- When you use either bias-update mode. In that case `BalancingBiasCallback` emits the same keys, using its load counter.
- When you use pipeline parallelism. This callback isn't wired there, because the stage forwards return bare tensors, with no `router_logits`. For load metrics there, use `bias_update` on a family that has EP layers that export the bias.
- When `output_router_logits` is off. This can happen either because the balancing strategy forced it off or because it was never set. The flag has a cost, because it requires a `[B*S, num_experts]` tensor for each MoE layer for each forward, and it also adds the aux loss. The metrics therefore never enable it, but you can opt in via `model_init_kwargs`.

Two live paths bypass the hooks even when they are wired up.

The first is an EP layer that routes without the HF router module (`SEVERS_AUX_LOSS`: Bailing/Ling, Inkling, DeepSeek-V4, Nemotron-H, Muse Spark). The second is a GRPO trainer that gets its log-probs from the backbone alone. In both cases, you get one warning after the first step. Use `bias_update` there.

### Expert token counts over the run

Both load callbacks also keep a running total of the expert token counts per layer and per expert. It is updated every step, whether or not the step is logged, and is kept on each rank with no collective.

At every checkpoint, the trainer reduces the totals and writes `moe_expert_token_counts.json` into the checkpoint, before `trainer_state.json` is published, so a complete checkpoint has the file. If you resume from a checkpoint that has it, the count continues from the file. If the checkpoint does not have the file, the count starts at the resume.

| Field | Meaning |
|---|---|
| `format_version` | The record's schema version, 1. A resume refuses any other on every rank |
| `counts` | `[num_layers][num_experts]` routed token slots, layers in model order across every pipeline stage. Each layer sums to tokens × `top_k`, padding positions included, times its passes on a looped model |
| `passes_per_layer` | Present only on a looped model (Inkling-2-Mini): each layer's calls per forward. A looped layer's router runs once per pass and its counts add every pass, so they are not divided out |
| `first_step`, `last_step` | The optimizer steps counted, both included |
| `top_k` | Experts per token |
| `discard_slot_last` | The last column is a discard slot (Zaya), not an expert |

The numbers in `moe/*` are shares, so if you have duplicates, they don't show up in them. Raw counts would show every one.

TP and expert-TP partners route the same tokens, so their counts are summed and then divided by `ParallelismConfig.router_token_replicas`. CP partners route different chunks, so their counts are added.

If partners route the same tokens differently, because they broke a tie differently, the save warns you and rounds the counts for each expert independently. This can cause the layer's total to be off from tokens × `top_k` by up to half the number of experts. A checkpoint recompute and a no-grad forward do not add to the counts (`counts_toward_expert_load`).

All positions the router sees are counted, including padding positions, because the experts compute on them too. So for a padded batch, a layer sums to (tokens + padding positions) × `top_k`.

In both callbacks, for tree-packed SFT, a token that is shared across examples is counted once for each example that contains it. The bias update counts by the same weights.

If neither callback is counting, no file is written. The file is run state, like `trainer_state.json`, so if you export a model and drop the resume state, you also drop the expert counts.

### BalancingBiasCallback

The callback implements DeepSeek-V3's auxiliary-loss-free router balancing (`halo/callbacks/balancing.py`). The bias is added to the detached top-k scores, so gradients flow through un-biased gating weights, and quality matches a run without balancing.

The update is `b_i ← b_i + γ · sign(mean_count − count_i)` over the tokens routed to expert *i* in the last step, summed across ranks. It runs every step, at the rate `router_balancing_rate`. The only thing that is periodic, every `logging_steps`, is the `moe/*` summary, because it ends in a host sync. `exclude_last_slot` follows the router class attribute `_has_discard_expert_slot`.

`bias_update` has an **export contract**. It is only accepted where the trained bias ends up in exported state that a serving engine loads, so that the trainer and the server route on the same bias. A family meets the contract with a native buffer, an adopted native slot or a materialized zero buffer plus its config flag. An adopted slot is an `nn.Parameter` that is re-registered as a persistent buffer under the same key and frozen out of gradient training.

| Family | Exported balancing slot |
|---|---|
| Zaya | Native persistent `balancing_biases` buffer, in every parallelism mode |
| GPT-OSS | `router.bias`, the hub router's own logit-space bias |
| GLM-4, Laguna, GLM-5 Next, Inkling, Inkling 2, DeepSeek-V4, Step-3.7, Nemotron-H, Muse Spark | `gate.e_score_correction_bias` (Laguna's hub spelling: `experts.e_score_correction_bias`) |
| Bailing / Ling | The hub gate's persistent `expert_bias`, adopted whole, with no side-buffer fallback |
| LFM-2 | The block's `expert_bias`, materialized with `use_expert_bias` flipped on for the export |
| Qwen3, Qwen3.5/3.6, Qwen3-Next, Qwen3.8-Flash-Next, Qwen4, Mistral4, Cohere2 MoE | None — `bias_update_transient` only |
| Gemma 4 | None, and no balancing route at all ([below](#gemma-4-has-no-balancing-path)) |

The contract is checked on the enabled tree and not on the class declaration. So if upstream renames a slot, or the slot is already FSDP-sharded as a DTensor, the family falls back to the side-buffer and `bias_update` then raises. Bailing doesn't have a fallback at all (`_supports_transient_balancing_bias = False`).

A family on a weight-sync client's `DROPPED_BALANCING_BIAS_MODEL_TYPES` (Laguna on vLLM) gets a warning that names that client's `ENGINE_RELEASE`, because the engine's loader skips the exported key, so a copy of the model served there never routes on the trained bias.

> [!WARNING]
> **Scale the rate with the injection space**
>
> In the side-buffer families, the bias is added to **softmax probabilities**, which are of scale `1/num_experts`, so one sign step at the default of 1e-3 is about 50% of uniform at 512 experts. The callback warns if you go higher than 25%. GPT-OSS's adopted `router.bias` is in **logit space**, and there 1e-3 is sub-ULP in bf16, so for GPT-OSS raise the rate toward 1e-2 and watch `moe/load_cv`.

`bias_update` requires the EP layers (`ep_group_size > 1 or use_grouped_gemm`), so `expert_parallel_size=1` still qualifies if you have grouped GEMM enabled. Without them, or on a dense model, there is nothing to balance, and an explicit `bias_update` raises. The exception is a router with a native buffer (Zaya). Under pipeline parallelism, `bias_update_transient` is refused.

### GradientCheckpointingPlanCallback

When `gradient_checkpointing_plan: auto` is set, every launch starts with full gradient checkpointing. Then the callback measures step 2, which is the first step that runs at the steady-state memory footprint (step 1 allocates the optimizer moments and runs the JIT warm-ups). From this single step, it predicts the peak memory of every policy that checkpoints less, starting with no checkpointing at all, then `every_n_layers` 8, 4, 3 and 2, each policy checkpointing more layers than the last.

It then applies the lightest policy whose predicted peak fits within 85% of device memory. Under EP, the limit is 75%, since with dropless routing, the hot rank's receive count moves from step to step.

The callback is defined in `halo/callbacks/gradient_checkpointing_plan.py` and the policy math is in `halo/models/gradient_checkpointing_plan.py`.

- **The layers** are the text decoder list. The vision blocks of a multimodal checkpoint also get checkpointed, but a text run never calls them, so they are not counted here and keep their flags.
- **The readings** are the peak right before the first backward recompute of each micro-step, the peak right before the optimizer step, the overall peak of the step, the memory a recompute of one layer leaves allocated (its uncheckpointed activations) and the input to a checkpoint. They all come from host-side allocator stats. Early stop is disabled for that step, so a non-reentrant recompute runs to the end of its layer. A lighter policy only grows the forward and backward phases, since the optimizer phase is the same for all policies.
- **The budget** is taken on the smallest device across the ranks, minus the memory that is not part of the allocator (the CUDA context, DeepEP and NCCL buffers). A device holds the memory its caching allocator reserves, so the budget is then scaled by the allocated-to-reserved ratio of the most fragmented rank at the measured step.
- **One plan** is chosen for all ranks. All ranks must agree on their fingerprints at startup. An all-reduce combines the readings before the plan is selected. It takes the MAX of the peaks, the recompute, the reserved-to-allocated ratio and the non-allocator bytes, and the MIN of the input. After the plan is resolved, it is checked for agreement, and a divergence raises on every rank.
- **The switch** only flips the `gradient_checkpointing` flags on the decoder layers, following the same `index % k == 0` rule as transformers. The checkpoint function that is installed does not change (the scoped, reentrant one under EP, CP and MoE). Because the policy replays the same forward, the losses and gradients are bitwise identical to full checkpointing where the kernels are deterministic.
- **The record** is `_halo_run_plan.json` in `output_dir`, written by the save rank or ranks, the same way as `run.log`. It contains the plan that was applied, whether the run finished training on that plan, and a fingerprint of that plan. The fingerprint contains the model type, the number of decoder layers, the hidden and vocabulary sizes, the attention backend, `max_length`, the batch size and accumulation, the world size and parallel layout, the GPU model and memory, and the torch and transformers versions. The record is written as unfinished when the plan is applied and marked as finished when training ends. Exports and Hub pushes do not include any top-level `_*` entries, this one included.
- **The floor** comes from the record. The next launch into the same `output_dir`, either a resume or a relaunch after a crash before the first checkpoint, still measures. After an unfinished plan (an OOM, a crash or a preemption) it checkpoints at least one step more than that plan, so that a plan never replays into the same OOM. If the plan was already full checkpointing, it stays full. No floor is set by a finished plan or by a plan that was made for other inputs. On a per-node filesystem, each rank reads its own node's copy, and the floor is the highest across the world. Delete the file on every node to plan without a floor. There is also no floor for a timestamped `output_dir` (strftime directives), because it starts a new directory.
- **The rows** must be packed, so that every micro-batch contains up to `per_device_train_batch_size` × `max_length` tokens. Use SFT with `packing: true` on a raw dataset, or use a corpus that was pre-processed as packed (its saved metadata overrides `packing`). The measured step must contain the largest micro-batch in the run. With rows that are short compared to `max_length`, nearly every pack is full. If packs are not filled evenly, as when documents are close to `max_length` under `bfd`, the measurement can come in low over few micro-batches, and an OOM then floors the next launch.
- **Refused** at startup: pipeline parallelism, `torch_compile`, activation offload, an explicit `every_n_layers` and a run with checkpointing off. `auto_find_batch_size` responds to an OOM by halving the batch, so it is refused as well. So are trainers that generate rollouts, because TRL re-enables checkpointing around generation. The plan is also refused when the collator does not pack the rows (every trainer except SFT), when the rows are multimodal, or when the text decoder layers are not `GradientCheckpointingLayer` (model-level checkpointing). The last refusal is for a model that loops some of its layers, because Inkling-2-Mini's unchecked looped layer keeps an activation set per pass.

On 8× B300 (1.2.0), the plan resolves to no checkpointing for packed dense SFT at s8192 and runs 25.5% faster than full checkpointing. For packed dense SFT at s32768 and for Qwen3.5-35B-A3B ep8, it is within 0.4% of the best fixed policy.

### VariableSchedulerCallback

This callback schedules any numeric attribute on the model over training (`halo/callbacks/variable_scheduler.py`). Offline GRPO uses it for `min_log_prob` and SMPO for `target_margin`.

```python
VariableSchedulerCallback("min_log_prob", -2.0, -5.0)
```

The value is written onto the model that the Trainer passes in, unwrapped from any DDP/FSDP `.module`, so the loss reads the scheduled value. It goes linearly from `initial_value` to `final_value` over `max_steps`, and stays at `final_value` after that.

A run with no training steps raises when training starts.

## MoE balancing modes

```yaml
moe_balancing: auto              # auto | none | aux_loss | bias_update | bias_update_transient
router_balancing_rate: 1.0e-3    # gamma; only used when a bias-update mode is active
```

`auto` (the default) resolves per model, [below](#auto-resolution-per-family); the four explicit modes are:

| `moe_balancing` | Effect | `router_aux_loss_coef` | `output_router_logits` | Callback |
|---|---|---|---|---|
| `bias_update` | Sign update into the family's own checkpoint slot; **raises** on any router left on the side-buffer | **forced 0** | **forced False** | `BalancingBiasCallback` |
| `bias_update_transient` | The same update in a trainer-only side-buffer no export carries, so a served copy routes without it (near-tied top-k picks flip); **raises** where every router exports natively | **forced 0** | **forced False** | `BalancingBiasCallback` |
| `aux_loss` | The model's own switch-style aux loss | preserved | **True** only where the term reaches the loss | none |
| `none` | No intervention; a self-balancing model keeps doing so | preserved | preserved | none |

The coefficient comes from the model config. You can't set `router_aux_loss_coef` on a TRL trainer config, because that raises at construction time. Set it via `model_init_kwargs`. The mode's coefficient reaches TRL's own loss only for DPO and KTO ([Where `aux_loss` is inert](#where-aux_loss-is-inert)).

Both bias modes force `output_router_logits=False`, overriding `model_init_kwargs`. The EP bias path bypasses the HF router module, and the recorder hooks that module, so with the flag on you would get an empty `router_logits` tuple and `load_balancing_loss_func` would raise an `IndexError`. These settings are scoped to the run, so every exported `config.json` has the coefficient and the flag from the hub.

For `aux_loss`, Halo sets `output_router_logits=True` only when `router_aux_loss_coef > 0`. When `router_aux_loss_coef` is zero, unset, or on a family whose EP layers sever the aux path (DeepSeek-V4), Halo leaves `output_router_logits` off and logs a warning so TRL never reads an unpopulated `outputs.aux_loss`; only when `router_aux_loss_coef > 0` does Halo probe `forward` and raise if `output_router_logits` is missing from its signature (checked under PEFT and CP wrappers as well).

Pipeline-parallel runs are not compatible with a mode that resolves to `aux_loss` (including `auto`) at a positive `router_aux_loss_coef`. No stage of a pipeline-parallel run calls the `*ForCausalLM.forward` that adds the term, so such a mode raises at the split. Use `bias_update` (if the model family exports it) or `none` ([PP + EP](../parallelism/pipeline-parallelism.md#pp--ep-moe)).

The SFT trainer adds the term once per optimizer step, scaled by `router_aux_loss_coef`. It averages the aux losses of the micro-batches in the window and the gradient sync averages them over the ranks. For each eval batch, it adds the term once, with the same coefficient. Because of this, both `loss` and `eval_loss` read as the language-model mean plus `router_aux_loss_coef × aux_loss`.

HF's `num_items_in_batch` path multiplies the loss of every micro-batch, train and eval, by the number of processes and sums the accumulation window. This is correct for the token-summed cross-entropy, but it would make the per-micro-batch aux mean count `world_size × gradient_accumulation_steps` times its coefficient (`world_size` times in eval). `DistributedSFTTrainer._weigh_router_aux_loss` therefore rescales the term.

HF withholds the labels from the forward when you use a label smoother (`label_smoothing_factor`) or a TRL `compute_loss_func` (`loss_type: dft` with Liger off). The forward then does not add an aux term, so the trainer adds it itself.

Both this rescale and the CP model read the coefficient through `require_router_aux_loss_coef` (`halo/models/moe/config_fields.py`), which raises if the config does not declare one. CP computes its own mean, so it does not need this rescale.

The resolved mode is reconciled world-wide, so that every rank runs the same collectives. The precedence is `bias_update > bias_update_transient > aux_loss > none`.

### `aux_loss` under gradient checkpointing

Any MoE run that uses gradient checkpointing is reentrant, so the original forward pass of a checkpointed layer is done under `no_grad`. transformers collects `router_logits` during this pass, so by itself the aux term of a layer reaches the loss without a graph, and the router gets no gradient from it.

`aux_loss` therefore installs `install_router_aux_gradient` (`halo/models/moe/router_aux_gradient.py`) on the module that collects the logits, which is the innermost one that declares `router_logits` in `_can_record_outputs`.

Each tensor that is collected during a checkpoint's `no_grad` pass becomes a carrier. Its backward keeps the gradient that the loss gives it. Then, when the layer is recomputed, an identity node on the output of the block that owns the router passes that gradient on to the router's recomputed logits.

The gradient comes from the family's own `load_balancing_loss_func`, differentiated by autograd. The load is pooled over all layers, and the attention mask, `router_aux_loss_coef` and the trainer's loss scaling all apply exactly as they do without checkpointing. It doesn't matter who adds the term: the model forward, a fused-loss forward, the CP wrapper or TRL's KTO.

Because the coefficient is left as set in the config, the logged `loss` and `aux_loss` are the same as without checkpointing. The native path is used if the logits were collected with a graph, in a run without checkpointing or in the layers `every_n_layers` leaves unchecked, so the term is not counted twice. Each rank computes its aux loss from its own tokens, as HF does, so EP doesn't need a collective.

The hooks raise in every case they cannot route, rather than silently dropping a gradient. They
raise on:

- a kept gradient that no recompute has taken by the end of the backward
- a single backward that carries the aux loss of two checkpointed forwards
- a router that is run twice in one checkpointed forward, or that is first seen after the model's
  first forward
- recomputed logits that have a different shape
- an owning block that does not return a hidden-state tensor

If a model does not declare that it captures `router_logits`, the aux term from its checkpointed layers reaches the logged loss, but it gives the router no gradient. You therefore get a warning and no hooks.

### `auto` resolution per family

`auto` proposes `bias_update` on any of three signals:

- a native `balancing_biases` router (Zaya)
- EP layers that sever the aux-loss path (DeepSeek-V4, Bailing, Inkling, Nemotron-H, Muse Spark)
- a `forward` taking no `output_router_logits` while an EP layer accepts the bias

`auto` only commits where the bias would end up in the exported state.

GLM-4 MoE Lite, LFM-2 and Step-3.7 qualify by the third signal, since none of their modelings has any aux-loss machinery. GLM-5 Next does not. Its forward honors the flag, so `auto` resolves to `aux_loss`, but the exported slot still takes an explicit `bias_update`, the same as on Laguna.

Mistral4 and Cohere2 MoE do not have a slot, so `auto` resolves to `none`, with a warning that `bias_update_transient` is the deliberate opt-in.

`aux_loss` is the next candidate, for the families whose `forward` declares the parameter: GPT-OSS, Qwen3, Qwen3.5/3.6 (multimodal and text-only), Qwen3-Next, Qwen3.8-Flash-Next, Qwen4, Laguna and GLM-5 Next. If the `forward` does not declare the parameter and no EP layer accepts a bias either, the model has no balancing route, so `auto` resolves to `none` and says why. An explicit `aux_loss` there raises at a positive `router_aux_loss_coef` and otherwise leaves the flag off and warns.

The same is true for GLM-4 MoE Lite, LFM-2 and Step-3.7 under `use_grouped_gemm: false` at `ep_size = 1`. In that case there are no EP layers to carry the bias, so the run trains unbalanced.

### Gemma 4 has no balancing path

When you use `auto` on a Gemma 4 model, Halo warns you and resolves it to `none`, because the EP layer doesn't accept a bias, no router has a `balancing_biases` buffer and the `forward` doesn't have an `output_router_logits` parameter. If you set `bias_update` explicitly, it raises, because the router is in the parent decoder layer, not in the EP module. If you set `aux_loss` explicitly, no `router_aux_loss_coef` is found either, so the flag is forced off with a warning.

Either way, the model is not balanced and you won't get any `moe/*` metrics. Setting `output_router_logits: true` in `model_init_kwargs` doesn't help, because no config at any level of the Gemma 4 model has this field, so the override is rejected at model load time. All the shipped Gemma 4 configs set `moe_balancing: none`.

### Where `aux_loss` is inert

`*ForCausalLM.forward` adds its `router_aux_loss_coef * load_balancing_loss_func(...)` term only when `labels is not None`, so `aux_loss` balances experts under SFT and pretraining, with or without [gradient checkpointing](#aux_loss-under-gradient-checkpointing). Under DPO and KTO, TRL's `DPOTrainer` and `KTOTrainer` add the term themselves, at the coefficient that the balancing mode put in effect. Everywhere else, the term never makes it into the loss:

- SMPO and reward run the forward without `labels`, and neither of them adds the term.
- Teacher and self distillation strip out `labels` to get full-vocabulary logits.
- Classification and embedding train non-causal heads, so the causal-LM forward never runs.
- Offline, online and async GRPO use a per-token log-prob loss, so the mode warns and leaves the flag off. If `output_router_logits` is on already, with a positive `router_aux_loss_coef`, setting `aux_loss` explicitly raises at construction.

Each trainer class declares in `ROUTER_AUX_LOSS_ADDED_BY` what adds the aux term. The model's `labels` forward adds it for `DistributedSFTTrainer`. It's TRL's own loss that adds it for `DistributedDPOTrainer` and `DistributedKTOTrainer`. For every other trainer, nothing adds it.

If you set `aux_loss` explicitly when nothing adds the term, Halo raises. If `auto` resolves to `aux_loss` on such a trainer, Halo turns `output_router_logits` back off.

With online or async GRPO, syncing the weights to a live rollout engine also switches both bias modes to `none`. The sync ships parameters, and no bias that is updated is a parameter. An adopted native slot is a buffer, and a transient bias is a plain attribute. A bias that the generator never sees would push the trainer's routing away from the trajectories the generator produced. Ling 2.0's `gate.expert_bias` does get shipped, but at its checkpoint value ([Partly loaded layers](../infrastructure/rollout-servers.md#partly-loaded-layers)).

These runs have no router balancing on any family, since `aux_loss` is inert under the same loss.

### The balancing sidecar

Every bias mode saves its biases to `router_balancing_biases.pt` on the FS-aware save rank at each checkpoint, and restores them when resuming.

The restore is all-or-nothing across ranks, meaning that it raises if the file is missing or torn on some ranks. It also raises if a saved bias has a different shape than the live router, since `copy_` could otherwise broadcast it into the router. If a checkpoint doesn't have the file, you get zero-initialized biases with a warning. If a sidecar does not match any of the live routers, then all of its trained biases are dropped with a warning, and a weight-sync RL leg does the same to a `bias_update` checkpoint.

The PEFT merge (`merge_peft_adapters.py`) writes the sidecar into the model's native slots, because the merge starts from base weights, which have never seen the sign updates. If the base doesn't have a slot because its config gates it, the merge materializes the slot.

A full checkpoint already has the biases in the native slots, so `convert_to_bf16.py` reads them back from its shards, in the fp32 precision they were trained at. If a router doesn't have a native slot, it has trained a transient bias, which neither tool can carry, and both tools name such routers in a warning.

Saves keep balancing tensors at their trained fp32, because a bf16 round trip would quantize away several 1e-3 steps.

## Relevant YAML

```yaml
generate_eval_examples: true      # + num_eval_examples: 50
enable_efficiency_metrics: false  # report_mfu_diagnostics and num_full_model_params need it on
enable_moe_metrics: true
moe_balancing: auto
router_balancing_rate: 1.0e-3     # gamma, bias-update modes only
logging_steps: 1                  # also the moe/* summary period
```

[Performance & balancing flags](../reference/configuration-reference.md#performance--balancing-flags) has the defaults and full descriptions.

## Writing custom callbacks

Subclass `transformers.TrainerCallback` and override the hooks you need. Every hook takes `args`, `state`, `control` and `**kwargs`. HF's `CallbackHandler` passes `model`, `processing_class`, `optimizer`, `lr_scheduler` and the two dataloaders, but not `trainer`.

```python
class LossSpikeCallback(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and logs.get("loss", 0) > self.max_loss:
            control.should_training_stop = True   # also: should_evaluate/save/log
```

On a distributed run, gate the prints in your callback on `is_global_main_process()` (`halo/runtime/ranks.py`), and unwrap FSDP/DDP before calling `.generate()`. Wrap collectives in `barrier()`. Any gate on participation must be rank-uniform. Setting `control.should_training_stop = True` on a plain `TrainerCallback` stops the loop with a rank-0 warning and still exits with code `0` (`halo/entrypoints/script.py`); to exit nonzero after distributed teardown (`EarlyStopExit`, exit code 1), subclass `StopsTrainingEarly` (`halo/callbacks/early_stop.py`) and set `self.stopped = True` (plus an optional `self.stop_reason`) on every rank. If a callback is reusable, put it in `halo/callbacks/` and import it from its own module, because the package init does not re-export anything.
