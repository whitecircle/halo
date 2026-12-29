# Training Callbacks

Callbacks extend `transformers.TrainerCallback` to log metrics, generate samples, schedule hyperparameters and balance MoE routers. They live in `halo/callbacks/`.

Scripts wire them up in `configure_balancing_and_build_callbacks(...)` (`halo/entrypoints/script.py`). There, `configure_moe_balancing` (`halo/callbacks/balancing.py`, collective) resolves, agrees and applies `moe_balancing`, then `build_run_callbacks` (`halo/callbacks/factory.py`) builds the roster for that mode. `run_trainer` then moves HF's report-to integrations to the end. HF fires them before user callbacks, so without this reorder every key added via `logs.update(...)` is lost.

## Built-in callbacks

| Callback | What it does | Enable |
|---|---|---|
| `ParameterStatsCallback` | Param counts, modules, dtypes at train begin | Always, on toolkit scripts |
| `GenerateExamplesCallback` | Eval-time sample generations | `generate_eval_examples: true` |
| `DriftProbeCallback` | `eval_drift/*`: how far the first reply token has moved from the starting model's on unrelated prompts | `drift_probe_dataset` set, SFT only |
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

On `on_train_begin`, the main process prints parameter counts, a per-module breakdown and a dtype and memory table. The breakdown collapses numeric layer indices to `X`, so identical layers group together. Every count is this rank's local share (`local_numel`). The callback runs after wrapping, where a plain `numel()` would report FSDP2/TP DTensors globally and FSDP-ignored EP expert tensors locally, and summing them would mix the two scopes.

### GenerateExamplesCallback

The callback generates text samples on `on_evaluate` and logs them as a table (`Prompt`, `Completion`, and `Chosen` / `Rejected` on preference rows) to the first backend in `report_to`, `wandb` or `clearml`.

Scripts build it via `GenerateExamplesCallback.from_config(...)`, which returns `None` unless `generate_eval_examples` is set and the generate split has tokenized `input_ids` (not the case for the VLM path).

Under DDP, the samples are split across ranks and gathered on rank 0. Under FSDP2 and EP/ETP, every rank generates together, always greedily, because ranks that reach EOS at different times would hang the collective. TP, CP and PP skip generation, since sharded DTensors, Ulysses attention and partial stages cannot decode. Gradient checkpointing is restored module by module.

### DriftProbeCallback

A fine-tune can score well on its task while the model stops working on everything else. This callback shows it during SFT: at every evaluation it reads the model's next-token distribution right after each prompt of `drift_probe_dataset`, a chat dataset unrelated to the task, and compares it with the starting model's. It generates nothing and stops nothing.

| Key | Meaning |
|---|---|
| `eval_drift/first_token_kl` | Mean KL from the starting model's distribution to the current one, on the starting model's top 64 tokens plus one bin for the rest |
| `eval_drift/first_token_flip` | Share of prompts whose most likely first token is no longer the starting model's |
| `eval_drift/task_open_rate` | Share of prompts whose most likely first token is one that the task's own replies open with |

A log line at each evaluation also lists the five most common first tokens, so you can see what the replies are turning into.

Read the metrics as graded signals, because KL and flip have no safe fixed threshold. In 12 fine-tunes of Qwen3-30B-A3B, healthy checkpoints reached a KL of 1.1 while the broken ones ran from 1.5 to 7. On a task whose replies all open with `[`, the task-open rate over math prompts stayed within 7 points of the share of GSM8K answers lost.

The task-open rate says little on a task whose replies open like ordinary prose. The line logged at train begin gives the starting model's own rate to compare with. A chat template that opens every reply with the same control token, such as GPT-OSS's `<|channel|>` or a reasoning model's `<think>`, keeps KL and flip near zero and the task-open rate near 1 whatever happens after that token.

The probe takes up to `drift_probe_rows` prompts in a fixed seeded order, passing over any longer than `max_length`. It reads each row through `conversation_field`, drops the reply the row ends on and renders the rest with the run's chat template and `system_prompt`. The task's opening tokens are the smallest set that covers 90% of the replies in a sample of 4,000 training rows. If no reply follows the template's generation prompt, or if a template without one ends user and assistant turns on the same token, the callback warns and leaves `task_open_rate` out.

The reference is taken at train begin, before the first update, and saved in each checkpoint's `trainer_state.json`. A resume continues with it, and raises if the checkpoint carries none or if the prompts changed.

Every rank runs every prompt, because the forward is a collective under FSDP2, EP, ETP and TP. An evaluation of 400 prompts takes 2.3 s on Qwen3-30B-A3B under EP on 2 B300s. The config is refused under PP and CP, on image data, with `token_sources` and with `eval_strategy: "no"`.

### EfficiencyCallback

The callback tracks token throughput, step time and GPU memory, with tokens/s/GPU as the headline. MFU, S-MFU and achieved TFLOPS are computed every step but only logged under `report_mfu_diagnostics: true`. They are still available on `efficiency_cb.mfu` / `.smfu` / `.tps` / `.memory`, and `.measured_step_times` holds every measured step's unrounded time in seconds. The first two steps are warmup.

| Key (each as `step_*` and `avg_*`) | Meaning |
|---|---|
| `tokens_per_second` | `cluster_tokens_per_second` / world size: the headline number, comparable across parallel layouts of one model on the same rows |
| `cluster_tokens_per_second` | Unique cluster tokens over step time: each data-parallel replica's batch once, however many TP, expert-TP, CP or pipeline ranks share it |
| `step_time_seconds` | Optimizer-step time from the end of the previous step to the end of this one, between CUDA events on the current stream. It includes the host time between steps (the log, the next batch's fetch), so the steps sum to the wall clock they span, and nothing drains the device for it. The run's first step, and the first step of each epoch or after an evaluation or a save, is measured from its own start |
| `data_wait_seconds` | Seconds the step spent blocked fetching its micro-batches from the train loader (host `perf_counter` around each `next`, no device sync), the mean over ranks from the step's one existing all-reduce, logged as `step_data_wait_seconds` and `avg_data_wait_seconds`. Near zero when the loader keeps ahead of the GPU; with `dataloader_num_workers: 0` the collation itself shows here |
| `mfu_percent`, `tflops_per_sec` | Against the MFU reference peak in `halo/hardware.py`, a registry value per GPU and precision: bf16 2,250 TFLOP/s on a B300, above the sustained GEMM peak measured on one ([GPU Training Theory → MFU](../reference/gpu-training-theory.md#mfu)); `0.0`, with a startup warning, for an undetected GPU or a GPU/precision pair it lacks |
| `smfu_percent`, `smfu_tflops_per_sec` | MoE-aware twin, crediting only the experts that fire; sparse models only |

The memory keys have no prefix: `allocated_gb`, `reserved_gb`, `peak_allocated_gb` and `training_peak_allocated_gb`. If you set `num_full_model_params`, `distributed_efficiency` is added.

The callback is off by default because MFU is misleading for multi-sequence trainers: DPO, SMPO and reward forward both chosen and rejected, and distillation also runs the teacher. If you turn it on, it sets `include_num_input_tokens_seen="all"`, which makes each micro-batch add its attended tokens on the device. At the end of the step, the callback sums the step over the world in the same host read as the step's attention work and data wait, while HF's own count gathers and syncs on every micro-batch. Without the callback, the count is summed at each log and before each save, so it is exact in the logs and in `trainer_state.json` but lags between them in the state a callback sees.

The reference peak depends on `lowp_precision` only on the native path. Both native `fp8` and native `mxfp4` are scored against the fp8 peak, since the `mxfp4` kernel multiplies an fp8 activation by the fp4 weight and DeepGEMM issues that MMA at the fp8 rate. The simulated path runs bf16 matmuls and is scored against the bf16 reference peak. S-MFU scales the expert term by `(top_k / num_experts) × ep_size`, and `expert_tp_size` already divides the local expert parameters.

Throughput counts attended tokens, never padding (`count_attended_tokens`, `halo/trainers/metrics/token_metrics.py`). A token group is `input_ids` or any `<group>_input_ids`, such as SMPO's prompt, chosen and rejected or the embedding columns. For each group, the count is the `attention_mask` sum. Without a mask, it is the sum of the `row_lengths` a packing collator emits for rows it keeps apart under pipeline parallelism, or failing that the last `cu_seq_lens_q` offset, or else the element count.

SMPO counts a prompt once even though its forward runs it with both completions. Online GRPO's loader yields prompts, so TRL adds a round's attended prompt and completion tokens to `num_input_tokens_seen` in the step that builds the round. SDPG's teacher forward is not counted. A step has no usable count if there is no counter, if it does not build a round because `steps_per_generation` is greater than `gradient_accumulation_steps`, or if the delta is implausible. The step then logs an estimate based on padded length, `per_device_train_batch_size × gradient_accumulation_steps × max_seq × 0.8`, and warns once.

Three cumulative token counters nest:

- `num_input_tokens_seen` counts attended tokens under `include_num_input_tokens_seen: all`, the EfficiencyCallback's mode.
- `num_attended_tokens_seen` runs on SFT, DPO, KTO and reward, and counts each batch once across its TP/ETP/CP group.
- `num_unmasked_output_tokens_seen` counts tokens with `labels != -100`, or the completion mask.

Only the first survives a resume, through `trainer_state.json`, and it is also what drives throughput. If you resume from a `trainer_state.json` written when the counter included padding, the run continues from that saved value.

### MoEMetricsCallback

This callback tracks per-expert load for any MoE model with a declared router. A forward hook on each router counts the experts it selected, accumulates the counts across micro-batches, all-reduces them and injects the `moe/*` keys. It is on by default and is a no-op for dense models.

| Metric (`moe/`) | Meaning |
|---|---|
| `load_max` | Max per-expert share, normalized to uniform routing (>1 = hot expert) |
| `load_min` | Min per-expert share (→0 = dead or cold expert) |
| `load_cv` | Coefficient of variation across experts; 0 = perfect balance |
| `dead_frac` | Fraction of experts that got zero tokens this step |
| `load_max_first` / `load_max_last` | Max-load ratio for the first / last MoE layer |

The callback counts the router's own selection, not `topk(router_logits)`, because a DeepSeek-style router selects over biased scores inside an `n_group` mask while publishing raw logits. It finds the routers through transformers' `_can_record_outputs["router_logits"]` declaration. For one that returns logits alone, it re-ranks them and warns once. The counters are zeroed every step, after being added into the run's totals ([below](#expert-token-counts-over-the-run)), and `log_every_n_steps` follows `logging_steps`.

It emits nothing in three cases:

- Under either bias-update mode, where `BalancingBiasCallback` emits the same keys from its load counter.
- Under pipeline parallelism, where it is not wired, because the stage forwards return bare tensors without `router_logits`. For load metrics there, use `bias_update` on a family whose EP layers export the bias.
- Where `output_router_logits` is off, either because the balancing strategy forced it off or because it was never set. The flag costs a `[B*S, num_experts]` tensor per MoE layer per forward and adds the aux loss, so metrics never enable it. You can opt in via `model_init_kwargs`.

Two live paths bypass the hooks even when they are wired: an EP layer that routes without the HF router module (`SEVERS_AUX_LOSS`: Bailing/Ling, Inkling, DeepSeek-V4, Nemotron-H, Muse Spark) and a GRPO trainer that takes log-probs from the backbone alone. Both warn once after the first step. Use `bias_update` there.

### Expert token counts over the run

Both load callbacks also add each step's counts to a running per-layer, per-expert total, whether the step is logged or not, on each rank and with no collective. At every checkpoint, the trainer reduces the totals and writes `moe_expert_token_counts.json` into the checkpoint before `trainer_state.json` is published, so a complete checkpoint has the file. A resume reads it back and continues the count. A checkpoint without the file starts the count at the resume.

| Field | Meaning |
|---|---|
| `format_version` | The record's schema version, 1. A resume refuses any other on every rank |
| `counts` | `[num_layers][num_experts]` routed token slots, layers in model order across every pipeline stage. Each layer sums to tokens × `top_k`, padding positions included, times its passes on a looped model |
| `passes_per_layer` | Present only on a looped model (Inkling-2-Mini): each layer's calls per forward. A looped layer's router runs once per pass and its counts add every pass, so they are not divided out |
| `first_step`, `last_step` | The optimizer steps counted, both included |
| `top_k` | Experts per token |
| `discard_slot_last` | The last column is a discard slot (Zaya), not an expert |

Unlike the `moe/*` shares, raw counts would show every duplicate. TP and expert-TP partners route the same tokens, so their sum is divided by `ParallelismConfig.router_token_replicas`, while CP partners route different chunks and add.

If partners route the same tokens differently because a tie broke another way, the save warns and rounds each expert's count independently. The layer's total can then miss tokens × `top_k` by up to half the number of experts. A checkpoint recompute and a no-grad forward add nothing to the counts (`counts_toward_expert_load`).

Every position the router sees is counted, including padding, because the experts compute it too. On a padded batch, a layer sums to (tokens + padding positions) × `top_k`. In both callbacks, a tree-packed SFT row counts a shared token once per example that contains it, and the bias update counts by the same weights. If neither callback counts, no file is written. The file is run state, like `trainer_state.json`, so an export that drops the resume state drops it too.

### BalancingBiasCallback

This callback implements DeepSeek-V3's auxiliary-loss-free router balancing (`halo/callbacks/balancing.py`). The bias is added to the detached top-k scores, so gradients flow through un-biased gating weights and quality matches a run without balancing.

The update is `b_i ← b_i + γ · sign(mean_count − count_i)` over the tokens routed to expert *i* in the last step, summed across ranks. It runs every step at the rate `router_balancing_rate`. Only the `moe/*` summary is periodic, every `logging_steps`, because it ends in a host sync. `exclude_last_slot` follows the router class attribute `_has_discard_expert_slot`.

`bias_update` has an **export contract**: it is only accepted where the trained bias reaches exported state that a serving engine loads, so the trainer and the server route on the same bias. A family meets the contract with a native buffer, an adopted native slot or a materialized zero buffer plus its config flag. An adopted slot is an `nn.Parameter` re-registered as a persistent buffer under the same key and frozen out of gradient training.

| Family | Exported balancing slot |
|---|---|
| Zaya | Native persistent `balancing_biases` buffer, in every parallelism mode |
| GPT-OSS | `router.bias`, the hub router's own logit-space bias |
| GLM-4, Laguna, GLM-5 Next, Inkling, Inkling 2, DeepSeek-V4, Step-3.7, Nemotron-H, Muse Spark | `gate.e_score_correction_bias` (Laguna's hub spelling: `experts.e_score_correction_bias`) |
| Bailing / Ling | The hub gate's persistent `expert_bias`, adopted whole, with no side-buffer fallback |
| LFM-2 | The block's `expert_bias`, materialized with `use_expert_bias` flipped on for the export |
| Qwen3, Qwen3.5/3.6, Qwen3-Next, Qwen3.8-Flash-Next, Qwen4, Mistral4, Cohere2 MoE | None — `bias_update_transient` only |
| Gemma 4 | None, and no balancing route at all ([below](#gemma-4-has-no-balancing-path)) |

The contract is checked on the enabled tree, not the class declaration, so a renamed upstream slot, or one already FSDP-sharded as a DTensor, falls back to the side-buffer and `bias_update` then raises. Bailing has no fallback at all (`_supports_transient_balancing_bias = False`). A family on a weight-sync client's `DROPPED_BALANCING_BIAS_MODEL_TYPES` (Laguna on vLLM) gets a warning that names that client's `ENGINE_RELEASE`, because the engine's loader skips the exported key and a copy served there never routes on the trained bias.

> [!WARNING]
> **Scale the rate with the injection space**
>
> The side-buffer families add the bias to **softmax probabilities** of scale `1/num_experts`. The default of 1e-3 is one sign step of about 50% of uniform at 512 experts, and the callback warns past 25%. GPT-OSS's adopted `router.bias` is in **logit space**, where 1e-3 is sub-ULP in bf16, so raise it toward 1e-2 there and watch `moe/load_cv`.

`bias_update` needs the EP layers (`ep_group_size > 1 or use_grouped_gemm`), so `expert_parallel_size=1` still qualifies when grouped GEMM is on. Without them, or on a dense model, an explicit `bias_update` raises because it would balance nothing. Routers with a native buffer (Zaya) are the exception. `bias_update_transient` is refused under pipeline parallelism.

### GradientCheckpointingPlanCallback

`gradient_checkpointing_plan: auto` starts every launch fully checkpointed and measures step 2, which is the first step at the steady-state footprint (step 1 allocates the optimizer moments and runs the JIT warm-ups). From that one step it predicts the peak of every lighter policy: no checkpointing, then `every_n_layers` 8, 4, 3 and 2, each checkpointing more layers than the last. It then applies the lightest policy whose predicted peak fits within 85% of device memory. Under EP the limit is 75%, because dropless routing moves the hot rank's receive count between steps. The callback is in `halo/callbacks/gradient_checkpointing_plan.py` and the policy math is in `halo/models/gradient_checkpointing_plan.py`.

- **The layers** are the text decoder list. A multimodal checkpoint's vision blocks checkpoint too, but a text run never calls them, so they keep their flags and are not counted.
- **The readings** are the peak before each micro-step's first backward recompute, the peak before the optimizer step, the step peak, the allocation one layer's recompute leaves (its uncheckpointed activations) and a checkpoint's input. They are all host-side allocator stats. Early stop is disabled for that step, so a non-reentrant recompute runs to the end of its layer. The optimizer phase is the same under every policy, so only the forward and backward phases grow.
- **The budget** is taken on the smallest device across the ranks, minus the memory outside the allocator (the CUDA context, DeepEP and NCCL buffers). It is then scaled by the allocated-to-reserved ratio of the most fragmented rank at the measured step, since a device holds what its caching allocator reserves.
- **One plan** is chosen for all ranks. The ranks' fingerprints must agree at startup. An all-reduce combines the readings before the choice: MAX of the peaks, the recompute, the reserved-to-allocated ratio and the non-allocator bytes, and MIN of the input. The resolved plan is then checked for agreement, and a divergence raises on every rank.
- **The switch** only flips the decoder layers' `gradient_checkpointing` flags, following transformers' `index % k == 0` rule. The installed checkpoint function stays the same (the scoped, reentrant one under EP, CP and MoE). Because a policy replays the same forward, losses and gradients match full checkpointing bitwise where the kernels are deterministic.
- **The record** is `_halo_run_plan.json` in `output_dir`, written by the save rank or ranks like `run.log`. It holds the applied plan, whether the run finished training on it, and a fingerprint of that plan: model type, decoder-layer count, hidden and vocabulary size, attention backend, `max_length`, batch size and accumulation, world size and parallel layout, GPU model and memory, and the torch and transformers versions. It is written unfinished when the plan is applied and marked finished when training ends. Exports and Hub pushes leave every top-level `_*` entry behind, including this one.
- **The floor** comes from that record. The next launch into the same `output_dir`, whether a resume or a relaunch after a crash before the first checkpoint, still measures. After an unfinished plan (an OOM, a crash or a preemption) it checkpoints at least one step more than that plan, so a plan never replays into the same OOM. If that plan was already full checkpointing, it stays full. A finished plan, or one made for other inputs, sets no floor. On a per-node filesystem, each rank reads its own node's copy and the world takes the highest floor. To plan without a floor, delete the file on every node. A timestamped `output_dir` (strftime directives) starts a new directory, so it gets no floor.
- **The rows** must be packed, so that every micro-batch carries up to `per_device_train_batch_size` × `max_length` tokens: SFT with `packing: true` on a raw dataset, or a corpus pre-processed packed (whose saved metadata overrides `packing`). The measured step must hold the run's largest micro-batch. With rows short against `max_length`, nearly every pack is full. If packs fill unevenly, as when documents are close to `max_length` under `bfd`, the measurement can come in low over few micro-batches, and an OOM then floors the next launch.
- **Refused** at startup are pipeline parallelism, `torch_compile`, activation offload, an explicit `every_n_layers` and a run with checkpointing off. `auto_find_batch_size` is refused because it answers an OOM by halving the batch, and so are trainers that generate rollouts, because TRL re-enables checkpointing around generation. Rows the collator does not pack are refused too (every trainer but SFT), as are multimodal rows and text decoder layers that are not `GradientCheckpointingLayer` (model-level checkpointing). A model that loops some of its layers is also refused: Inkling-2-Mini's unchecked looped layer keeps an activation set per pass.

On 8× B300 (1.2.0), packed dense SFT at s8192 resolves to no checkpointing and runs 25.5% faster than full checkpointing; packed dense SFT at s32768 and Qwen3.5-35B-A3B ep8 match the best fixed policy within 0.4%.

### VariableSchedulerCallback

This callback schedules any numeric attribute on the model over training (`halo/callbacks/variable_scheduler.py`): `min_log_prob` for offline GRPO and `target_margin` for SMPO.

```python
VariableSchedulerCallback("min_log_prob", -2.0, -5.0)
```

The attribute is set on the model the Trainer passes in, unwrapped past a DDP/FSDP `.module`, so the loss reads the scheduled value. It moves linearly from `initial_value` to `final_value` over `max_steps`, then holds. A run with no training steps raises when training begins.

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

The coefficient comes from the model config. Setting `router_aux_loss_coef` on a TRL trainer config raises at construction, so set it through `model_init_kwargs` instead. TRL's own loss receives the mode's coefficient only for DPO and KTO ([Where `aux_loss` is inert](#where-aux_loss-is-inert)).

Both bias modes force `output_router_logits=False`, overriding `model_init_kwargs`, because the EP bias path bypasses the HF router module the recorder hooks. Leaving it on would return an empty `router_logits` tuple, and `load_balancing_loss_func` would raise `IndexError`. These writes are run-scoped, so every exported `config.json` carries the hub's coefficient and flag.

`aux_loss` sets `output_router_logits=True` only when `router_aux_loss_coef > 0`. Without a usable coefficient, or where the EP layers sever the aux path (DeepSeek-V4), it leaves the flag off and warns, because TRL would otherwise read an `outputs.aux_loss` that those models never populate. With a usable coefficient, it raises if the `forward` declares no `output_router_logits` parameter. HF's config fallback lives on that parameter, so a forward that only reads the flag from `kwargs` never reaches the aux term. The probe reads the model under its PEFT or CP wrapper, both of which pass the flag through.

Under pipeline parallelism no stage runs the `*ForCausalLM.forward` that adds the term, so a mode that resolves to `aux_loss` (including `auto`) at a positive `router_aux_loss_coef` raises at the split. Balance with `bias_update` where the family exports it, or `none` ([PP + EP](../parallelism/pipeline-parallelism.md#pp--ep-moe)).

The SFT trainer applies the term once per optimizer step, weighted by `router_aux_loss_coef`. It averages the window's micro-batch aux losses, and the gradient sync averages them over ranks. In each eval batch it adds the term once at that coefficient, so `loss` and `eval_loss` both read as the language-model mean plus `router_aux_loss_coef × aux_loss`.

HF's `num_items_in_batch` path multiplies every micro-batch loss, train and eval, by the process count and sums the accumulation window. That is correct for the token-summed cross-entropy, but it would weigh the per-micro-batch aux mean `world_size × gradient_accumulation_steps` times its coefficient (`world_size` times in eval), so `DistributedSFTTrainer._weigh_router_aux_loss` rescales the term. When HF withholds the labels from the forward, the forward does not add an aux term, so the trainer adds it itself. HF does this under a label smoother (`label_smoothing_factor`) or a TRL `compute_loss_func` (`loss_type: dft` with Liger off). Both this rescale and the CP model read the coefficient through `require_router_aux_loss_coef` (`halo/models/moe/config_fields.py`), which raises if the config declares none. CP computes its own mean, so it needs no rescale.

The resolved mode is reconciled world-wide with precedence `bias_update > bias_update_transient > aux_loss > none`, so every rank runs the same collectives.

### `aux_loss` under gradient checkpointing

Every MoE run with gradient checkpointing is reentrant, so a checkpointed layer's original forward runs under `no_grad`. transformers collects `router_logits` in that pass, so on its own the layer's aux term reaches the loss with no graph and adds no router gradient.

`aux_loss` therefore installs `install_router_aux_gradient` (`halo/models/moe/router_aux_gradient.py`) on the module that collects the logits, the innermost one that declares `router_logits` in `_can_record_outputs`. Each tensor collected under a checkpoint's `no_grad` pass becomes a carrier whose backward keeps the gradient the loss gives it. Then, in the layer's recompute, an identity node on the output of the block that owns the router passes that gradient to the router's recomputed logits.

The gradient is the family's own `load_balancing_loss_func`, differentiated by autograd. The load pooled over all layers, the attention mask, `router_aux_loss_coef` and the trainer's loss scaling all apply exactly as they do without checkpointing. This holds whichever consumer adds the term: the model forward, a fused-loss forward, the CP wrapper or TRL's KTO. The coefficient is left as configured, so the logged `loss` and `aux_loss` are the same as without checkpointing. Logits collected with a graph, either from a run without checkpointing or from the layers `every_n_layers` leaves unchecked, use the native path, so the term is not counted twice. EP needs no collective, since each rank computes its aux loss from its own tokens, as HF does.

The hooks raise on every case they cannot route, rather than silently dropping a gradient:

- a kept gradient that no recompute took by the end of the backward
- one backward carrying the aux loss of two checkpointed forwards
- a router run twice in one checkpointed forward, or first seen after the model's first forward
- recomputed logits of another shape
- an owning block that returns no hidden-state tensor

If a model declares no `router_logits` capture, it gets no hooks and a warning, since its checkpointed layers' aux term reaches the logged loss without a router gradient.

### `auto` resolution per family

`auto` proposes `bias_update` on any of three signals:

- a native `balancing_biases` router (Zaya)
- EP layers that sever the aux-loss path (DeepSeek-V4, Bailing, Inkling, Nemotron-H, Muse Spark)
- a `forward` taking no `output_router_logits` while an EP layer accepts the bias

It only commits where the bias would land in exported state. GLM-4 MoE Lite, LFM-2 and Step-3.7 qualify on the third signal, since none of their modelings has aux-loss machinery. GLM-5 Next does not: its forward honors the flag, so `auto` gives `aux_loss`, but the exported slot still takes an explicit `bias_update`, as on Laguna.

Mistral4 and Cohere2 MoE have no slot and resolve to `none`, warning that `bias_update_transient` is the deliberate opt-in.

`aux_loss` comes next, for the families whose `forward` declares the parameter: GPT-OSS, Qwen3, Qwen3.5/3.6 (multimodal and text-only), Qwen3-Next, Qwen3.8-Flash-Next, Qwen4, Laguna, GLM-5 Next. If the `forward` does not and no EP layer accepts a bias either, the model has no balancing route, so `auto` resolves to `none` with the reason. An explicit `aux_loss` there raises at a positive `router_aux_loss_coef` and otherwise leaves the flag off and warns.

GLM-4 MoE Lite, LFM-2 and Step-3.7 behave the same way under `use_grouped_gemm: false` at `ep_size = 1`. With no EP layers to carry the bias, the run trains unbalanced.

### Gemma 4 has no balancing path

`auto` resolves Gemma 4 to `none` with a warning, because its EP layer accepts no bias, no router ships a `balancing_biases` buffer and its `forward` declares no `output_router_logits` parameter. An explicit `bias_update` raises, since the router lives in the parent decoder layer, not in the EP module. An explicit `aux_loss` finds no `router_aux_loss_coef` either, so it forces the flag off and warns.

Gemma 4 gets no balancing and no `moe/*` metrics either way. Setting `output_router_logits: true` in `model_init_kwargs` does not restore them, because no Gemma 4 config level declares the field and the override is rejected at load. Every shipped Gemma 4 config sets `moe_balancing: none`.

### Where `aux_loss` is inert

`*ForCausalLM.forward` adds `router_aux_loss_coef * load_balancing_loss_func(...)` only when `labels is not None`, so `aux_loss` balances experts under SFT and pretraining, with or without [gradient checkpointing](#aux_loss-under-gradient-checkpointing). Under DPO and KTO, TRL's `DPOTrainer` and `KTOTrainer` add the term themselves, at the coefficient the balancing mode put in effect. Everywhere else the term never reaches the loss:

- SMPO and reward run the forward without `labels`, and neither adds the term.
- Teacher and self distillation strip `labels` for full-vocabulary logits.
- Classification and embedding train non-causal heads, so the causal-LM forward never runs.
- Offline, online and async GRPO use a per-token log-prob loss, so the mode warns and leaves the flag off. If `output_router_logits` is already on at a positive `router_aux_loss_coef`, an explicit `aux_loss` raises at construction.

Each trainer class declares in `ROUTER_AUX_LOSS_ADDED_BY` what adds the aux term: the model's `labels` forward (`DistributedSFTTrainer`), TRL's own loss (`DistributedDPOTrainer`, `DistributedKTOTrainer`), or nothing (every other trainer). An explicit `aux_loss` on a trainer that adds nothing raises, and an `auto` resolution on such a trainer turns `output_router_logits` back off.

Under online and async GRPO, syncing weights to a live rollout engine also downgrades both bias modes to `none`. The sync ships parameters, and no bias that moves is one: an adopted native slot is a buffer, and a transient bias is a plain attribute. A bias the generator never sees would push the trainer's routing away from the trajectories the generator produced. Ling 2.0's `gate.expert_bias` does go with the push, at its checkpoint value ([Partly loaded layers](../infrastructure/rollout-servers.md#partly-loaded-layers)).

These runs have no router balancing on any family, since `aux_loss` is inert under the same loss.

### The balancing sidecar

Every bias mode checkpoints its biases to `router_balancing_biases.pt` on the FS-aware save rank and restores them on resume.

The restore is all-or-nothing across ranks, so it raises if the file is missing or torn on some ranks. It also raises if a saved bias has a shape that does not match the live router, since `copy_` could otherwise broadcast into it. A checkpoint without the file keeps the zero-init biases and warns. A sidecar that matches no live router drops every trained bias and warns, and a weight-sync RL leg does the same to a `bias_update` checkpoint.

The PEFT merge (`merge_peft_adapters.py`) writes the sidecar into the model's native slots, materializing a config-gated slot the base lacks, since a merge starts from base weights that never saw the sign updates. A full checkpoint already has the biases in these slots, so `convert_to_bf16.py` reads them back from its shards at the trained fp32. A router with no slot trained a transient bias that neither tool can carry, and both tools name such routers in a warning. Saves keep balancing tensors at their trained fp32, because a bf16 round trip would quantize away several 1e-3 steps.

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

On a distributed run, gate prints on `is_global_main_process()` (`halo/runtime/ranks.py`), unwrap FSDP/DDP before calling `.generate()`, and wrap collectives in `barrier()`, making sure any participation gate is rank-uniform. Put a reusable callback in `halo/callbacks/` and import it from its own module, since the package init re-exports nothing.
