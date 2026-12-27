# Memory and Throughput

Generation is usually the bottleneck in an async GRPO step. In the training forward, the logits plane
is usually the memory bottleneck.

## The logits plane

TRL computes the per-token log-probs in GRPO from the full `[B, T, vocab]` logits tensor. For a 24k-token trajectory, this is about 9 GiB of bf16 logits with gpt-oss's vocabulary of about 201k tokens. The log-softmax saved for the backward roughly doubles that.

Neither EP nor TP reduces the logits plane, because EP and MoE TP keep `lm_head` whole and dense TP gathers the full-vocabulary output on every rank. You have two levers that do help:

- [Chunked log-probs](#chunked-log-probs) remove the plane.
- With `per_device_train_batch_size: 1`, both forwards chunk to this many rows, so the peak memory tracks the longest single row.

When chunked log-probs are off, every GRPO trainer checks the size of the logits plane against the free device memory when it is constructed. The size is `rows × (completion width + 1) × vocab × 4 B`.

Online SDPG also counts the teacher's plane while its OPD term is on. The teacher's plane is 2 B per logit in bf16 and 4 B in fp32 ([Online SDPG](../distillation/online-sdpg.md#what-to-watch)).

- **Rows**: `per_device_train_batch_size`, or `per_device_eval_batch_size` if evaluation runs and that is larger.
- **Width**: `rollout_max_tokens`, or `max_train_row_tokens` if you set `train_on_sampled_tokens: false` (the context window if that is unset). For online and offline GRPO, it is `max_completion_length` instead ([`use_chunked_grpo_logprobs`](../../reference/configuration-reference.md#offlinegrpoconfig)).
- **Verdict**: The check raises on every rank if the plane doesn't fit, and warns if the plane takes more than half of the free memory.

The estimate is a lower bound: it covers one forward chunk, a single-row fallback trajectory is wider than a turn, and a model left on the host (accelerate's own FSDP) is weighed against an empty device.

## Chunked log-probs

Setting `use_chunked_grpo_logprobs: true` (off by default) removes the logits plane. Log-probs are then computed from the backbone's `last_hidden_state` using a chunked (sequence × vocabulary) matmul (`halo/kernels/head_logprobs.py`, driven by `halo/trainers/grpo/logprob_scoring.py`), so the peak follows the tile size. All of the code-contests recipes set this. Online and offline GRPO take the same flag.

- **Precision.** The logits and log-probs are kept in fp32, within 5e-3 nats of an fp64 reference. The backward uses bf16 for its operands, but accumulates in fp32. A caller's autocast is disabled inside the sweep, so fp32 activations (QLoRA's) take fp32 head GEMMs in both directions, on the CUDA cores. The full path rounds logits to bf16, and both engines do this by default. On a single hidden state, that rounding is 0.014 to 0.035 nats mean absolute by family, with signed means of at most 0.005. On tokens above p 0.1 it is 0.006 to 0.016. At the largest logits it reaches 0.08 to 0.20 nats ([fp32 heads on the engines](../../infrastructure/rollout-servers.md#throughput)).
- **Cost.** The backward recomputes the tiles, which costs about as much as the full path. The following numbers are from 1.1.0, where the tiles ran eagerly. The Qwen3-8B head at 8k tokens took 51 ms forward+backward on a B300. For Qwen3-8B at 8,192 tokens, offline GRPO on 8 B300s ran 18,367 tokens/s per GPU, against 19,266 on full logits. For gpt-oss-20b `ep8` at 4,096 tokens, it ran 9,042 against 8,980. `tests/gpu/profiling/benchmark_head_logprobs.py` times the head alone at the Qwen3-8B, gpt-oss-20b and Gemma 4 26B-A4B shapes, including a cold compile. Each LoRA adapter on `lm_head` whose input carries a gradient adds an fp32 `[N, H]` gradient for that input, on top of the hidden state's.
- **Support.** The sweep works with FSDP2, ep1/EP and attention-only TP. An online GRPO multimodal batch takes the full path. In offline GRPO, the sweep's backbone forward gets the pixels, and an image batch of two or more rows that would forward one row at a time is refused ([Offline GRPO → Images](../grpo/offline.md#images)). A LoRA adapter on `lm_head` trains through the sweep, which adds the low-rank pair to each tile and never builds `W + B·A`. A `modules_to_save` head follows the active or disabled adapter state. A DoRA or other LoRA variant, a replaced head forward, or another PEFT layer on the head is refused at construction. Use an unmodified plain Linear head or the full-logits path.
- **Candidate targets.** `targets` may also have shape `(..., m)`, where column 0 is the sampled token and the remaining columns are the sampler's candidate ids. Any negative id is masked (log-prob `-inf`, no gradient). The `m` log-probs of a position share its one `log Z`. The forward gathers them per vocabulary tile, and the backward scatter-adds their gradients, with the softmax term weighted by their sum, so no `[rows, vocab]` plane or `[rows, m, vocab]` one-hot exists. This form compiles its own forward and backward graph at its first call, and a run with `score_centering_top_k` makes that call at construction ([Score centering](objective.md#score-centering)).
- **Compiled tiles.** On CUDA, everything a tile does after its GEMM runs as one `torch.compile`d graph per direction. The forward graph covers the head transform, the online softmax, the target pick and the entropy, and the backward graph covers the softmax gradient, already in the GEMM dtype. The compile is `fullgraph` with dynamic shapes, in-process on one compile thread, under inductor's `deterministic` mode, so ranks that see the same tiles (TP and ETP replicas) and reruns get the same kernels. A compile failure raises. With `TORCHDYNAMO_DISABLE=1`, the same tile functions run eagerly, which costs a few 256 MiB tiles more peak memory and more memory traffic. It also disables every other `torch.compile` in the process, including FlexAttention's.
- **Graphs.** The first chunked step compiles one graph per direction for the head path (bias, logit scale and softcap each present or not), plus one more for the entropy-carrying forward. New row counts, vocabularies, temperatures and head scalars reuse these graphs. So do a tile that is one row or one column wide (run eagerly), targets that are a slice of a wider batch, an expanded upstream gradient, a caller's autocast, and a bias of any dtype, trained or frozen. Each of the following compiles one more graph: a second head path or activation dtype in the process, a caller's `inference_mode`, toggling `torch.use_deterministic_algorithms`, and a first tile as tall as it is wide (a vocabulary of at most 4,096). Dynamo allows 8 graphs per tile function, and under `fullgraph` the 9th raises.

The sweep applies the family's head transform, such as Gemma's softcap, Cohere's `logit_scale`, Granite's `logits_scaling`, or Inkling's μP division and vocabulary cut. The transform is checked against the family's own forward at construction (`halo/models/head_transform.py`), and a mismatch is refused. If you add a new family, declare its transform ([Adding a Model](../../models/adding-a-model.md#declare-the-head-transform)).

Under FA4, at `per_device_train_batch_size: 1`, or on an offline GRPO [row-position family](../grpo/offline.md#row-positions), rows are trimmed to their real span and the backbone is run once per row. The real completion tokens of all the rows are then covered by a single head sweep.

With one forward per row, a single backward recomputes each checkpointed decoder layer once per row. Each forward registers FSDP2's post-backward hook, so the gradient for each row is reduce-scattered inside that backward. There is one reduce-scatter per decoder-layer shard group per row, which overlaps the backward, or one per window if you use `fsdp_defer_grad_sync` ([Layers recomputed more than once per backward](../../parallelism/data-parallelism.md#layers-recomputed-more-than-once-per-backward)). If you have a single EP group, the experts' divide waits for the optimizer step ([Gradient synchronization](../../parallelism/expert-parallelism.md#gradient-synchronization)).

## Context budget

Keep the trajectories you train on within the context window that you serve them in.

Only the last turn keeps its reasoning, so the budget is:

`prompt + last-turn(reasoning + answer) + Σ other-turns(answer + tool output)`

The reasoning of a single turn counts once (twice under `carry_reasoning`), not `max_turns` times. The bound `prompt + max_turns × rollout_max_tokens` is therefore loose, and it over-restricts `max_turns`.

To bound the generated share directly, use `rollout_max_episode_tokens` ([Trajectory length](episodes.md#trajectory-length)).

- Cap the length of the longest training row with [`max_train_row_tokens`](episodes.md#training-row-cap). It is unset by default, but the Qwen3.6 curriculum recipes and every notes recipe set it to `64000`, and the Inkling 2 exam-QA recipes set it to `4096`.
- Bound tool output with `max_observation_chars` in `environment_kwargs`. It defaults to `16384`, and every tool-use environment applies it ([Common knobs](environments/README.md#common-knobs)).
- The usual memory savers are on by default: gradient checkpointing ([reentrant on every MoE](../../optimization/flash-attention.md#usage)) and AdamWBF16, which takes 6 B per parameter ([BF16 optimizer](../../optimization/bf16-optimizer.md#usage)). A bf16 run gets AdamWBF16 from the default `optim`.

## Throughput levers

Each step is an NCCL sync, followed by generation and then training. They run serially on a single server, unless it prefetches, so you can expect idle trainer GPUs while generation is running there. The levers are listed in order of priority:

1. **Prefetch** is the only way to overlap generation with training. It is on by default when you have two or more servers. If you have a single server, you need to set `enable_prefetch: true`. With the default `prefetch_depth: 1`, the time per step is sync + max(round, update), with one step of IS-corrected staleness. The servers drain at the tail of each round, while its longest episodes finish. `prefetch_depth: 2` collects the next round alongside it to fill that tail, which costs one more step of staleness and of engine KV ([Prefetch](setup.md#multiple-servers-and-prefetch)). To see what a depth costs, look at `async/staleness_mean` and `async/crossed_push_rate` ([Monitoring](monitoring.md#async)).
2. **Saturate the servers.** The number of rows in the optimizer step sets how many rollouts are in flight, and `max_concurrent_rollouts` only throttles that number. Grow the batch with `gradient_accumulation_steps` (this has no memory cost per forward), then raise the cap to match. If you raise it too far, you will see `Waiting: > 0` or timeouts.
3. **Speed generation.** For server-side levers, see [Rollout Servers](../../infrastructure/rollout-servers.md#throughput). On the trainer side, keep `rollout_max_tokens` and `rollout_max_thinking_tokens` no larger than the task needs. `sync_weights_every_n_steps > 1` syncs less often, at the cost of staler rollouts ([Weight synchronization](setup.md#weight-synchronization)).
4. **Cut `max_turns`.** Turns are sequential, so halving them roughly halves rollout time. If `episode/turns` is pinned at the cap, raise the cap. If it sits well below, lower the cap.

`nvidia-smi dmon`, [`log_phase_times`](monitoring.md#phase-times) or `async/prefetch_hit_rate` shows which phase bounds the step ([Prefetch](setup.md#multiple-servers-and-prefetch)).

## Length-ordered micro-batches

Under `train_on_sampled_tokens` each round holds one row per assistant turn, and at `per_device_train_batch_size: 1` each row is its own backbone call in the loss pass, in its checkpoint recompute and in the no-grad recompute. Under ZeRO-3 (`fsdp_reshard_after_forward: true`) or an EP dispatch, the ranks forward their rows in lock-step, so a row takes as long as the longest row its peers forward with it. `length_ordered_microbatches` ranks every rank's rows longest first and deals them round-robin over the round's `steps_per_generation` micro-batches, instead of TRL's per-rank shuffle. The `i`-th longest rows of all ranks run together, and each micro-batch gets one row from each length stratum. The no-grad forwards run in the same order and return their scores in batch order. A rank with more row tokens in total than its peers still sets the pace.

Only the order of rows changes. Each row still gets its own forward pass, so its log-probs, IS ratio and masks are bitwise identical to the shuffled run's, as long as that forward does not read the row's peers (pure DP, FSDP2, TP) and the head sweep scores one row at a time (`per_device_train_batch_size: 1`). An EP dispatch keeps its own run-to-run tolerance. Under FA4 at `per_device_train_batch_size > 1`, a head sweep covers all the rows in a micro-batch together, so a different order matches to kernel rounding. The loss and gradients match the shuffled run's to accumulation order.

If you don't set the knob, the deal is on wherever it changes only the row order. It is off for:

- accumulation that crosses a generation round boundary, since the order then determines which micro-batches make up an optimizer step;
- `loss_type: bnpo`, `top_entropy_quantile < 1` and the entropy bonus, since these read the tokens in the micro-batch itself;
- a padded batch (`use_chunked_grpo_logprobs: false`, or `per_device_train_batch_size > 1` without FA4), where every row costs the full width of the batch, regardless of order.

`true` raises at construction in those cases, and `false` keeps TRL's shuffle.

On a six-GPU async GRPO test row (1.2.0) the deal takes the update phase from 480.5 to 328.3 s (1.46×), the no-grad pass from 170.7 to 114.0 s (1.50×) and peak memory from 210.25 to 183.35 GiB. The recompute came out bitwise the same.

## Packed micro-batches

`packed_microbatch_tokens` replaces one micro-batch per row with token-budget bins. After the round's rewards, advantages and masks exist, each rank plans its real rows into bins of at most that many attended tokens by first-fit-decreasing. A row over the budget gets its own bin, and more bins than `steps_per_generation` are relaxed to that many balanced ones. The ranks agree on the largest bin count `K` and the widest bin, and every rank re-partitions into exactly `K` bins. The window's last `K` slots train one bin each, and the leading `steps_per_generation - K` slots are no-ops that run no forward and no collective. The window therefore still ends on a real backward, and FSDP2's window toggles, DDP's `no_sync` and the optimizer step see the same window as without the knob.

The round's tensors stay as built in a round store, and TRL's buffer only carries the slot index tensors. Just before its loss, each slot gathers its `[rows_per_bin, width]` view from the store: the bin's rows, then inert filler rows (one attended prompt token, a masked completion, ratio 1). Every rank's view has `rows_per_bin` rows because TRL gathers a per-row tensor on each micro-step. The forward only carries the bin's rows, and the filler rows score 0. A rank that holds no row for a bin forwards one filler row as its inert row.

- **Objective.** Every row-mean loss (`grpo`, `sapo`, `dr_grpo`, `luspo`) is rescaled by `rows_per_bin × steps_per_generation ÷ round_rows` so that a window sums to the same loss and gradient as the per-row run. The multiplier is `steps_per_generation`, not `gradient_accumulation_steps`, because every one of the `num_iterations` cycles carries the objective once. `dapo` and `cispo` divide by a round-global token count, so there is no need to rescale. `bnpo` divides by the token count of each micro-batch, so it is refused.
- **No-grad passes.** The recompute and the KL reference each make one scoring call per bin on every rank. If a bin is empty, it scores an inert row that routes naturally and is not included in routing capture and replay. The scores are returned in batch order. Rows that are not in any bin (the dummy rows that pad a round across ranks) get score 0. The loss forward of a slot gets the same rows as the no-grad passes for its bin.
- **Packed forward.** The backbone gets a bin as a single flattened `[1, N]` varlen call, which is a single DeepEP capacity scope. The positions of each row restart at 0, so the backbone sees the same RoPE positions as in the per-row call. The family's segment markers (`seq_idx`, `cu_seq_lens`) keep the conv, delta-rule and Mamba state per row, in the same way that SFT packing emits them. The head sweep then scores each row's real completion tokens. A one-row call carries no markers and goes through the per-row path. Evaluation rounds always use the per-row path, so the evaluation batch size must be 1. The objective is exact, but the result is not bitwise equivalent, because a varlen kernel and the grouped GEMM's tile choice change the accumulation order.
- **Attention and kernels.** The script requests the multi-document-rows default under the knob (FA2 for GatedDeltaNet decoders on Blackwell and for models that `full_determinism` demotes off FA4, the loader's pick otherwise), but keeps the loader's pick for live gpt-oss sinks, which only FA4 carries. At construction, every rank runs a one-document and a two-document packed forward and backward through the scorer. This way the per-row kernels a one-row bin or an inert row takes, and the varlen attention, delta-rule and conv variants a wider bin takes, load there and not between a dispatch and its combine. The gradients this leaves are dropped and the expert loads it counted are reset.
- **M-RoPE decoders.** Qwen3.5/3.6 (text or composite) pack like any other family, with each row's positions restarting at 0 and the markers keeping the GatedDeltaNet state per row. The packed-row gate `tests/gpu/kernels/test_packed_rl_forward_mrope.py` checks this, scoring gradients per parameter group against the per-row run's own bf16 noise (distance from fp32, reordered documents, one backward per document). The per-head scalar group, GatedDeltaNet `A_log` and `dt_bias`, holds token sums of cancelling terms that sit 10% from fp32 per row, against 1-2% for every other group. The gate judges that group on its packed/per-row norm ratio, inside 0.8-1.25, and only logs its direction.
- **Budget.** It is checked at construction against the most that one EP forward can carry on a rank, which is the proxy-GIN ceiling on a group that spans NVLink domains, and MoK's buffers under `moe_backend: mok`. If a rank ends up with more tokens than `steps_per_generation` bins of this ceiling, the round raises on every rank.
- **Metrics.** TRL's per-micro-step metrics become means over the bins. Their logged values shift, but the gradients do not change.

**Online GRPO** takes the same knob through the same layout (`PackedRoundMixin`), with the same refusals and additionally `use_sdpg: true`. SDPG's OPD term scores the student's per-row completion logits against a teacher pass sized by the micro-batch, so its trainer class declares `PACKED_ROWS_REFUSAL`.

The old-policy and reference passes are run by TRL there, not by Halo. They are each a single scoring call over the whole round. While the round is being built, these calls plan the rows they are given, score them bin by bin and return the log-probs to TRL in batch order. The plan is a single collective that is memoized for the round, so the reference pass and the layout use the same bins as the old pass. If neither pass is run (aligned accumulation, no IS correction, `beta: 0`), the layout plans the round itself.

The layout is applied after the advantage hooks and the KL clamp, on the final masks. The loss forward then trains the same bins as slots, so the old-policy log-probs and the loss forward for a given row come from the same bin composition. Evaluation rounds use the padded path.

## Rank balance

Rank balancing is only for online GRPO. In the rollout, each rank gets a contiguous slice of the round, so if it draws the long completions, it trains longer than the others, which wait at the step's collectives. `balance_rank_tokens` deals the rows of the round instead, after the advantage hooks and the KL clamp.

Each rank gathers the attended-token count per row (prompt plus completion) from the whole world, and they all compute the same deal. It puts the heaviest row first onto the lightest rank with a free place and keeps each rank's number of rows. If the deal would not make the heaviest rank lighter, the round is returned unchanged. Otherwise the rows are moved with one all-gather per row tensor, taken by index through `permute_rows`, and the padding that no dealt row needs is dropped.

The deal happens before the packed layout, the row spans and any TP broadcast. Any plan the scoring passes made over the undealt rows is dropped, and the layout is planned over the dealt rows. With `packed_microbatch_tokens` on, the old-policy and reference passes therefore bin the undealt rows, and the loss forward bins the dealt rows. This leaves a bf16 accumulation-order difference, and it adds one planning collective per round.

`rank_balance/tokens_max_over_mean_before` and `_after` log the heaviest rank's tokens over the mean for each round.

- **Objective.** For row-mean and token-global losses (`grpo`, `sapo`, `dr_grpo`, `luspo`, `dapo`, `cispo`), the loss and the gradient equal the unbalanced round's, because the loss sums the same rows no matter what rank they are on, and each rank keeps its number of rows. Other losses, `top_entropy_quantile < 1`, `entropy_coef != 0` and misaligned accumulation are refused, as under the [length-ordered deal](#length-ordered-micro-batches).
- **Refusals.** TP and ETP are refused, because the ranks in a group share one batch. A single rank is also refused. SDPG is allowed: its teacher prompts are built before the deal and move with the rows, and a row is weighed by its prompt, its teacher prompt and its completion twice (once for each forward). If any rank has an image tensor, the round raises on every rank, because only text rows are moved.
- **Cost.** The balancing step gathers every row of the round onto every rank. At 512 ranks with 64 rows each, padded to 2,048 tokens, a single int64 column such as the completion ids takes 512 MiB on every rank (32,768 rows × 2,048 tokens × 8 B). The row tensors are gathered one after another, each while the previous gather is still held, so the peak memory is up to twice the world's rows of the widest key. Those rows take about 125 MiB per 1,000 rows when that key is 16k tokens wide (int64 ids, 8 B a token). It does not add a step to the rounds it leaves in place.
- **Environmental GRPO** does not have this knob. Each rank builds its rows from its own episodes, and trajectory-keyed diagnostics, routing masks and groups are rank-local, so none of these can follow a row to another rank.

## Weight from the loss forward

On an aligned one-step round, the loss forward of every micro-batch runs on the weights the round was built on. Its own detached log-probs are therefore the log-probs the no-grad pass would return, and that pass does not run when `loss_forward_importance_weights` is set.

The build passes the loss the sampling log-probs, the tokens the ratio corrects and the forced closes it zeroes. For each loss forward, the scoring call builds `clamp(exp(logπ − logπ_sampling), max=vllm_importance_sampling_clip_max)` from `logπ.detach()`, because a weight with a graph would add `A·logπ·∂w/∂θ` to the gradient. For a `beta` run, it also clamps the reference log-probs against those detached log-probs.

For every admitted loss type, both per-row and [packed](#packed-micro-batches), the loss and its gradient are equal to the pass's. The only difference is in the numerics between the pass's forward and the loss forward (the entropy-free head graph, no-grad kernel selection, EP's run-to-run dispatch tolerance), a relative change of about the forward's log-prob noise per token.

The default is `false` for both trainers. If you set it to `true`, the trainer raises at construction if a consumer needs the log-probs of the round before its first backward, and the error names the first one it finds:

- `balance_token_mass`, which needs the global importance-weighted token mass of the round.
- The `isr_*` stages, `isr_engine_reference` and `skip_update_masked_frac`, which pool a trajectory's log-ratio over rows that run in different micro-batches, or decide before the first optimizer step.
- `routing_replay: recompute`, which pins the update to the routing of the pass. `rollout` is allowed, because the loss forward replays the engine's masks.
- `num_iterations > 1` and accumulation that straddles a generation round, where the later micro-batches run on weights that have moved, and the PPO ratio needs the log-probs from the start of the round.
- A run with neither the IS correction nor `beta`, which has no pass to remove.

The logged log-ratio reads loss tokens only, as described below. When `early_stop_logratio_gap` is set, a threshold that was set on the pass's reading was therefore set on a different estimator. Eval rounds keep the pass. `sampling/is_weights_from_loss_forward` reports which path was used for each round.

**Online GRPO** takes the knob too, and there it replaces the old-policy pass that TRL runs by default under `vllm_importance_sampling_correction`. The round's build leaves TRL's importance-sampling gate off, so the batch is built with the engine's log-probs, and no ratio is included.

Each loss forward then builds TRL's ratio from `logπ.detach()`, using the configured `vllm_importance_sampling_mode`. It has the same NaN handling as TRL and the same truncation or masking at `vllm_importance_sampling_clip_min` / `_max`, and it clamps the reference log-probs of a `beta` run. All four modes are supported. The `token_*` ratio is computed per token, and the `sequence_*` ratio is the exponential of the summed log-ratio over the row. The PPO ratio's denominator is then the forward's own log-probs, so it is exactly 1, as on an aligned round without the correction.

The gap statistics that TRL logs at the build (`sampling/sampling_logp_difference/{mean,max}`, `sampling/importance_sampling_ratio/{min,mean,max}`), the token masses and `kl_clamp_frac` are folded at the last micro-step of the round. They only include loss tokens, or rows with a loss token at sequence level.

The shared refusals that apply here are `balance_token_mass`, `num_iterations > 1`, misaligned accumulation and a run without any IS correction. You can use `packed_microbatch_tokens` with this knob. SDPG's loss reads neither the ratio nor the old log-probs.

The loss forward must score exactly once with entropy, and TRL must read the importance weight and the clamped reference after it. If a forward bypasses the hook, or TRL moves the place where it reads these, the micro-batch raises. The message tells you how to turn this off (`loss_forward_importance_weights: false`).

Over the course of a round, the metrics the pass fed (`logratio_mean`, `is_ratio_*`, `is_ess_frac`, `logps/advantage_cov`, the token masses, `kl_clamp_frac`) are accumulated on the device. They are folded in one collective on the last micro-batch of the round, before the optimizer step.

These metrics count only loss tokens, but the pass read every corrected token, including those in rows that the round drops (degenerate groups, invalid or truncated episodes). The zero-gradient tracker counts a token as trained unless a forced close zeroed it. The only difference is a token whose ratio underflows to 0, which happens when the log-ratio is below about −87.

## Host work per step

At `per_device_train_batch_size: 1`, the loss and no-grad loops run once per row. Any host read in either loop, including a collective when the host reads its result, therefore happens 32 or more times per optimizer step. Each one drains the launch queue that the next op was queued behind.

A sync only costs the overlap between the host launching ahead and the device still running, so the gain from removing one is bounded by the smaller of the loop's launch time and its device time. On EP lanes, DeepEP's own host reads inside each layer already drain the stream.

Use [`log_phase_times`](monitoring.md#phase-times) to see where a step goes.

- **Row spans.** The dense path trims each row to its attended span, which takes one device-to-host copy of the mask. The no-grad pass reads the spans of its whole batch once, not once per row chunk, and under routing replay the replay layout and the scorer share that read. The round's build also reads the spans once and attaches them as `row_spans`, a host table that goes through TRL's shuffle, its split and the length-ordered deal with the other row-aligned keys, so no loss forward has to copy a mask to the host. The environmental trainer's no-grad capture (`step_batch`) still reads the spans once per call. Every loss forward recomputes its micro-batch's spans on the device and tallies the disagreements without a host read. The window's last micro-step reads the tally (one all-reduce and one host read per optimizer step). If any row read spans built from a different mask, it raises on every rank and names the stage to rebuild after (`_with_row_spans`). There is no knob: the table is always attached when rows forward densely and there is no TP or ETP group. Under TP and ETP, each micro-batch is re-broadcast from the group leader, so the table is not attached and each forward reads its own spans (logged once at startup).
- **Image consensus.** A composite's scoring forwards agree across ranks on whether any batch carries images, otherwise the ranks would take different paths (full and chunked) and FSDP2 would deadlock. The environmental trainer's batches are text-only, so its scoring skips that all-reduce and host read. If a modality input does reach the environmental trainer, it raises on that rank and only that rank, which is a trap for a broken code invariant. Online GRPO and SDPG do one all-reduce and host read per scoring forward.

TRL's loss forward reduces six metrics across the ranks per micro-step (entropy, three clip ratios and two clip extremes), each ending in a host read. Halo leaves that block as TRL has it.

## Long trajectories

A row's attention FLOPs per token grow linearly with its length, so its training cost per token grows too, and its memory grows linearly. The table times the update pass on 8 B300s with one row per micro-step (4 per rank), chunked log-probs and gradient checkpointing on:

| Row tokens | Qwen3-8B FSDP2, FA4: s per 1k loss tokens | Qwen3-8B, FA2 | Qwen3.5-35B-A3B `ep1`, ZeRO-3 analog, sdpa | Peak GiB, 8B / 35B |
|---|---:|---:|---:|---:|
| 16k | | 0.261 | 0.193 | 17.0 / 32.5 |
| 32k | | 0.368 | 0.202 | 25.6 / 38.9 |
| 64k | 0.270 | 0.581 | 0.260 | 42.8 / 52.6 |
| 128k | 0.397 | 1.010 | 0.399 | 77.5 / 80.5 |

These keep long rows cheap:

- **A varlen flash backend.** On the 8B, FA4 gets through a 128k row 2.5× faster than FA2, and a 64k row 2.2×
  faster, at the same peak. FA2's attention falls below GEMM efficiency as its share of the FLOPs goes up (27%
  at 16k, 75% at 128k).
- **[Weight from the loss forward](#weight-from-the-loss-forward).** It skips a separate no-grad pass that
  takes 23 s per 4 rows of 128k on the 8B with FA4 (55 s with FA2) and 22 s on the 35B.
- **[Packed micro-batches](#packed-micro-batches)** cost nothing when a bin has only one row (measured at
  64k), so keep them on for the short rows of a mixed-length round.
- **Routing replay.** `routing_replay: recompute` keeps the captured routing on the host and only pads the
  rows that a forward runs. On the 35B at 24 rows of 64k, it adds 0.16 GiB to the peak of the update and 0.94
  GiB to the capture pass.
- **EP.** Within one NVLink domain, there is no dispatch ceiling for a row. Across domains, the
  [dispatch token ceiling](../../infrastructure/deepep.md#dispatch-token-ceiling) applies.

A row over [`max_train_row_tokens`](episodes.md#training-row-cap) leaves the batch.

## Sizing a run

For a new model, environment or GPU, size things in this order:

- **Rollouts in flight per server** = `rollout ranks × min(max_concurrent_rollouts, per_device_train_batch_size × steps_per_generation) ÷ num_servers` per round, with the peak at the start of a round. Up to `prefetch_depth` rounds can be in flight at the same time. An eval round opens with `rollout ranks × eval_rollout_batch_size ÷ num_servers` ([eval rounds](evaluation.md#during-training)). "Rollout ranks" is all the ranks, or if you use TP or ETP, only the leader of each group, since the other ranks in the group use the rollouts of the leader ([Ray — Pool sizing](../../infrastructure/ray.md#pool-sizing)).
- **Decode speed at that concurrency.** The latency of a step in the engine is roughly `a + b × n` (one CPU thread). Measure it at two different concurrencies against a live server, using the run's own prompts ([Throughput](../../infrastructure/rollout-servers.md#throughput)).
- **Timeouts from the per-turn cap.** The cap is the total for a turn ([Reasoning cap](reasoning.md#reasoning-cap)), which is either `rollout_max_tokens`, or the engine's reasoning cap plus `rollout_max_answer_tokens`, whichever is smaller.
    - `request_timeout ≥ 2 × cap ÷ speed(n_peak)` (default `120`).
    - `episode_timeout ≥ min(max_turns × cap, rollout_max_episode_tokens) ÷ speed(n_peak) + tool time` (default `1200`). If this is higher than the NCCL watchdog, it raises at startup.
- **KV capacity.** With bf16 KV, the cache takes `2 × full-attention layers × kv_heads × head_dim × 2 B` per token, which is 20,480 B on Qwen3.6-35B-A3B. Check `n_peak × mean context × that` against the pool size reported by the server at startup.
- **Step time.** The round takes as long as the slowest episode in the batch. The update takes `per-rank episodes × per-episode train time`, which you can read off a short run. The round hides the update as long as the update is shorter.
- **Serving against training.** A trainer GPU trains about `3600 ÷ per-episode train time` episodes per hour. The serving rate and this number should be within 2× of each other, which is roughly one serving GPU per trainer GPU. Each serving GPU runs one TP=1 engine, as long as the model and its KV fit.

As an example, this is the 4-rank code-contests recipe (Qwen3.6-35B-A3B, 2 servers, `gradient_accumulation_steps: 24`, `num_generations: 8`):

| Quantity | Value |
|---|---|
| Episodes per step | 96 (12 prompts), 48 per server; an eval round (`eval_rollout_batch_size: 50`) opens with 100 per server |
| Per-turn cap | The 30,000-token `rollout_max_tokens`. The engine closes a normal turn's reasoning at 21,808 at every level, leaving the 8,192-token answer room |
| Timeouts | `request_timeout: 1200`, `episode_timeout: 2700` |
| KV | 48 × 13k × 20,480 B ≈ 13 GB at a 13k mean context; 48 × 30k × 20,480 B ≈ 29 GB once every request holds a whole turn; about twice both in an eval round |
