# Memory and Throughput

In an async GRPO step, generation is usually the bottleneck, and the logits plane is usually the memory
bottleneck in the training forward.

## The logits plane

TRL's GRPO computes per-token log-probs from the full `[B, T, vocab]` logits tensor. With gpt-oss's vocabulary of about 201k tokens, a 24k-token trajectory is about 9 GiB of bf16 logits, and the log-softmax saved for the backward roughly doubles that.

Neither EP nor TP shrinks the logits: EP and MoE TP leave `lm_head` whole, and dense TP gathers its full-vocabulary output on every rank. Two levers help:

- [Chunked log-probs](#chunked-log-probs) remove the plane.
- With `per_device_train_batch_size: 1`, peak memory tracks the longest single row, because both forwards chunk to
  this many rows.

With chunked log-probs off, every GRPO trainer checks the logits plane against free device memory at construction, as `rows × (completion width + 1) × vocab × 4 B`. Online SDPG also counts the teacher's plane while its OPD term is on, at 2 B a logit in bf16 and 4 B in fp32 ([Online SDPG](../distillation/online-sdpg.md#what-to-watch)).

- **Rows**: `per_device_train_batch_size`, or `per_device_eval_batch_size` when evaluation runs and it is larger.
- **Width**: `rollout_max_tokens`, or `max_train_row_tokens` under `train_on_sampled_tokens: false` (the context window when unset). Online and offline GRPO read `max_completion_length` ([`use_chunked_grpo_logprobs`](../../reference/configuration-reference.md#offlinegrpoconfig)).
- **Verdict**: A plane that cannot fit raises on every rank. One that takes more than half the free
  memory warns.

The estimate is a lower bound: it covers one forward chunk, a single-row fallback trajectory is wider than a turn, and a model left on the host (accelerate's own FSDP) is weighed against an empty device.

## Chunked log-probs

`use_chunked_grpo_logprobs: true` (default off) removes the logits plane. Log-probs are computed from the backbone's `last_hidden_state` with a chunked (sequence × vocabulary) matmul (`halo/kernels/head_logprobs.py`, driven by `halo/trainers/grpo/logprob_scoring.py`), so peak follows the tile size. Every code-contests recipe sets it. Online and offline GRPO take the same flag.

- **Precision.** Logits and log-probs stay in fp32 (the backward takes bf16 operands with fp32 accumulation), within 5e-3 nats of an fp64 reference. A caller's autocast is disabled inside the sweep, so fp32 activations (QLoRA's) take fp32 head GEMMs in both directions, on the CUDA cores. The full path rounds logits to bf16, as do both engines by default. On one hidden state, that rounding is 0.014 to 0.035 nats mean absolute by family (0.006 to 0.016 on tokens above p 0.1), with signed means of at most 0.005. At the largest logits it reaches 0.08 to 0.20 nats ([fp32 heads on the engines](../../infrastructure/rollout-servers.md#throughput)).
- **Cost.** The backward recomputes the tiles, which costs about as much as the full path. These numbers are from 1.1.0, where the tiles ran eagerly. The Qwen3-8B head at 8k tokens took 51 ms forward+backward on a B300. Offline GRPO on 8 B300s ran 18,367 tokens/s per GPU against 19,266 on full logits for Qwen3-8B at 8,192 tokens, and 9,042 against 8,980 for gpt-oss-20b `ep8` at 4,096 tokens. `tests/gpu/profiling/benchmark_head_logprobs.py` times the head alone at the Qwen3-8B, gpt-oss-20b and Gemma 4 26B-A4B shapes, including a cold compile. Each LoRA adapter on `lm_head` whose input carries a gradient adds an fp32 `[N, H]` gradient for its input, on top of the hidden state's.
- **Support.** The sweep runs under FSDP2, ep1/EP and attention-only TP. An online GRPO multimodal batch takes the full path. Offline GRPO hands the sweep's backbone forward the pixels, and refuses an image batch of two or more rows that would forward one row at a time ([Offline GRPO → Images](../grpo/offline.md#images)). A LoRA adapter on `lm_head` trains through the sweep, which adds its low-rank pair to each tile and never builds `W + B·A`. A `modules_to_save` head follows the active or disabled adapter state. A DoRA or other LoRA variant, a replaced head forward, or another PEFT layer on the head is refused at construction. Use an unmodified plain Linear head or the full-logits path.
- **Candidate targets.** `targets` may also be `(..., m)`, where column 0 is the sampled token and the rest are the sampler's candidate ids, with each negative id masked (log-prob `-inf`, no gradient). The `m` log-probs of a position share its one `log Z`. The forward gathers them per vocabulary tile, and the backward scatter-adds their gradients with the softmax term weighted by their sum, so no `[rows, vocab]` plane or `[rows, m, vocab]` one-hot exists. This form compiles its own forward and backward graph at its first call, which a run with `score_centering_top_k` makes at construction ([Score centering](objective.md#score-centering)).
- **Compiled tiles.** On CUDA, everything a tile does after its GEMM runs as one `torch.compile`d graph per direction. The forward graph covers the head transform, the online softmax, the target pick and the entropy, and the backward graph covers the softmax gradient, already in the GEMM dtype. The compile is `fullgraph` with dynamic shapes, in-process on one compile thread, under inductor's `deterministic` mode, so ranks that see the same tiles (TP and ETP replicas) and reruns get the same kernels. A compile failure raises. `TORCHDYNAMO_DISABLE=1` runs the same tile functions eagerly, at the cost of a few 256 MiB tiles more peak memory and more memory traffic, and also disables every other `torch.compile` in the process, including FlexAttention's.
- **Graphs.** The first chunked step compiles one graph per direction for the head path (bias, logit scale and softcap each present or not), plus one more for the entropy-carrying forward. New row counts, vocabularies, temperatures and head scalars reuse these graphs, as do a tile one row or one column wide (run eagerly), targets sliced out of a wider batch, an expanded upstream gradient, a caller's autocast, and a bias of any dtype, trained or frozen. Each of the following compiles one more graph: a second head path or activation dtype in the process, a caller's `inference_mode`, toggling `torch.use_deterministic_algorithms`, and a first tile as tall as it is wide (a vocabulary of at most 4,096). Dynamo allows 8 graphs per tile function, and under `fullgraph` the 9th raises.

The sweep applies the family's head transform (Gemma's softcap, Cohere's `logit_scale`, Granite's `logits_scaling`, Inkling's μP division and vocabulary cut), checked against the family's own forward at construction (`halo/models/head_transform.py`). A mismatch is refused. If you add a new family, declare its transform ([Adding a Model](../../models/adding-a-model.md#declare-the-head-transform)).

Under FA4, at `per_device_train_batch_size: 1`, or on an offline GRPO [row-position family](../grpo/offline.md#row-positions), rows are trimmed to their real span and go through the backbone one forward per row. One head sweep then covers every row's real completion tokens.

With one forward per row, one backward recomputes each checkpointed decoder layer once per row. Each forward registers FSDP2's post-backward hook, so every row's gradient is reduce-scattered inside the backward: one reduce-scatter per decoder-layer shard group per row, overlapping the backward, or one per window under `fsdp_defer_grad_sync` ([Layers recomputed more than once per backward](../../parallelism/data-parallelism.md#layers-recomputed-more-than-once-per-backward)). With one EP group the experts' divide waits for the optimizer step ([Gradient synchronization](../../parallelism/expert-parallelism.md#gradient-synchronization)).

## Context budget

Keep the trained trajectory under the served context. Only the last turn keeps its reasoning:

`prompt + last-turn(reasoning + answer) + Σ other-turns(answer + tool output)`

One turn's reasoning counts once (twice under `carry_reasoning`), not `max_turns` times, so `prompt + max_turns × rollout_max_tokens` is a loose bound that over-restricts `max_turns`. Use `rollout_max_episode_tokens` to bound the generated share directly ([Trajectory length](episodes.md#trajectory-length)).

- Cap the longest training row with [`max_train_row_tokens`](episodes.md#training-row-cap) (unset by default; `64000` in the Qwen3.6 curriculum recipes and every notes recipe, `4096` in the Inkling 2 exam-QA recipes).
- Bound tool output with `max_observation_chars` (default `16384`, in `environment_kwargs`), which every tool-use environment applies ([Common knobs](environments/README.md#common-knobs)).
- The usual memory savers are on by default: gradient checkpointing ([reentrant on every MoE](../../optimization/flash-attention.md#usage)) and AdamWBF16 at 6 B per parameter, which a bf16 run gets from the default `optim` ([BF16 optimizer](../../optimization/bf16-optimizer.md#usage)).

## Throughput levers

Each step is an NCCL sync, then generation, then training. They run serially on one server unless it prefetches, so expect idle trainer GPUs during generation there. The levers, in priority order, are:

1. **Prefetch** is the only way to overlap generation with training. It is on by default with two or more servers, and a single server needs `enable_prefetch: true`. At the default `prefetch_depth: 1`, step time is sync + max(round, update), at one step of IS-corrected staleness, and the servers drain at the tail of each round while its longest episodes finish. `prefetch_depth: 2` collects the next round alongside it to fill that tail, at the cost of one more step of staleness and of engine KV ([Prefetch](setup.md#multiple-servers-and-prefetch)). `async/staleness_mean` and `async/crossed_push_rate` show what a depth costs ([Monitoring](monitoring.md#async)).
2. **Saturate the servers.** The optimizer step's row count sets how many rollouts are in flight, and `max_concurrent_rollouts` only throttles them. Grow the batch with `gradient_accumulation_steps` (no per-forward memory cost), then raise the cap to match. If you raise it too far, you will see `Waiting: > 0` or timeouts.
3. **Speed generation.** For server-side levers, see [Rollout Servers](../../infrastructure/rollout-servers.md#throughput). On the trainer side, keep `rollout_max_tokens` and `rollout_max_thinking_tokens` no larger than the task needs. `sync_weights_every_n_steps > 1` syncs less often, at the cost of staler rollouts ([Weight synchronization](setup.md#weight-synchronization)).
4. **Cut `max_turns`.** Turns are sequential, so halving them roughly halves rollout time. If `episode/turns` is pinned at the cap, raise the cap. If it sits well below, lower the cap.

`nvidia-smi dmon`, [`log_phase_times`](monitoring.md#phase-times) or `async/prefetch_hit_rate` shows which phase bounds the step ([Prefetch](setup.md#multiple-servers-and-prefetch)).

## Length-ordered micro-batches

Under `train_on_sampled_tokens` each round holds one row per assistant turn, and at `per_device_train_batch_size: 1` each row is its own backbone call in the loss pass, in its checkpoint recompute and in the no-grad recompute. Under ZeRO-3 (`fsdp_reshard_after_forward: true`) or an EP dispatch, the ranks forward their rows in lock-step, so a row takes as long as the longest row its peers forward with it. `length_ordered_microbatches` ranks every rank's rows longest first and deals them round-robin over the round's `steps_per_generation` micro-batches, instead of TRL's per-rank shuffle. The `i`-th longest rows of all ranks run together, and each micro-batch gets one row from each length stratum. The no-grad forwards run in the same order and return their scores in batch order. A rank with more row tokens in total than its peers still sets the pace.

Only the row order changes. Each row still gets its own forward, so its log-probs, IS ratio and masks are bitwise identical to the shuffled run's where a row's forward does not read its peers' (pure DP, FSDP2, TP) and the head sweep scores one row at a time (`per_device_train_batch_size: 1`). An EP dispatch keeps its own run-to-run tolerance. Under FA4 at `per_device_train_batch_size > 1`, one head sweep covers a micro-batch's rows together, so a different order matches to kernel rounding. The loss and gradients match the shuffled run's to accumulation order. If you leave the knob unset, the deal is on wherever that holds. It is off for:

- accumulation that straddles a generation round, where the order picks which micro-batches an optimizer step takes;
- `loss_type: bnpo`, `top_entropy_quantile < 1` and the entropy bonus, which read each micro-batch's own tokens;
- a padded batch (`use_chunked_grpo_logprobs: false`, or `per_device_train_batch_size > 1` without FA4), where every row costs the batch's width whatever its order.

`true` raises at construction in those cases, and `false` keeps TRL's shuffle.

On a six-GPU async GRPO test row (1.2.0) the deal takes the update phase from 480.5 to 328.3 s (1.46×), the no-grad pass from 170.7 to 114.0 s (1.50×) and peak memory from 210.25 to 183.35 GiB. The recompute came out bitwise the same.

## Packed micro-batches

`packed_microbatch_tokens` replaces one micro-batch per row with token-budget bins. After the round's rewards, advantages and masks exist, each rank plans its real rows into bins of at most that many attended tokens by first-fit-decreasing. A row over the budget gets its own bin, and more bins than `steps_per_generation` are relaxed to that many balanced ones. The ranks agree on the largest bin count `K` and the widest bin, and every rank re-partitions into exactly `K` bins. The window's last `K` slots train one bin each, and the leading `steps_per_generation - K` slots are no-ops that run no forward and no collective. The window therefore still ends on a real backward, and FSDP2's window toggles, DDP's `no_sync` and the optimizer step see the same window as without the knob.

The round's tensors stay as built in a round store, and TRL's buffer only carries the slot index tensors. Just before its loss, each slot gathers its `[rows_per_bin, width]` view from the store: the bin's rows, then inert filler rows (one attended prompt token, a masked completion, ratio 1). Every rank's view has `rows_per_bin` rows because TRL gathers a per-row tensor on each micro-step. The forward only carries the bin's rows, and the filler rows score 0. A rank that holds no row for a bin forwards one filler row as its inert row.

- **Objective.** The row-mean losses (`grpo`, `sapo`, `dr_grpo`, `luspo`) are rescaled by `rows_per_bin × steps_per_generation ÷ round_rows` so that a window sums to the same loss and gradient as the per-row run. The factor is `steps_per_generation`, not `gradient_accumulation_steps`, because each of the `num_iterations` cycles carries the objective once. `dapo` and `cispo` divide by a round-global token count and need no rescaling. `bnpo` divides each micro-batch by its own token count and is refused.
- **No-grad passes.** The recompute and the KL reference each make one scoring call per bin on every rank. An empty bin scores an inert row, which routes naturally and is left out of routing capture and replay. Scores are returned in batch order. Rows that no bin holds (the dummy rows that pad a round across ranks) score 0. The loss forward of a slot carries the same rows as these passes do for its bin.
- **Packed forward.** The backbone sees a bin as one flattened `[1, N]` varlen call, which is one DeepEP capacity scope. Each row's positions restart at 0, so it sees the RoPE positions the per-row call would give it. The family's segment markers (`seq_idx`, `cu_seq_lens`) keep the conv, delta-rule and Mamba state per row, as SFT packing emits them. The head sweep then scores each row's real completion tokens. A one-row call carries no markers and runs as the per-row path. Evaluation rounds keep the per-row path, so the evaluation batch size must be 1. The objective is exact, but the result is not bitwise, because a varlen kernel and the grouped GEMM's tile choice change accumulation order.
- **Attention and kernels.** The script requests the multi-document-rows default under the knob (FA2 for GatedDeltaNet decoders on Blackwell and for models that `full_determinism` demotes off FA4, the loader's pick otherwise), but keeps the loader's pick for live gpt-oss sinks, which only FA4 carries. At construction, every rank runs a one-document and a two-document packed forward and backward through the scorer. This way the per-row kernels a one-row bin or an inert row takes, and the varlen attention, delta-rule and conv variants a wider bin takes, load there and not between a dispatch and its combine. The gradients this leaves are dropped and the expert loads it counted are reset.
- **M-RoPE decoders.** Qwen3.5/3.6 (text or composite) pack like any other family, with each row's positions restarting at 0 and the markers keeping the GatedDeltaNet state per row. The packed-row gate `tests/gpu/kernels/test_packed_rl_forward_mrope.py` checks this, scoring gradients per parameter group against the per-row run's own bf16 noise (distance from fp32, reordered documents, one backward per document). The per-head scalar group, GatedDeltaNet `A_log` and `dt_bias`, holds token sums of cancelling terms that sit 10% from fp32 per row, against 1-2% for every other group. The gate judges that group on its packed/per-row norm ratio, inside 0.8-1.25, and only logs its direction.
- **Budget.** It is checked at construction against the ceiling one EP forward carries per rank, which is the proxy-GIN ceiling on a group spanning NVLink domains and MoK's buffers under `moe_backend: mok`. A round raises on every rank if a rank's tokens exceed `steps_per_generation` bins of that ceiling.
- **Metrics.** TRL's per-micro-step metrics become means over bins, so their logged values shift without any gradient change.

**Online GRPO** takes the same knob through the same layout (`PackedRoundMixin`), with the same refusals plus `use_sdpg: true`. SDPG's OPD term pairs the student's per-row completion logits with a teacher pass sized by the micro-batch, so its trainer class declares `PACKED_ROWS_REFUSAL`. TRL, not Halo, runs the old-policy and reference passes there, each as one scoring call over the whole round. While the round is built, these calls plan the rows they receive and score bin by bin, and return the log-probs to TRL in batch order. The plan is a single collective, memoized for the round, so the reference pass and the layout reuse the old pass's bins. The layout runs after the advantage hooks and the KL clamp, over the final masks. The loss forward then trains the same bins as slots, so a row's old-policy log-probs and its loss forward come from the same bin composition. When neither pass runs (aligned accumulation, no IS correction, `beta: 0`), the layout plans the round itself. Evaluation rounds keep the padded path.

## Rank balance

Rank balancing is only for online GRPO. In the rollout, each rank gets a contiguous slice of the round, so a rank that drew the long completions trains longer while the rest wait at the step's collectives. `balance_rank_tokens` instead deals the round's rows, after the advantage hooks and the KL clamp. Every rank gathers the world's attended-token counts per row (prompt plus completion) and computes the same deal, which puts the heaviest row first onto the lightest rank with a free place and keeps each rank's row count. The rows are then moved by one all-gather per row tensor, taken by index through `permute_rows`, and lose the padding no dealt row needs. The deal runs before the packed layout, the row spans and any TP broadcast. A plan the scoring passes made over the undealt rows is dropped, and the layout plans the dealt ones. With `packed_microbatch_tokens` on, the old-policy and reference passes therefore bin the undealt rows while the loss forward bins the dealt ones. That leaves a bf16 accumulation-order difference and adds one planning collective per round. If the deal would not make the heaviest rank lighter, the round is returned unchanged. `rank_balance/tokens_max_over_mean_before` and `_after` log the heaviest rank's tokens over the mean for each round.

- **Objective.** Row-mean and token-global losses (`grpo`, `sapo`, `dr_grpo`, `luspo`, `dapo`, `cispo`) sum the same rows whichever rank holds them, and every rank keeps its row count, so the loss and the gradient equal the unbalanced round's. Other losses, `top_entropy_quantile < 1`, `entropy_coef != 0` and misaligned accumulation are refused, as under the [length-ordered deal](#length-ordered-micro-batches).
- **Refusals.** TP and ETP (the group's ranks share one batch) and a single rank are refused. SDPG is allowed: its teacher prompts are built before the deal and move with their rows, and a row weighs its prompt, its teacher prompt and the completion twice (once per forward). A round with an image tensor on any rank raises on every rank, because only text rows move.
- **Cost.** The balancing step gathers every row of the round onto every rank. At 512 ranks with 64 rows each, padded to 2,048 tokens, one int64 column such as the completion ids takes 512 MiB on every rank (32,768 rows × 2,048 tokens × 8 B). The row tensors are gathered one after another, each while the previous gather is still held, so the peak is up to twice the world's rows of the widest key, which take about 125 MiB per 1,000 rows when that key is 16k tokens wide (int64 ids, 8 B a token). It adds no step to the rounds it leaves in place.
- **Environmental GRPO** does not take the knob. It builds rows per rank from that rank's own episodes, and trajectory-keyed diagnostics, routing masks and groups stay rank-local, so none of these can follow a row to another rank.

## Weight from the loss forward

On an aligned one-step round, every micro-batch's loss forward runs on the weights the round was built on, so the loss forward's own detached log-probs are the log-probs the no-grad pass would return, and that pass does not run when `loss_forward_importance_weights` is set. The build passes the loss the sampling log-probs, the tokens the ratio corrects and the forced closes it zeroes. Each loss forward's scoring call builds `clamp(exp(logπ − logπ_sampling), max=vllm_importance_sampling_clip_max)` from `logπ.detach()`, since a weight with a graph would add `A·logπ·∂w/∂θ` to the gradient, and clamps the reference log-probs of a `beta` run against them. The loss and its gradient equal the pass's for every admitted loss type, per-row or [packed](#packed-micro-batches). They differ only by the numerics between the pass's forward and the loss forward (the entropy-free head graph, no-grad kernel selection, EP's run-to-run dispatch tolerance), a relative change of about the forward's log-prob noise per token.

The knob defaults to `false` on both trainers. `true` raises at construction if a consumer needs the round's log-probs before its first backward, naming the first one:

- `balance_token_mass`, which needs the round's global importance-weighted token mass;
- the `isr_*` stages, `isr_engine_reference` and `skip_update_masked_frac`, which pool a trajectory's log-ratio over rows that run in different micro-batches or decide before the first optimizer step;
- `routing_replay: recompute`, which pins the update to the pass's routing (`rollout` is allowed, since the loss forward replays the engine's masks);
- `num_iterations > 1` and accumulation that straddles a generation round, where later micro-batches run on moved weights and the PPO ratio needs the round-start log-probs;
- a run with neither the IS correction nor `beta`, which runs no pass to remove.

When `early_stop_logratio_gap` is set, the logged log-ratio reads loss tokens only (below), so a threshold set on the pass's reading was set on a different estimator. Eval rounds keep the pass. `sampling/is_weights_from_loss_forward` reports which path each round used.

**Online GRPO** takes the knob too, replacing the old-policy pass that TRL runs by default under `vllm_importance_sampling_correction`. The round's build leaves TRL's importance-sampling gate off, so the batch carries the engine's log-probs and no ratio. Each loss forward then builds TRL's ratio from `logπ.detach()` in the configured `vllm_importance_sampling_mode`, with TRL's NaN handling and its truncation or masking at `vllm_importance_sampling_clip_min` / `_max`, and clamps the reference log-probs of a `beta` run. All four modes work. The `token_*` ratio is per token, and the `sequence_*` ratio is the exponential of the row's summed log-ratio. The PPO ratio's denominator is then the forward's own log-probs, so it is exactly 1, as on an aligned round without the correction. The shared refusals above that apply to it are `balance_token_mass`, `num_iterations > 1`, misaligned accumulation, and a run with no IS correction. `packed_microbatch_tokens` works with it, and SDPG's loss reads neither the ratio nor the old log-probs. The gap statistics TRL logs at the build (`sampling/sampling_logp_difference/{mean,max}`, `sampling/importance_sampling_ratio/{min,mean,max}`), the token masses and `kl_clamp_frac` fold at the round's last micro-step and read loss tokens only (rows with a loss token at sequence level).

The loss forward must score exactly once with entropy, and TRL must read the weight and the clamped reference after that call. If a forward bypasses the hook or TRL moves its reads, the micro-batch raises, and the error names `loss_forward_importance_weights: false` as the way back. The metrics the pass fed (`logratio_mean`, `is_ratio_*`, `is_ess_frac`, `logps/advantage_cov`, the token masses, `kl_clamp_frac`) accumulate on the device over the round's micro-batches and fold in one collective at its last one, before the optimizer step. They read loss tokens only, while the pass read every corrected token, including rows the round drops (degenerate groups, invalid or truncated episodes). The zero-gradient tracker counts a token as trained unless a forced close zeroed it. A ratio underflowing to 0 (a log-ratio below about −87) is the only difference.

## Host work per step

At `per_device_train_batch_size: 1`, the loss and no-grad loops run once per row, so a host read in either (including a collective, when the host reads its result) happens 32 or more times per optimizer step, each time draining the launch queue the next op was queued behind. A sync only costs the overlap between the host launching ahead and the device still running, so the gain is bounded by the smaller of the loop's launch time and its device time. On EP lanes, DeepEP's own host reads inside each layer already drain the stream. Use [`log_phase_times`](monitoring.md#phase-times) to see where a step goes.

- **Row spans.** The dense path trims each row to its attended span, which takes one device-to-host copy of the mask. The no-grad pass reads the spans of its whole batch once, not once per row chunk, and under routing replay the replay layout and the scorer share that read. The round's build also reads the spans once and attaches them as `row_spans`, a host table that goes through TRL's shuffle, its split and the length-ordered deal with the other row-aligned keys, so no loss forward has to copy a mask to the host. The environmental trainer's no-grad capture (`step_batch`) still reads the spans once per call. Every loss forward recomputes its micro-batch's spans on the device and tallies the disagreements without a host read. The window's last micro-step reads the tally (one all-reduce and one host read per optimizer step). If any row read spans built from a different mask, it raises on every rank and names the stage to rebuild after (`_with_row_spans`). There is no knob: the table is always attached when rows forward densely and there is no TP or ETP group. Under TP and ETP, each micro-batch is re-broadcast from the group leader, so the table is not attached and each forward reads its own spans (logged once at startup).
- **Image consensus.** A composite's scoring forwards agree across ranks on whether any batch carries images, because mixing the full and chunked paths would deadlock FSDP2. The environmental trainer's batches are text-only, so its scoring skips that all-reduce and host read. A modality input reaching it raises on that rank alone, as a trap for a broken code invariant. Online GRPO and SDPG keep one all-reduce and host read per scoring forward.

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

- **A varlen flash backend.** FA4 runs the 8B 2.2× faster than FA2 at 64k and 2.5× at 128k, at the same peak. FA2's
  attention falls below GEMM efficiency as its share of the FLOPs grows (27% at 16k, 75% at 128k).
- **[Weight from the loss forward](#weight-from-the-loss-forward).** The separate no-grad pass it skips takes 23 s per
  4 rows of 128k on the 8B with FA4 (55 s with FA2) and 22 s on the 35B.
- **[Packed micro-batches](#packed-micro-batches)** cost nothing at one row per bin (64k measured), so keep them on for
  the short rows of a mixed-length round.
- **Routing replay.** `routing_replay: recompute` holds the captured routing on the host and pads only the rows a
  forward runs. On the 35B at 24 rows of 64k it adds 0.16 GiB to the update's peak and 0.94 GiB to the capture pass.
- **EP.** Within one NVLink domain a row has no dispatch ceiling. Across domains the
  [dispatch token ceiling](../../infrastructure/deepep.md#dispatch-token-ceiling) applies.

A row over [`max_train_row_tokens`](episodes.md#training-row-cap) leaves the batch.

## Sizing a run

For a new model, environment or GPU, size in order:

- **Rollouts in flight per server** = `rollout ranks × min(max_concurrent_rollouts, per_device_train_batch_size × steps_per_generation) ÷ num_servers` per round, peaking at a round's start, with up to `prefetch_depth` rounds in flight at once. An eval round opens with `rollout ranks × eval_rollout_batch_size ÷ num_servers` ([eval rounds](evaluation.md#during-training)). Rollout ranks are every rank, or under TP/ETP each group's leader alone, as its followers take the leader's rollouts ([Ray — Pool sizing](../../infrastructure/ray.md#pool-sizing)).
- **Decode speed at that concurrency.** Engine step latency is roughly `a + b × n` (one CPU thread). Measure it at two concurrencies against a live server with the run's own prompts ([Throughput](../../infrastructure/rollout-servers.md#throughput)).
- **Timeouts from the per-turn cap.** The cap is the turn's total ([Reasoning cap](reasoning.md#reasoning-cap)), which is `rollout_max_tokens`, or the engine's reasoning cap plus `rollout_max_answer_tokens` where that is smaller.
    - `request_timeout ≥ 2 × cap ÷ speed(n_peak)` (default `120`).
    - `episode_timeout ≥ min(max_turns × cap, rollout_max_episode_tokens) ÷ speed(n_peak) + tool time` (default `1200`). Above the NCCL watchdog it raises at startup.
- **KV capacity.** The bf16 KV cache takes `2 × full-attention layers × kv_heads × head_dim × 2 B` per token, or 20,480 B on Qwen3.6-35B-A3B. Check `n_peak × mean context × that` against the pool the server reports at startup.
- **Step time.** The round takes as long as the batch's slowest episode. The update is `per-rank episodes × per-episode train time`, read off a short run, and the round hides it as long as it is shorter.
- **Serving against training.** A trainer GPU trains about `3600 ÷ per-episode train time` episodes per hour. Keep this and the serving rate within 2× of each other, which is roughly one serving GPU per trainer GPU, each running one TP=1 engine as long as the model and its KV fit.

As an example, this is the 4-rank code-contests recipe (Qwen3.6-35B-A3B, 2 servers, `gradient_accumulation_steps: 24`, `num_generations: 8`):

| Quantity | Value |
|---|---|
| Episodes per step | 96 (12 prompts), 48 per server; an eval round (`eval_rollout_batch_size: 50`) opens with 100 per server |
| Per-turn cap | The 30,000-token `rollout_max_tokens`. The engine closes a normal turn's reasoning at 21,808 at every level, leaving the 8,192-token answer room |
| Timeouts | `request_timeout: 1200`, `episode_timeout: 2700` |
| KV | 48 × 13k × 20,480 B ≈ 13 GB at a 13k mean context; 48 × 30k × 20,480 B ≈ 29 GB once every request holds a whole turn; about twice both in an eval round |
