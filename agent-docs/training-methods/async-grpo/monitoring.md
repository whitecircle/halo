# Monitoring

Async GRPO metrics are namespaced by the question they answer. The rollout, `sampling/*`, `reward/*` and `routing/*` metrics and the prefetch counters aggregate every rank's episodes or counts. The timing metrics come from the main process, except the phase times, which are aggregated across ranks ([Phase times](#phase-times)).

## Logged metrics

| Namespace | Answers | Keys to watch |
|---|---|---|
| `async/*` | rollout throughput | `mean_rollout_latency`; job totals `total_rollouts`, `cumulative_mean_rollout_latency`, `total_generation_tokens`; `prefetch_hit_rate`, `prefetch_hits` / `prefetch_misses` (prefetching runs only); `requests_expired_in_sync`; `staleness_mean` / `staleness_max`, `crossed_push_rate` |
| `episode/*` | agent behavior | `turns`, `generation_tokens` (+`_max`, `_p90`), `natural_termination_rate`, `truncation_rate`, `truncation_alarm`, `error_rate`, `length_cutoff_turns`, `length_cutoff_in_call_turns`, `empty_turns`, `context_overflow`, `thinking_cap_turns`, `output_budget_exhausted`, `reasoning_cjk_rate`, `tool_calls`, `sandbox_infra_fault`, `sandbox_agent_fault`, `reward_scored` |
| `outcome/*` | task success | `solve_rate`, `all_pass_group_frac` / `all_fail_group_frac`, eval `success@k`, plus per-env keys such as `test_pass_frac` |
| `reward/*` | reward and decomposition | bare `reward` / `reward_std`; `within_group_std`; the components and `composition_residue` ([Reward decomposition](#reward-decomposition)) |
| `judge/*`, `reward_model/*`, `whitecircle/*` | external reward terms | `<source>/<name>/scored` plus per-source keys: [judge](../grpo/rewards/judge.md#metrics), [reward model](../grpo/rewards/reward-model.md), [White Circle](../grpo/rewards/whitecircle.md#metrics) |
| `logps/*` | policy confidence | `sampling_mean`, `advantage_cov`; the related `kl`, `entropy`, `kl_clamp_frac` are unnamespaced |
| `advantage/*` | the round's push on the sampled tokens | `net_token_mass`, `token_mass_scale`, `negative_only_mass` ([Token-mass balance](objective.md#token-mass-balance)) |
| `sampling/*` | engine/trainer agreement | `is_correction_active`, `is_weights_from_loss_forward`, `logratio_mean`, `is_ratio_mean` / `is_ratio_max`, `is_ratio_extreme_frac`, `is_ess_frac`, `is_correction_coverage`, `is_masked_frac`, `sampler_certain_frac`, `update_skipped`, `degenerate_group_frac`, `maxrl_zero_mean_group_frac`, `invalid_episode_frac`, `rows_over_cap_frac`, `forced_close_frac`, `untrainable_rows_frac`, `untrainable_rows_trained_frac`, `untrainable_turns_rowless_frac`, `zero_gradient_round` |
| `score_centering/*` | the centered gradient under `score_centering_top_k` | `active_frac`, `sampler_head_mass_mean`, `tail_ratio_mean`, `weight_zero_frac`, `correction_mean` ([Score centering](objective.md#score-centering)) |
| `routing/*` | MoE [routing replay](objective.md#routing-replay) | `replay_flip_rate`; under R3 ([rollout replay](objective.md#routing-replay)), the capture shape classes `rollout_full_frac`, `rollout_engine_omits_last_frac`, `rollout_completion_only_frac`, `rollout_unresolved_frac`, plus `rollout_prompt_len_mismatch_frac` |
| `rollout/*` | speculative decoding, on servers that draft | `spec_acceptance`, `spec_draft_tokens` ([below](#rollout)) |
| unnamespaced | TRL loss internals | `clip_ratio/*`, `cispo_clip_ratio` (under `loss_type: cispo`), `step_time` |

Environments add task-specific `outcome/*` and `reward/*` keys through their `rollout_metrics` hook.

### `async/*`

| Metric | Meaning |
|---|---|
| `prefetch_hits` / `prefetch_misses` | Training rounds, summed over the world's ranks, whose prefetched round was ready when the round started, versus rounds that had to wait for it, found it failed, or ran cold (the first `prefetch_depth` rounds of a run) |
| `prefetch_input_skips` | Logged once non-zero: prefetch submissions (each a round's prompts) skipped because a wedged worker's input queue stayed full; those prompts never train |
| `requests_expired_in_sync` | Per-round world count of request deadlines that expired across a weight sync (pause credited), each discarding a started turn. Nonzero: raise `request_timeout` |
| `staleness_mean` / `staleness_max` | Per round, the weight pushes between the count each episode was tagged with when it took its `max_concurrent_rollouts` slot and the trainer's count when the round trains. 0 without prefetch. With prefetch on, a push every step and one optimizer step per round (the default), the cold rounds read 0, then it settles at `prefetch_depth`, or below where episodes waited past a push for their slot. A push count, not a policy gap: the trainer's steps between pushes (`sync_weights_every_n_steps` above 1) do not show, and an episode that leases an adapter while a push is publishing it is tagged one push older than that adapter. The sampling-logprob gap is what `vllm_importance_sampling_correction` corrects |
| `crossed_push_rate` | Share of the round's episodes a push landed on while they ran, from the slot to the manager's receipt. Such an episode's tokens can come from more than one policy, but need not: a push between its slot and its first request, or after its final token, counts too. What a push does to the running requests is in [Streaming and quiesce](../../infrastructure/rollout-servers.md#streaming-and-quiesce). An adapter episode leases one version for its whole length and never crosses |

### `episode/*`

| Metric | Meaning |
|---|---|
| `thinking_cap_turns` | Turns whose counted reasoning reached a vLLM cap ([Thinking-cap metric](reasoning.md#thinking-cap-metric)) |
| `output_budget_exhausted` | Under `rollout_max_episode_tokens` only: episodes whose output budget no longer held a turn's answer room ([Trajectory length](episodes.md#trajectory-length)) |
| `truncation_alarm` | 1 in a round whose `truncation_rate` exceeds [`truncation_alarm_rate`](../../reference/configuration-reference.md#asyncrolloutconfig), which also warns each time the rate crosses it |

### Group and entropy diagnostics

| Metric | Meaning |
|---|---|
| `outcome/all_pass_group_frac` / `all_fail_group_frac` | Groups every / no valid member solved, by the environment's solve verdict (absent without one). High values: the task is too easy / too hard |
| `outcome/reasoning_terms_waived_frac` | Training episodes whose group earned no objective, so neither reasoning term was charged ([Failed groups](reasoning.md#failed-groups)). This counts episodes by the settled objective, which a veto zeroes, so it can exceed `all_fail_group_frac`. The train `reward/reasoning_*` means average in the waived zeros |
| `sampling/zero_gradient_round` | 1 in a train round in which no token anywhere carries a policy gradient. Tied rewards with no tool calls usually mean the server's parser leaves them as text, while tied rewards with calls mean the environment scores every attempt alike. A run that has not trained yet raises at [`zero_gradient_round_limit`](../../reference/configuration-reference.md#asyncrolloutconfig) of them in a row. After its first trained round, a streak that long only warns, and a resume keeps both the streak and that verdict |
| `sampling/degenerate_group_frac` | Groups whose valid members' settled environment rewards are all equal, or with fewer than two valid members; logged in train rounds under `drop_degenerate_groups` |
| `sampling/maxrl_zero_mean_group_frac` | Groups whose valid members' mean reward is not positive, which [MaxRL](objective.md#advantages) gives advantage 0 and so no gradient; logged in train rounds under `use_maxrl`. High values: most prompts are never solved, so the run learns from few groups |
| `logps/advantage_cov` | Covariance of each loss token's pre-update log-prob with its advantage. It pools contexts, so its sign need not match the `entropy` trend, which [`advantage/net_token_mass`](objective.md#token-mass-balance) predicts |

### `sampling/*`

| Metric | Meaning |
|---|---|
| `logratio_mean` | Unclamped mean log-ratio in nats, near 0 when healthy ([IS correction](objective.md#importance-sampling-correction)) |
| `is_correction_coverage` | Share of loss tokens that carry a correction: covered by the engine's sampling log-probs and not emitted with probability 1 |
| `is_masked_frac` | Share of those a mask stage zeroed |
| `is_masked_traj_frac` / `is_masked_token_frac` | World-wide share of corrected trajectories masked whole, and of corrected tokens masked, logged in train rounds under `skip_update_masked_frac`, which trips on the larger ([Breaker](objective.md#breaker)) |
| `truncated_masked_frac` | Share of trajectories `mask_truncated_completions` dropped as truncated |
| `is_ratio_extreme_frac` | Share of corrected tokens whose raw ratio lies outside `[1/c, c]` before any mask, `c` being `vllm_importance_sampling_clip_max` |
| `is_ess_frac` | Normalized effective sample size `(Σw)² / (n Σw²)` of the applied IS weights; it falls as a few tokens carry the correction |
| `is_ratio_mean` / `is_ratio_max` | The ratios that survive the mask stages; under score centering the 0/1 keep verdict, 1 on every kept token, as the centered term carries the weight ([Score centering](objective.md#score-centering)) |
| `is_weights_from_loss_forward` | 1 on a round whose IS weights came from the loss forward, 0 on one a no-grad pass weighed ([Weight from the loss forward](performance.md#weight-from-the-loss-forward)). On a 1 round `logratio_mean`, `is_ratio_*` and `is_ess_frac` read loss tokens only and `is_masked_frac` is absent (no mask stage can run) |
| `sampler_certain_frac` | Tokens the engine emitted with probability 1, which carry no correction (a forced reasoning close instead gets ratio 0, `forced_close_frac`) |

### `routing/*`

| Metric | Meaning |
|---|---|
| `rollout_unresolved_frac` | The R3 shape class that says replay is degrading; a rank whose routed rows are all unresolved fails the step |
| `rollout_prompt_len_mismatch_frac` | Rows whose engine prompt length differs from the trainer's: their completion still replays, their prompt routes naturally. A subset of `full` and `engine_omits_last`, not a class of its own |

### `rollout/*`

Logged while a vLLM server runs [speculative decoding](../../infrastructure/rollout-servers.md#throughput), by online GRPO too. A server that reports no draft counters adds nothing, and with none that does, neither key is logged.

| Metric | Meaning |
|---|---|
| `spec_acceptance` | Drafted tokens the target accepted over those drafted, across every server. A fall as the policy trains away from its drafter takes the speedup with it. It also falls when the policy itself grows less certain, so read it beside `entropy` |
| `spec_draft_tokens` | Tokens drafted, across every server |

The main process reads the servers' counters once per round, after every rank has collected its episodes, and logs the change since its last reading. The counters are per server, not per request, so a reading covers everything the servers drafted in between:

- **Without prefetch**, that is the round itself, drafted on one set of weights.
- **Under prefetch**, it is what the servers drafted during one step, for every round then in flight (up to `prefetch_depth`), mostly later rounds than the one the step trains on. A weight push lands inside the interval, so its effect shows in part at its own step and in full at the next. `spec_draft_tokens` swings from step to step, as rounds that generate side by side finish together.
- **An eval round** logs under `eval_`. Under prefetch it also counts the training rounds generating beside it.

With `logging_steps` above 1, both keys are plain means over the rounds, not weighted by the tokens each drafted.

A server that does not answer is left out of that reading with a warning, and its next one covers both. If its very first reading fails, the next only sets the baseline, so that round leaves the server out too.

A server that restarted is counted from zero. The restart shows only as a change no running server can make: a total that fell, or more tokens accepted than drafted. One that has already caught up to a possible change goes unnoticed, and that reading is wrong.

### Slices

Metrics are sliced by each episode's resolved effort level, as `effort/<level>/*`, and by any string an environment stamps under `trajectory.info["slices"]`, as `<slice>/<value>/*`. Code contests stamps the language (`language/cpp/*`) where the run offers a choice of languages. Each slice carries `count`, `reward`, `generation_tokens`, `reasoning_tokens`, `turns`, `truncation_rate` and `solve_rate`, plus the environment's own `episode/*` keys without that prefix (`effort/high/test_calls`).

### Step timings

`profiling/Time taken: <Trainer>.<name>` (main process) includes `rollout_acquire`, `build_training_tensors` and `weight_sync`. `rollout_acquire` is the generation wait, and it is near zero on a prefetch hit.

TRL's unnamespaced `step_time` only measures the body of its own `training_step`, so it excludes the clip and the optimizer step. On the environmental trainer it also excludes the weight push, which happens before that body. For the time of the whole step, use `step_time_seconds` (`enable_efficiency_metrics: true`) or the sum of the [phase times](#phase-times).

### Phase times

To see where the wall time of each optimizer step goes, set `log_phase_times: true` on the online or environmental trainer. You then get two numbers per phase, in seconds per step, averaged since the last log. `phase_time/<phase>_s` is the mean over the ranks, and `phase_time/<phase>_max_s` is the slowest rank.

A phase does not include the time of the phases nested in it, so the `_s` keys add up to the mean step wall time of the ranks. The `_max_s` keys do not add up this way. Each one may come from a different rank, so their sum can be larger than the step time of any rank.

The slowest-rank key shows you skew that the mean hides, like an EP rank waiting on a hot peer, or a slow rollout on one rank.

| Phase | Time between |
|---|---|
| `rollout` | the generation wait: the environmental trainer's round acquisition (near zero on a prefetch hit), online GRPO's engine generation |
| `sync` | the engine weight push |
| `build` | the rest of building a round's training tensors, the no-grad forwards aside |
| `no_grad`, `no_grad_ref` | the policy's and the KL reference's no-grad forwards on the environmental trainer, which times each of its two passes. Online GRPO reports every no-grad scoring pass, TRL's old-policy and reference forwards, as `no_grad` |
| `loss_forward` | `_compute_loss`, summed over micro-steps |
| `post_backward_finish` | completing FSDP2's post-backward after each micro-step |
| `micro_step` | the rest of each `training_step`: mostly the backward |
| `reduce` | the last micro-step's end to the optimizer: the clip, the norm all-reduce, the deferred EP and TP gradient sweeps |
| `optimizer` | the optimizer step |
| `log_emit` | the `log` call, completions record included |
| `unaccounted` | the step's wall time no phase holds (an untimed phase, an eval round, a checkpoint save); negative where spans overlap that should nest |

The timing uses CUDA events that are recorded on the current stream, so it does not drain the queue. Logging the report costs one all-reduce per log.

## Reading the metrics

- `reward_std` is not the learning signal, because it is dominated by the difference in difficulty between problems. The signal is the spread within each group, `reward/within_group_std` (the mean of the per-group std). If this is close to zero, the groups are degenerate, and there is no gradient ([Advantages](objective.md#advantages)).
- `episode/natural_termination_rate` is the fraction of episodes that reached `done` without being truncated. It is not a solve rate. That is `outcome/solve_rate`, which comes from environments with a solve verdict (code contests).
- `episode/length_cutoff_turns` counts the turns that were cut at their token cap. `episode/empty_turns` counts the turns that have neither a tool call nor visible content. Both are [unproductive turns](episodes.md#unproductive-turns). `episode/reasoning_cjk_rate` tracks reasoning that has drifted into CJK script.
- A rising `reward` only indicates progress on the task when `reward/objective` also moves, because shaping and external terms can move `reward` too.
- The headline `reward`, `reward_std` and `reward/within_group_std` only cover valid episodes. `sampling/invalid_episode_frac` reports the rest in train rounds. The `reward/*` components, the reasoning charges and the slice rewards also average in the invalid episodes ([Batch construction](objective.md#batch-construction)).

### Reward decomposition

The `reward/*` components separate objective from shaping ([Environment arm](../grpo/rewards/README.md#environment-arm)):

| Component | What it is |
|---|---|
| `reward/objective` | The environment's grade, priced by its term |
| `reward/turn_shaping`, `reward/tool_shaping` | Per-turn and episode-level shaping |
| `reward/<name>` | The environment's own terms (`reward/submission`, …) and each `judge`, `reward_model` or `whitecircle` term |
| `reward/reasoning_floor`, `reward/reasoning_price` | The trainer's charges, each while its term is on ([Reasoning length reward](reasoning.md#reasoning-length-reward)) |
| `reward/composition_residue` | Mean absolute gap between the components and the settled reward |

The environment's components (everything except the trainer's charges) add up to exactly the reward it settles, so if you see a nonzero `composition_residue`, there is a channel that bypasses them. The headline `reward` also includes the reasoning charges from the trainer.

### External terms

- `episode/reward_scored` below 1 means a judge, reward-model or White Circle call did not reach a verdict. The term is named by `<source>/<name>/scored`. It scores 0, and its `on_error` decides whether the episode stays in the baseline ([Outages](../grpo/rewards/README.md#outages)).
- `judge/<name>/veto` is the share of judged episodes a veto check fired on ([Veto judge](../grpo/rewards/judge.md#veto-judge)).

## Saved trajectories

`save_completions` (on by default) writes the rollouts since the last log. Each rank writes one part, with its own episodes, to `<output_dir>/completions/completions_<step>/rank<NN>.parquet` (the rank is zero-padded to the world's width). The directory of a step is its record, and you can read it back whole with `pd.read_parquet("completions/completions_00010")`.

Eval rounds write to `completions_<step>_eval/`, whose parts together hold the whole eval set. Under TP or ETP, the leader of each group writes that group's episodes, once. If wandb is in `report_to`, a `completions` table is also logged.

| Column | Holds |
|---|---|
| `completion` | Detokenized message text, whatever `train_on_sampled_tokens` |
| `environment_reward` | The episode's reward; less the `reward_components` sum, it is what the trainer's reasoning terms charged |
| `advantage` | The scaled value the trajectory's trainable rows carry |
| `reward_components` | The settled `reward/*` components, as JSON |
| `reward_details` | Each scored term's rationale by term name, such as a veto judge's fired checks and quotes |

Both JSON columns are `{}` when empty. TRL's `log_completions` only affects the console table. It prints `num_completions_to_print` rows.

The console and wandb tables are built from a sample that is gathered to global rank 0. Each rank contributes `ceil(num_completions_to_print / world size)` rows, and the text is cut to 8,000 characters per cell. If you don't set `num_completions_to_print`, all the rows are sent, so you should set it on a large run. The parquet parts keep all the rows and the full text.

### Cut tool calls

If the engine cut a turn off in the middle of a tool call, the partial call is shown after the text of the turn, with this tag: `cut by the engine before the turn closed; never run`. It never runs, and later turns never see it. It shows you what the tool parser salvaged. When the sampled ids of the turn are captured on vLLM, the call being written instead shows the text that the policy wrote, decoded from those ids, less the visible message of the turn:

- with thinking on, the text after the reasoning close, if the run has a [reasoning cap](reasoning.md#reasoning-cap) whose `rollout_reasoning_end_token` encodes to a single token;
- under [thinking off](reasoning.md#thinking-off), the whole turn, with no budget needed.

In both cases, the text also holds any call written before the cut one in the turn.

### Writer rank

Every rank that is not a TP or ETP follower writes its own part to its node's `output_dir`, so no rank gathers another's trajectories. On per-node storage, a node's directory holds the parts of its own ranks. Only the tables' sample reaches global rank 0. If a write fails (a full disk, a wandb outage), the step fails on every rank.

## Halts

There are four rules that can end a run. Each one raises on every rank when the run's rounds train
on nothing or on a biased sample:

| Rule | Halts when |
|---|---|
| Empty steps | two steps in a row hold no valid episode anywhere in the world |
| [`zero_gradient_round_limit`](../../reference/configuration-reference.md#asyncrolloutconfig) | that many train rounds in a row carry no policy gradient, in a run that has not trained yet |
| `episode_error_rate_limit` | the world-wide `episode/error_rate` of a train round stays over it (0.5) for `episode_error_round_limit` rounds (3) in a row |
| `tool_parser_watch_rounds` | that many rounds hold the template's tool-call opening in an assistant turn's text while the run has parsed no call ([Tool calls](episodes.md#tool-calls)) |

If an episode errors or takes longer than `request_timeout`, it is trained as a masked row and stays out of the baseline. So if the slow episodes of a run time out, the run only learns from the fast ones, which pushes it toward short answers.

A brief grader failure does not stop the run, since it does not fail half the episodes in three consecutive rounds. The error rate is logged every round, as `episode/error_rate`.

The startup preflight times a short generation on each server. It refuses a server that would need more than twice `request_timeout` for a full `rollout_max_tokens` turn, and warns if it would need more than half of it ([Startup preflight](../../infrastructure/rollout-servers.md#startup-preflight)).

The counters for the first three rules, and the early-stop streaks below, are saved along with the pending prefetch rounds in each checkpoint, and are read back on a resume. That way a resumed run continues with the patience budget it had left, rather than getting a full one.

The tool-parser watch does not keep state in the checkpoint, so a resumed run re-arms it and starts its count over.

## Early stop

Early stop is off unless you give it a condition. A run that does not have a KL term can drift into entropy collapse or entropy explosion, and both start slowly enough for you to stop on them.

Each condition counts the number of consecutive readings that breach it. When any of them reaches `early_stop_patience` (default 3), training ends, on a verdict taken across the ranks.

- **A reading** is one line in the training log (the window mean if `logging_steps` is greater than 1). The gap and the [breaker](objective.md#breaker) (table below) are counted once per generation round, so a step that reuses its round does not change their count.
- **The stop** means that the current step does not save or evaluate, including an epoch save. The run logs the reason and exits with a non-zero code on every rank. Resume from a checkpoint taken before the drift started.

| Knob | Stops when | Reads |
|---|---|---|
| `early_stop_entropy_band` | `entropy` stays outside `[low, high]` | TRL's `entropy` |
| `early_stop_logratio_gap` | the trainer-vs-sampler gap stays above it | the magnitude of `sampling/logratio_mean`; needs the IS correction |
| `early_stop_on_skipped_updates` | the breaker skipped every update, leaving the policy frozen where the rollouts disagree with it | `sampling/update_skipped`; needs `skip_update_masked_frac` |

TRL's `entropy` metric also counts a micro-batch where all the loss tokens were dropped (degenerate groups, invalid episodes, padding rows) as 0. The metric therefore reads low when there are drops, and it moves when the fraction of drops changes.

Both the band and the gap are model-specific, so look at a healthy run to get them. The gap grows with entropy, and more quickly than entropy once the policy flattens, so it shows a drift before entropy does.

- The Qwen3.6 vLLM code-contests recipes with thinking on, except under the notes harness, stop on a band of `[0.12, 0.40]` and a gap of `0.005`.
- Every code-contests recipe stops on skipped updates.
