# Objective and Stability

The loss is TRL's GRPO objective ([Online GRPO](../grpo/online.md#grpo-objective-for-verifiable-rewards)) with TRL's default `loss_type: dapo`, a token-sum loss divided by the step's loss-token count (the DAPO normalizer). Its `epsilon` clip (`0.2`; no recipe sets `epsilon_high`) is inert at `num_iterations: 1` and the default `steps_per_generation`.

Rollouts differ from the trainer's policy by the [numerics gap](#trainer-and-engine-noise) between engine and trainer, and by a weight lag. The lag is up to `prefetch_depth` rounds under prefetch (one round per optimizer step at the default `steps_per_generation`), plus up to `sync_weights_every_n_steps − 1` more between syncs. An importance ratio corrects for this. The trust region is a set of masks on the ratio, not a KL term.

## Training rows

`train_on_sampled_tokens` trains on the ids the model sampled, so there are no re-tokenization mismatches (tool-call rendering, argument whitespace, reasoning re-render). Each assistant turn is its own row, made of the engine's rendered prompt ids followed by the turn's sampled ids. The row shares the trajectory's advantage.

vLLM returns the ids under `--return-tokens-as-token-ids` (SGLang needs no flag). The [importance-sampling correction](#importance-sampling-correction) also needs `--logprobs-mode processed_logprobs`.

### Tagged rows

Three kinds of turn are tagged untrainable ([Untrainable turns](#untrainable-turns)):

- `truncated`: the engine cut the turn.
- `empty`: the turn holds neither a tool call nor visible content.
- `calls_rejected`: every tool call named a nonexistent tool or was refused without running.

A tagged turn stays in the next turn's prompt, unless it shows nothing ([Unproductive turns](episodes.md#unproductive-turns)).

A tagged row needs the turn's sampled ids. Without them, or on the single-row path, the turn trains on nothing. `sampling/untrainable_turns_rowless_frac` is the share of untrainable turns left with no row (missing ids, over `max_train_row_tokens`, a rejected re-render, or the single-row path).

### Single-row fallback

- **Lost completion ids** on any untagged turn drop the whole trajectory to a single re-tokenized row, with one warning that gives the remedy. If the environment's view rewrites earlier turns (`rewrites_history_in_view`), no one render matches what the engine saw, so the episode is invalidated instead.
- **A turn that showed only its carried reasoning** (`carry_reasoning`: a cut or empty turn with no visible text or call) is in its retry's request with its thought, but is not in any later request. The single row renders what the later requests show, so the episode is invalidated when that retry trains.
- **Lost prompt ids** alone re-render that prompt through the serving template, silently. If the template rejects the prefix, the episode is invalidated (only that row if the turn is untrainable).
- **A span boundary** that the single-row path cannot pin invalidates the episode, so no guessed span is trained.

The single-row path locates every assistant span inside one render of the turns the engine's later requests show ([Unproductive turns](episodes.md#unproductive-turns)), because chat templates are not prefix-monotone: Harmony rewrites an archived turn's terminator and drops its reasoning, and Qwen3 drops reasoning once a later user message arrives. A boundary is either a prefix render that is verified to be an exact prefix or the block's own length, measured by re-rendering with the message duplicated. Each prefix is also tried with `turns_follow` set, because more turns follow it. The trained span starts where the engine's generation prompt stops agreeing with the render. No boundary is carried across turns, because BPE merges a role header with each turn's first token differently.

`train_on_sampled_tokens: false` forces the single-row path and turns off the importance-sampling correction, so batches are trained uncorrected (with a warning). It is refused wherever [forced reasoning closes](#forced-reasoning-closes) need the correction, and under an environment whose view rewrites earlier turns, at construction and by the script before the model load.

## Importance sampling correction

The trainer recomputes the log-probs of the sampled tokens and multiplies the per-token loss by `clamp(exp(logπ_recompute − logπ_sampling), max=vllm_importance_sampling_clip_max)` (TRL default `3.0`). This correction is on by default. If the log-probs that [training rows](#training-rows) capture are missing, it is disabled with a warning. `logπ_recompute` comes from a no-grad pass over the round's rows or, under `loss_forward_importance_weights: true`, from the loss forward's own detached log-probs ([Weight from the loss forward](performance.md#weight-from-the-loss-forward)).

- Truncation is token-level and only from above, which is TRL's `token_truncate` with no lower clip set. `vllm_importance_sampling_mode` is accepted at TRL's default or `token_truncate`. Any other value, or a set `vllm_importance_sampling_clip_min`, is refused at trainer construction.
- `loss_type: vespo` is refused at trainer construction, in every config. VESPO weighs each turn row by the sum of its per-token log-ratios, so one token at ratio 0 (a [mask stage](#trust-region-masks), a [forced reasoning close](#forced-reasoning-closes)) takes the whole row's weight to about 1e-15 with no error. Use a per-token loss: `dapo`, `dr_grpo`, `cispo` or `grpo`.
- Under the geometric band or the negative-advantage drift mask (`isr_opsm_delta`; both in [Trust region masks](#trust-region-masks)), set `rollout_top_p: 1.0` (default `0.95`) and leave `rollout_top_k` and `rollout_min_p` off, since a cut moves every uncertain position and the band reads that as drift. A server that renormalizes log-probs over the cut raises at startup. Keep `rollout_repetition_penalty` at `1.0` there too. The engines' sampling log-probs include the penalty and the trainer's do not, so every penalized position reads as drift, and the startup preflight refuses it.

Watch `sampling/logratio_mean` first. It is the unclamped mean log-ratio in nats, near 0 when healthy. A growing negative drift means either:

- **Broken weight sync** ([Weight synchronization](setup.md#weight-synchronization)).
- **Drift in a run with no KL term.** The gap then widens ahead of a climbing `entropy` while `advantage/net_token_mass` stays negative ([early stop](monitoring.md#early-stop)). [`balance_token_mass`](#token-mass-balance) cancels the net push, which has a small measured effect on entropy.

### Forced reasoning closes

A reasoning close the engine forced at a turn's reasoning cap ([Reasoning cap](reasoning.md#reasoning-cap)) gets ratio 0 and stays in the DAPO normalizer. The policy did not choose it, so training on it would shift the model's own probability of ending its reasoning.

- **Detection.** A forced close is a run of `rollout_reasoning_end_token` ids, each at sampling log-prob exactly 0. The run is one token for Qwen3.x `</think>`, Gemma 4 `<channel|>` and Inkling 2 `<|end_message|>`, and six for gpt-oss's `<|end|><|start|>assistant<|channel|>final<|message|>`. `sampling/forced_close_frac` is their share of the tokens carrying sampling log-probs.
- **Required correction.** A run whose vLLM reasoning cap can bind (`rollout_max_thinking_tokens`, or `rollout_max_tokens` less `rollout_max_answer_tokens`) is refused at construction without the correction if its tokenizer resolves the marker.
- **Unresolved marker.** A marker that the tokenizer does not write (`</think>` on Gemma 4, gpt-oss or Inkling 2) is refused at construction when a cap can bind, since the forced closes could not be excluded from the loss. A run with no cap never reads it.

## Trust region masks

The `isr_*` stages mask tokens but do not reweight them. A masked token loses its policy-gradient term but keeps its KL anchor. All of them are off by default and raise without the IS correction. You can combine them, and each pools a trajectory's turn rows.

| Knobs | Stage | Metric |
|---|---|---|
| `isr_geo_band_min` / `isr_geo_band_max` | Mask a trajectory whose `exp(mean log-ratio)` leaves it. | `sampling/is_geo_band_masked_frac` |
| `isr_veto_min` | Mask a trajectory if any corrected token's raw ratio drops below it. | `sampling/is_veto_masked_frac` |
| `isr_opsm_delta` | Mask negative-advantage trajectories drifting past N nats. | `sampling/is_opsm_masked_frac` |

The geometric band (NeMo-RL's seq-mask-tis, slime's MIS) needs both bounds, `0 < min < 1 < max`, with `[0.99, 1.01]` as a starting point. The veto follows verl and slime (about `1e-4`), and the negative-advantage mask is DeepSeek-V3.2's off-policy sequence masking. The code-contests recipes run the band at `[0.95, 1.05]` with `isr_veto_min: 1.0e-4` and `isr_opsm_delta: 0.05`.

**Size the geometric band above the numerical floor.** Trainer and engine run different bf16 stacks ([Trainer and engine noise](#trainer-and-engine-noise)), so their mean log-ratio is not zero at identical weights. Check `sampling/logratio_mean` on your serving shape before setting a band, because a band inside that floor masks every step. If masking persists at low entropy, trainer and engine disagree. Fix the disagreement instead of widening the band.

TRL's `off_policy_mask_threshold` is refused, because this trainer never emits the batch key it reads.

### Breaker

`skip_update_masked_frac` (`(0, 1]`, off by default) requires at least one stage. It trips when `sampling/is_masked_traj_frac` or `sampling/is_masked_token_frac` passes it. A tripped round has its advantages zeroed and its gradients dropped (`sampling/update_skipped`).

Above a high masked fraction, the surviving rows are a selection-biased sample, the rows where the drifted policy still agrees with the rollout, so training on them amplifies the drift. Skipping keeps the policy unchanged until the next weight sync re-anchors the rollouts. A reasonable range is `0.3` to `0.5`.

### Engine reference

`isr_engine_reference: true` (off in the recipes) removes the floor between trainer and engine from the stages. Each training round, the engine re-scores every train row that carries sampling log-probs, under the weights it last received, and the stages read that log-ratio. The engine's own decode-vs-prefill gap stays in it, so the band still needs some room. Check `sampling/engine_logratio_mean` on your serving shape. `sampling/numerics_logratio_mean` logs the trainer-vs-engine part that is left out, and `sampling/engine_rescore_coverage` logs the share of corrected tokens that were re-scored.

It needs `rollout_temperature` and `rollout_top_p` of `1.0`, with `rollout_top_k`, `rollout_min_p` and `rollout_repetition_penalty` off. It costs one prefill per row, so a vLLM server needs memory headroom ([Throughput](../../infrastructure/rollout-servers.md#throughput)). `isr_engine_rescore_per_server` (default 128) bounds the prefills in flight on each server across all ranks. A row whose re-score misses its deadline uses the trainer's log-ratio and is counted in `sampling/engine_rescore_miss_frac`. At startup, a probe compares a server's prompt log-probs between an eager prefill and CUDA-graph prefills of its prefixes. It refuses a server where they differ at the positions the model scores above −1.0 log-prob (bf16 noise alone reaches several nats at low-probability ones). vLLM's V1 runner differs there under MTP speculative decoding, but the image's Model Runner V2 passes ([vLLM server patches](../../infrastructure/rollout-servers.md#vllm-server-patches)).

## Score centering

If the sampler differs from the trainer (low-precision rollouts, a stale policy), the plain gradient drifts. Even on a constant reward, the sampled tokens' scores sum to `q − p` in logit space, so the policy moves even when there is nothing to learn. For each token, score centering ([arXiv:2609.20807](https://arxiv.org/abs/2609.20807), App. A) subtracts the importance-weighted score-function mean of the sampler's top-`K` candidates. It models the mass outside them as the trainer's own tail rescaled to the sampler's.

With `K` equal to the vocabulary, the expected update on a constant reward is exactly zero under the conditions below. With a truncated head, the drift cancels where the candidates hold nearly all of the sampler's mass on the tokens where sampler and trainer disagree. Under `tis` with clip `c`, `α = min(1, ρ·c)`. Once the sampler's mass outside the candidates reaches `1/c` of the trainer's, `α` stays at 1 and the tail no longer cancels. The expected update on that token is then plain TIS's, apart from what the candidates cover, so a truncated head may remove little of the drift.

Set `score_centering_top_k` to turn it on ([fields](../../reference/configuration-reference.md#asyncrolloutconfig)) and raise it until `score_centering/sampler_head_mass_mean` is near 1 and `tail_ratio_mean` stays below `1/c`. The candidates come from an SGLang rollout server ([Candidate log-probs](../../infrastructure/rollout-servers.md#candidate-log-probs)).

- **Estimator.** With `p` the trainer's and `q` the sampler's probabilities, `H` the candidates and `f` the weight, a token's term is `w_y·logπ(y) − Σ_{v∈H} c_v·logπ(v)`, where `w_y = f(p_y/q_y)`, `c_v = q_v·f(p_v/q_v) − α·p_v`, `α = ρ·f(1/ρ)` and `ρ` the ratio of the sampler's to the trainer's mass outside `H`. Every weight is detached. The sampled token need not be a candidate.
- **What the zero needs.** The zero holds only when every loss token shares one normalizer that no sampled token moves, and no keep rule reads the sampled tokens. `dr_grpo` and `luspo` divide by constants. `dapo`, `cispo` and `bnpo` divide by a token count of the round or micro-batch, which moves with the sampled lengths, so their zero holds as far as that count stays put. `grpo` and `sapo` weigh each token by `1/|o|` of its row, which ends where the sampled turn stopped. A [mask stage](#trust-region-masks) that fires, `mask_truncated_completions` and the [untrainable-turn](#untrainable-turns) rule keep or drop a row based on what was sampled. Each of these leaves an expected update that centering does not cancel. A mask that reads only token positions keeps the zero.
- **Weight `f`.** `score_centering_weights` is `none` (1), `tis` (truncated at `vllm_importance_sampling_clip_max`) or `mis` (the ratio inside `[score_centering_mis_low, score_centering_mis_high]`, else 0). It replaces the token ratio of the [correction](#importance-sampling-correction). Leave `vllm_importance_sampling_correction` on only to feed the [mask stages](#trust-region-masks), whose 0/1 verdict then drops a masked token's whole term, centering included, and counts in the [breaker](#breaker). `sampling/is_ratio_mean` and `is_ratio_max` read that verdict (1 on kept tokens).
- **Where it runs.** The loss forward scores the candidates alongside the sampled token in one chunked head sweep and returns a surrogate log-prob that has the policy's value and the gradient of the term above, so TRL's coefficient, masks, normalizers and the packed loss scale apply unchanged. A token the sampler emitted with probability 1 trains on its plain score. The head costs `1 + K` log-probs per position, and the batch carries 8 B per candidate per token.
- **Metrics.** These are taken over the centered loss tokens of all ranks, once per generation round: `score_centering/active_frac`, `score_centering/head_mass_mean` (trainer) and `sampler_head_mass_mean`, `tail_ratio_mean` (`ρ`), `weight_mean`, `weight_zero_frac` (tokens `mis` zeroed) and `correction_mean`.
- **Refusals.** Construction, and the script before its server preflights, refuse `rollout_backend: vllm`, `train_on_sampled_tokens: false`, a filtered sampler (`rollout_top_p < 1`, `rollout_top_k`, `rollout_min_p`, a `rollout_repetition_penalty` other than 1), `use_chunked_grpo_logprobs: false`, `loss_forward_importance_weights`, `balance_token_mass` and `isr_engine_reference`. Construction also refuses `num_iterations > 1` or accumulation that straddles a generation round (TRL's PPO clip would replace the gradient), `beta != 0` and `importance_sampling_level` other than `token`. Online GRPO rolls out through vLLM only and offline GRPO has no sampler, so neither has the knob.
- **Advantage scale.** Group-std scaling works here because the cancellation holds for any per-group detached scale. `scale_rewards: none` is the paper's setting. [MaxRL](#advantages) works for the same reason: it only changes the detached per-trajectory advantage that multiplies each token's centered term.

## Advantages

A trajectory's advantage is its total reward minus the mean over its group's valid members. `scale_rewards` picks the divisor:

| Value | Effect |
|---|---|
| `batch` | Global batch std (the recipes' choice): degenerate groups stay near zero. |
| `none` | Unscaled (Dr.GRPO): gradient magnitude tracks the raw reward spread. |
| `group` | Per-group std (TRL's default): a near-zero std on a sparse reward amplifies noise. |

`scale_rewards_std_floor` (default `0`, `0.2` in the code-contests recipes) divides by `max(std, floor)`, so a degenerate batch cannot inflate its noise into full-scale advantages. Set it below the healthy batch std. A floor above `0` under `scale_rewards: none` is refused.

`use_maxrl` (default off) divides by the group's valid mean instead, MaxRL's estimator ([arXiv:2602.02710](https://arxiv.org/abs/2602.02710)): `A = (r − r̂) / r̂`, and `A = 0` for a group whose mean `r̂` is 0. On a pass/fail reward its gradient is an unbiased estimate of the truncated maximum-likelihood objective `−Σ_{k<N} (1−p)^k / k` for group size `N` and per-prompt success rate `p`, which weighs hard prompts up. One success in 16 gets advantage 15, where mean-centering gives 0.94.

MaxRL requires non-negative rewards, checked every step on every rank together. It is refused with `scale_rewards` other than `none`, a std floor, RLRR, and here the [reasoning price or floor](reasoning.md#reasoning-length-reward), which subtract from the reward. It composes with `drop_degenerate_groups` and the token-mass balance. `sampling/maxrl_zero_mean_group_frac` is the share of groups whose valid members' mean reward is 0, which get no gradient (on a pass/fail reward, the groups with no success). Online GRPO takes the same knob.

A non-finite reward or advantage fails the step on every rank.

`drop_degenerate_groups` is on by default here (off for online GRPO). It drops a group whose members all have the same settled environment reward, since that group would only inflate the DAPO normalizer (`sampling/degenerate_group_frac`). DAPO's dynamic sampling also resamples replacements for the dropped groups, but this knob does not. The trainer's [reasoning floor and price](reasoning.md#reasoning-length-reward) are left out of the comparison, so reasoning length alone never breaks a tie.

`mask_truncated_completions` is enforced here, not in TRL's generation path. The recipes leave it off.

### Token-mass balance

`balance_token_mass` (default off, on in the code-contests recipes) cancels each generation round's net push on the sampled tokens.

A group's advantages sum to zero, but their token-weighted sum does not. Where failures run longer than solves, each round pushes the sampled tokens down, and where solves run longer, it pushes them up. In measured runs (Qwen3.5-2B GRPO on GPU and a CPU model) the entropy effect of this net push is small, and the balance did not beat a matched smaller learning rate.

- The balance sums the trainable rows' positive and negative mass, `P` and `N`, and the [untrainable-turn](#untrainable-turns) rows' negative mass `U`, over every rank, where mass is advantage × IS-weighted trained tokens. It scales down the heavier side, `P` or `N + U`, by their ratio, never up, and keeps every row's sign and within-sign order, so the whole round nets to zero.
- If cut turns carry much of the negative mass, the balance shrinks their negative advantage along with the rest, and the trainable rows on their own still push the sampled tokens up.
- The scale decreases continuously to 0 as the lighter side empties, so a one-sign round does not train on those advantages. If there are no untrainable rows, the heavier sign is scaled to `(1 - |net|) / (1 + |net|)` of its unbalanced strength.

| Metric | Meaning |
|---|---|
| `advantage/net_token_mass` | `(P - N) / (P + N)` before balancing, the trainable rows only; logged with the knob off too. With the knob off and `s` the `negative_only_mass`, the whole round's push is `(1 - s) × net - s`. Under a token-sum loss, a negative push raises entropy, a positive one lowers it |
| `advantage/token_mass_scale` | The applied factor |
| `advantage/negative_only_mass` | The untrainable rows' share of the trained mass |

A non-finite mass raises on every rank, whether or not you turn on the balance. The balance also raises unless `loss_type` is `cispo`, `dapo` or `dr_grpo` (one normalizer for every loss token of a step) and `top_entropy_quantile` is `1.0`.

## Untrainable turns

[Tagged](#tagged-rows) turns (cut, empty, or all calls rejected) train only on a negative advantage (strictly below 0), as per-turn rows of their sampled ids.

- For a tagged row with a non-negative advantage, `tool_mask` is cleared before the DAPO normalizer is taken, in train and eval alike, so the row is excluded from both the loss and the normalizer.
- A forced reasoning close inside a kept row still gets ratio 0.
- `sampling/untrainable_rows_frac` is the share of rows tagged, and `sampling/untrainable_rows_trained_frac` is the share of those that reached the loss.

## KL and template protection

`beta > 0` adds TRL's k3 KL term. `use_bias_correction_kl` (on by default) multiplies it by TRL's policy ratio `exp(logπ − logπ_old)`, which at `num_iterations: 1` is about 1 in value but not in gradient. `use_bias_correction_kl: false` keeps the plain term, and the correction is refused at `importance_sampling_level: sequence` ([Online GRPO](../grpo/online.md#forced-and-refused-settings)). The engine importance weight never enters this term. An unconditional clamp (`clamp_ref_logps`) caps its log-ratio at 5 nats where the reference favors a token the policy suppresses, so that side stays under `e^5 − 6 ≈ 142`. The other side is not clamped and grows linearly with the gap. A persistently non-zero `kl_clamp_frac` (the clamped share of real loss tokens) means the policy is far from the reference.

`top_entropy_quantile < 1.0` trains only the highest-entropy tokens. On its own, this leaves out the low-entropy structural tokens (role markers, tool delimiters, BOS/EOS) until tool calls stop parsing. `ProtectedTokenEntropyMixin` therefore unions the tokenizer's special and added tokens back in. If the mask's shape does not match the last log-prob forward's completion ids, it raises. The code-contests recipes leave `top_entropy_quantile: 1.0` and set `tool_error_penalty: 0.05` on the reward side.

## Routing replay

`routing_replay` pins the top-k expert selection to a recorded mask, so the gradient forward runs through the routing the IS ratios were computed on. The gate weights are still re-derived from the live router scores, so replay removes only the discontinuous routing-flip part of the divergence (Qwen's Routing Replay, DeepSeek's Keep Routing).

- `recompute` (R2) captures the mask in the trainer's no-grad log-prob pass and replays it in the update. Because both passes are the trainer's, it leaves the trainer-versus-engine gap where it was. It needs a config that runs that pass: the IS correction, a nonzero `beta`, `num_iterations > 1`, or misaligned gradient accumulation. `loss_forward_importance_weights` is refused with it, because with one forward there is no pass to pin the update to.
- `rollout` (R3, experimental) replays the engine's own selection through the update and, where it runs, the no-grad pass, so it can narrow that gap. It needs `train_on_sampled_tokens` and a capture-capable server. Positions the engine did not cover (prefix-cache hits) keep natural routing, so check the capture coverage on your serving shape before a long run.

Both require MoE EP layers. Gemma 4, Inkling-2-Mini and Zaya are rejected at construction. Both modes only pin the MoE selection. A sparse-attention key selection is recomputed in each trainer forward: QSA's on Qwen3.8-Flash-Next and Qwen4 ([Qwen3.8-Flash-Next](../../models/qwen4_exp.md#rl-weight-sync)), and DSA's on GLM-5 Next. The mask costs 2 bytes per token per MoE layer per top-k slot. `routing/replay_flip_rate` is the fraction of (token, layer) pairs where the live top-k would have flipped a selection.

In both modes, the host holds only each row's covered positions, ragged, for the whole train round. `recompute` copies each row's captured tokens off the device when the no-grad pass ends. Every gradient micro-batch pads only the rows it forwards, on the device, and frees them with its forward. The batch carries row ids instead of a dense mask, and the ids follow the rows through TRL's shuffle and the length-ordered deal, so no tensor of the whole round's width ever exists on the host or the device. Under `rollout`, the no-grad pass scores `per_device_train_batch_size` rows per call (one call per bin under packed micro-batches) and pads only those.

To run R3, set `routing_replay: rollout` and serve with `VLLM_ENABLE_R3=1` or `SGLANG_ENABLE_R3=1` ([R3 flags](../../infrastructure/rollout-servers.md)). [Coverage](../../infrastructure/rollout-servers.md#coverage) lists the families whose capture and replay pass on each engine. Only the gpt-oss `-ep1` recipes ship it, and no long run has compared it with `none`.

The gradient forward replays only the positions it attends, and the flip rate counts only those, in both modes and on every loss path. Padding is routed naturally, and so is the completion of a row that was dropped from the loss (a degenerate group, an invalid episode, a masked truncation). That completion goes through the forward as attention padding, in a context different from the one its mask was recorded in.

Under `rollout`, the step fails on every rank if a trainable batch has no mask, or if some rank has no routed row matching an engine coverage convention. `routing/rollout_unresolved_frac` is a world share, so a rank can fail the step even when the last logged share was below 1.

### Trainer and engine noise

The trainer and engine disagree on identical weights, because bf16 round-off flips near-tie MoE top-k selections and each flip compounds through the later layers. The gap comes from numerics, not a sync error. An unchanged push leaves the served log-probs bit-identical ([Coverage](../../infrastructure/rollout-servers.md#coverage)). On Qwen4-35B-A3B's release past its 2,048-key sparse-attention budget, this holds on `halo:vllm-0.32.0` because its build sorts that selection. `halo:sglang-0.5.22` does not sort it, so two identical requests differ there, and an unchanged push stays within twice that repeat noise ([Qwen4](../../models/qwen4_exp.md#environment-grpo-on-sglang)).

Forcing the routing closes most of this floor on gpt-oss, Laguna and LFM-2, but not on GLM-4.7 or Gemma 4. Measured with no engine, on CPU kernels and fixed text, forcing the top-k takes Laguna-XS from 0.679 nats to 0.058 and LFM-2 from 0.375 to 0.050. It takes GLM-4.7, whose logits reach 140, only from 0.095 to 0.072, and Gemma 4 from 0.683 to 0.623. Most of the gap on those two is not routing. On Qwen4-35B-A3B's served release, forcing the server's own routes closes 76 to 89% of the trainer-versus-server gap on rows up to 1,024 tokens ([Qwen4](../../models/qwen4_exp.md#environment-grpo-on-vllm)).

![bf16's mean absolute gap to an fp32 forward with natural routing and with fp32's top-k forced: gpt-oss-20b 0.400 to 0.079, Laguna-XS 0.679 to 0.058 and LFM-2 0.375 to 0.050, where forcing closes most of it, and GLM-4.7 0.095 to 0.072 and Gemma 4 0.683 to 0.623, where most of it is not routing](../../assets/benchmarks/routing_forced_gap.png)

On gpt-oss-20b, over six untemplated rows of 32 to 1,024 tokens (2,010 positions, mean log-prob −7.5), stock transformers' bf16 forward is 0.400 nats (mean absolute) off its fp32 forward, and 0.079 with the fp32 forward's top-k forced. 11.8% of its token-layer selections differ, rising from 2.7% at the first layer to 23.5% at the last. On the same rows, the served model is 0.319 off and Halo's FA4 forward is 0.392 off.

The gap is much smaller on sampled tokens. The table shows the mean absolute log-ratio over the tokens the IS correction scores, at step 1 before any update. The task is one short tool-call task on two ranks at `ep1` with 8 rows per rank, one run per arm, and each arm samples its own rollouts. The vLLM rows use `rollout_top_p: 1.0` and `rollout_max_tokens: 128`, while the SGLang row uses `rollout_top_p: 0.95`, which SGLang's reported log-probs do not see ([SGLang](../../infrastructure/rollout-servers.md#sglang)).

| Engine, checkpoint | `none` | R2 | R3 | R3 `replay_flip_rate` | Tokens scored per arm |
|---|:--:|:--:|:--:|:--:|:--:|
| vLLM, gpt-oss-20b | 0.0300 | 0.0288 | 0.0158 | 0.027 | 1,190–1,280 |
| vLLM, Qwen3.6-35B-A3B | 0.0279 | 0.0304 | 0.0111 | 0.148 | 2,801–2,998 |
| vLLM, GLM-4.7-Flash | 0.0375 | 0.0388 | 0.0318 | 0.036 | 1,318–1,412 |
| SGLang, gpt-oss-20b | 0.0289 | 0.0299 | 0.0147 | 0.027 | 1,134–1,246 |

![Mean absolute log-ratio over scored tokens under no replay, R2 and R3 on four engine and checkpoint rows. R2 sits level with none on each. R3 sits 1.9× below none on vLLM gpt-oss-20b, 2.5× on Qwen3.6-35B-A3B, 1.2× on GLM-4.7-Flash and 2.0× on SGLang gpt-oss-20b. One short task at step 1, not a training result](../../assets/benchmarks/routing_replay_gap.png)

- On vLLM, R3 is about 1.9× below `none` on gpt-oss-20b, 2.5× on Qwen3.6-35B and 1.2× on GLM-4.7, where most of the gap is not routing. Its p99 falls from 0.2918 to 0.1639, 0.3485 to 0.1532 and 0.5898 to 0.5383.
- R2 does not separate from `none`, which is expected, as both of its passes are the trainer's. It is 4% under `none` on vLLM's gpt-oss-20b row and above it on the others.
- Qwen3.6-35B's tokens are mostly reasoning: 87.5% of its rollouts hit `rollout_max_tokens`.
- `routing/replay_flip_rate` counts flips per token and layer with upstream layers already forced, so it understates free-running disagreement.
- `sampling/logratio_mean`, the signed mean, stays within 0.003 of zero on vLLM's gpt-oss-20b and Qwen3.6-35B rows in every arm.
- vLLM reports log-probs after the top-p cut, so a vLLM row below `rollout_top_p: 1.0` is not comparable to these, as it carries that renormalization, which no replay touches.
- No other family has a usable number, because the LFM-2 and Laguna rows scored too few tokens to quote.

This is one short task at step 1, not a training result. Neither mode makes training exactly on-policy, and no row compares the modes over a long run. R3 remains experimental.

## Batch construction

TRL's `RepeatSampler` yields each prompt `num_generations` times in a row, rank-locally, and the trainer rolls out one trajectory per row. Advantages are normalized within each group, so `per_device_train_batch_size × steps_per_generation` must be divisible by `num_generations`, which is stricter than TRL's global rule.

![Batch construction: each rank's round is 3 prompts × 8 rows, six ranks make a 144-row step](../../assets/diagrams/batch_prompt_expansion.png)

A rollout with no learning signal (an episode that raised, was cancelled by `episode_timeout`, or was invalid) enters as a zero-masked row outside its group's baseline (`sampling/invalid_episode_frac`). A step with no surviving episodes warns once, and a second one in a row [halts the run](monitoring.md#halts).

Rows carry two masks, and the loss and the DAPO normalizer use their intersection. `completion_mask` covers every real completion token, including tool results and generation-prompt headers, while `tool_mask` covers only the assistant spans. The batch is never packed into shared rows unless `packed_microbatch_tokens` is set ([Packed micro-batches](performance.md#packed-micro-batches)). When only the order changes, a round's rows are dealt to its micro-batches by length, not shuffled ([Length-ordered micro-batches](performance.md#length-ordered-micro-batches)).

`per_device_train_batch_size` counts rows (completions). Unique prompts per step are the rollout total ÷ `num_generations` ([online-GRPO count](../grpo/online.md#data-flow-and-batch-construction)).

| Knob | Sets | Sizing rule |
|---|---|---|
| `num_generations` | GRPO group size | 8 in most recipes, 12 in curriculum stages 2–3, 16 in the notes recipes' first stage (`*-notes-*codeforces.yaml`), 4 in the template and the Qwen3.6, Qwen4, Inkling 2 and Muse Glimmer exam-QA recipes. Trades unique prompts for samples each. |
| `max_concurrent_rollouts` | Per-rank cap on one round's rollouts in flight | Defaults to the larger of a train and an eval round's rows, one wave; above the round's count it never binds. |
| `rollout_actor_budget` | Ray actor budget per node (cluster-wide with `ray_address`), split over the rollout ranks | The environment's blocking per-episode cost ([Pool sizing](../../infrastructure/ray.md#pool-sizing)). |

## Learning rate

Learning rates are near the SFT floor: `2e-7` for the code-contests full fine-tunes, `3e-6` for their LoRA counterparts, `1e-6` for the lighter single-answer full fine-tunes, `2e-5` for the Inkling 2 exam-QA LoRA runs, `1e-5` for Qwen4's, and `5e-6` for the template. The code-contests recipes cap their cosine schedule at `max_steps: 300`, which is the useful length of the run. Curriculum stage 1, the notes recipes' first stage, the single-answer tasks and the template run it over `num_train_epochs`. Stages 2 and 3, with or without notes, use `constant_with_warmup`, and the Qwen4 exam-QA recipes use a `constant` rate for `max_steps: 200` ([SFT](../sft.md#learning-rate-and-global-batch-size)).
