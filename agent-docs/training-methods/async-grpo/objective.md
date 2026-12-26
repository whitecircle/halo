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

A tagged turn is still included in the next turn's prompt, unless it shows nothing ([Unproductive turns](episodes.md#unproductive-turns)).

A tagged row requires the sampled ids of its turn. Without them, or if the turn is on the single-row path, the turn trains on nothing. `sampling/untrainable_turns_rowless_frac` is the share of untrainable turns left without a row (missing ids, over `max_train_row_tokens`, a rejected re-render, or the single-row path).

### Single-row fallback

- **Lost completion ids** on any untagged turn collapse the whole trajectory into a single row that is re-tokenized. A single warning is issued, and it gives the remedy. If the environment rewrites earlier turns in its view (`rewrites_history_in_view`), the episode is invalidated instead, because there is no single render that matches what the engine saw.
- **A turn that showed only its carried reasoning** (`carry_reasoning`) was cut off or empty, and had no visible text or tool call. It is in the request for its retry, with its thought, but it is not in any of the later requests. The single row renders what the later requests show, so the episode is invalidated when that retry is trained.
- **Lost prompt ids** alone mean that the prompt is silently re-rendered through the serving template. If the template rejects the prefix, the episode is invalidated (only that row, if the turn is untrainable).
- **A span boundary** that cannot be pinned in the single-row path means the episode is invalidated, so that a guessed span is not trained.

Chat templates are not prefix-monotone: Harmony rewrites the terminator of an archived turn and drops its reasoning, and Qwen3 drops reasoning once a later user message is added. The single-row path therefore finds all the assistant spans in a single render of the turns that the engine's later requests show ([Unproductive turns](episodes.md#unproductive-turns)).

A boundary is either a prefix render that is verified to be an exact prefix, or the length of the block itself, which is measured by rendering the block again with the message duplicated. Each prefix is also tried with `turns_follow` set, since more turns follow it. The trained span starts where the generation prompt from the engine stops matching the render.

Boundaries are not carried over from one turn to the next, since BPE merges the role header with the first token of each turn differently.

`train_on_sampled_tokens: false` forces the single-row path and disables the importance-sampling correction, so batches are trained uncorrected, with a warning. This is refused at construction wherever [forced reasoning closes](#forced-reasoning-closes) require the correction. It is also refused under an environment whose view rewrites earlier turns, at construction and by the script before the model loads.

## Importance sampling correction

The trainer recomputes the log-probs of the sampled tokens and multiplies the per-token loss by `clamp(exp(logπ_recompute − logπ_sampling), max=vllm_importance_sampling_clip_max)` (TRL default `3.0`). This correction is on by default. If the log-probs that [training rows](#training-rows) capture are missing, it is disabled with a warning. `logπ_recompute` comes from a no-grad pass over the round's rows or, under `loss_forward_importance_weights: true`, from the loss forward's own detached log-probs ([Weight from the loss forward](performance.md#weight-from-the-loss-forward)).

- Truncation is done at the token level and only from above, which is TRL's `token_truncate` with no lower clip set. `vllm_importance_sampling_mode` is accepted at TRL's default or `token_truncate`. Any other value, or a set `vllm_importance_sampling_clip_min`, is refused at trainer construction.
- `loss_type: vespo` is refused at trainer construction, in every config. VESPO weights each turn row by the sum of the per-token log ratios, so a single token with ratio 0 (a [mask stage](#trust-region-masks) or a [forced reasoning close](#forced-reasoning-closes)) takes the weight of the whole row to about 1e-15 with no error. Use a per-token loss: `dapo`, `dr_grpo`, `cispo` or `grpo`.
- With the geometric band or the negative-advantage drift mask (`isr_opsm_delta`; both in [Trust region masks](#trust-region-masks)), set `rollout_top_p: 1.0` (default `0.95`) and leave `rollout_top_k` and `rollout_min_p` off, since a cut moves every uncertain position and the band reads that as drift. A server that renormalizes log-probs over the cut raises at startup. Keep `rollout_repetition_penalty` at `1.0` there too. The engines' sampling log-probs include the penalty, but the trainer's do not, so every penalized position reads as drift, and the startup preflight refuses it.

Watch `sampling/logratio_mean` first. It is the unclamped mean log-ratio in nats, near 0 when healthy. A growing negative drift means either:

- **Broken weight sync** ([Weight synchronization](setup.md#weight-synchronization)).
- **Drift in a run with no KL term.** The gap then widens ahead of a climbing `entropy` while `advantage/net_token_mass` stays negative ([early stop](monitoring.md#early-stop)). [`balance_token_mass`](#token-mass-balance) cancels the net push, which has a small measured effect on entropy.

### Forced reasoning closes

A reasoning close that the engine forced at a turn's reasoning cap ([Reasoning cap](reasoning.md#reasoning-cap)) gets a ratio of 0 and is kept in the DAPO normalizer. Since it is not a close that the policy chose, training on it would shift the model's own probability of ending its reasoning.

- **Detection.** A forced close is a run of `rollout_reasoning_end_token` ids where each one has sampling log-prob exactly 0. It is one token for Qwen3.x `</think>`, Gemma 4 `<channel|>` and Inkling 2 `<|end_message|>`, and six for gpt-oss's `<|end|><|start|>assistant<|channel|>final<|message|>`. The metric `sampling/forced_close_frac` is the fraction of the tokens with sampling log-probs that are part of a forced close.
- **Required correction.** If the vLLM reasoning cap of a training run can bind (`rollout_max_thinking_tokens`, or `rollout_max_tokens` less `rollout_max_answer_tokens`) and the tokenizer resolves the marker, the run is refused at construction without the correction.
- **Unresolved marker.** If a cap can bind and the tokenizer does not write the marker (`</think>` on Gemma 4, gpt-oss or Inkling 2), the marker is refused at construction, because the forced closes could not be excluded from the loss. A training run with no cap never reads it.

## Trust region masks

The `isr_*` stages all mask tokens but do not reweight them. Masking a token removes its policy-gradient term but keeps its KL anchor. They are all off by default and raise without the IS correction. They can be combined and each one pools the turn rows of a trajectory.

| Knobs | Stage | Metric |
|---|---|---|
| `isr_geo_band_min` / `isr_geo_band_max` | Mask a trajectory whose `exp(mean log-ratio)` leaves it. | `sampling/is_geo_band_masked_frac` |
| `isr_veto_min` | Mask a trajectory if any corrected token's raw ratio drops below it. | `sampling/is_veto_masked_frac` |
| `isr_opsm_delta` | Mask negative-advantage trajectories drifting past N nats. | `sampling/is_opsm_masked_frac` |

The geometric band needs both bounds and the constraint `0 < min < 1 < max`. It is NeMo-RL's seq-mask-tis and slime's MIS. A starting point is `[0.99, 1.01]`.

The veto follows verl and slime, where it is about `1e-4`. The negative-advantage mask is DeepSeek-V3.2's off-policy sequence masking. The code-contests recipes use the geometric band with `[0.95, 1.05]`, `isr_veto_min: 1.0e-4` and `isr_opsm_delta: 0.05`.

**Size the geometric band above the numerical floor.** The trainer and engine run different bf16 stacks ([Trainer and engine noise](#trainer-and-engine-noise)), so at identical weights the mean log-ratio is not zero. Before setting a band, check `sampling/logratio_mean` on your serving shape, because a band inside that floor masks every step. If you still see masking at low entropy, the trainer and engine do not agree. Fix the disagreement instead of widening the band.

TRL's `off_policy_mask_threshold` is refused, because this trainer never emits the batch key it reads.

### Breaker

The `skip_update_masked_frac` breaker is off by default and requires at least one stage. It takes a value in `(0, 1]` and trips when either `sampling/is_masked_traj_frac` or `sampling/is_masked_token_frac` exceeds that value. When the breaker trips, the advantages for that round are all set to zero and its gradients are dropped (`sampling/update_skipped`).

If the masked fraction is high, the rows that are kept are a selection-biased sample. They are the rows where the drifted policy still agrees with the rollout, so training on them amplifies the drift. Skipping the update leaves the policy unchanged until the next weight sync, which re-anchors the rollouts. A reasonable range is `0.3` to `0.5`.

### Engine reference

`isr_engine_reference: true`, which the recipes leave off, removes the floor between the trainer and the engine from the stages. In each training round, the engine re-scores all the train rows that have sampling log-probs, using the weights it last received. The stages then use the log-ratio from this re-score.

The engine's own decode-vs-prefill gap is still present in that log-ratio, so the band still needs some room. Check `sampling/engine_logratio_mean` on your serving shape. `sampling/numerics_logratio_mean` logs the difference that is left out, the gap between the trainer and the engine, and `sampling/engine_rescore_coverage` logs the fraction of corrected tokens that were re-scored.

The re-score requires `rollout_temperature` and `rollout_top_p` to be `1.0`, and `rollout_top_k`, `rollout_min_p` and `rollout_repetition_penalty` to be off. It costs one prefill per row, so a vLLM server needs memory headroom ([Throughput](../../infrastructure/rollout-servers.md#throughput)). `isr_engine_rescore_per_server` (default 128) sets the maximum number of prefills in flight on each server across all ranks. A row that misses the deadline for its re-score uses the trainer's log-ratio, and is counted in `sampling/engine_rescore_miss_frac`.

At startup, a probe compares the prompt log-probs of a server between an eager prefill and CUDA-graph prefills of its prefixes. It refuses a server where they differ at the positions where the model gives a log-prob above −1.0 (bf16 noise alone reaches several nats at positions where the model gives low log-probs). vLLM's V1 runner fails this check under MTP speculative decoding, but the Model Runner V2 in the image passes ([vLLM server patches](../../infrastructure/rollout-servers.md#vllm-server-patches)).

## Score centering

Suppose the sampler differs from the trainer, as with low-precision rollouts or a stale policy. The scores of the sampled tokens then sum to `q − p` in logit space, even on a constant reward, so the plain gradient drifts and the policy moves even when there is nothing to learn.

For each token, score centering ([arXiv:2609.20807](https://arxiv.org/abs/2609.20807), App. A) subtracts the importance-weighted score-function mean of the sampler's top-`K` candidates. The mass outside those candidates is modeled as the trainer's own tail, rescaled to the sampler's.

If `K` is the vocabulary size, the expected update on a constant reward is exactly zero under the conditions below. With a truncated head, the drift is canceled where the candidates contain nearly all of the sampler's mass on the tokens where sampler and trainer disagree. Under `tis` with clip `c`, `α = min(1, ρ·c)`. Once the sampler's mass outside the candidates reaches `1/c` of the trainer's, `α` stays at 1 and the tail no longer cancels. The expected update on that token is then plain TIS's, except for what the candidates cover, so a truncated head may remove little of the drift.

Set `score_centering_top_k` to enable it ([fields](../../reference/configuration-reference.md#asyncrolloutconfig)) and increase it until `score_centering/sampler_head_mass_mean` is close to 1 while `tail_ratio_mean` stays below `1/c`. The candidates come from an SGLang rollout server ([Candidate log-probs](../../infrastructure/rollout-servers.md#candidate-log-probs)).

- **Estimator.** The term for a token is `w_y·logπ(y) − Σ_{v∈H} c_v·logπ(v)`, where `p` is the probabilities from the trainer, `q` is the probabilities from the sampler, `H` is the set of candidates and `f` is the weight. Here, `w_y = f(p_y/q_y)` and `c_v = q_v·f(p_v/q_v) − α·p_v`, where `α = ρ·f(1/ρ)` and `ρ` is the ratio of the sampler's mass outside `H` to the trainer's. All the weights are detached. The sampled token does not need to be in the candidate set.
- **What the zero needs.** The zero only holds if all the loss tokens use the same normalizer, the normalizer does not depend on the sampled tokens, and no keep rule looks at the sampled tokens. `dr_grpo` and `luspo` have constant divisors. The divisor of `dapo`, `cispo` and `bnpo` is a count of tokens in the round or micro-batch. This number changes when the sampled lengths change, so their zero only holds as far as that number stays the same. `grpo` and `sapo` weight each token by `1/|o|` of its row, and this depends on where the sampled turn stopped. A [mask stage](#trust-region-masks) that fires, `mask_truncated_completions` and the [untrainable-turn](#untrainable-turns) rule all decide whether to keep a row based on what was sampled. All of these leave an expected update that centering does not cancel. A mask that only looks at token positions keeps the zero.
- **Weight `f`.** `score_centering_weights` is `none` (1), `tis` (truncated at `vllm_importance_sampling_clip_max`) or `mis` (the ratio inside `[score_centering_mis_low, score_centering_mis_high]`, else 0). It replaces the token ratio of the [correction](#importance-sampling-correction). Leave `vllm_importance_sampling_correction` on only to feed the [mask stages](#trust-region-masks). Those stages give a 0/1 verdict, which drops the whole term of a masked token, the centering included, and counts in the [breaker](#breaker). `sampling/is_ratio_mean` and `is_ratio_max` read this verdict (1 on kept tokens).
- **Where it runs.** The loss forward scores the candidates, along with the sampled token, in one chunked head sweep, and returns a surrogate log-prob that has the policy's value and the gradient of the term above. TRL's coefficient, masks, normalizers and the packed loss scale therefore all apply unchanged. A token the sampler emitted with probability 1 trains on its plain score. The head costs `1 + K` log-probs per position, and the batch carries 8 B per candidate per token.
- **Metrics.** These are taken over the centered loss tokens of all ranks, once per generation round: `score_centering/active_frac`, `score_centering/head_mass_mean` (trainer) and `sampler_head_mass_mean`, `tail_ratio_mean` (`ρ`), `weight_mean`, `weight_zero_frac` (tokens `mis` zeroed) and `correction_mean`.
- **Refusals.** Score centering is refused with `rollout_backend: vllm`, `train_on_sampled_tokens: false`, a filtered sampler (`rollout_top_p < 1`, `rollout_top_k`, `rollout_min_p`, a `rollout_repetition_penalty` other than 1), `use_chunked_grpo_logprobs: false`, `loss_forward_importance_weights`, `balance_token_mass` and `isr_engine_reference`. The script refuses these before its server preflights, and construction refuses them as well. Construction also refuses `beta != 0`, an `importance_sampling_level` other than `token`, and `num_iterations > 1` or accumulation that straddles a generation round, where TRL's PPO clip would replace the gradient. Online GRPO only rolls out through vLLM and offline GRPO has no sampler, so there is no knob for either.
- **Advantage scale.** Group-std scaling is fine here, because the cancellation holds for any per-group detached scale. The paper's setting is `scale_rewards: none`. [MaxRL](#advantages) is fine for the same reason: it changes only the detached per-trajectory advantage that multiplies each token's centered term.

## Advantages

The advantage of a trajectory is its total reward minus the mean over the valid members of its group.
`scale_rewards` chooses the divisor:

| Value | Effect |
|---|---|
| `batch` | Global batch std (the recipes' choice): degenerate groups stay near zero. |
| `none` | Unscaled (Dr.GRPO): gradient magnitude tracks the raw reward spread. |
| `group` | Per-group std (TRL's default): a near-zero std on a sparse reward amplifies noise. |

You can set `scale_rewards_std_floor`, but keep it below the std of a healthy batch. By default this is `0`, but it is `0.2` in the code-contests recipes.

This scales the advantages by dividing by `max(std, floor)`. Otherwise, a degenerate batch could inflate its own noise into full-scale advantages.

A floor above `0` is not compatible with `scale_rewards: none`, and is refused.

You can also set `use_maxrl`, which is off by default, to switch to the MaxRL estimator ([arXiv:2602.02710](https://arxiv.org/abs/2602.02710)). It divides by the valid mean of the group instead of the std, giving `A = (r − r̂) / r̂`. If the mean `r̂` of the group is 0, then `A = 0`.

For a pass/fail reward, the gradient of this estimator is an unbiased estimate of the truncated maximum-likelihood objective `−Σ_{k<N} (1−p)^k / k`, for a group size `N` and a per-prompt success rate `p`. This up-weights hard prompts: a success that is the only one in 16 gets an advantage of 15 instead of 0.94 with mean-centering.

MaxRL requires non-negative rewards, and this is checked every step, on every rank together. It is refused with `scale_rewards` other than `none`, a std floor, RLRR, and here the [reasoning price or floor](reasoning.md#reasoning-length-reward), which subtract from the reward.

It composes with `drop_degenerate_groups` and the token-mass balance. `sampling/maxrl_zero_mean_group_frac` is the fraction of groups whose valid members have a mean reward of 0, and they get no gradient. With a pass/fail reward, these are the groups with no success. Online GRPO takes the same knob.

A non-finite reward or advantage fails the step on every rank.

`drop_degenerate_groups` is on by default here and off for online GRPO. It drops a group where all members have the same settled environment reward, since such a group would only inflate the DAPO normalizer (`sampling/degenerate_group_frac`). DAPO's dynamic sampling also resamples replacements for the dropped groups, but this knob does not. The trainer's [reasoning floor and price](reasoning.md#reasoning-length-reward) are not included in the comparison, so reasoning length alone never breaks a tie.

`mask_truncated_completions` is enforced here, not in TRL's generation path. The recipes leave it off.

### Token-mass balance

`balance_token_mass`, off by default and on in the code-contests recipes, cancels the net push that each generation round puts on the sampled tokens.

A group's advantages sum to zero, but weighted by tokens they do not. The sampled tokens are pushed down each round where failures run longer than solves, and pushed up where solves run longer. The entropy effect of this net push is small in measured runs (Qwen3.5-2B GRPO on GPU and a CPU model), and balancing it did not beat a matched smaller learning rate.

- The token-mass balance sums the positive mass `P` and the negative mass `N` over the trainable rows, and the negative mass `U` over the [untrainable-turn](#untrainable-turns) rows, across all ranks. Mass is advantage × IS-weighted trained tokens. The balance scales down the heavier side, either `P` or `N + U`, by their ratio. It never scales up, and it preserves the sign of each row and the ordering of rows within each sign, so the whole round nets to zero.
- If cut turns have much of the negative mass, the balance scales down the negative advantage on those turns along with the rest, and the trainable rows on their own still push the sampled tokens up.
- The scale decreases continuously to 0 as the lighter side empties out, so a round with only one sign does not train on those advantages. If there are no untrainable rows, then the heavier sign is scaled to `(1 - |net|) / (1 + |net|)` of its unbalanced strength.

| Metric | Meaning |
|---|---|
| `advantage/net_token_mass` | `(P - N) / (P + N)` before balancing, the trainable rows only; logged with the knob off too. With the knob off and `s` the `negative_only_mass`, the whole round's push is `(1 - s) × net - s`. Under a token-sum loss, a negative push raises entropy, a positive one lowers it |
| `advantage/token_mass_scale` | The applied factor |
| `advantage/negative_only_mass` | The untrainable rows' share of the trained mass |

A non-finite mass raises on every rank, whether or not you turn on the balance. The balance also raises unless `loss_type` is `cispo`, `dapo` or `dr_grpo` (one normalizer for every loss token of a step) and `top_entropy_quantile` is `1.0`.

## Untrainable turns

[Tagged](#tagged-rows) turns (cut, empty, or all calls rejected) train only on a negative advantage (strictly below 0), as per-turn rows of their sampled ids.

- A tagged row with a non-negative advantage has its `tool_mask` cleared before the DAPO normalizer is taken, both in training and in eval, so it is excluded from the loss and from the normalizer.
- A forced reasoning close inside a row that is kept still has ratio 0.
- `sampling/untrainable_rows_frac` and `sampling/untrainable_rows_trained_frac` are the fraction of rows that were tagged and the fraction of those that reached the loss.

## KL and template protection

With `beta > 0`, the loss includes TRL's k3 KL term. By default, `use_bias_correction_kl` is on and multiplies the term by TRL's policy ratio, `exp(logπ − logπ_old)`. At `num_iterations: 1` this ratio is about 1 in value, but not in gradient. Set `use_bias_correction_kl: false` to use the plain term. The correction is refused at `importance_sampling_level: sequence` ([Online GRPO](../grpo/online.md#forced-and-refused-settings)). The importance weight of the engine never enters this term.

An unconditional clamp (`clamp_ref_logps`) limits the log-ratio in the term to 5 nats where the reference favors a token that the policy suppresses. This keeps that side of the term under `e^5 − 6 ≈ 142`. The other side is not clamped and grows linearly with the gap. A persistently non-zero `kl_clamp_frac`, the fraction of real loss tokens that are clamped, means that the policy is far from the reference.

With `top_entropy_quantile < 1.0`, only the highest-entropy tokens are trained. On its own, this excludes the low-entropy tokens that carry structure (role markers, tool delimiters, BOS/EOS) until tool calls stop parsing. `ProtectedTokenEntropyMixin` therefore unions the tokenizer's special and added tokens back into the mask. It raises if the mask's shape does not match the completion ids of the last log-prob forward. The code-contests recipes keep `top_entropy_quantile: 1.0` and use `tool_error_penalty: 0.05` on the reward side.

## Routing replay

With `routing_replay`, the gradient forward uses the same routing that the IS ratios were computed on, because the top-k expert selection is pinned to a recorded mask. The gate weights are still computed from the live router scores, so replay removes only the discontinuous part of the divergence, the routing flips (Qwen's Routing Replay, DeepSeek's Keep Routing).

- `recompute` (R2): The trainer captures the mask in its own no-grad log-prob pass, and replays it in the update. It doesn't change the gap between the trainer and the engine, because both passes are the trainer's own. It requires a config that runs that pass: the IS correction, a nonzero `beta`, `num_iterations > 1`, or misaligned gradient accumulation. `loss_forward_importance_weights` is refused with it, because with one forward there is no pass to pin the update to.
- `rollout` (R3, experimental): The engine's own selection is replayed in the update (and in the no-grad pass, where it runs), so this mode can narrow the gap between the trainer and the engine. It requires `train_on_sampled_tokens` and a capture-capable server. Positions that the engine did not cover (prefix-cache hits) keep natural routing, so you should check the capture coverage on your serving shape before a long run.

Both modes only work with MoE EP layers. Gemma 4, Inkling-2-Mini and Zaya are rejected at construction.

Only the MoE selection is pinned. A sparse-attention key selection, QSA's on Qwen3.8-Flash-Next and Qwen4 ([Qwen3.8-Flash-Next](../../models/qwen4_exp.md#rl-weight-sync)) or DSA's on GLM-5 Next, is recomputed in each trainer forward.

The mask costs 2 bytes per token per MoE layer per top-k slot. `routing/replay_flip_rate` is the fraction of (token, layer) pairs where the live top-k would have flipped a selection.

In both modes, the host only holds the covered positions of each row, ragged, for the whole train round. The batch carries row ids instead of a dense mask, and the ids follow the rows through TRL's shuffle and the length-ordered deal, so no tensor as wide as the whole train round ever exists on the host or the device.

In `recompute` mode, each row's captured tokens are copied off the device when the no-grad pass ends. In either mode, each gradient micro-batch pads only the rows it is about to forward, on the device, and frees them with its forward.

In `rollout` mode, the no-grad pass scores `per_device_train_batch_size` rows per call, with one call per bin under packed micro-batches. Only those rows are padded.

To use R3, set `routing_replay: rollout` and serve with `VLLM_ENABLE_R3=1` or `SGLANG_ENABLE_R3=1` ([R3 flags](../../infrastructure/rollout-servers.md)). [Coverage](../../infrastructure/rollout-servers.md#coverage) lists the model families for which capture and replay pass on each engine.

R3 is only set in the gpt-oss `-ep1` recipes. It has not been compared to `none` on a long run.

In both modes and on every loss path, the gradient forward pass only replays the positions it attends to. The flip rate counts only these positions too.

Padding is routed naturally. The completion of a row that was dropped from the loss (because it is a degenerate group, an invalid episode or a masked truncation) is also routed naturally. It is passed to the forward as attention padding, but in a different context than the one its mask was recorded in.

Under `rollout`, if a trainable batch has no mask, or if some rank has no routed row that matches an engine coverage convention, the step fails on every rank. `routing/rollout_unresolved_frac` is a world share, so a rank can fail the step even if the last logged share was below 1.

### Trainer and engine noise

The gap between the trainer and the engine is numerical, not a sync error. bf16 round-off causes MoE top-k selections to flip for near-tie experts. Each flip compounds through the later layers, so the trainer and the engine don't agree even with identical weights.

An unchanged push does not change the log-probs served: they stay bit-identical ([Coverage](../../infrastructure/rollout-servers.md#coverage)). On Qwen4-35B-A3B's release past its 2,048-key sparse-attention budget, this is true on `halo:vllm-0.32.0` because its build sorts the selection. It is not true on `halo:sglang-0.5.22`, which does not sort the selection, so the same request, sent twice, yields different results. There, an unchanged push remains within twice this repeat noise ([Qwen4](../../models/qwen4_exp.md#environment-grpo-on-sglang)).

Forcing the routing closes most of this floor on gpt-oss, Laguna and LFM-2, but not on GLM-4.7 and Gemma 4. Measured with no engine, using CPU kernels and fixed text, forcing the top-k expert selection reduces the gap from 0.679 to 0.058 nats on Laguna-XS, and from 0.375 to 0.050 on LFM-2. On GLM-4.7, whose logits reach 140, it only reduces the gap from 0.095 to 0.072, and on Gemma 4 from 0.683 to 0.623. For GLM-4.7 and Gemma 4, most of the gap is not routing. On Qwen4-35B-A3B's served release, forcing the server's own routes closes 76 to 89% of the trainer-versus-server gap on rows up to 1,024 tokens ([Qwen4](../../models/qwen4_exp.md#environment-grpo-on-vllm)).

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

- On vLLM, R3 is about 1.9× lower than `none` on gpt-oss-20b, 2.5× lower on Qwen3.6-35B, and 1.2× lower on GLM-4.7. On GLM-4.7, most of the gap is not from routing. The p99s drop from 0.2918 to 0.1639, from 0.3485 to 0.1532, and from 0.5898 to 0.5383, respectively.
- R2 does not show any separation from `none`, which is as expected given that both of its passes are ones that the trainer runs. It is 4% lower than `none` on vLLM's gpt-oss-20b row and higher on the other rows.
- Most of Qwen3.6-35B's tokens are reasoning tokens: 87.5% of its rollouts hit `rollout_max_tokens`.
- `routing/replay_flip_rate` is the number of flips per token and layer that occur when all upstream layers have already been forced, so it understates the disagreement in free-running mode.
- `sampling/logratio_mean` is the signed mean. On vLLM's gpt-oss-20b and Qwen3.6-35B rows, it is within 0.003 of zero in every arm.
- vLLM reports log-probs after the top-p cut. A vLLM row below `rollout_top_p: 1.0` is not comparable to these results, because it carries that renormalization, which none of the replays touch.
- There are no other families for which a number can be quoted, because the LFM-2 and Laguna rows scored too few tokens.

These numbers are for a single short task at step 1, and are not a training result. Neither mode makes training exactly on-policy. No row compares the two modes over a long training run. R3 is still experimental.

## Batch construction

Each prompt is yielded by TRL's `RepeatSampler` `num_generations` times in a row, rank-locally. The trainer then rolls out one trajectory per row.

Because the advantages are normalized within each group, `per_device_train_batch_size × steps_per_generation` must be divisible by `num_generations`. This is stricter than TRL's global rule.

![Batch construction: each rank's round is 3 prompts × 8 rows, six ranks make a 144-row step](../../assets/diagrams/batch_prompt_expansion.png)

An episode that gave no learning signal (it raised, was canceled by `episode_timeout`, or was invalid) enters the batch as a zero-masked row that is not included in the baseline of its group (`sampling/invalid_episode_frac`). If a step has no surviving episodes, it warns once, and if a second step in a row has none, the run [is halted](monitoring.md#halts).

There are two masks attached to each row, and both the loss and the DAPO normalizer use their intersection. `completion_mask` covers every real completion token, including tool results and generation-prompt headers. `tool_mask` covers only the assistant spans. The batch is never packed into shared rows unless `packed_microbatch_tokens` is set ([Packed micro-batches](performance.md#packed-micro-batches)). When only the order changes, a round's rows are dealt to its micro-batches by length, not shuffled ([Length-ordered micro-batches](performance.md#length-ordered-micro-batches)).

`per_device_train_batch_size` counts rows (completions). Unique prompts per step are the rollout total ÷ `num_generations` ([online-GRPO count](../grpo/online.md#data-flow-and-batch-construction)).

| Knob | Sets | Sizing rule |
|---|---|---|
| `num_generations` | GRPO group size | 8 in most recipes, 12 in curriculum stages 2–3, 16 in the notes recipes' first stage (`*-notes-*codeforces.yaml`), 4 in the template and the Qwen3.6, Qwen4, Inkling 2 and Muse Glimmer exam-QA recipes. Trades unique prompts for samples each. |
| `max_concurrent_rollouts` | Per-rank cap on one round's rollouts in flight | Defaults to the larger of a train and an eval round's rows, one wave; above the round's count it never binds. |
| `rollout_actor_budget` | Ray actor budget per node (cluster-wide with `ray_address`), split over the rollout ranks | The environment's blocking per-episode cost ([Pool sizing](../../infrastructure/ray.md#pool-sizing)). |

## Learning rate

The learning rates in the recipes are close to the SFT floor. The code-contests full fine-tunes use `2e-7`, and their LoRA counterparts use `3e-6`. The lighter single-answer full fine-tunes use `1e-6`, the Inkling 2 exam-QA LoRA runs use `2e-5`, the Qwen4 exam-QA LoRA runs use `1e-5`, and the template uses `5e-6`.

The code-contests recipes cap their cosine schedule at `max_steps: 300`, which is the useful length of the run. Curriculum stage 1, the first stage of the notes recipes, the single-answer tasks and the template run it over `num_train_epochs`. Stages 2 and 3, with or without notes, use `constant_with_warmup`. The Qwen4 exam-QA recipes use a `constant` rate for `max_steps: 200` ([SFT](../sft.md#learning-rate-and-global-batch-size)).
