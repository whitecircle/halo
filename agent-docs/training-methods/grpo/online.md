# Online GRPO (RLVR)

RLVR (Reinforcement Learning with Verifiable Rewards) is on-policy GRPO scored by the config's [reward terms](rewards/README.md), `\boxed{}` exact match by default. It uses `DistributedOnlineGRPOTrainer` and `scripts/training/grpo/online.py`. A separate vLLM server generates and receives weights over NCCL, and the trainer scores rewards.

Online GRPO is supported under FSDP2 data parallelism (HSDP across NVLink domains), EP, TP, EP+TP, EP+ETP and pure ETP (`ep_size=1`). It refuses CP and PP before the model loads. See [Rollout Servers](../../infrastructure/rollout-servers.md#which-families-each-engine-serves) for the supported families.

![Online GRPO cycle: vLLM generates a group per prompt, the reward terms score it, advantages are group-normalized, the loss steps, and weights sync back over NCCL](../../assets/diagrams/online_grpo_pipeline.png)

## Dataset

The dataset has two columns: `prompt`, which is either a string or a list of `{"role", "content"}` messages, and
`answer`, the ground truth.

```jsonl
{"prompt": "What is 2 + 3? Put your answer in \\boxed{}.", "answer": "5"}
{"prompt": [{"role": "user", "content": "What is 2 + 3?"}], "answer": "5"}
```

- `prompt_field` must name a real column, and so must `answer_field` if anything reads the answer (an `accuracy` term, a judge with `include_reference` or an SDPG hint). A typo raises at load.
- A row with a null or empty prompt is dropped at load.
- Prompt messages may have different keys, such as a `thinking` key on some assistant turns only. The judges handle this by reading each message with only its own keys ([Dataset Formats → Dataset maps](../../data/dataset-formats.md#dataset-maps)).
- `system_prompt` is prepended unless the row already opens with a system turn.
- A rendered prompt over `max_prompt_length` is dropped, never truncated.

The recipes pull `openai/gsm8k`, `trl-lib/DeepMath-103K` and `open-r1/DAPO-Math-17k-Processed`.

## Rewards

Each `rewards:` [term](rewards/README.md) becomes a TRL reward function named after it, weighted through `GRPOConfig.reward_weights` and logged as `rewards/<name>/mean`. The default is a single `accuracy` term. The list is YAML-only and cannot be set from the CLI.

| `source` | Scores `1.0` when | Options |
|---|---|---|
| `accuracy` | the last `\boxed{...}` equals `answer` | none |
| `format` | the completion matches `pattern` | `pattern`, default `<think>.*?</think>\s*<answer>.*?</answer>` under `re.DOTALL` |

Accuracy is strict: only the text after a GSM8K `####` is kept from the answer, `,` and `$` are dropped from both sides, braces are matched by depth, and an empty extraction never scores. The environments' grader is looser ([QA benchmarks](../async-grpo/environments/tasks/qa-benchmarks.md#reward)).

A judge reads the `answer` column as its reference. A veto judge (one that lists `checks`) is refused at config time, so list `requirements` instead.

A `whitecircle` term checks each completion against your White Circle policies ([White Circle](rewards/whitecircle.md)), launched in one line:

```bash
WHITECIRCLE_API_KEY=wc-... halo launch grpo/online examples/grpo/online/whitecircle/qwen3-4b-gsm8k-whitecircle.yaml
```

A `judge`, `reward_model` or `whitecircle` term reads the row's `conversation` and `answer` columns, so keep `remove_unused_columns: false`, TRL's GRPO default. At `true` TRL forwards neither column and the term raises at its first scoring call.

## Configuration

The fields come from [`OnlineGRPOScriptArguments`](../../reference/configuration-reference.md#onlinegrposcriptarguments), TRL's `GRPOConfig`, `ModelArguments` and `ParallelismArguments`.

```yaml
model_name_or_path: Qwen/Qwen3-4B-Instruct-2507
dataset: trl-lib/DeepMath-103K
answer_field: solution

beta: 0.0                     # no KL anchor, no reference model
num_generations: 8            # the GRPO group size
max_prompt_length: 1024       # dataset filter
max_completion_length: 2048   # generation budget; required

use_vllm: true                # server mode is mandatory
vllm_mode: server

learning_rate: 1.0e-06
```

- `max_completion_length` must be a positive int, and `null` raises. If you omit it, TRL's default applies, so set it. When both length knobs are bounded, their sum becomes `model_max_length`.
- The recipes in `examples/grpo/online/` use `loss_type: grpo`, `epsilon` `0.15`–`0.2`, `num_generations` 4 or 8 and `max_completion_length` 128–4096. They use `beta: 0`, except the two White Circle code recipes, which use `0.04`. Any field a config does not set uses TRL's default ([GRPOConfig](../../reference/configuration-reference.md#grpoconfig-for-distributedonlinegrpotrainer-distributedasyncenvironmentalgrpotrainer-trl-docs)).
- `reasoning_effort` is applied at dataset-map time and requires a template that reads it. Use `reasoning_effort_field` to set each prompt's level from its row instead. Setting both raises.
- The full fine-tuning recipes use a learning rate of `1e-6` to `5e-6`. LoRA takes a higher one, for example `1e-5` in Qwen4's recipe ([sizing](../sft.md#learning-rate-and-global-batch-size)).

### Optional objective changes

All of these are off by default.

| Knob | Effect | Requires |
|---|---|---|
| `scale_rewards_std_floor` | A floor on the std divisor | Not `scale_rewards: none` |
| `drop_degenerate_groups` | Masks all-equal-reward groups out of the loss and normalizer | — |
| `balance_token_mass` | Cancels each generation round's net token-weighted push ([Token-mass balance](../async-grpo/objective.md#token-mass-balance)) | `loss_type` `cispo`, `dapo` or `dr_grpo`; `top_entropy_quantile: 1.0`; no `off_policy_mask_threshold` |
| `use_rlrr` | Intra-group ranking advantages ([arXiv:2601.23058](https://arxiv.org/abs/2601.23058)) | Neither the std floor nor the drop |
| `use_maxrl` | MaxRL advantages, divided by the group's mean reward ([MaxRL](../async-grpo/objective.md#advantages)) | `scale_rewards: none`, non-negative rewards; neither the std floor nor RLRR |
| `use_sdpg` | [Online SDPG](../distillation/online-sdpg.md) | — |

The std floor, the drop, RLRR and MaxRL also require `multi_objective_aggregation: sum_then_normalize`.

The `rlrr_*` tunables are always range-validated, and a non-default value is refused with `use_rlrr` off. `examples/grpo/online/qwen3/online-grpo-qwen3-8b-rlrr-math.yaml` runs RLRR at these defaults:

```yaml
rlrr_mode: hrr                   # or prr
rlrr_tau: 0.1
rlrr_lambda: 2048.0
rlrr_xi_pos: 1.0e-3              # clip band; xi_neg > xi_pos is refused
rlrr_xi_neg: -1.0e-3
rlrr_std_normalize: false
rlrr_length_rerank: true
rlrr_correctness_clip: true
rlrr_correctness_threshold: 0.5  # the only correctness signal; no gold labels
```

### Importance sampling and the server probe

`vllm_importance_sampling_correction` is on by default in TRL and weights the loss by `exp(logπ_recompute − logπ_sampling)`. The default `sequence_mask` mode masks a sequence whose ratio exceeds `vllm_importance_sampling_clip_max` (`3.0`) or falls below `vllm_importance_sampling_clip_min` (unset); the `*_truncate` modes clamp instead. With aligned accumulation and the correction off, the 5-nat k3 KL tail clamp and `kl_clamp_frac` cannot engage, so `beta > 0` warns.

Online GRPO does not recover from a server restart between syncs, and the push raises on every rank. Async GRPO reconnects and re-sends ([Rollout Servers](../../infrastructure/rollout-servers.md#streaming-and-quiesce)).

Rank 0 waits for the server at startup and raises if it is not up within `vllm_server_timeout`. The probe then refuses a server that is not on Halo's image or, for a MoE, not on `--moe-backend triton` ([Startup preflight](../../infrastructure/rollout-servers.md#startup-preflight)). It also refuses one whose logprobs the correction cannot use:

- raw pre-temperature logprobs at `temperature != 1.0`; serve vLLM with `--logprobs-mode processed_logprobs`;
- logprobs renormalized over a sampling cut (`top_p < 1`, a `top_k` or a `min_p`) while the correction sums the per-token log-ratios over each sequence, which stalls the run silently. Keep all three off. A `sequence_*` mode sums them, and so does `loss_type: vespo` in either token mode TRL lets it run.

Under `loss_type: vespo` with `token_mask`, TRL zeroes each ratio outside the clip bounds, which floors that sum, so one such token silences the whole sequence. `token_truncate` clamps instead.

TRL sends `top_k`, `min_p` and `repetition_penalty` on every request, so the model's `generation_config.json` defaults never apply ([Rollout Servers](../../infrastructure/rollout-servers.md)).

### Forced and refused settings

- **Dropout is off**, EP expert-LoRA dropout included, even at `disable_dropout: false`. A dropout float in the model config only warns.
- **MoE balancing is off:** `aux_loss` is inert under a policy-gradient loss, and both bias-update modes downgrade to `none` ([Callbacks](../callbacks.md#balancingbiascallback)).
- **TRL's `use_liger_kernel` is off:** it routes the log-probs through TRL's chunked LM head, past the family's head transform. Model-level Liger kernels still apply.
- **`text_only_model` is refused**, because the text-only sibling's `model.layers.*` would miss a multimodal server's `model.language_model.layers.*`. The exception is a tower its engine serves only inside the composite (Qwen4's on vLLM), whose push spells each name as the composite does ([Construction gates](../../infrastructure/rollout-servers.md#construction-gates)).
- **The token budget is checked at load** on a group spanning NVLink domains (cross-node EP). Before any weight is read, `reject_unsupported_model` holds `per_device_train_batch_size × (max_prompt_length + max_completion_length)` to the proxy-GIN ceiling ([Dispatch token ceiling](../../infrastructure/deepep.md#dispatch-token-ceiling)).
- **Refused at construction** (online and async GRPO, SDPG included):
  - `use_adaptive_entropy`, because a sharded resume does not restore its coefficient;
  - a non-zero `entropy_coef` with `use_chunked_grpo_logprobs`, because the chunked sweep returns a detached entropy;
  - `use_bias_correction_kl` with `importance_sampling_level: sequence` and `beta != 0`, since TRL weights each token's KL term by its row's sequence ratio rather than the token's own ratio, which means the KL gradient is not the reverse-KL one;
  - an `IterableDataset` on the DP-sharded loader that TP, ETP and pre-sharded datasets use.

## GRPO objective for verifiable rewards

For a shaped reward in `[0, 1]` (a grade plus small shaping terms) over a small group, set these TRL `GRPOConfig` fields, on async GRPO too.

| Knob | Set it to | Why |
|---|---|---|
| `loss_type` | `dapo` (TRL's default) | Length-unbiased: normalizes over the global active-token count, unlike `grpo`'s per-sequence mean |
| `epsilon_high` | `0.28` with `epsilon: 0.2` | DAPO clip-higher: only the upper bound loosens; inert at the defaults, like `epsilon` (below) |
| `scale_rewards` | `batch` for a shaped reward | `group` divides by the group's own spread, inflating shaping noise to full-scale advantages |
| `mask_truncated_completions` | `true` | Drops a completion cut at the budget instead of scoring it. In async GRPO, `truncated` also means a turn overflowed, but its recipes leave this off |

- If you have a single binary reward, keep `scale_rewards: group`. The `1e-4` added to the divisor keeps a uniformly-failed group's advantages at zero, not NaN.
- The clip only does anything when a generation batch spans multiple optimizer steps. At the defaults (`num_iterations: 1` and `steps_per_generation` equal to `gradient_accumulation_steps`), `epsilon` has no effect. `epsilon_high` defaults to `epsilon`.

`beta` is the KL anchor to the base model. The two White Circle code recipes (`examples/grpo/online/whitecircle/qwen3-4b-code-whitecircle.yaml`, `gemma4-26b-a4b-code-whitecircle.yaml`) run `beta: 0.04` as full fine-tunes, so each loads a frozen reference, while the other recipes run `beta: 0`. TRL weights the KL term by the importance-sampling ratio (`use_bias_correction_kl`, on by default), which changes its gradient even on-policy; set `use_bias_correction_kl: false` to use the plain k3 term.

A full fine-tune has no PEFT wrapper, and neither does expert-only LoRA, which builds no `PeftModel`. In both cases `beta != 0` holds a frozen reference:

- The script loads it the way the policy is loaded (`load_reference_model_for_on_policy_grpo`, `halo/model_loading/parallel/frozen_models.py`): in the run dtype, at `model_revision`, with the policy's attention request and `reset_sinks`, the non-persistent buffers repaired and the vocabulary grown with the tokenizer. The trainer then passes this model to TRL in place of the fp32 copy TRL would otherwise build from the hub's default revision.
- It is an unsharded dense replica on every rank. Before it loads, the script sizes it from a config-only meta shell at the run dtype. The shell takes the family patches the load applies, so a table held in host memory (the n-gram table of Qwen3.8-Flash-Next and Qwen4) is not counted.
- Every rank refuses a reference that would take over half the GPU memory free beside the loaded policy. It also refuses one whose copies across the node's ranks would exceed 80% of the available host RAM, because each rank stages its own copy in host memory. The error names the alternatives: `beta: 0`, an attention LoRA target and offline GRPO's precomputed reference.
- The check covers plain FSDP2 as well as EP, ETP and TP, and runs twice: once before the policy loads, against the memory free at that point, and once after, against the memory left by the loaded policy.
- The one-half limit is a heuristic that does not account for optimizer state, gradients or activations, so a run whose reference passes can still run out of memory at the first step. Under EP, ETP and TP, a reference that fits still logs a warning when the trainer is built. A resume loads the reference from `model_name_or_path`, never the checkpoint.
- A trainer constructed with `beta != 0` and no `ref_model` raises. So does one given a `ref_model` that the run never reads, either because `beta: 0` or because the policy is PEFT, in which case the reference is the policy with its adapter disabled. Both raise before the rollout client connects.
- A reference whose sinks differ from the policy's is rejected in every mode, since the KL would be biased on every token. The script's reference takes the policy's `reset_sinks`, so live sinks (`reset_sinks: false`) score on both sides.

## Chat template handling

The trainer's tokenizer renders each prompt, and TRL passes the resulting token ids to vLLM, so a `chat_template:` override needs no server-side setting ([unlike async GRPO](../async-grpo/episodes.md#chat-template)). A `tools_field` column is passed as `tools=`. The leading BOS is stripped only if the tokenizer's post-processor adds its own, so a BOS emitted by the template (Gemma 4) is kept.

## Chunked log-probs

`use_chunked_grpo_logprobs: true` replaces the full `[B, T, vocab]` logits with a vocab-chunked softmax, for large vocabularies with long completions ([Offline GRPO](offline.md#chunked-log-probs), [limits](../async-grpo/performance.md#chunked-log-probs)). Here a multimodal batch falls back to the full path.

## Packed micro-batches

`packed_microbatch_tokens` bins each rank's rows by token budget and runs each bin as a single flattened varlen call, replacing the one-call-per-row path at `per_device_train_batch_size: 1` in TRL's old-policy and reference passes and in the loss forward. It requires `use_chunked_grpo_logprobs: true` and is refused with SDPG. See [Packed micro-batches](../async-grpo/performance.md#packed-micro-batches) for the mechanism, the objective and the other refusals.

## Importance ratio from the loss forward

`loss_forward_importance_weights` drops TRL's no-grad old-policy pass, one forward over the round's rows, and builds the vLLM importance-sampling ratio and the KL tail clamp from the loss forward's detached log-probs. [Weight from the loss forward](../async-grpo/performance.md#weight-from-the-loss-forward) covers the refusals, the mechanism and the metrics.

## Rank balance

`balance_rank_tokens` deals each round's rows across ranks so every rank trains a similar token total; the objective is unchanged. [Rank balance](../async-grpo/performance.md#rank-balance) covers the refusals and the mechanism.

## Server mode only

`DistributedOnlineGRPOTrainer` rejects two generation paths:

- **In-process generation** (`use_vllm: false`, `vllm_mode: colocate`) raises at init, because two NCCL worlds on the same GPUs deadlock ([Rollout Servers](../../infrastructure/rollout-servers.md#vllm)).
- **TRL's tool-calling loop** (`tools`, `environment_factory`) desynchronizes ranks. For tool use, use [Async GRPO with Environments](../async-grpo/README.md).

TRL generates through `TrlVLLMClient` (`halo/trainers/grpo/rollout/trl_vllm_client.py`), which sends one batched `/v1/completions` request per round, bounded by `HALO_VLLM_GENERATION_TIMEOUT_SECONDS`. The completion ids are the server's sampled ids (`return_token_ids`). If a server omits them, the client raises, since it does not re-tokenize the text. TRL's `vllm_structured_outputs_regex` is passed to vLLM as `structured_outputs.regex`. This route is text-only, so a prompt with an image raises.

Before the trainer is built, every rank raises if `max_prompt_length + max_completion_length` exceeds the served `max_model_len`.

> [!WARNING]
> **GPT-OSS: Halo's vLLM image, sinks on**
>
> Serve GPT-OSS from Halo's `halo:vllm-0.32.0` image, keep sinks on (the default), and keep `reset_sinks: false` on the trainer. Stock vLLM produces garbage GPT-OSS output on Blackwell ([GPT-OSS](../../models/gpt-oss.md#serving-for-grpo-vllm)).

### Weight sync

Weights are pushed before the next generation, not at the optimizer step. If you resume a run, the push happens before the first rollout ([mechanics](../../infrastructure/rollout-servers.md#weight-sync)). Right after init, the script refuses a family no engine sync can reach (`reject_unsyncable_config`). At construction, `reject_unsyncable_model` refuses what the sync cannot carry ([construction gates](../../infrastructure/rollout-servers.md#construction-gates)), including a PEFT layer the sync cannot fold or an adapter on a tensor the dense push does not send ([PEFT](../../optimization/peft.md#weight-sync-to-the-rollout-server-in-online-rl)). The first push is checked against the trainer's own log-probs ([first-push parity probe](../../infrastructure/rollout-servers.md#first-push-parity-probe)). `rollout_weight_precision: fp8_block` pushes block-FP8 weights to a server booted from the export tool's checkpoint ([FP8 rollouts](../../infrastructure/rollout-servers.md#fp8-rollouts)).

### Multi-homed nodes (`VLLM_GROUP_HOST`)

Set `VLLM_GROUP_HOST` to the trainer IP a remote server should dial, for a server that cannot dial back to the trainer's address on the route to it (NAT or asymmetric routing). This trainer has no per-server `group_host`, because TRL builds its client without one. See [Group rendezvous](../../infrastructure/rollout-servers.md#group-rendezvous) for the resolution order and the rendezvous.

> [!NOTE]
> **Multi-server sync belongs to Async GRPO with Environments**
>
> The list-of-dicts API for `server_configs` sets `url`, `group_port` and `group_host` for each server via `WeightSyncPool`. It is only available in [Async GRPO with Environments](../async-grpo/setup.md#multiple-servers-and-prefetch), as `AsyncRolloutConfig.rollout_server_configs`. This RLVR trainer only supports a single server.

## Launch

vLLM must use GPUs no trainer rank uses. The compose defaults put vLLM on GPU 7 (`VLLM_CUDA_DEVICES`) and the trainer on 0–6 (`TRAINER_CUDA_DEVICES`).

```bash
# vLLM on GPU 7 (flags: Rollout Servers)
make build-vllm   # or set VLLM_IMAGE to the public image
export HALO_SCRATCH=/path/to/large/volume   # or set it in .env; compose refuses to start without it
VLLM_MODEL=Qwen/Qwen3-30B-A3B docker compose -f docker-compose.vllm.yml up vllm-server

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6 torchrun --nproc_per_node=7 \
    scripts/training/grpo/online.py examples/grpo/online/rlvr-online-grpo-template.yaml \
    --model_name_or_path=Qwen/Qwen3-30B-A3B
```

`halo launch grpo/online <config> --nproc 7` builds the same line (FSDP2 data parallelism), and you still set the device split. Add `--tensor_parallel_size` for dense TP or `--expert_parallel_size` for MoE.

Under EP, `expert_parallel_size` equal to the training-GPU count forms one DeepEP group, as the recipes do. `expert_parallel_size: 2` can also run as several 2-rank groups, and node-local groups repeat across NVLink domains:

- Within one NVLink domain, a group above `expert_parallel_size: 2` narrower than the domain is rejected ([DeepEP](../../infrastructure/deepep.md#reliable-ep-group-shapes)).
- `num_experts` must divide by `ep_size`, so most rosters need a power-of-two split, such as the trainer on GPUs 0–3 with `--expert_parallel_size=4` and the server on `VLLM_CUDA_DEVICES=4,5,6,7`.
- Under EP+TP, `tp_size` must divide the NVLink domain and `ep_size` must be a multiple of `tp_size`.

### LoRA

Set `use_peft: true` and the `lora_*` fields. LoRA works with FSDP2 DP, EP, EP+ETP and pure ETP. Under ETP it supports attention adapters only, because native expert LoRA is refused when `expert_tensor_parallel_size > 1`. Under TP and EP+TP, every adapter is rejected, including native expert adapters.

The weight sync folds each adapter, native expert-LoRA included, into its base weight as it sends it. vLLM loads no adapter, and the trainer's frozen base is never written ([PEFT](../../optimization/peft.md#weight-sync-to-the-rollout-server-in-online-rl)).

## Data flow and batch construction

Each row is expanded into a group of `num_generations` completions. Under TP and ETP, every rank is given the completions of its group leader, and TRL's `rollout_func` is refused there. The collator is TRL's row collator, which left-pads prompts and right-pads completions, and this rules out CP. Rows stay padded, and `packed_microbatch_tokens` packs them into flattened bins in a separate step ([Packed micro-batches](#packed-micro-batches)).

One optimizer step trains `per_device_train_batch_size × gradient_accumulation_steps × data_parallel_size` rollouts. `per_device_train_batch_size` counts completions, not prompts, and with the completion length it sets per-forward memory.

Under TP, ETP or a pre-sharded dataset the dataloader enforces both geometry rules when it is built, and elsewhere TRL's config check applies the first:

- `per_device_train_batch_size × steps_per_generation × data_parallel_size` must be divisible by `num_generations`. If the dataset is pre-sharded, the DP factor is dropped.
- Under TP/ETP the per-rank product must itself divide by `num_generations`.

## vLLM on Blackwell (B200)

- **Server:** set `VLLM_ATTENTION_BACKEND=FLASH_ATTN` only where FlashInfer JIT-fails on compute capability 10.0 ([Rollout Servers](../../infrastructure/rollout-servers.md#throughput)).
- **Trainer:** If you leave `attn_implementation` unset, all three GRPO scripts use the padded scripts' default ([padded workloads](../../optimization/flash-attention.md#model-specific-handling)), and request nothing under `reset_sinks: false` or for offline GRPO under CP. A pinned value wins.

## Testing a setup

Run a 3-step smoke config against a live server first: `examples/grpo/online/qwen3/online-grpo-qwen3-4b-smoke.yaml` (dense) or `.../gptoss/online-grpo-gptoss-20b-ep-smoke.yaml` (EP).

On CPU, run `pytest tests/cpu/grpo -m cpu`. On GPU, `tests/gpu/trainers/grpo/test_online_grpo_vllm_e2e.py` runs the PEFT × parallelism × resume matrix against a live server, one `--mode` per row.

## What to watch

The metric names follow TRL's `GRPOTrainer`. The ones to watch on every run are `rewards/accuracy/mean`, `frac_reward_zero_std`, `sampling/importance_sampling_ratio/mean` (should be close to 1 if the trainer and engine agree), `completions/clipped_ratio`, `entropy`, and `<source>/<name>/scored` for each external term (`judge`, `reward_model`, `whitecircle`). Halo adds:

- `kl_clamp_frac`: share of loss tokens whose reference log-ratio hits the 5-nat clamp, at `beta > 0`.
- `sampling/degenerate_group_frac`: share of completions `drop_degenerate_groups` masked out.
- `sampling/maxrl_zero_mean_group_frac`: under `use_maxrl`, share of groups whose mean reward is not positive, which get advantage 0 and so no gradient.
- `phase_time/<phase>_s` and `phase_time/<phase>_max_s` under `log_phase_times: true`: where each step's wall time goes, rank mean and slowest rank ([Phase times](../async-grpo/monitoring.md#phase-times)).
- `rank_balance/tokens_max_over_mean_before` and `_after` under `balance_rank_tokens`: the busiest rank's attended tokens over the mean, before and after the deal ([Rank balance](../async-grpo/performance.md#rank-balance)).
- `step_tokens_per_second`, `avg_tokens_per_second`, `step_data_wait_seconds` and `avg_data_wait_seconds` under `enable_efficiency_metrics` ([EfficiencyCallback](../callbacks.md#efficiencycallback)). The token rates count attended tokens, prompt plus completion, as TRL counts them while it builds the round. SDPG's teacher forward is not counted.
- The first push logs a parity warning if the served model's log-probs on a fixed row differ from the trainer's by more than the probe's bound ([probe](../../infrastructure/rollout-servers.md#first-push-parity-probe)). `HALO_WEIGHT_SYNC_PARITY_PROBE=raise` stops the run, and `off` skips the probe.
- `rollout/spec_acceptance` and `rollout/spec_draft_tokens` on a vLLM server that drafts: the share of the round's drafted tokens it accepted, and how many it drafted ([`rollout/*`](../async-grpo/monitoring.md#rollout)).
- `advantage/net_token_mass` every round, an early warning of entropy drift, and `advantage/token_mass_scale` under `balance_token_mass`. The sign of `advantage/net_token_mass` tells you the direction of the entropy push only under a token-sum loss such as `dapo`.

`early_stop_entropy_band` and `early_stop_logratio_gap` work as on [Async GRPO](../async-grpo/monitoring.md#early-stop). The gap requires `vllm_importance_sampling_correction` and reads TRL's `sampling/sampling_logp_difference/mean`, which is a mean absolute difference, so a threshold from an Async GRPO run does not carry over. `save_completions` writes `<output_dir>/completions/completions_<step>.parquet`, with the step zero-padded to five digits and an `_eval` suffix for evaluation.

The last round of an eval split is padded with repeats of its first prompts, and TRL counts the padding in generation, loss and metrics, so a split that does not fill whole rounds over-weights those prompts. [Async GRPO with Environments](../async-grpo/README.md) never rolls the padding out, so its rollout metrics and completions count the split's own episodes alone ([Padding and round means](../async-grpo/evaluation.md#padding-and-round-means)).

| Symptom | Cause | Fix |
|---|---|---|
| All rewards zero | The policy emits no `\boxed{}` | Ask for it in `system_prompt`, raise `max_completion_length`, read the parquet |
| IS ratio far from 1 | Trainer and engine disagree (template, sinks, dropout); a small gap on identical weights is [bf16 routing noise](../async-grpo/objective.md#trainer-and-engine-noise) | Match the served model; `reset_sinks: false` for GPT-OSS |
| Hang at sync or generation | Server down or wedged, a GPU shared with a trainer rank, blocked ports | `curl .../health`; check both containers' `CUDA_VISIBLE_DEVICES`; raise `DIST_NCCL_TIMEOUT_MINUTES`; [Rollout Servers](../../infrastructure/rollout-servers.md#troubleshooting) |
| OOM | Full-vocab logits or a long completion | `use_chunked_grpo_logprobs: true`, lower the batch or `max_completion_length`, raise EP size |

## Related pages

[Offline GRPO](offline.md) · [Async GRPO with Environments](../async-grpo/README.md) · [Rollout Servers](../../infrastructure/rollout-servers.md) · [Trainer Architecture](../../reference/trainer-architecture.md)
