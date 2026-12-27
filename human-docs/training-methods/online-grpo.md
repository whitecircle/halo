# Online GRPO (RLVR)

Online GRPO is on-policy RL with verifiable rewards. For each prompt, the model generates several completions,
each is scored by a rule, a judge or a reward model, and the spread across the group becomes the advantage. It
suits single-turn tasks where the answer can be checked by a grader, such as math or structured output. If
your task is multi-turn tool use, use [Async GRPO with Environments](async-grpo-environments.md). If your data
is already scored, use [Offline GRPO](offline-grpo.md).

Generation happens in a separate vLLM container. It gets the updated weights over NCCL before the first
generation after each optimizer step. Start the container before the trainer, on GPUs that no trainer rank is
using ([Rollout Servers](../rollout-servers.md)).

## Data

Your dataset has a column with the prompt and a column with the ground truth that the grader checks
against.

```jsonl
{"prompt": "What is 2 + 3? Put your answer in \\boxed{}.", "answer": "5"}
{"prompt": [{"role": "user", "content": "What is 2 + 3?"}], "answer": "5"}
```

Set `prompt_field` and `answer_field` to the actual column names in your dataset, as a typo raises
an error when the dataset is loaded.

Prompts that are longer than `max_prompt_length` are dropped, not truncated.

## Rewards

The reward is a list of terms. Each term scores a completion in `[0, 1]` and shows up in the logs as
`rewards/<name>/mean`. By default there is a single `accuracy` term, and it scores 1.0 if the last
`\boxed{...}` in the completion equals `answer`. To check the completion against a `pattern`, add a
`format` term ([GRPO Rewards](rewards.md#accuracy-and-format)):

```yaml
rewards:
  - source: accuracy
  - source: format
    weight: 0.5
    pattern: '\\boxed\{.+\}'
```

`judge`, `reward_model` and `whitecircle` terms add a rubric graded by a chat model, a served classifier
or a check against your White Circle policies. See [GRPO Rewards](rewards.md) for how to choose and set
one up, what each sends off your machine, and what an outage does to the run and which metric shows it.

Once the model is served by a vLLM server ([Run](#run)) and your recipe specifies your White Circle
environment, you can train against its policies with one command. The
[White Circle cookbook](../cookbooks/halo-whitecircle-cookbook.md) shows how to create the policies with
`halo run create-whitecircle-policies`.

```bash
WHITECIRCLE_API_KEY=wc-... halo launch grpo/online examples/grpo/online/whitecircle/qwen3-4b-gsm8k-whitecircle.yaml
```

## Run

```bash
# server first, on GPU 7, serving the checkpoint the config trains
make build-vllm   # or set VLLM_IMAGE to the public image
export HALO_SCRATCH=/path/to/large/volume   # or set it in .env; compose refuses to start without it
VLLM_MODEL=Qwen/Qwen3-4B-Instruct-2507 docker compose -f docker-compose.vllm.yml up -d vllm-server

# trainer on GPUs 0-6
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6 halo launch grpo/online \
    examples/grpo/online/rlvr-online-grpo-template.yaml -n 7
```

Wait for the server to respond to `/health` before you launch the trainer. Start with a smoke test,
using `examples/grpo/online/qwen3/online-grpo-qwen3-4b-smoke.yaml`. It runs three steps, syncs the
weights before each step and saves nothing.

If you are training an MoE model, set `expert_parallel_size` to the number of trainer GPUs. It must
divide the number of experts, so split the GPUs in powers of two, such as four and four. MoE models
also need the compose default `--moe-backend triton` on the server
([why](../rollout-servers.md#what-weight-sync-does)).

Set `max_completion_length` (the generation budget) explicitly. Keep `num_generations` at 4 or higher,
so that each group has a signal, and leave the sampling cuts (`top_p`, `top_k`, `min_p`,
`repetition_penalty`) off.

If the model rarely solves a prompt, `use_maxrl: true` gives those rare successes more weight. It divides
each advantage by the mean reward of the group, so in a group with a single success out of 16
completions, that success gets an advantage of 15, instead of the 0.94 you'd get from subtracting the
mean alone. The setting requires `scale_rewards: none` and rewards that are never negative
([Advantages](../../agent-docs/training-methods/async-grpo/objective.md#advantages) ↗).

## What to watch

- `rewards/accuracy/mean` is the number to watch for progress. `frac_reward_zero_std` is the fraction of
  groups that gave no learning signal under `scale_rewards: group`. Under `batch`, it is 1 only when the
  whole step was tied, so set `drop_degenerate_groups: true` and use `sampling/degenerate_group_frac`
  instead.
- `sampling/importance_sampling_ratio/mean` near 1 means the trainer and engine agree on the policy. If
  it drifts away from 1, they disagree about the template, the sinks or dropout.
- Every logged step's rollouts are saved to `<output_dir>/completions/` as parquet. Look at these if
  all your rewards are zero, which usually means the policy never emits `\boxed{}`.

`packed_microbatch_tokens`, `balance_rank_tokens` and `log_phase_times` speed up and time a step
([Packed micro-batches](../../agent-docs/training-methods/async-grpo/performance.md#packed-micro-batches) ↗,
[Rank balance](../../agent-docs/training-methods/async-grpo/performance.md#rank-balance) ↗,
[Phase times](../../agent-docs/training-methods/async-grpo/monitoring.md#phase-times) ↗).

The [Online GRPO reference](../../agent-docs/training-methods/grpo/online.md) ↗ goes through every knob,
the weight-sync refusals, LoRA and batch geometry.
