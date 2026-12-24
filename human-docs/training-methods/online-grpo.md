# Online GRPO (RLVR)

Online GRPO is on-policy RL with verifiable rewards. The model generates several completions per prompt,
a rule (or a judge, or a reward model) scores each one, and the group's spread becomes the advantage.
It covers one prompt, one answer, one turn: math, structured output and anything a grader can check.
Multi-turn tool use belongs on [Async GRPO with Environments](async-grpo-environments.md), and
pre-scored data on [Offline GRPO](offline-grpo.md).

Generation runs on a **separate vLLM container** that receives the updated weights over NCCL before the first
generation after each optimizer step. Start it first, on GPUs no trainer rank uses ([Rollout Servers](../rollout-servers.md)).

## Data

The dataset has two columns: the prompt and the ground truth the grader checks against.

```jsonl
{"prompt": "What is 2 + 3? Put your answer in \\boxed{}.", "answer": "5"}
{"prompt": [{"role": "user", "content": "What is 2 + 3?"}], "answer": "5"}
```

Point `prompt_field` and `answer_field` at the real column names; a typo raises at load. A prompt
longer than `max_prompt_length` is dropped, not truncated.

## Rewards

The reward is a list of terms, each scoring a completion in `[0, 1]` and logged as
`rewards/<name>/mean`. The default is one `accuracy` term: 1.0 when the last `\boxed{...}` equals
`answer`. A `format` term checks the completion against `pattern`
([GRPO Rewards](rewards.md#accuracy-and-format)):

```yaml
rewards:
  - source: accuracy
  - source: format
    weight: 0.5
    pattern: '\\boxed\{.+\}'
```

A `judge`, `reward_model` or `whitecircle` term adds a rubric graded by a chat model, a served classifier
or a check against your White Circle policies. [GRPO Rewards](rewards.md) covers how to choose and set
one up, what each sends off your machine, and what an outage does to the run and which metric shows it.

Once a vLLM server serves the model ([Run](#run)) and the recipe names your White Circle environment, one line
trains against its policies. The [White Circle cookbook](../cookbooks/halo-whitecircle-cookbook.md)
creates the policies with `halo run create-whitecircle-policies`.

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

Wait for `/health` before launching. For an MoE model, set `expert_parallel_size` to the number of
trainer GPUs. It must divide the expert count, so split the GPUs in powers of two, such as four and
four. Smoke-test first with `examples/grpo/online/qwen3/online-grpo-qwen3-4b-smoke.yaml`: three steps,
a weight sync before each, nothing saved.

Set `max_completion_length` (the generation budget) explicitly, keep `num_generations` at 4 or more so
groups carry a signal, and leave the sampling cuts (`top_p`, `top_k`, `min_p`, `repetition_penalty`)
off. Serve MoE models with the compose default `--moe-backend triton`
([why](../rollout-servers.md#what-weight-sync-does)).

If the model rarely solves a prompt, `use_maxrl: true` makes those few successes count for more: it divides
each advantage by the group's mean reward, so one success among 16 completions gets advantage 15, where
subtracting the mean alone gives 0.94. It needs `scale_rewards: none` and rewards that are never negative
([Advantages](../../agent-docs/training-methods/async-grpo/objective.md#advantages) ↗).

## What to watch

- `rewards/accuracy/mean` is progress. `frac_reward_zero_std` is the share of groups that gave no signal
  under `scale_rewards: group`. Under `batch` it reads 1 only when the whole step tied, so set
  `drop_degenerate_groups: true` and read `sampling/degenerate_group_frac`.
- `sampling/importance_sampling_ratio/mean` near 1 means trainer and engine agree on the policy. A drift
  away from 1 means they disagree about the template, the sinks or dropout.
- Every logged step's rollouts land in `<output_dir>/completions/` as parquet. Read them when the
  rewards are all zero: usually the policy never emits `\boxed{}`.

`packed_microbatch_tokens`, `balance_rank_tokens` and `log_phase_times` speed up and time a step: see
[Packed micro-batches](../../agent-docs/training-methods/async-grpo/performance.md#packed-micro-batches) ↗,
[Rank balance](../../agent-docs/training-methods/async-grpo/performance.md#rank-balance) ↗ and
[Phase times](../../agent-docs/training-methods/async-grpo/monitoring.md#phase-times) ↗.

Every knob, the weight-sync refusals, LoRA and batch geometry:
[Online GRPO reference](../../agent-docs/training-methods/grpo/online.md) ↗.
