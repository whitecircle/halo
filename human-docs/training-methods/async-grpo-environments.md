# Async GRPO with Environments

This method runs GRPO on multi-turn episodes. The model works inside an environment, where it searches, calls
tools, runs code or edits a workspace, until the episode finishes. The environment then grades the whole
trajectory, and GRPO trains on the group of episodes that shared a prompt.

If your reward comes from what the model did, this is the method to use. If you have single-turn verifiable
rewards, [Online GRPO (RLVR)](online-grpo.md) is cheaper. If you have pre-scored data, use
[Offline GRPO](offline-grpo.md) instead.

The rollouts happen in a separate vLLM or SGLang container, which is driven by Ray actors. The actors hold the
environments and their tools. Ray configures itself on a single node, so you only need to start the server
yourself ([Rollout Servers](../rollout-servers.md)).

![One async GRPO step: a weight push to every engine, episodes run over Ray actors and the servers until done or
max_turns, the environment grades each one, every assistant turn becomes a training row sharing its episode's
advantage, and the loss drives the optimizer step. The engine generates each assistant turn, and the Ray actor
parses its tool calls, runs them in the environment and adds the result to the
history](../../agent-docs/assets/diagrams/batch_rollout_pipeline.png)

## The environments

`environment_type` picks the environment. `react_math` and `react_search` use plain-text actions, and
`native_math`, `native_coding` and `native_combined` use native tool calls. The others are `qa_search`,
`exam_qa`, `swe` (an edit-run-test loop over a workspace), `code_contests`, `codeforces` and `mcp`, which
exposes whatever tools an MCP server advertises. You can also register your own environment class
([Custom Environments](../../agent-docs/training-methods/async-grpo/environments/custom.md) ↗). The
[registry](../../agent-docs/training-methods/async-grpo/environments/README.md#registry) ↗ lists the tools
and turn budget of each environment.

An environment that grades against `answer` refuses to start on a dataset without that column
([`requires_answer`](../../agent-docs/training-methods/async-grpo/environments/README.md#common-knobs) ↗).

The Ray actor hosts need whatever their environment needs. The code environments need a sandbox and a large
`TMPDIR`. The search environments need outbound network and usually a search API key. The `mcp` environment
needs the MCP server's launcher on `PATH`.

The actors also score the `judge`, `reward_model` and `whitecircle` terms, so their hosts need the keys for
those terms, a route to their services and, for a reward model, its tokenizer. If you join a cluster with
`ray_address`, export the keys before you run `ray start` on each node, because the actors take their
environment from that daemon, not from the trainer.

Also export `RAY_prestart_worker_first_driver=0` before you run `ray start`. Without it, when the first
trainer rank connects to the Ray that `ray start` launched, that Ray starts one idle worker per CPU it counts.
On a many-core node, this can use up the container's thread limit
([Ray Cluster](../../agent-docs/infrastructure/ray.md#multi-node) ↗). A Ray that is already running does not
read the trainer's export.

Halo starts its own Ray when there is no Ray running on the host from a `ray start`, and neither `ray_address`
nor Ray's own `RAY_ADDRESS` is set. That Ray does not start those extra workers
([Ray Cluster → Lifecycle](../../agent-docs/infrastructure/ray.md#lifecycle) ↗).

> [!WARNING]
> The default `local` sandbox does not confine the program it runs, so code that the policy writes can read
> the trainer's environment, including any secrets passed with `--env-file`. If you are doing RL on
> untrusted code, set `sandbox_backend: bubblewrap` (or `remote`) under `environment_kwargs`, or launch
> with `--halo-rollout-backend modal` or `daytona` ([Daytona](../daytona.md)). `bubblewrap` needs some
> extra container rights
> ([Sandboxes](../../agent-docs/training-methods/async-grpo/environments/sandbox.md#choosing-a-backend) ↗).

## Data

`prompt` is the task and `answer` is the ground truth, if the environment grades against one. You
can rename these with `prompt_field` and `answer_field`, and pass in extra columns with
`context_fields`.

```jsonl
{"prompt": "Solve: ...", "answer": "42"}
```

A `prompt` given as a message list is reduced to its last user turn. There is no `system_prompt`
field because the environment owns the system prompt and the tool schema.

For code contests, `halo run prepare-code-dataset` builds the pool
([Building a pool](../../agent-docs/training-methods/async-grpo/environments/tasks/code-contests/datasets.md#building-a-pool) ↗).

## Rewards

The episode reward is the environment's grade weighted by an `environment` term, plus the environment's own
shaping, plus any external term you add:

```yaml
rewards:
  - source: environment    # the env's grade in [0, 1]: a solved problem, an answer match, a passing test
```

The `judge`, `reward_model` and `whitecircle` terms are the same as in online GRPO
([GRPO Rewards](rewards.md)), but only this method also accepts a **veto judge**, a `judge` that lists
`checks`. A fired veto check strips the episode of its credit
([Veto judge](../../agent-docs/training-methods/grpo/rewards/judge.md#veto-judge) ↗).

Every code-contests recipe audits the whole episode this way, to veto hacks and tool misuse. The auditor is
`openai/gpt-6-luna` through OpenRouter, so you need `OPENROUTER_API_KEY` for the run. Every training and eval episode
sends the whole transcript, reasoning included, to the auditor in one judge request. The
`judge/audit/completion_tokens` and `judge/audit/cost_usd` metrics show how much these requests cost. These recipes set
`on_error: invalid`, so nothing trains while the judge is down, and a second step in a row with no valid episode stops
the run
([Audit judge](../../agent-docs/training-methods/async-grpo/environments/tasks/code-contests/reward.md#audit-judge) ↗).

Each component logs as `reward/<name>` (`reward/objective` for the environment term)
([Reward Terms](../../agent-docs/training-methods/grpo/rewards/README.md) ↗).

## Config

The following lines are taken from
`examples/grpo/environmental/qwen3_5/vllm/qwen3.6-35b-a3b-react-math-full-ep4.yaml`, which uses four GPUs
for the trainer and the other four for one server, at the default `rollout_server_url`,
`http://localhost:8000`.

```yaml
model_name_or_path: Qwen/Qwen3.6-35B-A3B
expert_parallel_size: 4
environment_type: react_math
max_turns: 10
rollout_actor_budget: 64            # Ray environment actors per node (16 per rank at 4 GPUs)
rollout_max_tokens: 8192           # budget for ONE turn, not the trajectory
enable_prefetch: false             # one server; true overlaps rollout with training
num_generations: 8                 # episodes per prompt
beta: 0.0                          # no KL anchor, so no second model in memory
scale_rewards: batch
per_device_train_batch_size: 1
gradient_accumulation_steps: 8
learning_rate: 1.0e-06
```

Start from the annotated `examples/grpo/environmental/environmental-grpo-template.yaml`, or from one of the
recipes under `examples/grpo/environmental/<family>/{vllm,sglang}/`. They cover GPT-OSS, Qwen3.5/3.6, Gemma 4,
Qwen3.8-Flash-Next, Qwen4-35B-A3B, Inkling 2 and Muse Glimmer. Qwen3.8-Flash-Next and Inkling 2 have vLLM
recipes only, and the MoE recipes on SGLang are `ep1` only. Qwen4-35B-A3B's SGLang recipe has run four steps
and a resume.

Qwen4's recipe is experimental. It asks for the final answer alone, in `\boxed{}`, because the model writes
out its working and the exam grader scores that as wrong. It ran for 24 steps, with some right answers in
every step and a gradient on 15 of them
([Qwen4 → Environment GRPO on vLLM](../../agent-docs/models/qwen4_exp.md#environment-grpo-on-vllm) ↗). Muse
Glimmer's recipes are not validated, and on exam QA every reward was 0.

Inkling-2-Small and Inkling-2-Mini share a vLLM image that keeps the base weights and loads each LoRA adapter.
Build it with `make build-vllm-inkling2`. Use the commands for your model in place of those under [Run](#run).

| Model | Start the server | Train |
|---|---|---|
| [Small](../../agent-docs/models/inkling2.md#rollouts) ↗ | `make up-vllm-inkling2` | `make train-inkling2` |
| [Mini](../../agent-docs/models/inkling2.md#inkling-2-mini) ↗ (attention LoRA only) | `make up-vllm-inkling2-mini` | `make train-inkling2-mini` |

- **Sampling** is controlled by the `rollout_*` fields. Setting TRL's `top_p`, `top_k`, `min_p`,
  `repetition_penalty` or `generation_kwargs` raises at startup, because they don't reach the sampler here.

- **`beta`** above 0 loads a frozen reference model on a full fine-tune or native expert-only LoRA. It is a
  full unsharded copy of the model on every rank, under plain FSDP2 as well as under EP, ETP or TP. A PEFT
  policy uses its own weights, with the adapter disabled, as the reference.

- **`use_maxrl`** upweights rare successes, as in [Online GRPO](online-grpo.md#run). Here it also refuses a
  reasoning price or floor, as both of those subtract from the reward.

- **`score_centering_top_k`** (SGLang only) reduces drift due to sampling with a policy that differs from the
  trainer's, such as low-precision or stale rollouts. Raise it until `score_centering/sampler_head_mass_mean`
  is close to 1 and, if you set `score_centering_weights: tis`, `score_centering/tail_ratio_mean` stays below
  1 / `vllm_importance_sampling_clip_max`
  ([Score centering](../../agent-docs/training-methods/async-grpo/objective.md#score-centering) ↗).

Get these three things right before anything else:

- **Turn budget.** `rollout_max_tokens` caps the tokens in a single turn, `max_turns` caps the number of
  turns, and `rollout_max_episode_tokens` caps the total sampled per episode (it is off by default, but is
  set in the code-contests recipes). A row that runs longer than the context window fails the step. If
  `episode/turns` is pinned at the cap, raise `max_turns`. If it is well below the cap, lower it
  ([Trajectory length](../../agent-docs/training-methods/async-grpo/episodes.md#trajectory-length) ↗).
- **Reasoning effort.** `environment_kwargs.reasoning_effort` (`low` / `medium` / `high` / `random`) controls
  how much the model should think. The model only sees this if the chat template renders it, so pin one that
  does, like your family's effort template, with `chat_template:` and `force_chat_template: true`, and serve
  the same file. If your template cannot render the level of effort you set, the training script refuses to
  start ([Effort templates](../../agent-docs/training-methods/async-grpo/reasoning.md#effort-templates) ↗).
- **Tool rewards.** `tool_success_reward`, `tool_error_penalty` and `tool_reward_cap` control the reward for
  tool calls. Keep these small compared to the objective reward, or the model earns more by calling tools
  than by finishing the task.

If the engine cut a turn at its cap, or the turn is empty, or every tool call in it was invalid, it is
not rewarded. It is only trained as a penalty, when its episode scored lower than the mean of its group
([Untrainable turns](../../agent-docs/training-methods/async-grpo/objective.md#untrainable-turns) ↗).

### Reasoning caps and budgets

The chat template tells the model what effort level it's running at, but nothing else about how it should
reason. The engine puts a cap on how much the model can reason per turn. There is one cap for the whole run,
and it is the same for every level of effort.

The cap is `rollout_max_thinking_tokens`, or if that's not set, `rollout_max_tokens` less
`rollout_max_answer_tokens`. It only binds on vLLM. `rollout_backend: sglang` refuses
`rollout_max_thinking_tokens` and `carry_reasoning`
([Reasoning cap](../../agent-docs/training-methods/async-grpo/reasoning.md#reasoning-cap) ↗).

Each level in `reasoning_effort_profiles` sets a `reasoning_budget` and a `reasoning_price`. The budget is the
number of reasoning tokens an episode may use uncharged, summed over its turns. `reasoning_price` is the
charge per 1,000 tokens over that budget. `reasoning_floor` charges an episode that fails and reasons under
its budget. Neither one is charged in a group where no episode earned the objective, unless
`reasoning_terms_in_failed_groups: true`
([Reasoning length reward](../../agent-docs/training-methods/async-grpo/reasoning.md#reasoning-length-reward)
↗).

`rollout_thinking: false` trains without a reasoning step, and refuses these caps and budgets. The no-thinking code-contests curriculum uses this with the [notes harness](../../agent-docs/training-methods/async-grpo/environments/tasks/code-contests/tools.md#notes) ↗, starting from a [notes SFT checkpoint](../../agent-docs/training-methods/async-grpo/environments/tasks/code-contests/README.md#notes-sft-checkpoint) ↗ ([Thinking off](../../agent-docs/training-methods/async-grpo/reasoning.md#thinking-off) ↗).

### One server or several

![One rollout server: trainer ranks on GPUs 0-6, the engine on GPU 7 in the trainer's NCCL group, the push pausing it, prefetch off by default, step time = sync + round + update](../../agent-docs/assets/diagrams/environmental_grpo_single_server.png)

With one server, the step is serial by default: sync, generate, train. You can set `enable_prefetch: true`
to overlap the next round with the update, which means training on each round one step stale (the
importance ratio corrects for this).

![Two rollout servers: six trainer ranks, engines on GPUs 6 and 7, one NCCL group per server on ports 51216 and 51217, prefetch one round deep, step time = sync + max(round, update)](../../agent-docs/assets/diagrams/environmental_grpo_multi_server.png)

With two or more servers, list them in `rollout_server_configs`, each with its own `group_port`.
Prefetch is then on by default, and `prefetch_depth` (default 1) collects that many rounds ahead, at
that many steps of staleness.

## Run

```bash
make build-vllm   # or set VLLM_IMAGE to the public image
export HALO_SCRATCH=/path/to/large/volume   # or set it in .env; compose refuses to start without it
VLLM_MODEL=Qwen/Qwen3.6-35B-A3B VLLM_CUDA_DEVICES=4,5,6,7 VLLM_TP=4 VLLM_REASONING_PARSER=qwen3 \
VLLM_TOOL_CALLING_FLAGS= \
    docker compose -f docker-compose.vllm.yml up -d vllm-server
CUDA_VISIBLE_DEVICES=0,1,2,3 DIST_NCCL_TIMEOUT_MINUTES=60 halo launch grpo/environmental \
    examples/grpo/environmental/qwen3_5/vllm/qwen3.6-35b-a3b-react-math-full-ep4.yaml -n 4
```

A native-tool environment needs the server started with the family's
[tool-call parser](../rollout-servers.md#tool-parsers). ReAct environments can run without one
(`VLLM_TOOL_CALLING_FLAGS=`, as above).

Before a long run, try the config on a few rows to exercise the parser, the template and the sandbox
or judge backend:

```bash
halo run eval-env --training_config <config>.yaml --dataset <hub-id-or-path> --split train \
    --answer_field <column> --num_examples 20 --base_url http://localhost:8000/v1 --model <served-id>
```

`--training_config` holds the environment and rollout settings, not the dataset fields, so make sure
`--split` (default `test`) and `--answer_field` match the dataset in the config.

You can also evaluate during training, with the same loop. Set `eval_strategy`, and set
`num_generations_eval: 1` for a fast pass@1 monitor
([Evaluation](../../agent-docs/training-methods/async-grpo/evaluation.md#during-training) ↗).

## What to watch

- `reward/objective` is the metric to watch for learning. If the total reward goes up but the objective is
  flat, that gain comes from the shaping terms. For code contests, you can also look at `outcome/solve_rate`.
- `episode/turns` and `episode/truncation_rate` tell you whether your episodes are finishing.
- A near-zero `reward/within_group_std` means that all of the episodes in a group scored the same, so the
  group's prompt doesn't teach anything. `drop_degenerate_groups` is on by default and drops these groups,
  and `sampling/degenerate_group_frac` counts them.
- If you see `sampling/logratio_mean` drifting steadily negative, the weight sync is broken and you are
  training on stale rollouts. If `advantage/net_token_mass` is also staying negative and `entropy` is
  climbing, you have a KL-free run that is drifting instead. Arm the early stop with
  `early_stop_entropy_band` or `early_stop_logratio_gap`. `balance_token_mass` cancels the net push, which
  has a small measured effect on entropy.
- If `episode/reward_scored` is below 1, a judge, reward model or White Circle check is failing. You can look
  at `<source>/<name>/scored` to find out which one. Under `on_error: invalid`, those episodes also leave
  training and `sampling/invalid_episode_frac` goes up.

Rollouts are written to `<output_dir>/completions/` as parquet. There is one directory per logged step, and it
holds a part per rank. See [Monitoring](../../agent-docs/training-methods/async-grpo/monitoring.md) ↗ for
every metric, including the prefetch hit rate, and
[Troubleshooting](../../agent-docs/training-methods/async-grpo/troubleshooting.md) ↗ for a list of symptoms
and their fixes.

## Sizing a run

Measure the decode speed of the engine with your run's own prompts, at the same concurrency the run will
use, because there is no way to predict it from the config. Then set:

- `request_timeout`: at least twice the time that one turn's budget takes at the measured speed.
- `episode_timeout`: the time for a full episode, plus the time spent in the tools. It must be lower
  than the NCCL watchdog, which is set by `DIST_NCCL_TIMEOUT_MINUTES`, or startup raises.
- Serving GPUs: start with one per trainer GPU. Use one engine per GPU, as long as the model and its KV
  cache fit.

[Memory and Throughput](../../agent-docs/training-methods/async-grpo/performance.md#sizing-a-run) ↗ has the
concurrency formula and worked numbers.

## Go deeper

- [Async GRPO with Environments](../../agent-docs/training-methods/async-grpo/README.md) ↗ ·
  [Environments](../../agent-docs/training-methods/async-grpo/environments/README.md) ↗: servers, objective,
  metrics and every knob.
- [Code Contests](../../agent-docs/training-methods/async-grpo/environments/tasks/code-contests/README.md) ↗ ·
  [SWE](../../agent-docs/training-methods/async-grpo/environments/tasks/swe.md) ↗: the two deepest
  environments.
- [Rollout Servers](../rollout-servers.md) · [Online GRPO (RLVR)](online-grpo.md) ·
  [Training Methods](README.md)
