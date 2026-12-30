# Async GRPO with Environments

In multi-turn RL, the model interacts with an environment (tools, code, repositories, search) until it receives a final
reward, then trains with GRPO. If your rewards are pre-collected, use [Offline GRPO](../grpo/offline.md). For
single-turn verifiable rewards, use [Online GRPO](../grpo/online.md). For pairwise preferences, use
[SMPO](../preference/smpo.md) or [DPO](../preference/dpo.md).

- The trainer is `DistributedAsyncEnvironmentalGRPOTrainer`, and its script is `scripts/training/grpo/environmental.py`.
- Pick an environment with `environment_type` or register your own ([Environments](environments/README.md)).
- [Reward Terms](../grpo/rewards/README.md#environment-arm) defines how the episode reward is composed.
- Make sure a [rollout server](../../infrastructure/rollout-servers.md) is serving before you
  launch. [Ray](../../infrastructure/ray.md) configures itself on one node.

## How a step works

1. The trainer pushes its weights to the engines over NCCL, then gives one prompt per batch row to `RolloutManager`, which dispatches round-robin across Ray actors and server URLs.
2. Each actor has its own environment instance and loops: it posts to `/v1/chat/completions`, parses the reply
   and its `tool_calls`, runs the step, and repeats until it's done or hits `max_turns`.
3. The environment grades each finished episode. Before handing an episode back, the actor that played it
   waits for any external reward term (`judge`, `reward_model`, `whitecircle`) to return, within
   `episode_timeout`. The trainer then builds training rows from the engine's sampled tokens and computes
   the GRPO loss.

![One async GRPO step: weight push, multi-turn episodes on Ray actors against the rollout servers, grading, one training row per assistant turn, GRPO loss. The rollout engine generates each assistant turn, and the Ray actor parses its tool calls, executes them in the environment and adds the result to the history](../../assets/diagrams/batch_rollout_pipeline.png)

## Configuration surface

One YAML file fills six dataclasses.

| Knob family | Class |
|---|---|
| `environment_type`, `rewards`, `max_turns`, `environment_kwargs` | `EnvironmentConfig` ([fields](../../reference/configuration-reference.md#environmentconfig)) |
| Ray, servers and their group port, sync cadence, prefetch, rollout sampling, trust region | `AsyncRolloutConfig` ([fields](../../reference/configuration-reference.md#asyncrolloutconfig)) |
| Dataset columns, prompt filter, `save_completions`, `reset_sinks` | `EnvironmentalGRPOScriptArguments` |
| Optimizer, batch, `beta`, `num_generations` | TRL `GRPOConfig` |
| Model id, LoRA, `trust_remote_code` | `ModelArguments` |
| Parallel sizes | `ParallelismArguments` |

## Dataset

A row needs only its `prompt`, and `answer` is carried whenever the dataset has it. Where the environment requires
`answer`, a dataset without it is refused at trainer construction:

- `code_contests` / `codeforces` (hidden-test payload), `exam_qa`, `qa_search` and the `react_*` presets (graded
  final answer) require it, as does [`swe`](environments/tasks/swe.md#reward) without a `test_function`, unless
  judge-only;
- `native_*` and `mcp` need no answer: they grade the row's `answer` when it has one, and without one
  any episode that finishes scores 1, so the `environment` term rewards finishing
  ([Native Tool-Use](environments/protocols/native-tool-use.md#reward)).

Rename columns with `prompt_field` and `answer_field`, and forward extras with `context_fields`. A `context_fields`
entry, or an `answer_field` renamed away from `answer`, that names no column raises at startup.

- A message-list `prompt` is reduced to its last `user` turn in training and in the eval runner, since the
  environment constructs the conversation. A content-part list is reduced to the concatenation of its `text` parts.
  A conversation with no `user` turn, or one whose last `user` turn contains any other part, fails the batch on
  every rank. The script refuses an image part earlier, while processing the dataset.
- The processed rows hold the prompt messages, the answer and the `context_fields` columns as they loaded, whatever
  keys the messages carry and at any worker count ([Dataset Formats → Dataset maps](../../data/dataset-formats.md#dataset-maps)).
- The trainer forces `remove_unused_columns: false` (warning when a config sets it true), because pruning would strip
  `answer` and the `context_fields` columns.
- The environment owns the system turn, the tool schema and the episode's level, so there is no `system_prompt` field,
  and `tools_field` and `reasoning_effort_field` are rejected. An override, where accepted, goes in
  `environment_kwargs.system_prompt`, which the ReAct presets refuse. To set a level per row, use `context_fields`
  ([Effort levels](reasoning.md#effort-levels)).
- `text_only_model` is rejected, because the text-only sibling's `model.layers.*` would not match a multimodal
  server's `model.language_model.layers.*`. The exception is a tower that its engine serves only inside the
  composite (Qwen4's, on either engine), whose push spells each name the way the composite does
  ([Construction gates](../../infrastructure/rollout-servers.md#construction-gates)).

## Quickstart

Point the template's `dataset:` at your data, start a server on a GPU the trainer will not use, wait for `/health`,
then launch. The template runs a ReAct environment, so it is served without a tool-call parser
(`VLLM_TOOL_CALLING_FLAGS=`). The vLLM compose file requires `HALO_SCRATCH`, a large host volume, exported or set in
the repo-root `.env`:

```bash
make build-vllm   # or set VLLM_IMAGE to the public image
VLLM_MODEL=Qwen/Qwen3-4B-Instruct-2507 VLLM_CUDA_DEVICES=7 VLLM_TOOL_CALLING_FLAGS= \
    docker compose -f docker-compose.vllm.yml up -d vllm-server

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6 torchrun --nproc_per_node=7 \
    scripts/training/grpo/environmental.py \
    examples/grpo/environmental/environmental-grpo-template.yaml
```

Checkpoints land in `<output_dir>/checkpoint-<step>/`, rollouts in `<output_dir>/completions/`
([Saved trajectories](monitoring.md#saved-trajectories)). [Servers and Launch](setup.md) covers the launch options.

## From Python

```python
trainer = DistributedAsyncEnvironmentalGRPOTrainer(
    model=model,
    args=grpo_config,                                # TRL GRPOConfig
    train_dataset=train_dataset,
    processing_class=tokenizer,
    environment_config=EnvironmentConfig(environment_type="react_math"),
    async_config=AsyncRolloutConfig(rollout_server_url="http://localhost:8000"),
    parallelism_config=ParallelismConfig(),          # required; the default is plain data parallelism
    peft_config=lora_config,                         # optional
)
```

If you have an unregistered `EnvironmentBase` subclass, pass `environment_cls=MyEnvironment` and
`environment_kwargs={...}` instead. The trainer needs either this or `environment_config`.

## Testing a setup

Run the environment on a few rows first, using `--training_config` to sample under the training YAML's own
contract ([Smoke-testing a config](evaluation.md#smoke-testing-a-config)).

```bash
python scripts/environments/inference/eval_env.py \
    --training_config examples/grpo/environmental/environmental-grpo-template.yaml \
    --dataset <hub-id> --split test --num_examples 20 \
    --base_url http://localhost:8000/v1 --model <served-model-id>
```

- `pytest tests/cpu/environments tests/cpu/grpo -m cpu` covers the construction gates and row accounting.
- `make test-gpu-vllm` and `make test-gpu-sglang` run the end-to-end suites against a live server.

## Pages

- [Servers and Launch](setup.md): GPU split, backends, weight sync, multi-node
- [Episodes](episodes.md): sampling, turn and episode budgets, tool calls, unproductive turns
- [Reasoning Budgets](reasoning.md): effort levels, the engine's reasoning cap, the per-level budget and price
- [Objective and Stability](objective.md): training rows, importance sampling, advantages, KL
- [Memory and Throughput](performance.md): the logits plane, chunked log-probs, sizing
- [Monitoring](monitoring.md): logged metrics, saved trajectories, early stop
- [Evaluation](evaluation.md): eval during training, the offline runner, re-grading
- [Troubleshooting](troubleshooting.md): symptoms and fixes
- [Environments](environments/README.md): the registered tasks, tools and rewards
