# Async GRPO with Environments

In multi-turn RL, the model interacts with an environment (tools, code, repositories, search) until it
receives a final reward, and then it trains with GRPO. If you collected your rewards in advance, use
[Offline GRPO](../grpo/offline.md). If you have single-turn verifiable rewards, use
[Online GRPO](../grpo/online.md). If you have pairwise preferences, use [SMPO](../preference/smpo.md) or
[DPO](../preference/dpo.md).

- The trainer is `DistributedAsyncEnvironmentalGRPOTrainer`, and its script is `scripts/training/grpo/environmental.py`.
- Pick an environment with `environment_type` or register your own ([Environments](environments/README.md)).
- [Reward Terms](../grpo/rewards/README.md#environment-arm) defines how the episode reward is composed.
- Make sure a [rollout server](../../infrastructure/rollout-servers.md) is serving before you
  launch. [Ray](../../infrastructure/ray.md) configures itself on one node.

## How a step works

1. The trainer pushes its weights to the engines over NCCL, then gives one prompt per batch row to `RolloutManager`, which dispatches them round-robin across Ray actors and server URLs.
2. Each actor has its own environment instance and loops until the episode is done or hits `max_turns`. In each turn it posts to `/v1/chat/completions`, parses the reply and its `tool_calls`, and runs the step.
3. The environment grades each finished episode. Before the actor that played it hands the episode back, it waits for any external reward term (`judge`, `reward_model`, `whitecircle`) to return, within `episode_timeout`. The trainer then builds training rows from the engine's sampled tokens and computes the GRPO loss.

![One async GRPO step: weight push, multi-turn episodes on Ray actors against the rollout servers, grading, one training row per assistant turn, GRPO loss. The rollout engine generates each assistant turn, and the Ray actor parses its tool calls, executes them in the environment and adds the result to the history](../../assets/diagrams/batch_rollout_pipeline.png)

## Configuration surface

One YAML file sets the fields of six dataclasses.

| Knob family | Class |
|---|---|
| `environment_type`, `rewards`, `max_turns`, `environment_kwargs` | `EnvironmentConfig` ([fields](../../reference/configuration-reference.md#environmentconfig)) |
| Ray, servers and their group port, sync cadence, prefetch, rollout sampling, trust region | `AsyncRolloutConfig` ([fields](../../reference/configuration-reference.md#asyncrolloutconfig)) |
| Dataset columns, prompt filter, `save_completions`, `reset_sinks` | `EnvironmentalGRPOScriptArguments` |
| Optimizer, batch, `beta`, `num_generations` | TRL `GRPOConfig` |
| Model id, LoRA, `trust_remote_code` | `ModelArguments` |
| Parallel sizes | `ParallelismArguments` |

## Dataset

A row does not need anything other than its `prompt`, but if the dataset has an `answer`, it is carried
through. If the environment requires `answer`, the trainer refuses a dataset without it at construction:

- `code_contests` / `codeforces` (for the hidden-test payload), `exam_qa`, `qa_search` and the `react_*`
  presets (for the graded final answer) require `answer`. The same is true of
  [`swe`](environments/tasks/swe.md#reward) without a `test_function`, unless it is judge-only.
- `native_*` and `mcp` do not need an answer. If the row has an `answer`, they grade against it. If the row
  does not have one, any episode that finishes scores 1, so the `environment` term rewards finishing
  ([Native Tool-Use](environments/protocols/native-tool-use.md#reward)).

Rename columns with `prompt_field` and `answer_field`. You can also forward extra columns with
`context_fields`. If a `context_fields` entry, or an `answer_field` you renamed away from `answer`, doesn't
name an existing column, the run raises at startup.

- In training and in the eval runner, a message list passed as `prompt` is reduced to its last `user` turn,
  because the environment is responsible for constructing the conversation. A list of content parts is reduced
  to the concatenation of its `text` parts. If a conversation has no `user` turn, or its last `user` turn
  contains any part other than text, the batch fails on every rank. The script refuses image parts earlier,
  when processing the dataset.
- The processed rows keep the prompt messages, the answer and the `context_fields` columns as they were
  loaded, whatever keys the messages carry and with any number of workers
  ([Dataset Formats → Dataset maps](../../data/dataset-formats.md#dataset-maps)).
- The trainer forces `remove_unused_columns: false` and warns if a config sets it to true. Otherwise, pruning
  would remove `answer` and the `context_fields` columns.
- The environment is responsible for the system turn, the tool schema and the level of the episode, so there
  is no `system_prompt` field, and `tools_field` and `reasoning_effort_field` are rejected. If an override is
  accepted, it goes in `environment_kwargs.system_prompt`. The ReAct presets refuse it. To set the level per
  row, use `context_fields` ([Effort levels](reasoning.md#effort-levels)).
- `text_only_model` is rejected, because the names of the text-only sibling, `model.layers.*`, would not match
  a multimodal server's `model.language_model.layers.*`. There is one exception, a tower that its engine only
  serves inside the composite, which is Qwen4's on either engine. Its push spells each name the way the
  composite does ([Construction gates](../../infrastructure/rollout-servers.md#construction-gates)).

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
