# Async GRPO with Environments

Multi-turn RL: the model converses with an environment (tools, code, repositories, search) until a final reward, then
trains with GRPO. For pre-collected rewards use [Offline GRPO](../grpo/offline.md); for single-turn verifiable rewards,
[Online GRPO](../grpo/online.md); for pairwise preferences, [SMPO](../preference/smpo.md) or
[DPO](../preference/dpo.md).

- Trainer `DistributedAsyncEnvironmentalGRPOTrainer`, script `scripts/training/grpo/environmental.py`.
- Pick an environment with `environment_type` or register your own ([Environments](environments/README.md)).
- [Reward Terms](../grpo/rewards/README.md#environment-arm) defines how the episode reward is composed.
- A [rollout server](../../infrastructure/rollout-servers.md) must be serving before you launch;
  [Ray](../../infrastructure/ray.md) configures itself on one node.

## How a step works

1. The trainer pushes its weights to the engines over NCCL, then gives one prompt per batch row to `RolloutManager`, which dispatches round-robin across Ray actors and server URLs.
2. Each actor holds its own environment instance: POST `/v1/chat/completions`, parse the reply and its `tool_calls`, run the step, repeat until done or `max_turns`.
3. The environment grades each finished episode, and the actor that played it waits for any external reward term (`judge`, `reward_model`, `whitecircle`) before handing it back, inside `episode_timeout`; the trainer builds training rows from the engine's sampled tokens and computes the GRPO loss.

![One async GRPO step: weight push, multi-turn episodes on Ray actors against the rollout servers, grading, one training row per assistant turn, GRPO loss. The rollout engine generates each assistant turn, and the Ray actor parses its tool calls, executes them in the environment and adds the result to the history](../../assets/diagrams/batch_rollout_pipeline.png)

## Configuration surface

One YAML, six dataclasses.

| Knob family | Class |
|---|---|
| `environment_type`, `rewards`, `max_turns`, `environment_kwargs` | `EnvironmentConfig` ([fields](../../reference/configuration-reference.md#environmentconfig)) |
| Ray, servers and their group port, sync cadence, prefetch, rollout sampling, trust region | `AsyncRolloutConfig` ([fields](../../reference/configuration-reference.md#asyncrolloutconfig)) |
| Dataset columns, prompt filter, `save_completions`, `reset_sinks` | `EnvironmentalGRPOScriptArguments` |
| Optimizer, batch, `beta`, `num_generations` | TRL `GRPOConfig` |
| Model id, LoRA, `trust_remote_code` | `ModelArguments` |
| Parallel sizes | `ParallelismArguments` |

## Dataset

`prompt` is the row; `answer` is carried whenever the dataset has it. Where the environment requires `answer`, a
dataset without it is refused at trainer construction:

- `code_contests` / `codeforces` (hidden-test payload), `exam_qa`, `qa_search` and the `react_*` presets (graded
  final answer) require it, as does [`swe`](environments/tasks/swe.md#reward) without a `test_function`, unless
  judge-only;
- `native_*` and `mcp` need none: they grade a row's `answer` where it has one, and without one any finished episode grades 1, so the `environment` term rewards finishing ([Native Tool-Use](environments/protocols/native-tool-use.md#reward)).

Rename columns with `prompt_field` / `answer_field` and forward extras with `context_fields`. A `context_fields`
entry, or an `answer_field` renamed away from `answer`, that names no column raises at startup.

- A message-list `prompt` reduces to its **last `user` turn** in training and the eval runner alike, since the
  environment builds the conversation itself. A content-part list hands over its `text` parts concatenated. A
  conversation with no `user` turn, or whose last `user` turn carries any other part, fails the batch on every rank;
  the script refuses an image part earlier, while it processes the dataset.
- The processed rows hold the prompt messages, the answer and the `context_fields` columns as they loaded, whatever
  keys the messages carry and at any worker count ([Dataset Formats → Dataset maps](../../data/dataset-formats.md#dataset-maps)).
- The trainer forces `remove_unused_columns: false` (warning when a config sets it true): pruning would strip `answer`
  and the `context_fields` columns.
- The environment owns the system turn, the tool schema and the episode's level: there is no `system_prompt` field,
  and `tools_field` and `reasoning_effort_field` are rejected. An override, where accepted, is
  `environment_kwargs.system_prompt`; the ReAct presets refuse it. A row's own level goes through `context_fields`
  ([Effort levels](reasoning.md#effort-levels)).
- `text_only_model` is rejected, except for a tower its engine serves only inside the composite (Qwen4's, on either engine),
  whose push spells each name as the composite does: elsewhere the text-only sibling's `model.layers.*` would miss a
  multimodal server's `model.language_model.layers.*` ([Construction gates](../../infrastructure/rollout-servers.md#construction-gates)).

## Quickstart

Point the template's `dataset:` at your data, start a server on a GPU the trainer will not use, wait for `/health`,
launch. The template runs a ReAct environment, which is served without a tool-call parser
(`VLLM_TOOL_CALLING_FLAGS=`). The vLLM compose file needs `HALO_SCRATCH`, a large host volume, exported or set in the
repo-root `.env`:

```bash
make build-vllm   # or set VLLM_IMAGE to the public image
VLLM_MODEL=Qwen/Qwen3-4B-Instruct-2507 VLLM_CUDA_DEVICES=7 VLLM_TOOL_CALLING_FLAGS= \
    docker compose -f docker-compose.vllm.yml up -d vllm-server

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6 torchrun --nproc_per_node=7 \
    scripts/training/grpo/environmental.py \
    examples/grpo/environmental/environmental-grpo-template.yaml
```

Checkpoints land in `<output_dir>/checkpoint-<step>/`, rollouts in `<output_dir>/completions/`
([Saved trajectories](monitoring.md#saved-trajectories)). Launch options: [Servers and Launch](setup.md).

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

For an unregistered `EnvironmentBase` subclass, pass `environment_cls=MyEnvironment` with `environment_kwargs={...}`
instead. One of the two is required.

## Testing a setup

Run the environment on a few rows first. `--training_config` samples under the training YAML's own contract
([Smoke-testing a config](evaluation.md#smoke-testing-a-config)).

```bash
python scripts/environments/inference/eval_env.py \
    --training_config examples/grpo/environmental/environmental-grpo-template.yaml \
    --dataset <hub-id> --split test --num_examples 20 \
    --base_url http://localhost:8000/v1 --model <served-model-id>
```

- `pytest tests/cpu/environments tests/cpu/grpo -m cpu` covers the construction gates and row accounting.
- `make test-gpu-vllm` / `make test-gpu-sglang` run the end-to-end suites against a live server.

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
