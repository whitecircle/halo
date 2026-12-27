# Environments

An environment is the multi-turn task that an [Async GRPO with Environments](../README.md) run trains
against. Its protocol is `EnvironmentBase` (`halo/environments/environment_base.py`), which has these
methods:

- `reset(prompts, contexts)` opens one episode per prompt.
- `step(episode_ids, actions, contexts)` runs a model turn and returns the next observation.
- `get_trajectories(episode_ids)` returns the messages and the final reward.

An episode ends when the environment reports it done, or at `max_turns`.

## Registry

`environment_type` is resolved by `build_environment` in `halo/environments/registry.py`. Call `get_registered_environments()` to list what is available, and `register_environment` to add your own ([Custom Environments](custom.md)).

| `environment_type` | Class | Tools | Default `max_turns` |
|---|---|---|---|
| `react_math` | `ReActEnvironment` | `calculate`, `python` | 10 |
| `react_search` | `ReActEnvironment` | `web_search` | 10 |
| `native_math` | `NativeToolUseEnvironment` | `calculate`, `python` | 10 |
| `native_coding` | `NativeToolUseEnvironment` | `python_repl` | 10 |
| `native_combined` | `NativeToolUseEnvironment` | `calculate`, `python`, `web_search`, file ops | 10 |
| `qa_search` | `NativeToolUseEnvironment` (factory) | `web_search` (+ `python` under `include_python_tools`) | 10 |
| `exam_qa` | `ExamQAEnvironment` | none; `web_search` under `open_book` | 8 |
| `swe` | `SweEnvironment` | `run_code`, `run_bash_command`, workspace file ops | 20 |
| `code_contests` | `CodeContestsEnvironment` | scratchpad test tool, `submit_solution` (+ [`notes`](tasks/code-contests/tools.md#notes) under `notes`) | 15 |
| `codeforces` | `CodeContestsEnvironment` | same, graded by token comparison | 15 |
| `mcp` | `NativeMCPClientEnvironment` | whatever the server advertises | 10 |

The last column is the turn budget the class itself uses, which `max_turns: null` keeps.

Every environment except for the ReAct presets uses native tool calls, so the server needs the `--tool-call-parser` for the model family ([Tool calls](../episodes.md#tool-calls)). The ReAct presets parse the action out of the text.

## Actor runtime

Actors run their environments on the CPU, and they get the environment that the `ray start` daemon runs with, so export what they need before you run `ray start` on each node ([Ray Cluster](../../../infrastructure/ray.md#multi-node)).

| Environment | Actor nodes need |
|---|---|
| `code_contests`, `codeforces`, `swe` | A sandbox backend and a large `TMPDIR` ([Code Execution Sandboxes](sandbox.md)) |
| `react_math`, `native_math`, `native_coding`, closed-book `exam_qa` | Nothing beyond the image (in-process tools) |
| `react_search`, `qa_search`, `native_combined`, open-book `exam_qa` | Outbound network. `SERPER_API_KEY`, `BRAVE_API_KEY`, `TAVILY_API_KEY`, or `KEENABLE_API_KEY` selects a keyed search backend, and otherwise keyless DuckDuckGo is used. `search_backend` selects a backend directly ([QA Benchmarks](tasks/qa-benchmarks.md#configuration)) |
| `mcp` | The preset's launcher on `PATH` (`npx`; `uvx` for `fetch`) and its credential. An SSE server needs only network to `server_url` |

## Configuration

`EnvironmentConfig` (`halo/configs/grpo_environmental.py`) has four top-level fields. Everything else goes in `environment_kwargs`.

```yaml
environment_type: react_math
rewards:
  - source: environment    # the environment's grade in [0, 1], priced weight × grade ^ exponent
max_turns: null            # null keeps the class default

environment_kwargs:
  carry_reasoning: false
  tool_error_penalty: 0.1
```

- `environment_kwargs` can set any other constructor parameter of the resolved class, as long as YAML can spell it. This does not include parameters that take a Python object, nor `mcp`'s custom `server_command`, `server_args` or `server_env` ([From Python](protocols/mcp.md#from-python)). A key that no constructor takes, such as a typo or an option that belongs to a different `environment_type`, raises `TypeError` when the environment is constructed.
- A boolean knob takes YAML `true` or `false`. Any other value raises at construction, including `no` and `off`.
- The ReAct presets refuse `system_prompt` if you set it. `mcp` reads `mcp_server` in its factory, and `native_combined` reads `search_backend` in its own.
- `rewards` reaches the constructor as `reward_terms` ([Reward Terms](../../grpo/rewards/README.md#environment-arm)).

## Common knobs

Every environment accepts these `environment_kwargs`, in addition to the top-level `max_turns` and `rewards` ([Configuration](#configuration)).

| Knob | Default | Effect |
|---|---|---|
| `tool_success_reward` / `tool_error_penalty` | `0.05` / `0.1` (`mcp` pays `0.1`; code contests `0` / `0`) | Paid per successful tool call, charged per failed one, logged as `reward/turn_shaping`. A call a sandbox outage ended is unpriced ([Sandbox faults](sandbox.md#sandbox-faults)) |
| `tool_reward_cap` | `tool_success_reward × max_turns` | The episode cap on successful-call pay, so spamming calls can't out-earn the objective. A closed-book `exam_qa` has no tool to price, so it refuses all three pricing knobs |
| `max_observation_chars` | `16384` | Longer tool observations are truncated; an integer `>= 0`, `0` = no cap |
| `reasoning_effort` | `None` (code contests `medium`) | `low` / `medium` / `high` / `random` CoT steer ([Effort levels](../reasoning.md#effort-levels)) |
| `carry_reasoning` | `false` | Sends the last assistant turn's reasoning back to the engine; vLLM only ([Carried reasoning](../episodes.md#carried-reasoning)) |
| `max_length_cutoff_recoveries` | `null` | Unproductive turns (engine-cut, or no visible content and no tool call) one episode may retry; an integer `>= 0`, `null` = all within `max_turns` ([Unproductive turns](../episodes.md#unproductive-turns)) |
| `requires_answer` | `false`; `true` for code contests, `exam_qa`, `qa_search`, the ReAct presets and [`swe`](tasks/swe.md#reward) (unless judge-only) | The reward grades against the dataset's `answer` column, so a dataset without one is refused at trainer construction; code contests refuse `false` |

Reward and penalty knobs are magnitudes, so they must be ≥ 0, and a negative value raises. A bare
`environment_kwargs:` header with no keys also raises, since it parses as null. Either comment it
out, or list its keys.

## Pages

**Tool protocols**

- [ReAct](protocols/react.md) parses Thought / Action / Observation from plain text.
- [Native Tool-Use](protocols/native-tool-use.md) covers function calling and tool factories; most environments extend it.
- [MCP](protocols/mcp.md) takes its tools from an MCP server.

**Tasks**

- [Code Contests](tasks/code-contests/README.md) grades competitive programming on hidden tests.
- [SWE](tasks/swe.md) gives an agent a persistent workspace.
- [QA Benchmarks](tasks/qa-benchmarks.md) covers `qa_search` and `exam_qa`.

**Infrastructure and authoring**

- [Code Execution Sandboxes](sandbox.md) covers backends, faults and limits.
- [Custom Environments](custom.md) shows how to write, register and test your own.
- [Evaluation](../evaluation.md) runs a model through an environment.
