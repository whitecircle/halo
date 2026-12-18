# ReAct Environments

The model writes a `Thought:`, then an `Action:` or a `Final Answer:`, and the environment parses the action out of the plain text ([ReAct](https://arxiv.org/abs/2210.03629), `halo/environments/protocols/react.py`).

Serve the model **without** a tool-call parser, since one would lift the call out of the text and leave no `Action:` line to parse.

Registry names, each with a fixed system prompt: `react_math` (`calculate`, `python`) and `react_search` (`web_search`). Shipped configs: `qwen3.6-35b-a3b-react-math-full-ep4.yaml` and `qwen3.6-35b-a3b-aime-full-ep4.yaml` (AIME 2024), both `react_math` in `examples/grpo/environmental/qwen3_5/vllm/`.

```text
Thought: I need 25 * 4 first.
Action: calculate(expression="25 * 4")
Observation: 100
Final Answer: 110
```

An action's arguments are read as a Python call of literals (a triple-quoted `code` argument arrives whole), else by a `name=value` pattern. Arguments neither reads bind as none, which a tool with a required argument refuses as a tool error. An `Action:` that spells no call gets the format hint. Neither is an episode error. One action runs per turn: the first, read up to the next `Thought:`, `Action:` or `Observation` line, so a second action or a made-up observation after it is ignored.

A line inside a string literal in an action's brackets, `tool_name(...)` or a JSON action's `{...}`, is not read as a label. So a code line such as `answer: int = 4` or `observation = x` neither becomes the Final Answer nor ends the action, while a line outside any string keeps its label even where a bracket further on balances a call left open. Brackets and quotes inside a string literal or a `#` comment are skipped when the closing bracket is found, and a quote or `#` right after a letter or digit, as in an unquoted `O'Reilly` or `C#`, starts neither, though a string prefix such as the `r` of `r'''` still opens a string. A call that never closes is read line by line, and so is every call after it, since where its arguments end is unknown.

## Configuration

```yaml
environment_type: react_math

environment_kwargs:
  thought_reward: 0.02
```

| Knob | Default | Effect |
|---|---|---|
| `thought_reward` | `0.02` | Added on a turn that carries a Thought |
| `no_thought_penalty` | `0.05` | Subtracted on a turn that acts or answers with no Thought; `0` turns it off, and a turn doing neither is free either way |
| `tool_budgets` | `{}` | Per-tool episode caps, `{tool: cap}`; `0` disables a tool, an over-cap call is refused as a tool error |
| `search_backend` | auto | `react_search` only: the `web_search` backend, named and validated as on [`qa_search`](../tasks/qa-benchmarks.md#configuration) |

The [common knobs](../README.md#common-knobs) apply too. The native protocol's `no_tool_use_penalty`, `turn_overflow_penalty` and `length_cutoff_penalty` raise `TypeError` here.

## Tools

- `calculate` evaluates one `expression` of restricted arithmetic and math functions.
- `python` is the in-process restricted REPL, with imports blocked. With `HALO_SANDBOX_REPL=1`, which `--halo-rollout-backend modal` sets, it runs on the [sandbox](../sandbox.md#modal) backend instead.
- `web_search` takes a `query` and an optional `max_results` (default 5).

## Reward

The grade is 1 when the final answer matches and 0 otherwise. The `environment` term turns it into `reward/objective` ([Reward Terms](../../../grpo/rewards/README.md#environment-arm)).

- Matching is all-or-nothing: exact match after normalization (`\boxed{}`, bold, answer prefixes), then a numeric compare at 1% relative tolerance, capped at half a unit of the last digit for a gold written as an integer ([`numeric_match`](../tasks/qa-benchmarks.md)).
- An `answer_validator` `(final_answer, expected) -> bool` grades instead wherever one is passed, and clears `requires_answer` ([From Python](#from-python)). Without one the presets require the `answer` column.
- A validator that raises marks the episode `episode_invalid` and grades it 0.

Per-turn shaping, logged as `reward/turn_shaping`: `+thought_reward` or `-no_thought_penalty` for the Thought, and `+tool_success_reward` / `-tool_error_penalty` for the call. An episode's successful calls earn at most `tool_reward_cap` together.

### Refused and unproductive turns

- An `Action:` naming an unregistered tool is a tool error whose observation lists the real tools; the turn trains only on a negative advantage ([Untrainable turns](../../objective.md#untrainable-turns)).
- An `Action:` whose arguments do not bind ([Argument binding](native-tool-use.md#argument-binding)) or past its `tool_budgets` cap is refused unrun: `tool_error_penalty`, no budget spent, and the turn trains only on a negative advantage. A cap of `0` disables the tool, and its turn stays trainable.
- A call that ends on a sandbox fault is booked by its class and ends the episode ([Sandbox faults](../sandbox.md#sandbox-faults)).
- A cut or empty turn is neither executed nor graded. It is nudged and retried ([Unproductive turns](../../episodes.md#unproductive-turns)) and trains only on a negative advantage.
- Text with neither an Action nor a Final Answer gets the format hint and stays trainable.

## Dataset

`{"prompt": str | list[dict], "answer": str | number}`; the `answer` column is required (`requires_answer`). Strip dataset markup from `answer` during preparation ([answer grading](../tasks/qa-benchmarks.md#reward)).

## Evaluation

```bash
python scripts/environments/inference/eval_env.py \
    --env_type react_math --dataset <hf-id-or-dir> --split test \
    --prompt_field prompt --answer_field answer \
    --base_url http://localhost:8000/v1 --model <served-model> --num_examples 20
```

Flags and the `--training_config` contract: [Evaluation](../../evaluation.md).

## From Python

`answer_validator` is a callable, so only the Python path sets it; a YAML string raises:

```python
from halo.environments.protocols.react import build_react_math_environment

env = build_react_math_environment(max_turns=10, answer_validator=my_validator)
```

## Related pages

- [Environments](../README.md) holds the registry and the common knobs.
- [Native Tool-Use](native-tool-use.md) covers the function-calling protocol.
- [Async GRPO with Environments](../../README.md) covers the trainer.
