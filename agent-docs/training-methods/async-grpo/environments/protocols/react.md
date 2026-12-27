# ReAct Environments

The model writes a `Thought:`, then an `Action:` or a `Final Answer:`, and the environment parses the action out of the plain text ([ReAct](https://arxiv.org/abs/2210.03629), `halo/environments/protocols/react.py`).

Serve the model without a tool-call parser, since one would lift the call out of the text and leave no `Action:` line to parse.

The registry names are `react_math` (`calculate`, `python`) and `react_search` (`web_search`), each with a fixed system prompt. The shipped configs are `qwen3.6-35b-a3b-react-math-full-ep4.yaml` and `qwen3.6-35b-a3b-aime-full-ep4.yaml` (AIME 2024), both `react_math` in `examples/grpo/environmental/qwen3_5/vllm/`.

```text
Thought: I need 25 * 4 first.
Action: calculate(expression="25 * 4")
Observation: 100
Final Answer: 110
```

An action's arguments are parsed as a Python call of literals (a triple-quoted `code` argument arrives whole) or, failing that, by a `name=value` pattern. Arguments that neither can parse are bound as none, and a tool with a required argument then refuses the call as a tool error. An `Action:` that is not a call gets the format hint. Neither case is an episode error. Only the first action of a turn runs, and it is read up to the next `Thought:`, `Action:` or `Observation` line, so a second action or a made-up observation after it is ignored.

A line inside a string literal in an action's brackets (`tool_name(...)` or a JSON action's `{...}`) is not read as a label, so a code line such as `answer: int = 4` or `observation = x` does not become the Final Answer or end the action. A line outside any string keeps its label, even if a bracket further on balances a call that is left open. The search for the closing bracket skips brackets and quotes inside a string literal or a `#` comment. A quote or `#` immediately after a letter or digit (as in an unquoted `O'Reilly` or `C#`) does not start a string or comment, but a string prefix (as in the `r` in `r'''`) still opens a string. A call that never closes is read line by line, and so is every call after it, since it is not known where its arguments end.

## Configuration

```yaml
environment_type: react_math

environment_kwargs:
  thought_reward: 0.02
```

| Knob | Default | Effect |
|---|---|---|
| `thought_reward` | `0.02` | Added on a turn that carries a Thought |
| `no_thought_penalty` | `0.05` | Subtracted on a turn that acts or answers without a Thought; `0` disables it, and a turn that neither acts nor answers is free either way |
| `tool_budgets` | `{}` | Per-tool episode caps, `{tool: cap}`; `0` disables a tool, an over-cap call is refused as a tool error |
| `search_backend` | auto | `react_search` only: the `web_search` backend, named and validated as on [`qa_search`](../tasks/qa-benchmarks.md#configuration) |

The [common knobs](../README.md#common-knobs) also apply here, but the native protocol's `no_tool_use_penalty`, `turn_overflow_penalty` and `length_cutoff_penalty` raise a `TypeError`.

## Tools

- `calculate` evaluates one `expression`, which can use restricted arithmetic and math functions.
- `python` is the in-process restricted REPL (imports are blocked). If `HALO_SANDBOX_REPL=1` is set, as `--halo-rollout-backend modal` does, the python tool runs on the [sandbox](../sandbox.md#modal) backend instead.
- `web_search` takes a `query` and an optional `max_results`, which defaults to 5.

## Reward

The grade is 1 when the final answer matches and 0 otherwise. The `environment` term turns it into `reward/objective` ([Reward Terms](../../../grpo/rewards/README.md#environment-arm)).

- Matching is all-or-nothing. It tries an exact match after normalization (`\boxed{}`, bold, answer prefixes) and then a numeric comparison with a 1% relative tolerance, capped at half a unit of the last digit for a gold written as an integer ([`numeric_match`](../tasks/qa-benchmarks.md)).
- If you pass an `answer_validator` `(final_answer, expected) -> bool`, it is used for grading instead and `requires_answer` is cleared ([From Python](#from-python)). Without one, the presets require the `answer` column.
- A validator that raises marks the episode `episode_invalid` and grades it 0.

Per-turn shaping is logged as `reward/turn_shaping`. The Thought adds `+thought_reward` or `-no_thought_penalty`, and the call adds `+tool_success_reward` or `-tool_error_penalty`. Successful calls in one episode can earn at most `tool_reward_cap` in total.

### Refused and unproductive turns

- If an `Action:` names a tool that is not registered, that is a tool error, and the observation lists the tools that do exist. The turn trains only on a negative advantage ([Untrainable turns](../../objective.md#untrainable-turns)).
- If the arguments of an `Action:` do not bind ([Argument binding](native-tool-use.md#argument-binding)), or the tool is over its `tool_budgets` cap, the call is refused and nothing is run. It is charged `tool_error_penalty` and uses no budget. The turn trains only on a negative advantage. If you set a cap of `0`, the tool is disabled, but the turn is still trainable.
- If a call ends on a sandbox fault, the charge is determined by the fault's class and the episode ends ([Sandbox faults](../sandbox.md#sandbox-faults)).
- If a turn is cut or empty, it is not run or graded. It gets a nudge message and is retried ([Unproductive turns](../../episodes.md#unproductive-turns)). The turn trains only on a negative advantage.
- If the text has neither an Action nor a Final Answer, it gets the format hint and the turn is still trainable.

## Dataset

`{"prompt": str | list[dict], "answer": str | number}` is the expected format, and the `answer` column is required (`requires_answer`). Strip any dataset markup from `answer` when you prepare the data ([answer grading](../tasks/qa-benchmarks.md#reward)).

## Evaluation

```bash
python scripts/environments/inference/eval_env.py \
    --env_type react_math --dataset <hf-id-or-dir> --split test \
    --prompt_field prompt --answer_field answer \
    --base_url http://localhost:8000/v1 --model <served-model> --num_examples 20
```

[Evaluation](../../evaluation.md) covers the flags and the `--training_config` contract.

## From Python

`answer_validator` is a callable, so you can only set it from Python. A YAML string raises.

```python
from halo.environments.protocols.react import build_react_math_environment

env = build_react_math_environment(max_turns=10, answer_validator=my_validator)
```

## Related pages

- [Environments](../README.md) holds the registry and the common knobs.
- [Native Tool-Use](native-tool-use.md) covers the function-calling protocol.
- [Async GRPO with Environments](../../README.md) covers the trainer.
