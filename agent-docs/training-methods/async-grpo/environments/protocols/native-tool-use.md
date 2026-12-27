# Native Tool-Use Environments

`NativeToolUseEnvironment` (`halo/environments/protocols/native_tool_use.py`) runs the OpenAI/vLLM function-calling protocol. The environment advertises tool schemas, the server's `--tool-call-parser` extracts the calls, and each result returns as a `tool` message.

You must serve the model with the right parser for its family. The trainer refuses a server that has no parser, and raises if the parser is the wrong one ([Tool calls](../../episodes.md#tool-calls)).

There are three presets: `native_math` (`calculate`, `python`), `native_coding` (`python_repl`) and `native_combined` (math, python, search and simulated files). `native_combined` takes `search_backend` like [`qa_search`](../tasks/qa-benchmarks.md#configuration). `qa_search`, `exam_qa`, `swe`, `code_contests`, `codeforces` and `mcp` use the same protocol, so this page applies to them too.

## Configuration

```yaml
environment_type: native_math

environment_kwargs:
  max_tool_calls_per_turn: 5
  turn_overflow_penalty: 0.1
```

| Knob | Default | Effect |
|---|---|---|
| `max_tool_calls_per_turn` | `5` | Calls executed per turn, at least 1; extras are dropped from the stored message |
| `no_tool_use_penalty` | `0` | Charged once on an episode that made no tool call |
| `turn_overflow_penalty` | `0` | Charged once on a truncated episode |
| `length_cutoff_penalty` | `0` | Charged per recovered unproductive turn (engine-cut, or neither a tool call nor visible content). The turn that exhausts the recovery cap, or lands on the last turn, pays `turn_overflow_penalty` instead |
| `tool_budgets` | `{}` | Per-tool episode caps, `{tool: cap}`; `0` disables a tool ([Tool budgets](#tool-budgets)). Refused on code contests, which set their tools' budgets with `max_submissions` and `max_test_calls` |
| `system_prompt` | `None` | Prepended as the episode's system turn |

The [common knobs](../README.md#common-knobs) apply too.

## Tools

- `calculate` evaluates one `expression` of restricted arithmetic and math functions.
- `python` and `python_repl` run a Python REPL, in-process and import-free by default.
- `web_search` takes a `query` and an optional `max_results` (default 5).
- `read_file`, `write_file` and `list_files` work on a simulated per-episode file store.

The builders in `halo/environments/tools/toolsets.py` return registries. `build_math_tools`, `build_code_tools`, `build_python_tools`, `build_search_tools`, `build_simulated_file_tools` and `build_combined_tools` do not use a sandbox session, while `build_session_{code,bash,file}_tools` are bound to the episode's persistent [sandbox session](../sandbox.md). You can combine two registries with `NativeToolRegistry.combine(a, b)`. Pass `sandbox=` a `SandboxExecutor` to run code in a real interpreter with imports ([Choosing a backend](../sandbox.md#choosing-a-backend)).

## Reward

The first rule that applies sets the grade:

1. An episode that never completed grades 0.
2. A `validator` callable in the row's context decides, 1 or 0.
3. Otherwise the row's `answer` decides, all-or-nothing (exact match, then numeric). A null `answer` cell grades 0 and marks the episode `episode_invalid`, so it is excluded from the group baseline.
4. Otherwise, completing the episode grades 1 (not under [`swe`](../tasks/swe.md#reward), which has no completion
   fallback).

The reward's `environment` term weights the grade, logged as `reward/objective` ([Reward Terms](../../../grpo/rewards/README.md#environment-arm)). Shaping is added on top:

- Each call adds `+tool_success_reward` or `-tool_error_penalty` to `reward/turn_shaping`, and the successful calls in an episode together earn at most `tool_reward_cap`.
- The three penalties in [Configuration](#configuration) are episode-level and go to `reward/tool_shaping`. Overflow is charged on any truncated episode, including one killed mid-flight, but not on one its driver lost.
- A call that ends on a sandbox fault is charged by the fault's class and ends the episode ([Sandbox faults](../sandbox.md#sandbox-faults)).

### Tool budgets

- A call over its `tool_budgets` cap is refused as a tool error and does not consume budget. The reply is `Error: Not executed: this task's budget for <tool> is spent.`, or the tool's own `budget_message` in place of the text after `Error:`. It does not state the cap or the number of calls remaining.
- A call to a tool capped at `0` gets the same reply. It is a tool error but not a refusal (`ToolDisabled`).

### Argument binding

Every call is checked against the tool's schema before it runs or spends budget (`halo/environments/tools/definitions.py`). A call that fails is refused as a tool error and never ends the episode:

- `Error: <tool>: unknown argument '<name>'; its arguments are …`
- `Error: <tool>: missing a required argument: '<name>'`
- `Error: <tool>: code must be a string, got list` means the call passed a list or object for a `string` parameter. A number or boolean in that position is treated as its Python string (`5` as `5`, `true` as `True`), and a null is treated as the argument being omitted.
- `Error: <tool>: <name> must be one of …, got …` means the value is outside the parameter's `enum`.
- ``Error: <tool>: not run — the stdin argument ends with a stray `</stdin>` tag, …`` means a `string` value ends, past trailing whitespace, with its own parameter's closing tag. The check runs only on a parameter declared with `refuse_closing_tag` (code contests' `code` and `stdin`), where such a tag is the call's own markup leaked into the value. The tag is accepted elsewhere in a value, and so are another parameter's tag and any value of a parameter that does not opt in, such as an MCP tool's.

Unparseable `arguments` (neither JSON nor a Python literal) bind as none. An MCP property with no top-level `type` takes any value. A call to a tool that does not exist gets an observation listing the real tools.

### Untrainable turns

Three kinds of turn earn nothing and train only on a negative advantage ([Untrainable turns](../../objective.md#untrainable-turns)):

- a turn the engine cut at its token cap;
- a turn with neither a tool call nor visible content (a stop inside its reasoning);
- a turn whose every call was unknown or refused without running: arguments that do not bind, a spent `tool_budgets` cap, or its handler's `ToolCallRefused`.

A cut or empty turn gets a nudge message and a retry, within one shared cap ([Unproductive turns](../../episodes.md#unproductive-turns)). A tool call salvaged from a cut turn is never executed, but it is kept on the turn for a judge to see ([What a judge reads](../../../grpo/rewards/judge.md#what-a-judge-reads)). If the engine's parser returns the unfinished call (vLLM's `qwen3_xml` does), the nudge says the call ran past the length limit.

## Dataset

`{"prompt": str | list[dict], "answer": Any}`.

- For the native presets, `answer` is optional. If there isn't one, every completed episode grades 1. Subclasses that only grade against the answer require it ([`requires_answer`](../README.md#common-knobs)).
- Any extra columns in the dataset only reach the environment if you list them in the training script's `context_fields`.

## Evaluation

```bash
python scripts/environments/inference/eval_env.py \
    --env_type native_math --dataset <hf-id-or-dir> --split test \
    --prompt_field prompt --answer_field answer \
    --base_url http://localhost:8000/v1 --model <served-model> --num_examples 20
```

The endpoint must have tool calling enabled. For the flags and the `--training_config` contract, see
[Evaluation](../../evaluation.md).

## From Python

A custom tool set goes through the constructor ([A custom tool](../custom.md#a-custom-tool)):

```python
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.tools.toolsets import build_combined_tools

env = NativeToolUseEnvironment(tool_registry=build_combined_tools(), max_turns=10)
```

Use `AsyncNativeToolUseEnvironment` when your tools are I/O-bound, since it runs a turn's tool calls
concurrently.
