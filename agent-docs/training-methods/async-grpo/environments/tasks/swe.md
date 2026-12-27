# SWE Environment

`SweEnvironment` (`halo/environments/tasks/coding/swe.py`, registry name `swe`) trains an edit-run-test loop over a workspace that is kept across turns. It uses native tool calls, so the server must have the tool-call parser of the model family ([Tool calls](../../episodes.md#tool-calls)).

- The model only gets the tools below, because no third-party agent scaffold is wired in (SWE-agent, mini-SWE-agent, OpenHands, opencode).
- Each episode gets its own sandbox session, so a single instance can serve concurrent rollouts.
- There is no shipped recipe that targets `swe`. Start from `examples/grpo/environmental/environmental-grpo-template.yaml`.

## Configuration

```yaml
environment_type: swe
max_turns: 20
environment_kwargs:
  language: python
  code_timeout: 15.0
```

| Knob | Default | Effect |
|---|---|---|
| `language` | `python` | What `run_code` runs; `cpp` and `c` need a compiling backend |
| `code_timeout` | `15.0` s | Wall-clock cap per `run_code` / `run_bash_command` call; finite, above 0 |
| `sandbox_backend` / `sandbox_url` | unset | Else `HALO_SANDBOX_BACKEND` / `HALO_SANDBOX_URL`, then local |

The class's own budget ([registry](../README.md#registry)) is the default for `max_turns`, and the reward knobs are those of the [native protocol](../protocols/native-tool-use.md#configuration).

## Tools

- `run_code` compiles the program if needed and runs it in the workspace. Its stdout is the output.
- `run_bash_command` runs a single `bash` command in the workspace, under the same `code_timeout`.
    - If the command exits with zero, only its stdout is returned, or `Code executed successfully (no output)` if there is none. The command needs to have `2>&1` in it to capture diagnostics.
    - If it exits with a non-zero code, that is reported as an ordinary observation, not a tool error. It starts with `Error:`, followed by the signal that killed the command or the tail of stderr, and then stdout.
- `write_file` writes a file that later turns and `run_code` can see.
- `read_file` reads a file back. A missing file returns a message and is counted as a successful call.
- `list_files` lists the files in the workspace, optionally filtered by a path prefix.

A sandbox fault on any tool ends the episode ([Sandbox faults](../sandbox.md#sandbox-faults)).

### Isolation

Code runs in a `SandboxExecutor` subprocess with imports and the standard library ([Choosing a backend](../sandbox.md#choosing-a-backend)).

| Backend | Confinement | Files a command creates |
|---|---|---|
| `local` | rlimits only; network and host filesystem (other episodes' workspaces included) open | Persist in the workspace |
| `bubblewrap` | Confined without `allow_network` | Persist in the workspace |
| `remote` | Confined | Not kept: a run sees only what `write_file` wrote |
| `modal` | Confined | Persist in the workspace while its sandbox lives |
| `baseten` | rlimits in a microVM; outbound network open | Persist in the workspace while its sandbox lives |
| `daytona` | Confined unless `network_block_all: false` | Persist in the workspace while its sandbox lives |

For untrusted code or shell, use `bubblewrap` without network, `remote`, `modal`, or `daytona` with its network blocked. The backends that do not confine the program are `local`, `baseten`, `bubblewrap` with `allow_network`, and `daytona` with `network_block_all: false`. `swe` [warns](../sandbox.md#confinement) when it is built on one of them.

## Reward

An episode that never completed gets a grade of 0. For a completed one, the first of these that applies gives the grade:

1. If you passed a `test_function` to the constructor, it returns the verdict, either 1 or 0. If it raises, the episode is graded 0 and marked invalid, meaning that it is excluded from the group baseline.
2. Otherwise, the `validator` callable from the row is used, or if there is none, the `answer` from the row is matched against the final reply (first by exact match, then by numeric match). The workspace is never inspected. If the `answer` cell is null, the episode is invalid.

There is no completion fallback:

- If you do not provide a `test_function`, `requires_answer` is on by default. The trainer and `eval_env.py` then refuse a dataset that has no `answer` column, and the playground refuses an empty Expected Answer box.
- If you set `requires_answer: false` without a `test_function`, construction raises.
- If a row has no `answer` and no `validator`, it raises at grading.
- If your reward is judge-only (no `environment` term), it takes no grade from the environment. You don't need an `answer` or a `test_function` then, and a null `answer` or a raising `test_function` does not void anything.

The grade is weighted by the `environment` term of the reward and logged as `reward/objective` ([Reward Terms](../../../grpo/rewards/README.md#environment-arm)). The shaping from the native protocol is added on top ([Native Tool-Use → Reward](../protocols/native-tool-use.md#reward)).

## Dataset

`{"prompt": ..., "answer": ...}`; the `answer` column is optional only under a `test_function` or a judge-only reward ([Reward](#reward)).

## Evaluation

```bash
python scripts/environments/inference/eval_env.py --env_type swe \
    --dataset <hub-id-or-dir> --base_url http://localhost:8000/v1 \
    --model <served-name> --num_examples 20
```

[Evaluation](../../evaluation.md) covers the flags and the `--training_config` contract.

## From Python

`test_function` grades the finished trajectory and `extra_tools` is a registry that is merged in. Because they are Python objects, the constructor is the only way to set them. A `test_function` that is not a callable, including a YAML string, raises.

```python
env = SweEnvironment(language="python", test_function=my_test_fn, extra_tools=my_tools)
```

## Related pages

- [Code Execution Sandboxes](../sandbox.md) covers backends, languages and limits.
- [Code Contests](code-contests/README.md) covers hidden-test grading.
