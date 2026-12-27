# SWE Environment

`SweEnvironment` (`halo/environments/tasks/coding/swe.py`, registry name `swe`) trains an edit-run-test loop over a workspace that persists across turns. It uses native tool calls, so the server needs the family's tool-call parser ([Tool calls](../../episodes.md#tool-calls)).

- No third-party agent scaffold is wired in (SWE-agent, mini-SWE-agent, OpenHands, opencode), so the model gets only the tools below.
- Each episode gets its own sandbox session, so one instance serves concurrent rollouts.
- No shipped recipe targets `swe`; start from `examples/grpo/environmental/environmental-grpo-template.yaml`.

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

- `run_code` compiles the program if needed and runs it in the workspace; stdout is the output.
- `run_bash_command` runs one `bash` command in the workspace under the same `code_timeout`.
    - A zero exit returns stdout only, or `Code executed successfully (no output)` if there is none. The command needs `2>&1` to capture diagnostics.
    - A non-zero exit is reported as an ordinary observation, not a tool error. It starts with `Error:` and the killing signal or the tail of stderr, followed by stdout.
- `write_file` writes a file that later turns and `run_code` see.
- `read_file` reads one back, and a missing file returns a message and is counted as a successful
  call.
- `list_files` lists the workspace, optionally filtered by a path prefix.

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

`swe` [warns](../sandbox.md#confinement) when built on a backend that does not confine the program: `local`, `baseten`, `bubblewrap` with `allow_network`, or `daytona` with `network_block_all: false`. For untrusted code or shell, use `bubblewrap` without network, `remote`, `modal` or `daytona` with its network blocked.

## Reward

An episode that never completed grades 0. A completed one is graded by the first that applies:

1. If you pass a `test_function` to the constructor, it returns the verdict, 1 or 0. If it raises, the episode is graded 0 and marked invalid, so it is excluded from the group baseline.
2. Otherwise, the row's `validator` callable decides, or if there isn't one, the row's `answer` is matched against the final reply (exact match, then numeric). The workspace is never inspected. A null `answer` cell makes the episode invalid.

There is no completion fallback:

- Without a `test_function`, `requires_answer` defaults on: the trainer and `eval_env.py` refuse a dataset with no `answer` column, and the playground refuses an empty Expected Answer box.
- `requires_answer: false` without a `test_function` raises at construction.
- A row with neither an `answer` nor a `validator` raises at grading.
- A judge-only reward (no `environment` term) takes no grade from the environment, so it needs neither an `answer` nor a `test_function`, and a null `answer` or a raising `test_function` does not void anything.

The `environment` term weights the grade, logged as `reward/objective` ([Reward Terms](../../../grpo/rewards/README.md#environment-arm)). The native protocol's shaping is added on top ([Native Tool-Use → Reward](../protocols/native-tool-use.md#reward)).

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
