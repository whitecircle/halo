# Custom Environments

Subclass `EnvironmentBase` (`halo/environments/environment_base.py`) and implement three methods. Then either register a factory so the environment can be named in YAML, or pass the class directly from Python. The base class provides tool accounting (`tools/accounting.py`), turn recovery (`episodes/turn_recovery.py`), effort profiles (`episodes/reasoning_effort.py`) and scoring (`episodes/episode_scoring.py`, `EpisodeGrade`).

```python
from halo.environments.environment_base import EnvironmentBase
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import StepOutcome

class GuessEnvironment(EnvironmentBase):
    DEFAULT_MAX_TURNS = 6
    requires_answer = True          # the grade reads context["answer"]

    def _reset_single(self, prompt, context=None):
        expected = (context or {}).get("answer")
        return self._init_trajectory(prompt, context, extra_info={"expected": expected})

    def _step_single(self, trajectory, action, context=None):
        done = "Final Answer:" in action
        trajectory.info["completed"] = done
        return StepOutcome(trajectory=trajectory, reward=0.0, done=done, truncated=False, info={})

    def _grade_episode(self, trajectory, context=None):
        expected = trajectory.info.get("expected")
        answered = expected is not None and str(expected) in trajectory.messages[-1].content
        return EpisodeGrade(1.0 if answered else 0.0)
```

Follow these rules:

- `_grade_episode` returns an `EpisodeGrade`; a class that defines `_compute_reward` is refused at construction ([Environment arm](../../grpo/rewards/README.md#environment-arm)).
    - `objective` is the task grade in `[0, 1]`, weighted by the reward's `environment` term (`reward/objective`).
    - `shaping` maps episode-level terms to values (`{"submission": 0.25}`), each added as `reward/<name>`. Declare the names in `SHAPING_COMPONENTS`, or the first [settled](../../grpo/rewards/README.md#settlement) episode fails. `objective` and `turn_shaping` are reserved, and no reward term may reuse a declared name.
    - Protocol-level shaping goes in `_episode_shaping(trajectory) -> dict`.
    - An episode whose grade carries no signal (a grader outage, a null `answer` cell) sets `trajectory.info[EPISODE_INVALID_KEY] = True`, records its cause under `EPISODE_INVALID_REASON_KEY` and grades 0, so it leaves the group baseline.
- Override `_final_answer`, `_scoring_reference` and `_episode_facts` (with `EPISODE_FACTS`) to control what `judge` and `reward_model` terms read ([What a scorer reads](../../grpo/rewards/README.md#what-a-scorer-reads)).
- Pass `**kwargs` to `super().__init__`, where the base binds `rewards` (as `reward_terms`), `max_turns` and the [common knobs](README.md#common-knobs). Passing a keyword no constructor binds raises `TypeError` at construction.
- If you want different defaults, set them on the class (`DEFAULT_MAX_TURNS`, `DEFAULT_TOOL_SUCCESS_REWARD`, `DEFAULT_TOOL_ERROR_PENALTY`, `requires_answer`), not in the factory, so a YAML `max_turns` still wins.
- Build the trajectory through `self._init_trajectory(...)` so the system turn, the task turn and the context land where
  the base class expects them.
- Route an unproductive turn, never grade it ([Unproductive turns](../episodes.md#unproductive-turns)).
    - If the engine cut the turn (`context["finish_reason"] in ENGINE_CUT_FINISH_REASONS`, see `halo/inference/response.py`), call `self._recover_length_cutoff(trajectory)`. If the turn has no visible content and no tool call, call `self._recover_empty_turn(trajectory)`. Both send a nudge message and retry, within `max_turns` and the shared `max_length_cutoff_recoveries` cap.
    - Declare `LENGTH_CUTOFF_NUDGE` and `EMPTY_TURN_NUDGE`, otherwise the base class raises `NotImplementedError` on the first such turn. If a nudge mentions the reasoning, also declare a `<NAME>_NO_REASONING` version in the same class, since a parent's is never used. The no-reasoning version is sent after a turn that carried no reasoning.
    - After a token-cap cut, the unfinished tool calls arrive under `context[CUT_TOOL_CALLS_KEY]`, not `context["tool_calls"]`. Never execute them. Pass `in_tool_call=bool(context.get(CUT_TOOL_CALLS_KEY))` to `_recover_length_cutoff` so the turn counts under `episode/length_cutoff_in_call_turns` and gets `LENGTH_CUTOFF_IN_CALL_NUDGE` (the plain nudge if unset).
    - A native-protocol environment with no tools sends the `TOOLLESS_*` nudges, which ask for the final answer. A subclass with its own wording declares those too.
- If your environment needs to reject more than the base checks in a `rollout_thinking: false` run, extend `reject_settings_without_thinking` ([Thinking off](../reasoning.md#thinking-off)).
- For I/O-bound steps, subclass `AsyncEnvironmentBase` and override `_reset_single_async` and `_step_single_async`. Free per-episode resources in `_release_episode`, which `cleanup` calls after every episode, error and timeout paths included.
- If you have your own backend, extend `verify_backend` to probe it, and call `super()`, so that a bad URL fails the
  launch instead of every episode.

## Register it

```python
from halo.environments.registry import register_environment

register_environment("guess", lambda env_config: GuessEnvironment(**env_config))
```

- If your factory ignores `env_config`, it silently drops every key you pass in `environment_kwargs`, so
  forward the whole of `env_config`.
- A training run resolves `environment_type` against the factories registered in the training process, and sends the factory it finds to each Ray actor, since an actor's own registry holds only the built-ins. Register the name in a wrapper and run the stock script from it, then launch the wrapper in place of the stock script (`torchrun --nproc_per_node=N train_guess.py <config.yaml>`):

  ```python
  import guess_env  # calls register_environment("guess", ...)
  from halo.entrypoints.script import with_distributed_teardown
  from scripts.training.grpo.environmental import main

  with_distributed_teardown(main)()
  ```

  Ray copies what the wrapper itself defines and pickles everything defined in a module as an import of that module, including a factory defined there, the environment class and any function the factory reaches. Each of those modules must import on every node, the same as for `environment_cls`. If an actor cannot import one, the pool fails to start and the error names that module.
- The eval scripts build the environment in their own process, so a module their wrapper imports is enough ([Test it](#test-it)).
- From Python, skip the registry and pass the class, which itself travels to the actors: `DistributedAsyncEnvironmentalGRPOTrainer(..., environment_cls=GuessEnvironment, environment_kwargs={...})`.

## A custom tool

```python
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter

registry = NativeToolRegistry().register(NativeTool(
    name="lookup",
    description="Look up a record by id",
    parameters=[ToolParameter(name="record_id", type="string", description="Record id")],
    handler=lookup_record,          # called as lookup_record(record_id="...")
))
```

Pass the registry as `NativeToolUseEnvironment(tool_registry=registry, ...)`.

- Calls are bound against the declared parameters before the handler runs; a refused call is a tool error that does not count against the tool budget ([Argument binding](protocols/native-tool-use.md#argument-binding)). A tool with no declared parameters takes its arguments as given.
- If a handler raises, the call fails and `tool_error_penalty` is charged. Return a string for a legitimate negative
  answer.
- A sandbox-backed handler raises its sandbox fault instead ([Sandbox faults](sandbox.md#sandbox-faults)).

## Trainable trajectory shape

To build one row per assistant turn from the engine's sampled ids ([Training rows](../objective.md#training-rows)), the trainer requires the following of your environment:

- Let `step()` append the assistant turn. It is the only place that has the sampled ids, logprobs and reasoning. If you append an assistant message yourself, the whole trajectory falls back to re-tokenization, so you train on text the policy never emitted.
- Make sure every advertised tool call has a result message, and set `max_tool_calls_per_turn` if the environment executes fewer calls than the model may request.
- Return tool output as a `Message.tool(content, tool_call_id, name)`, or as an `Observation: …` user turn if you are using a text protocol. The loss mask is derived from spans, not from the message roles.
- Keep `tool_calls` renderable. If the chat template cannot render a trajectory, or its turn spans cannot be located, that trajectory is dropped as a masked row.
- Rewrite earlier turns only in `observation_view`, and declare it. The engine's prompt and the trainer's per-turn render both read `observation_view`. If your view rewrites earlier turns, set `rewrites_history_in_view = True` alongside it ([Single-row fallback](../objective.md#single-row-fallback)). The single re-tokenized row renders the turns the base view's later requests show (`shown_messages`), so if your view shows other turns, set the flag too, whether it keeps a turn the base view leaves out ([Unproductive turns](../episodes.md#unproductive-turns)) or leaves out a turn the base view keeps.

Override `rollout_metrics(trajectory) -> dict[str, float]` to log per-episode diagnostics, and merge `super().rollout_metrics(trajectory)` into the result. Keys are logged under their full paths (`outcome/*`, `episode/*`). If you set a string under a slice name in `trajectory.info["slices"]` (`{"language": "cpp"}`), the `episode/*` keys are split as `<slice>/<value>/*` ([Logged metrics](../monitoring.md#logged-metrics)).

## Dataset

```python
{"prompt": str | list[dict], "answer": Any, "difficulty": "hard"}
```

- `answer` and the columns the script names in `context_fields` reach `reset()` and `step()` in `context`, and the rest are dropped. If a `context_fields` entry (or a renamed `answer_field`) names a column that does not exist, it raises at startup.
- In a two-player game, put the seat in a column named in `context_fields`. A group's rows share it, so the whole group plays one seat and the first-mover advantage does not affect the comparison within the group.
- `_grade_episode` reads the context from `reset()`, overlaid with the keys of the closing step, so a `step()` context carrying only turn metadata still grades against the row's `answer`.
- `requires_answer = True` makes the trainer refuse a dataset without `answer` (default `False`; per-run override in `environment_kwargs`).
- A list-valued prompt only reaches your environment as its last `user` message, so the framing has to live in the system prompt of your environment (`system_prompt` on the protocol classes, or `_init_trajectory(system_prompt=...)` on your own).

## Test it

Write a CPU test in the shape of `tests/cpu/environments/test_environments.py`:

```python
import pytest

from halo.configs.grpo_environmental import EnvironmentConfig
from halo.environments.registry import register_environment, build_environment

def test_guess_env_grades_a_correct_answer(isolated_registry):
    register_environment("guess", lambda c: GuessEnvironment(**c))
    env = build_environment("guess", EnvironmentConfig(environment_type="guess").to_env_config())

    ids, _ = env.reset(["What is 2 + 2?"], [{"answer": "4"}])
    step = env.step(ids, ["Final Answer: 4"], [{}])[0]
    assert step.done
    assert step.trajectory.total_reward == 1.0   # reward/objective 1.0 + reward/turn_shaping 0.0

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
```

- The `isolated_registry` fixture unregisters the name afterwards. Run with `pytest tests/cpu/environments -m cpu`.
- With an external reward term, call `env.settle(ids)` before reading the reward.

Then run it end to end against a served model:

```bash
python scripts/environments/inference/eval_env.py \
    --env_type guess --dataset <hf-id-or-dir> --split test \
    --base_url http://localhost:8000/v1 --model <served-model> \
    --num_examples 5 --save_trajectories /tmp/guess.jsonl
```

The script resolves `--env_type` through the same registry, so call its `main()` from a wrapper that imports your module first.

## Related pages

- [Environments](README.md) holds the registry, the common knobs and the actor runtime.
- [Native Tool-Use](protocols/native-tool-use.md) is the protocol most environments extend.
- [Async GRPO with Environments](../README.md) covers the trainer and its dataset surface.
