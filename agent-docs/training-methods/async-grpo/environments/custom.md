# Custom Environments

Subclass `EnvironmentBase` (`halo/environments/environment_base.py`) and implement three methods, then register a factory for YAML or pass the class from Python. The base composes the tool accounting (`tools/accounting.py`), turn recovery (`episodes/turn_recovery.py`), effort profiles (`episodes/reasoning_effort.py`) and scoring (`episodes/episode_scoring.py`, `EpisodeGrade`) your class inherits.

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

Rules that bite:

- `_grade_episode` returns an `EpisodeGrade`; a class that defines `_compute_reward` is refused at construction ([Environment arm](../../grpo/rewards/README.md#environment-arm)).
    - `objective` is the task grade in `[0, 1]`, weighted by the reward's `environment` term (`reward/objective`).
    - `shaping` maps episode-level terms to values (`{"submission": 0.25}`), each added as `reward/<name>`. Declare the names in `SHAPING_COMPONENTS`, or the first [settled](../../grpo/rewards/README.md#settlement) episode fails. `objective` and `turn_shaping` are reserved, and no reward term may reuse a declared name.
    - Protocol-level shaping goes in `_episode_shaping(trajectory) -> dict`.
    - An episode whose grade carries no signal (a grader outage, a null `answer` cell) sets `trajectory.info[EPISODE_INVALID_KEY] = True`, its cause under `EPISODE_INVALID_REASON_KEY`, and grades 0, so it leaves the group baseline.
- Override `_final_answer`, `_scoring_reference` and `_episode_facts` (with `EPISODE_FACTS`) to hand `judge` and `reward_model` terms what to read ([What a scorer reads](../../grpo/rewards/README.md#what-a-scorer-reads)).
- Forward `**kwargs` to `super().__init__`. The base binds `rewards` (as `reward_terms`), `max_turns` and the [common knobs](README.md#common-knobs); a keyword no constructor binds raises `TypeError` at construction.
- Declare differing defaults on the class (`DEFAULT_MAX_TURNS`, `DEFAULT_TOOL_SUCCESS_REWARD`, `DEFAULT_TOOL_ERROR_PENALTY`, `requires_answer`), not in the factory, so a YAML `max_turns` still wins.
- Build through `self._init_trajectory(...)`, so the system turn, the task turn and the context land where the base expects them.
- Route an unproductive turn, never grade it ([Unproductive turns](../episodes.md#unproductive-turns)).
    - An engine cut arrives with `context["finish_reason"] in ENGINE_CUT_FINISH_REASONS` (`halo/inference/response.py`): call `self._recover_length_cutoff(trajectory)`. A turn with neither visible content nor a tool call: call `self._recover_empty_turn(trajectory)`. Both nudge and retry within `max_turns` and the shared `max_length_cutoff_recoveries` cap.
    - Declare `LENGTH_CUTOFF_NUDGE` and `EMPTY_TURN_NUDGE`, or the base raises `NotImplementedError` on the first such turn. A nudge that names the reasoning declares its `<NAME>_NO_REASONING` wording in the same class (a parent's is never taken), sent after a turn that carried none.
    - A token-cap cut's unfinished tool calls arrive under `context[CUT_TOOL_CALLS_KEY]`, not `context["tool_calls"]`; never execute them. Pass `in_tool_call=bool(context.get(CUT_TOOL_CALLS_KEY))` to `_recover_length_cutoff` so the turn counts under `episode/length_cutoff_in_call_turns` and gets `LENGTH_CUTOFF_IN_CALL_NUDGE` (the plain nudge if unset).
    - A native-protocol environment with no tools sends the `TOOLLESS_*` nudges, which ask for the final answer. A subclass with its own wording declares those too.
- An environment that needs more of a `rollout_thinking: false` run than the base checks extends `reject_settings_without_thinking` ([Thinking off](../reasoning.md#thinking-off)).
- For I/O-bound steps, subclass `AsyncEnvironmentBase` and override `_reset_single_async` / `_step_single_async`; free per-episode resources in `_release_episode`, which `cleanup` calls after every episode, error and timeout paths included.
- Extend `verify_backend` to probe your own backend, and call `super()`, so a bad URL fails the launch instead of every episode.

## Register it

```python
from halo.environments.registry import register_environment

register_environment("guess", lambda env_config: GuessEnvironment(**env_config))
```

- Forward the whole `env_config`: a factory that ignores it drops every `environment_kwargs` key silently.
- A training run resolves `environment_type` against the factories registered in the training process and sends the factory it finds to each Ray actor, since an actor's own registry holds only the built-ins. Register the name in a wrapper that then runs the stock script, and launch the wrapper in its place (`torchrun --nproc_per_node=N train_guess.py <config.yaml>`):

  ```python
  import guess_env  # calls register_environment("guess", ...)
  from halo.entrypoints.script import with_distributed_teardown
  from scripts.training.grpo.environmental import main

  with_distributed_teardown(main)()
  ```

  Ray copies what the wrapper itself defines and pickles everything that lives in a module as an import of that module: a factory defined there, the environment class, any function the factory reaches. Each of those modules must import on every node, as for `environment_cls`; an actor that cannot import one fails the pool's start with that module's name.
- The eval scripts build the environment in their own process, so a module their wrapper imports is enough ([Test it](#test-it)).
- From Python, skip the registry: `DistributedAsyncEnvironmentalGRPOTrainer(..., environment_cls=GuessEnvironment, environment_kwargs={...})`; the class itself travels to the actors.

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
- A handler that raises fails the call and charges `tool_error_penalty`. Return a string for a legitimate negative answer.
- A sandbox-backed handler raises its sandbox fault instead ([Sandbox faults](sandbox.md#sandbox-faults)).

## Trainable trajectory shape

The trainer builds one row per assistant turn from the engine's sampled ids ([Training rows](../objective.md#training-rows)). Five rules keep that possible:

- Let `step()` append the assistant turn. Only it carries the sampled ids, logprobs and reasoning. One hand-appended assistant message sends the whole trajectory to a re-tokenization fallback that trains text the policy never emitted.
- Give every advertised tool call a result message. Set `max_tool_calls_per_turn` when the environment executes fewer calls than the model may request.
- Return tool output as a message: `Message.tool(content, tool_call_id, name)`, or an `Observation: …` user turn for a text protocol. The loss mask comes from spans, not roles.
- Keep `tool_calls` renderable. A trajectory the chat template cannot render, or whose turn spans cannot be located, is dropped as a masked row.
- Rewrite earlier turns only in `observation_view`, and say so. The engine's prompt and the trainer's per-turn render both read it; one that rewrites earlier turns sets `rewrites_history_in_view = True` with it ([Single-row fallback](../objective.md#single-row-fallback)). The single re-tokenized row renders the turns the base view's later requests show (`shown_messages`), so a view that shows other turns, keeping one the base leaves out ([Unproductive turns](../episodes.md#unproductive-turns)) or leaving out one it keeps, sets the flag too.

To log per-episode diagnostics, override `rollout_metrics(trajectory) -> dict[str, float]` and merge `super().rollout_metrics(trajectory)`; keys log under their full paths (`outcome/*`, `episode/*`). A string stamped under a slice name in `trajectory.info["slices"]` (`{"language": "cpp"}`) splits the `episode/*` keys as `<slice>/<value>/*` ([Logged metrics](../monitoring.md#logged-metrics)).

## Dataset

```python
{"prompt": str | list[dict], "answer": Any, "difficulty": "hard"}
```

- `answer` and the columns named in the script's `context_fields` reach `reset()` / `step()` in `context`; other columns are dropped. A `context_fields` entry (or a renamed `answer_field`) that names no column raises at startup.
- In a two-player game, make the seat a column named in `context_fields`. The rows of a group share it, so the whole group plays one seat and the first mover's edge stays out of the comparison inside the group.
- `_grade_episode` reads the context from `reset()` with the closing step's keys over it, so a `step()` context holding only turn metadata still grades against the row's `answer`.
- `requires_answer = True` makes the trainer refuse a dataset without `answer` (default `False`; per-run override in `environment_kwargs`).
- A list-valued prompt reaches the environment as its last `user` message only, so put framing in the environment's system prompt (`system_prompt` on the protocol classes; `_init_trajectory(system_prompt=...)` on your own).

## Test it

A CPU test, in the shape of `tests/cpu/environments/test_environments.py`:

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
