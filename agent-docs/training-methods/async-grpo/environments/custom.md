# Custom Environments

To write your own environment, subclass `EnvironmentBase` from `halo/environments/environment_base.py` and implement three methods. You can then either register a factory so the environment can be named in a YAML config, or pass the class directly from Python. The tool accounting (`tools/accounting.py`), turn recovery (`episodes/turn_recovery.py`), effort profiles (`episodes/reasoning_effort.py`) and scoring (`episodes/episode_scoring.py`, `EpisodeGrade`) are already in the base class.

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

When you write your environment, these are the rules:

- `_grade_episode` must return an `EpisodeGrade`. A class that defines `_compute_reward` is refused at construction. See [the Environment arm](../../grpo/rewards/README.md#environment-arm).
    - `objective` is the task grade, in `[0, 1]`. It is weighted by the reward's `environment` term and logged as `reward/objective`.
    - `shaping` is a dict of episode-level terms and their values, like `{"submission": 0.25}`. Each is added as `reward/<name>`. The names must be declared in `SHAPING_COMPONENTS`, or the first episode that is [settled](../../grpo/rewards/README.md#settlement) fails. `objective` and `turn_shaping` are reserved, and no reward term can use one of the declared names.
    - Shaping at the protocol level goes in `_episode_shaping(trajectory) -> dict`.
    - If the grade of an episode has no signal (a grader outage or a null `answer` cell), the episode sets `trajectory.info[EPISODE_INVALID_KEY] = True`, records the reason in `EPISODE_INVALID_REASON_KEY` and grades 0, so it is not included in the group baseline.
- Override `_final_answer`, `_scoring_reference` and `_episode_facts` (with `EPISODE_FACTS`) to control what the `judge` and `reward_model` terms read. See [What a scorer reads](../../grpo/rewards/README.md#what-a-scorer-reads).
- Pass `**kwargs` to `super().__init__`. The base class binds `rewards` (as `reward_terms`), `max_turns` and the [common knobs](README.md#common-knobs). If you pass a keyword that no constructor binds, you get a `TypeError` at construction.
- If you want different defaults, set them on the class (`DEFAULT_MAX_TURNS`, `DEFAULT_TOOL_SUCCESS_REWARD`, `DEFAULT_TOOL_ERROR_PENALTY`, `requires_answer`), not in the factory, so that a `max_turns` in the YAML still takes precedence.
- Build the trajectory through `self._init_trajectory(...)` so that the system turn, the task turn and the context are in the place that the base class expects.
- Route unproductive turns, and never grade them (see [Unproductive turns](../episodes.md#unproductive-turns)):
    - If the engine cut the turn (`context["finish_reason"] in ENGINE_CUT_FINISH_REASONS`, see `halo/inference/response.py`), call `self._recover_length_cutoff(trajectory)`. If the turn has no visible content and no tool call, call `self._recover_empty_turn(trajectory)`. Both of these send a nudge message and retry, within `max_turns` and the shared `max_length_cutoff_recoveries` cap.
    - Declare `LENGTH_CUTOFF_NUDGE` and `EMPTY_TURN_NUDGE`, otherwise the base class raises `NotImplementedError` when it first encounters such a turn. If a nudge mentions the reasoning, you also need to declare a `<NAME>_NO_REASONING` version in the same class, because a parent class's is never used. This no-reasoning version is sent after a turn that carried no reasoning.
    - If the turn was cut off due to the token cap, the unfinished tool calls are in `context[CUT_TOOL_CALLS_KEY]`, not `context["tool_calls"]`. Never execute them. Pass `in_tool_call=bool(context.get(CUT_TOOL_CALLS_KEY))` to `_recover_length_cutoff`, so the turn is counted in `episode/length_cutoff_in_call_turns` and gets `LENGTH_CUTOFF_IN_CALL_NUDGE` (or the plain nudge if it is not set).
    - A native-protocol environment that has no tools sends the `TOOLLESS_*` nudges, which ask for the final answer. If you are subclassing, and you use your own wording, you must declare these too.
- If you need to reject more than the base checks when `rollout_thinking: false`, extend `reject_settings_without_thinking` ([Thinking off](../reasoning.md#thinking-off)).
- If your environment's steps are I/O-bound, subclass `AsyncEnvironmentBase` and override `_reset_single_async` and `_step_single_async`. In `_release_episode`, which is called by `cleanup` after every episode, including error and timeout paths, free any resources you are holding per episode.
- If you have your own backend, extend `verify_backend` to probe it and also call `super()`. That way, a bad URL fails the launch, instead of failing every episode.

## Register it

```python
from halo.environments.registry import register_environment

register_environment("guess", lambda env_config: GuessEnvironment(**env_config))
```

- If your factory ignores `env_config`, it silently drops every key you pass in `environment_kwargs`, so pass along all of `env_config`.
- A training run looks up `environment_type` in the factories registered in the training process, and then gives the factory it finds to every Ray actor, because an actor's own registry contains only the built-ins. Register the name in a wrapper and run the stock script from inside it, then launch the wrapper in place of the stock script (`torchrun --nproc_per_node=N train_guess.py <config.yaml>`):

  ```python
  import guess_env  # calls register_environment("guess", ...)
  from halo.entrypoints.script import with_distributed_teardown
  from scripts.training.grpo.environmental import main

  with_distributed_teardown(main)()
  ```

  Ray copies what the wrapper itself defines. Everything defined in a module is pickled as an import of that module, and that includes a factory defined there, the environment class and any function the factory reaches. Each of those modules must import on every node, the same as for `environment_cls`. If an actor cannot import one, the pool fails to start and the error names that module.
- The eval scripts build the environment in their own process, so it is enough for the wrapper to import your module ([Test it](#test-it)).
- From Python, you can skip the registry and pass the class itself. The class then travels to the actors: `DistributedAsyncEnvironmentalGRPOTrainer(..., environment_cls=GuessEnvironment, environment_kwargs={...})`.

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

- Calls are bound against the declared parameters before the handler is run, and a call that fails to bind is refused as a tool error, which does not count against the tool budget ([Argument binding](protocols/native-tool-use.md#argument-binding)). A tool with no declared parameters is called with its arguments as given.
- If the handler raises, the call fails and incurs `tool_error_penalty`. Return a string for a legitimate negative answer.
- A sandbox-backed handler raises the sandbox fault instead ([Sandbox faults](sandbox.md#sandbox-faults)).

## Trainable trajectory shape

To get one row per assistant turn from the engine's sampled ids ([Training rows](../objective.md#training-rows)), your environment must:

- Let `step()` append the assistant turn. That is the only place you have access to the sampled ids, logprobs and reasoning. If you append an assistant message yourself, the whole trajectory falls back to re-tokenization, so you train on text the policy never emitted.
- Have a result message for every advertised tool call. If your environment runs fewer tool calls than the model is allowed to request, set `max_tool_calls_per_turn`.
- Return the tool output as a `Message.tool(content, tool_call_id, name)`, or as an `Observation: …` user turn if you are using a text protocol. The loss mask is derived from spans and not from the message roles.
- Keep the `tool_calls` renderable. If the chat template cannot render the trajectory, or its turn spans cannot be located, the trajectory is dropped as a masked row.
- Only rewrite earlier turns in `observation_view`, and declare that you do so. That view is what both the engine's prompt and the trainer's per-turn render read. If you rewrite earlier turns in it, you have to set `rewrites_history_in_view = True` as well ([Single-row fallback](../objective.md#single-row-fallback)). The single re-tokenized row renders the turns that the base view's later requests show (`shown_messages`), so you also have to set the flag if your view shows a different set of turns, whether it shows a turn that the base view omits ([Unproductive turns](../episodes.md#unproductive-turns)) or omits a turn that the base view shows.

You can override `rollout_metrics(trajectory) -> dict[str, float]` to log per-episode diagnostics. Merge the result of `super().rollout_metrics(trajectory)` into yours. The keys are logged under their full path (`outcome/*`, `episode/*`). If you set a string value for a slice name in `trajectory.info["slices"]` (`{"language": "cpp"}`), the `episode/*` keys are split as `<slice>/<value>/*` (see [Logged metrics](../monitoring.md#logged-metrics)).

## Dataset

```python
{"prompt": str | list[dict], "answer": Any, "difficulty": "hard"}
```

- `answer` and the columns that the script names in `context_fields` are what reach `reset()` and `step()` in `context`, and the rest are dropped. If a `context_fields` entry (or a renamed `answer_field`) names a column that does not exist, the run raises at startup.
- In a two-player game, put the seat in a column named in `context_fields`. All the rows in a group share it, so the whole group plays the same seat and the first-mover advantage does not affect the comparison within the group.
- `_grade_episode` uses the context from `reset()`, overlaid with the keys of the closing step, so a `step()` context that carries only turn metadata still grades against the row's `answer`.
- Set `requires_answer = True` to have the trainer refuse a dataset without `answer`. It defaults to `False`, and you can override it per run in `environment_kwargs`.
- A list-valued prompt only gets through to your environment as its last `user` message, so any framing has to live in the system prompt of your environment: `system_prompt` on the protocol classes, or `_init_trajectory(system_prompt=...)` on your own.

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
