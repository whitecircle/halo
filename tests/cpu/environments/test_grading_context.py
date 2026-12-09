#!/usr/bin/env python
"""Step-level turn metadata must never shadow episode grading inputs stored at reset."""

import pytest

from halo.environments.episodes.episode_keys import COMPLETED_KEY, CONTEXT_KEY, REWARD_COMPONENTS_KEY
from halo.environments.episodes.messages import Trajectory
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.protocols.react import ReActEnvironment
from halo.environments.sandbox.base import SandboxExecutor
from halo.environments.sandbox.results import SandboxResult
from halo.environments.tasks.coding.swe import SweEnvironment
from halo.environments.tools.definitions import NativeToolRegistry

_TURN_METADATA = {"token_ids": [8], "token_logprobs": [-0.1], "finish_reason": "stop"}


class _StubSandbox(SandboxExecutor):
    def open_session(self):  # pragma: no cover
        raise NotImplementedError

    def run(self, code, *, stdin="", timeout=15.0, language="python", files=None):  # pragma: no cover
        return SandboxResult(stdout="", returncode=0)


def _native_env() -> NativeToolUseEnvironment:
    return NativeToolUseEnvironment(tool_registry=NativeToolRegistry(), max_turns=4)


def _react_env() -> ReActEnvironment:
    return ReActEnvironment(tool_registry=NativeToolRegistry(), max_turns=4)


def _swe_env() -> SweEnvironment:
    return SweEnvironment(sandbox=_StubSandbox(), max_turns=4)


@pytest.mark.parametrize(
    ("build_env", "wrong_action", "right_action"),
    [
        (_native_env, "WRONG", "Ada"),
        (_react_env, "Thought: done\nFinal Answer: WRONG", "Thought: done\nFinal Answer: Ada"),
        (_swe_env, "WRONG", "Ada"),
    ],
    ids=["native_tool_use", "react", "swe"],
)
def test_step_metadata_does_not_shadow_reset_answer(build_env, wrong_action, right_action):
    env = build_env()
    wrong_ids, _ = env.reset(["Who wrote the first algorithm?"], [{"answer": "Ada"}])
    wrong_step = env.step(wrong_ids, [wrong_action], [dict(_TURN_METADATA)])[0]
    assert wrong_step.done
    assert wrong_step.trajectory.episode_invalid is False
    assert wrong_step.trajectory.info[REWARD_COMPONENTS_KEY]["reward/objective"] == pytest.approx(0.0)

    right_ids, _ = env.reset(["Who wrote the first algorithm?"], [{"answer": "Ada"}])
    right_step = env.step(right_ids, [right_action], [dict(_TURN_METADATA)])[0]
    assert right_step.done
    assert right_step.trajectory.episode_invalid is False
    assert right_step.trajectory.info[REWARD_COMPONENTS_KEY]["reward/objective"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("build_env", "action"),
    [
        (_native_env, "anything"),
        (_react_env, "Thought: done\nFinal Answer: anything"),
        (_swe_env, "anything"),
    ],
    ids=["native_tool_use", "react", "swe"],
)
def test_step_metadata_preserves_null_answer_invalidation(build_env, action):
    env = build_env()
    ids, _ = env.reset(["task"], [{"answer": None}])
    step = env.step(ids, [action], [dict(_TURN_METADATA)])[0]
    assert step.done
    assert step.trajectory.episode_invalid is True
    assert step.trajectory.info[REWARD_COMPONENTS_KEY]["reward/objective"] == pytest.approx(0.0)


def test_explicit_step_answer_override_takes_precedence_over_reset_context():
    env = _native_env()
    ids, _ = env.reset(["task"], [{"answer": "Old"}])
    step = env.step(ids, ["New"], [{**_TURN_METADATA, "answer": "New"}])[0]
    assert step.done
    assert step.trajectory.total_reward == pytest.approx(1.0)

    ids_wrong, _ = env.reset(["task"], [{"answer": "Old"}])
    step_wrong = env.step(ids_wrong, ["Old"], [{**_TURN_METADATA, "answer": "New"}])[0]
    assert step_wrong.done
    assert step_wrong.trajectory.total_reward == pytest.approx(0.0)


def test_direct_grade_episode_call_merges_step_metadata_with_reset_context():
    env = _native_env()
    traj = Trajectory(info={COMPLETED_KEY: True, "final_response": "WRONG", CONTEXT_KEY: {"answer": "Ada"}})
    assert env._grade_episode(traj, dict(_TURN_METADATA)).objective == 0.0
    assert env._grade_episode(traj, {**_TURN_METADATA, "answer": "WRONG"}).objective == 1.0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
