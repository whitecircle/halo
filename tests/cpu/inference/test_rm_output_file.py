#!/usr/bin/env python
"""The reward-model CLIs' JSONL output: a failed append stops the run, and a re-run resumes over the torn last line or
the zero-byte file an interrupted run leaves."""

import asyncio
import json
import shutil
import sys
import time
import types
from pathlib import Path

import numpy as np
import pytest
from openai.types.chat import ChatCompletionMessage

from halo.entrypoints import reward_scoring
from scripts.inference.reward_model import rejection_sample as rejection_sample_script
from scripts.inference.reward_model import score as score_script
from tests.common.fake_chat_client import RecordingChatClient

_SCRIPTS = {"score": (score_script, "reward_scoring"), "rejection_sample": (rejection_sample_script, "rs")}
_REPLY = types.SimpleNamespace(
    choices=[
        types.SimpleNamespace(message=ChatCompletionMessage(role="assistant", content="answer"), finish_reason="stop")
    ]
)
_COMPLETE_ROW = json.dumps({"id": "p0", "response": "answer", "reward": 0.5}).encode() + b"\n"
# What a killed or out-of-space run leaves: a row cut before its newline, inside an ASCII run or a UTF-8 character
# (the writer keeps non-ASCII text as itself), or no row at all.
_LEFT_BEHIND = {
    "torn-line": _COMPLETE_ROW + b'{"id": "p1", "resp',
    "torn-inside-a-character": _COMPLETE_ROW + '{"id": "p1", "response": "é'.encode()[:-1],
    "zero-byte": b"",
}


class _Endpoint(RecordingChatClient):
    """Answers after yielding to the loop, as a network call does, so generation interleaves with scoring and saving."""

    async def _create(self, **kwargs):
        await asyncio.sleep(0.01)
        return await super()._create(**kwargs)


def _scorer(calls: list, *, lose: Path | None = None, at_call: int = 0, seconds: float = 0.0):
    """A stand-in for ``score_conversations`` with distinct scores, so rejection sampling keeps every row, taking
    ``seconds`` a call. Its ``at_call``-th call deletes the directory ``lose``, so every later append fails as on a full
    disk."""

    def score(tokenizer, model, device, conversations, *args):
        calls.append(len(conversations))
        time.sleep(seconds)
        if len(calls) == at_call:
            shutil.rmtree(lose)
        return np.arange(len(conversations), dtype=float)

    return score


def _stub_run(monkeypatch, tmp_path: Path, script: str, prompt_ids: list[str], scorer) -> Path:
    """Point ``script``'s ``main`` at real prompts, a stand-in endpoint and ``scorer`` for the reward model, one prompt
    at a time; returns the output file the run appends to."""
    _, suffix = _SCRIPTS[script]
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text(
        "".join(json.dumps({"id": i, "prompt": [{"role": "user", "content": "q"}]}) + "\n" for i in prompt_ids),
        encoding="utf-8",
    )
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    monkeypatch.setattr(reward_scoring, "build_openai_client", lambda *a, **k: _Endpoint(_REPLY))
    monkeypatch.setattr(reward_scoring, "load_reward_model", lambda *a, **k: (None, None, None))
    monkeypatch.setattr(reward_scoring, "score_conversations", scorer)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            f"{script}.py",
            "--model",
            "gen-model",
            "--dataset",
            str(prompts),
            "--rm_model_id",
            "org/rm",
            "--output_dir",
            str(output_dir),
            "--max_workers",
            "1",
        ],
    )
    return reward_scoring.build_output_path(str(output_dir), str(prompts), "gen-model", suffix)


@pytest.mark.parametrize("script", list(_SCRIPTS))
def test_a_failed_append_stops_the_run(monkeypatch, tmp_path, script):
    """A full disk or a lost mount fails every later append too: going on would generate and score every remaining
    prompt only to discard it, and score.py, counting the failure as one dropped row, would exit 0."""
    prompt_ids = [f"p{i}" for i in range(6)]
    calls: list = []
    output = _stub_run(monkeypatch, tmp_path, script, prompt_ids, _scorer(calls, lose=tmp_path / "out", at_call=2))
    module, _ = _SCRIPTS[script]

    with pytest.raises(RuntimeError, match="not row-local") as excinfo:
        asyncio.run(module.main())

    assert str(output) in str(excinfo.value)
    assert len(calls) < len(prompt_ids), f"scored {len(calls)} of {len(prompt_ids)} prompts after the failed append"


def test_a_failed_append_stops_the_reward_model_backlog_too(monkeypatch, tmp_path):
    """With every hypothesis generated before the reward model catches up, the backlog would be scored only to be
    discarded: the run stops at the failed append, past at most the call already running."""
    prompt_ids = [f"p{i}" for i in range(8)]
    calls: list = []
    scorer = _scorer(calls, lose=tmp_path / "out", at_call=2, seconds=0.5)
    output = _stub_run(monkeypatch, tmp_path, "rejection_sample", prompt_ids, scorer)

    with pytest.raises(RuntimeError, match="not row-local") as excinfo:
        asyncio.run(rejection_sample_script.main())

    assert str(output) in str(excinfo.value)
    assert len(calls) <= 3, f"scored {len(calls)} of {len(prompt_ids)} prompts though the second append failed"


@pytest.mark.parametrize("left_behind", list(_LEFT_BEHIND))
@pytest.mark.parametrize("script", list(_SCRIPTS))
def test_a_rerun_resumes_over_what_an_interrupted_run_left(monkeypatch, tmp_path, script, left_behind):
    """The complete row is kept, the cut one runs again, and the file stays one JSON object per line: an append
    after the fragment would join the two into a line no reader of the output dataset parses."""
    prompt_ids = ["p0", "p1", "p2"]
    output = _stub_run(monkeypatch, tmp_path, script, prompt_ids, _scorer([]))
    output.write_bytes(_LEFT_BEHIND[left_behind])
    module, _ = _SCRIPTS[script]

    asyncio.run(module.main())

    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert sorted(row["id"] for row in rows) == prompt_ids


def test_a_corrupt_line_with_its_newline_is_refused(tmp_path):
    """Only an unfinished last line is an interrupted append. A complete line that does not parse is damage the output
    dataset would carry into training, so the resume refuses it rather than skipping it."""
    output = tmp_path / "out.jsonl"
    output.write_bytes(_COMPLETE_ROW + b"not json\n" + b'{"id": "p2", "reward": 0.1}\n')

    with pytest.raises(json.JSONDecodeError):
        reward_scoring.load_local_jsonl_resume(output, "id")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
