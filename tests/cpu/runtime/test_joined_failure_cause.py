#!/usr/bin/env python
"""The rank whose failure a join raises keeps that failure's own cause chain, with the join's verdict as a note:
``datasets`` raises ``DatasetGenerationError`` over the error that names the problem. The peers raise the verdict
alone, as before."""

import datetime
import json
import os
import traceback
from collections.abc import Callable

import pytest
from datasets.exceptions import DatasetGenerationError

from halo.runtime import consensus
from halo.runtime.consensus import barrier_on_exit, store_join_recorded_failure
from tests.common.gloo import run_gloo_ranks

WORLD_SIZE = 2
FAILING_RANK = 1
# A rank that returned instead of joining would reach the next join alone.
PG_TIMEOUT = datetime.timedelta(seconds=30)
WHAT = "Loading dataset late-key.jsonl"
CAST_ERROR = "Couldn't cast array of type struct<role: string, content: string, thinking: string>"
GENERATION_ERROR = "An error occurred while generating the dataset"
REASON = f"DatasetGenerationError: {GENERATION_ERROR}"
VERDICT = f"{WHAT} failed on 1 of {WORLD_SIZE} rank(s) [{FAILING_RANK}]. First (rank {FAILING_RANK}): {REASON}"
STORE_TIMEOUT = "Store coordination 'reject/chain/world' timed out after 4:00:00 waiting for all 2 participants"


def _raise_generation_error() -> None:
    """As ``datasets`` raises it: the cast error naming the extra key is the cause."""
    try:
        raise TypeError(CAST_ERROR)
    except TypeError as cast:
        raise DatasetGenerationError(GENERATION_ERROR) from cast


def _refuse_row() -> None:
    raise ValueError("row 7 has no prompt")


def _raise_while_handling() -> None:
    """No ``from``: the ``KeyError`` rides as the implicit context only."""
    try:
        raise KeyError("prompt")
    except KeyError:
        _refuse_row()


def _barrier_join(body: Callable[[], None]) -> None:
    with barrier_on_exit(WHAT):
        body()


def _store_join(body: Callable[[], None]) -> None:
    failure = None
    try:
        body()
    except BaseException as exc:  # recorded and joined, as the store-joined callers do
        failure = exc
    store_join_recorded_failure("chain", failure, WHAT)


JOINS = {"barrier_on_exit": _barrier_join, "store_join_recorded_failure": _store_join}


def _printed(error: BaseException) -> str:
    return "".join(traceback.format_exception(error))


@pytest.mark.parametrize("join", JOINS.values(), ids=JOINS.keys())
def test_the_failing_rank_keeps_the_cause_its_error_carries(join):
    with pytest.raises(DatasetGenerationError) as raised:
        join(_raise_generation_error)
    assert isinstance(raised.value.__cause__, TypeError), raised.value.__cause__
    printed = _printed(raised.value)
    assert CAST_ERROR in printed, printed
    # Without a process group the verdict is the reason itself.
    assert f"RuntimeError: {REASON}" in printed, printed


@pytest.mark.parametrize("join", JOINS.values(), ids=JOINS.keys())
def test_the_failing_rank_keeps_the_error_it_was_handling(join):
    with pytest.raises(ValueError, match="row 7 has no prompt") as raised:
        join(_raise_while_handling)
    assert isinstance(raised.value.__context__, KeyError), raised.value.__context__
    assert "KeyError: 'prompt'" in _printed(raised.value)


@pytest.mark.parametrize("join", JOINS.values(), ids=JOINS.keys())
def test_a_join_that_breaks_shows_on_the_failing_rank(join, monkeypatch):
    def broken_join(*args, **kwargs):
        raise RuntimeError(STORE_TIMEOUT)

    monkeypatch.setattr(consensus, "reject_across_ranks", broken_join)
    monkeypatch.setattr(consensus, "store_reject_across_ranks", broken_join)
    with pytest.raises(DatasetGenerationError) as raised:
        join(_raise_generation_error)
    printed = _printed(raised.value)
    assert f"RuntimeError: {STORE_TIMEOUT}" in printed and CAST_ERROR in printed, printed


def _outcome(join: Callable[[Callable[[], None]], None], body: Callable[[], None]) -> dict[str, object]:
    try:
        join(body)
    except BaseException as exc:  # recorded per rank: what each rank raises is the subject
        return {
            "type": type(exc).__name__,
            "message": str(exc),
            "cause": type(exc.__cause__).__name__ if exc.__cause__ is not None else None,
            "context": type(exc.__context__).__name__ if exc.__context__ is not None else None,
            "notes": getattr(exc, "__notes__", None),
            "printed": _printed(exc),
        }
    return {"type": None, "message": None, "cause": None, "context": None, "notes": None, "printed": ""}


def _join_outcomes(rank: int, tmp_dir: str) -> None:
    body = _raise_generation_error if rank == FAILING_RANK else lambda: None
    outcomes = {name: _outcome(join, body) for name, join in JOINS.items()}
    with open(os.path.join(tmp_dir, f"outcomes_{rank}.json"), "w") as fh:
        json.dump(outcomes, fh)


@pytest.fixture(scope="module")
def outcomes(tmp_path_factory) -> list[dict[str, dict[str, object]]]:
    tmp_dir = tmp_path_factory.mktemp("joins")
    run_gloo_ranks(_join_outcomes, WORLD_SIZE, str(tmp_dir), pg_timeout=PG_TIMEOUT)
    return [json.loads((tmp_dir / f"outcomes_{rank}.json").read_text()) for rank in range(WORLD_SIZE)]


@pytest.mark.parametrize("join", JOINS)
def test_the_failing_rank_raises_its_own_error_with_its_cause_and_the_verdict(outcomes, join):
    failing = outcomes[FAILING_RANK][join]
    assert (failing["type"], failing["message"], failing["cause"]) == (
        "DatasetGenerationError",
        GENERATION_ERROR,
        "TypeError",
    ), failing
    assert CAST_ERROR in failing["printed"], failing["printed"]
    assert f"RuntimeError: {VERDICT}" in failing["printed"], failing["printed"]


@pytest.mark.parametrize("join", JOINS)
def test_the_peer_raises_the_verdict_alone(outcomes, join):
    peer = outcomes[1 - FAILING_RANK][join]
    raised = {key: peer[key] for key in ("type", "message", "cause", "context", "notes")}
    assert raised == {"type": "RuntimeError", "message": VERDICT, "cause": None, "context": None, "notes": None}
    assert peer["printed"].count("Traceback (most recent call last)") == 1, peer["printed"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
