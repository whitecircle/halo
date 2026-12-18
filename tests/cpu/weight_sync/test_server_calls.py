#!/usr/bin/env python
"""``AsyncCall`` joins within the bound its caller names, so the join takes no default that could silently apply
another call's bound; a call still running past it raises. A wait over several calls ends at the last call's end or the
first failure, and lets no failure pass as an end."""

import threading

import pytest

from halo.weight_sync.clients.server_calls import AsyncCall, wait_for_calls


def test_a_wait_names_its_own_bound():
    call = AsyncCall(lambda: 1, name="probe")
    with pytest.raises(TypeError):
        call.wait()
    call.wait(timeout=5)
    assert call.result == 1


def test_a_call_still_running_past_its_bound_raises_and_an_error_is_reraised():
    release = threading.Event()
    blocked = AsyncCall(release.wait, name="/update_weights")
    with pytest.raises(TimeoutError, match="/update_weights still blocked after 0s"):
        blocked.wait(timeout=0.05)
    release.set()

    def fail():
        raise RuntimeError("engine rejected the chunk")

    with pytest.raises(RuntimeError, match="engine rejected the chunk"):
        AsyncCall(fail).wait(timeout=5)


def test_a_wait_is_woken_by_the_last_call_ending_not_by_its_deadline():
    """Every chunk of a sync waits here, so a wait that slept to its deadline would stall the sync for that long."""
    release = threading.Event()
    calls = [AsyncCall(release.wait, name="declare"), AsyncCall(lambda: None, name="send")]
    waiter = AsyncCall(lambda: wait_for_calls(calls, timeout=3600), name="wait")

    release.set()

    assert not waiter.join(30).is_alive(), "the wait slept on after its last call ended"
    assert waiter.error is None


class _FailsBetweenTheReads:
    """A call that records its failure and ends while the wait is between its reads of the call."""

    name = "/update_weights"

    def __init__(self):
        self.error = None

    @property
    def ended(self) -> bool:
        self.error = RuntimeError("engine rejected the chunk")
        return True

    def wake_on_end(self, waker: threading.Event) -> None:
        waker.set()


def test_a_call_that_fails_as_the_wait_reads_it_is_raised_not_taken_as_done():
    """A refusal taken as done counts a chunk the engine never loaded as landed, and the sync closes as complete."""
    with pytest.raises(RuntimeError, match="engine rejected the chunk"):
        wait_for_calls([_FailsBetweenTheReads()], timeout=5)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
