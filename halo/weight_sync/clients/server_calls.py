"""A blocking server call run on a background thread, joined later, and the wait over several at once."""

import logging
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import Any

import requests

logger = logging.getLogger(__name__)

_TIMEOUTS = (TimeoutError, requests.exceptions.Timeout)


def map_concurrently(fn: Callable[..., Any], *iterables: Any, max_workers: int | None = None) -> list[Any]:
    """``fn`` over ``iterables`` (as :func:`map`), one thread per item up to ``max_workers``, in input
    order and stopping at the shortest iterable; the first failure raises once all finish."""
    items = list(zip(*iterables, strict=False))
    if not items:
        return []
    workers = len(items) if max_workers is None else min(len(items), max_workers)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        return list(executor.map(lambda args: fn(*args), items))


@contextmanager
def announced_wait(server: str, what: str, bound_s: float) -> Iterator[None]:
    """Say which server a bounded wait is on, for what and for how long, once at its start, and once more if the
    block ends in a timeout; a wait that ends early says nothing further. The timeout is re-raised."""
    logger.info(f"Waiting on {server} for {what}, for at most {bound_s:.0f}s")
    try:
        yield
    except _TIMEOUTS:
        logger.warning(f"Gave up waiting on {server} for {what} after {bound_s:.0f}s")
        raise


def wait_announced(call: "AsyncCall", server: str, what: str, bound_s: float) -> None:
    """Join ``call`` for at most ``bound_s`` under :func:`announced_wait`. A call still running after the join or
    ended in a timeout has expired and is logged once; it is left running, and no error is raised."""
    try:
        with announced_wait(server, what, bound_s):
            call.join(bound_s)
            if call.is_alive():
                raise TimeoutError(what)
            if isinstance(call.error, _TIMEOUTS):
                raise call.error
    except _TIMEOUTS:
        pass


class AsyncCall:
    def __init__(self, fn, name: str = "server call"):
        self.error: Exception | None = None
        self.result = None
        self.name = name
        self._ended = False
        self._wakers: list[threading.Event] = []
        self._wakers_lock = threading.Lock()
        self._thread = threading.Thread(target=self._run, args=(fn,), daemon=True)
        self._thread.start()

    def _run(self, fn):
        try:
            self.result = fn()
        except Exception as e:
            self.error = e
        finally:
            with self._wakers_lock:
                self._ended = True
                wakers, self._wakers = self._wakers, []
            for waker in wakers:
                waker.set()

    @property
    def ended(self) -> bool:
        """Whether the call returned or raised; its result and error are set by then."""
        return self._ended

    def wake_on_end(self, waker: threading.Event) -> None:
        """Set ``waker`` once the call ends, at once if it has."""
        with self._wakers_lock:
            if not self._ended:
                self._wakers.append(waker)
                return
        waker.set()

    def is_alive(self) -> bool:
        return self._thread.is_alive()

    def wait(self, timeout: float):
        """Join within ``timeout`` seconds, re-raising the call's error; a call still running raises TimeoutError."""
        self._thread.join(timeout=timeout)
        if self._thread.is_alive():  # join() returns without signalling a timeout
            raise TimeoutError(f"{self.name} still blocked after {timeout:.0f}s — server wedged?")
        if self.error:
            raise self.error

    def join(self, grace: float) -> "AsyncCall":
        """Wait up to ``grace`` seconds for a call still in flight once the local side failed, which may yet
        record the server's own rejection or hand back a resource only this handle holds."""
        self._thread.join(timeout=grace)
        return self


def wait_for_calls(calls: list[AsyncCall], timeout: float) -> None:
    """Block until every call returned, raising as soon as one fails: the halves of a group formation, or a chunk's
    declare and its send, complete only together, and a serial join would park once the other side failed. Woken by
    each call's end, so a chunk pays no polling period."""
    deadline = time.monotonic() + timeout
    ended = threading.Event()
    for call in calls:
        call.wake_on_end(ended)
    while True:
        # Cleared before the reads, so an end between them still wakes the wait below.
        ended.clear()
        # Read ahead of the errors: a call sets its error before it ends, so one that fails between the reads raises.
        done = all(call.ended for call in calls)
        for call in calls:
            if call.error is not None:
                raise call.error
        if done:
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            blocked = ", ".join(call.name for call in calls if not call.ended)
            raise TimeoutError(f"Weight-sync calls still blocked after {timeout:.0f}s: {blocked}")
        ended.wait(remaining)
