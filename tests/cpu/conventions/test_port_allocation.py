#!/usr/bin/env python
"""Test port reservations against competing binds and both TCPStore backends."""

import errno
import socket
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from threading import Barrier

import pytest
import torch.distributed as dist

from tests.common import ports
from tests.common.ports import free_port


@pytest.mark.parametrize("early", [False, True])
def test_bind_order(monkeypatch, early):
    """Only enable reuse before the kernel picks a port on stacks that require it."""
    binds = []

    class Probe(socket.socket):
        def bind(self, address):
            binds.append((address, self.getsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR)))
            super().bind(address)

    monkeypatch.setattr(ports, "_needs_reuse_before_bind", lambda: early)
    monkeypatch.setattr(socket, "socket", Probe)
    free_port()
    assert binds == [(("", 0), early)]


def _assert_held(port, host="127.0.0.1"):
    with socket.socket() as other, pytest.raises(OSError) as exc:
        other.bind((host, port))
    assert exc.value.errno == errno.EADDRINUSE


def test_concurrent_workers_hold_distinct_ports():
    """Every reservation must still exclude a plain bind after the last draw."""
    start = Barrier(4, timeout=10)
    draws = 4

    def reserve():
        start.wait()
        return [free_port() for _ in range(draws)]

    with ThreadPoolExecutor(max_workers=start.parties) as workers:
        batches = [workers.submit(reserve) for _ in range(start.parties)]
        held = {port for batch in batches for port in batch.result()}

    assert len(held) == start.parties * draws
    for port in held:
        _assert_held(port)


def test_reservation_does_not_accept_connections():
    port = free_port()
    with socket.socket() as client:
        client.settimeout(5)
        assert client.connect_ex(("127.0.0.1", port)) == errno.ECONNREFUSED


def test_port_stays_held_between_listeners():
    port = free_port()
    for _ in range(2):
        with socket.socket() as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(("", port))
            listener.listen()
        _assert_held(port, host="")


def test_draw_skips_both_ends_of_a_live_connection():
    """After the listener closes, the accepted connection still uses the reserved port."""
    port = free_port()
    with socket.socket() as client:
        client.settimeout(5)
        with socket.create_server(("127.0.0.1", port)) as listener:
            listener.settimeout(5)
            client.connect(listener.getsockname())
            peer, _ = listener.accept()

        with peer:
            assert free_port() not in {port, client.getsockname()[1]}
            _assert_held(port)


@pytest.mark.parametrize("use_libuv", [False, True])
def test_tcpstore_binds_held_port(use_libuv):
    port = free_port()
    store = dist.TCPStore(
        "127.0.0.1", port, world_size=1, is_master=True, timeout=timedelta(seconds=5), use_libuv=use_libuv
    )
    assert store.port == port
    assert store.add("counter", 1) == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
