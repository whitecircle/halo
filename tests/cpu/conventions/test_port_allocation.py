#!/usr/bin/env python
"""Test port reservations against competing binds and both TCPStore backends."""

import errno
import socket
from datetime import timedelta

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


def test_later_draws_leave_earlier_ports_held():
    first = free_port()
    assert free_port() != first
    with socket.socket() as other, pytest.raises(OSError) as exc:
        other.bind(("127.0.0.1", first))
    assert exc.value.errno == errno.EADDRINUSE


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
        with socket.socket() as other, pytest.raises(OSError) as exc:
            other.bind(("", port))
        assert exc.value.errno == errno.EADDRINUSE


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
