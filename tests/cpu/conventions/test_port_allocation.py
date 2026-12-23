#!/usr/bin/env python
"""Test port reservations against competing binds and both TCPStore backends."""

import errno
import multiprocessing as mp
import socket
from datetime import timedelta
from pathlib import Path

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


def _reserve(start, results, release):
    start.wait(timeout=60)
    results.put([free_port() for _ in range(4)])
    assert release.wait(timeout=60), "parent did not finish checking the reservations"


def test_concurrent_workers_hold_distinct_ports():
    """Probe every reservation from a third process while both workers still hold their sockets."""
    ctx = mp.get_context("spawn")
    start, results, release = ctx.Barrier(2), ctx.Queue(), ctx.Event()
    workers = [ctx.Process(target=_reserve, args=(start, results, release)) for _ in range(start.parties)]
    try:
        for worker in workers:
            worker.start()
        held = {port for _ in workers for port in results.get(timeout=60)}
        assert len(held) == 8
        for port in held:
            _assert_held(port)
    finally:
        release.set()
        for worker in workers:
            if worker.pid is not None:
                worker.join(timeout=15)
                if worker.is_alive():
                    worker.kill()
                    worker.join()
        results.close()
    assert all(worker.exitcode == 0 for worker in workers)


@pytest.mark.parametrize("floor", [16000, 32768])
def test_reservations_follow_kernel_range(floor):
    """Run once per container range without changing the host's network settings."""
    low, high = map(int, Path("/proc/sys/net/ipv4/ip_local_port_range").read_text().split())
    if low != floor:
        pytest.skip(f"needs a network namespace with ephemeral ports starting at {floor}, got {low}")
    port = free_port()
    assert low <= port <= high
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


def test_draw_skips_time_wait():
    """The active closer has no reservation. Only TIME_WAIT excludes a bind after both ends close."""
    with socket.create_server(("127.0.0.1", 0)) as listener, socket.socket() as client:
        listener.settimeout(5)
        client.settimeout(5)
        client.connect(listener.getsockname())
        port = client.getsockname()[1]
        peer, _ = listener.accept()
        with peer:
            peer.settimeout(5)
            client.shutdown(socket.SHUT_WR)
            assert peer.recv(1) == b""
            peer.shutdown(socket.SHUT_WR)
            assert client.recv(1) == b""
    _assert_held(port)
    reserved = free_port()
    assert reserved != port
    _assert_held(reserved)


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
