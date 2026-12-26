"""Process-lifetime TCP port reservations for test listeners."""

import atexit
import errno
import socket
from functools import cache


@cache
def _needs_reuse_before_bind() -> bool:
    """Some stacks (including gVisor) record reuse at bind time, unlike Linux."""
    with socket.socket() as held, socket.socket() as listener:
        held.bind(("", 0))
        held.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            listener.bind(held.getsockname())
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE:
                raise
            return True
        return False


def free_port() -> int:
    """Hold a kernel-chosen port for a listener that sets SO_REUSEADDR."""
    early = _needs_reuse_before_bind()
    sock = socket.socket()
    try:
        # Prefer an exclusive bind even on hosts that allow automatic port reuse.
        if early:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("", 0))
        if not early:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        port = sock.getsockname()[1]
    except OSError:
        sock.close()
        raise
    # The bound method keeps the socket alive, including between listener restarts.
    atexit.register(sock.close)
    return port
