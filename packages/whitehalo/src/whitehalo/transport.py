"""Low-level transports: pooled ``AF_UNIX`` ``h11`` client and ``niquests`` HTTP/3 + HTTP/2 + Happy Eyeballs client."""

from __future__ import annotations

import socket
import time
from collections.abc import MutableMapping, Sequence
from pathlib import Path

import h11
import msgspec
import niquests
from niquests.adapters import HTTPAdapter

from whitehalo.errors import (
    DockerApiError,
    DockerNotRunningError,
    DockerPermissionDeniedError,
    ServerUnreachableError,
)


class HeaderEntry(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """Typed HTTP header name/value pair."""

    name: str
    value: str


class HttpResponse(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """Normalized HTTP response returned by both Unix and TCP/QUIC transports."""

    status_code: int
    headers: tuple[HeaderEntry, ...]
    body: bytes
    http_version: str
    elapsed_ms: float

    def header(self, name: str) -> str | None:
        """Case-insensitive lookup for the first matching response header."""
        target = name.lower()
        for entry in self.headers:
            if entry.name.lower() == target:
                return entry.value
        return None


class SocketTuning(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """TCP socket tuning parameters applied to outgoing network connections."""

    tcp_nodelay: bool = True
    keepalive: bool = True
    keepidle_seconds: int = 30
    keepintvl_seconds: int = 10
    keepcnt: int = 3
    user_timeout_ms: int = 15_000
    fastopen: bool = True


DEFAULT_SOCKET_TUNING = SocketTuning()


def build_tcp_socket_options(tuning: SocketTuning = DEFAULT_SOCKET_TUNING) -> list[tuple[int, int, int]]:
    """Build portable ``(level, optname, value)`` tuples for ``urllib3-future`` / ``setsockopt``."""
    options: list[tuple[int, int, int]] = []
    if tuning.tcp_nodelay:
        options.append((socket.IPPROTO_TCP, socket.TCP_NODELAY, 1))
    if tuning.keepalive:
        options.append((socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1))
        tcp_keepidle = getattr(socket, "TCP_KEEPIDLE", None)
        if isinstance(tcp_keepidle, int):
            options.append((socket.IPPROTO_TCP, tcp_keepidle, tuning.keepidle_seconds))
        tcp_keepintvl = getattr(socket, "TCP_KEEPINTVL", None)
        if isinstance(tcp_keepintvl, int):
            options.append((socket.IPPROTO_TCP, tcp_keepintvl, tuning.keepintvl_seconds))
        tcp_keepcnt = getattr(socket, "TCP_KEEPCNT", None)
        if isinstance(tcp_keepcnt, int):
            options.append((socket.IPPROTO_TCP, tcp_keepcnt, tuning.keepcnt))
    if tuning.user_timeout_ms > 0:
        tcp_user_timeout = getattr(socket, "TCP_USER_TIMEOUT", None)
        if isinstance(tcp_user_timeout, int):
            options.append((socket.IPPROTO_TCP, tcp_user_timeout, tuning.user_timeout_ms))
    if tuning.fastopen:
        tcp_fastopen = getattr(socket, "TCP_FASTOPEN_CONNECT", None)
        if isinstance(tcp_fastopen, int):
            options.append((socket.IPPROTO_TCP, tcp_fastopen, 1))
    return options


def _protocol_label(raw_version: object) -> str:
    """Normalize urllib3-future / niquests HTTP version integers into canonical labels."""
    if raw_version == 30:
        return "h3"
    if raw_version == 20:
        return "h2"
    if raw_version == 11:
        return "http/1.1"
    if raw_version == 10:
        return "http/1.0"
    return str(raw_version) if raw_version is not None else "unknown"


class UnixHttpTransport:
    """Persistent keep-alive HTTP/1.1 client over an ``AF_UNIX`` socket via ``h11``."""

    def __init__(self, socket_path: Path, *, timeout_seconds: float = 5.0) -> None:
        self._socket_path = socket_path
        self._timeout_seconds = timeout_seconds
        self._sock: socket.socket | None = None
        self._conn: h11.Connection | None = None

    @property
    def socket_path(self) -> Path:
        """Path to the local Unix domain socket."""
        return self._socket_path

    def close(self) -> None:
        """Close the underlying Unix socket if open."""
        if self._sock is not None:
            try:
                self._sock.close()
            finally:
                self._sock = None
                self._conn = None

    def __enter__(self) -> UnixHttpTransport:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _connect(self, timeout_seconds: float) -> tuple[socket.socket, h11.Connection]:
        if self._sock is not None and self._conn is not None and self._conn.our_state is h11.IDLE:
            self._sock.settimeout(timeout_seconds)
            return self._sock, self._conn
        self.close()
        af_unix = getattr(socket, "AF_UNIX", None)
        if not isinstance(af_unix, int):
            raise DockerNotRunningError("Unix domain sockets are not supported on this platform.")
        sock = socket.socket(af_unix, socket.SOCK_STREAM)
        sock.settimeout(timeout_seconds)
        try:
            sock.connect(str(self._socket_path))
        except PermissionError as exc:
            sock.close()
            raise DockerPermissionDeniedError(
                f"Permission denied connecting to Docker socket {self._socket_path}: {exc}"
            ) from exc
        except (FileNotFoundError, ConnectionRefusedError, TimeoutError, OSError) as exc:
            sock.close()
            raise DockerNotRunningError(f"Cannot reach Docker daemon at {self._socket_path}: {exc}") from exc
        conn = h11.Connection(h11.CLIENT)
        self._sock = sock
        self._conn = conn
        return sock, conn

    def request(
        self,
        method: str,
        target: str,
        *,
        headers: Sequence[HeaderEntry] = (),
        body: bytes = b"",
        timeout_seconds: float | None = None,
    ) -> HttpResponse:
        """Send one HTTP/1.1 request over the pooled Unix socket, retrying idempotent reads once on stale sockets."""
        effective_timeout = self._timeout_seconds if timeout_seconds is None else timeout_seconds
        reused = self._sock is not None
        idempotent = method.upper() in ("GET", "HEAD")
        try:
            return self._exchange(method, target, headers=headers, body=body, timeout_seconds=effective_timeout)
        except (h11.RemoteProtocolError, BrokenPipeError, ConnectionResetError) as exc:
            self.close()
            if not reused or not idempotent:
                raise DockerNotRunningError(f"Docker daemon closed connection on {self._socket_path}: {exc}") from exc
            try:
                return self._exchange(method, target, headers=headers, body=body, timeout_seconds=effective_timeout)
            except (h11.RemoteProtocolError, BrokenPipeError, ConnectionResetError) as retry_exc:
                self.close()
                raise DockerNotRunningError(
                    f"Docker daemon closed connection on {self._socket_path}: {retry_exc}"
                ) from retry_exc

    def _exchange(
        self,
        method: str,
        target: str,
        *,
        headers: Sequence[HeaderEntry],
        body: bytes,
        timeout_seconds: float,
    ) -> HttpResponse:
        started = time.perf_counter()
        sock, conn = self._connect(timeout_seconds)
        wire_headers: list[tuple[str, str]] = [("Host", "docker")]
        for entry in headers:
            wire_headers.append((entry.name, entry.value))
        if body:
            wire_headers.append(("Content-Length", str(len(body))))

        try:
            payload = conn.send(
                h11.Request(method=method.encode("ascii"), target=target.encode("ascii"), headers=wire_headers)
            )
            if body:
                payload += conn.send(h11.Data(data=body))
            payload += conn.send(h11.EndOfMessage())
            sock.sendall(payload)

            status_code = 0
            resp_headers: list[HeaderEntry] = []
            chunks: list[bytes] = []
            http_version = "http/1.1"

            while True:
                event = conn.next_event()
                if event is h11.NEED_DATA:
                    incoming = sock.recv(65_536)
                    conn.receive_data(incoming)
                    continue
                if isinstance(event, h11.Response):
                    status_code = event.status_code
                    http_version = f"http/{event.http_version.decode('ascii', errors='replace')}"
                    resp_headers = [
                        HeaderEntry(
                            name=raw_k.decode("latin-1"),
                            value=raw_v.decode("latin-1"),
                        )
                        for raw_k, raw_v in event.headers
                    ]
                    continue
                if isinstance(event, h11.Data):
                    chunks.append(bytes(event.data))
                    continue
                if isinstance(event, h11.EndOfMessage):
                    break
        except (h11.RemoteProtocolError, BrokenPipeError, ConnectionResetError):
            self.close()
            raise
        except TimeoutError as exc:
            self.close()
            raise DockerNotRunningError(
                f"Timed out talking to Docker daemon at {self._socket_path} after {timeout_seconds:.1f}s"
            ) from exc
        except PermissionError as exc:
            self.close()
            raise DockerPermissionDeniedError(f"Permission denied on Docker socket {self._socket_path}") from exc
        except OSError as exc:
            self.close()
            raise DockerApiError(f"I/O error on Docker socket {self._socket_path}: {exc}", retryable=True) from exc

        if conn.our_state is h11.DONE and conn.their_state is h11.DONE:
            conn.start_next_cycle()
        else:
            self.close()

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return HttpResponse(
            status_code=status_code,
            headers=tuple(resp_headers),
            body=b"".join(chunks),
            http_version=http_version,
            elapsed_ms=elapsed_ms,
        )


class _TunedHttpAdapter(HTTPAdapter):
    """``niquests`` HTTPAdapter applying kernel-level TCP socket tuning alongside HTTP/3 + Happy Eyeballs."""

    def __init__(
        self,
        *,
        socket_options: Sequence[tuple[int, int, int]],
        pool_connections: int = 16,
        pool_maxsize: int = 32,
        happy_eyeballs: bool = True,
        keepalive_delay: float = 600.0,
        keepalive_idle_window: float = 60.0,
    ) -> None:
        self._socket_options = list(socket_options)
        super().__init__(
            pool_connections=pool_connections,
            pool_maxsize=pool_maxsize,
            happy_eyeballs=happy_eyeballs,
            keepalive_delay=keepalive_delay,
            keepalive_idle_window=keepalive_idle_window,
        )

    def init_poolmanager(
        self,
        connections: int,
        maxsize: int,
        block: bool = False,
        quic_cache_layer: MutableMapping[tuple[str, int], tuple[str, int] | None] | None = None,
        **pool_kwargs: object,
    ) -> None:
        pool_kwargs.setdefault("socket_options", self._socket_options)
        super().init_poolmanager(
            connections,
            maxsize,
            block=block,
            quic_cache_layer=quic_cache_layer,
            **pool_kwargs,
        )


class ModernHttpTransport:
    """HTTP/3 (QUIC) + HTTP/2 + Happy Eyeballs transport backed by ``niquests`` / ``urllib3-future``."""

    def __init__(
        self,
        *,
        timeout_seconds: float = 10.0,
        socket_tuning: SocketTuning = DEFAULT_SOCKET_TUNING,
        multiplexed: bool = True,
        happy_eyeballs: bool = True,
        verify: str | bool | None = None,
        cert: tuple[str, str] | str | None = None,
    ) -> None:
        self._timeout_seconds = timeout_seconds
        self._verify = verify
        self._cert = cert
        self._session = niquests.Session(multiplexed=multiplexed, happy_eyeballs=happy_eyeballs)
        adapter = _TunedHttpAdapter(
            socket_options=build_tcp_socket_options(socket_tuning),
            pool_connections=16,
            pool_maxsize=32,
            happy_eyeballs=happy_eyeballs,
        )
        self._session.mount("https://", adapter)
        self._session.mount("http://", adapter)

    def close(self) -> None:
        """Close pooled HTTP/2 and QUIC connections."""
        self._session.close()

    def __enter__(self) -> ModernHttpTransport:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def request(
        self,
        method: str,
        url: str,
        *,
        headers: Sequence[HeaderEntry] = (),
        body: bytes | None = None,
        timeout_seconds: float | None = None,
        verify: str | bool | None = None,
        cert: tuple[str, str] | str | None = None,
    ) -> HttpResponse:
        """Execute an HTTP request over HTTP/3, HTTP/2, or HTTP/1.1 with Happy Eyeballs and tuned TCP options."""
        effective_timeout = self._timeout_seconds if timeout_seconds is None else timeout_seconds
        effective_verify = self._verify if verify is None else verify
        effective_cert = self._cert if cert is None else cert
        header_map = {entry.name: entry.value for entry in headers}
        started = time.perf_counter()
        try:
            response = self._session.request(
                method=method,
                url=url,
                headers=header_map,
                data=body,
                timeout=effective_timeout,
                verify=effective_verify,
                cert=effective_cert,
            )
            content = response.content if response.content is not None else b""
            status_code = response.status_code if response.status_code is not None else 0
            resp_headers = tuple(HeaderEntry(name=str(k), value=str(v)) for k, v in response.headers.items())
            http_version = _protocol_label(response.http_version)
        except niquests.RequestException as exc:
            raise ServerUnreachableError(f"HTTP request to {url} failed: {exc}") from exc

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return HttpResponse(
            status_code=status_code,
            headers=resp_headers,
            body=content,
            http_version=http_version,
            elapsed_ms=elapsed_ms,
        )
