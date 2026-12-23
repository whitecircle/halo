"""Standard-library HTTP/1.1 clients: keep-alive over the engine's ``AF_UNIX`` socket, and TCP or TLS."""

from __future__ import annotations

import base64
import http.client
import socket
import ssl
import time
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from urllib.parse import SplitResult, unquote, urljoin, urlsplit, urlunsplit

import msgspec

from whitehalo.errors import (
    DockerApiError,
    DockerNotRunningError,
    DockerPermissionDeniedError,
    InvalidConfigError,
    ServerUnreachableError,
)

DEFAULT_MAX_BODY_BYTES = 256 * 1024 * 1024
REDIRECT_LIMIT = 3


class HeaderEntry(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """Typed HTTP header name/value pair."""

    name: str
    value: str


class HttpResponse(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """Normalized HTTP response returned by both the Unix-socket and the TCP transports."""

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


DEFAULT_SOCKET_TUNING = SocketTuning()


class _Proxy(msgspec.Struct, frozen=True, kw_only=True):
    host: str
    port: int
    headers: dict[str, str]


def build_tcp_socket_options(tuning: SocketTuning = DEFAULT_SOCKET_TUNING) -> list[tuple[int, int, int]]:
    """Build portable ``(level, optname, value)`` tuples for ``setsockopt`` on a connected socket."""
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
    return options


def strip_userinfo(url: str) -> str:
    """Return ``url`` without its ``user:password@`` part, the form safe to print or return."""
    parts = urlsplit(url)
    if "@" not in parts.netloc:
        return url
    return urlunsplit((parts.scheme, parts.netloc.rpartition("@")[2], parts.path, parts.query, parts.fragment))


def _basic_credentials(parts: SplitResult) -> str:
    raw = f"{unquote(parts.username or '')}:{unquote(parts.password or '')}"
    return "Basic " + base64.b64encode(raw.encode("utf-8")).decode("ascii")


def _origin(parts: SplitResult) -> tuple[str, str, int]:
    default_port = 443 if parts.scheme == "https" else 80
    return parts.scheme, (parts.hostname or "").lower(), parts.port or default_port


def _time_left(deadline: float) -> float:
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError("request deadline reached")
    return left


def _http_version_label(version: int) -> str:
    return f"http/{version // 10}.{version % 10}"


def _read_body(response: http.client.HTTPResponse, sock: socket.socket, deadline: float, limit: int) -> bytes | None:
    """Read and close ``response`` by ``deadline``; return ``None`` once its body exceeds ``limit`` bytes.

    Raises :class:`http.client.IncompleteRead` when the peer closes before the framed end of the body.
    """
    try:
        if response.length is not None and response.length > limit:
            return None
        chunks: list[bytes] = []
        size = 0
        while not response.isclosed():
            sock.settimeout(_time_left(deadline))
            chunk = response.read1(65_536)
            if not chunk:
                break
            size += len(chunk)
            if size > limit:
                return None
            chunks.append(chunk)
        if response.length:
            raise http.client.IncompleteRead(b"".join(chunks), response.length)
        return b"".join(chunks)
    finally:
        response.close()


def _to_http_response(response: http.client.HTTPResponse, body: bytes, started: float) -> HttpResponse:
    return HttpResponse(
        status_code=response.status,
        headers=tuple(HeaderEntry(name=name, value=value) for name, value in response.getheaders()),
        body=body,
        http_version=_http_version_label(response.version),
        elapsed_ms=(time.perf_counter() - started) * 1000.0,
    )


def _find_environment_proxy(target: SplitResult) -> _Proxy | None:
    """The ``<scheme>_proxy`` environment proxy for ``target``, or ``None`` when unset or ``no_proxy`` excludes it."""
    proxy_url = urllib.request.getproxies().get(target.scheme)
    if not proxy_url or urllib.request.proxy_bypass(target.netloc.rpartition("@")[2]):
        return None
    proxy = urlsplit(proxy_url if "://" in proxy_url else f"http://{proxy_url}")
    if proxy.scheme != "http" or not proxy.hostname:
        raise ServerUnreachableError(
            f"Unsupported {target.scheme}_proxy {strip_userinfo(urlunsplit(proxy))!r}: only an http:// proxy URL is supported."
        )
    headers = {} if proxy.username is None else {"Proxy-Authorization": _basic_credentials(proxy)}
    return _Proxy(host=proxy.hostname, port=proxy.port or 80, headers=headers)


class _UnixSocketConnection(http.client.HTTPConnection):
    """``http.client`` connection carried over an ``AF_UNIX`` stream socket."""

    def __init__(self, socket_path: Path) -> None:
        super().__init__("docker", timeout=None)
        self._socket_path = socket_path

    def connect(self) -> None:
        af_unix = getattr(socket, "AF_UNIX", None)
        if not isinstance(af_unix, int):
            raise DockerNotRunningError("Unix domain sockets are not supported on this platform.")
        sock = socket.socket(af_unix, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        try:
            sock.connect(str(self._socket_path))
        except OSError:
            sock.close()
            raise
        self.sock = sock


class UnixHttpTransport:
    """Keep-alive HTTP/1.1 client over a local ``AF_UNIX`` socket; it follows no redirect and uses no proxy.

    ``missing_socket_hint`` replaces the default hint of the error raised when the socket file does not exist.
    """

    def __init__(
        self,
        socket_path: Path,
        *,
        timeout_seconds: float = 5.0,
        max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
        missing_socket_hint: str | None = None,
    ) -> None:
        self._socket_path = socket_path
        self._timeout_seconds = timeout_seconds
        self._max_body_bytes = max_body_bytes
        self._missing_socket_hint = missing_socket_hint
        self._conn = _UnixSocketConnection(socket_path)

    @property
    def socket_path(self) -> Path:
        """Path to the local Unix domain socket."""
        return self._socket_path

    def close(self) -> None:
        """Close the kept-alive socket if open."""
        self._conn.close()

    def __enter__(self) -> UnixHttpTransport:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def request(
        self,
        method: str,
        target: str,
        *,
        headers: Sequence[HeaderEntry] = (),
        body: bytes = b"",
        timeout_seconds: float | None = None,
    ) -> HttpResponse:
        """Send one request within ``timeout_seconds`` in total, retrying a GET or HEAD once on a stale socket.

        Raises :class:`DockerNotRunningError` when the daemon is unreachable, times out or drops the connection,
        :class:`DockerPermissionDeniedError` on a socket permission error, and :class:`DockerApiError` on any
        other I/O error or a body over ``max_body_bytes``.
        """
        budget = self._timeout_seconds if timeout_seconds is None else timeout_seconds
        retry = self._conn.sock is not None and method.upper() in ("GET", "HEAD")
        while True:
            try:
                return self._exchange(method, target, headers=headers, body=body, budget=budget)
            except (http.client.HTTPException, BrokenPipeError, ConnectionResetError) as exc:
                self.close()
                if not retry:
                    raise DockerNotRunningError(
                        f"Docker daemon closed connection on {self._socket_path}: {exc}"
                    ) from exc
                retry = False

    def _exchange(
        self,
        method: str,
        target: str,
        *,
        headers: Sequence[HeaderEntry],
        body: bytes,
        budget: float,
    ) -> HttpResponse:
        started = time.perf_counter()
        deadline = time.monotonic() + budget
        conn = self._conn
        sock = conn.sock
        if sock is None:
            conn.timeout = budget
            try:
                conn.connect()
            except PermissionError as exc:
                raise DockerPermissionDeniedError(
                    f"Permission denied connecting to Docker socket {self._socket_path}: {exc}"
                ) from exc
            except OSError as exc:
                hint = self._missing_socket_hint if isinstance(exc, FileNotFoundError) else None
                raise DockerNotRunningError(
                    f"Cannot reach Docker daemon at {self._socket_path}: {exc}", hint=hint
                ) from exc
            sock = conn.sock
        try:
            sock.settimeout(_time_left(deadline))
            conn.request(method, target, body=body or None, headers={entry.name: entry.value for entry in headers})
            sock.settimeout(_time_left(deadline))
            response = conn.getresponse()
            payload = _read_body(response, sock, deadline, self._max_body_bytes)
        except (http.client.HTTPException, BrokenPipeError, ConnectionResetError):
            raise  # request() decides between one retry and DockerNotRunningError
        except TimeoutError as exc:
            self.close()
            raise DockerNotRunningError(
                f"Timed out talking to Docker daemon at {self._socket_path} after {budget:.1f}s"
            ) from exc
        except PermissionError as exc:
            self.close()
            raise DockerPermissionDeniedError(f"Permission denied on Docker socket {self._socket_path}") from exc
        except OSError as exc:
            self.close()
            raise DockerApiError(f"I/O error on Docker socket {self._socket_path}: {exc}", retryable=True) from exc
        if payload is None:
            self.close()
            raise DockerApiError(
                f"Response to {method} {target} on {self._socket_path} exceeds {self._max_body_bytes} bytes; "
                "request less (for logs, pass a tail) or raise UnixHttpTransport max_body_bytes."
            )
        return _to_http_response(response, payload, started)


class ModernHttpTransport:
    """HTTP/1.1 client over TCP or TLS: a connection per request, ``<scheme>_proxy``/``no_proxy``, no ``.netrc``."""

    def __init__(
        self,
        *,
        timeout_seconds: float = 10.0,
        socket_tuning: SocketTuning = DEFAULT_SOCKET_TUNING,
        max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
    ) -> None:
        self._timeout_seconds = timeout_seconds
        self._socket_options = build_tcp_socket_options(socket_tuning)
        self._max_body_bytes = max_body_bytes
        self._tls_contexts: dict[tuple[Path | None, tuple[Path, Path] | None], ssl.SSLContext] = {}

    def close(self) -> None:
        """Drop cached TLS contexts; connections are closed after every request."""
        self._tls_contexts.clear()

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
        ca_file: Path | None = None,
        client_cert: tuple[Path, Path] | None = None,
        max_redirects: int = 0,
    ) -> HttpResponse:
        """Send one request within ``timeout_seconds`` in total, following at most ``max_redirects`` redirects.

        HTTPS always verifies the chain (against ``ca_file``, else the system store) and the hostname;
        ``client_cert`` is a ``(cert.pem, key.pem)`` pair. Userinfo in ``url`` is Basic auth for its origin only:
        ``Authorization`` never follows a redirect to another origin, and no message shows userinfo. Raises
        :class:`ServerUnreachableError` on a transport failure or a body over ``max_body_bytes``, and
        :class:`InvalidConfigError` when ``ca_file`` or ``client_cert`` cannot be loaded.
        """
        budget = self._timeout_seconds if timeout_seconds is None else timeout_seconds
        deadline = time.monotonic() + budget
        started = time.perf_counter()
        target = urlsplit(url)
        request_headers = list(headers)
        if target.username is not None and not any(entry.name.lower() == "authorization" for entry in headers):
            request_headers.append(HeaderEntry(name="Authorization", value=_basic_credentials(target)))
        redirects = 0
        while True:
            shown = strip_userinfo(urlunsplit(target))
            context = self._tls_context(ca_file, client_cert) if target.scheme == "https" else None
            try:
                response, payload = self._send(method, target, request_headers, body, context, deadline)
                location = response.getheader("Location")
                next_target = None if location is None else urlsplit(strip_userinfo(urljoin(shown, location)))
                same_origin = next_target is not None and _origin(next_target) == _origin(target)
            except TimeoutError as exc:
                raise ServerUnreachableError(f"HTTP request to {shown} timed out after {budget:.1f}s") from exc
            except (OSError, ValueError, http.client.HTTPException) as exc:
                raise ServerUnreachableError(f"HTTP request to {shown} failed: {exc}") from exc
            if payload is None:
                raise ServerUnreachableError(f"Response from {shown} exceeds {self._max_body_bytes} bytes.")
            if (
                response.status not in (301, 302, 303, 307, 308)
                or next_target is None
                or next_target.scheme not in ("http", "https")
                or redirects == max_redirects
            ):
                return _to_http_response(response, payload, started)
            if not same_origin:
                request_headers = [entry for entry in request_headers if entry.name.lower() != "authorization"]
            if response.status == 303 and method.upper() != "HEAD":
                method, body = "GET", None
            target = next_target
            redirects += 1

    def _tls_context(self, ca_file: Path | None, client_cert: tuple[Path, Path] | None) -> ssl.SSLContext:
        key = (ca_file, client_cert)
        cached = self._tls_contexts.get(key)
        if cached is not None:
            return cached
        try:
            context = ssl.create_default_context(cafile=None if ca_file is None else str(ca_file))
            if client_cert is not None:
                context.load_cert_chain(certfile=str(client_cert[0]), keyfile=str(client_cert[1]))
        except OSError as exc:
            raise InvalidConfigError(
                f"Cannot load TLS files (CA {ca_file}, client certificate {client_cert}): {exc}",
                hint="Point DOCKER_CERT_PATH at a directory whose ca.pem, cert.pem and key.pem are valid PEM files.",
            ) from exc
        self._tls_contexts[key] = context
        return context

    def _send(
        self,
        method: str,
        target: SplitResult,
        headers: Sequence[HeaderEntry],
        body: bytes | None,
        context: ssl.SSLContext | None,
        deadline: float,
    ) -> tuple[http.client.HTTPResponse, bytes | None]:
        host = target.hostname
        if not host or target.scheme not in ("http", "https"):
            raise ValueError("only http:// and https:// URLs with a host are supported")
        port = target.port
        path = urlunsplit(("", "", target.path or "/", target.query, ""))
        wire_headers = {entry.name: entry.value for entry in headers}
        proxy = _find_environment_proxy(target)
        conn: http.client.HTTPConnection
        if context is not None:
            if proxy is None:
                conn = http.client.HTTPSConnection(host, port, context=context)
            else:
                conn = http.client.HTTPSConnection(proxy.host, proxy.port, context=context)
                conn.set_tunnel(host, port, headers=proxy.headers)
        elif proxy is None:
            conn = http.client.HTTPConnection(host, port)
        else:
            conn = http.client.HTTPConnection(proxy.host, proxy.port)
            path = urlunsplit((target.scheme, target.netloc.rpartition("@")[2], target.path or "/", target.query, ""))
            wire_headers.update(proxy.headers)
        try:
            conn.timeout = _time_left(deadline)
            conn.connect()
            sock = conn.sock
            for level, option, value in self._socket_options:
                sock.setsockopt(level, option, value)
            sock.settimeout(_time_left(deadline))
            conn.request(method, path, body=body, headers=wire_headers)
            sock.settimeout(_time_left(deadline))
            response = conn.getresponse()
            return response, _read_body(response, sock, deadline, self._max_body_bytes)
        finally:
            conn.close()
