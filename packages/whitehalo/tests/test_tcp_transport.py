"""Real TCP and TLS socket tests for the standard-library HTTP client: daemon, rollout probe, and registry check."""

from __future__ import annotations

import atexit
import functools
import shutil
import socket
import socketserver
import ssl
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import msgspec
import pytest

from whitehalo.docker_api import DockerEngineClient, TcpHttpEndpoint, resolve_docker_endpoint
from whitehalo.errors import DockerApiError, DockerNotRunningError, InvalidConfigError, ServerUnreachableError
from whitehalo.images import probe_remote_oci_digest
from whitehalo.probe import probe_rollout_server
from whitehalo.transport import REDIRECT_LIMIT, ModernHttpTransport
from whitehalo.types import ContainerId, EndpointUrl, ImageRef, ImageRole, ProbeServerRequest

_DOCKER_CERT_FILES = {"ca.pem": "ca.pem", "cert.pem": "client.pem", "key.pem": "client.key"}
_CA_EXTENSIONS = (
    "basicConstraints=critical,CA:TRUE\nkeyUsage=critical,keyCertSign,cRLSign\nsubjectKeyIdentifier=hash\n"
)
_LEAF_EXTENSIONS = (
    "basicConstraints=critical,CA:FALSE\nkeyUsage=critical,digitalSignature\nsubjectKeyIdentifier=hash\n"
    "authorityKeyIdentifier=keyid,issuer\n"
)
_SERVER_EXTENSIONS = (
    _LEAF_EXTENSIONS
    + "extendedKeyUsage=serverAuth\nsubjectAltName=IP:127.0.0.1,DNS:public.ecr.aws,DNS:mirror.invalid\n"
)
_CLIENT_EXTENSIONS = _LEAF_EXTENSIONS + "extendedKeyUsage=clientAuth\n"

type _Route = Callable[[BaseHTTPRequestHandler], None]


class _Seen(msgspec.Struct, frozen=True, kw_only=True):
    host: str
    method: str
    path: str
    authorization: str | None
    client_cert: bool


def _reply(
    handler: BaseHTTPRequestHandler, status: int, body: bytes = b"", headers: tuple[tuple[str, str], ...] = ()
) -> None:
    handler.send_response(status)
    for name, value in headers:
        handler.send_header(name, value)
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    if handler.command != "HEAD":
        handler.wfile.write(body)


def _record(handler: BaseHTTPRequestHandler, host: str, seen: list[_Seen]) -> None:
    connection = handler.connection
    presented = isinstance(connection, ssl.SSLSocket) and bool(connection.getpeercert())
    seen.append(
        _Seen(
            host=host,
            method=handler.command,
            path=handler.path,
            authorization=handler.headers.get("Authorization"),
            client_cert=presented,
        )
    )


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        self._dispatch()

    def do_HEAD(self) -> None:
        self._dispatch()

    def _dispatch(self) -> None:
        server = self.server
        assert isinstance(server, _Server)
        _record(self, "", server.seen)
        route = server.routes.get(self.path)
        if route is None:
            _reply(self, 404)
        else:
            route(self)

    def log_message(self, format: str, *args: object) -> None:
        _ = (format, args)


class _Server(ThreadingHTTPServer):
    """Local HTTP or HTTPS server answering from ``routes`` and recording every request it reads."""

    daemon_threads = True
    block_on_close = False

    def __init__(self, routes: dict[str, _Route], *, tls: ssl.SSLContext | None = None) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        if tls is not None:
            self.socket = tls.wrap_socket(self.socket, server_side=True)
        self.routes = routes
        self.seen: list[_Seen] = []
        self.port = self.server_address[1]
        self.url = f"{'https' if tls is not None else 'http'}://127.0.0.1:{self.port}"
        threading.Thread(target=self.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()

    def handle_error(self, request: object, client_address: object) -> None:
        _ = (request, client_address)

    def close(self) -> None:
        self.shutdown()
        self.server_close()


def _openssl(directory: Path, *arguments: str) -> None:
    subprocess.run(["openssl", *arguments], cwd=directory, check=True, capture_output=True)


@functools.cache
def _tls() -> Path:
    """A directory with a throwaway CA (``ca.pem``) and a server and a client certificate it signed, made with the
    ``openssl`` CLI on first use: no private key is kept in the repository. Skips the test where the CLI is missing."""
    if shutil.which("openssl") is None:
        pytest.skip("the TLS tests build their certificates with the openssl CLI")
    directory = Path(tempfile.mkdtemp(prefix="whitehalo-tls-"))
    atexit.register(shutil.rmtree, directory, ignore_errors=True)
    for name, extensions in (("ca", _CA_EXTENSIONS), ("server", _SERVER_EXTENSIONS), ("client", _CLIENT_EXTENSIONS)):
        (directory / f"{name}.ext").write_text(extensions, encoding="ascii")
        _openssl(
            directory, "genpkey", "-algorithm", "EC", "-pkeyopt", "ec_paramgen_curve:P-256", "-out", f"{name}.key"
        )
    _openssl(directory, "req", "-new", "-key", "ca.key", "-subj", "/CN=whitehalo test CA", "-out", "ca.csr")
    signed = ("x509", "-req", "-sha256", "-days", "2")
    _openssl(directory, *signed, "-in", "ca.csr", "-signkey", "ca.key", "-extfile", "ca.ext", "-out", "ca.pem")
    for serial, (name, common_name) in enumerate((("server", "127.0.0.1"), ("client", "whitehalo-test-client")), 2):
        _openssl(directory, "req", "-new", "-key", f"{name}.key", "-subj", f"/CN={common_name}", "-out", f"{name}.csr")
        issuer = ("-CA", "ca.pem", "-CAkey", "ca.key", "-set_serial", str(serial))
        _openssl(directory, *signed, "-in", f"{name}.csr", *issuer, "-extfile", f"{name}.ext", "-out", f"{name}.pem")
    return directory


def _server_tls(*, require_client_cert: bool) -> ssl.SSLContext:
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(_tls() / "server.pem", _tls() / "server.key")
    if require_client_cert:
        context.verify_mode = ssl.CERT_REQUIRED
        context.load_verify_locations(_tls() / "ca.pem")
    return context


def _cert_dir(target: Path, *names: str) -> Path:
    target.mkdir(parents=True)
    for name in names:
        shutil.copy(_tls() / _DOCKER_CERT_FILES[name], target / name)
    return target


def _closed_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def test_tcp_daemon_path_reads_the_engine_and_follows_no_redirect() -> None:
    info = msgspec.json.encode({"ServerVersion": "27.4.1", "Architecture": "x86_64"})
    server = _Server(
        {
            "/_ping": lambda h: _reply(h, 200, b"OK"),
            "/info": lambda h: _reply(h, 200, info),
            "/containers/moved/json": lambda h: _reply(h, 302, headers=(("Location", "/containers/elsewhere/json"),)),
        }
    )
    try:
        with DockerEngineClient(TcpHttpEndpoint(base_url=EndpointUrl(value=server.url))) as client:
            assert client.ping() is True
            assert client.daemon_info().server_version == "27.4.1"
            with pytest.raises(DockerApiError, match="HTTP 302"):
                client.inspect_container(ContainerId(value="moved"))
        assert [seen.path for seen in server.seen] == ["/_ping", "/info", "/containers/moved/json"]
    finally:
        server.close()


def test_tls_daemon_verifies_by_default_and_trusts_the_docker_cert_path_ca(tmp_path: Path) -> None:
    server = _Server({"/_ping": lambda h: _reply(h, 200, b"OK")}, tls=_server_tls(require_client_cert=False))
    host = f"tcp://127.0.0.1:{server.port}"
    try:
        default = resolve_docker_endpoint(env={"DOCKER_HOST": host, "DOCKER_TLS_VERIFY": "1"}, home=tmp_path)
        with (
            DockerEngineClient(default) as client,
            pytest.raises(DockerNotRunningError, match="CERTIFICATE_VERIFY_FAILED"),
        ):
            client.ping()
        assert server.seen == []

        with_ca = {
            "DOCKER_HOST": host,
            "DOCKER_TLS_VERIFY": "1",
            "DOCKER_CERT_PATH": str(_cert_dir(tmp_path / "ca", "ca.pem")),
        }
        with DockerEngineClient(resolve_docker_endpoint(env=with_ca, home=tmp_path)) as client:
            assert client.ping() is True
        assert [seen.path for seen in server.seen] == ["/_ping"]
    finally:
        server.close()


def test_tls_daemon_presents_the_client_certificate_from_docker_cert_path(tmp_path: Path) -> None:
    server = _Server({"/_ping": lambda h: _reply(h, 200, b"OK")}, tls=_server_tls(require_client_cert=True))
    host = f"tcp://127.0.0.1:{server.port}"
    try:
        full = _cert_dir(tmp_path / "full", "ca.pem", "cert.pem", "key.pem")
        with DockerEngineClient(
            resolve_docker_endpoint(env={"DOCKER_HOST": host, "DOCKER_TLS_VERIFY": "1", "DOCKER_CERT_PATH": str(full)})
        ) as client:
            assert client.ping() is True
        assert [seen.client_cert for seen in server.seen] == [True]

        ca_only = _cert_dir(tmp_path / "ca-only", "ca.pem")
        with DockerEngineClient(
            resolve_docker_endpoint(
                env={"DOCKER_HOST": host, "DOCKER_TLS_VERIFY": "1", "DOCKER_CERT_PATH": str(ca_only)}
            )
        ) as client:
            with pytest.raises(DockerNotRunningError):
                client.ping()
        assert len(server.seen) == 1
    finally:
        server.close()


def test_tls_daemon_refuses_a_hostname_mismatch_and_reports_bad_client_files_as_config(tmp_path: Path) -> None:
    server = _Server({"/_ping": lambda h: _reply(h, 200, b"OK")}, tls=_server_tls(require_client_cert=False))
    try:
        ca_dir = _cert_dir(tmp_path / "ca", "ca.pem")
        env = {
            "DOCKER_HOST": f"tcp://localhost:{server.port}",
            "DOCKER_TLS_VERIFY": "1",
            "DOCKER_CERT_PATH": str(ca_dir),
        }
        with DockerEngineClient(resolve_docker_endpoint(env=env)) as client:
            with pytest.raises(DockerNotRunningError, match="(?i)mismatch"):
                client.ping()

        bad = _cert_dir(tmp_path / "bad", "ca.pem", "cert.pem")
        env = {"DOCKER_HOST": f"tcp://127.0.0.1:{server.port}", "DOCKER_TLS_VERIFY": "1", "DOCKER_CERT_PATH": str(bad)}
        with DockerEngineClient(resolve_docker_endpoint(env=env)) as client:
            with pytest.raises(InvalidConfigError, match="both cert.pem and key.pem"):
                client.ping()
            (bad / "key.pem").write_text("-----BEGIN PRIVATE KEY-----\nNOTAKEY0123\n-----END PRIVATE KEY-----\n")
            with pytest.raises(InvalidConfigError, match="Cannot load TLS files") as caught:
                client.ping()
        assert "NOTAKEY0123" not in caught.value.detail.message
        assert server.seen == []
    finally:
        server.close()


def test_probe_reports_unhealthy_and_never_shows_userinfo() -> None:
    server = _Server({"/base/health": lambda h: _reply(h, 503, b"loading")})
    try:
        with ModernHttpTransport() as http:
            endpoint = EndpointUrl(value=f"http://user:s3cret@127.0.0.1:{server.port}/base")
            probe = probe_rollout_server(ProbeServerRequest(endpoint=endpoint), http=http)
            assert probe.healthy is False
            assert probe.models == ()
            assert probe.endpoint.value == f"http://127.0.0.1:{server.port}/base"

            closed = EndpointUrl(value=f"http://user:s3cret@127.0.0.1:{_closed_port()}")
            with pytest.raises(ServerUnreachableError) as caught:
                probe_rollout_server(ProbeServerRequest(endpoint=closed), http=http)
        assert "s3cret" not in caught.value.detail.message
        assert "user:" not in caught.value.detail.message
    finally:
        server.close()


def test_probe_sends_userinfo_only_to_its_own_origin_across_a_redirect() -> None:
    models = msgspec.json.encode({"data": [{"id": "Qwen/Qwen3-4B-Instruct-2507"}]})
    target = _Server({"/health": lambda h: _reply(h, 200, b"ok"), "/v1/models": lambda h: _reply(h, 200, models)})
    front = _Server(
        {
            "/health": lambda h: _reply(h, 302, headers=(("Location", f"{target.url}/health"),)),
            "/v1/models": lambda h: _reply(h, 307, headers=(("Location", f"{target.url}/v1/models"),)),
        }
    )
    try:
        endpoint = EndpointUrl(value=f"http://user:s3cret@127.0.0.1:{front.port}")
        with ModernHttpTransport() as http:
            probe = probe_rollout_server(ProbeServerRequest(endpoint=endpoint), http=http)
        assert probe.healthy is True
        assert probe.models == ("Qwen/Qwen3-4B-Instruct-2507",)
        assert probe.endpoint.value == f"http://127.0.0.1:{front.port}"
        assert [seen.authorization for seen in front.seen] == ["Basic dXNlcjpzM2NyZXQ="] * 2
        assert [(seen.path, seen.authorization) for seen in target.seen] == [("/health", None), ("/v1/models", None)]
    finally:
        front.close()
        target.close()


def test_probe_stops_after_the_redirect_limit() -> None:
    server = _Server({"/health": lambda h: _reply(h, 302, headers=(("Location", "/health"),))})
    try:
        with ModernHttpTransport() as http:
            request = ProbeServerRequest(endpoint=EndpointUrl(value=server.url), timeout_seconds=2.0)
            assert probe_rollout_server(request, http=http).healthy is False
        assert len(server.seen) == REDIRECT_LIMIT + 1
    finally:
        server.close()


def _trickle(handler: BaseHTTPRequestHandler) -> None:
    handler.send_response(200)
    handler.send_header("Content-Length", "40")
    handler.end_headers()
    for _ in range(40):
        handler.wfile.write(b"x")
        handler.wfile.flush()
        time.sleep(0.05)


def _silent(handler: BaseHTTPRequestHandler) -> None:
    time.sleep(2.0)
    _reply(handler, 200)


def test_tcp_client_caps_the_body_and_bounds_the_whole_exchange() -> None:
    server = _Server({"/big": lambda h: _reply(h, 200, b"x" * 4096), "/trickle": _trickle, "/silent": _silent})
    try:
        with ModernHttpTransport(max_body_bytes=1024) as http:
            with pytest.raises(ServerUnreachableError, match="exceeds 1024 bytes"):
                http.request("GET", f"{server.url}/big")
        with ModernHttpTransport(timeout_seconds=0.5) as http:
            for path in ("/trickle", "/silent"):
                started = time.monotonic()
                with pytest.raises(ServerUnreachableError, match="timed out after 0.5s"):
                    http.request("GET", f"{server.url}{path}")
                assert time.monotonic() - started < 1.2
    finally:
        server.close()


class _RegistryHandler(BaseHTTPRequestHandler):
    """Answers the requests the client tunnels through :class:`_ConnectProxy`, as the registry or its mirror."""

    def do_GET(self) -> None:
        self._answer()

    def do_HEAD(self) -> None:
        self._answer()

    def _answer(self) -> None:
        proxy = self.server
        assert isinstance(proxy, _ConnectProxy)
        host = str(self.client_address[0])
        _record(self, host, proxy.seen)
        authorization = self.headers.get("Authorization")
        if host == "mirror.invalid:443":
            _reply(self, 200, headers=(("Docker-Content-Digest", "sha256:mirror"),))
        elif self.path == "/token/":
            _reply(self, 200, b'{"token": "tok-123"}')
        elif self.path.endswith("/manifests/moved"):
            moved = "https://mirror.invalid/v2/whitecircle/halo/manifests/moved"
            _reply(self, 307, headers=(("Location", moved),))
        elif authorization == "Bearer tok-123":
            _reply(self, 200, headers=(("Docker-Content-Digest", "sha256:feed"),))
        else:
            _reply(self, 401)

    def log_message(self, format: str, *args: object) -> None:
        _ = (format, args)


class _TunnelHandler(socketserver.StreamRequestHandler):
    rbufsize = 0

    def handle(self) -> None:
        proxy = self.server
        assert isinstance(proxy, _ConnectProxy)
        request_line = self.rfile.readline().decode("latin-1").split()
        while self.rfile.readline() not in (b"\r\n", b""):
            pass
        if request_line[0] != "CONNECT":
            self.wfile.write(b"HTTP/1.1 405 Method Not Allowed\r\nContent-Length: 0\r\n\r\n")
            return
        self.wfile.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
        with proxy.tls.wrap_socket(self.connection, server_side=True) as tunnel:
            _RegistryHandler(tunnel, (request_line[1], 0), proxy)


class _ConnectProxy(socketserver.ThreadingTCPServer):
    """``CONNECT`` proxy that ends the tunnel's TLS itself, so the client must trust the fixture CA."""

    daemon_threads = True
    block_on_close = False

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _TunnelHandler)
        self.tls = _server_tls(require_client_cert=False)
        self.seen: list[_Seen] = []
        self.port = self.server_address[1]
        threading.Thread(target=self.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()

    def close(self) -> None:
        self.shutdown()
        self.server_close()


def test_registry_check_goes_through_https_proxy_and_keeps_the_token_on_its_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proxy = _ConnectProxy()
    for name in ("https_proxy", "NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HTTPS_PROXY", f"http://127.0.0.1:{proxy.port}")
    monkeypatch.setenv("SSL_CERT_FILE", str(_tls() / "ca.pem"))
    monkeypatch.setenv("SSL_CERT_DIR", str(tmp_path))
    try:
        ref = ImageRef(
            registry="public.ecr.aws", repository="whitecircle/halo", tag="blackwell", role=ImageRole.TRAINER
        )
        with ModernHttpTransport() as http:
            found = probe_remote_oci_digest(ref, http=http)
        assert (found.reachable, found.digest) == (True, "sha256:feed")
        assert [(seen.host, seen.method, seen.path, seen.authorization) for seen in proxy.seen] == [
            ("public.ecr.aws:443", "GET", "/token/", None),
            ("public.ecr.aws:443", "HEAD", "/v2/whitecircle/halo/manifests/blackwell", "Bearer tok-123"),
        ]

        moved = ImageRef(registry="public.ecr.aws", repository="whitecircle/halo", tag="moved", role=ImageRole.TRAINER)
        with ModernHttpTransport() as http:
            found = probe_remote_oci_digest(moved, http=http)
        assert (found.reachable, found.digest) == (True, "sha256:mirror")
        mirror = [seen for seen in proxy.seen if seen.host == "mirror.invalid:443"]
        assert [(seen.method, seen.authorization) for seen in mirror] == [("HEAD", None)]
    finally:
        proxy.close()
