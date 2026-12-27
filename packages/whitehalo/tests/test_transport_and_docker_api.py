"""Real ``AF_UNIX`` socket and TCP HTTP tests for ``transport.py`` and ``docker_api.py``."""

from __future__ import annotations

import hashlib
import os
import platform
import socket
import socketserver
import struct
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import msgspec
import pytest

from whitehalo import docker_api as docker_api_mod
from whitehalo.docker_api import (
    DaemonlessPodmanEndpoint,
    DockerEngineClient,
    TcpHttpEndpoint,
    UnixSocketEndpoint,
    _WirePodmanInfo,  # pyright: ignore[reportPrivateUsage]
    demux_docker_logs,
    resolve_docker_endpoint,
)
from whitehalo.errors import (
    DockerApiError,
    DockerNotRunningError,
    DockerPermissionDeniedError,
    InvalidConfigError,
    InvalidRequestError,
)
from whitehalo.probe import probe_rollout_server
from whitehalo.transport import ModernHttpTransport, SocketTuning, UnixHttpTransport, build_tcp_socket_options
from whitehalo.types import (
    ContainerEngine,
    ContainerId,
    ContainerStatus,
    EndpointUrl,
    ImageRef,
    ProbeServerRequest,
    ResolvedContainerEngine,
)

_LOG_LINE_1 = b"step 1 loss=1.23\n"
_LOG_LINE_2 = b"warning: low lr\n"
_FRAMED_LOGS = (
    struct.pack(">BxxxI", 1, len(_LOG_LINE_1)) + _LOG_LINE_1 + struct.pack(">BxxxI", 2, len(_LOG_LINE_2)) + _LOG_LINE_2
)
_WSL2_KERNEL_RELEASE = "6.18.33.2-microsoft-standard-WSL2"


class _DaemonHandler(BaseHTTPRequestHandler):
    """One client connection to :class:`_MockDockerServer`, kept alive between requests."""

    protocol_version = "HTTP/1.1"

    def setup(self) -> None:
        daemon = self.server
        assert isinstance(daemon, _MockDockerServer)
        daemon.accepted_connections += 1
        super().setup()
        self.connection.settimeout(daemon.idle_timeout)

    def do_GET(self) -> None:
        self._reply("GET")

    def do_POST(self) -> None:
        self._reply("POST")

    def _reply(self, method: str) -> None:
        daemon = self.server
        assert isinstance(daemon, _MockDockerServer)
        status, body, framing = daemon.route(method, self.path)
        if framing == "slow":
            time.sleep(1.0)
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        if framing == "chunked":
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for start in range(0, len(body), 7):
                piece = body[start : start + 7]
                self.wfile.write(f"{len(piece):x}\r\n".encode("ascii") + piece + b"\r\n")
            self.wfile.write(b"0\r\n\r\n")
        elif framing == "close":
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
        elif framing == "short":
            self.send_header("Content-Length", str(len(body) + 90))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
        elif framing == "announce":
            self.send_header("Content-Length", "1000000")
            self.end_headers()
            self.wfile.write(body)
            time.sleep(1.0)
        else:
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        _ = (format, args)


class _MockDockerServer(socketserver.ThreadingUnixStreamServer):
    """Fake Docker Engine on a real ``AF_UNIX`` socket (``http.server``), one thread per client connection."""

    daemon_threads = True
    block_on_close = False

    def __init__(self, sock_path: Path, *, idle_timeout: float = 1.0) -> None:
        super().__init__(str(sock_path), _DaemonHandler)
        self.sock_path = sock_path
        self.idle_timeout = idle_timeout
        self.requests: list[tuple[str, str]] = []
        self.accepted_connections = 0
        self._thread = threading.Thread(target=self.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self._thread.start()

    def route(self, method: str, target: str) -> tuple[int, bytes, str]:
        """Return ``(status, body, framing)``; the framings are the branches of ``_DaemonHandler._reply``."""
        self.requests.append((method, target))
        if target == "/_ping":
            return 200, b"OK", "length"
        if target == "/info":
            body = msgspec.json.encode(
                {
                    "ServerVersion": "27.4.1",
                    "DefaultRuntime": "sysbox-runc",
                    "Runtimes": {"runc": {"path": "runc"}, "nvidia": {"path": "nvidia-container-runtime"}},
                    "Architecture": "x86_64",
                    "NCPU": 64,
                    "MemTotal": 512 * 1024**3,
                }
            )
            return 200, body, "length"
        if target.startswith("/images/halo%3Ablackwell/json"):
            body = msgspec.json.encode(
                {
                    "Id": "sha256:abc123",
                    "Size": 45_000_000_000,
                    "RepoTags": ["halo:blackwell"],
                    "Config": {"Labels": {"org.opencontainers.image.version": "1.3.0rc2"}},
                }
            )
            return 200, body, "length"
        if target.startswith("/images/"):
            return 404, b'{"message":"No such image"}', "length"
        if target.startswith("/containers/json"):
            body = msgspec.json.encode(
                [
                    {
                        "Id": "abcdef1234567890",
                        "Names": ["/sft-run"],
                        "Image": "halo:blackwell",
                        "State": "running",
                        "Labels": {"ai.whitecircle.whitehalo": "1"},
                    },
                    {
                        "Id": "9999999999999999",
                        "Names": ["/unrelated"],
                        "Image": "nginx:latest",
                        "State": "running",
                        "Labels": {},
                    },
                ]
            )
            return 200, body, "length"
        if target == "/containers/abcdef123456/json":
            body = msgspec.json.encode(
                {
                    "Id": "abcdef1234567890",
                    "Name": "/sft-run",
                    "State": {"Status": "running", "ExitCode": 0},
                    "Config": {"Image": "halo:blackwell"},
                }
            )
            return 200, body, "length"
        if target.startswith("/containers/abcdef123456/logs"):
            return 200, _FRAMED_LOGS, "length"
        if target.startswith("/containers/chunked/logs"):
            return 200, _FRAMED_LOGS, "chunked"
        if target.startswith("/containers/huge/logs"):
            return 200, b"x" * 4096, "length"
        if target.startswith("/containers/hugechunked/logs"):
            return 200, b"x" * 4096, "chunked"
        if target == "/containers/closing/json":
            return (
                200,
                msgspec.json.encode({"Id": "closing", "Name": "/closing-run", "State": {"Status": "exited"}}),
                "close",
            )
        if target == "/containers/short/json":
            return 200, b'{"Id": "short"}', "short"
        if target.startswith("/containers/announced/logs"):
            return 200, b"x" * 10, "announce"
        if target == "/containers/slow/json":
            return 200, b"{}", "slow"
        if method == "POST" and target.startswith("/containers/abcdef123456/stop"):
            return 204, b"", "length"
        if method == "POST" and target == "/containers/abcdef123456/wait":
            return 200, msgspec.json.encode({"StatusCode": 0}), "length"
        return 404, b'{"message":"not found"}', "length"

    def close(self) -> None:
        self.shutdown()
        self.server_close()
        self._thread.join(timeout=2.0)


def test_docker_engine_client_over_real_unix_socket_with_keepalive_reuse(tmp_path: Path) -> None:
    sock_path = tmp_path / "docker.sock"
    server = _MockDockerServer(sock_path)
    try:
        with DockerEngineClient(UnixSocketEndpoint(socket_path=sock_path)) as client:
            assert client.ping() is True
            info = client.daemon_info()
            assert info.server_version == "27.4.1"
            assert info.needs_nvidia_runtime_flag is True
            assert "nvidia" in info.runtimes

            present = client.inspect_image(ImageRef.parse("halo:blackwell"))
            assert present is not None
            assert present.version_label == "1.3.0rc2"
            assert client.inspect_image(ImageRef.parse("halo:hopper")) is None

            containers = client.list_halo_containers()
            assert len(containers) == 1
            assert containers[0].name == "sft-run"
            assert containers[0].status is ContainerStatus.RUNNING

            cid = ContainerId(value="abcdef123456")
            snap = client.inspect_container(cid)
            assert snap.status is ContainerStatus.RUNNING
            assert client.container_logs(cid, tail=10) == "step 1 loss=1.23\nwarning: low lr\n"
            client.stop_container(cid, timeout_seconds=5)
            assert client.wait_container(cid, timeout_seconds=2.0) == 0

        assert server.accepted_connections == 1
    finally:
        server.close()


def test_unix_client_reads_chunked_logs_on_a_kept_alive_connection(tmp_path: Path) -> None:
    server = _MockDockerServer(tmp_path / "docker.sock")
    try:
        with DockerEngineClient(UnixSocketEndpoint(socket_path=server.sock_path)) as client:
            assert client.container_logs(ContainerId(value="chunked")) == "step 1 loss=1.23\nwarning: low lr\n"
            assert client.ping() is True
        assert server.accepted_connections == 1
    finally:
        server.close()


def test_unix_client_reads_a_close_delimited_body_then_reconnects(tmp_path: Path) -> None:
    server = _MockDockerServer(tmp_path / "docker.sock")
    try:
        with DockerEngineClient(UnixSocketEndpoint(socket_path=server.sock_path)) as client:
            snapshot = client.inspect_container(ContainerId(value="closing"))
            assert snapshot.name == "closing-run"
            assert snapshot.status is ContainerStatus.EXITED
            assert client.ping() is True
        assert server.accepted_connections == 2
    finally:
        server.close()


def test_unix_client_refuses_an_oversized_body_by_length_and_by_count(tmp_path: Path) -> None:
    server = _MockDockerServer(tmp_path / "docker.sock")
    try:
        with UnixHttpTransport(server.sock_path, timeout_seconds=0.5, max_body_bytes=1024) as transport:
            for target in ("/containers/huge/logs", "/containers/hugechunked/logs", "/containers/announced/logs"):
                with pytest.raises(DockerApiError, match="exceeds 1024 bytes"):
                    transport.request("GET", target)
            assert transport.request("GET", "/_ping").body == b"OK"
    finally:
        server.close()


def test_unix_client_maps_a_read_timeout_and_a_truncated_body_to_docker_not_running(tmp_path: Path) -> None:
    server = _MockDockerServer(tmp_path / "docker.sock")
    try:
        with UnixHttpTransport(server.sock_path, timeout_seconds=0.3) as transport:
            started = time.monotonic()
            with pytest.raises(DockerNotRunningError, match="Timed out"):
                transport.request("GET", "/containers/slow/json")
            assert time.monotonic() - started < 0.9
        with UnixHttpTransport(server.sock_path) as transport:
            with pytest.raises(DockerNotRunningError, match="closed connection"):
                transport.request("GET", "/containers/short/json")
    finally:
        server.close()


def test_unix_client_retries_a_stale_get_once_and_never_replays_a_post(tmp_path: Path) -> None:
    server = _MockDockerServer(tmp_path / "docker.sock", idle_timeout=0.2)
    try:
        with DockerEngineClient(UnixSocketEndpoint(socket_path=server.sock_path)) as client:
            assert client.ping() is True
            time.sleep(0.5)
            assert client.ping() is True
            assert server.accepted_connections == 2
            time.sleep(0.5)
            with pytest.raises(DockerNotRunningError, match="closed connection"):
                client.stop_container(ContainerId(value="abcdef123456"), timeout_seconds=1)
        assert [method for method, _ in server.requests] == ["GET", "GET"]
    finally:
        server.close()


def test_missing_unix_socket_raises_docker_not_running(tmp_path: Path) -> None:
    with UnixHttpTransport(tmp_path / "missing.sock", timeout_seconds=1.0) as transport:
        with pytest.raises(DockerNotRunningError):
            transport.request("GET", "/_ping")


@pytest.mark.parametrize(
    ("kernel_release", "socket_state", "engine", "expects_wsl_hint"),
    [
        pytest.param(_WSL2_KERNEL_RELEASE, "missing", ResolvedContainerEngine.DOCKER, True, id="wsl2-docker-missing"),
        pytest.param(
            "4.4.0-19041-Microsoft", "missing", ResolvedContainerEngine.DOCKER, True, id="wsl1-docker-missing"
        ),
        pytest.param(_WSL2_KERNEL_RELEASE, "stale", ResolvedContainerEngine.DOCKER, False, id="wsl2-docker-stale"),
        pytest.param(_WSL2_KERNEL_RELEASE, "elsewhere", ResolvedContainerEngine.DOCKER, False, id="wsl2-docker-other"),
        pytest.param(_WSL2_KERNEL_RELEASE, "missing", ResolvedContainerEngine.PODMAN, False, id="wsl2-podman-missing"),
        pytest.param("6.8.0-49-generic", "missing", ResolvedContainerEngine.DOCKER, False, id="linux-docker-missing"),
    ],
)
def test_missing_docker_socket_inside_wsl_hints_at_docker_desktop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kernel_release: str,
    socket_state: str,
    engine: ResolvedContainerEngine,
    expects_wsl_hint: bool,
) -> None:
    default_socket = tmp_path / "docker.sock"
    monkeypatch.setattr(docker_api_mod, "DEFAULT_DOCKER_SOCKET", default_socket)
    monkeypatch.setattr(platform, "release", lambda: kernel_release)
    if socket_state == "stale":
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        listener.bind(str(default_socket))
        listener.close()
    socket_path = tmp_path / "other.sock" if socket_state == "elsewhere" else default_socket
    with DockerEngineClient(UnixSocketEndpoint(socket_path=socket_path, engine=engine), timeout_seconds=1.0) as client:
        with pytest.raises(DockerNotRunningError) as refused:
            client.ping()
    hint = refused.value.detail.hint or ""
    assert hint.startswith("Start Docker Desktop on Windows") is expects_wsl_hint
    assert hint.startswith("Start the Docker daemon") is not expects_wsl_hint


@pytest.mark.parametrize(
    ("engine", "env"),
    [
        pytest.param(ContainerEngine.AUTO, {}, id="auto"),
        pytest.param(ContainerEngine.DOCKER, {"DOCKER_HOST": "tcp://127.0.0.1:2375"}, id="docker-tcp"),
        pytest.param(ContainerEngine.PODMAN, {"CONTAINER_HOST": "tcp://127.0.0.1:8080"}, id="podman-tcp"),
        pytest.param(
            ContainerEngine.AUTO, {"DOCKER_HOST": "npipe:////./pipe/dockerDesktopLinuxEngine"}, id="auto-npipe"
        ),
    ],
)
def test_native_windows_is_refused_under_every_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, engine: ContainerEngine, env: dict[str, str]
) -> None:
    # A launch fails there under either engine, so even a tcp:// host is refused
    monkeypatch.setattr(sys, "platform", "win32")
    with pytest.raises(InvalidRequestError, match="from native Windows") as refusal:
        resolve_docker_endpoint(engine=engine, env=env, home=tmp_path)
    assert refusal.value.detail.hint is not None and "WSL 2 engine" in refusal.value.detail.hint


def test_resolve_docker_endpoint_variants(tmp_path: Path) -> None:
    assert isinstance(resolve_docker_endpoint(""), UnixSocketEndpoint)
    assert resolve_docker_endpoint("unix:///tmp/custom.sock") == UnixSocketEndpoint(
        socket_path=Path("/tmp/custom.sock")
    )
    assert resolve_docker_endpoint("tcp://10.0.0.5:2375", env={}) == TcpHttpEndpoint(
        base_url=EndpointUrl(value="http://10.0.0.5:2375")
    )
    empty_home = tmp_path / "empty_home"
    empty_home.mkdir()
    assert resolve_docker_endpoint(
        "tcp://10.0.0.5:2376", env={"DOCKER_TLS_VERIFY": "1"}, home=empty_home
    ) == TcpHttpEndpoint(
        base_url=EndpointUrl(value="https://10.0.0.5:2376"),
        tls_verify=True,
    )

    # Unsupported schemes like ssh:// fail explicitly instead of falling back to local docker.sock
    with pytest.raises(InvalidRequestError, match="Unsupported container host URI"):
        resolve_docker_endpoint("ssh://gpu-node-1", env={})
    # A Docker Desktop named pipe seen on a POSIX host (a Windows context inside WSL) gets the WSL remedy
    with pytest.raises(InvalidRequestError, match="Windows named pipe") as npipe_error:
        resolve_docker_endpoint("npipe:////./pipe/dockerDesktopLinuxEngine", env={})
    assert npipe_error.value.detail.hint is not None and "docker context use default" in npipe_error.value.detail.hint
    # A Podman named pipe keeps the generic message: the Docker context remedy does not apply to it
    podman_pipe = {"CONTAINER_HOST": "npipe:////./pipe/podman-machine-default"}
    with pytest.raises(InvalidRequestError, match="only unix://") as podman_npipe_error:
        resolve_docker_endpoint(engine=ContainerEngine.PODMAN, env=podman_pipe)
    assert "Windows named pipe" not in podman_npipe_error.value.detail.message

    # DOCKER_CERT_PATH alone does NOT flip plaintext tcp:// into HTTPS, and Unix sockets ignore missing DOCKER_CERT_PATH
    certs = tmp_path / "docker_certs"
    certs.mkdir()
    (certs / "ca.pem").write_text("ca", encoding="utf-8")
    (certs / "cert.pem").write_text("cert", encoding="utf-8")
    (certs / "key.pem").write_text("key", encoding="utf-8")
    assert resolve_docker_endpoint(
        "tcp://10.0.0.5:2375",
        env={"DOCKER_CERT_PATH": str(certs)},
        home=empty_home,
    ) == TcpHttpEndpoint(
        base_url=EndpointUrl(value="http://10.0.0.5:2375"),
        tls_verify=False,
        cert_dir=None,
    )
    assert resolve_docker_endpoint(
        "unix:///tmp/custom.sock",
        env={"DOCKER_CERT_PATH": str(tmp_path / "missing_certs")},
        home=empty_home,
    ) == UnixSocketEndpoint(socket_path=Path("/tmp/custom.sock"))

    # DOCKER_TLS_VERIFY=1 + DOCKER_CERT_PATH loads cert_dir and propagates via cli_env()
    tls_ep = resolve_docker_endpoint(
        "tcp://10.0.0.5:2376",
        env={"DOCKER_TLS_VERIFY": "1", "DOCKER_CERT_PATH": str(certs)},
        home=empty_home,
    )
    assert tls_ep == TcpHttpEndpoint(
        base_url=EndpointUrl(value="https://10.0.0.5:2376"),
        tls_verify=True,
        cert_dir=certs.resolve(),
    )
    with DockerEngineClient(tls_ep) as tls_client:
        cenv = tls_client.cli_env(base_env={})
        assert cenv["DOCKER_TLS_VERIFY"] == "1"
        assert cenv["DOCKER_CERT_PATH"] == str(certs.resolve())

    with pytest.raises(InvalidConfigError, match="DOCKER_CERT_PATH"):
        resolve_docker_endpoint(
            "tcp://10.0.0.5:2376",
            env={"DOCKER_TLS_VERIFY": "1", "DOCKER_CERT_PATH": str(tmp_path / "missing_certs")},
            home=empty_home,
        )

    # Podman remote TCP stays plaintext even when DOCKER_TLS_VERIFY=1; Podman https:// is rejected cleanly
    assert resolve_docker_endpoint(
        "tcp://10.0.0.5:8080",
        engine=ContainerEngine.PODMAN,
        env={"DOCKER_TLS_VERIFY": "1"},
        home=empty_home,
    ) == TcpHttpEndpoint(
        base_url=EndpointUrl(value="http://10.0.0.5:8080"),
        engine=ResolvedContainerEngine.PODMAN,
        tls_verify=False,
        cert_dir=None,
    )
    with pytest.raises(InvalidRequestError, match="Unsupported Podman remote TLS URI"):
        resolve_docker_endpoint("https://10.0.0.5:8080", engine=ContainerEngine.PODMAN, env={}, home=empty_home)

    # Stale non-listening podman.sock falls back to DaemonlessPodmanEndpoint instead of failing
    stale_sock = tmp_path / "run" / "podman" / "podman.sock"
    stale_sock.parent.mkdir(parents=True)
    stale_sock.touch()
    # Live AF_UNIX podman socket is selected cleanly
    live_dir = tmp_path / "live_run" / "podman"
    live_dir.mkdir(parents=True)
    live_sock = live_dir / "podman.sock"
    live_srv = _MockDockerServer(live_sock)
    try:
        resolved_podman = resolve_docker_endpoint(
            engine=ContainerEngine.PODMAN,
            env={"XDG_RUNTIME_DIR": str(tmp_path / "live_run")},
        )
        assert resolved_podman == UnixSocketEndpoint(socket_path=live_sock, engine=ResolvedContainerEngine.PODMAN)
    finally:
        live_srv.close()

    # DOCKER_CONTEXT overrides saved currentContext in ~/.docker/config.json
    fake_home = tmp_path / "home"
    for name, host in (("saved-box", "tcp://10.0.0.1:2376"), ("env-box", "tcp://10.20.30.40:2376")):
        ctx_hash = hashlib.sha256(name.encode("utf-8")).hexdigest()
        meta_dir = fake_home / ".docker" / "contexts" / "meta" / ctx_hash
        meta_dir.mkdir(parents=True)
        (meta_dir / "meta.json").write_bytes(msgspec.json.encode({"Endpoints": {"docker": {"Host": host}}}))
    (fake_home / ".docker" / "config.json").write_bytes(msgspec.json.encode({"currentContext": "saved-box"}))
    resolved_ctx = resolve_docker_endpoint(
        engine=ContainerEngine.DOCKER,
        env={"DOCKER_CONTEXT": "env-box", "DOCKER_TLS_VERIFY": "1"},
        home=fake_home,
    )
    assert resolved_ctx == TcpHttpEndpoint(
        base_url=EndpointUrl(value="https://10.20.30.40:2376"),
        tls_verify=True,
    )

    # cli_env binds CLI subprocesses to the exact endpoint and clears conflicting DOCKER_CONTEXT
    with DockerEngineClient(resolved_ctx) as remote_client:
        env = remote_client.cli_env({"DOCKER_CONTEXT": "other"})
        assert env["DOCKER_HOST"] == "tcp://10.20.30.40:2376"
        assert env["DOCKER_TLS_VERIFY"] == "1"
        assert "DOCKER_CONTEXT" not in env


@pytest.mark.parametrize(
    ("engine", "dead", "live", "clis", "expected"),
    [
        pytest.param(ContainerEngine.AUTO, ("xdg_docker",), ("podman",), ("docker",), "podman", id="podman"),
        pytest.param(ContainerEngine.AUTO, ("rootful",), ("xdg_docker",), ("docker",), "xdg_docker", id="rootless"),
        pytest.param(ContainerEngine.DOCKER, ("rootful",), ("xdg_docker",), ("docker",), "xdg_docker", id="docker"),
        pytest.param(ContainerEngine.AUTO, ("rootful",), ("desktop",), ("docker",), "desktop", id="desktop"),
        pytest.param(ContainerEngine.AUTO, (), ("rootful", "podman"), ("docker",), "rootful", id="both-live"),
        pytest.param(ContainerEngine.AUTO, ("xdg_docker",), (), ("docker", "podman"), "xdg_docker", id="none-live"),
        pytest.param(ContainerEngine.AUTO, ("xdg_docker",), (), ("podman",), "podman-cli", id="podman-cli"),
    ],
)
def test_endpoint_resolution_passes_over_socket_files_nothing_listens_on(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    engine: ContainerEngine,
    dead: tuple[str, ...],
    live: tuple[str, ...],
    clis: tuple[str, ...],
    expected: str,
) -> None:
    paths = {
        "rootful": tmp_path / "run" / "docker.sock",
        "xdg_docker": tmp_path / "xdg" / "docker.sock",
        "desktop": tmp_path / "home" / ".docker" / "run" / "docker.sock",
        "podman": tmp_path / "xdg" / "podman" / "podman.sock",
    }
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)

    def _which(name: str) -> str | None:
        return f"/usr/bin/{name}" if name in clis else None

    # The fixed host paths move into tmp_path, so an engine running on the test host never answers.
    monkeypatch.setattr(docker_api_mod, "DEFAULT_DOCKER_SOCKET", paths["rootful"])
    monkeypatch.setattr(docker_api_mod, "DEFAULT_ROOTFUL_PODMAN_SOCKET", tmp_path / "run" / "podman" / "podman.sock")
    monkeypatch.setattr(docker_api_mod.os, "getuid", lambda: -1)
    monkeypatch.setattr(docker_api_mod.shutil, "which", _which)
    for key in dead:
        stale = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        stale.bind(str(paths[key]))
        stale.close()
    servers = [_MockDockerServer(paths[key]) for key in live]
    try:
        endpoint = resolve_docker_endpoint(
            engine=engine, env={"XDG_RUNTIME_DIR": str(tmp_path / "xdg")}, home=tmp_path / "home"
        )
        if expected == "podman-cli":
            assert endpoint == DaemonlessPodmanEndpoint(binary=Path("/usr/bin/podman"))
            return
        kind = ResolvedContainerEngine.PODMAN if expected == "podman" else ResolvedContainerEngine.DOCKER
        assert endpoint == UnixSocketEndpoint(socket_path=paths[expected], engine=kind)
        with DockerEngineClient(endpoint, timeout_seconds=1.0) as client:
            if expected in live:
                assert client.ping() is True
            else:
                with pytest.raises(DockerNotRunningError):
                    client.ping()
    finally:
        for server in servers:
            server.close()


@pytest.mark.skipif(getattr(os, "geteuid", lambda: -1)() == 0, reason="root opens a mode-000 socket")
@pytest.mark.parametrize(
    ("engine", "live", "expected"),
    [
        pytest.param(ContainerEngine.AUTO, ("podman",), "podman", id="podman"),
        pytest.param(ContainerEngine.DOCKER, ("xdg_docker",), "xdg_docker", id="rootless"),
        pytest.param(ContainerEngine.AUTO, (), "rootful", id="nothing-else"),
    ],
)
def test_a_docker_socket_closed_to_this_user_yields_to_one_that_answers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    engine: ContainerEngine,
    live: tuple[str, ...],
    expected: str,
) -> None:
    paths = {
        "rootful": tmp_path / "run" / "docker.sock",
        "xdg_docker": tmp_path / "xdg" / "docker.sock",
        "podman": tmp_path / "xdg" / "podman" / "podman.sock",
    }
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(docker_api_mod, "DEFAULT_DOCKER_SOCKET", paths["rootful"])
    monkeypatch.setattr(docker_api_mod, "DEFAULT_ROOTFUL_PODMAN_SOCKET", tmp_path / "run" / "podman" / "podman.sock")
    monkeypatch.setattr(docker_api_mod.os, "getuid", lambda: -1)

    def _which(name: str) -> str | None:
        return f"/usr/bin/{name}" if name == "docker" else None

    monkeypatch.setattr(docker_api_mod.shutil, "which", _which)
    servers = [_MockDockerServer(paths[key]) for key in ("rootful", *live)]
    paths["rootful"].chmod(0)
    try:
        endpoint = resolve_docker_endpoint(
            engine=engine, env={"XDG_RUNTIME_DIR": str(tmp_path / "xdg")}, home=tmp_path / "home"
        )
        kind = ResolvedContainerEngine.PODMAN if expected == "podman" else ResolvedContainerEngine.DOCKER
        assert endpoint == UnixSocketEndpoint(socket_path=paths[expected], engine=kind)
        with DockerEngineClient(endpoint, timeout_seconds=1.0) as client:
            if expected in live:
                assert client.ping() is True
            else:
                with pytest.raises(DockerPermissionDeniedError):
                    client.ping()
    finally:
        for server in servers:
            server.close()


@pytest.mark.skipif(getattr(os, "geteuid", lambda: -1)() == 0, reason="root opens a mode-000 socket")
@pytest.mark.parametrize("engine", [ContainerEngine.AUTO, ContainerEngine.PODMAN])
def test_a_podman_socket_closed_to_this_user_is_kept_so_the_error_names_the_permission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, engine: ContainerEngine
) -> None:
    rootful = tmp_path / "run" / "podman" / "podman.sock"
    rootful.parent.mkdir(parents=True)
    monkeypatch.setattr(docker_api_mod, "DEFAULT_DOCKER_SOCKET", tmp_path / "run" / "docker.sock")
    monkeypatch.setattr(docker_api_mod, "DEFAULT_ROOTFUL_PODMAN_SOCKET", rootful)
    monkeypatch.setattr(docker_api_mod.os, "getuid", lambda: -1)

    def _which(_name: str) -> str | None:
        return None

    monkeypatch.setattr(docker_api_mod.shutil, "which", _which)
    server = _MockDockerServer(rootful)
    rootful.chmod(0)
    try:
        endpoint = resolve_docker_endpoint(
            engine=engine, env={"XDG_RUNTIME_DIR": str(tmp_path / "xdg")}, home=tmp_path / "home"
        )
        assert endpoint == UnixSocketEndpoint(socket_path=rootful, engine=ResolvedContainerEngine.PODMAN)
        with DockerEngineClient(endpoint, timeout_seconds=1.0) as client, pytest.raises(DockerPermissionDeniedError):
            client.ping()
    finally:
        server.close()


def test_podman_info_decodes_oci_runtime_object() -> None:
    payload = msgspec.json.encode(
        {
            "version": {"Version": "5.4.2"},
            "host": {
                "arch": "amd64",
                "cpus": 16,
                "memTotal": 64 * 1024**3,
                "ociRuntime": {"name": "crun", "path": "/usr/bin/crun"},
                "security": {"rootless": True},
            },
            "store": {"graphRoot": "/home/user/.local/share/containers/storage"},
        }
    )
    parsed = msgspec.json.decode(payload, type=_WirePodmanInfo)
    assert parsed.host.oci_runtime_name == "crun"
    assert parsed.host.security.rootless is True
    assert isinstance(DaemonlessPodmanEndpoint(binary=Path("/usr/bin/podman")), DaemonlessPodmanEndpoint)


def test_demux_docker_logs_passes_raw_tty_bytes_through() -> None:
    assert demux_docker_logs(b"plain tty output\n") == "plain tty output\n"


def test_tcp_socket_tuning_includes_nodelay_and_keepalive() -> None:
    opts = build_tcp_socket_options(SocketTuning())
    assert (socket.IPPROTO_TCP, socket.TCP_NODELAY, 1) in opts
    assert (socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1) in opts


class _RolloutHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path == "/health":
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ok")
            return
        if self.path == "/v1/models":
            body = msgspec.json.encode({"data": [{"id": "Qwen/Qwen3-4B-Instruct-2507"}]})
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def log_message(self, format: str, *args: object) -> None:
        _ = (format, args)


def test_modern_http_transport_probes_rollout_server() -> None:
    httpd = HTTPServer(("127.0.0.1", 0), _RolloutHandler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        with ModernHttpTransport(timeout_seconds=3.0) as http:
            probe = probe_rollout_server(
                ProbeServerRequest(endpoint=EndpointUrl(value=f"http://127.0.0.1:{port}")),
                http=http,
            )
            assert probe.healthy is True
            assert probe.models == ("Qwen/Qwen3-4B-Instruct-2507",)
            assert probe.latency_ms >= 0.0
    finally:
        httpd.shutdown()
        httpd.server_close()
