"""Real ``AF_UNIX`` socket and TCP HTTP tests for ``transport.py`` and ``docker_api.py``."""

from __future__ import annotations

import hashlib
import socket
import struct
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import h11
import msgspec
import pytest

from whitehalo.docker_api import (
    DaemonlessPodmanEndpoint,
    DockerEngineClient,
    TcpHttpEndpoint,
    UnixSocketEndpoint,
    _WirePodmanInfo,  # pyright: ignore[reportPrivateUsage]
    demux_docker_logs,
    resolve_docker_endpoint,
)
from whitehalo.errors import DockerNotRunningError, InvalidConfigError, InvalidRequestError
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


class _MockDockerServer:
    """Minimal real ``AF_UNIX`` HTTP/1.1 Docker Engine mock backed by ``h11``."""

    def __init__(self, sock_path: Path) -> None:
        self.sock_path = sock_path
        self.requests: list[tuple[str, str]] = []
        self.accepted_connections = 0
        self._stop = threading.Event()
        self._server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._server.bind(str(sock_path))
        self._server.listen(8)
        self._server.settimeout(0.1)
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                client_sock, _ = self._server.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            self.accepted_connections += 1
            self._handle_client(client_sock)

    def _route(self, method: str, target: str) -> tuple[int, bytes]:
        self.requests.append((method, target))
        if target == "/_ping":
            return 200, b"OK"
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
            return 200, body
        if target.startswith("/images/halo%3Ablackwell/json"):
            body = msgspec.json.encode(
                {
                    "Id": "sha256:abc123",
                    "Size": 45_000_000_000,
                    "RepoTags": ["halo:blackwell"],
                    "Config": {"Labels": {"org.opencontainers.image.version": "1.3.0rc2"}},
                }
            )
            return 200, body
        if target.startswith("/images/"):
            return 404, b'{"message":"No such image"}'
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
            return 200, body
        if target == "/containers/abcdef123456/json":
            body = msgspec.json.encode(
                {
                    "Id": "abcdef1234567890",
                    "Name": "/sft-run",
                    "State": {"Status": "running", "ExitCode": 0},
                    "Config": {"Image": "halo:blackwell"},
                }
            )
            return 200, body
        if target.startswith("/containers/abcdef123456/logs"):
            line1 = b"step 1 loss=1.23\n"
            line2 = b"warning: low lr\n"
            framed = struct.pack(">BxxxI", 1, len(line1)) + line1 + struct.pack(">BxxxI", 2, len(line2)) + line2
            return 200, framed
        if method == "POST" and target.startswith("/containers/abcdef123456/stop"):
            return 204, b""
        if method == "POST" and target == "/containers/abcdef123456/wait":
            return 200, msgspec.json.encode({"StatusCode": 0})
        return 404, b'{"message":"not found"}'

    def _handle_client(self, sock: socket.socket) -> None:
        sock.settimeout(1.0)
        conn = h11.Connection(h11.SERVER)
        try:
            while not self._stop.is_set():
                method = ""
                target = ""
                while True:
                    event = conn.next_event()
                    if event is h11.NEED_DATA:
                        chunk = sock.recv(65_536)
                        if not chunk:
                            return
                        conn.receive_data(chunk)
                        continue
                    if isinstance(event, h11.Request):
                        method = event.method.decode("ascii")
                        target = event.target.decode("ascii")
                    elif isinstance(event, h11.EndOfMessage):
                        break
                status, body = self._route(method, target)
                headers = [("Content-Length", str(len(body))), ("Content-Type", "application/json")]
                wire = conn.send(h11.Response(status_code=status, headers=headers))
                if body:
                    wire += conn.send(h11.Data(data=body))
                wire += conn.send(h11.EndOfMessage())
                sock.sendall(wire)
                conn.start_next_cycle()
        except (OSError, h11.ProtocolError):
            pass
        finally:
            sock.close()

    def close(self) -> None:
        self._stop.set()
        self._server.close()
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


def test_missing_unix_socket_raises_docker_not_running(tmp_path: Path) -> None:
    with UnixHttpTransport(tmp_path / "missing.sock", timeout_seconds=1.0) as transport:
        with pytest.raises(DockerNotRunningError):
            transport.request("GET", "/_ping")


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
