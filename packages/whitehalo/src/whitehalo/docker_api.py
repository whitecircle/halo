"""Typed Docker & Podman (rootless/rootful) Engine API client over ``AF_UNIX``, TCP/HTTPS, or daemonless CLI."""

from __future__ import annotations

import hashlib
import os
import platform
import shutil
import socket
import struct
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from urllib.parse import quote

import msgspec

from whitehalo.errors import (
    DockerApiError,
    DockerNotInstalledError,
    DockerNotRunningError,
    InvalidConfigError,
    InvalidRequestError,
    ServerUnreachableError,
)
from whitehalo.transport import HttpResponse, ModernHttpTransport, UnixHttpTransport, strip_userinfo
from whitehalo.types import (
    ContainerEngine,
    ContainerEngineInfo,
    ContainerId,
    ContainerStatus,
    EndpointUrl,
    ImageRef,
    JobSnapshot,
    ResolvedContainerEngine,
)

DEFAULT_DOCKER_SOCKET = Path("/var/run/docker.sock")
DEFAULT_ROOTFUL_PODMAN_SOCKET = Path("/run/podman/podman.sock")
HALO_CONTAINER_LABEL = "ai.whitecircle.whitehalo"


# --- Wire DTO Helpers ---


def _empty_runtimes() -> dict[str, _WireRuntimeEntry]:
    return {}


def _empty_str_list() -> list[str]:
    return []


class _WireRuntimeEntry(msgspec.Struct, frozen=True, kw_only=True):
    path: str = ""


class _WireDockerInfo(msgspec.Struct, frozen=True, kw_only=True):
    server_version: str = msgspec.field(name="ServerVersion", default="")
    default_runtime: str = msgspec.field(name="DefaultRuntime", default="runc")
    runtimes: dict[str, _WireRuntimeEntry] = msgspec.field(name="Runtimes", default_factory=_empty_runtimes)
    architecture: str = msgspec.field(name="Architecture", default="")
    ncpu: int = msgspec.field(name="NCPU", default=0)
    mem_total: int = msgspec.field(name="MemTotal", default=0)
    docker_root_dir: str = msgspec.field(name="DockerRootDir", default="")
    security_options: list[str] = msgspec.field(name="SecurityOptions", default_factory=_empty_str_list)


class _WirePodmanVersion(msgspec.Struct, frozen=True, kw_only=True):
    version: str = msgspec.field(name="Version", default="")


class _WirePodmanSecurity(msgspec.Struct, frozen=True, kw_only=True):
    rootless: bool = False


class _WirePodmanOciRuntime(msgspec.Struct, frozen=True, kw_only=True):
    name: str = ""
    path: str = ""


class _WirePodmanHost(msgspec.Struct, frozen=True, kw_only=True):
    arch: str = ""
    cpus: int = 0
    mem_total: int = msgspec.field(name="memTotal", default=0)
    oci_runtime: _WirePodmanOciRuntime | str | None = msgspec.field(name="ociRuntime", default=None)
    security: _WirePodmanSecurity = msgspec.field(default_factory=_WirePodmanSecurity)

    @property
    def oci_runtime_name(self) -> str:
        """Extract OCI runtime name whether Podman emits an object (5.x) or bare string."""
        if isinstance(self.oci_runtime, _WirePodmanOciRuntime):
            return self.oci_runtime.name
        if isinstance(self.oci_runtime, str):
            return self.oci_runtime
        return ""


class _WirePodmanStore(msgspec.Struct, frozen=True, kw_only=True):
    graph_root: str = msgspec.field(name="graphRoot", default="")


class _WirePodmanInfo(msgspec.Struct, frozen=True, kw_only=True):
    version: _WirePodmanVersion = msgspec.field(default_factory=_WirePodmanVersion)
    host: _WirePodmanHost = msgspec.field(default_factory=_WirePodmanHost)
    store: _WirePodmanStore = msgspec.field(default_factory=_WirePodmanStore)


class _WireImageConfig(msgspec.Struct, frozen=True, kw_only=True):
    labels: dict[str, str] | None = msgspec.field(name="Labels", default=None)


class _WireImageInspect(msgspec.Struct, frozen=True, kw_only=True):
    image_id: str = msgspec.field(name="Id", default="")
    size: int = msgspec.field(name="Size", default=0)
    repo_tags: list[str] = msgspec.field(name="RepoTags", default_factory=_empty_str_list)
    config: _WireImageConfig | None = msgspec.field(name="Config", default=None)
    labels: dict[str, str] | None = msgspec.field(name="Labels", default=None)


class _WireContainerSummary(msgspec.Struct, frozen=True, kw_only=True):
    container_id: str = msgspec.field(name="Id", default="")
    names: list[str] = msgspec.field(name="Names", default_factory=_empty_str_list)
    image: str = msgspec.field(name="Image", default="")
    state: str = msgspec.field(name="State", default="unknown")
    labels: dict[str, str] | None = msgspec.field(name="Labels", default=None)


class _WireContainerState(msgspec.Struct, frozen=True, kw_only=True):
    status: str = msgspec.field(name="Status", default="unknown")
    exit_code: int | None = msgspec.field(name="ExitCode", default=None)


class _WireContainerConfig(msgspec.Struct, frozen=True, kw_only=True):
    image: str = msgspec.field(name="Image", default="")


class _WireContainerInspect(msgspec.Struct, frozen=True, kw_only=True):
    container_id: str = msgspec.field(name="Id", default="")
    name: str = msgspec.field(name="Name", default="")
    state: _WireContainerState = msgspec.field(name="State", default_factory=_WireContainerState)
    config: _WireContainerConfig = msgspec.field(name="Config", default_factory=_WireContainerConfig)


class _WireWaitResponse(msgspec.Struct, frozen=True, kw_only=True):
    status_code: int = msgspec.field(name="StatusCode", default=1)


class _WireDockerConfig(msgspec.Struct, frozen=True, kw_only=True):
    current_context: str = msgspec.field(name="currentContext", default="")


class _WireContextDockerEndpoint(msgspec.Struct, frozen=True, kw_only=True):
    host: str = msgspec.field(name="Host", default="")


class _WireContextEndpoints(msgspec.Struct, frozen=True, kw_only=True):
    docker: _WireContextDockerEndpoint | None = None


class _WireContextMeta(msgspec.Struct, frozen=True, kw_only=True):
    endpoints: _WireContextEndpoints = msgspec.field(name="Endpoints", default_factory=_WireContextEndpoints)


# --- Public Endpoint & Inspection Models ---


class UnixSocketEndpoint(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True, tag="unix"):
    """Local Docker or Podman Unix domain socket endpoint."""

    socket_path: Path = DEFAULT_DOCKER_SOCKET
    engine: ResolvedContainerEngine = ResolvedContainerEngine.DOCKER


class TcpHttpEndpoint(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True, tag="tcp"):
    """Remote Docker or Podman TCP/HTTPS endpoint (with optional ``DOCKER_TLS_VERIFY`` / ``DOCKER_CERT_PATH``)."""

    base_url: EndpointUrl
    engine: ResolvedContainerEngine = ResolvedContainerEngine.DOCKER
    tls_verify: bool = False
    cert_dir: Path | None = None


class DaemonlessPodmanEndpoint(
    msgspec.Struct,
    frozen=True,
    kw_only=True,
    forbid_unknown_fields=True,
    tag="podman-cli",
):
    """Daemonless local Podman execution (when ``podman.socket`` is not active)."""

    binary: Path


type DockerEndpoint = UnixSocketEndpoint | TcpHttpEndpoint | DaemonlessPodmanEndpoint


class InspectedImage(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """Normalized metadata for a locally present container image."""

    image_id: str
    size_bytes: int
    version_label: str | None
    repo_tags: tuple[str, ...]


def has_nvidia_cdi_spec(*, home: Path | None = None) -> bool:
    """Return ``True`` if an NVIDIA CDI specification exists (used by Podman and modern Docker)."""
    user_home = Path.home() if home is None else home
    candidates = (
        Path("/etc/cdi/nvidia.yaml"),
        Path("/etc/cdi/nvidia.json"),
        Path("/var/run/cdi/nvidia.yaml"),
        Path("/var/run/cdi/nvidia.json"),
        user_home / ".config" / "cdi" / "nvidia.yaml",
        user_home / ".config" / "cdi" / "nvidia.json",
    )
    return any(path.is_file() for path in candidates)


def _resolve_tls_cert_dir(
    env: Mapping[str, str],
    *,
    tls_verify: bool,
    home: Path | None,
) -> Path | None:
    raw_cert_path = env.get("DOCKER_CERT_PATH", "").strip()
    if raw_cert_path:
        cert_dir = Path(raw_cert_path).expanduser()
        if not cert_dir.is_dir():
            raise InvalidConfigError(
                f"DOCKER_CERT_PATH does not point to an existing directory: {cert_dir}",
                hint="Point DOCKER_CERT_PATH to a directory containing ca.pem, cert.pem, and key.pem.",
            )
        return cert_dir.resolve()
    if tls_verify:
        default_dir = (Path.home() if home is None else home) / ".docker"
        if (default_dir / "ca.pem").is_file() or (default_dir / "cert.pem").is_file():
            return default_dir.resolve()
    return None


def _parse_host_uri(
    raw: str,
    *,
    engine: ResolvedContainerEngine,
    tls_verify: bool,
    env: Mapping[str, str],
    home: Path | None = None,
) -> UnixSocketEndpoint | TcpHttpEndpoint | None:
    cleaned = raw.strip()
    if not cleaned:
        return None
    if cleaned.startswith("unix://"):
        return UnixSocketEndpoint(socket_path=Path(cleaned.removeprefix("unix://")), engine=engine)
    if cleaned.startswith("tcp://"):
        if engine is ResolvedContainerEngine.PODMAN:
            # Podman's CONTAINER_HOST does not use Docker's DOCKER_TLS_VERIFY / DOCKER_CERT_PATH.
            return TcpHttpEndpoint(
                base_url=EndpointUrl(value="http://" + cleaned.removeprefix("tcp://").rstrip("/")),
                engine=engine,
                tls_verify=False,
                cert_dir=None,
            )
        if tls_verify:
            cert_dir = _resolve_tls_cert_dir(env, tls_verify=True, home=home)
            return TcpHttpEndpoint(
                base_url=EndpointUrl(value="https://" + cleaned.removeprefix("tcp://").rstrip("/")),
                engine=engine,
                tls_verify=True,
                cert_dir=cert_dir,
            )
        return TcpHttpEndpoint(
            base_url=EndpointUrl(value="http://" + cleaned.removeprefix("tcp://").rstrip("/")),
            engine=engine,
            tls_verify=False,
            cert_dir=None,
        )
    if cleaned.startswith("https://"):
        if engine is ResolvedContainerEngine.PODMAN:
            raise InvalidRequestError(
                f"Unsupported Podman remote TLS URI {cleaned!r}: Podman CLI does not use Docker TLS environment variables.",
                hint="Tunnel the remote Podman Unix socket locally or connect over a local podman.sock.",
            )
        cert_dir = _resolve_tls_cert_dir(env, tls_verify=True, home=home)
        return TcpHttpEndpoint(
            base_url=EndpointUrl(value=cleaned.rstrip("/")),
            engine=engine,
            tls_verify=True,
            cert_dir=cert_dir,
        )
    if cleaned.startswith("http://"):
        return TcpHttpEndpoint(
            base_url=EndpointUrl(value=cleaned.rstrip("/")),
            engine=engine,
            tls_verify=False,
            cert_dir=None,
        )
    if cleaned.startswith("npipe://") and engine is ResolvedContainerEngine.DOCKER:
        # Native Windows never gets here, so a named pipe is a Windows setting read on a POSIX host, such as WSL.
        raise InvalidRequestError(
            f"Unsupported container host URI {cleaned!r}: a Windows named pipe cannot be reached from this host; only unix://, tcp://, http://, and https:// are supported.",
            hint="Inside a WSL 2 distro, switch to the `default` Docker context (`docker context use default`, and unset DOCKER_HOST and DOCKER_CONTEXT). With Docker Desktop on the WSL 2 engine and WSL integration on for the distro, that context reaches /var/run/docker.sock.",
        )
    raise InvalidRequestError(
        f"Unsupported container host URI {cleaned!r}: only unix://, tcp://, http://, and https:// are supported.",
        hint="For SSH Docker hosts, tunnel the remote daemon (`ssh -L ...`) or expose a TLS-authenticated tcp:// endpoint with DOCKER_TLS_VERIFY=1 and DOCKER_CERT_PATH.",
    )


def _unix_socket_answers(path: Path) -> bool | None:
    """``True`` if ``path`` accepts a quick AF_UNIX connect, ``None`` if it refuses this user (EACCES), else ``False``
    (no file, or a stale one nothing listens on)."""
    if not path.exists():
        return False
    af_unix = getattr(socket, "AF_UNIX", None)
    if not isinstance(af_unix, int):
        return False
    sock = socket.socket(af_unix, socket.SOCK_STREAM)
    sock.settimeout(0.25)
    try:
        sock.connect(str(path))
        return True
    except PermissionError:
        return None
    except OSError:
        return False
    finally:
        sock.close()


def _docker_context_host(*, context_name: str | None = None, home: Path | None = None) -> str | None:
    """Resolve a named Docker context (or ``currentContext`` from ``~/.docker/config.json``) to its Host URI."""
    docker_dir = (Path.home() if home is None else home) / ".docker"
    ctx = context_name.strip() if context_name is not None else ""
    if not ctx:
        config_path = docker_dir / "config.json"
        if not config_path.is_file():
            return None
        try:
            cfg = msgspec.json.decode(config_path.read_bytes(), type=_WireDockerConfig)
        except (OSError, msgspec.DecodeError):
            return None
        ctx = cfg.current_context.strip()
    if not ctx or ctx == "default":
        return None
    ctx_hash = hashlib.sha256(ctx.encode("utf-8")).hexdigest()
    meta_path = docker_dir / "contexts" / "meta" / ctx_hash / "meta.json"
    if not meta_path.is_file():
        return None
    try:
        meta = msgspec.json.decode(meta_path.read_bytes(), type=_WireContextMeta)
    except (OSError, msgspec.DecodeError):
        return None
    if meta.endpoints.docker is None or not meta.endpoints.docker.host:
        return None
    return meta.endpoints.docker.host


def _candidate_podman_sockets(env: Mapping[str, str]) -> tuple[Path, ...]:
    candidates: list[Path] = []
    xdg = env.get("XDG_RUNTIME_DIR", "").strip()
    if xdg:
        candidates.append(Path(xdg) / "podman" / "podman.sock")
    getuid = getattr(os, "getuid", None)
    if callable(getuid):
        uid = getuid()
        if isinstance(uid, int):
            candidates.append(Path(f"/run/user/{uid}/podman/podman.sock"))
    candidates.append(DEFAULT_ROOTFUL_PODMAN_SOCKET)
    return tuple(candidates)


def _candidate_docker_sockets(env: Mapping[str, str], *, home: Path | None = None) -> tuple[Path, ...]:
    user_home = Path.home() if home is None else home
    candidates: list[Path] = [DEFAULT_DOCKER_SOCKET]
    xdg = env.get("XDG_RUNTIME_DIR", "").strip()
    if xdg:
        candidates.append(Path(xdg) / "docker.sock")
    getuid = getattr(os, "getuid", None)
    if callable(getuid):
        uid = getuid()
        if isinstance(uid, int):
            candidates.append(Path(f"/run/user/{uid}/docker.sock"))
    candidates.append(user_home / ".docker" / "run" / "docker.sock")
    return tuple(candidates)


def resolve_docker_endpoint(
    docker_host: str | None = None,
    *,
    engine: ContainerEngine = ContainerEngine.AUTO,
    env: Mapping[str, str] | None = None,
    home: Path | None = None,
) -> DockerEndpoint:
    """Resolve the active Docker or Podman endpoint (socket, remote TCP/HTTPS, or daemonless Podman CLI).

    A Docker socket file that refuses the connect, stale or closed to this user, is a last resort: it is returned only
    when no Docker socket accepts it and, under ``AUTO``, the Podman fallback finds nothing either. On native Windows it
    raises ``InvalidRequestError`` before reading any engine setting.
    """
    if sys.platform == "win32":
        raise InvalidRequestError(
            "whitehalo cannot drive a container engine from native Windows: a launch needs POSIX mount paths and file descriptor passing, which native Windows lacks under Docker and Podman alike.",
            hint="Run whitehalo inside a WSL 2 distro, with Docker Desktop on the WSL 2 engine and WSL integration turned on for that distro (Settings > Resources > WSL integration), or with a Docker daemon running in the distro.",
        )
    source = os.environ if env is None else env
    tls_verify = source.get("DOCKER_TLS_VERIFY", "").strip().lower() in ("1", "true", "yes")

    requested = engine
    if requested is ContainerEngine.AUTO:
        env_engine = source.get("WHITEHALO_ENGINE", "").strip().lower()
        if env_engine == ContainerEngine.PODMAN.value:
            requested = ContainerEngine.PODMAN
        elif env_engine == ContainerEngine.DOCKER.value:
            requested = ContainerEngine.DOCKER

    if requested is ContainerEngine.PODMAN:
        raw_podman = docker_host if docker_host is not None else source.get("CONTAINER_HOST", "")
        parsed = _parse_host_uri(
            raw_podman, engine=ResolvedContainerEngine.PODMAN, tls_verify=False, env=source, home=home
        )
        if parsed is not None:
            return parsed
        for sock in _candidate_podman_sockets(source):
            if _unix_socket_answers(sock) is not False:
                return UnixSocketEndpoint(socket_path=sock, engine=ResolvedContainerEngine.PODMAN)
        podman_bin = shutil.which("podman")
        if podman_bin is not None:
            return DaemonlessPodmanEndpoint(binary=Path(podman_bin))
        return UnixSocketEndpoint(
            socket_path=_candidate_podman_sockets(source)[0],
            engine=ResolvedContainerEngine.PODMAN,
        )

    raw_docker = docker_host if docker_host is not None else source.get("DOCKER_HOST", "")
    parsed_docker = _parse_host_uri(
        raw_docker, engine=ResolvedContainerEngine.DOCKER, tls_verify=tls_verify, env=source, home=home
    )
    if parsed_docker is not None:
        return parsed_docker

    if docker_host is None:
        env_ctx = source.get("DOCKER_CONTEXT", "").strip() or None
        ctx_host = _docker_context_host(context_name=env_ctx, home=home)
        if ctx_host is not None:
            parsed_ctx = _parse_host_uri(
                ctx_host, engine=ResolvedContainerEngine.DOCKER, tls_verify=tls_verify, env=source, home=home
            )
            if parsed_ctx is not None:
                return parsed_ctx

    docker_sockets = _candidate_docker_sockets(source, home=home)
    for sock in docker_sockets:
        if _unix_socket_answers(sock):
            return UnixSocketEndpoint(socket_path=sock, engine=ResolvedContainerEngine.DOCKER)

    if requested is ContainerEngine.AUTO:
        raw_podman = source.get("CONTAINER_HOST", "")
        parsed_podman = _parse_host_uri(
            raw_podman, engine=ResolvedContainerEngine.PODMAN, tls_verify=False, env=source, home=home
        )
        if parsed_podman is not None:
            return parsed_podman
        for sock in _candidate_podman_sockets(source):
            if _unix_socket_answers(sock) is not False:
                return UnixSocketEndpoint(socket_path=sock, engine=ResolvedContainerEngine.PODMAN)
        if shutil.which("docker") is None:
            podman_bin = shutil.which("podman")
            if podman_bin is not None:
                return DaemonlessPodmanEndpoint(binary=Path(podman_bin))

    # A socket file left behind or closed to this user names that Docker daemon, so the error points at it.
    stale = next((sock for sock in docker_sockets if sock.exists()), DEFAULT_DOCKER_SOCKET)
    return UnixSocketEndpoint(socket_path=stale, engine=ResolvedContainerEngine.DOCKER)


def _normalize_status(raw: str) -> ContainerStatus:
    lowered = raw.strip().lower()
    for member in ContainerStatus:
        if member.value == lowered:
            return member
    return ContainerStatus.UNKNOWN


def demux_docker_logs(raw: bytes) -> str:
    """Decode Docker multiplexed stdout/stderr frames (8-byte header) or raw TTY bytes."""
    if len(raw) < 8:
        return raw.decode("utf-8", errors="replace")
    parts: list[bytes] = []
    offset = 0
    total = len(raw)
    while offset + 8 <= total:
        stream_type = raw[offset]
        if stream_type not in (0, 1, 2) or raw[offset + 1 : offset + 4] != b"\x00\x00\x00":
            return raw.decode("utf-8", errors="replace")
        frame_len = struct.unpack(">I", raw[offset + 4 : offset + 8])[0]
        end = offset + 8 + frame_len
        if end > total:
            return raw.decode("utf-8", errors="replace")
        parts.append(raw[offset + 8 : end])
        offset = end
    if offset != total:
        return raw.decode("utf-8", errors="replace")
    return b"".join(parts).decode("utf-8", errors="replace")


def _local_storage_free_bytes(path_str: str) -> tuple[Path | None, int | None]:
    if not path_str.strip():
        return None, None
    path = Path(path_str)
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        return path, shutil.disk_usage(probe).free
    except OSError:
        return path, None


def _find_wsl_socket_hint(endpoint: UnixSocketEndpoint) -> str | None:
    """The remedy for Docker's default socket missing inside WSL, or ``None`` so the default hint stands."""
    if (
        endpoint.engine is not ResolvedContainerEngine.DOCKER
        or endpoint.socket_path != DEFAULT_DOCKER_SOCKET
        or "microsoft" not in platform.release().lower()
    ):
        return None
    # The socket is in the distro only while Docker Desktop runs, so a missing one usually means it is stopped.
    return (
        "Start Docker Desktop on Windows with the WSL 2 engine and WSL integration turned on for this distro "
        "(Settings > Resources > WSL integration), or start a Docker daemon in the distro. Docker Desktop puts no "
        "socket in a distro under Docker VMM or in a WSL 1 distro (`wsl --set-version <distro> 2` converts one)."
    )


class DockerEngineClient:
    """Typed client for Docker and Podman (over ``AF_UNIX``, TCP/HTTPS, or the daemonless Podman CLI)."""

    def __init__(
        self,
        endpoint: DockerEndpoint | None = None,
        *,
        engine: ContainerEngine = ContainerEngine.AUTO,
        http_transport: ModernHttpTransport | None = None,
        timeout_seconds: float = 5.0,
    ) -> None:
        self._endpoint = endpoint or resolve_docker_endpoint(engine=engine)
        self._timeout_seconds = timeout_seconds
        self._unix: UnixHttpTransport | None = None
        self._owns_http = False
        self._http = http_transport

        if isinstance(self._endpoint, UnixSocketEndpoint):
            self._unix = UnixHttpTransport(
                self._endpoint.socket_path,
                timeout_seconds=timeout_seconds,
                missing_socket_hint=_find_wsl_socket_hint(self._endpoint),
            )
        elif isinstance(self._endpoint, TcpHttpEndpoint) and self._http is None:
            self._http = ModernHttpTransport(timeout_seconds=timeout_seconds)
            self._owns_http = True

    @property
    def endpoint(self) -> DockerEndpoint:
        """Configured engine endpoint."""
        return self._endpoint

    @property
    def engine_kind(self) -> ResolvedContainerEngine:
        """Concrete engine backing this client (``docker`` or ``podman``)."""
        if isinstance(self._endpoint, DaemonlessPodmanEndpoint):
            return ResolvedContainerEngine.PODMAN
        return self._endpoint.engine

    @property
    def is_remote(self) -> bool:
        """Return ``True`` when talking to a remote TCP/HTTPS Docker or Podman node."""
        return isinstance(self._endpoint, TcpHttpEndpoint)

    def cli_host_uri(self) -> str | None:
        """Return the ``DOCKER_HOST`` / ``CONTAINER_HOST`` URI matching this client's endpoint."""
        if isinstance(self._endpoint, UnixSocketEndpoint):
            return f"unix://{self._endpoint.socket_path.as_posix()}"
        if isinstance(self._endpoint, TcpHttpEndpoint):
            base = self._endpoint.base_url.value.rstrip("/")
            if base.startswith("http://"):
                return "tcp://" + base.removeprefix("http://")
            if base.startswith("https://"):
                return "tcp://" + base.removeprefix("https://")
            return base
        return None

    def cli_env(self, base_env: Mapping[str, str] | None = None) -> dict[str, str]:
        """Build a subprocess environment that binds the CLI to the exact same daemon as this client."""
        merged = dict(os.environ if base_env is None else base_env)
        uri = self.cli_host_uri()
        if uri is None:
            return merged
        if self.engine_kind is ResolvedContainerEngine.DOCKER:
            merged["DOCKER_HOST"] = uri
            merged.pop("DOCKER_CONTEXT", None)
            if isinstance(self._endpoint, TcpHttpEndpoint):
                if self._endpoint.tls_verify or self._endpoint.base_url.value.startswith("https://"):
                    merged["DOCKER_TLS_VERIFY"] = "1"
                if self._endpoint.cert_dir is not None:
                    merged["DOCKER_CERT_PATH"] = str(self._endpoint.cert_dir)
        else:
            merged["CONTAINER_HOST"] = uri
        return merged

    def close(self) -> None:
        """Close the Unix socket or HTTP transport owned by this client."""
        if self._unix is not None:
            self._unix.close()
        if self._owns_http and self._http is not None:
            self._http.close()

    def __enter__(self) -> DockerEngineClient:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _run_podman_cli(
        self, args: list[str], *, timeout_seconds: float | None = None
    ) -> subprocess.CompletedProcess[bytes]:
        if not isinstance(self._endpoint, DaemonlessPodmanEndpoint):
            raise DockerApiError("Daemonless Podman CLI called on non-daemonless endpoint.")
        try:
            return subprocess.run(
                [str(self._endpoint.binary), *args],
                capture_output=True,
                timeout=self._timeout_seconds if timeout_seconds is None else timeout_seconds,
                check=False,
            )
        except FileNotFoundError as exc:
            raise DockerNotInstalledError(f"Podman CLI not found at {self._endpoint.binary}") from exc
        except subprocess.SubprocessError as exc:
            raise DockerApiError(f"Podman CLI command failed: {exc}", retryable=True) from exc

    def _tcp_tls_options(self, endpoint: TcpHttpEndpoint) -> tuple[Path | None, tuple[Path, Path] | None]:
        """Return the ``ca.pem`` to verify against (``None``: the system store) and the client cert/key pair."""
        if endpoint.cert_dir is None:
            return None, None
        ca_pem = endpoint.cert_dir / "ca.pem"
        cert_pem = endpoint.cert_dir / "cert.pem"
        key_pem = endpoint.cert_dir / "key.pem"
        if cert_pem.is_file() != key_pem.is_file():
            raise InvalidConfigError(
                f"Incomplete TLS client credentials in {endpoint.cert_dir}: both cert.pem and key.pem are required."
            )
        client_cert = (cert_pem, key_pem) if cert_pem.is_file() else None
        return (ca_pem if ca_pem.is_file() else None), client_cert

    def _request(self, method: str, path: str, *, timeout_seconds: float | None = None) -> HttpResponse:
        if self._unix is not None:
            return self._unix.request(method, path, timeout_seconds=timeout_seconds)
        assert isinstance(self._endpoint, TcpHttpEndpoint)
        assert self._http is not None
        base = self._endpoint.base_url.value.rstrip("/")
        url = f"{base}{path}"
        ca_file, client_cert = self._tcp_tls_options(self._endpoint)
        try:
            return self._http.request(
                method,
                url,
                timeout_seconds=timeout_seconds,
                ca_file=ca_file,
                client_cert=client_cert,
            )
        except ServerUnreachableError as exc:
            raise DockerNotRunningError(
                f"Cannot reach container engine at {strip_userinfo(self._endpoint.base_url.value)}: {exc}"
            ) from exc

    def ping(self) -> bool:
        """Verify Docker daemon (``/_ping``) or daemonless Podman is operational."""
        if isinstance(self._endpoint, DaemonlessPodmanEndpoint):
            res = self._run_podman_cli(["info", "--format", "{{.Version.Version}}"])
            return res.returncode == 0
        resp = self._request("GET", "/_ping")
        return resp.status_code == 200 and resp.body.strip() == b"OK"

    def daemon_info(self) -> ContainerEngineInfo:
        """Query engine metadata into a strictly typed :class:`ContainerEngineInfo`."""
        if isinstance(self._endpoint, DaemonlessPodmanEndpoint):
            return self._podman_cli_info()

        resp = self._request("GET", "/info")
        if resp.status_code != 200:
            raise DockerApiError(f"Container engine /info returned HTTP {resp.status_code}")
        wire = msgspec.json.decode(resp.body, type=_WireDockerInfo)
        runtime_names = tuple(sorted(wire.runtimes))
        is_podman = self.engine_kind is ResolvedContainerEngine.PODMAN
        needs_nvidia = (
            not is_podman
            and wire.default_runtime != "nvidia"
            and "nvidia" in runtime_names
            and "sysbox" in wire.default_runtime
        )
        rootless = any("rootless" in opt.lower() for opt in wire.security_options)
        storage_root: Path | None = None
        storage_free: int | None = None
        if not self.is_remote:
            storage_root, storage_free = _local_storage_free_bytes(wire.docker_root_dir)
        cdi_present = False if self.is_remote else has_nvidia_cdi_spec()
        has_toolkit = (
            "nvidia" in runtime_names
            or cdi_present
            or (not self.is_remote and shutil.which("nvidia-container-cli") is not None)
        )
        return ContainerEngineInfo(
            engine=self.engine_kind,
            server_version=wire.server_version,
            default_runtime=wire.default_runtime,
            runtimes=runtime_names,
            architecture=wire.architecture,
            ncpu=wire.ncpu,
            mem_total_bytes=wire.mem_total,
            needs_nvidia_runtime_flag=needs_nvidia,
            rootless=rootless,
            daemonless=False,
            storage_root=storage_root,
            storage_free_bytes=storage_free,
            has_nvidia_toolkit=has_toolkit,
            has_cdi_nvidia=cdi_present,
        )

    def _podman_cli_info(self) -> ContainerEngineInfo:
        res = self._run_podman_cli(["info", "--format", "json"])
        if res.returncode != 0:
            detail = res.stderr.decode("utf-8", errors="replace").strip()
            raise DockerApiError(f"`podman info --format json` failed: {detail}")
        wire = msgspec.json.decode(res.stdout, type=_WirePodmanInfo)
        storage_root, storage_free = _local_storage_free_bytes(wire.store.graph_root)
        cdi_present = has_nvidia_cdi_spec()
        runtime = wire.host.oci_runtime_name or "crun"
        return ContainerEngineInfo(
            engine=ResolvedContainerEngine.PODMAN,
            server_version=wire.version.version,
            default_runtime=runtime,
            runtimes=(runtime,),
            architecture=wire.host.arch,
            ncpu=wire.host.cpus,
            mem_total_bytes=wire.host.mem_total,
            needs_nvidia_runtime_flag=False,
            rootless=wire.host.security.rootless,
            daemonless=True,
            storage_root=storage_root,
            storage_free_bytes=storage_free,
            has_nvidia_toolkit=cdi_present,
            has_cdi_nvidia=cdi_present,
        )

    def inspect_image(self, ref: ImageRef) -> InspectedImage | None:
        """Inspect a local image by :class:`ImageRef`, returning ``None`` if absent."""
        if isinstance(self._endpoint, DaemonlessPodmanEndpoint):
            res = self._run_podman_cli(["image", "inspect", "--format", "json", ref.full_name])
            if res.returncode != 0:
                return None
            rows = msgspec.json.decode(res.stdout, type=list[_WireImageInspect])
            if not rows:
                return None
            return self._wire_to_inspected_image(rows[0])

        encoded = quote(ref.full_name, safe="")
        resp = self._request("GET", f"/images/{encoded}/json")
        if resp.status_code == 404:
            return None
        if resp.status_code != 200:
            raise DockerApiError(f"Engine /images/{ref.full_name}/json returned HTTP {resp.status_code}")
        wire = msgspec.json.decode(resp.body, type=_WireImageInspect)
        return self._wire_to_inspected_image(wire)

    @staticmethod
    def _wire_to_inspected_image(wire: _WireImageInspect) -> InspectedImage:
        labels = (
            wire.config.labels if wire.config is not None and wire.config.labels is not None else (wire.labels or {})
        )
        version_label = labels.get("org.opencontainers.image.version") or labels.get("version")
        return InspectedImage(
            image_id=wire.image_id,
            size_bytes=wire.size,
            version_label=version_label,
            repo_tags=tuple(wire.repo_tags),
        )

    def list_halo_containers(self, *, include_stopped: bool = False) -> tuple[JobSnapshot, ...]:
        """List containers carrying Halo images or the ``whitehalo`` label."""
        mode = self.engine_kind.to_execution_mode()
        if isinstance(self._endpoint, DaemonlessPodmanEndpoint):
            args = ["ps", "--format", "json"]
            if include_stopped:
                args.append("--all")
            res = self._run_podman_cli(args)
            if res.returncode != 0:
                raise DockerApiError("`podman ps --format json` failed.")
            rows = msgspec.json.decode(res.stdout or b"[]", type=list[_WireContainerSummary])
        else:
            all_flag = "1" if include_stopped else "0"
            resp = self._request("GET", f"/containers/json?all={all_flag}")
            if resp.status_code != 200:
                raise DockerApiError(f"Engine /containers/json returned HTTP {resp.status_code}")
            rows = msgspec.json.decode(resp.body, type=list[_WireContainerSummary])

        snapshots: list[JobSnapshot] = []
        for row in rows:
            labels = row.labels or {}
            is_halo = (
                HALO_CONTAINER_LABEL in labels or row.image.startswith("halo:") or "whitecircle/halo:" in row.image
            )
            if not is_halo:
                continue
            name = row.names[0].lstrip("/") if row.names else None
            snapshots.append(
                JobSnapshot(
                    mode=mode,
                    container_id=ContainerId(value=row.container_id[:12]),
                    pid=None,
                    name=name,
                    status=_normalize_status(row.state),
                    exit_code=None,
                    image=row.image or None,
                )
            )
        return tuple(snapshots)

    def inspect_container(self, container_id: ContainerId) -> JobSnapshot:
        """Fetch live status and exit code for one container."""
        mode = self.engine_kind.to_execution_mode()
        if isinstance(self._endpoint, DaemonlessPodmanEndpoint):
            res = self._run_podman_cli(["inspect", "--format", "json", container_id.value])
            if res.returncode != 0:
                raise DockerApiError(f"`podman inspect {container_id.value}` failed.")
            rows = msgspec.json.decode(res.stdout, type=list[_WireContainerInspect])
            if not rows:
                raise DockerApiError(f"Container not found: {container_id.value}")
            wire = rows[0]
        else:
            encoded = quote(container_id.value, safe="")
            resp = self._request("GET", f"/containers/{encoded}/json")
            if resp.status_code != 200:
                raise DockerApiError(f"Engine /containers/{container_id.value}/json returned HTTP {resp.status_code}")
            wire = msgspec.json.decode(resp.body, type=_WireContainerInspect)

        status = _normalize_status(wire.state.status)
        exit_code = wire.state.exit_code if status in (ContainerStatus.EXITED, ContainerStatus.DEAD) else None
        return JobSnapshot(
            mode=mode,
            container_id=ContainerId(value=wire.container_id[:12] if wire.container_id else container_id.value),
            pid=None,
            name=wire.name.lstrip("/") or None,
            status=status,
            exit_code=exit_code,
            image=wire.config.image or None,
        )

    def container_logs(self, container_id: ContainerId, *, tail: int | None = None) -> str:
        """Read stdout+stderr logs from a container."""
        if isinstance(self._endpoint, DaemonlessPodmanEndpoint):
            args = ["logs"]
            if tail is not None:
                args.extend(["--tail", str(tail)])
            args.append(container_id.value)
            res = self._run_podman_cli(args)
            if res.returncode != 0:
                raise DockerApiError(f"`podman logs {container_id.value}` failed.")
            return (res.stdout + res.stderr).decode("utf-8", errors="replace")

        encoded = quote(container_id.value, safe="")
        tail_param = str(tail) if tail is not None else "all"
        resp = self._request("GET", f"/containers/{encoded}/logs?stdout=1&stderr=1&tail={tail_param}")
        if resp.status_code != 200:
            raise DockerApiError(f"Engine /containers/{container_id.value}/logs returned HTTP {resp.status_code}")
        return demux_docker_logs(resp.body)

    def stop_container(self, container_id: ContainerId, *, timeout_seconds: int = 10) -> None:
        """Request graceful stop for a running container."""
        if isinstance(self._endpoint, DaemonlessPodmanEndpoint):
            res = self._run_podman_cli(
                ["stop", "--time", str(timeout_seconds), container_id.value],
                timeout_seconds=float(timeout_seconds + 10),
            )
            if res.returncode != 0:
                raise DockerApiError(f"`podman stop {container_id.value}` failed.")
            return

        encoded = quote(container_id.value, safe="")
        resp = self._request(
            "POST",
            f"/containers/{encoded}/stop?t={timeout_seconds}",
            timeout_seconds=float(timeout_seconds + 10),
        )
        if resp.status_code not in (204, 304):
            raise DockerApiError(f"Engine /containers/{container_id.value}/stop returned HTTP {resp.status_code}")

    def wait_container(self, container_id: ContainerId, *, timeout_seconds: float | None = None) -> int:
        """Block until the container exits and return its exit code."""
        if isinstance(self._endpoint, DaemonlessPodmanEndpoint):
            res = self._run_podman_cli(
                ["wait", container_id.value],
                timeout_seconds=timeout_seconds if timeout_seconds is not None else 86_400.0,
            )
            if res.returncode != 0:
                raise DockerApiError(f"`podman wait {container_id.value}` failed.")
            raw = res.stdout.decode("utf-8", errors="replace").strip().splitlines()
            return int(raw[-1]) if raw else 0

        encoded = quote(container_id.value, safe="")
        resp = self._request(
            "POST",
            f"/containers/{encoded}/wait",
            timeout_seconds=timeout_seconds if timeout_seconds is not None else 86_400.0,
        )
        if resp.status_code != 200:
            raise DockerApiError(f"Engine /containers/{container_id.value}/wait returned HTTP {resp.status_code}")
        wire = msgspec.json.decode(resp.body, type=_WireWaitResponse)
        return wire.status_code
