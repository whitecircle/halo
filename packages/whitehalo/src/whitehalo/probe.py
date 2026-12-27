"""Host and in-container environment probing: GPUs, driver floor, scratch disk, RDMA, .env hygiene, and rollout servers."""

from __future__ import annotations

import contextlib
import os
import re
import shutil
import subprocess
from collections.abc import Mapping
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

try:
    import resource as _resource
except ImportError:
    _resource = None

import msgspec

from whitehalo._catalog import MAX_TMPDIR_PATH_LENGTH
from whitehalo.errors import ArchDetectionError, ScratchUnavailableError, ServerUnreachableError
from whitehalo.transport import REDIRECT_LIMIT, ModernHttpTransport, strip_userinfo
from whitehalo.types import (
    AutoScratch,
    EndpointUrl,
    ExecutionMode,
    ExplicitScratch,
    GpuArch,
    GpuCompatibility,
    GpuDevice,
    NoScratch,
    ProbeServerRequest,
    RdmaMode,
    ResolvedGpuArch,
    RolloutServerProbe,
    ScratchPolicy,
    ScratchVolume,
)

_MIN_SCRATCH_BYTES = 20_000_000_000
_EXCLUDED_FSTYPES = frozenset({"tmpfs", "overlay", "squashfs", "nfs", "nfs4", "fuse", "autofs"})
_EXCLUDED_MOUNT_PREFIXES = ("/etc/", "/proc/", "/sys/", "/dev/")
_TRUE_STRINGS = frozenset({"1", "true", "yes", "on"})
_FALSE_STRINGS = frozenset({"0", "false", "no", "off"})
_SUPPORTED_CPU_ARCHES = frozenset({"x86_64", "amd64"})


def _empty_model_items() -> list[_WireModelItem]:
    return []


class _WireModelItem(msgspec.Struct, frozen=True, kw_only=True):
    model_id: str = msgspec.field(name="id", default="")


class _WireModelList(msgspec.Struct, frozen=True, kw_only=True):
    data: list[_WireModelItem] = msgspec.field(default_factory=_empty_model_items)


def _has_container_marker() -> bool:
    return Path("/.dockerenv").exists() or Path("/run/.containerenv").exists()


def _inside_halo_image() -> bool:
    """Only Halo's Dockerfile writes ``/etc/cuda_arch``, so beside it no container marker is needed: Kubernetes runtimes
    leave none."""
    has_scripts = Path("/workspace/scripts/training").is_dir()
    has_cli = shutil.which("halo") is not None
    if Path("/etc/cuda_arch").is_file():
        return has_scripts or has_cli
    return has_scripts and has_cli and _has_container_marker()


def detect_execution_mode(env: Mapping[str, str] | None = None) -> ExecutionMode:
    """Detect whether we are executing on a host or already inside a Halo container."""
    source = os.environ if env is None else env
    override = source.get("HALO_IN_CONTAINER", "").strip().lower()
    if override in _TRUE_STRINGS:
        return ExecutionMode.CONTAINER
    if override in _FALSE_STRINGS:
        return ExecutionMode.DOCKER
    return ExecutionMode.CONTAINER if _inside_halo_image() else ExecutionMode.DOCKER


def is_in_container() -> bool:
    """Return ``True`` when executing inside a Halo container runtime."""
    return detect_execution_mode() is ExecutionMode.CONTAINER


def is_halo_repo(directory: Path) -> bool:
    """Return ``True`` if ``directory`` looks like a local ``whitecircle/halo`` repository checkout."""
    return (
        (directory / "halo").is_dir()
        and (directory / "scripts" / "training").is_dir()
        and (directory / "pyproject.toml").is_file()
    )


def is_supported_host_arch(architecture: str) -> bool:
    """Return ``True`` if ``architecture`` matches Halo's published ``x86_64`` images."""
    cleaned = architecture.strip().lower()
    return not cleaned or cleaned in _SUPPORTED_CPU_ARCHES


def can_set_unlimited_memlock() -> bool:
    """Return ``True`` if the current process hard limit allows ``--ulimit memlock=-1``."""
    if _resource is None:
        return True
    try:
        _, hard = _resource.getrlimit(_resource.RLIMIT_MEMLOCK)
    except (OSError, ValueError):
        return True
    return hard == _resource.RLIM_INFINITY


def recommend_arch_for_compute_cap(major: int, minor: int) -> tuple[ResolvedGpuArch | None, GpuCompatibility]:
    """Map an NVIDIA CUDA compute capability to ``(recommended_arch, compatibility)``.

    Datacenter Blackwell is SM100/103 (``major == 10``; B200/B300, ``tcgen05`` + FA4).
    Workstation/GeForce Blackwell is SM120/121 (``major == 12``; RTX 5090 / RTX PRO 6000 / GB10),
    which lacks datacenter SM100 ``tcgen05``/FA4 and maps to ``blackwell`` as an unvalidated path.
    """
    _ = minor
    if major == 10:
        return ResolvedGpuArch.BLACKWELL, GpuCompatibility.VALIDATED
    if major == 9:
        return ResolvedGpuArch.HOPPER, GpuCompatibility.VALIDATED
    if major == 12:
        return ResolvedGpuArch.BLACKWELL, GpuCompatibility.UNVALIDATED_WORKSTATION_BLACKWELL
    if major == 8:
        return ResolvedGpuArch.BLACKWELL, GpuCompatibility.UNVALIDATED_LEGACY
    if major >= 11:
        return ResolvedGpuArch.BLACKWELL, GpuCompatibility.UNVALIDATED_FUTURE
    return None, GpuCompatibility.UNSUPPORTED


def _parse_driver_major(driver_version: str) -> int | None:
    cleaned = driver_version.strip()
    if not cleaned:
        return None
    major_part = cleaned.split(".", 1)[0]
    try:
        return int(major_part)
    except ValueError:
        return None


def parse_nvidia_smi_output(raw: str) -> tuple[GpuDevice, ...]:
    """Parse ``nvidia-smi --query-gpu=index,name,compute_cap,memory.total[,driver_version] --format=csv,noheader,nounits``."""
    devices: list[GpuDevice] = []
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = [part.strip() for part in stripped.split(",")]
        if len(parts) < 4:
            continue
        try:
            index = int(parts[0])
            name = parts[1]
            cap_major_s, _, cap_minor_s = parts[2].partition(".")
            major = int(cap_major_s)
            minor = int(cap_minor_s or "0")
            memory_mib = int(float(parts[3]))
        except ValueError:
            continue
        driver_version = parts[4] if len(parts) >= 5 else ""
        driver_major = _parse_driver_major(driver_version)
        arch, compatibility = recommend_arch_for_compute_cap(major, minor)
        devices.append(
            GpuDevice(
                index=index,
                name=name,
                compute_major=major,
                compute_minor=minor,
                memory_mib=memory_mib,
                recommended_arch=arch,
                compatibility=compatibility,
                driver_version=driver_version,
                driver_major=driver_major,
            )
        )
    return tuple(devices)


class GpuProbeResult(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """Structured result of probing local NVIDIA GPUs via ``nvidia-smi``."""

    devices: tuple[GpuDevice, ...]
    nvidia_smi_found: bool
    error: str | None = None


def probe_gpus(*, timeout_seconds: float = 5.0) -> GpuProbeResult:
    """Probe local NVIDIA GPUs via ``nvidia-smi``, capturing tool/driver failures explicitly."""
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        return GpuProbeResult(
            devices=(),
            nvidia_smi_found=False,
            error="`nvidia-smi` not found on PATH; NVIDIA driver or GPU hardware is unavailable.",
        )
    try:
        completed = subprocess.run(
            [
                nvidia_smi,
                "--query-gpu=index,name,compute_cap,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return GpuProbeResult(
            devices=(),
            nvidia_smi_found=True,
            error=f"`nvidia-smi` failed: {exc}",
        )
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip() or f"exit code {completed.returncode}"
        return GpuProbeResult(
            devices=(),
            nvidia_smi_found=True,
            error=f"`nvidia-smi` failed (exit {completed.returncode}): {detail}",
        )
    devices = parse_nvidia_smi_output(completed.stdout)
    if not devices and completed.stdout.strip():
        return GpuProbeResult(
            devices=(),
            nvidia_smi_found=True,
            error=f"Could not parse `nvidia-smi` output: {completed.stdout.strip()[:120]}",
        )
    return GpuProbeResult(devices=devices, nvidia_smi_found=True, error=None)


def detect_gpus(*, timeout_seconds: float = 5.0) -> tuple[GpuDevice, ...]:
    """Probe local NVIDIA GPUs via ``nvidia-smi``, returning an empty tuple if unavailable."""
    return probe_gpus(timeout_seconds=timeout_seconds).devices


def resolve_gpu_arch(requested: GpuArch, gpus: tuple[GpuDevice, ...]) -> ResolvedGpuArch:
    """Resolve a requested :class:`GpuArch` to a concrete :class:`ResolvedGpuArch`."""
    if requested is GpuArch.BLACKWELL:
        return ResolvedGpuArch.BLACKWELL
    if requested is GpuArch.HOPPER:
        return ResolvedGpuArch.HOPPER

    detected = {gpu.recommended_arch for gpu in gpus if gpu.recommended_arch is not None}
    if len(detected) == 1:
        return next(iter(detected))
    if not gpus:
        raise ArchDetectionError(
            "No NVIDIA GPUs detected via `nvidia-smi`; Halo deliberately has no `latest` tag to avoid "
            "pulling the wrong CUDA kernel build."
        )
    if not detected:
        names = ", ".join(f"{gpu.name} (SM{gpu.compute_major}{gpu.compute_minor})" for gpu in gpus)
        raise ArchDetectionError(f"Detected GPU(s) do not map to a Halo image automatically: {names}")
    ordered = ", ".join(sorted(arch.value for arch in detected))
    raise ArchDetectionError(f"Mixed GPU architectures detected ({ordered}); cannot choose automatically.")


_FINDMNT_HEX_RE = re.compile(r"\\x([0-9a-fA-F]{2})")


def _decode_findmnt_target(raw_target: str) -> str:
    return _FINDMNT_HEX_RE.sub(lambda m: chr(int(m.group(1), 16)), raw_target)


def parse_findmnt_output(raw: str, *, require_existing_dir: bool = False) -> ScratchVolume | None:
    """Select the largest non-root local mount with >20 GB free, matching Halo's ``Makefile`` filter."""
    best: ScratchVolume | None = None
    for line in raw.splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        target, avail_raw, fstype = _decode_findmnt_target(parts[0]), parts[1], parts[2]
        if target == "/" or target.startswith(_EXCLUDED_MOUNT_PREFIXES):
            continue
        if any(excluded in fstype for excluded in _EXCLUDED_FSTYPES):
            continue
        try:
            avail = int(avail_raw)
        except ValueError:
            continue
        if avail <= _MIN_SCRATCH_BYTES:
            continue
        mount_path = Path(target)
        if require_existing_dir and not mount_path.is_dir():
            continue
        if best is None or avail > best.available_bytes:
            best = ScratchVolume(mount_point=mount_path, available_bytes=avail, filesystem_type=fstype)
    return best


def discover_scratch_volume(
    policy: ScratchPolicy,
    *,
    cwd: Path,
    env: Mapping[str, str] | None = None,
    timeout_seconds: float = 5.0,
) -> ScratchVolume | None:
    """Resolve the host scratch volume according to :type:`ScratchPolicy`; a relative explicit path joins ``cwd``."""
    if isinstance(policy, NoScratch):
        return None
    if isinstance(policy, ExplicitScratch):
        resolved = (cwd / policy.path.expanduser()).resolve()
        if not resolved.is_dir():
            raise ScratchUnavailableError(f"Explicit scratch path is not an existing directory: {resolved}")
        free_bytes = shutil.disk_usage(resolved).free
        return ScratchVolume(mount_point=resolved, available_bytes=free_bytes, filesystem_type="explicit")

    assert isinstance(policy, AutoScratch)
    source = os.environ if env is None else env
    env_scratch = source.get("HALO_SCRATCH", "").strip()
    if env_scratch:
        path = Path(env_scratch).expanduser().resolve()
        if not path.is_dir():
            raise ScratchUnavailableError(f"HALO_SCRATCH does not point to an existing directory: {path}")
        return ScratchVolume(
            mount_point=path,
            available_bytes=shutil.disk_usage(path).free,
            filesystem_type="env",
        )

    findmnt = shutil.which("findmnt")
    if findmnt is None:
        return None
    try:
        completed = subprocess.run(
            [findmnt, "-rbno", "TARGET,AVAIL,FSTYPE"],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return parse_findmnt_output(completed.stdout, require_existing_dir=True)


def check_tmpdir_length(scratch: ScratchVolume) -> str | None:
    """Return a warning if ``<scratch>/tmp`` risks exceeding Linux's 108-byte Unix socket path cap."""
    tmpdir = f"{scratch.mount_point.as_posix()}/tmp"
    if len(tmpdir) > MAX_TMPDIR_PATH_LENGTH:
        return (
            f"Derived TMPDIR ({tmpdir!r}, {len(tmpdir)} chars) is long and may hit Linux's 108-byte "
            "AF_UNIX socket limit in PyTorch/Ray multiprocessing; use a shorter HALO_SCRATCH path."
        )
    return None


def ensure_scratch_subdirs(scratch: ScratchVolume) -> None:
    """Ensure ``tmp``, ``hf``, and ``hf/datasets`` exist under ``scratch`` before launching a container."""
    for rel in ("tmp", "hf", "hf/datasets"):
        with contextlib.suppress(OSError):
            (scratch.mount_point / rel).mkdir(parents=True, exist_ok=True)


def check_env_file_hygiene(path: Path) -> tuple[str, ...]:
    """Non-secret lint for ``--env-file`` traps documented in Halo (never inspects or returns secret values)."""
    if not path.is_file():
        return (f"Environment file not found or not a regular file: {path}",)
    warnings: list[str] = []
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        return (f"Cannot read environment file {path}: {exc}",)

    for lineno, raw in enumerate(lines, start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        key_clean = key.strip()
        if key_clean == "AWS_DEFAULT_REGION" and not value.strip():
            warnings.append(
                f"{path.name}:{lineno} sets empty AWS_DEFAULT_REGION= (boto3 treats an empty region as invalid; comment it out unless set)."
            )
        if " #" in value or "\t#" in value:
            warnings.append(
                f"{path.name}:{lineno} ({key_clean}) contains an inline `#` comment; `docker/podman --env-file` includes everything after `=` verbatim in the value."
            )
    return tuple(warnings)


def detect_rdma_devices(mode: RdmaMode, *, dev_root: Path = Path("/dev/infiniband")) -> tuple[Path, ...]:
    """Resolve RDMA device paths for InfiniBand or AWS EFA passthrough."""
    if mode is RdmaMode.NONE:
        return ()
    if mode is RdmaMode.EFA:
        if not dev_root.is_dir():
            return ()
        uverbs = sorted(dev_root.glob("uverbs*"))
        return tuple(uverbs) if uverbs else (dev_root,)
    if dev_root.exists():
        return (dev_root,)
    return ()


def _endpoint_subpath(base_url: str, subpath: str) -> str:
    parsed = urlsplit(base_url)
    prefix = parsed.path.rstrip("/")
    return urlunsplit((parsed.scheme, parsed.netloc, f"{prefix}{subpath}", "", ""))


def probe_rollout_server(
    request: ProbeServerRequest,
    *,
    http: ModernHttpTransport,
) -> RolloutServerProbe:
    """Probe a vLLM or SGLang rollout server's ``/health`` and ``/v1/models``; the result shows no URL userinfo."""
    base = request.endpoint.value.rstrip("/")
    health_resp = http.request(
        "GET",
        _endpoint_subpath(base, "/health"),
        timeout_seconds=request.timeout_seconds,
        max_redirects=REDIRECT_LIMIT,
    )
    healthy = 200 <= health_resp.status_code < 300
    models: tuple[str, ...] = ()
    if healthy:
        try:
            models_resp = http.request(
                "GET",
                _endpoint_subpath(base, "/v1/models"),
                timeout_seconds=request.timeout_seconds,
                max_redirects=REDIRECT_LIMIT,
            )
            if models_resp.status_code == 200 and models_resp.body:
                parsed = msgspec.json.decode(models_resp.body, type=_WireModelList)
                models = tuple(item.model_id for item in parsed.data if item.model_id)
        except (ServerUnreachableError, msgspec.DecodeError):
            models = ()
    return RolloutServerProbe(
        endpoint=EndpointUrl(value=strip_userinfo(base)),
        healthy=healthy,
        http_version=health_resp.http_version,
        latency_ms=round(health_resp.elapsed_ms, 2),
        models=models,
    )
