"""Deterministic exit codes, error codes, structured error payloads, and exception hierarchy."""

from enum import IntEnum, StrEnum

import msgspec


class ExitCode(IntEnum):
    """Deterministic CLI exit codes for human and agent callers."""

    OK = 0
    RUNTIME_FAILED = 1
    USAGE = 2
    DOCKER_NOT_INSTALLED = 10
    DOCKER_NOT_RUNNING = 11
    DOCKER_PERMISSION_DENIED = 12
    GPU_UNAVAILABLE = 13
    ARCH_AMBIGUOUS = 14
    IMAGE_MISSING = 15
    SCRATCH_UNAVAILABLE = 16
    SERVER_UNREACHABLE = 17
    UNSUPPORTED_HOST_ARCH = 18
    DRIVER_TOO_OLD = 19
    TOOLKIT_MISSING = 20
    INSUFFICIENT_DISK = 21
    INTERRUPTED = 130


class ErrorCode(StrEnum):
    """Machine-readable error codes emitted in structured error responses."""

    DOCKER_NOT_INSTALLED = "docker_not_installed"
    DOCKER_NOT_RUNNING = "docker_not_running"
    DOCKER_PERMISSION_DENIED = "docker_permission_denied"
    DOCKER_API_ERROR = "docker_api_error"
    GPU_UNAVAILABLE = "gpu_unavailable"
    ARCH_AMBIGUOUS = "arch_ambiguous"
    UNSUPPORTED_HOST_ARCH = "unsupported_host_arch"
    DRIVER_TOO_OLD = "driver_too_old"
    TOOLKIT_MISSING = "toolkit_missing"
    INSUFFICIENT_DISK = "insufficient_disk"
    IMAGE_MISSING = "image_missing"
    IMAGE_PULL_FAILED = "image_pull_failed"
    SCRATCH_UNAVAILABLE = "scratch_unavailable"
    INVALID_CONFIG = "invalid_config"
    INVALID_REQUEST = "invalid_request"
    SERVER_UNREACHABLE = "server_unreachable"
    COMMAND_FAILED = "command_failed"


class ErrorDetail(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """Structured machine-readable error payload."""

    code: ErrorCode
    exit_code: ExitCode
    message: str
    hint: str | None = None
    retryable: bool = False


class WhitehaloError(Exception):
    """Base exception carrying a structured :class:`ErrorDetail` and deterministic :class:`ExitCode`."""

    detail: ErrorDetail

    def __init__(
        self,
        code: ErrorCode,
        exit_code: ExitCode,
        message: str,
        *,
        hint: str | None = None,
        retryable: bool = False,
    ) -> None:
        self.detail = ErrorDetail(
            code=code,
            exit_code=exit_code,
            message=message,
            hint=hint,
            retryable=retryable,
        )
        super().__init__(message)


class DockerNotInstalledError(WhitehaloError):
    """Raised when the ``docker`` executable is not available on ``PATH``."""

    def __init__(self, message: str = "Docker CLI not found on PATH.") -> None:
        super().__init__(
            ErrorCode.DOCKER_NOT_INSTALLED,
            ExitCode.DOCKER_NOT_INSTALLED,
            message,
            hint="Install Docker Engine and the NVIDIA Container Toolkit, or run inside a Halo container.",
        )


class DockerNotRunningError(WhitehaloError):
    """Raised when the Docker daemon cannot be reached."""

    def __init__(self, message: str, *, hint: str | None = None) -> None:
        super().__init__(
            ErrorCode.DOCKER_NOT_RUNNING,
            ExitCode.DOCKER_NOT_RUNNING,
            message,
            hint=hint or "Start the Docker daemon (e.g. `sudo systemctl start docker` or Docker Desktop).",
            retryable=True,
        )


class DockerPermissionDeniedError(WhitehaloError):
    """Raised when the caller lacks permission to connect to the Docker socket."""

    def __init__(self, message: str) -> None:
        super().__init__(
            ErrorCode.DOCKER_PERMISSION_DENIED,
            ExitCode.DOCKER_PERMISSION_DENIED,
            message,
            hint="Add your user to the `docker` group (`sudo usermod -aG docker $USER`, note this grants root-equivalent access) or switch to rootless Podman (`--engine podman`).",
        )


class DockerApiError(WhitehaloError):
    """Raised when the Docker Engine API returns an unexpected error response."""

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(
            ErrorCode.DOCKER_API_ERROR,
            ExitCode.RUNTIME_FAILED,
            message,
            retryable=retryable,
        )


class ArchDetectionError(WhitehaloError):
    """Raised when GPU architecture cannot be resolved automatically."""

    def __init__(self, message: str) -> None:
        super().__init__(
            ErrorCode.ARCH_AMBIGUOUS,
            ExitCode.ARCH_AMBIGUOUS,
            message,
            hint="Pass an explicit architecture (`GpuArch.BLACKWELL` / `--arch blackwell` or `GpuArch.HOPPER` / `--arch hopper`).",
        )


class GpuUnavailableError(WhitehaloError):
    """Raised when GPU execution is requested without usable NVIDIA GPUs or runtime."""

    def __init__(self, message: str, *, hint: str | None = None) -> None:
        super().__init__(
            ErrorCode.GPU_UNAVAILABLE,
            ExitCode.GPU_UNAVAILABLE,
            message,
            hint=hint or "Verify `nvidia-smi` and the NVIDIA Container Toolkit, or pass `CpuOnly()` / `--gpus cpu`.",
        )


class ImageNotFoundError(WhitehaloError):
    """Raised when the required Halo Docker image is not pulled locally."""

    def __init__(self, image_name: str, *, explicit: bool = False) -> None:
        hint = (
            f"Pull or build `{image_name}` locally, or pass `auto_pull=True`."
            if explicit
            else "Run `whitehalo setup` (or `whitehalo.setup()`) to pull the prebuilt image, or pass `auto_pull=True`."
        )
        super().__init__(
            ErrorCode.IMAGE_MISSING,
            ExitCode.IMAGE_MISSING,
            f"Halo container image not found locally: {image_name}",
            hint=hint,
        )


class ImagePullError(WhitehaloError):
    """Raised when ``docker pull`` or ``docker tag`` fails."""

    def __init__(self, message: str) -> None:
        super().__init__(
            ErrorCode.IMAGE_PULL_FAILED,
            ExitCode.RUNTIME_FAILED,
            message,
            hint="Verify network access to `cr.hf.co/whitecircle/halo` or `public.ecr.aws/whitecircle/halo` and free Docker disk space.",
            retryable=True,
        )


class ScratchUnavailableError(WhitehaloError):
    """Raised when a required scratch directory does not exist or cannot be auto-detected."""

    def __init__(self, message: str) -> None:
        super().__init__(
            ErrorCode.SCRATCH_UNAVAILABLE,
            ExitCode.SCRATCH_UNAVAILABLE,
            message,
            hint="Set `HALO_SCRATCH` or pass `ExplicitScratch(path=...)` / `--scratch <dir>` pointing to a large volume.",
        )


class InvalidConfigError(WhitehaloError):
    """Raised when a training config file or path cannot be resolved."""

    def __init__(self, message: str, *, hint: str | None = None) -> None:
        super().__init__(
            ErrorCode.INVALID_CONFIG,
            ExitCode.USAGE,
            message,
            hint=hint,
        )


class InvalidRequestError(WhitehaloError):
    """Raised when a caller provides an invalid request or CLI combination."""

    def __init__(self, message: str, *, hint: str | None = None) -> None:
        super().__init__(
            ErrorCode.INVALID_REQUEST,
            ExitCode.USAGE,
            message,
            hint=hint,
        )


class ServerUnreachableError(WhitehaloError):
    """Raised when a rollout server health probe fails."""

    def __init__(self, message: str) -> None:
        super().__init__(
            ErrorCode.SERVER_UNREACHABLE,
            ExitCode.SERVER_UNREACHABLE,
            message,
            hint="Start the vLLM or SGLang rollout server and confirm its port matches the config.",
            retryable=True,
        )


class UnsupportedHostArchError(WhitehaloError):
    """Raised when the host CPU architecture cannot run Halo's ``x86_64`` container images."""

    def __init__(self, architecture: str) -> None:
        super().__init__(
            ErrorCode.UNSUPPORTED_HOST_ARCH,
            ExitCode.UNSUPPORTED_HOST_ARCH,
            f"Unsupported host CPU architecture for Halo images: {architecture!r} (published images are x86_64 only).",
            hint="Run on an x86_64 host, or build a custom arm64 image from source for Grace Blackwell (GB200/GB300).",
        )


class DriverTooOldError(WhitehaloError):
    """Raised when the host NVIDIA driver is below the CUDA 13.2 floor (R580)."""

    def __init__(self, driver_version: str, *, min_major: int = 580) -> None:
        super().__init__(
            ErrorCode.DRIVER_TOO_OLD,
            ExitCode.DRIVER_TOO_OLD,
            f"Host NVIDIA driver {driver_version} is below Halo's CUDA 13.2 floor (R{min_major}+).",
            hint=f"Upgrade the host NVIDIA driver to R{min_major} or newer before running Halo containers.",
        )


class ToolkitMissingError(WhitehaloError):
    """Raised when GPU passthrough tooling (NVIDIA Container Toolkit or Podman CDI) is missing."""

    def __init__(self, message: str, *, hint: str | None = None) -> None:
        super().__init__(
            ErrorCode.TOOLKIT_MISSING,
            ExitCode.TOOLKIT_MISSING,
            message,
            hint=hint or "Install the NVIDIA Container Toolkit (and run `nvidia-ctk cdi generate` for Podman).",
        )


class InsufficientDiskError(WhitehaloError):
    """Raised when container storage has too little free space for a Halo image pull."""

    def __init__(self, message: str) -> None:
        super().__init__(
            ErrorCode.INSUFFICIENT_DISK,
            ExitCode.INSUFFICIENT_DISK,
            message,
            hint="Free space on container storage (e.g. `docker system prune` / `podman system prune`) or relocate storage root.",
        )


class PreflightFailedError(WhitehaloError):
    """Raised by :meth:`PreflightReport.raise_for_errors`."""

    def __init__(
        self,
        message: str,
        *,
        code: ErrorCode = ErrorCode.COMMAND_FAILED,
        exit_code: ExitCode = ExitCode.RUNTIME_FAILED,
        hint: str | None = None,
    ) -> None:
        super().__init__(code, exit_code, message, hint=hint)
