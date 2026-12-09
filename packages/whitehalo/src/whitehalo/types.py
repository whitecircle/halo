"""Strictly typed domain enums, tagged unions, and frozen ``msgspec.Struct`` models for ``whitehalo``."""

from __future__ import annotations

import math
import re
from enum import StrEnum
from pathlib import Path

import msgspec

from whitehalo._catalog import HALO_VERSION
from whitehalo.errors import ErrorCode, ErrorDetail, ExitCode, PreflightFailedError

_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_OVERRIDE_KEY_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]*$")
_SLUG_PATH_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_/-]*$")
_INLINE_RESERVED_KEYS = frozenset({"model_name_or_path", "output_dir", "dataset"})


class ExecutionMode(StrEnum):
    """Where Halo commands execute: host via Docker/Podman or directly inside a Halo container."""

    DOCKER = "docker"
    PODMAN = "podman"
    CONTAINER = "container"


class ContainerEngine(StrEnum):
    """Requested host container engine."""

    AUTO = "auto"
    DOCKER = "docker"
    PODMAN = "podman"


class ResolvedContainerEngine(StrEnum):
    """Concrete host container engine."""

    DOCKER = "docker"
    PODMAN = "podman"

    def to_execution_mode(self) -> ExecutionMode:
        """Map a resolved host engine to its :class:`ExecutionMode`."""
        return ExecutionMode.PODMAN if self is ResolvedContainerEngine.PODMAN else ExecutionMode.DOCKER


class RdmaMode(StrEnum):
    """RDMA fabric passthrough for multi-node / high-bandwidth GPU hosts."""

    NONE = "none"
    AUTO = "auto"
    INFINIBAND = "infiniband"
    EFA = "efa"


class GpuArch(StrEnum):
    """Requested GPU architecture target for Halo training images."""

    AUTO = "auto"
    BLACKWELL = "blackwell"
    HOPPER = "hopper"


class ResolvedGpuArch(StrEnum):
    """Concrete GPU architecture tag (never ambiguous; Halo deliberately has no ``latest`` tag)."""

    BLACKWELL = "blackwell"
    HOPPER = "hopper"


class GpuCompatibility(StrEnum):
    """Support tier of a detected NVIDIA GPU against Halo's prebuilt container images."""

    VALIDATED = "validated"
    UNVALIDATED_WORKSTATION_BLACKWELL = "unvalidated_workstation_blackwell"
    UNVALIDATED_LEGACY = "unvalidated_legacy"
    UNVALIDATED_FUTURE = "unvalidated_future"
    UNSUPPORTED = "unsupported"


class ImageRole(StrEnum):
    """Role of a published Halo container image."""

    TRAINER = "trainer"
    VLLM = "vllm"
    VLLM_INKLING2 = "vllm-inkling2"
    SGLANG = "sglang"


class TrainingMethod(StrEnum):
    """Built-in Halo training methods indexed under ``scripts/training/``."""

    SFT = "sft"
    CLASSIFICATION = "classification"
    EMBEDDING = "embedding"
    DPO = "preference/dpo"
    KTO = "preference/kto"
    SMPO = "preference/smpo"
    REWARD_MODEL = "reward/reward-model"
    SELF_DISTILL = "distillation/self-distill"
    TEACHER_DISTILL = "distillation/teacher-distill"
    GRPO_OFFLINE = "grpo/offline"
    GRPO_ONLINE = "grpo/online"
    GRPO_ENVIRONMENTAL = "grpo/environmental"


_METHOD_ALIASES: dict[str, TrainingMethod] = {
    "sft": TrainingMethod.SFT,
    "classification": TrainingMethod.CLASSIFICATION,
    "embedding": TrainingMethod.EMBEDDING,
    "dpo": TrainingMethod.DPO,
    "preference/dpo": TrainingMethod.DPO,
    "kto": TrainingMethod.KTO,
    "preference/kto": TrainingMethod.KTO,
    "smpo": TrainingMethod.SMPO,
    "preference/smpo": TrainingMethod.SMPO,
    "reward-model": TrainingMethod.REWARD_MODEL,
    "reward/reward-model": TrainingMethod.REWARD_MODEL,
    "self-distill": TrainingMethod.SELF_DISTILL,
    "distillation/self-distill": TrainingMethod.SELF_DISTILL,
    "teacher-distill": TrainingMethod.TEACHER_DISTILL,
    "distillation/teacher-distill": TrainingMethod.TEACHER_DISTILL,
    "offline": TrainingMethod.GRPO_OFFLINE,
    "grpo/offline": TrainingMethod.GRPO_OFFLINE,
    "online": TrainingMethod.GRPO_ONLINE,
    "grpo/online": TrainingMethod.GRPO_ONLINE,
    "environmental": TrainingMethod.GRPO_ENVIRONMENTAL,
    "grpo/environmental": TrainingMethod.GRPO_ENVIRONMENTAL,
}


class CustomMethod(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True, tag="custom"):
    """User-defined training method script under ``scripts/training/`` in a custom fork or checkout."""

    name: str

    def __post_init__(self) -> None:
        if not _SLUG_PATH_RE.fullmatch(self.name) or ".." in Path(self.name).parts:
            raise ValueError(f"Invalid custom training method name: {self.name!r}")


type MethodSpec = TrainingMethod | CustomMethod


def method_cli_name(method: MethodSpec) -> str:
    """Return the canonical ``halo launch`` method identifier."""
    if isinstance(method, CustomMethod):
        return method.name
    return method.value


def parse_method_spec(raw: str) -> MethodSpec:
    """Resolve a method string to a built-in :class:`TrainingMethod` or :class:`CustomMethod`."""
    cleaned = raw.strip()
    normalized = cleaned.replace("_", "-").lower()
    if normalized in _METHOD_ALIASES:
        return _METHOD_ALIASES[normalized]
    return CustomMethod(name=cleaned)


class GrpoMode(StrEnum):
    """GRPO training variant selector."""

    ONLINE = "online"
    OFFLINE = "offline"
    ENVIRONMENTAL = "environmental"

    def to_method(self) -> TrainingMethod:
        """Map a GRPO variant to its concrete :class:`TrainingMethod`."""
        match self:
            case GrpoMode.ONLINE:
                return TrainingMethod.GRPO_ONLINE
            case GrpoMode.OFFLINE:
                return TrainingMethod.GRPO_OFFLINE
            case GrpoMode.ENVIRONMENTAL:
                return TrainingMethod.GRPO_ENVIRONMENTAL


class NumaAffinity(StrEnum):
    """``torchrun --numa-binding`` affinity modes matching ``torch.numa.binding.AffinityMode``."""

    NODE = "node"
    SOCKET = "socket"
    EXCLUSIVE = "exclusive"
    CORE_COMPLEX = "core-complex"


class RolloutBackend(StrEnum):
    """Hosted code-execution sandbox backends for RL environments."""

    MODAL = "modal"
    BASETEN = "baseten"
    DAYTONA = "daytona"


class CheckStatus(StrEnum):
    """Outcome of a single preflight diagnostic check."""

    PASS = "pass"
    WARN = "warn"
    FAIL = "fail"
    SKIP = "skip"


class ContainerStatus(StrEnum):
    """Normalized container or background process lifecycle state."""

    CREATED = "created"
    RUNNING = "running"
    PAUSED = "paused"
    RESTARTING = "restarting"
    EXITED = "exited"
    DEAD = "dead"
    UNKNOWN = "unknown"


class OutputFormat(StrEnum):
    """CLI output rendering mode."""

    AUTO = "auto"
    JSON = "json"
    TEXT = "text"


class SchemaTarget(StrEnum):
    """Named JSON Schema targets exposed by ``whitehalo schema``."""

    ALL = "all"
    SETUP = "setup"
    DOCTOR = "doctor"
    LAUNCH = "launch"
    RUN = "run"
    SHELL = "shell"
    IMAGES = "images"
    JOBS = "jobs"
    PROBE_SERVER = "probe-server"


# --- Value Objects ---


class ImageRef(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """Structured OCI image coordinate (registry, repository, tag, and Halo role)."""

    registry: str
    repository: str
    tag: str
    role: ImageRole

    def __post_init__(self) -> None:
        if not self.repository.strip():
            raise ValueError("ImageRef.repository must be non-empty")
        if not self.tag.strip():
            raise ValueError("ImageRef.tag must be non-empty")

    @property
    def full_name(self) -> str:
        """Canonical Docker reference string ``[registry/]repository:tag``."""
        if self.registry:
            return f"{self.registry}/{self.repository}:{self.tag}"
        return f"{self.repository}:{self.tag}"

    @classmethod
    def parse(cls, reference: str, *, role: ImageRole = ImageRole.TRAINER) -> ImageRef:
        """Parse a Docker image reference ``[registry/]repository[:tag]`` into a structured :class:`ImageRef`."""
        cleaned = reference.strip()
        if not cleaned or any(ch.isspace() for ch in cleaned):
            raise ValueError(f"Invalid image reference: {reference!r}")
        last_slash = cleaned.rfind("/")
        last_colon = cleaned.rfind(":")
        if last_colon > last_slash:
            repo_part = cleaned[:last_colon]
            tag = cleaned[last_colon + 1 :]
        else:
            repo_part = cleaned
            tag = "blackwell"
        parts = repo_part.split("/", 1)
        if len(parts) == 2 and ("." in parts[0] or ":" in parts[0] or parts[0] == "localhost"):
            registry, repository = parts[0], parts[1]
        else:
            registry, repository = "", repo_part
        return cls(registry=registry, repository=repository, tag=tag, role=role)


class EnvEntry(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """Named environment variable entry."""

    name: str
    value: str

    def __post_init__(self) -> None:
        if not _ENV_NAME_RE.fullmatch(self.name):
            raise ValueError(f"Invalid environment variable name: {self.name!r}")


class BindMount(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """Typed host-to-container bind mount specification."""

    host_path: Path
    container_path: Path
    read_only: bool = False

    def to_docker_arg(self) -> str:
        """Render as a ``docker run -v`` volume argument."""
        suffix = ":ro" if self.read_only else ""
        return f"{self.host_path}:{self.container_path}{suffix}"


type OverrideScalar = str | int | float | bool


class ConfigOverride(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """Typed CLI field override passed after the YAML config to a Halo trainer."""

    key: str
    value: OverrideScalar

    def __post_init__(self) -> None:
        if not _OVERRIDE_KEY_RE.fullmatch(self.key):
            raise ValueError(f"Invalid config override key: {self.key!r}")

    def to_cli_arg(self) -> str:
        """Render as a Halo parser ``--key=value`` argument."""
        rendered = ("true" if self.value else "false") if isinstance(self.value, bool) else str(self.value)
        return f"--{self.key}={rendered}"


type ConfigScalar = str | int | float | bool | None


class ConfigList(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True, tag="list"):
    """Typed sequence value inside an :class:`InlineConfig`."""

    items: tuple[ConfigValue, ...]


class ConfigTable(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True, tag="table"):
    """Typed nested mapping inside an :class:`InlineConfig`."""

    entries: tuple[ConfigEntry, ...]


type ConfigValue = ConfigScalar | ConfigList | ConfigTable


class ConfigEntry(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """Named configuration key/value entry inside an :class:`InlineConfig`."""

    key: str
    value: ConfigValue

    def __post_init__(self) -> None:
        if not self.key.strip():
            raise ValueError("ConfigEntry.key must be non-empty")


class ToolName(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """Validated Halo non-training tool identifier (e.g. ``merge-ep-shards``)."""

    value: str

    def __post_init__(self) -> None:
        if not _SLUG_PATH_RE.fullmatch(self.value) or ".." in Path(self.value).parts:
            raise ValueError(f"Invalid Halo tool name: {self.value!r}")


class ContainerId(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """Opaque Docker container identifier."""

    value: str

    def __post_init__(self) -> None:
        if not self.value.strip():
            raise ValueError("ContainerId.value must be non-empty")


class PortNumber(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """Validated TCP port number in ``[1, 65535]``."""

    value: int

    def __post_init__(self) -> None:
        if not (1 <= self.value <= 65535):
            raise ValueError(f"PortNumber must be between 1 and 65535, got {self.value}")


class EndpointUrl(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """Validated HTTP(S) endpoint URL (e.g. a vLLM or SGLang rollout server)."""

    value: str

    def __post_init__(self) -> None:
        if not (self.value.startswith("http://") or self.value.startswith("https://")):
            raise ValueError(f"EndpointUrl must start with http:// or https://, got {self.value!r}")


# --- Tagged Option Unions ---


class PinnedRelease(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True, tag="pinned"):
    """Pin container image pulls to an immutable Halo release tag."""

    version: str = HALO_VERSION

    def __post_init__(self) -> None:
        if not self.version.strip():
            raise ValueError("PinnedRelease.version must be non-empty")


class MovingTag(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True, tag="moving"):
    """Track the moving architecture/engine tag (e.g. ``:blackwell`` or ``:vllm-0.32.0``)."""


type VersionPin = PinnedRelease | MovingTag


class AllGpus(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True, tag="all"):
    """Expose all host GPUs to the container (``--gpus all``)."""


class CpuOnly(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True, tag="cpu"):
    """Run without GPU allocation, shm scaling, or memlock ulimits."""


class DeviceIndices(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True, tag="devices"):
    """Restrict the run to specific zero-based GPU device indices."""

    indices: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.indices:
            raise ValueError("DeviceIndices.indices must not be empty")
        if any(idx < 0 for idx in self.indices):
            raise ValueError(f"GPU indices must be non-negative: {self.indices}")
        if len(set(self.indices)) != len(self.indices):
            raise ValueError(f"GPU indices must be unique: {self.indices}")


type GpuSelection = AllGpus | CpuOnly | DeviceIndices


class ConfigFile(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True, tag="file"):
    """Host or container filesystem path to a YAML training configuration."""

    path: Path


class BuiltinExample(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True, tag="example"):
    """Built-in Halo example YAML path baked into the image under ``examples/``."""

    relative_path: str

    def __post_init__(self) -> None:
        normalized = Path(self.relative_path)
        if normalized.is_absolute() or ".." in normalized.parts or not self.relative_path.startswith("examples/"):
            raise ValueError(
                f"BuiltinExample.relative_path must be a safe path under 'examples/', got {self.relative_path!r}"
            )


class InlineConfig(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True, tag="inline"):
    """Programmatic training configuration serialized via ``msgspec.yaml`` into a staged file."""

    model_name_or_path: str
    output_dir: Path
    dataset: tuple[str, ...] = ()
    extra: tuple[ConfigEntry, ...] = ()

    def __post_init__(self) -> None:
        if not self.model_name_or_path.strip():
            raise ValueError("InlineConfig.model_name_or_path must be non-empty")
        conflicts = sorted({entry.key for entry in self.extra if entry.key in _INLINE_RESERVED_KEYS})
        if conflicts:
            joined = ", ".join(conflicts)
            raise ValueError(
                f"InlineConfig.extra must not override reserved top-level field(s): {joined}; "
                "set the typed InlineConfig field directly instead."
            )


type ConfigSource = ConfigFile | BuiltinExample | InlineConfig


class AutoRepo(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True, tag="auto"):
    """Bind-mount cwd over ``/workspace`` only when cwd is a Halo repository checkout."""


class LocalRepo(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True, tag="local"):
    """Explicitly bind-mount a local Halo repository checkout over ``/workspace``."""

    path: Path


class ImageWorkspace(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True, tag="image"):
    """Use the Halo code, scripts, and examples baked into the Docker image (zero-clone mode)."""


type RepoMount = AutoRepo | LocalRepo | ImageWorkspace


class AutoScratch(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True, tag="auto"):
    """Resolve ``HALO_SCRATCH`` env var, else the largest non-root local mount over 20 GB."""


class ExplicitScratch(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True, tag="explicit"):
    """Pin the host scratch/cache volume to an explicit directory."""

    path: Path


class NoScratch(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True, tag="none"):
    """Do not mount a dedicated scratch volume or override HF/TMPDIR cache env vars."""


type ScratchPolicy = AutoScratch | ExplicitScratch | NoScratch


class AutoEnvFile(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True, tag="auto"):
    """Pass ``--env-file .env`` if a ``.env`` file exists in the working directory."""


class ExplicitEnvFile(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True, tag="explicit"):
    """Pass an explicit ``--env-file`` path (fails if missing)."""

    path: Path


class NoEnvFile(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True, tag="none"):
    """Do not pass any ``--env-file`` to Docker."""


type EnvFilePolicy = AutoEnvFile | ExplicitEnvFile | NoEnvFile


class AutoAwsMount(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True, tag="auto"):
    """Mount ``~/.aws`` read-only into ``/root/.aws`` when it exists on the host."""


class ExplicitAwsMount(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True, tag="explicit"):
    """Mount an explicit host AWS config directory read-only into ``/root/.aws``."""

    path: Path


class NoAwsMount(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True, tag="none"):
    """Do not mount host AWS credentials into the container (default)."""


type AwsMountPolicy = AutoAwsMount | ExplicitAwsMount | NoAwsMount


# --- Shared Container Options & Request Models ---


class ContainerOptions(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """Orthogonal container runtime configuration shared by ``launch``, ``run``, and ``shell``."""

    engine: ContainerEngine = ContainerEngine.AUTO
    arch: GpuArch = GpuArch.AUTO
    image: ImageRef | None = None
    version: VersionPin = msgspec.field(default_factory=PinnedRelease)
    gpus: GpuSelection = msgspec.field(default_factory=AllGpus)
    repo: RepoMount = msgspec.field(default_factory=AutoRepo)
    scratch: ScratchPolicy = msgspec.field(default_factory=AutoScratch)
    env_file: EnvFilePolicy = msgspec.field(default_factory=AutoEnvFile)
    aws: AwsMountPolicy = msgspec.field(default_factory=NoAwsMount)
    env: tuple[EnvEntry, ...] = ()
    mounts: tuple[BindMount, ...] = ()
    rdma: RdmaMode = RdmaMode.NONE
    devices: tuple[Path, ...] = ()
    network_host: bool = True
    sys_ptrace: bool = True
    shm_size: str = "128g"
    name: str | None = None
    docker_runtime: str | None = None


class SetupRequest(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """Request to pull and optionally retag Halo container image(s)."""

    engine: ContainerEngine = ContainerEngine.AUTO
    arch: GpuArch = GpuArch.AUTO
    version: VersionPin = msgspec.field(default_factory=PinnedRelease)
    roles: tuple[ImageRole, ...] = (ImageRole.TRAINER,)
    retag: bool = True
    force_pull: bool = False
    verify_gpu: bool = False
    registry: str | None = None
    repository: str | None = None

    def __post_init__(self) -> None:
        if not self.roles:
            raise ValueError("SetupRequest.roles must contain at least one ImageRole")


class DoctorRequest(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """Request to diagnose host or container readiness for Halo workloads."""

    engine: ContainerEngine = ContainerEngine.AUTO
    arch: GpuArch = GpuArch.AUTO
    version: VersionPin = msgspec.field(default_factory=PinnedRelease)
    image: ImageRef | None = None
    scratch: ScratchPolicy = msgspec.field(default_factory=AutoScratch)
    env_file: EnvFilePolicy = msgspec.field(default_factory=AutoEnvFile)


class ImagesRequest(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """Request to inspect Halo image catalog tags and local container-engine availability."""

    engine: ContainerEngine = ContainerEngine.AUTO
    arch: GpuArch = GpuArch.AUTO
    version: VersionPin = msgspec.field(default_factory=PinnedRelease)
    check_remote: bool = False


class JobsRequest(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """Request to list Halo containers managed on Docker or Podman."""

    engine: ContainerEngine = ContainerEngine.AUTO
    include_stopped: bool = False


class ProbeServerRequest(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """Request to probe an OpenAI-compatible vLLM or SGLang rollout server."""

    endpoint: EndpointUrl
    timeout_seconds: float = 5.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ValueError(f"timeout_seconds must be a positive finite number, got {self.timeout_seconds}")


class LaunchRequest(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """Request to launch a Halo training method (built-in or custom)."""

    method: MethodSpec
    config: ConfigSource
    nproc: int = 1
    overrides: tuple[ConfigOverride, ...] = ()
    accelerate_config: Path | None = None
    port: PortNumber | None = None
    numa_binding: NumaAffinity | None = None
    rollout_backend: RolloutBackend | None = None
    container: ContainerOptions = msgspec.field(default_factory=ContainerOptions)
    detach: bool = False
    auto_pull: bool = False
    dry_run: bool = False
    skip_preflight: bool = False

    def __post_init__(self) -> None:
        if self.nproc < 1:
            raise ValueError(f"LaunchRequest.nproc must be >= 1, got {self.nproc}")
        if isinstance(self.container.gpus, DeviceIndices) and self.nproc > len(self.container.gpus.indices):
            raise ValueError(
                f"LaunchRequest.nproc ({self.nproc}) exceeds selected GPU count ({len(self.container.gpus.indices)})"
            )
        if self.numa_binding is not None and (self.accelerate_config is not None or self.nproc <= 1):
            raise ValueError("numa_binding requires a torchrun launch (nproc > 1 without accelerate_config)")
        if self.port is not None and self.accelerate_config is None and self.nproc <= 1:
            raise ValueError("port applies only to multi-process launches (nproc > 1 or accelerate_config)")


class RunRequest(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """Request to execute a single-process Halo non-training tool."""

    tool: ToolName
    args: tuple[str, ...] = ()
    rollout_backend: RolloutBackend | None = None
    container: ContainerOptions = msgspec.field(default_factory=lambda: ContainerOptions(gpus=CpuOnly()))
    detach: bool = False
    auto_pull: bool = False
    dry_run: bool = False
    skip_preflight: bool = False


class ShellRequest(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """Request to open an interactive shell or command inside the Halo container."""

    container: ContainerOptions = msgspec.field(default_factory=ContainerOptions)
    command: tuple[str, ...] = ("bash",)
    auto_pull: bool = False
    dry_run: bool = False
    skip_preflight: bool = False

    def __post_init__(self) -> None:
        if not self.command:
            raise ValueError("ShellRequest.command must not be empty")


# --- Response & Report Models ---


class GpuDevice(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """Detected NVIDIA GPU hardware summary."""

    index: int
    name: str
    compute_major: int
    compute_minor: int
    memory_mib: int
    recommended_arch: ResolvedGpuArch | None
    compatibility: GpuCompatibility = GpuCompatibility.VALIDATED
    driver_version: str = ""
    driver_major: int | None = None

    @property
    def unvalidated_path(self) -> bool:
        """Return ``True`` when the GPU runs on an unvalidated or unsupported compatibility tier."""
        return self.compatibility is not GpuCompatibility.VALIDATED


class ScratchVolume(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """Resolved host scratch/cache filesystem."""

    mount_point: Path
    available_bytes: int
    filesystem_type: str


class ContainerEngineInfo(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """Typed summary of Docker or Podman engine state retrieved over AF_UNIX, TCP, or daemonless CLI."""

    engine: ResolvedContainerEngine = ResolvedContainerEngine.DOCKER
    server_version: str
    default_runtime: str
    runtimes: tuple[str, ...]
    architecture: str
    ncpu: int
    mem_total_bytes: int
    needs_nvidia_runtime_flag: bool
    rootless: bool = False
    daemonless: bool = False
    storage_root: Path | None = None
    storage_free_bytes: int | None = None
    has_nvidia_toolkit: bool = False
    has_cdi_nvidia: bool = False


class PreflightCheck(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """Single diagnostic assertion within a :class:`PreflightReport`."""

    name: str
    status: CheckStatus
    summary: str
    hint: str | None = None
    error_code: ErrorCode | None = None
    exit_code: ExitCode | None = None


class PreflightReport(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """Complete host or in-container readiness report."""

    mode: ExecutionMode
    ok: bool
    engine: ContainerEngineInfo | None
    gpus: tuple[GpuDevice, ...]
    recommended_arch: ResolvedGpuArch | None
    scratch: ScratchVolume | None
    target_image: ImageRef | None
    image_present: bool
    image_version: str | None
    checks: tuple[PreflightCheck, ...]

    @property
    def failed_checks(self) -> tuple[PreflightCheck, ...]:
        """All checks whose status is :attr:`CheckStatus.FAIL`."""
        return tuple(check for check in self.checks if check.status is CheckStatus.FAIL)

    def raise_for_errors(self) -> None:
        """Raise :class:`PreflightFailedError` if any preflight check failed."""
        if self.ok:
            return
        failed = self.failed_checks
        first = (
            failed[0]
            if failed
            else PreflightCheck(name="preflight", status=CheckStatus.FAIL, summary="Preflight failed")
        )
        raise PreflightFailedError(
            first.summary,
            code=first.error_code or ErrorCode.COMMAND_FAILED,
            exit_code=first.exit_code or ExitCode.RUNTIME_FAILED,
            hint=first.hint,
        )


class PulledImage(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """Outcome for a single image handled by :func:`setup`."""

    remote: ImageRef
    local_alias: ImageRef | None
    pulled: bool
    retagged: bool
    already_present: bool


class SetupResult(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """Result returned by ``setup()``."""

    mode: ExecutionMode
    already_in_container: bool
    resolved_arch: ResolvedGpuArch | None
    images: tuple[PulledImage, ...]
    verified_gpu: bool


class LocalImageState(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """Local (and optionally remote OCI) availability for a Halo catalog image."""

    role: ImageRole
    remote: ImageRef
    local_alias: ImageRef
    present_locally: bool
    local_version_label: str | None
    local_size_bytes: int | None
    remote_reachable: bool | None = None
    remote_digest: str | None = None


class ImageCatalogReport(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """Snapshot of all Halo images for the selected architecture and version pin."""

    mode: ExecutionMode
    resolved_arch: ResolvedGpuArch | None
    halo_version: str
    entries: tuple[LocalImageState, ...]


class CommandPlan(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """Pure, side-effect-free execution plan produced before running a container or local process."""

    mode: ExecutionMode
    argv: tuple[str, ...]
    image: ImageRef | None
    working_dir: Path
    mounts: tuple[BindMount, ...]
    env: tuple[EnvEntry, ...]
    staged_config_path: Path | None
    warnings: tuple[str, ...]
    redacted_env_names: tuple[str, ...] = ()

    def redacted(self) -> CommandPlan:
        """Return a copy with user-supplied ``--env`` values masked for safe display or logging."""
        if not self.redacted_env_names:
            return self
        names = frozenset(self.redacted_env_names)
        masked_env = tuple(
            EnvEntry(name=entry.name, value="<redacted>") if entry.name in names else entry for entry in self.env
        )
        return CommandPlan(
            mode=self.mode,
            argv=self.argv,
            image=self.image,
            working_dir=self.working_dir,
            mounts=self.mounts,
            env=masked_env,
            staged_config_path=self.staged_config_path,
            warnings=self.warnings,
            redacted_env_names=self.redacted_env_names,
        )


class RunResult(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """Result of a foreground execution or dry-run plan."""

    mode: ExecutionMode
    returncode: int
    plan: CommandPlan
    dry_run: bool


class JobSnapshot(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """Serializable point-in-time state of a detached container or background process."""

    mode: ExecutionMode
    container_id: ContainerId | None
    pid: int | None
    name: str | None
    status: ContainerStatus
    exit_code: int | None
    image: str | None


class JobListReport(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """List of Halo jobs discovered on the Docker daemon."""

    jobs: tuple[JobSnapshot, ...]


class RolloutServerProbe(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """Health and protocol report from probing a vLLM or SGLang rollout server."""

    endpoint: EndpointUrl
    healthy: bool
    http_version: str
    latency_ms: float
    models: tuple[str, ...]


class VersionInfo(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """Installed ``whitehalo`` package version and pinned container image catalog."""

    package_version: str
    halo_version: str
    registry: str
    repository: str
    vllm_version: str
    vllm_inkling2_version: str
    sglang_version: str
    quarantine_days: int


class CliResponse[T](msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """Uniform top-level JSON response emitted by every ``whitehalo`` CLI command."""

    ok: bool
    command: str
    version: str = HALO_VERSION
    data: T | None = None
    error: ErrorDetail | None = None
