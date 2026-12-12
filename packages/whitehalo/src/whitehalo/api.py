"""High-level, strictly typed, ergonomic Python SDK for ``whitehalo``."""

from __future__ import annotations

import shutil
from collections.abc import Sequence
from pathlib import Path

import msgspec

from whitehalo._catalog import (
    DEFAULT_CATALOG,
    HALO_VERSION,
    MIN_CONTAINER_STORAGE_BYTES,
    MIN_NVIDIA_DRIVER_MAJOR,
    QUARANTINE_DAYS,
    ReleaseCatalog,
)
from whitehalo.codec import build_json_schema
from whitehalo.docker_api import DockerEndpoint, DockerEngineClient, InspectedImage
from whitehalo.errors import (
    ArchDetectionError,
    DockerApiError,
    DockerNotInstalledError,
    DockerNotRunningError,
    DockerPermissionDeniedError,
    ErrorCode,
    ErrorDetail,
    ExitCode,
    GpuUnavailableError,
    ImageNotFoundError,
    InsufficientDiskError,
    UnsupportedHostArchError,
)
from whitehalo.executor import JobHandle, execute_plan
from whitehalo.images import (
    ImagePair,
    probe_remote_oci_digest,
    pull_and_retag_image,
    pull_explicit_image,
    resolve_image_pair,
    verify_container_gpu,
)
from whitehalo.planner import plan_launch, plan_run, plan_shell
from whitehalo.probe import (
    GpuProbeResult,
    check_env_file_hygiene,
    check_tmpdir_length,
    detect_execution_mode,
    detect_gpus,
    discover_scratch_volume,
    ensure_scratch_subdirs,
    is_in_container,
    is_supported_host_arch,
    probe_gpus,
    probe_rollout_server,
    resolve_gpu_arch,
)
from whitehalo.transport import ModernHttpTransport
from whitehalo.types import (
    AutoEnvFile,
    BuiltinExample,
    CheckStatus,
    CliResponse,
    CommandPlan,
    ConfigFile,
    ConfigOverride,
    ConfigSource,
    ContainerEngine,
    ContainerEngineInfo,
    ContainerOptions,
    CpuOnly,
    CustomMethod,
    DoctorRequest,
    EndpointUrl,
    EnvFilePolicy,
    ExecutionMode,
    ExplicitEnvFile,
    GpuCompatibility,
    GpuDevice,
    GrpoMode,
    ImageCatalogReport,
    ImageRef,
    ImageRole,
    ImagesRequest,
    JobListReport,
    JobSnapshot,
    JobsRequest,
    LaunchRequest,
    LocalImageState,
    MethodSpec,
    NumaAffinity,
    OverrideScalar,
    PinnedRelease,
    PortNumber,
    PreflightCheck,
    PreflightReport,
    ProbeServerRequest,
    PulledImage,
    ResolvedContainerEngine,
    ResolvedGpuArch,
    RolloutBackend,
    RolloutServerProbe,
    RunRequest,
    RunResult,
    SchemaTarget,
    SetupRequest,
    SetupResult,
    ShellRequest,
    ToolName,
    TrainingMethod,
    VersionInfo,
    VersionPin,
)

_SCHEMA_REGISTRY: dict[SchemaTarget, tuple[type[object], ...]] = {
    SchemaTarget.SETUP: (SetupRequest, SetupResult, ErrorDetail, CliResponse),
    SchemaTarget.DOCTOR: (DoctorRequest, PreflightReport, ErrorDetail, CliResponse),
    SchemaTarget.LAUNCH: (LaunchRequest, CommandPlan, RunResult, JobSnapshot, ErrorDetail, CliResponse),
    SchemaTarget.RUN: (RunRequest, CommandPlan, RunResult, JobSnapshot, ErrorDetail, CliResponse),
    SchemaTarget.SHELL: (ShellRequest, CommandPlan, RunResult, JobSnapshot, ErrorDetail, CliResponse),
    SchemaTarget.IMAGES: (ImagesRequest, ImageCatalogReport, ErrorDetail, CliResponse),
    SchemaTarget.JOBS: (JobsRequest, JobListReport, ErrorDetail, CliResponse),
    SchemaTarget.PROBE_SERVER: (ProbeServerRequest, RolloutServerProbe, ErrorDetail, CliResponse),
}

_DEFAULT_DOCTOR = DoctorRequest()
_DEFAULT_SETUP = SetupRequest()
_DEFAULT_IMAGES = ImagesRequest()
_DEFAULT_JOBS = JobsRequest()
_DEFAULT_SHELL = ShellRequest()
_CPU_ONLY_HINT = "CPU-only work runs with `--gpus cpu` on `whitehalo launch` or `shell`, the default of `run`."
_ENGINE_UNREACHABLE = (DockerNotInstalledError, DockerNotRunningError, DockerPermissionDeniedError, DockerApiError)


def _all_schema_types() -> tuple[type[object], ...]:
    ordered: list[type[object]] = []
    seen: set[type[object]] = set()
    for group in _SCHEMA_REGISTRY.values():
        for cls in group:
            if cls not in seen:
                seen.add(cls)
                ordered.append(cls)
    ordered.append(VersionInfo)
    return tuple(ordered)


# --- Ergonomic Typed Value Factories ---


def example(relative_path: str) -> BuiltinExample:
    """Create a validated :class:`BuiltinExample` reference under ``examples/``."""
    return BuiltinExample(relative_path=relative_path)


def config_file(path: Path) -> ConfigFile:
    """Create a :class:`ConfigFile` pointing to a local YAML file."""
    return ConfigFile(path=path)


def override(key: str, value: OverrideScalar) -> ConfigOverride:
    """Create a typed :class:`ConfigOverride` (rendered as ``--key=value``)."""
    return ConfigOverride(key=key, value=value)


def custom_method(name: str) -> CustomMethod:
    """Reference a user-defined training script under ``scripts/training/``."""
    return CustomMethod(name=name)


def tool(name: str) -> ToolName:
    """Reference a Halo non-training tool under ``scripts/``."""
    return ToolName(value=name)


def version_info(catalog: ReleaseCatalog = DEFAULT_CATALOG) -> VersionInfo:
    """Return installed ``whitehalo`` version and pinned container catalog metadata."""
    return VersionInfo(
        package_version=HALO_VERSION,
        halo_version=catalog.halo_version,
        registry=catalog.registry,
        repository=catalog.repository,
        vllm_version=catalog.vllm_version,
        vllm_inkling2_version=catalog.vllm_inkling2_version,
        sglang_version=catalog.sglang_version,
        quarantine_days=QUARANTINE_DAYS,
    )


def export_schemas(target: SchemaTarget = SchemaTarget.ALL) -> bytes:
    """Export JSON Schema (draft 2020-12) for ``whitehalo`` request/response structs via ``msgspec``."""
    types = _all_schema_types() if target is SchemaTarget.ALL else _SCHEMA_REGISTRY[target]
    return build_json_schema(types)


def _resolve_env_file_for_lint(policy: EnvFilePolicy, cwd: Path) -> Path | None:
    if isinstance(policy, ExplicitEnvFile):
        return (cwd / policy.path.expanduser()).resolve()
    if isinstance(policy, AutoEnvFile):
        candidate = cwd / ".env"
        return candidate.resolve() if candidate.is_file() else None
    return None


# --- Primary Client ---


class HaloClient:
    """Reusable, context-managed client owning the Docker/Podman and HTTP transports."""

    def __init__(
        self,
        *,
        catalog: ReleaseCatalog = DEFAULT_CATALOG,
        engine: ContainerEngine = ContainerEngine.AUTO,
        docker_endpoint: DockerEndpoint | None = None,
        cwd: Path | None = None,
        mode: ExecutionMode | None = None,
        docker_client: DockerEngineClient | None = None,
        http_transport: ModernHttpTransport | None = None,
    ) -> None:
        self._catalog = catalog
        self._default_engine = engine
        self._cwd = (cwd or Path.cwd()).resolve()
        self._forced_mode = mode
        self._owns_http = http_transport is None
        self._http = http_transport if http_transport is not None else ModernHttpTransport()
        self._owns_docker = docker_client is None
        self._docker_endpoint = docker_endpoint
        self._docker = docker_client
        self._extra_clients: dict[ContainerEngine, DockerEngineClient] = {}

    def _engine_client_for(self, requested: ContainerEngine) -> DockerEngineClient:
        # Built on first use, so DOCKER_HOST is parsed only by commands that need a container engine.
        if self._docker is None:
            self._docker = DockerEngineClient(
                self._docker_endpoint, engine=self._default_engine, http_transport=self._http
            )
        if requested is ContainerEngine.AUTO or requested.value == self._docker.engine_kind.value:
            return self._docker
        if requested not in self._extra_clients:
            self._extra_clients[requested] = DockerEngineClient(engine=requested, http_transport=self._http)
        return self._extra_clients[requested]

    def _effective_mode(self, requested_engine: ContainerEngine = ContainerEngine.AUTO) -> ExecutionMode:
        if self._forced_mode is not None:
            return self._forced_mode
        base = detect_execution_mode()
        if base is ExecutionMode.CONTAINER:
            return ExecutionMode.CONTAINER
        return self._engine_client_for(requested_engine).engine_kind.to_execution_mode()

    @property
    def mode(self) -> ExecutionMode:
        """Active execution mode (:attr:`ExecutionMode.DOCKER`, :attr:`ExecutionMode.PODMAN`, or :attr:`ExecutionMode.CONTAINER`)."""
        return self._effective_mode(self._default_engine)

    @property
    def catalog(self) -> ReleaseCatalog:
        """Pinned Halo release and container image catalog."""
        return self._catalog

    def close(self) -> None:
        """Close the Unix socket and HTTP transports owned by this client."""
        for extra in self._extra_clients.values():
            extra.close()
        self._extra_clients.clear()
        if self._owns_docker and self._docker is not None:
            self._docker.close()
        if self._owns_http:
            self._http.close()

    def __enter__(self) -> HaloClient:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _inspect_candidate_image(
        self,
        engine_client: DockerEngineClient,
        pair: ImagePair,
        explicit_image: ImageRef | None,
        version: VersionPin,
    ) -> tuple[ImageRef, InspectedImage | None]:
        if explicit_image is not None:
            return explicit_image, engine_client.inspect_image(explicit_image)

        if isinstance(version, PinnedRelease):
            pinned_candidates: list[ImageRef] = []
            if pair.local_pinned is not None:
                pinned_candidates.append(pair.local_pinned)
            pinned_candidates.append(pair.remote)
            for ref in pinned_candidates:
                hit = engine_client.inspect_image(ref)
                if hit is not None:
                    return ref, hit
            # Only accept the moving alias for a release pin if its OCI version label matches the pin.
            alias_hit = engine_client.inspect_image(pair.local_alias)
            if alias_hit is not None and alias_hit.version_label == version.version:
                return pair.local_alias, alias_hit
            return pair.remote, None

        for ref in (pair.local_alias, pair.remote):
            hit = engine_client.inspect_image(ref)
            if hit is not None:
                return ref, hit
        return pair.remote, None

    def _append_gpu_and_driver_checks(
        self,
        checks: list[PreflightCheck],
        *,
        gpus: tuple[GpuDevice, ...],
        gpu_probe: GpuProbeResult | None,
        requested_arch: ResolvedGpuArch | None,
        arch_error: ArchDetectionError | None,
        is_remote_host: bool,
        explicit_image: bool = False,
    ) -> None:
        if is_remote_host:
            checks.append(
                PreflightCheck(
                    name="gpu_hardware",
                    status=CheckStatus.SKIP,
                    summary="Skipped local nvidia-smi probe (targeting remote container host).",
                    hint="Verify GPUs and NVIDIA driver R580+ directly on the remote node.",
                )
            )
            return

        if gpu_probe is not None and gpu_probe.error is not None:
            checks.append(
                PreflightCheck(
                    name="gpu_hardware",
                    status=CheckStatus.FAIL,
                    summary=gpu_probe.error,
                    hint=f"Verify NVIDIA drivers and `nvidia-smi`. {_CPU_ONLY_HINT}",
                    error_code=ErrorCode.GPU_UNAVAILABLE,
                    exit_code=ExitCode.GPU_UNAVAILABLE,
                )
            )
        elif not gpus:
            checks.append(
                PreflightCheck(
                    name="gpu_hardware",
                    status=CheckStatus.FAIL,
                    summary="No NVIDIA GPUs detected via `nvidia-smi`.",
                    hint=f"Verify GPU hardware and driver installation. {_CPU_ONLY_HINT}",
                    error_code=ErrorCode.GPU_UNAVAILABLE,
                    exit_code=ExitCode.GPU_UNAVAILABLE,
                )
            )
        elif arch_error is not None:
            if explicit_image:
                checks.append(
                    PreflightCheck(
                        name="gpu_hardware",
                        status=CheckStatus.WARN,
                        summary=f"{arch_error.detail.message} Using explicit image instead.",
                    )
                )
            else:
                checks.append(
                    PreflightCheck(
                        name="gpu_hardware",
                        status=CheckStatus.FAIL,
                        summary=arch_error.detail.message,
                        hint=arch_error.detail.hint,
                        error_code=arch_error.detail.code,
                        exit_code=arch_error.detail.exit_code,
                    )
                )
        elif requested_arch is not None:
            if any(gpu.compatibility is GpuCompatibility.UNVALIDATED_WORKSTATION_BLACKWELL for gpu in gpus):
                checks.append(
                    PreflightCheck(
                        name="gpu_hardware",
                        status=CheckStatus.WARN,
                        summary=(
                            f"Detected {len(gpus)} GPU(s) ({gpus[0].name}, SM{gpus[0].compute_major}{gpus[0].compute_minor}); "
                            f"mapped to {requested_arch.value} (unvalidated workstation Blackwell: lacks datacenter SM100 tcgen05/FA4/DeepEP)."
                        ),
                        hint="Use SDPA or FlashAttention-2 (e.g. `--attn_implementation=sdpa`) on SM120/SM121 GPUs.",
                    )
                )
            elif any(gpu.unvalidated_path for gpu in gpus):
                checks.append(
                    PreflightCheck(
                        name="gpu_hardware",
                        status=CheckStatus.WARN,
                        summary=(
                            f"Detected {len(gpus)} GPU(s) ({gpus[0].name}, SM{gpus[0].compute_major}{gpus[0].compute_minor}); "
                            f"mapped to {requested_arch.value} (unvalidated compatibility path; single-GPU LoRA/QLoRA with FA2/SDPA)."
                        ),
                    )
                )
            else:
                checks.append(
                    PreflightCheck(
                        name="gpu_hardware",
                        status=CheckStatus.PASS,
                        summary=f"Detected {len(gpus)} GPU(s) ({gpus[0].name}); target arch: {requested_arch.value}.",
                    )
                )

        drivers = [gpu for gpu in gpus if gpu.driver_major is not None]
        if drivers:
            lowest = min(drivers, key=lambda g: g.driver_major or 0)
            assert lowest.driver_major is not None
            if lowest.driver_major < MIN_NVIDIA_DRIVER_MAJOR:
                checks.append(
                    PreflightCheck(
                        name="nvidia_driver",
                        status=CheckStatus.FAIL,
                        summary=(
                            f"Host NVIDIA driver {lowest.driver_version} is below Halo's CUDA 13.2 floor "
                            f"(R{MIN_NVIDIA_DRIVER_MAJOR}+)."
                        ),
                        hint=f"Upgrade the host NVIDIA driver to R{MIN_NVIDIA_DRIVER_MAJOR}+ before running Halo images.",
                        error_code=ErrorCode.DRIVER_TOO_OLD,
                        exit_code=ExitCode.DRIVER_TOO_OLD,
                    )
                )
            else:
                checks.append(
                    PreflightCheck(
                        name="nvidia_driver",
                        status=CheckStatus.PASS,
                        summary=f"NVIDIA driver {lowest.driver_version} meets CUDA 13.2 floor (R{MIN_NVIDIA_DRIVER_MAJOR}+).",
                    )
                )

    def doctor(self, request: DoctorRequest = _DEFAULT_DOCTOR) -> PreflightReport:
        """Run full host or in-container diagnostics (engine, arch, driver floor, GPU runtime, storage, scratch, .env, image)."""
        active_mode = self._effective_mode(request.engine)
        is_remote = active_mode is not ExecutionMode.CONTAINER and self._engine_client_for(request.engine).is_remote
        checks: list[PreflightCheck] = []

        gpu_probe = None if is_remote else probe_gpus()
        gpus: tuple[GpuDevice, ...] = () if gpu_probe is None else gpu_probe.devices
        recommended_arch: ResolvedGpuArch | None = None
        arch_error: ArchDetectionError | None = None
        try:
            recommended_arch = resolve_gpu_arch(request.arch, gpus)
        except ArchDetectionError as exc:
            arch_error = exc

        self._append_gpu_and_driver_checks(
            checks,
            gpus=gpus,
            gpu_probe=gpu_probe,
            requested_arch=recommended_arch,
            arch_error=arch_error,
            is_remote_host=is_remote,
            explicit_image=request.image is not None,
        )

        scratch = None if is_remote else discover_scratch_volume(request.scratch, cwd=self._cwd)
        if is_remote:
            checks.append(
                PreflightCheck(
                    name="scratch_volume",
                    status=CheckStatus.SKIP,
                    summary="Skipped local scratch probe (targeting remote container host).",
                )
            )
        elif scratch is not None:
            gib = scratch.available_bytes / (1024**3)
            tmpdir_warn = check_tmpdir_length(scratch)
            if tmpdir_warn is not None:
                checks.append(
                    PreflightCheck(
                        name="scratch_volume",
                        status=CheckStatus.WARN,
                        summary=f"Scratch volume {scratch.mount_point} ({gib:.1f} GiB free), but {tmpdir_warn}",
                    )
                )
            else:
                checks.append(
                    PreflightCheck(
                        name="scratch_volume",
                        status=CheckStatus.PASS,
                        summary=f"Scratch volume {scratch.mount_point} ({gib:.1f} GiB free, {scratch.filesystem_type}).",
                    )
                )
        else:
            checks.append(
                PreflightCheck(
                    name="scratch_volume",
                    status=CheckStatus.WARN,
                    summary="No local non-root volume with >20 GiB free found.",
                    hint="Set HALO_SCRATCH or pass ExplicitScratch(path=...) before large training runs.",
                )
            )

        env_file_path = _resolve_env_file_for_lint(request.env_file, self._cwd)
        if env_file_path is not None:
            env_warnings = check_env_file_hygiene(env_file_path)
            if env_warnings:
                checks.append(
                    PreflightCheck(
                        name="env_file",
                        status=CheckStatus.WARN,
                        summary="; ".join(env_warnings),
                        hint="Put comments on their own lines and comment out unset AWS_DEFAULT_REGION.",
                    )
                )
            else:
                checks.append(
                    PreflightCheck(
                        name="env_file",
                        status=CheckStatus.PASS,
                        summary=f"Environment file {env_file_path.name} syntax OK.",
                    )
                )

        if active_mode is ExecutionMode.CONTAINER:
            halo_bin = shutil.which("halo")
            if halo_bin is not None:
                checks.append(
                    PreflightCheck(
                        name="halo_runtime",
                        status=CheckStatus.PASS,
                        summary=f"Running inside Halo container; CLI found at {halo_bin}.",
                    )
                )
            else:
                checks.append(
                    PreflightCheck(
                        name="halo_runtime",
                        status=CheckStatus.WARN,
                        summary="Running in container mode; `halo` CLI not on PATH (will use `python -m halo.cli`).",
                    )
                )
            ok = all(check.status is not CheckStatus.FAIL for check in checks)
            return PreflightReport(
                mode=active_mode,
                ok=ok,
                engine=None,
                gpus=gpus,
                recommended_arch=recommended_arch,
                scratch=scratch,
                target_image=None,
                image_present=True,
                image_version=self._catalog.halo_version,
                checks=tuple(checks),
            )

        engine_client = self._engine_client_for(request.engine)
        engine_name = engine_client.engine_kind.value
        engine_bin = shutil.which(engine_name)
        if engine_bin is None:
            checks.append(
                PreflightCheck(
                    name="container_cli",
                    status=CheckStatus.FAIL,
                    summary=f"Container CLI `{engine_name}` not found on PATH.",
                    hint="Install Docker Engine or rootless Podman plus the NVIDIA Container Toolkit.",
                    error_code=ErrorCode.DOCKER_NOT_INSTALLED,
                    exit_code=ExitCode.DOCKER_NOT_INSTALLED,
                )
            )
            return PreflightReport(
                mode=active_mode,
                ok=False,
                engine=None,
                gpus=gpus,
                recommended_arch=recommended_arch,
                scratch=scratch,
                target_image=request.image,
                image_present=False,
                image_version=None,
                checks=tuple(checks),
            )
        checks.append(
            PreflightCheck(name="container_cli", status=CheckStatus.PASS, summary=f"Container CLI: {engine_bin}")
        )

        engine_info: ContainerEngineInfo | None = None
        try:
            if not engine_client.ping():
                raise DockerNotRunningError(f"{engine_name} did not respond OK to ping.")
            engine_info = engine_client.daemon_info()
            mode_notes: list[str] = []
            if engine_info.rootless:
                mode_notes.append("rootless")
            if engine_info.daemonless:
                mode_notes.append("daemonless CLI")
            if engine_info.needs_nvidia_runtime_flag:
                mode_notes.append("auto --runtime nvidia")
            note_str = f" ({', '.join(mode_notes)})" if mode_notes else ""
            checks.append(
                PreflightCheck(
                    name="container_engine",
                    status=CheckStatus.PASS,
                    summary=(
                        f"{engine_info.engine.value} {engine_info.server_version} reachable "
                        f"(runtime: {engine_info.default_runtime}){note_str}."
                    ),
                )
            )
        except (DockerNotRunningError, DockerPermissionDeniedError) as exc:
            checks.append(
                PreflightCheck(
                    name="container_engine",
                    status=CheckStatus.FAIL,
                    summary=exc.detail.message,
                    hint=exc.detail.hint,
                    error_code=exc.detail.code,
                    exit_code=exc.detail.exit_code,
                )
            )
            return PreflightReport(
                mode=active_mode,
                ok=False,
                engine=None,
                gpus=gpus,
                recommended_arch=recommended_arch,
                scratch=scratch,
                target_image=request.image,
                image_present=False,
                image_version=None,
                checks=tuple(checks),
            )

        if not is_supported_host_arch(engine_info.architecture):
            if request.image is not None:
                checks.append(
                    PreflightCheck(
                        name="host_architecture",
                        status=CheckStatus.WARN,
                        summary=(
                            f"Container host architecture is {engine_info.architecture!r}; "
                            f"using explicit custom image {request.image.full_name}."
                        ),
                    )
                )
            else:
                checks.append(
                    PreflightCheck(
                        name="host_architecture",
                        status=CheckStatus.FAIL,
                        summary=(
                            f"Container host architecture is {engine_info.architecture!r}; "
                            "published Halo images are x86_64 only."
                        ),
                        hint="Use an x86_64 host, or pass an explicit custom arm64 `--image` built from source.",
                        error_code=ErrorCode.UNSUPPORTED_HOST_ARCH,
                        exit_code=ExitCode.UNSUPPORTED_HOST_ARCH,
                    )
                )
        elif engine_info.architecture:
            checks.append(
                PreflightCheck(
                    name="host_architecture",
                    status=CheckStatus.PASS,
                    summary=f"Container host architecture: {engine_info.architecture}.",
                )
            )

        if not is_remote and gpus:
            if engine_info.engine is ResolvedContainerEngine.PODMAN:
                if engine_info.has_cdi_nvidia:
                    checks.append(
                        PreflightCheck(
                            name="gpu_container_runtime",
                            status=CheckStatus.PASS,
                            summary="NVIDIA CDI spec present for Podman (`--device nvidia.com/gpu=all`).",
                        )
                    )
                else:
                    checks.append(
                        PreflightCheck(
                            name="gpu_container_runtime",
                            status=CheckStatus.FAIL,
                            summary="No NVIDIA CDI spec found for Podman GPU passthrough.",
                            hint="Generate CDI spec: `sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml`.",
                            error_code=ErrorCode.TOOLKIT_MISSING,
                            exit_code=ExitCode.TOOLKIT_MISSING,
                        )
                    )
            elif engine_info.has_nvidia_toolkit:
                checks.append(
                    PreflightCheck(
                        name="gpu_container_runtime",
                        status=CheckStatus.PASS,
                        summary="NVIDIA Container Toolkit detected for Docker GPU passthrough.",
                    )
                )
            else:
                checks.append(
                    PreflightCheck(
                        name="gpu_container_runtime",
                        status=CheckStatus.FAIL,
                        summary="NVIDIA Container Toolkit not detected on this Docker host.",
                        hint="Install `nvidia-container-toolkit` and run `sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker`.",
                        error_code=ErrorCode.TOOLKIT_MISSING,
                        exit_code=ExitCode.TOOLKIT_MISSING,
                    )
                )

        target_image: ImageRef | None = request.image
        image_present = False
        image_version: str | None = None
        inspected: InspectedImage | None = None
        if target_image is None and recommended_arch is not None:
            pair = resolve_image_pair(
                ImageRole.TRAINER,
                arch=recommended_arch,
                version=request.version,
                catalog=self._catalog,
            )
            chosen_ref, inspected = self._inspect_candidate_image(engine_client, pair, None, request.version)
            target_image = chosen_ref
        elif target_image is not None:
            inspected = engine_client.inspect_image(target_image)

        if engine_info.storage_free_bytes is not None and engine_info.storage_root is not None:
            free_gib = engine_info.storage_free_bytes / (1024**3)
            if engine_info.storage_free_bytes < MIN_CONTAINER_STORAGE_BYTES:
                storage_status = CheckStatus.FAIL if inspected is None else CheckStatus.WARN
                checks.append(
                    PreflightCheck(
                        name="container_storage",
                        status=storage_status,
                        summary=(
                            f"Container storage {engine_info.storage_root} has only {free_gib:.1f} GiB free "
                            "(Halo images require ~45 GiB)."
                        ),
                        hint="Prune unused images or move container storage root onto a larger disk before `whitehalo setup`.",
                        error_code=ErrorCode.INSUFFICIENT_DISK,
                        exit_code=ExitCode.INSUFFICIENT_DISK,
                    )
                )
            else:
                checks.append(
                    PreflightCheck(
                        name="container_storage",
                        status=CheckStatus.PASS,
                        summary=f"Container storage {engine_info.storage_root} ({free_gib:.1f} GiB free).",
                    )
                )

        if target_image is None:
            checks.append(
                PreflightCheck(
                    name="halo_image",
                    status=CheckStatus.SKIP,
                    summary="Skipped image presence check because GPU architecture is unresolved.",
                    hint="Pass `--arch blackwell` or `--arch hopper` to verify a specific image.",
                )
            )
        elif inspected is None:
            checks.append(
                PreflightCheck(
                    name="halo_image",
                    status=CheckStatus.FAIL,
                    summary=f"Halo image not pulled locally: {target_image.full_name}",
                    hint="Run `whitehalo setup` (or `whitehalo.setup()`) to pull it (Hugging Face registry, ECR Public as fallback).",
                    error_code=ErrorCode.IMAGE_MISSING,
                    exit_code=ExitCode.IMAGE_MISSING,
                )
            )
        else:
            image_present = True
            image_version = inspected.version_label
            if image_version and image_version != self._catalog.halo_version:
                checks.append(
                    PreflightCheck(
                        name="halo_image",
                        status=CheckStatus.WARN,
                        summary=(
                            f"Image {target_image.full_name} is present (version {image_version}), "
                            f"but whitehalo expects {self._catalog.halo_version}."
                        ),
                        hint="Run `whitehalo setup --force` to align the image with this whitehalo release.",
                    )
                )
            else:
                checks.append(
                    PreflightCheck(
                        name="halo_image",
                        status=CheckStatus.PASS,
                        summary=f"Halo image ready: {target_image.full_name}",
                    )
                )

        ok = all(check.status is not CheckStatus.FAIL for check in checks)
        return PreflightReport(
            mode=active_mode,
            ok=ok,
            engine=engine_info,
            gpus=gpus,
            recommended_arch=recommended_arch,
            scratch=scratch,
            target_image=target_image,
            image_present=image_present,
            image_version=image_version,
            checks=tuple(checks),
        )

    def setup(self, request: SetupRequest = _DEFAULT_SETUP) -> SetupResult:
        """Pull and optionally retag prebuilt Halo container image(s) from the Hugging Face registry, falling back to ECR Public."""
        active_mode = self._effective_mode(request.engine)
        if active_mode is ExecutionMode.CONTAINER:
            return SetupResult(
                mode=active_mode,
                already_in_container=True,
                resolved_arch=None,
                images=(),
                verified_gpu=False,
            )

        engine_client = self._engine_client_for(request.engine)
        engine_name = engine_client.engine_kind.value
        if shutil.which(engine_name) is None:
            raise DockerNotInstalledError(f"Container CLI `{engine_name}` not found on PATH.")
        if not engine_client.ping():
            raise DockerNotRunningError(f"{engine_name} did not respond OK to ping.")
        engine_info = engine_client.daemon_info()
        if not is_supported_host_arch(engine_info.architecture):
            raise UnsupportedHostArchError(engine_info.architecture)

        needs_arch = ImageRole.TRAINER in request.roles
        gpus = () if engine_client.is_remote else detect_gpus()
        resolved_arch = resolve_gpu_arch(request.arch, gpus) if needs_arch else None

        pulled: list[PulledImage] = []
        trainer_ref: ImageRef | None = None
        resolved_pairs: list[tuple[ImageRole, ImagePair]] = [
            (
                role,
                resolve_image_pair(
                    role,
                    arch=resolved_arch,
                    version=request.version,
                    catalog=self._catalog,
                    registry=self._catalog.registry if request.registry is None else request.registry,
                    repository=self._catalog.repository if request.repository is None else request.repository,
                ),
            )
            for role in request.roles
        ]
        needs_pull = request.force_pull or any(
            engine_client.inspect_image(pair.remote) is None for _, pair in resolved_pairs
        )
        if (
            needs_pull
            and engine_info.storage_free_bytes is not None
            and engine_info.storage_free_bytes < MIN_CONTAINER_STORAGE_BYTES
        ):
            free_gib = engine_info.storage_free_bytes / (1024**3)
            raise InsufficientDiskError(
                f"Container storage {engine_info.storage_root} has only {free_gib:.1f} GiB free "
                "(Halo images require ~45 GiB)."
            )

        for role, pair in resolved_pairs:
            outcome = pull_and_retag_image(
                pair,
                docker_client=engine_client,
                retag=request.retag,
                force_pull=request.force_pull,
            )
            pulled.append(outcome)
            if role is ImageRole.TRAINER:
                trainer_ref = outcome.local_alias or outcome.remote

        verified = False
        if request.verify_gpu:
            if trainer_ref is None:
                raise GpuUnavailableError("GPU verification requires pulling the trainer image role.")
            runtime = "nvidia" if engine_info.needs_nvidia_runtime_flag else None
            verified = verify_container_gpu(
                trainer_ref,
                docker_client=engine_client,
                docker_runtime=runtime,
            )
            if not verified:
                raise GpuUnavailableError(
                    f"GPU verification failed inside {trainer_ref.full_name} (`torch.cuda.is_available()` was false or container exited non-zero).",
                    hint="Run `whitehalo doctor` to check NVIDIA driver R580+, NVIDIA Container Toolkit, or Podman CDI configuration.",
                )

        return SetupResult(
            mode=active_mode,
            already_in_container=False,
            resolved_arch=resolved_arch,
            images=tuple(pulled),
            verified_gpu=verified,
        )

    def images(self, request: ImagesRequest = _DEFAULT_IMAGES) -> ImageCatalogReport:
        """Inspect local (and optionally remote registry) status for all Halo catalog images."""
        active_mode = self._effective_mode(request.engine)
        engine_client = None if active_mode is ExecutionMode.CONTAINER else self._engine_client_for(request.engine)
        resolved_arch: ResolvedGpuArch | None = None
        try:
            gpus = () if engine_client is not None and engine_client.is_remote else detect_gpus()
            resolved_arch = resolve_gpu_arch(request.arch, gpus)
        except ArchDetectionError:
            resolved_arch = None

        roles: list[ImageRole] = []
        if resolved_arch is not None:
            roles.append(ImageRole.TRAINER)
        roles.extend([ImageRole.VLLM, ImageRole.VLLM_INKLING2, ImageRole.SGLANG])

        entries: list[LocalImageState] = []
        for role in roles:
            pair = resolve_image_pair(
                role,
                arch=resolved_arch,
                version=request.version,
                catalog=self._catalog,
            )
            inspected: InspectedImage | None = None
            if engine_client is not None:
                try:
                    _, inspected = self._inspect_candidate_image(engine_client, pair, None, request.version)
                except (DockerNotRunningError, DockerPermissionDeniedError):
                    inspected = None

            remote_reachable: bool | None = None
            remote_digest: str | None = None
            if request.check_remote:
                remote_probe = probe_remote_oci_digest(pair.remote, http=self._http)
                remote_reachable = remote_probe.reachable
                remote_digest = remote_probe.digest

            entries.append(
                LocalImageState(
                    role=role,
                    remote=pair.remote,
                    local_alias=pair.local_alias,
                    present_locally=inspected is not None,
                    local_version_label=inspected.version_label if inspected is not None else None,
                    local_size_bytes=inspected.size_bytes if inspected is not None else None,
                    remote_reachable=remote_reachable,
                    remote_digest=remote_digest,
                )
            )

        return ImageCatalogReport(
            mode=active_mode,
            resolved_arch=resolved_arch,
            halo_version=self._catalog.halo_version,
            entries=tuple(entries),
        )

    def jobs(self, request: JobsRequest = _DEFAULT_JOBS) -> JobListReport:
        """List Halo containers discovered on Docker or Podman."""
        if self._effective_mode(request.engine) is ExecutionMode.CONTAINER:
            return JobListReport(jobs=())
        engine_client = self._engine_client_for(request.engine)
        snapshots = engine_client.list_halo_containers(include_stopped=request.include_stopped)
        return JobListReport(jobs=snapshots)

    def probe_server(self, request: ProbeServerRequest) -> RolloutServerProbe:
        """Probe a vLLM or SGLang rollout server's ``/health`` and ``/v1/models``."""
        return probe_rollout_server(request, http=self._http)

    def _prepare_engine_context(
        self,
        options: ContainerOptions,
        *,
        auto_pull: bool,
        skip_preflight: bool,
        dry_run: bool,
    ) -> tuple[DockerEngineClient, ImageRef, bool, bool, tuple[str, ...]]:
        """Return the engine client, image, ``--runtime nvidia`` need, rootless flag and any plan warnings."""
        engine_client = self._engine_client_for(options.engine)
        needs_nvidia = False
        rootless = False
        daemon_reachable = False
        engine_warnings: tuple[str, ...] = ()

        if not dry_run and not skip_preflight:
            engine_name = engine_client.engine_kind.value
            if shutil.which(engine_name) is None:
                raise DockerNotInstalledError(f"Container CLI `{engine_name}` not found on PATH.")
            if not engine_client.ping():
                raise DockerNotRunningError(f"{engine_name} is not running.")
            info = engine_client.daemon_info()
            daemon_reachable = True
            # Only block non-x86_64 hosts when pulling/using published Halo catalog images; explicit custom images are allowed.
            if options.image is None and not is_supported_host_arch(info.architecture):
                raise UnsupportedHostArchError(info.architecture)
            needs_nvidia = info.needs_nvidia_runtime_flag
            rootless = info.rootless
        elif dry_run:
            # Probe daemon read-only during dry-run so --runtime nvidia, rootless memlock, and image ref match real runs.
            try:
                info = engine_client.daemon_info()
                needs_nvidia = info.needs_nvidia_runtime_flag
                rootless = info.rootless
                daemon_reachable = True
            except _ENGINE_UNREACHABLE as exc:
                engine_warnings = (
                    f"Dry run without a container engine ({exc.detail.message}). A real run asks the engine whether it "
                    "needs `--runtime nvidia`, whether it is rootless and which image tag it holds, so its command "
                    "may differ from this plan.",
                )

        gpu_probe = None if engine_client.is_remote else probe_gpus()
        gpus = () if gpu_probe is None else gpu_probe.devices
        if (
            not dry_run
            and not skip_preflight
            and not engine_client.is_remote
            and not isinstance(options.gpus, CpuOnly)
            and (gpu_probe is not None and (gpu_probe.error is not None or not gpus))
        ):
            raise GpuUnavailableError(
                gpu_probe.error or "No NVIDIA GPUs detected via `nvidia-smi`.",
                hint="Verify `nvidia-smi` and NVIDIA Container Toolkit, or pass `CpuOnly()` / `--gpus cpu`.",
            )

        if options.image is not None:
            chosen = options.image
            if not dry_run and not skip_preflight and engine_client.inspect_image(chosen) is None:
                if not auto_pull:
                    raise ImageNotFoundError(chosen.full_name, explicit=True)
                pull_explicit_image(chosen, docker_client=engine_client)
            return engine_client, chosen, needs_nvidia, rootless, engine_warnings

        resolved_arch = resolve_gpu_arch(options.arch, gpus)
        pair = resolve_image_pair(
            ImageRole.TRAINER,
            arch=resolved_arch,
            version=options.version,
            catalog=self._catalog,
        )
        if dry_run:
            if daemon_reachable:
                try:
                    chosen, inspected = self._inspect_candidate_image(engine_client, pair, None, options.version)
                    if inspected is not None:
                        return engine_client, chosen, needs_nvidia, rootless, engine_warnings
                except _ENGINE_UNREACHABLE:
                    pass
            preferred = pair.local_pinned if pair.local_pinned is not None else pair.local_alias
            return engine_client, preferred, needs_nvidia, rootless, engine_warnings

        if skip_preflight:
            preferred = pair.local_pinned if pair.local_pinned is not None else pair.local_alias
            return engine_client, preferred, needs_nvidia, rootless, engine_warnings

        chosen, inspected = self._inspect_candidate_image(engine_client, pair, None, options.version)
        if inspected is None:
            if not auto_pull:
                raise ImageNotFoundError(pair.remote.full_name)
            pulled = pull_and_retag_image(pair, docker_client=engine_client, retag=True, force_pull=False)
            chosen = pair.local_pinned or pulled.local_alias or pulled.remote
        return engine_client, chosen, needs_nvidia, rootless, engine_warnings

    def plan_launch(self, request: LaunchRequest, *, write_staged_file: bool = False) -> CommandPlan:
        """Compute a side-effect-free :class:`CommandPlan` for a training launch."""
        active_mode = self._effective_mode(request.container.engine)
        scratch = discover_scratch_volume(request.container.scratch, cwd=self._cwd)
        if active_mode is ExecutionMode.CONTAINER:
            return plan_launch(
                request,
                mode=active_mode,
                image=None,
                scratch=scratch,
                cwd=self._cwd,
                write_staged_file=write_staged_file,
            )
        engine_client, image, needs_nvidia, rootless, engine_warnings = self._prepare_engine_context(
            request.container,
            auto_pull=False,
            skip_preflight=True,
            dry_run=True,
        )
        plan = plan_launch(
            request,
            mode=active_mode,
            image=image,
            scratch=scratch,
            cwd=self._cwd,
            needs_nvidia_runtime_flag=needs_nvidia,
            rootless=rootless,
            is_remote_engine=engine_client.is_remote,
            write_staged_file=write_staged_file,
        )
        return msgspec.structs.replace(plan, warnings=(*plan.warnings, *engine_warnings))

    def launch(self, request: LaunchRequest, *, stream_to_stderr: bool = False) -> RunResult | JobHandle:
        """Validate preflight, stage any inline config, and launch a Halo training run."""
        active_mode = self._effective_mode(request.container.engine)
        scratch = discover_scratch_volume(request.container.scratch, cwd=self._cwd)
        image: ImageRef | None = None
        needs_nvidia = False
        rootless = False
        is_remote = False
        engine_client: DockerEngineClient | None = None
        engine_warnings: tuple[str, ...] = ()
        if active_mode is not ExecutionMode.CONTAINER:
            engine_client, image, needs_nvidia, rootless, engine_warnings = self._prepare_engine_context(
                request.container,
                auto_pull=request.auto_pull,
                skip_preflight=request.skip_preflight,
                dry_run=request.dry_run,
            )
            is_remote = engine_client.is_remote
            if not request.dry_run and scratch is not None and not is_remote:
                ensure_scratch_subdirs(scratch)
        plan = plan_launch(
            request,
            mode=active_mode,
            image=image,
            scratch=scratch,
            cwd=self._cwd,
            needs_nvidia_runtime_flag=needs_nvidia,
            rootless=rootless,
            is_remote_engine=is_remote,
            write_staged_file=not request.dry_run,
        )
        plan = msgspec.structs.replace(plan, warnings=(*plan.warnings, *engine_warnings))
        return execute_plan(
            plan,
            detach=request.detach,
            dry_run=request.dry_run,
            docker_client=engine_client,
            name=request.container.name,
            stream_to_stderr=stream_to_stderr,
        )

    def plan_run(self, request: RunRequest) -> CommandPlan:
        """Compute a side-effect-free :class:`CommandPlan` for a Halo non-training tool."""
        active_mode = self._effective_mode(request.container.engine)
        scratch = discover_scratch_volume(request.container.scratch, cwd=self._cwd)
        if active_mode is ExecutionMode.CONTAINER:
            return plan_run(request, mode=active_mode, image=None, scratch=scratch, cwd=self._cwd)
        _, image, needs_nvidia, rootless, engine_warnings = self._prepare_engine_context(
            request.container,
            auto_pull=False,
            skip_preflight=True,
            dry_run=True,
        )
        plan = plan_run(
            request,
            mode=active_mode,
            image=image,
            scratch=scratch,
            cwd=self._cwd,
            needs_nvidia_runtime_flag=needs_nvidia,
            rootless=rootless,
        )
        return msgspec.structs.replace(plan, warnings=(*plan.warnings, *engine_warnings))

    def run(self, request: RunRequest, *, stream_to_stderr: bool = False) -> RunResult | JobHandle:
        """Validate preflight and execute a Halo non-training tool."""
        active_mode = self._effective_mode(request.container.engine)
        scratch = discover_scratch_volume(request.container.scratch, cwd=self._cwd)
        image: ImageRef | None = None
        needs_nvidia = False
        rootless = False
        engine_client: DockerEngineClient | None = None
        engine_warnings: tuple[str, ...] = ()
        if active_mode is not ExecutionMode.CONTAINER:
            engine_client, image, needs_nvidia, rootless, engine_warnings = self._prepare_engine_context(
                request.container,
                auto_pull=request.auto_pull,
                skip_preflight=request.skip_preflight,
                dry_run=request.dry_run,
            )
            if not request.dry_run and scratch is not None and not engine_client.is_remote:
                ensure_scratch_subdirs(scratch)
        plan = plan_run(
            request,
            mode=active_mode,
            image=image,
            scratch=scratch,
            cwd=self._cwd,
            needs_nvidia_runtime_flag=needs_nvidia,
            rootless=rootless,
        )
        plan = msgspec.structs.replace(plan, warnings=(*plan.warnings, *engine_warnings))
        return execute_plan(
            plan,
            detach=request.detach,
            dry_run=request.dry_run,
            docker_client=engine_client,
            name=request.container.name,
            stream_to_stderr=stream_to_stderr,
        )

    def plan_shell(self, request: ShellRequest = _DEFAULT_SHELL, *, interactive_tty: bool = True) -> CommandPlan:
        """Compute a side-effect-free :class:`CommandPlan` for an interactive Halo shell."""
        active_mode = self._effective_mode(request.container.engine)
        scratch = discover_scratch_volume(request.container.scratch, cwd=self._cwd)
        if active_mode is ExecutionMode.CONTAINER:
            return plan_shell(request, mode=active_mode, image=None, scratch=scratch, cwd=self._cwd)
        _, image, needs_nvidia, rootless, engine_warnings = self._prepare_engine_context(
            request.container,
            auto_pull=False,
            skip_preflight=True,
            dry_run=True,
        )
        plan = plan_shell(
            request,
            mode=active_mode,
            image=image,
            scratch=scratch,
            cwd=self._cwd,
            needs_nvidia_runtime_flag=needs_nvidia,
            rootless=rootless,
            interactive_tty=interactive_tty,
        )
        return msgspec.structs.replace(plan, warnings=(*plan.warnings, *engine_warnings))

    def shell(
        self,
        request: ShellRequest = _DEFAULT_SHELL,
        *,
        interactive_tty: bool = True,
        stream_to_stderr: bool = False,
    ) -> RunResult | JobHandle:
        """Open an interactive shell inside the configured Halo container."""
        active_mode = self._effective_mode(request.container.engine)
        scratch = discover_scratch_volume(request.container.scratch, cwd=self._cwd)
        image: ImageRef | None = None
        needs_nvidia = False
        rootless = False
        engine_client: DockerEngineClient | None = None
        engine_warnings: tuple[str, ...] = ()
        if active_mode is not ExecutionMode.CONTAINER:
            engine_client, image, needs_nvidia, rootless, engine_warnings = self._prepare_engine_context(
                request.container,
                auto_pull=request.auto_pull,
                skip_preflight=request.skip_preflight,
                dry_run=request.dry_run,
            )
            if not request.dry_run and scratch is not None and not engine_client.is_remote:
                ensure_scratch_subdirs(scratch)
        plan = plan_shell(
            request,
            mode=active_mode,
            image=image,
            scratch=scratch,
            cwd=self._cwd,
            needs_nvidia_runtime_flag=needs_nvidia,
            rootless=rootless,
            interactive_tty=interactive_tty and not stream_to_stderr,
        )
        plan = msgspec.structs.replace(plan, warnings=(*plan.warnings, *engine_warnings))
        return execute_plan(
            plan,
            detach=False,
            dry_run=request.dry_run,
            docker_client=engine_client,
            name=request.container.name,
            stream_to_stderr=stream_to_stderr,
        )

    # --- Ergonomic Method Shortcuts ---

    def _launch_method(
        self,
        method: MethodSpec,
        config: ConfigSource,
        *,
        nproc: int = 1,
        overrides: Sequence[ConfigOverride] = (),
        accelerate_config: Path | None = None,
        port: PortNumber | None = None,
        numa_binding: NumaAffinity | None = None,
        rollout_backend: RolloutBackend | None = None,
        container: ContainerOptions | None = None,
        detach: bool = False,
        auto_pull: bool = False,
        dry_run: bool = False,
        skip_preflight: bool = False,
    ) -> RunResult | JobHandle:
        return self.launch(
            LaunchRequest(
                method=method,
                config=config,
                nproc=nproc,
                overrides=tuple(overrides),
                accelerate_config=accelerate_config,
                port=port,
                numa_binding=numa_binding,
                rollout_backend=rollout_backend,
                container=container if container is not None else ContainerOptions(),
                detach=detach,
                auto_pull=auto_pull,
                dry_run=dry_run,
                skip_preflight=skip_preflight,
            )
        )

    def sft(
        self,
        config: ConfigSource,
        *,
        nproc: int = 1,
        overrides: Sequence[ConfigOverride] = (),
        accelerate_config: Path | None = None,
        port: PortNumber | None = None,
        numa_binding: NumaAffinity | None = None,
        container: ContainerOptions | None = None,
        detach: bool = False,
        auto_pull: bool = False,
        dry_run: bool = False,
        skip_preflight: bool = False,
    ) -> RunResult | JobHandle:
        """Launch supervised fine-tuning (``sft``)."""
        return self._launch_method(
            TrainingMethod.SFT,
            config,
            nproc=nproc,
            overrides=overrides,
            accelerate_config=accelerate_config,
            port=port,
            numa_binding=numa_binding,
            container=container,
            detach=detach,
            auto_pull=auto_pull,
            dry_run=dry_run,
            skip_preflight=skip_preflight,
        )

    def dpo(
        self,
        config: ConfigSource,
        *,
        nproc: int = 1,
        overrides: Sequence[ConfigOverride] = (),
        accelerate_config: Path | None = None,
        port: PortNumber | None = None,
        numa_binding: NumaAffinity | None = None,
        container: ContainerOptions | None = None,
        detach: bool = False,
        auto_pull: bool = False,
        dry_run: bool = False,
        skip_preflight: bool = False,
    ) -> RunResult | JobHandle:
        """Launch Direct Preference Optimization (``preference/dpo``)."""
        return self._launch_method(
            TrainingMethod.DPO,
            config,
            nproc=nproc,
            overrides=overrides,
            accelerate_config=accelerate_config,
            port=port,
            numa_binding=numa_binding,
            container=container,
            detach=detach,
            auto_pull=auto_pull,
            dry_run=dry_run,
            skip_preflight=skip_preflight,
        )

    def smpo(
        self,
        config: ConfigSource,
        *,
        nproc: int = 1,
        overrides: Sequence[ConfigOverride] = (),
        accelerate_config: Path | None = None,
        port: PortNumber | None = None,
        numa_binding: NumaAffinity | None = None,
        container: ContainerOptions | None = None,
        detach: bool = False,
        auto_pull: bool = False,
        dry_run: bool = False,
        skip_preflight: bool = False,
    ) -> RunResult | JobHandle:
        """Launch Simple Margin Preference Optimization (``preference/smpo``)."""
        return self._launch_method(
            TrainingMethod.SMPO,
            config,
            nproc=nproc,
            overrides=overrides,
            accelerate_config=accelerate_config,
            port=port,
            numa_binding=numa_binding,
            container=container,
            detach=detach,
            auto_pull=auto_pull,
            dry_run=dry_run,
            skip_preflight=skip_preflight,
        )

    def kto(
        self,
        config: ConfigSource,
        *,
        nproc: int = 1,
        overrides: Sequence[ConfigOverride] = (),
        accelerate_config: Path | None = None,
        port: PortNumber | None = None,
        numa_binding: NumaAffinity | None = None,
        container: ContainerOptions | None = None,
        detach: bool = False,
        auto_pull: bool = False,
        dry_run: bool = False,
        skip_preflight: bool = False,
    ) -> RunResult | JobHandle:
        """Launch Kahneman-Tversky Optimization (``preference/kto``)."""
        return self._launch_method(
            TrainingMethod.KTO,
            config,
            nproc=nproc,
            overrides=overrides,
            accelerate_config=accelerate_config,
            port=port,
            numa_binding=numa_binding,
            container=container,
            detach=detach,
            auto_pull=auto_pull,
            dry_run=dry_run,
            skip_preflight=skip_preflight,
        )

    def grpo(
        self,
        config: ConfigSource,
        *,
        mode: GrpoMode = GrpoMode.ONLINE,
        nproc: int = 1,
        overrides: Sequence[ConfigOverride] = (),
        accelerate_config: Path | None = None,
        port: PortNumber | None = None,
        numa_binding: NumaAffinity | None = None,
        rollout_backend: RolloutBackend | None = None,
        container: ContainerOptions | None = None,
        detach: bool = False,
        auto_pull: bool = False,
        dry_run: bool = False,
        skip_preflight: bool = False,
    ) -> RunResult | JobHandle:
        """Launch online, offline, or environmental GRPO."""
        return self._launch_method(
            mode.to_method(),
            config,
            nproc=nproc,
            overrides=overrides,
            accelerate_config=accelerate_config,
            port=port,
            numa_binding=numa_binding,
            rollout_backend=rollout_backend,
            container=container,
            detach=detach,
            auto_pull=auto_pull,
            dry_run=dry_run,
            skip_preflight=skip_preflight,
        )


# --- Module-Level Convenience Functions ---


def setup(request: SetupRequest = _DEFAULT_SETUP) -> SetupResult:
    """Pull and optionally retag Halo container image(s) using a short-lived :class:`HaloClient`."""
    with HaloClient(engine=request.engine) as client:
        return client.setup(request)


def doctor(request: DoctorRequest = _DEFAULT_DOCTOR) -> PreflightReport:
    """Run host or container readiness diagnostics using a short-lived :class:`HaloClient`."""
    with HaloClient(engine=request.engine) as client:
        return client.doctor(request)


def images(request: ImagesRequest = _DEFAULT_IMAGES) -> ImageCatalogReport:
    """Inspect Halo image catalog availability using a short-lived :class:`HaloClient`."""
    with HaloClient(engine=request.engine) as client:
        return client.images(request)


def jobs(request: JobsRequest = _DEFAULT_JOBS) -> JobListReport:
    """List Halo containers on Docker or Podman using a short-lived :class:`HaloClient`."""
    with HaloClient(engine=request.engine) as client:
        return client.jobs(request)


def probe_server(endpoint: EndpointUrl, *, timeout_seconds: float = 5.0) -> RolloutServerProbe:
    """Probe a vLLM or SGLang rollout server's ``/health`` and ``/v1/models``."""
    with HaloClient() as client:
        return client.probe_server(ProbeServerRequest(endpoint=endpoint, timeout_seconds=timeout_seconds))


def launch(request: LaunchRequest) -> RunResult | JobHandle:
    """Launch a Halo training job using a short-lived :class:`HaloClient`."""
    with HaloClient(engine=request.container.engine) as client:
        return client.launch(request)


def run(request: RunRequest) -> RunResult | JobHandle:
    """Execute a Halo non-training tool using a short-lived :class:`HaloClient`."""
    with HaloClient(engine=request.container.engine) as client:
        return client.run(request)


def shell(request: ShellRequest = _DEFAULT_SHELL) -> RunResult | JobHandle:
    """Open an interactive Halo container shell using a short-lived :class:`HaloClient`."""
    with HaloClient(engine=request.container.engine) as client:
        return client.shell(request)


def sft(
    config: ConfigSource,
    *,
    nproc: int = 1,
    overrides: Sequence[ConfigOverride] = (),
    accelerate_config: Path | None = None,
    port: PortNumber | None = None,
    numa_binding: NumaAffinity | None = None,
    container: ContainerOptions | None = None,
    detach: bool = False,
    auto_pull: bool = False,
    dry_run: bool = False,
    skip_preflight: bool = False,
) -> RunResult | JobHandle:
    """One-line SFT launch helper."""
    engine = container.engine if container is not None else ContainerEngine.AUTO
    with HaloClient(engine=engine) as client:
        return client.sft(
            config,
            nproc=nproc,
            overrides=overrides,
            accelerate_config=accelerate_config,
            port=port,
            numa_binding=numa_binding,
            container=container,
            detach=detach,
            auto_pull=auto_pull,
            dry_run=dry_run,
            skip_preflight=skip_preflight,
        )


def dpo(
    config: ConfigSource,
    *,
    nproc: int = 1,
    overrides: Sequence[ConfigOverride] = (),
    accelerate_config: Path | None = None,
    port: PortNumber | None = None,
    numa_binding: NumaAffinity | None = None,
    container: ContainerOptions | None = None,
    detach: bool = False,
    auto_pull: bool = False,
    dry_run: bool = False,
    skip_preflight: bool = False,
) -> RunResult | JobHandle:
    """One-line DPO launch helper."""
    engine = container.engine if container is not None else ContainerEngine.AUTO
    with HaloClient(engine=engine) as client:
        return client.dpo(
            config,
            nproc=nproc,
            overrides=overrides,
            accelerate_config=accelerate_config,
            port=port,
            numa_binding=numa_binding,
            container=container,
            detach=detach,
            auto_pull=auto_pull,
            dry_run=dry_run,
            skip_preflight=skip_preflight,
        )


def smpo(
    config: ConfigSource,
    *,
    nproc: int = 1,
    overrides: Sequence[ConfigOverride] = (),
    accelerate_config: Path | None = None,
    port: PortNumber | None = None,
    numa_binding: NumaAffinity | None = None,
    container: ContainerOptions | None = None,
    detach: bool = False,
    auto_pull: bool = False,
    dry_run: bool = False,
    skip_preflight: bool = False,
) -> RunResult | JobHandle:
    """One-line SMPO launch helper."""
    engine = container.engine if container is not None else ContainerEngine.AUTO
    with HaloClient(engine=engine) as client:
        return client.smpo(
            config,
            nproc=nproc,
            overrides=overrides,
            accelerate_config=accelerate_config,
            port=port,
            numa_binding=numa_binding,
            container=container,
            detach=detach,
            auto_pull=auto_pull,
            dry_run=dry_run,
            skip_preflight=skip_preflight,
        )


def kto(
    config: ConfigSource,
    *,
    nproc: int = 1,
    overrides: Sequence[ConfigOverride] = (),
    accelerate_config: Path | None = None,
    port: PortNumber | None = None,
    numa_binding: NumaAffinity | None = None,
    container: ContainerOptions | None = None,
    detach: bool = False,
    auto_pull: bool = False,
    dry_run: bool = False,
    skip_preflight: bool = False,
) -> RunResult | JobHandle:
    """One-line KTO launch helper."""
    engine = container.engine if container is not None else ContainerEngine.AUTO
    with HaloClient(engine=engine) as client:
        return client.kto(
            config,
            nproc=nproc,
            overrides=overrides,
            accelerate_config=accelerate_config,
            port=port,
            numa_binding=numa_binding,
            container=container,
            detach=detach,
            auto_pull=auto_pull,
            dry_run=dry_run,
            skip_preflight=skip_preflight,
        )


def grpo(
    config: ConfigSource,
    *,
    mode: GrpoMode = GrpoMode.ONLINE,
    nproc: int = 1,
    overrides: Sequence[ConfigOverride] = (),
    accelerate_config: Path | None = None,
    port: PortNumber | None = None,
    numa_binding: NumaAffinity | None = None,
    rollout_backend: RolloutBackend | None = None,
    container: ContainerOptions | None = None,
    detach: bool = False,
    auto_pull: bool = False,
    dry_run: bool = False,
    skip_preflight: bool = False,
) -> RunResult | JobHandle:
    """One-line online, offline, or environmental GRPO launch helper."""
    engine = container.engine if container is not None else ContainerEngine.AUTO
    with HaloClient(engine=engine) as client:
        return client.grpo(
            config,
            mode=mode,
            nproc=nproc,
            overrides=overrides,
            accelerate_config=accelerate_config,
            port=port,
            numa_binding=numa_binding,
            rollout_backend=rollout_backend,
            container=container,
            detach=detach,
            auto_pull=auto_pull,
            dry_run=dry_run,
            skip_preflight=skip_preflight,
        )


__all__ = [
    "HaloClient",
    "config_file",
    "custom_method",
    "doctor",
    "dpo",
    "example",
    "export_schemas",
    "grpo",
    "images",
    "is_in_container",
    "jobs",
    "kto",
    "launch",
    "override",
    "probe_server",
    "run",
    "setup",
    "sft",
    "shell",
    "smpo",
    "tool",
    "version_info",
]
