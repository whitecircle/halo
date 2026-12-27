"""Pure, side-effect-free command planner for Docker, rootless/rootful Podman, and in-container direct mode."""

from __future__ import annotations

import os
import shutil
from collections.abc import Mapping
from pathlib import Path

import msgspec

from whitehalo.config_stage import above_date_pattern, is_too_broad_to_mount, output_dir_mount, resolve_config_source
from whitehalo.docker_api import HALO_CONTAINER_LABEL
from whitehalo.errors import InvalidConfigError, InvalidRequestError
from whitehalo.probe import (
    can_set_unlimited_memlock,
    check_tmpdir_length,
    detect_rdma_devices,
    is_halo_repo,
)
from whitehalo.types import (
    AllGpus,
    AutoAwsMount,
    AutoEnvFile,
    AutoRepo,
    BindMount,
    CommandPlan,
    ConfigOverride,
    ContainerOptions,
    CpuOnly,
    DeviceIndices,
    EnvEntry,
    ExecutionMode,
    ExplicitAwsMount,
    ExplicitEnvFile,
    ImageRef,
    ImageWorkspace,
    InlineConfig,
    LaunchRequest,
    LocalRepo,
    NoAwsMount,
    NoEnvFile,
    RdmaMode,
    ResolvedContainerEngine,
    RolloutBackend,
    RunRequest,
    ScratchVolume,
    ShellRequest,
    method_cli_name,
)

_CONTAINER_WORKSPACE = Path("/workspace")
_CONTAINER_HOME = Path("/root")
_CONTAINER_AWS_DIR = _CONTAINER_HOME / ".aws"
_SHARED_MEMORY = BindMount(host_path=Path("/dev/shm"), container_path=Path("/dev/shm"))
_CHECKPOINTS = Path("checkpoints")
_TRAINER_DEFAULT_OUTPUT_DIR = Path("trainer_output")

_ROLLOUT_BACKEND_ENV: dict[RolloutBackend, tuple[EnvEntry, ...]] = {
    RolloutBackend.MODAL: (
        EnvEntry(name="HALO_SANDBOX_BACKEND", value="modal"),
        EnvEntry(name="HALO_SANDBOX_REPL", value="1"),
    ),
    RolloutBackend.BASETEN: (EnvEntry(name="HALO_SANDBOX_BACKEND", value="baseten"),),
    RolloutBackend.DAYTONA: (EnvEntry(name="HALO_SANDBOX_BACKEND", value="daytona"),),
}


class _ContainerLabel(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """Typed container label entry (OCI reverse-DNS key + value)."""

    key: str
    value: str


def _dedupe_mounts(mounts: list[BindMount]) -> tuple[BindMount, ...]:
    """Deduplicate mounts by ``(host, container)``, letting later explicit entries override earlier ones."""
    latest: dict[tuple[Path, Path], BindMount] = {}
    for mount in mounts:
        key = (mount.host_path, mount.container_path)
        if key in latest:
            del latest[key]
        latest[key] = mount
    return tuple(latest.values())


def _dedupe_env(entries: list[EnvEntry]) -> tuple[EnvEntry, ...]:
    latest: dict[str, EnvEntry] = {}
    for entry in entries:
        latest[entry.name] = entry
    return tuple(latest.values())


def _dedupe_paths(paths: list[Path]) -> tuple[Path, ...]:
    seen: set[Path] = set()
    ordered: list[Path] = []
    for path in paths:
        if path not in seen:
            seen.add(path)
            ordered.append(path)
    return tuple(ordered)


def _resolve_repo_root(options: ContainerOptions, cwd: Path) -> Path | None:
    if isinstance(options.repo, ImageWorkspace):
        return None
    if isinstance(options.repo, LocalRepo):
        resolved = (cwd / options.repo.path.expanduser()).resolve()
        if not is_halo_repo(resolved):
            raise InvalidRequestError(
                f"LocalRepo path is not a Halo checkout: {resolved}",
                hint="Point LocalRepo to a directory containing halo/, scripts/training/, and pyproject.toml.",
            )
        return resolved
    assert isinstance(options.repo, AutoRepo)
    return cwd if is_halo_repo(cwd) else None


def _resolve_env_file(options: ContainerOptions, cwd: Path) -> Path | None:
    if isinstance(options.env_file, NoEnvFile):
        return None
    if isinstance(options.env_file, ExplicitEnvFile):
        resolved = (cwd / options.env_file.path.expanduser()).resolve()
        if not resolved.is_file():
            raise InvalidConfigError(f"Environment file not found: {resolved}")
        return resolved
    assert isinstance(options.env_file, AutoEnvFile)
    candidate = cwd / ".env"
    return candidate.resolve() if candidate.is_file() else None


def _resolve_aws_dir(options: ContainerOptions, cwd: Path) -> Path | None:
    if isinstance(options.aws, NoAwsMount):
        return None
    if isinstance(options.aws, ExplicitAwsMount):
        resolved = (cwd / options.aws.path.expanduser()).resolve()
        if not resolved.is_dir():
            raise InvalidConfigError(f"AWS directory not found or not a directory: {resolved}")
        return resolved
    assert isinstance(options.aws, AutoAwsMount)
    default = Path.home() / ".aws"
    return default.resolve() if default.is_dir() else None


def _resolve_host_mount(mount: BindMount, cwd: Path) -> BindMount:
    """Join a relative host path to ``cwd``: passed bare, ``docker run -v`` would make it a named volume."""
    host = mount.host_path.expanduser()
    return msgspec.structs.replace(mount, host_path=host if host.is_absolute() else (cwd / host).resolve())


def _resolve_docker_runtime(
    options: ContainerOptions,
    *,
    engine: ResolvedContainerEngine,
    needs_nvidia_runtime_flag: bool,
    host_env: Mapping[str, str],
) -> str | None:
    if engine is ResolvedContainerEngine.PODMAN:
        return None
    if options.docker_runtime:
        return options.docker_runtime
    env_runtime = host_env.get("DOCKER_RUNTIME", "").strip()
    if env_runtime:
        return env_runtime
    if needs_nvidia_runtime_flag and not isinstance(options.gpus, CpuOnly):
        return "nvidia"
    return None


def _halo_cli_prefix(mode: ExecutionMode) -> tuple[str, ...]:
    if mode is not ExecutionMode.CONTAINER:
        return ("halo",)
    if shutil.which("halo") is not None:
        return ("halo",)
    return ("python", "-m", "halo.cli")


def _engine_for_mode(mode: ExecutionMode) -> ResolvedContainerEngine:
    return ResolvedContainerEngine.PODMAN if mode is ExecutionMode.PODMAN else ResolvedContainerEngine.DOCKER


def _resolve_accelerate_arg(
    accelerate_config: Path | None,
    *,
    mode: ExecutionMode,
    cwd: Path,
    repo_root: Path | None,
) -> tuple[str | None, tuple[BindMount, ...]]:
    if accelerate_config is None:
        return None, ()
    candidate = accelerate_config.expanduser()
    if mode is ExecutionMode.CONTAINER:
        if not candidate.is_absolute() and (cwd / candidate).is_file():
            return (cwd / candidate).resolve().as_posix(), ()
        return candidate.as_posix(), ()
    if candidate.is_absolute():
        resolved = candidate.resolve()
        if not resolved.is_file():
            raise InvalidConfigError(f"Accelerate config not found: {resolved}")
        return resolved.as_posix(), (BindMount(host_path=resolved, container_path=resolved, read_only=True),)
    if (cwd / candidate).is_file():
        resolved = (cwd / candidate).resolve()
        if repo_root is not None and resolved.is_relative_to(repo_root):
            return resolved.relative_to(repo_root).as_posix(), ()
        return resolved.as_posix(), (BindMount(host_path=resolved, container_path=resolved, read_only=True),)
    if repo_root is not None and (repo_root / candidate).is_file():
        return candidate.as_posix(), ()
    if candidate.as_posix().startswith("launcher-configs/"):
        return candidate.as_posix(), ()
    raise InvalidConfigError(
        f"Accelerate config not found: {accelerate_config}",
        hint="Pass an existing local YAML path or a built-in launcher-configs/... path.",
    )


def _output_dir_override(item: ConfigOverride) -> Path | None:
    """Return the ``output_dir`` that ``item`` sets, if it does: the trainer's parser reads ``-`` in a key as ``_``."""
    key, _, value = item.to_cli_arg().removeprefix("--").partition("=")
    return Path(value) if key.replace("-", "_") == "output_dir" else None


def _in_checkpoints(output_dir: Path) -> bool:
    """Whether ``output_dir`` is under the relative ``checkpoints/``, which is mounted whole at ``/workspace``."""
    return Path(os.path.normpath(output_dir)).is_relative_to(_CHECKPOINTS)


def _with_host_output_dir(
    overrides: tuple[ConfigOverride, ...], *, configured: Path | None, cwd: Path
) -> tuple[ConfigOverride, ...]:
    """Without a checkout, pass ``output_dir`` as the resolved host path it is mounted at.

    A relative one starts at ``cwd``, and the container has none of the host's symlinks. A config's ``checkpoints/``
    stays as it is.
    """

    def on_host(output_dir: Path) -> ConfigOverride:
        return ConfigOverride(key="output_dir", value=(cwd / os.path.expanduser(output_dir)).resolve().as_posix())

    given = [_output_dir_override(item) for item in overrides]
    if any(given):
        return tuple(on_host(path) if path else item for item, path in zip(overrides, given, strict=True))
    if configured is None or _in_checkpoints(configured) or on_host(configured).value == configured.as_posix():
        return overrides
    return (*overrides, on_host(configured))


def _missing_output_dir_mount(
    output_dir: Path,
    *,
    mounts: tuple[BindMount, ...],
    host_root: Path,
    is_remote_engine: bool,
    detach: bool,
    create_dir: bool,
    warnings: list[str],
) -> BindMount | None:
    """Return the mount ``output_dir`` needs to outlive the container, or ``None`` if ``mounts`` already hold it.

    A read-only mount of a parent directory does not hold it. A relative ``output_dir`` starts at ``host_root``. On a
    remote engine, whose directories whitehalo cannot see, a detached launch gets a warning, since its container stays,
    and any other launch raises.
    """
    fixed = above_date_pattern(output_dir)
    in_home = fixed.parts[:1] == ("~",)
    trainer_path = _CONTAINER_HOME.joinpath(*fixed.parts[1:]) if in_home else _CONTAINER_WORKSPACE / fixed
    container_dir = Path(os.path.normpath(trainer_path))

    covering = [mount for mount in mounts if container_dir.is_relative_to(mount.container_path)]
    if covering:
        nearest = max(covering, key=lambda mount: len(mount.container_path.parts))
        if not nearest.read_only or nearest.container_path == container_dir:
            return None
    elif _in_checkpoints(output_dir):
        fixed, container_dir = _CHECKPOINTS, _CONTAINER_WORKSPACE / _CHECKPOINTS

    if is_remote_engine:
        problem = f"No writable mount covers output_dir {output_dir}"
        remedy = (
            "Give output_dir a subdirectory of its own, which you can mount."
            if is_too_broad_to_mount(container_dir)
            else f"Mount a directory of the engine's host with --mount HOST_DIR:{container_dir}."
        )
        if not detach:
            raise InvalidRequestError(f"{problem}, so --rm would delete its checkpoints.", hint=remedy)
        warnings.append(f"{problem}. Copy the checkpoints out before you remove the container. {remedy}")
        return None

    return output_dir_mount(
        output_dir,
        host_dir=(host_root / os.path.expanduser(fixed)).resolve(),
        container_dir=container_dir,
        create_dir=create_dir,
    )


def _build_container_run_argv(
    *,
    engine: ResolvedContainerEngine,
    image: ImageRef,
    inner_argv: tuple[str, ...],
    options: ContainerOptions,
    mounts: tuple[BindMount, ...],
    env_entries: tuple[EnvEntry, ...],
    redacted_env_names: frozenset[str],
    devices: tuple[Path, ...],
    env_file: Path | None,
    working_dir: Path,
    detach: bool,
    interactive_tty: bool,
    docker_runtime: str | None,
    rootless: bool,
    labels: tuple[_ContainerLabel, ...],
    warnings: list[str],
) -> tuple[str, ...]:
    argv: list[str] = [engine.value, "run"]
    if detach:
        argv.append("-d")
    else:
        argv.append("--rm")
        if interactive_tty:
            argv.append("-it")

    if options.name:
        argv.extend(["--name", options.name])

    argv.extend(["--label", f"{HALO_CONTAINER_LABEL}=1"])
    for label in labels:
        argv.extend(["--label", f"{label.key}={label.value}"])

    if docker_runtime:
        argv.extend(["--runtime", docker_runtime])

    wants_gpu = not isinstance(options.gpus, CpuOnly)
    if wants_gpu:
        if engine is ResolvedContainerEngine.PODMAN:
            if isinstance(options.gpus, AllGpus):
                argv.extend(["--device", "nvidia.com/gpu=all"])
            else:
                assert isinstance(options.gpus, DeviceIndices)
                for idx in options.gpus.indices:
                    argv.extend(["--device", f"nvidia.com/gpu={idx}"])
            argv.append("--security-opt=label=disable")
        elif isinstance(options.gpus, AllGpus):
            argv.extend(["--gpus", "all"])
        else:
            assert isinstance(options.gpus, DeviceIndices)
            device_csv = ",".join(str(idx) for idx in options.gpus.indices)
            # Docker parses --gpus as CSV; literal double quotes keep multiple device IDs in one field.
            argv.extend(["--gpus", f'"device={device_csv}"'])

        argv.extend(["--ipc=host", f"--shm-size={options.shm_size}"])
        if rootless and not can_set_unlimited_memlock():
            warnings.append(
                "Rootless container engine without unlimited host RLIMIT_MEMLOCK; omitting `--ulimit memlock=-1` "
                "(raise memlock in /etc/security/limits.conf if NCCL/RDMA registration fails)."
            )
        else:
            argv.extend(["--ulimit", "memlock=-1"])
        argv.extend(["--ulimit", "stack=67108864"])

    for dev in devices:
        argv.extend(["--device", dev.as_posix()])

    if options.network_host:
        argv.extend(["--network", "host"])
    if options.sys_ptrace:
        argv.append("--cap-add=SYS_PTRACE")
    if env_file is not None:
        argv.extend(["--env-file", str(env_file)])

    for entry in env_entries:
        if entry.name in redacted_env_names:
            # Pass by name only so user --env secrets come from the subprocess env and never appear in argv/ps/plans.
            argv.extend(["-e", entry.name])
        else:
            argv.extend(["-e", f"{entry.name}={entry.value}"])
    for mount in mounts:
        argv.extend(["-v", mount.to_docker_arg()])

    argv.extend(["-w", working_dir.as_posix()])
    argv.append(image.full_name)
    argv.extend(inner_argv)
    return tuple(argv)


def _common_container_env_mounts_devices(
    options: ContainerOptions,
    *,
    cwd: Path,
    repo_root: Path | None,
    scratch: ScratchVolume | None,
    extra_mounts: tuple[BindMount, ...],
    rollout_backend: RolloutBackend | None,
    mount_cwd_if_zero_clone: Path | None,
) -> tuple[tuple[BindMount, ...], tuple[EnvEntry, ...], tuple[str, ...], tuple[Path, ...], list[str]]:
    mounts: list[BindMount] = []
    env_entries: list[EnvEntry] = [
        EnvEntry(name="PYTHONPATH", value=_CONTAINER_WORKSPACE.as_posix()),
        EnvEntry(name="CUDA_DEVICE_MAX_CONNECTIONS", value="1"),
    ]
    if isinstance(options.gpus, CpuOnly):
        # Override the image's NVIDIA_VISIBLE_DEVICES=all so hosts whose default runtime is nvidia expose zero GPUs.
        env_entries.extend(
            [
                EnvEntry(name="NVIDIA_VISIBLE_DEVICES", value="void"),
                EnvEntry(name="CUDA_VISIBLE_DEVICES", value=""),
            ]
        )
    devices: list[Path] = list(options.devices)
    warnings: list[str] = []

    if repo_root is not None:
        mounts.append(BindMount(host_path=repo_root, container_path=_CONTAINER_WORKSPACE))
    elif mount_cwd_if_zero_clone is not None:
        mounts.append(BindMount(host_path=mount_cwd_if_zero_clone, container_path=mount_cwd_if_zero_clone))

    if scratch is not None:
        scratch_str = scratch.mount_point.as_posix()
        mounts.append(BindMount(host_path=scratch.mount_point, container_path=scratch.mount_point))
        env_entries.extend(
            [
                EnvEntry(name="HF_HOME", value=f"{scratch_str}/hf"),
                EnvEntry(name="HF_DATASETS_CACHE", value=f"{scratch_str}/hf/datasets"),
                EnvEntry(name="TMPDIR", value=f"{scratch_str}/tmp"),
                EnvEntry(name="HALO_DATA_ROOT", value=scratch_str),
            ]
        )
        tmpdir_warn = check_tmpdir_length(scratch)
        if tmpdir_warn is not None:
            warnings.append(tmpdir_warn)
    elif not isinstance(options.gpus, CpuOnly):
        warnings.append(
            "No scratch volume >20 GB detected; HF caches and temp files will use the container root filesystem. "
            "Set HALO_SCRATCH or pass ExplicitScratch(path=...) for large training runs."
        )

    rdma_devices = detect_rdma_devices(options.rdma)
    if rdma_devices:
        devices.extend(rdma_devices)
    elif options.rdma in (RdmaMode.INFINIBAND, RdmaMode.EFA):
        warnings.append(
            f"Requested RDMA mode {options.rdma.value}, but no /dev/infiniband devices were found on this host."
        )
    if options.rdma is RdmaMode.EFA:
        env_entries.append(EnvEntry(name="FI_PROVIDER", value="efa"))

    aws_dir = _resolve_aws_dir(options, cwd)
    if aws_dir is not None:
        mounts.append(BindMount(host_path=aws_dir, container_path=_CONTAINER_AWS_DIR, read_only=True))

    mounts.extend(extra_mounts)
    mounts.extend(_resolve_host_mount(mount, cwd) for mount in options.mounts)

    if rollout_backend is not None:
        env_entries.extend(_ROLLOUT_BACKEND_ENV[rollout_backend])
    env_entries.extend(options.env)
    redacted_names = tuple(dict.fromkeys(entry.name for entry in options.env))

    return _dedupe_mounts(mounts), _dedupe_env(env_entries), redacted_names, _dedupe_paths(devices), warnings


def _in_container_env(options: ContainerOptions, rollout_backend: RolloutBackend | None) -> tuple[EnvEntry, ...]:
    entries: list[EnvEntry] = []
    if isinstance(options.gpus, DeviceIndices):
        entries.append(EnvEntry(name="CUDA_VISIBLE_DEVICES", value=",".join(str(i) for i in options.gpus.indices)))
    elif isinstance(options.gpus, CpuOnly):
        entries.extend(
            [
                EnvEntry(name="NVIDIA_VISIBLE_DEVICES", value="void"),
                EnvEntry(name="CUDA_VISIBLE_DEVICES", value=""),
            ]
        )
    if rollout_backend is not None:
        entries.extend(_ROLLOUT_BACKEND_ENV[rollout_backend])
    entries.extend(options.env)
    return _dedupe_env(entries)


def plan_launch(
    request: LaunchRequest,
    *,
    mode: ExecutionMode,
    image: ImageRef | None,
    scratch: ScratchVolume | None,
    cwd: Path,
    needs_nvidia_runtime_flag: bool = False,
    rootless: bool = False,
    is_remote_engine: bool = False,
    write_staged_file: bool = False,
    host_env: Mapping[str, str] | None = None,
) -> CommandPlan:
    """Build a deterministic, side-effect-free :class:`CommandPlan` for a training launch."""
    env_source = os.environ if host_env is None else host_env
    if is_remote_engine and mode is not ExecutionMode.CONTAINER and isinstance(request.config, InlineConfig):
        raise InvalidRequestError(
            "InlineConfig cannot be staged locally when targeting a remote container daemon.",
            hint="Use BuiltinExample(...) or a config file path on the remote host instead.",
        )
    repo_root = _resolve_repo_root(request.container, cwd)
    resolved_cfg = resolve_config_source(
        request.config,
        mode=mode,
        cwd=cwd,
        repo_root=repo_root,
        scratch=scratch,
        write_staged_file=write_staged_file,
    )
    accel_arg, accel_mounts = _resolve_accelerate_arg(
        request.accelerate_config,
        mode=mode,
        cwd=cwd,
        repo_root=repo_root,
    )

    overrides = request.overrides
    if mode is not ExecutionMode.CONTAINER and repo_root is None and not is_remote_engine:
        overrides = _with_host_output_dir(overrides, configured=resolved_cfg.output_dir, cwd=cwd)

    inner: list[str] = [
        *_halo_cli_prefix(mode),
        "launch",
        method_cli_name(request.method),
        resolved_cfg.cli_arg,
    ]
    if request.nproc > 1:
        inner.extend(["--nproc", str(request.nproc)])
    if accel_arg is not None:
        inner.extend(["--accelerate", accel_arg])
    if request.port is not None:
        inner.extend(["--port", str(request.port.value)])
    if request.numa_binding is not None:
        inner.extend(["--numa-binding", request.numa_binding.value])
    if request.rollout_backend is not None:
        inner.extend(["--halo-rollout-backend", request.rollout_backend.value])
    if overrides:
        inner.append("--")
        inner.extend(item.to_cli_arg() for item in overrides)

    if mode is ExecutionMode.CONTAINER:
        working_dir = (
            repo_root if repo_root is not None else (_CONTAINER_WORKSPACE if _CONTAINER_WORKSPACE.is_dir() else cwd)
        )
        return CommandPlan(
            mode=mode,
            argv=tuple(inner),
            image=None,
            working_dir=working_dir,
            mounts=(),
            env=_in_container_env(request.container, request.rollout_backend),
            staged_config_path=resolved_cfg.staged_path,
            warnings=resolved_cfg.warnings,
            redacted_env_names=tuple(dict.fromkeys(entry.name for entry in request.container.env)),
        )

    if image is None:
        raise InvalidRequestError("A container ImageRef is required to plan a container launch.")

    engine = _engine_for_mode(mode)
    mounts, env_entries, redacted_names, devices, warnings = _common_container_env_mounts_devices(
        request.container,
        cwd=cwd,
        repo_root=repo_root,
        scratch=scratch,
        extra_mounts=(*resolved_cfg.extra_mounts, *accel_mounts),
        rollout_backend=request.rollout_backend,
        mount_cwd_if_zero_clone=None,
    )
    # --ipc=host, which every launch with GPUs passes, shares the host's /dev/shm.
    shared = () if isinstance(request.container.gpus, CpuOnly) else (_SHARED_MEMORY,)
    overridden = [path for path in map(_output_dir_override, overrides) if path]
    output_mount = _missing_output_dir_mount(
        overridden[-1] if overridden else resolved_cfg.output_dir or _TRAINER_DEFAULT_OUTPUT_DIR,
        mounts=(*mounts, *shared),
        host_root=repo_root or cwd,
        is_remote_engine=is_remote_engine,
        detach=request.detach,
        create_dir=write_staged_file,
        warnings=warnings,
    )
    if output_mount is not None:
        mounts = (*mounts, output_mount)
    warnings.extend(resolved_cfg.warnings)
    hidden = [
        path
        for path in resolved_cfg.sibling_paths
        if not any(m.host_path == m.container_path and path.is_relative_to(m.host_path) for m in mounts)
    ]
    if hidden and resolved_cfg.host_file_path is not None:
        config_dir = resolved_cfg.host_file_path.parent
        warnings.append(
            f"Only the config file is mounted from {config_dir}, so these paths it names are missing in the "
            f"container: {', '.join(path.relative_to(config_dir).as_posix() for path in hidden)}. "
            "Mount them with --mount HOST:HOST:ro and name them by absolute path in the config."
        )
    env_file = _resolve_env_file(request.container, cwd)
    docker_runtime = _resolve_docker_runtime(
        request.container,
        engine=engine,
        needs_nvidia_runtime_flag=needs_nvidia_runtime_flag,
        host_env=env_source,
    )
    container_argv = _build_container_run_argv(
        engine=engine,
        image=image,
        inner_argv=tuple(inner),
        options=request.container,
        mounts=mounts,
        env_entries=env_entries,
        redacted_env_names=frozenset(redacted_names),
        devices=devices,
        env_file=env_file,
        working_dir=_CONTAINER_WORKSPACE,
        detach=request.detach,
        interactive_tty=False,
        docker_runtime=docker_runtime,
        rootless=rootless,
        labels=(_ContainerLabel(key="ai.whitecircle.whitehalo.method", value=method_cli_name(request.method)),),
        warnings=warnings,
    )
    return CommandPlan(
        mode=mode,
        argv=container_argv,
        image=image,
        working_dir=_CONTAINER_WORKSPACE,
        mounts=mounts,
        env=env_entries,
        staged_config_path=resolved_cfg.staged_path,
        warnings=tuple(warnings),
        redacted_env_names=redacted_names,
    )


def plan_run(
    request: RunRequest,
    *,
    mode: ExecutionMode,
    image: ImageRef | None,
    scratch: ScratchVolume | None,
    cwd: Path,
    needs_nvidia_runtime_flag: bool = False,
    rootless: bool = False,
    host_env: Mapping[str, str] | None = None,
) -> CommandPlan:
    """Build a deterministic :class:`CommandPlan` for a Halo non-training tool."""
    env_source = os.environ if host_env is None else host_env
    repo_root = _resolve_repo_root(request.container, cwd)

    inner: list[str] = [*_halo_cli_prefix(mode), "run", request.tool.value]
    if request.rollout_backend is not None:
        inner.extend(["--halo-rollout-backend", request.rollout_backend.value])
    if mode is not ExecutionMode.CONTAINER:
        inner.extend(["--root", _CONTAINER_WORKSPACE.as_posix()])
    if request.args:
        inner.append("--")
        inner.extend(request.args)

    if mode is ExecutionMode.CONTAINER:
        return CommandPlan(
            mode=mode,
            argv=tuple(inner),
            image=None,
            working_dir=cwd,
            mounts=(),
            env=_in_container_env(request.container, request.rollout_backend),
            staged_config_path=None,
            warnings=(),
            redacted_env_names=tuple(dict.fromkeys(entry.name for entry in request.container.env)),
        )

    if image is None:
        raise InvalidRequestError("A container ImageRef is required to plan a container tool run.")

    engine = _engine_for_mode(mode)
    mounts, env_entries, redacted_names, devices, warnings = _common_container_env_mounts_devices(
        request.container,
        cwd=cwd,
        repo_root=repo_root,
        scratch=scratch,
        extra_mounts=(),
        rollout_backend=request.rollout_backend,
        mount_cwd_if_zero_clone=cwd,
    )
    env_file = _resolve_env_file(request.container, cwd)
    docker_runtime = _resolve_docker_runtime(
        request.container,
        engine=engine,
        needs_nvidia_runtime_flag=needs_nvidia_runtime_flag,
        host_env=env_source,
    )
    working_dir = _CONTAINER_WORKSPACE if repo_root is not None else cwd
    container_argv = _build_container_run_argv(
        engine=engine,
        image=image,
        inner_argv=tuple(inner),
        options=request.container,
        mounts=mounts,
        env_entries=env_entries,
        redacted_env_names=frozenset(redacted_names),
        devices=devices,
        env_file=env_file,
        working_dir=working_dir,
        detach=request.detach,
        interactive_tty=False,
        docker_runtime=docker_runtime,
        rootless=rootless,
        labels=(_ContainerLabel(key="ai.whitecircle.whitehalo.tool", value=request.tool.value),),
        warnings=warnings,
    )
    return CommandPlan(
        mode=mode,
        argv=container_argv,
        image=image,
        working_dir=working_dir,
        mounts=mounts,
        env=env_entries,
        staged_config_path=None,
        warnings=tuple(warnings),
        redacted_env_names=redacted_names,
    )


def plan_shell(
    request: ShellRequest,
    *,
    mode: ExecutionMode,
    image: ImageRef | None,
    scratch: ScratchVolume | None,
    cwd: Path,
    needs_nvidia_runtime_flag: bool = False,
    rootless: bool = False,
    interactive_tty: bool = True,
    host_env: Mapping[str, str] | None = None,
) -> CommandPlan:
    """Build a deterministic :class:`CommandPlan` for an interactive Halo shell."""
    env_source = os.environ if host_env is None else host_env
    repo_root = _resolve_repo_root(request.container, cwd)

    if mode is ExecutionMode.CONTAINER:
        working_dir = (
            repo_root if repo_root is not None else (_CONTAINER_WORKSPACE if _CONTAINER_WORKSPACE.is_dir() else cwd)
        )
        return CommandPlan(
            mode=mode,
            argv=request.command,
            image=None,
            working_dir=working_dir,
            mounts=(),
            env=_in_container_env(request.container, None),
            staged_config_path=None,
            warnings=(),
            redacted_env_names=tuple(dict.fromkeys(entry.name for entry in request.container.env)),
        )

    if image is None:
        raise InvalidRequestError("A container ImageRef is required to plan a container shell.")

    engine = _engine_for_mode(mode)
    mounts, env_entries, redacted_names, devices, warnings = _common_container_env_mounts_devices(
        request.container,
        cwd=cwd,
        repo_root=repo_root,
        scratch=scratch,
        extra_mounts=(),
        rollout_backend=None,
        mount_cwd_if_zero_clone=cwd,
    )
    env_file = _resolve_env_file(request.container, cwd)
    docker_runtime = _resolve_docker_runtime(
        request.container,
        engine=engine,
        needs_nvidia_runtime_flag=needs_nvidia_runtime_flag,
        host_env=env_source,
    )
    container_argv = _build_container_run_argv(
        engine=engine,
        image=image,
        inner_argv=request.command,
        options=request.container,
        mounts=mounts,
        env_entries=env_entries,
        redacted_env_names=frozenset(redacted_names),
        devices=devices,
        env_file=env_file,
        working_dir=_CONTAINER_WORKSPACE,
        detach=False,
        interactive_tty=interactive_tty,
        docker_runtime=docker_runtime,
        rootless=rootless,
        labels=(_ContainerLabel(key="ai.whitecircle.whitehalo.shell", value="1"),),
        warnings=warnings,
    )
    return CommandPlan(
        mode=mode,
        argv=container_argv,
        image=image,
        working_dir=_CONTAINER_WORKSPACE,
        mounts=mounts,
        env=env_entries,
        staged_config_path=None,
        warnings=tuple(warnings),
        redacted_env_names=redacted_names,
    )
