"""Agent-native stdlib ``argparse`` CLI for ``whitehalo`` (zero ``typer``/``click``/``json``/``typing``)."""

from __future__ import annotations

import argparse
import os
import shlex
import sys
from collections.abc import Sequence
from pathlib import Path

import msgspec

from whitehalo._catalog import HALO_VERSION
from whitehalo.api import HaloClient, export_schemas, version_info
from whitehalo.codec import decode_json, encode_json
from whitehalo.errors import ErrorCode, ErrorDetail, ExitCode, InvalidRequestError, WhitehaloError
from whitehalo.executor import JobHandle
from whitehalo.types import (
    AllGpus,
    AutoAwsMount,
    AutoEnvFile,
    AutoRepo,
    AutoScratch,
    AwsMountPolicy,
    BindMount,
    BuiltinExample,
    CliResponse,
    ConfigFile,
    ConfigOverride,
    ConfigSource,
    ContainerEngine,
    ContainerOptions,
    CpuOnly,
    DeviceIndices,
    DoctorRequest,
    EndpointUrl,
    EnvEntry,
    EnvFilePolicy,
    ExplicitAwsMount,
    ExplicitEnvFile,
    ExplicitScratch,
    GpuArch,
    GpuSelection,
    ImageCatalogReport,
    ImageRef,
    ImageRole,
    ImagesRequest,
    ImageWorkspace,
    JobListReport,
    JobSnapshot,
    JobsRequest,
    LaunchRequest,
    LocalRepo,
    MovingTag,
    NoAwsMount,
    NoEnvFile,
    NoScratch,
    NumaAffinity,
    OutputFormat,
    PinnedRelease,
    PortNumber,
    PreflightReport,
    ProbeServerRequest,
    RdmaMode,
    RepoMount,
    RolloutBackend,
    RolloutServerProbe,
    RunRequest,
    RunResult,
    SchemaTarget,
    ScratchPolicy,
    SetupRequest,
    SetupResult,
    ShellRequest,
    ToolName,
    VersionInfo,
    VersionPin,
    parse_method_spec,
)

_MULTINODE_FLAGS = frozenset(
    {
        "--nnodes",
        "--node_rank",
        "--node-rank",
        "--master_addr",
        "--master-addr",
        "--master_port",
        "--master-port",
        "--rdzv_backend",
        "--rdzv-backend",
        "--rdzv_endpoint",
        "--rdzv-endpoint",
        "--rdzv_id",
        "--rdzv-id",
    }
)


def _resolve_output_format(requested: OutputFormat) -> OutputFormat:
    if requested is not OutputFormat.AUTO:
        return requested
    env_fmt = os.environ.get("WHITEHALO_FORMAT", "").strip().lower()
    if env_fmt == OutputFormat.JSON.value:
        return OutputFormat.JSON
    if env_fmt == OutputFormat.TEXT.value:
        return OutputFormat.TEXT
    return OutputFormat.TEXT if sys.stdout.isatty() else OutputFormat.JSON


def _write_stdout_bytes(payload: bytes) -> None:
    sys.stdout.buffer.write(payload)
    if not payload.endswith(b"\n"):
        sys.stdout.buffer.write(b"\n")
    sys.stdout.buffer.flush()


def _write_stdout_text(text: str) -> None:
    sys.stdout.write(text)
    if not text.endswith("\n"):
        sys.stdout.write("\n")
    sys.stdout.flush()


def _write_stderr_text(text: str) -> None:
    sys.stderr.write(text)
    if not text.endswith("\n"):
        sys.stderr.write("\n")
    sys.stderr.flush()


def _load_request_json[T](raw: str, target: type[T]) -> T:
    if raw.startswith("@"):
        path = Path(raw[1:]).expanduser()
        if not path.is_file():
            raise InvalidRequestError(f"Request JSON file not found: {path}")
        try:
            payload = path.read_bytes()
        except OSError as exc:
            raise InvalidRequestError(f"Cannot read request JSON file {path}: {exc}") from exc
    else:
        payload = raw.encode("utf-8")
    try:
        return decode_json(payload, target, strict=True)
    except (msgspec.ValidationError, msgspec.DecodeError, ValueError) as exc:
        raise InvalidRequestError(f"Invalid --request-json payload for {target.__name__}: {exc}") from exc


def _parse_version_pin(version: str | None, moving: bool) -> VersionPin:
    if moving and version is not None:
        raise InvalidRequestError("Cannot combine --moving with --version.")
    if moving:
        return MovingTag()
    if version is not None:
        return PinnedRelease(version=version)
    return PinnedRelease()


def _parse_gpu_selection(raw: str) -> GpuSelection:
    lowered = raw.strip().lower()
    if lowered == "all":
        return AllGpus()
    if lowered in ("cpu", "none"):
        return CpuOnly()
    try:
        indices = tuple(int(part.strip()) for part in lowered.split(",") if part.strip())
    except ValueError as exc:
        raise InvalidRequestError(
            f"Invalid --gpus value {raw!r}; expected 'all', 'cpu', or comma-separated indices."
        ) from exc
    if not indices:
        raise InvalidRequestError(f"Invalid --gpus value {raw!r}.")
    return DeviceIndices(indices=indices)


def _parse_repo_mount(raw: str) -> RepoMount:
    cleaned = raw.strip()
    if cleaned == "auto":
        return AutoRepo()
    if cleaned in ("none", "image"):
        return ImageWorkspace()
    return LocalRepo(path=Path(cleaned))


def _parse_scratch_policy(raw: str) -> ScratchPolicy:
    cleaned = raw.strip()
    if cleaned == "auto":
        return AutoScratch()
    if cleaned == "none":
        return NoScratch()
    return ExplicitScratch(path=Path(cleaned))


def _parse_env_file_policy(raw: str) -> EnvFilePolicy:
    cleaned = raw.strip()
    if cleaned == "auto":
        return AutoEnvFile()
    if cleaned == "none":
        return NoEnvFile()
    return ExplicitEnvFile(path=Path(cleaned))


def _parse_aws_policy(raw: str) -> AwsMountPolicy:
    cleaned = raw.strip()
    if cleaned == "auto":
        return AutoAwsMount()
    if cleaned == "none":
        return NoAwsMount()
    return ExplicitAwsMount(path=Path(cleaned))


def _parse_env_entries(items: Sequence[str]) -> tuple[EnvEntry, ...]:
    entries: list[EnvEntry] = []
    for item in items:
        if "=" not in item:
            raise InvalidRequestError(f"Invalid --env entry {item!r}; expected KEY=VALUE.")
        key, value = item.split("=", 1)
        entries.append(EnvEntry(name=key, value=value))
    return tuple(entries)


def _parse_bind_mounts(items: Sequence[str]) -> tuple[BindMount, ...]:
    mounts: list[BindMount] = []
    for item in items:
        parts = item.split(":")
        if len(parts) not in (2, 3):
            raise InvalidRequestError(f"Invalid --mount entry {item!r}; expected HOST:CONTAINER[:ro].")
        read_only = len(parts) == 3 and parts[2] == "ro"
        if len(parts) == 3 and parts[2] not in ("ro", "rw"):
            raise InvalidRequestError(f"Invalid mount mode in {item!r}; expected 'ro' or 'rw'.")
        mounts.append(BindMount(host_path=Path(parts[0]), container_path=Path(parts[1]), read_only=read_only))
    return tuple(mounts)


def _validate_request_json_exclusivity(known_part: Sequence[str], combined_extra: Sequence[str]) -> None:
    """Reject extra CLI flags or positionals alongside ``--request-json`` without leaking flag values."""
    conflicts: list[str] = []
    has_positional = False
    idx = 1  # skip subcommand name
    while idx < len(known_part):
        tok = known_part[idx]
        if tok in ("--request-json", "--format"):
            idx += 2
            continue
        if tok.startswith(("--request-json=", "--format=")):
            idx += 1
            continue
        if tok.startswith("-"):
            conflicts.append(tok.split("=", 1)[0])
        else:
            has_positional = True
        idx += 1
    for extra in combined_extra:
        if extra == "--":
            continue
        if extra.startswith("-"):
            conflicts.append(extra.split("=", 1)[0])
        else:
            has_positional = True
    if conflicts or has_positional:
        labels = list(dict.fromkeys(conflicts))
        if has_positional:
            labels.append("<positional>")
        joined = ", ".join(labels)
        raise InvalidRequestError(
            f"--request-json cannot be combined with CLI arguments ({joined}); set those fields inside the JSON payload instead.",
            hint="Only --format may be combined with --request-json.",
        )


def _is_negative_number(token: str) -> bool:
    if not token.startswith("-") or len(token) < 2:
        return False
    try:
        float(token)
        return True
    except ValueError:
        return False


def _parse_overrides(tokens: Sequence[str]) -> tuple[ConfigOverride, ...]:
    overrides: list[ConfigOverride] = []
    idx = 0
    while idx < len(tokens):
        token = tokens[idx]
        if token == "--":
            idx += 1
            continue
        flag_name = token.split("=", 1)[0]
        if flag_name in _MULTINODE_FLAGS:
            raise InvalidRequestError(
                f"{flag_name} is a multi-node torchrun flag; whitehalo launch is single-node.",
                hint="For multi-node jobs, launch one torchrun per node directly.",
            )
        if not token.startswith("--"):
            raise InvalidRequestError(f"Unexpected positional override token: {token!r}")
        body = token[2:]
        if "=" in body:
            key, val_raw = body.split("=", 1)
            # Preserve exact CLI string verbatim (e.g. --run_name=007 stays "007", not 7).
            overrides.append(ConfigOverride(key=key, value=val_raw))
            idx += 1
            continue
        if idx + 1 < len(tokens) and (not tokens[idx + 1].startswith("-") or _is_negative_number(tokens[idx + 1])):
            overrides.append(ConfigOverride(key=body, value=tokens[idx + 1]))
            idx += 2
            continue
        overrides.append(ConfigOverride(key=body, value=True))
        idx += 1
    return tuple(overrides)


def _parse_config_source(raw: str) -> ConfigSource:
    candidate = Path(raw)
    if candidate.exists():
        return ConfigFile(path=candidate)
    if raw.startswith("examples/"):
        return BuiltinExample(relative_path=raw)
    return ConfigFile(path=candidate)


def _add_format_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--format",
        choices=[fmt.value for fmt in OutputFormat],
        default=OutputFormat.AUTO.value,
        help="Output format (auto switches to JSON when stdout is not a TTY).",
    )


def _add_request_json_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--request-json",
        default=None,
        help="Strict msgspec JSON request payload (inline JSON string or @path/to/file.json).",
    )


def _add_container_args(parser: argparse.ArgumentParser, *, default_gpus: str) -> None:
    parser.add_argument(
        "--engine",
        choices=[e.value for e in ContainerEngine],
        default=ContainerEngine.AUTO.value,
        help="Container engine: auto, docker, or podman (supports rootless Podman).",
    )
    parser.add_argument("--arch", choices=[a.value for a in GpuArch], default=GpuArch.AUTO.value)
    parser.add_argument("--image", default=None, help="Explicit image ref (overrides --arch/--version).")
    parser.add_argument("--version", default=None, help="Pinned Halo release version tag.")
    parser.add_argument("--moving", action="store_true", help="Use moving architecture tag instead of pinned release.")
    parser.add_argument("--gpus", default=default_gpus, help="GPU selection: 'all', 'cpu', or comma indices '0,1'.")
    parser.add_argument("--repo", default="auto", help="Repo mount: 'auto', 'image', or local checkout path.")
    parser.add_argument("--scratch", default="auto", help="Scratch volume: 'auto', 'none', or host directory.")
    parser.add_argument("--env-file", default="auto", help="Env file: 'auto', 'none', or file path.")
    parser.add_argument(
        "--aws",
        default="none",
        help="AWS credentials dir (read-only): 'none' (default), 'auto' (~/.aws), or directory path.",
    )
    parser.add_argument("--env", action="append", default=[], help="Extra env var KEY=VALUE (repeatable).")
    parser.add_argument("--mount", action="append", default=[], help="Extra mount HOST:CONTAINER[:ro] (repeatable).")
    parser.add_argument("--rdma", choices=[r.value for r in RdmaMode], default=RdmaMode.NONE.value)
    parser.add_argument("--device", action="append", default=[], help="Extra host device path (repeatable).")
    parser.add_argument("--no-network-host", action="store_true", help="Disable --network host.")
    parser.add_argument("--no-sys-ptrace", action="store_true", help="Disable --cap-add=SYS_PTRACE.")
    parser.add_argument("--shm-size", default="128g", help="Shared memory size for GPU runs (default: 128g).")
    parser.add_argument("--name", default=None, help="Container name (--name).")
    parser.add_argument("--docker-runtime", default=None, help="Explicit Docker runtime (e.g. 'nvidia').")


def _container_options_from_ns(ns: argparse.Namespace) -> ContainerOptions:
    return ContainerOptions(
        engine=ContainerEngine(str(ns.engine)),
        arch=GpuArch(str(ns.arch)),
        image=ImageRef.parse(str(ns.image)) if ns.image is not None else None,
        version=_parse_version_pin(ns.version, bool(ns.moving)),
        gpus=_parse_gpu_selection(str(ns.gpus)),
        repo=_parse_repo_mount(str(ns.repo)),
        scratch=_parse_scratch_policy(str(ns.scratch)),
        env_file=_parse_env_file_policy(str(ns.env_file)),
        aws=_parse_aws_policy(str(ns.aws)),
        env=_parse_env_entries(list(ns.env)),
        mounts=_parse_bind_mounts(list(ns.mount)),
        rdma=RdmaMode(str(ns.rdma)),
        devices=tuple(Path(str(dev)) for dev in ns.device),
        network_host=not bool(ns.no_network_host),
        sys_ptrace=not bool(ns.no_sys_ptrace),
        shm_size=str(ns.shm_size),
        name=str(ns.name) if ns.name is not None else None,
        docker_runtime=str(ns.docker_runtime) if ns.docker_runtime is not None else None,
    )


def _build_parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(
        prog="whitehalo",
        description="Lightweight, zero-torch launcher and agent-native CLI for Halo Docker runtimes.",
    )
    sub = root.add_subparsers(dest="command", required=True)

    p_setup = sub.add_parser("setup", help="Pull and optionally retag prebuilt Halo container image(s).")
    p_setup.add_argument("--engine", choices=[e.value for e in ContainerEngine], default=ContainerEngine.AUTO.value)
    p_setup.add_argument("--arch", choices=[a.value for a in GpuArch], default=GpuArch.AUTO.value)
    p_setup.add_argument("--version", default=None, help="Pinned Halo release tag (defaults to installed version).")
    p_setup.add_argument(
        "--moving", action="store_true", help="Pull moving tags (:blackwell/:hopper) instead of pinned."
    )
    p_setup.add_argument("--with-vllm", action="store_true", help="Also pull the vLLM rollout server image.")
    p_setup.add_argument(
        "--with-vllm-inkling2", action="store_true", help="Also pull the Inkling 2 vLLM server image."
    )
    p_setup.add_argument("--with-sglang", action="store_true", help="Also pull the SGLang rollout server image.")
    p_setup.add_argument("--no-retag", action="store_true", help="Do not retag pulled images to local halo:<tag>.")
    p_setup.add_argument("--force", action="store_true", help="Force pull even if already present locally.")
    p_setup.add_argument("--verify", action="store_true", help="Run a GPU CUDA smoke check inside the pulled image.")
    _add_request_json_arg(p_setup)
    _add_format_arg(p_setup)

    p_doctor = sub.add_parser(
        "doctor", help="Check engine, driver, GPU arch, toolkit, storage, image, and scratch disk."
    )
    p_doctor.add_argument("--engine", choices=[e.value for e in ContainerEngine], default=ContainerEngine.AUTO.value)
    p_doctor.add_argument("--arch", choices=[a.value for a in GpuArch], default=GpuArch.AUTO.value)
    p_doctor.add_argument("--image", default=None)
    p_doctor.add_argument("--version", default=None)
    p_doctor.add_argument("--moving", action="store_true")
    p_doctor.add_argument("--scratch", default="auto")
    p_doctor.add_argument("--env-file", default="auto")
    _add_request_json_arg(p_doctor)
    _add_format_arg(p_doctor)

    p_images = sub.add_parser("images", help="Show Halo catalog images and local (or remote) status.")
    p_images.add_argument("--engine", choices=[e.value for e in ContainerEngine], default=ContainerEngine.AUTO.value)
    p_images.add_argument("--arch", choices=[a.value for a in GpuArch], default=GpuArch.AUTO.value)
    p_images.add_argument("--version", default=None)
    p_images.add_argument("--moving", action="store_true")
    p_images.add_argument("--check-remote", action="store_true", help="Probe ECR Public manifests over HTTP/2+3.")
    _add_request_json_arg(p_images)
    _add_format_arg(p_images)

    p_jobs = sub.add_parser("jobs", help="List Halo containers on Docker or Podman.")
    p_jobs.add_argument("--engine", choices=[e.value for e in ContainerEngine], default=ContainerEngine.AUTO.value)
    p_jobs.add_argument("--all", dest="include_stopped", action="store_true", help="Include stopped containers.")
    _add_request_json_arg(p_jobs)
    _add_format_arg(p_jobs)

    p_probe = sub.add_parser("probe-server", help="Probe a vLLM or SGLang rollout server over HTTP/3+2.")
    p_probe.add_argument("endpoint", nargs="?", default=None, help="Server URL, e.g. http://127.0.0.1:8000")
    p_probe.add_argument("--timeout", type=float, default=5.0)
    _add_request_json_arg(p_probe)
    _add_format_arg(p_probe)

    p_launch = sub.add_parser("launch", help="Launch a Halo training method inside Docker or in-container.")
    p_launch.add_argument(
        "method", nargs="?", default=None, help="Training method (e.g. sft, grpo/online, or custom)."
    )
    p_launch.add_argument("config", nargs="?", default=None, help="YAML config path or built-in examples/... path.")
    p_launch.add_argument("-n", "--nproc", type=int, default=1)
    p_launch.add_argument("-a", "--accelerate", default=None)
    p_launch.add_argument("-p", "--port", type=int, default=None)
    p_launch.add_argument("--numa-binding", choices=[m.value for m in NumaAffinity], default=None)
    p_launch.add_argument("--halo-rollout-backend", choices=[b.value for b in RolloutBackend], default=None)
    p_launch.add_argument("-d", "--detach", action="store_true")
    p_launch.add_argument("--auto-pull", action="store_true")
    p_launch.add_argument("--dry-run", "--dry_run", dest="dry_run", action="store_true")
    p_launch.add_argument("--skip-preflight", action="store_true")
    _add_container_args(p_launch, default_gpus="all")
    _add_request_json_arg(p_launch)
    _add_format_arg(p_launch)

    p_run = sub.add_parser("run", help="Run a Halo non-training tool inside Docker or in-container.")
    p_run.add_argument("tool", nargs="?", default=None, help="Tool name (e.g. merge-ep-shards, prepare-dataset).")
    p_run.add_argument("--halo-rollout-backend", choices=[b.value for b in RolloutBackend], default=None)
    p_run.add_argument("-d", "--detach", action="store_true")
    p_run.add_argument("--auto-pull", action="store_true")
    p_run.add_argument("--dry-run", "--dry_run", dest="dry_run", action="store_true")
    p_run.add_argument("--skip-preflight", action="store_true")
    _add_container_args(p_run, default_gpus="cpu")
    _add_request_json_arg(p_run)
    _add_format_arg(p_run)

    p_shell = sub.add_parser("shell", help="Open an interactive shell inside the Halo container.")
    p_shell.add_argument("--auto-pull", action="store_true")
    p_shell.add_argument("--dry-run", "--dry_run", dest="dry_run", action="store_true")
    p_shell.add_argument("--skip-preflight", action="store_true")
    _add_container_args(p_shell, default_gpus="all")
    _add_request_json_arg(p_shell)
    _add_format_arg(p_shell)

    p_schema = sub.add_parser("schema", help="Emit JSON Schema for whitehalo structs via msgspec.")
    p_schema.add_argument(
        "target",
        nargs="?",
        choices=[t.value for t in SchemaTarget],
        default=SchemaTarget.ALL.value,
    )

    p_version = sub.add_parser("version", help="Print whitehalo version and pinned image catalog.")
    _add_format_arg(p_version)
    return root


def _render_text(data: object) -> str:
    if isinstance(data, VersionInfo):
        return (
            f"whitehalo {data.package_version} (Halo {data.halo_version})\n"
            f"registry: {data.registry}/{data.repository}\n"
            f"vllm: {data.vllm_version} | vllm-inkling2: {data.vllm_inkling2_version} | sglang: {data.sglang_version}\n"
            f"dependency quarantine: {data.quarantine_days} days"
        )
    if isinstance(data, PreflightReport):
        lines = [f"mode: {data.mode.value} | ready: {'yes' if data.ok else 'no'}"]
        for check in data.checks:
            lines.append(f"  [{check.status.value.upper():4s}] {check.name}: {check.summary}")
            if check.hint:
                lines.append(f"         hint: {check.hint}")
        return "\n".join(lines)
    if isinstance(data, SetupResult):
        if data.already_in_container:
            return "Already running inside a Halo container; no Docker pull needed."
        lines = [f"setup complete (arch: {data.resolved_arch.value if data.resolved_arch else 'n/a'})"]
        for item in data.images:
            action = "pulled" if item.pulled else "cached"
            alias = f" -> {item.local_alias.full_name}" if item.local_alias is not None else ""
            lines.append(f"  [{action}] {item.remote.full_name}{alias}")
        return "\n".join(lines)
    if isinstance(data, ImageCatalogReport):
        lines = [
            f"Halo {data.halo_version} images (arch: {data.resolved_arch.value if data.resolved_arch else 'unresolved'})"
        ]
        for entry in data.entries:
            local = "present" if entry.present_locally else "missing"
            remote_part = ""
            if entry.remote_reachable is not None:
                remote_part = f" | remote: {'ok' if entry.remote_reachable else 'unreachable'}"
            lines.append(
                f"  {entry.role.value:14s} [{local:7s}] {entry.remote.full_name} ({entry.local_alias.full_name}){remote_part}"
            )
        return "\n".join(lines)
    if isinstance(data, JobListReport):
        if not data.jobs:
            return "No Halo containers found."
        lines: list[str] = []
        for job in data.jobs:
            cid = job.container_id.value if job.container_id else "-"
            lines.append(f"  {cid}  {job.status.value:10s}  {job.name or '-':20s}  {job.image or '-'}")
        return "\n".join(lines)
    if isinstance(data, RolloutServerProbe):
        status = "healthy" if data.healthy else "unhealthy"
        models = ", ".join(data.models) if data.models else "none"
        return f"{data.endpoint.value}: {status} ({data.http_version}, {data.latency_ms:.1f} ms, models: {models})"
    if isinstance(data, RunResult):
        if data.dry_run:
            return " ".join(shlex.quote(tok) for tok in data.plan.argv)
        return f"exited with code {data.returncode}"
    if isinstance(data, JobSnapshot):
        ident = data.container_id.value if data.container_id else f"pid={data.pid}"
        return f"detached job started ({data.mode.value}): {ident} [{data.status.value}]"
    return encode_json(data, indent=2).decode("utf-8")


def _emit_plan_warnings_text(warnings: Sequence[str], fmt: OutputFormat) -> None:
    if fmt is not OutputFormat.TEXT:
        return
    for msg in warnings:
        _write_stderr_text(f"warning: {msg}")


def _emit_success(command: str, data: object, fmt: OutputFormat) -> None:
    if fmt is OutputFormat.JSON:
        response: CliResponse[object] = CliResponse(ok=True, command=command, version=HALO_VERSION, data=data)
        _write_stdout_bytes(encode_json(response, indent=2))
    else:
        if isinstance(data, RunResult):
            _emit_plan_warnings_text(data.plan.warnings, fmt)
        _write_stdout_text(_render_text(data))


def _emit_error(command: str, detail: ErrorDetail, fmt: OutputFormat) -> int:
    if fmt is OutputFormat.JSON:
        response: CliResponse[None] = CliResponse(ok=False, command=command, version=HALO_VERSION, error=detail)
        _write_stdout_bytes(encode_json(response, indent=2))
    else:
        _write_stderr_text(f"error [{detail.code.value}]: {detail.message}")
        if detail.hint:
            _write_stderr_text(f"hint: {detail.hint}")
    return int(detail.exit_code)


def run_cli(argv: Sequence[str] | None = None, *, client: HaloClient | None = None) -> int:
    """Execute the ``whitehalo`` CLI and return a deterministic integer exit code."""
    parser = _build_parser()
    raw_args = list(sys.argv[1:] if argv is None else argv)

    passthrough: list[str] = []
    if "--" in raw_args:
        split_at = raw_args.index("--")
        known_part = raw_args[:split_at]
        passthrough = raw_args[split_at + 1 :]
    else:
        known_part = raw_args

    try:
        ns, extra_unknown = parser.parse_known_args(known_part)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else int(ExitCode.USAGE)

    command = str(ns.command)
    fmt = _resolve_output_format(OutputFormat(str(getattr(ns, "format", OutputFormat.AUTO.value))))

    combined_extra = [*extra_unknown, *passthrough]
    if combined_extra and command not in ("launch", "run", "shell"):
        detail = ErrorDetail(
            code=ErrorCode.INVALID_REQUEST,
            exit_code=ExitCode.USAGE,
            message=f"Unrecognized arguments for `{command}`: {' '.join(combined_extra)}",
        )
        return _emit_error(command, detail, fmt)

    if command == "schema":
        _write_stdout_bytes(export_schemas(SchemaTarget(str(ns.target))))
        return int(ExitCode.OK)

    if command == "version":
        _emit_success(command, version_info(), fmt)
        return int(ExitCode.OK)

    owns_client = client is None
    active_client: HaloClient | None = client
    try:
        if getattr(ns, "request_json", None) is not None:
            _validate_request_json_exclusivity(known_part, combined_extra)
        if active_client is None:
            active_client = HaloClient()

        if command == "setup":
            if ns.request_json is not None:
                req = _load_request_json(str(ns.request_json), SetupRequest)
            else:
                roles = [ImageRole.TRAINER]
                if ns.with_vllm:
                    roles.append(ImageRole.VLLM)
                if ns.with_vllm_inkling2:
                    roles.append(ImageRole.VLLM_INKLING2)
                if ns.with_sglang:
                    roles.append(ImageRole.SGLANG)
                req = SetupRequest(
                    engine=ContainerEngine(str(ns.engine)),
                    arch=GpuArch(str(ns.arch)),
                    version=_parse_version_pin(ns.version, bool(ns.moving)),
                    roles=tuple(roles),
                    retag=not bool(ns.no_retag),
                    force_pull=bool(ns.force),
                    verify_gpu=bool(ns.verify),
                )
            _emit_success(command, active_client.setup(req), fmt)
            return int(ExitCode.OK)

        if command == "doctor":
            if ns.request_json is not None:
                req_doc = _load_request_json(str(ns.request_json), DoctorRequest)
            else:
                req_doc = DoctorRequest(
                    engine=ContainerEngine(str(ns.engine)),
                    arch=GpuArch(str(ns.arch)),
                    version=_parse_version_pin(ns.version, bool(ns.moving)),
                    image=ImageRef.parse(str(ns.image)) if ns.image is not None else None,
                    scratch=_parse_scratch_policy(str(ns.scratch)),
                    env_file=_parse_env_file_policy(str(ns.env_file)),
                )
            report = active_client.doctor(req_doc)
            _emit_success(command, report, fmt)
            if report.ok:
                return int(ExitCode.OK)
            failed = report.failed_checks
            return (
                int(failed[0].exit_code)
                if failed and failed[0].exit_code is not None
                else int(ExitCode.RUNTIME_FAILED)
            )

        if command == "images":
            if ns.request_json is not None:
                req_img = _load_request_json(str(ns.request_json), ImagesRequest)
            else:
                req_img = ImagesRequest(
                    engine=ContainerEngine(str(ns.engine)),
                    arch=GpuArch(str(ns.arch)),
                    version=_parse_version_pin(ns.version, bool(ns.moving)),
                    check_remote=bool(ns.check_remote),
                )
            _emit_success(command, active_client.images(req_img), fmt)
            return int(ExitCode.OK)

        if command == "jobs":
            req_jobs = (
                _load_request_json(str(ns.request_json), JobsRequest)
                if ns.request_json is not None
                else JobsRequest(
                    engine=ContainerEngine(str(ns.engine)),
                    include_stopped=bool(ns.include_stopped),
                )
            )
            _emit_success(command, active_client.jobs(req_jobs), fmt)
            return int(ExitCode.OK)

        if command == "probe-server":
            if ns.request_json is not None:
                req_probe = _load_request_json(str(ns.request_json), ProbeServerRequest)
            else:
                if ns.endpoint is None:
                    raise InvalidRequestError("probe-server requires an ENDPOINT URL (or --request-json).")
                req_probe = ProbeServerRequest(
                    endpoint=EndpointUrl(value=str(ns.endpoint)),
                    timeout_seconds=float(ns.timeout),
                )
            probe_result = active_client.probe_server(req_probe)
            _emit_success(command, probe_result, fmt)
            return int(ExitCode.OK if probe_result.healthy else ExitCode.SERVER_UNREACHABLE)

        if command == "launch":
            if ns.request_json is not None:
                req_launch = _load_request_json(str(ns.request_json), LaunchRequest)
            else:
                if ns.method is None or ns.config is None:
                    raise InvalidRequestError("launch requires METHOD and CONFIG (or --request-json).")
                req_launch = LaunchRequest(
                    method=parse_method_spec(str(ns.method)),
                    config=_parse_config_source(str(ns.config)),
                    nproc=int(ns.nproc),
                    overrides=_parse_overrides(combined_extra),
                    accelerate_config=Path(str(ns.accelerate)) if ns.accelerate is not None else None,
                    port=PortNumber(value=int(ns.port)) if ns.port is not None else None,
                    numa_binding=NumaAffinity(str(ns.numa_binding)) if ns.numa_binding is not None else None,
                    rollout_backend=(
                        RolloutBackend(str(ns.halo_rollout_backend)) if ns.halo_rollout_backend is not None else None
                    ),
                    container=_container_options_from_ns(ns),
                    detach=bool(ns.detach),
                    auto_pull=bool(ns.auto_pull),
                    dry_run=bool(ns.dry_run),
                    skip_preflight=bool(ns.skip_preflight),
                )
            outcome = active_client.launch(req_launch, stream_to_stderr=fmt is OutputFormat.JSON)
            if isinstance(outcome, JobHandle):
                _emit_plan_warnings_text(outcome.plan.warnings, fmt)
                _emit_success(command, outcome.snapshot(), fmt)
                return int(ExitCode.OK)
            _emit_success(command, outcome, fmt)
            return outcome.returncode

        if command == "run":
            if ns.request_json is not None:
                req_run = _load_request_json(str(ns.request_json), RunRequest)
            else:
                if ns.tool is None:
                    raise InvalidRequestError("run requires a TOOL name (or --request-json).")
                req_run = RunRequest(
                    tool=ToolName(value=str(ns.tool)),
                    args=tuple(combined_extra),
                    rollout_backend=(
                        RolloutBackend(str(ns.halo_rollout_backend)) if ns.halo_rollout_backend is not None else None
                    ),
                    container=_container_options_from_ns(ns),
                    detach=bool(ns.detach),
                    auto_pull=bool(ns.auto_pull),
                    dry_run=bool(ns.dry_run),
                    skip_preflight=bool(ns.skip_preflight),
                )
            outcome_run = active_client.run(req_run, stream_to_stderr=fmt is OutputFormat.JSON)
            if isinstance(outcome_run, JobHandle):
                _emit_plan_warnings_text(outcome_run.plan.warnings, fmt)
                _emit_success(command, outcome_run.snapshot(), fmt)
                return int(ExitCode.OK)
            _emit_success(command, outcome_run, fmt)
            return outcome_run.returncode

        if command == "shell":
            if ns.request_json is not None:
                req_shell = _load_request_json(str(ns.request_json), ShellRequest)
            else:
                shell_cmd = tuple(combined_extra) if combined_extra else ("bash",)
                req_shell = ShellRequest(
                    container=_container_options_from_ns(ns),
                    command=shell_cmd,
                    auto_pull=bool(ns.auto_pull),
                    dry_run=bool(ns.dry_run),
                    skip_preflight=bool(ns.skip_preflight),
                )
            outcome_shell = active_client.shell(
                req_shell,
                interactive_tty=sys.stdin.isatty() and sys.stdout.isatty() and fmt is not OutputFormat.JSON,
                stream_to_stderr=fmt is OutputFormat.JSON,
            )
            if isinstance(outcome_shell, JobHandle):
                _emit_plan_warnings_text(outcome_shell.plan.warnings, fmt)
                _emit_success(command, outcome_shell.snapshot(), fmt)
                return int(ExitCode.OK)
            if req_shell.dry_run or fmt is OutputFormat.JSON:
                _emit_success(command, outcome_shell, fmt)
            else:
                _emit_plan_warnings_text(outcome_shell.plan.warnings, fmt)
            return outcome_shell.returncode

        raise InvalidRequestError(f"Unknown command: {command}")
    except KeyboardInterrupt:
        detail = ErrorDetail(
            code=ErrorCode.COMMAND_FAILED,
            exit_code=ExitCode.INTERRUPTED,
            message="Interrupted by user.",
        )
        return _emit_error(command, detail, fmt)
    except WhitehaloError as exc:
        return _emit_error(command, exc.detail, fmt)
    except ValueError as exc:
        detail = ErrorDetail(
            code=ErrorCode.INVALID_REQUEST,
            exit_code=ExitCode.USAGE,
            message=str(exc),
        )
        return _emit_error(command, detail, fmt)
    finally:
        if owns_client and active_client is not None:
            active_client.close()


def main() -> None:
    """Console script entrypoint registered as ``whitehalo``."""
    raise SystemExit(run_cli())
