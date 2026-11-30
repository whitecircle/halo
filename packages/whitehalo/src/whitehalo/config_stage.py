"""Config source resolution and atomic ``msgspec.yaml`` staging for :class:`InlineConfig`."""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path

import msgspec

from whitehalo.codec import encode_inline_config_yaml
from whitehalo.errors import InvalidConfigError, InvalidRequestError
from whitehalo.types import (
    BindMount,
    BuiltinExample,
    ConfigFile,
    ConfigSource,
    ExecutionMode,
    InlineConfig,
    ScratchVolume,
)

_FORBIDDEN_EXACT_MOUNT_DIRS = frozenset(
    {
        Path("/"),
        Path("/bin"),
        Path("/boot"),
        Path("/dev"),
        Path("/etc"),
        Path("/home"),
        Path("/lib"),
        Path("/lib64"),
        Path("/opt"),
        Path("/proc"),
        Path("/root"),
        Path("/run"),
        Path("/sbin"),
        Path("/srv"),
        Path("/sys"),
        Path("/tmp"),
        Path("/usr"),
        Path("/var"),
    }
)
_FORBIDDEN_SUBTREE_MOUNT_DIRS = (
    Path("/bin"),
    Path("/boot"),
    Path("/dev"),
    Path("/etc"),
    Path("/lib"),
    Path("/lib64"),
    Path("/proc"),
    Path("/sbin"),
    Path("/sys"),
    Path("/usr"),
)


def validate_output_dir_mount(resolved: Path) -> None:
    """Reject dangerous system directories before auto-mounting ``output_dir`` into a container."""
    if resolved == resolved.parent or resolved in _FORBIDDEN_EXACT_MOUNT_DIRS:
        raise InvalidRequestError(
            f"Refusing to bind-mount system or root directory as output_dir: {resolved}",
            hint="Choose a dedicated subdirectory for output_dir (e.g. ./checkpoints/my-run).",
        )
    for forbidden in _FORBIDDEN_SUBTREE_MOUNT_DIRS:
        if resolved.is_relative_to(forbidden):
            raise InvalidRequestError(
                f"Refusing to bind-mount system path as output_dir: {resolved}",
                hint="Choose a dedicated writable data or scratch subdirectory for output_dir.",
            )


class ResolvedConfig(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """Resolved config argument and any extra host bind mounts needed by the container."""

    cli_arg: str
    host_file_path: Path | None
    staged_path: Path | None
    extra_mounts: tuple[BindMount, ...]
    warnings: tuple[str, ...]
    sibling_paths: tuple[Path, ...] = ()


def _stage_directory(cwd: Path, scratch: ScratchVolume | None) -> Path:
    if scratch is not None:
        return scratch.mount_point / "tmp" / "whitehalo-configs"
    return cwd / ".whitehalo" / "configs"


def _atomic_write_bytes(target: Path, payload: bytes) -> None:
    """Write ``payload`` to ``target`` via temp-file + ``os.replace`` so concurrent readers never see a partial file."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


class _ConfigOutputDirDoc(msgspec.Struct, frozen=True):
    """Minimal schema for reading top-level ``output_dir`` from a local YAML config."""

    output_dir: str | None = None


def read_config_output_dir(path: Path) -> Path | None:
    """Extract top-level ``output_dir`` from a local YAML config file if present and a string."""
    if not path.is_file():
        return None
    try:
        parsed = msgspec.yaml.decode(path.read_bytes(), type=_ConfigOutputDirDoc)
    except (OSError, msgspec.DecodeError, msgspec.ValidationError):
        return None
    if parsed.output_dir is not None and parsed.output_dir.strip():
        return Path(parsed.output_dir.strip())
    return None


# The shape the sibling walk relies on; msgspec decodes no recursive alias, so the walk decodes untyped.
type _YamlNode = str | int | float | bool | None | list[_YamlNode] | dict[str, _YamlNode]


def read_config_sibling_paths(path: Path) -> tuple[Path, ...]:
    """Return the existing files and directories under ``path``'s directory that its YAML string values name."""
    try:
        pending: list[_YamlNode] = [msgspec.yaml.decode(path.read_bytes())]
    except (OSError, msgspec.DecodeError):
        return ()
    found: set[Path] = set()
    while pending:
        node = pending.pop()
        if isinstance(node, dict):
            pending.extend(node.values())
        elif isinstance(node, list):
            pending.extend(node)
        elif isinstance(node, str) and node.strip():
            try:
                candidate = (path.parent / Path(node).expanduser()).resolve()
                if (
                    candidate not in (path, path.parent)
                    and candidate.is_relative_to(path.parent)
                    and candidate.exists()
                ):
                    found.add(candidate)
            except (OSError, RuntimeError, ValueError):
                continue
    return tuple(sorted(found))


def resolve_config_source(
    source: ConfigSource,
    *,
    mode: ExecutionMode,
    cwd: Path,
    repo_root: Path | None,
    scratch: ScratchVolume | None,
    write_staged_file: bool,
) -> ResolvedConfig:
    """Resolve a :type:`ConfigSource` to a Halo CLI path plus any required container mounts."""
    if isinstance(source, BuiltinExample):
        return ResolvedConfig(
            cli_arg=source.relative_path,
            host_file_path=None,
            staged_path=None,
            extra_mounts=(),
            warnings=(),
        )

    if isinstance(source, ConfigFile):
        candidate = source.path.expanduser()
        if candidate.is_absolute():
            resolved = candidate.resolve()
            if not resolved.is_file():
                raise InvalidConfigError(
                    f"Training config file not found: {resolved}",
                    hint="Verify the config file path exists and is readable.",
                )
        elif (cwd / candidate).is_file():
            resolved = (cwd / candidate).resolve()
        elif repo_root is not None and (repo_root / candidate).is_file():
            resolved = (repo_root / candidate).resolve()
        else:
            raise InvalidConfigError(
                f"Training config file not found: {source.path}",
                hint="Pass an existing local YAML path, or use BuiltinExample('examples/...') for an image example.",
            )

        if mode is ExecutionMode.CONTAINER:
            return ResolvedConfig(
                cli_arg=str(resolved),
                host_file_path=resolved,
                staged_path=None,
                extra_mounts=(),
                warnings=(),
            )

        if repo_root is not None and resolved.is_relative_to(repo_root):
            rel = resolved.relative_to(repo_root)
            return ResolvedConfig(
                cli_arg=rel.as_posix(),
                host_file_path=resolved,
                staged_path=None,
                extra_mounts=(),
                warnings=(),
            )

        # Mount only the single config file read-only so sibling host files are never exposed read-write.
        mount = BindMount(host_path=resolved, container_path=resolved, read_only=True)
        return ResolvedConfig(
            cli_arg=resolved.as_posix(),
            host_file_path=resolved,
            staged_path=None,
            extra_mounts=(mount,),
            warnings=(),
            sibling_paths=read_config_sibling_paths(resolved),
        )

    assert isinstance(source, InlineConfig)
    output_dir = source.output_dir.expanduser()
    resolved_output = output_dir.resolve() if output_dir.is_absolute() else (cwd / output_dir).resolve()
    if mode is not ExecutionMode.CONTAINER:
        validate_output_dir_mount(resolved_output)
    yaml_bytes = encode_inline_config_yaml(source, resolved_output_dir=resolved_output)
    digest = hashlib.sha256(yaml_bytes).hexdigest()[:12]
    stage_dir = _stage_directory(cwd, scratch)
    staged_file = stage_dir / f"run-{digest}.yaml"

    if write_staged_file:
        resolved_output.mkdir(parents=True, exist_ok=True)
        _atomic_write_bytes(staged_file, yaml_bytes)

    mounts: list[BindMount] = []
    if mode is not ExecutionMode.CONTAINER:
        if scratch is None or not stage_dir.is_relative_to(scratch.mount_point):
            mounts.append(BindMount(host_path=staged_file, container_path=staged_file, read_only=True))
        if scratch is None or not resolved_output.is_relative_to(scratch.mount_point):
            mounts.append(BindMount(host_path=resolved_output, container_path=resolved_output, read_only=False))

    return ResolvedConfig(
        cli_arg=staged_file.as_posix(),
        host_file_path=staged_file,
        staged_path=staged_file,
        extra_mounts=tuple(mounts),
        warnings=(),
    )
