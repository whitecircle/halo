"""Config source resolution and ``msgspec.yaml`` staging for :class:`InlineConfig`."""

from __future__ import annotations

import hashlib
from pathlib import Path

import msgspec

from whitehalo.codec import encode_inline_config_yaml
from whitehalo.errors import InvalidConfigError
from whitehalo.types import (
    BindMount,
    BuiltinExample,
    ConfigFile,
    ConfigSource,
    ExecutionMode,
    InlineConfig,
    ScratchVolume,
)


class ResolvedConfig(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """Resolved config argument and any extra host bind mounts needed by the container."""

    cli_arg: str
    staged_path: Path | None
    extra_mounts: tuple[BindMount, ...]
    warnings: tuple[str, ...]


def _stage_directory(cwd: Path, scratch: ScratchVolume | None) -> Path:
    if scratch is not None:
        return scratch.mount_point / "tmp" / "whitehalo-configs"
    return cwd / ".whitehalo" / "configs"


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
            staged_path=None,
            extra_mounts=(),
            warnings=(),
        )

    if isinstance(source, ConfigFile):
        candidate = source.path.expanduser()
        if candidate.is_absolute():
            resolved = candidate.resolve()
        elif (cwd / candidate).exists():
            resolved = (cwd / candidate).resolve()
        elif repo_root is not None and (repo_root / candidate).exists():
            resolved = (repo_root / candidate).resolve()
        else:
            raise InvalidConfigError(
                f"Training config file not found: {source.path}",
                hint="Pass an existing local YAML path, or use BuiltinExample('examples/...') for an image example.",
            )

        if mode is ExecutionMode.CONTAINER:
            return ResolvedConfig(cli_arg=str(resolved), staged_path=None, extra_mounts=(), warnings=())

        if repo_root is not None and resolved.is_relative_to(repo_root):
            rel = resolved.relative_to(repo_root)
            return ResolvedConfig(cli_arg=rel.as_posix(), staged_path=None, extra_mounts=(), warnings=())

        mount = BindMount(host_path=resolved.parent, container_path=resolved.parent, read_only=False)
        return ResolvedConfig(
            cli_arg=resolved.as_posix(),
            staged_path=None,
            extra_mounts=(mount,),
            warnings=(),
        )

    assert isinstance(source, InlineConfig)
    output_dir = source.output_dir.expanduser()
    resolved_output = output_dir.resolve() if output_dir.is_absolute() else (cwd / output_dir).resolve()
    yaml_bytes = encode_inline_config_yaml(source, resolved_output_dir=resolved_output)
    digest = hashlib.sha256(yaml_bytes).hexdigest()[:12]
    stage_dir = _stage_directory(cwd, scratch)
    staged_file = stage_dir / f"run-{digest}.yaml"

    if write_staged_file:
        stage_dir.mkdir(parents=True, exist_ok=True)
        resolved_output.mkdir(parents=True, exist_ok=True)
        staged_file.write_bytes(yaml_bytes)

    mounts: list[BindMount] = []
    if mode is not ExecutionMode.CONTAINER:
        if scratch is None or not stage_dir.is_relative_to(scratch.mount_point):
            mounts.append(BindMount(host_path=stage_dir, container_path=stage_dir, read_only=False))
        if scratch is None or not resolved_output.is_relative_to(scratch.mount_point):
            mounts.append(BindMount(host_path=resolved_output, container_path=resolved_output, read_only=False))

    return ResolvedConfig(
        cli_arg=staged_file.as_posix(),
        staged_path=staged_file,
        extra_mounts=tuple(mounts),
        warnings=(),
    )
