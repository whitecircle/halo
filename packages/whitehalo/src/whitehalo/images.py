"""Halo OCI image coordinate resolution, ECR Public manifest probes, and Docker/Podman pull/retag."""

from __future__ import annotations

import shutil
import subprocess
import sys

import msgspec

from whitehalo._catalog import DEFAULT_CATALOG, ReleaseCatalog
from whitehalo.docker_api import DockerEngineClient
from whitehalo.errors import DockerNotInstalledError, ImagePullError, ServerUnreachableError
from whitehalo.transport import REDIRECT_LIMIT, HeaderEntry, ModernHttpTransport
from whitehalo.types import (
    ImageRef,
    ImageRole,
    MovingTag,
    PinnedRelease,
    PulledImage,
    ResolvedContainerEngine,
    ResolvedGpuArch,
    VersionPin,
)

_OCI_MANIFEST_ACCEPT = (
    "application/vnd.oci.image.index.v1+json, "
    "application/vnd.docker.distribution.manifest.list.v2+json, "
    "application/vnd.oci.image.manifest.v1+json, "
    "application/vnd.docker.distribution.manifest.v2+json"
)


class _WireEcrToken(msgspec.Struct, frozen=True, kw_only=True):
    token: str = ""


class ImagePair(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """Paired ECR Public remote image ref, optional local pinned tag, and canonical moving local alias."""

    remote: ImageRef
    local_alias: ImageRef
    local_pinned: ImageRef | None = None


class RemoteImageProbe(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """Result of an anonymous OCI registry manifest ``HEAD`` check."""

    reachable: bool
    digest: str | None = None


def resolve_image_pair(
    role: ImageRole,
    *,
    arch: ResolvedGpuArch | None,
    version: VersionPin,
    catalog: ReleaseCatalog = DEFAULT_CATALOG,
    registry: str | None = None,
    repository: str | None = None,
) -> ImagePair:
    """Resolve the ECR Public remote tag, local pinned tag, and local moving alias for one :class:`ImageRole`."""
    reg = catalog.registry if registry is None else registry
    repo = catalog.repository if repository is None else repository

    match role:
        case ImageRole.TRAINER:
            if arch is None:
                raise ValueError("ResolvedGpuArch is required to resolve the trainer image")
            base_tag = arch.value
        case ImageRole.VLLM:
            base_tag = f"vllm-{catalog.vllm_version}"
        case ImageRole.VLLM_INKLING2:
            base_tag = f"vllm-{catalog.vllm_inkling2_version}"
        case ImageRole.SGLANG:
            base_tag = f"sglang-{catalog.sglang_version}"

    local_pinned: ImageRef | None = None
    if isinstance(version, PinnedRelease):
        remote_tag = f"{base_tag}-{version.version}"
        local_pinned = ImageRef(registry="", repository=catalog.local_repository, tag=remote_tag, role=role)
    else:
        assert isinstance(version, MovingTag)
        remote_tag = base_tag

    remote = ImageRef(registry=reg, repository=repo, tag=remote_tag, role=role)
    local_alias = ImageRef(registry="", repository=catalog.local_repository, tag=base_tag, role=role)
    return ImagePair(remote=remote, local_alias=local_alias, local_pinned=local_pinned)


def probe_remote_oci_digest(ref: ImageRef, *, http: ModernHttpTransport) -> RemoteImageProbe:
    """Check whether ``ref`` exists on Amazon ECR Public without pulling layers; the token never leaves its host."""
    if ref.registry != "public.ecr.aws":
        return RemoteImageProbe(reachable=False, digest=None)
    try:
        token_resp = http.request(
            "GET", "https://public.ecr.aws/token/", timeout_seconds=5.0, max_redirects=REDIRECT_LIMIT
        )
        if token_resp.status_code != 200:
            return RemoteImageProbe(reachable=False, digest=None)
        token = msgspec.json.decode(token_resp.body, type=_WireEcrToken).token
        if not token:
            return RemoteImageProbe(reachable=False, digest=None)
        manifest_url = f"https://public.ecr.aws/v2/{ref.repository}/manifests/{ref.tag}"
        head_resp = http.request(
            "HEAD",
            manifest_url,
            headers=(
                HeaderEntry(name="Authorization", value=f"Bearer {token}"),
                HeaderEntry(name="Accept", value=_OCI_MANIFEST_ACCEPT),
            ),
            timeout_seconds=5.0,
            max_redirects=REDIRECT_LIMIT,
        )
    except (ServerUnreachableError, msgspec.DecodeError):
        return RemoteImageProbe(reachable=False, digest=None)
    if head_resp.status_code != 200:
        return RemoteImageProbe(reachable=False, digest=None)
    return RemoteImageProbe(reachable=True, digest=head_resp.header("docker-content-digest"))


def require_engine_cli(engine: ResolvedContainerEngine = ResolvedContainerEngine.DOCKER) -> str:
    """Return the path to ``docker`` or ``podman`` or raise :class:`DockerNotInstalledError`."""
    binary = engine.value
    found = shutil.which(binary)
    if found is None:
        raise DockerNotInstalledError(f"Container engine CLI `{binary}` not found on PATH.")
    return found


def pull_explicit_image(ref: ImageRef, *, docker_client: DockerEngineClient) -> None:
    """Pull an explicit :class:`ImageRef` using the same daemon endpoint as ``docker_client``."""
    engine_bin = require_engine_cli(docker_client.engine_kind)
    completed = subprocess.run(
        [engine_bin, "pull", ref.full_name],
        stdout=sys.stderr,
        stderr=sys.stderr,
        env=docker_client.cli_env(),
        check=False,
    )
    if completed.returncode != 0:
        raise ImagePullError(
            f"`{docker_client.engine_kind.value} pull {ref.full_name}` exited with status {completed.returncode}"
        )


def pull_and_retag_image(
    pair: ImagePair,
    *,
    docker_client: DockerEngineClient,
    retag: bool,
    force_pull: bool,
) -> PulledImage:
    """Pull ``pair.remote`` if missing (or forced) and optionally tag local aliases on the selected daemon."""
    engine_bin = require_engine_cli(docker_client.engine_kind)
    cli_env = docker_client.cli_env()
    existing_remote = docker_client.inspect_image(pair.remote)
    already_present = existing_remote is not None
    pulled = False

    if force_pull or not already_present:
        completed = subprocess.run(
            [engine_bin, "pull", pair.remote.full_name],
            stdout=sys.stderr,
            stderr=sys.stderr,
            env=cli_env,
            check=False,
        )
        if completed.returncode != 0:
            raise ImagePullError(
                f"`{docker_client.engine_kind.value} pull {pair.remote.full_name}` exited with status {completed.returncode}"
            )
        pulled = True

    retagged = False
    if retag:
        targets = [pair.local_alias]
        if pair.local_pinned is not None:
            targets.append(pair.local_pinned)
        for target in targets:
            completed = subprocess.run(
                [engine_bin, "tag", pair.remote.full_name, target.full_name],
                stdout=sys.stderr,
                stderr=sys.stderr,
                env=cli_env,
                check=False,
            )
            if completed.returncode != 0:
                raise ImagePullError(
                    f"`{docker_client.engine_kind.value} tag {pair.remote.full_name} {target.full_name}` "
                    f"exited with status {completed.returncode}"
                )
        retagged = True

    return PulledImage(
        remote=pair.remote,
        local_alias=pair.local_alias if retag else None,
        pulled=pulled,
        retagged=retagged,
        already_present=already_present,
    )


def verify_container_gpu(
    image: ImageRef,
    *,
    docker_client: DockerEngineClient | None = None,
    engine: ResolvedContainerEngine = ResolvedContainerEngine.DOCKER,
    docker_runtime: str | None = None,
) -> bool:
    """Run a quick GPU smoke probe inside ``image`` to confirm CUDA visibility."""
    resolved_engine = docker_client.engine_kind if docker_client is not None else engine
    engine_bin = require_engine_cli(resolved_engine)
    cli_env = docker_client.cli_env() if docker_client is not None else None
    argv = [engine_bin, "run", "--rm"]
    if resolved_engine is ResolvedContainerEngine.PODMAN:
        argv.extend(["--device", "nvidia.com/gpu=all", "--security-opt=label=disable"])
    else:
        if docker_runtime:
            argv.extend(["--runtime", docker_runtime])
        argv.extend(["--gpus", "all"])
    argv.extend(
        [
            image.full_name,
            "python",
            "-c",
            "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'",
        ]
    )
    completed = subprocess.run(argv, stdout=sys.stderr, stderr=sys.stderr, env=cli_env, check=False)
    return completed.returncode == 0
