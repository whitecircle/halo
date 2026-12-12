"""Pinned release and container image catalog for ``whitehalo``."""

import msgspec

HALO_VERSION = "1.3.1"
HF_REGISTRY = "cr.hf.co"
ECR_PUBLIC_REGISTRY = "public.ecr.aws"
ECR_PUBLIC_REPOSITORY = "whitecircle/halo"
LOCAL_IMAGE_REPOSITORY = "halo"

VLLM_VERSION = "0.32.0"
VLLM_INKLING2_VERSION = "0.34.0rc1.dev1133"
SGLANG_VERSION = "0.5.22"

QUARANTINE_DAYS = 60

# Host readiness floors documented in Halo's Dockerfile and agent-docs/infrastructure/docker.md.
MIN_NVIDIA_DRIVER_MAJOR = 580
MIN_CONTAINER_STORAGE_BYTES = 55_000_000_000
MAX_TMPDIR_PATH_LENGTH = 64


class ReleaseCatalog(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """Immutable release and image-tag coordinates shipped with this package build."""

    halo_version: str = HALO_VERSION
    registry: str = HF_REGISTRY
    repository: str = ECR_PUBLIC_REPOSITORY
    local_repository: str = LOCAL_IMAGE_REPOSITORY
    vllm_version: str = VLLM_VERSION
    vllm_inkling2_version: str = VLLM_INKLING2_VERSION
    sglang_version: str = SGLANG_VERSION


DEFAULT_CATALOG = ReleaseCatalog()
