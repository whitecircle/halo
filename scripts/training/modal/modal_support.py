"""Shared Modal image builders for the weight-delta and eval jobs."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import modal

HALO_ECR_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
NATIVE_VOLUME_NAME = "halo-native-runs"
EXPORT_ROOT = Path("/mnt/halo/export")
SHARED_EXPORT = EXPORT_ROOT / "cw-stb-shared-clean"
MERGED_EXPORT = EXPORT_ROOT / "cw-stb-shared-clean-merged"
RESIDUAL_SEED_RANK = 8

_WSP_PIP = (
    "torch",
    "transformers>=4.51.0",
    "peft",
    "accelerate",
    "safetensors",
    "huggingface_hub",
)
_WSP_CLONE = "git clone --depth 1 https://github.com/FiveTechSoft/weights.git /opt/wsp-weights"

_HALO_BASE_ENV = {
    "HALO_IN_CONTAINER": "1",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "HF_HOME": "/mnt/halo/hf",
    "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
    "TMPDIR": "/mnt/halo/tmp",
    "HALO_DATA_ROOT": "/mnt/halo",
    "HALO_SFT_SCRIPT": "/workspace/scripts/training/sft.py",
}


def _attach_locals(
    image: modal.Image,
    *,
    local_dirs: Iterable[tuple[Path, str]] = (),
    local_files: Iterable[tuple[Path, str]] = (),
) -> modal.Image:
    for local, remote in local_dirs:
        if Path(local).is_dir():
            image = image.add_local_dir(str(local), remote_path=remote)
    for local, remote in local_files:
        if Path(local).is_file():
            image = image.add_local_file(str(local), remote_path=remote)
    return image


def debian_wsp_image(
    *,
    src: Path,
    extra_pip: Sequence[str] = (),
    extra_env: Mapping[str, str] | None = None,
    local_dirs: Iterable[tuple[Path, str]] = (),
    local_files: Iterable[tuple[Path, str]] = (),
) -> modal.Image:
    """Debian slim + torch/PEFT + WSP-Lang clone + ``src`` mounted at ``/pkg/src``."""
    env = {"WSP_WEIGHTS_ROOT": "/opt/wsp-weights"}
    if extra_env:
        env.update(extra_env)
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("git")
        .pip_install(*_WSP_PIP, *extra_pip)
        .run_commands(_WSP_CLONE)
        .env(env)
        .add_local_dir(str(src), remote_path="/pkg/src")
        # Entry scripts import this module at top level; Modal does not auto-mount
        # a sibling .py unless it is declared as local Python source.
        .add_local_python_source("modal_support")
    )
    return _attach_locals(image, local_dirs=local_dirs, local_files=local_files)


def halo_completion_label_mounts(repo_root: Path) -> tuple[tuple[Path, str], ...]:
    """Local source and image path for the slice ``import halo.data.completion_spans`` loads."""
    halo = repo_root / "halo"
    stub = Path(__file__).resolve().parent / "modal_halo_stub"
    return (
        (halo / "data", "/pkg/halo/data"),
        (halo / "kernels" / "logprobs.py", "/pkg/halo/kernels/logprobs.py"),
        (stub / "halo_init.py", "/pkg/halo/__init__.py"),
        (stub / "kernels_init.py", "/pkg/halo/kernels/__init__.py"),
        (stub / "runtime_init.py", "/pkg/halo/runtime/__init__.py"),
        (stub / "ranks.py", "/pkg/halo/runtime/ranks.py"),
    )


def attach_halo_completion_labels(image: modal.Image, *, repo_root: Path) -> modal.Image:
    """``halo.data.completion_spans`` for GD-matched Theta edits on the Debian WSP image (no full Halo stack)."""
    for local, remote in halo_completion_label_mounts(repo_root):
        if local.is_dir():
            image = image.add_local_dir(str(local), remote_path=remote)
        else:
            image = image.add_local_file(str(local), remote_path=remote)
    return image


def halo_ecr_image(
    *,
    image_ref: str = HALO_ECR_IMAGE,
    pythonpath: str = "/pkg:/workspace",
    extra_env: Mapping[str, str] | None = None,
    local_dirs: Iterable[tuple[Path, str]] = (),
    local_files: Iterable[tuple[Path, str]] = (),
) -> modal.Image:
    """Official Halo ECR image with the common Modal volume env defaults."""
    env = {**_HALO_BASE_ENV, "PYTHONPATH": pythonpath}
    if extra_env:
        env.update(extra_env)
    image = (
        modal.Image.from_registry(image_ref)
        .entrypoint([])
        .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
        .env(env)
        .add_local_python_source("modal_support")
    )
    return _attach_locals(image, local_dirs=local_dirs, local_files=local_files)


def native_runs_volume() -> modal.Volume:
    return modal.Volume.from_name(NATIVE_VOLUME_NAME, create_if_missing=True, version=2)


def residual_seed_dir(user: str, rank: int = RESIDUAL_SEED_RANK) -> Path:
    """Volume dir of ``user``'s residual LoRA over the merged clean shared model."""
    return EXPORT_ROOT / f"cw-stb-{user}-residual-r{rank}"
