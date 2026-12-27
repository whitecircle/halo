"""Table-driven tests for GPU arch probing, scratch discovery, execution mode, and OCI image resolution."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from whitehalo._catalog import DEFAULT_CATALOG
from whitehalo.errors import ArchDetectionError, ScratchUnavailableError
from whitehalo.images import resolve_image_pair
from whitehalo.probe import (
    check_env_file_hygiene,
    check_tmpdir_length,
    detect_execution_mode,
    detect_rdma_devices,
    discover_scratch_volume,
    is_supported_host_arch,
    parse_findmnt_output,
    parse_nvidia_smi_output,
    resolve_gpu_arch,
)
from whitehalo.types import (
    AutoScratch,
    ExecutionMode,
    ExplicitScratch,
    GpuArch,
    GpuCompatibility,
    ImageRole,
    MovingTag,
    NoScratch,
    PinnedRelease,
    RdmaMode,
    ResolvedGpuArch,
    ScratchVolume,
)


@pytest.mark.parametrize(
    ("smi_line", "expected_arch", "expected_compat"),
    [
        ("0, NVIDIA B300 SXM6, 10.3, 275000", ResolvedGpuArch.BLACKWELL, GpuCompatibility.VALIDATED),
        ("0, NVIDIA B200, 10.0, 183359", ResolvedGpuArch.BLACKWELL, GpuCompatibility.VALIDATED),
        ("0, NVIDIA H200, 9.0, 143771", ResolvedGpuArch.HOPPER, GpuCompatibility.VALIDATED),
        ("0, NVIDIA H100 80GB HBM3, 9.0, 81559", ResolvedGpuArch.HOPPER, GpuCompatibility.VALIDATED),
        (
            "0, NVIDIA GeForce RTX 5090, 12.0, 32607",
            ResolvedGpuArch.BLACKWELL,
            GpuCompatibility.UNVALIDATED_WORKSTATION_BLACKWELL,
        ),
        (
            "0, NVIDIA RTX PRO 6000 Blackwell, 12.0, 97887",
            ResolvedGpuArch.BLACKWELL,
            GpuCompatibility.UNVALIDATED_WORKSTATION_BLACKWELL,
        ),
        (
            "0, NVIDIA GB10, 12.1, 131072",
            ResolvedGpuArch.BLACKWELL,
            GpuCompatibility.UNVALIDATED_WORKSTATION_BLACKWELL,
        ),
        ("0, NVIDIA A100-SXM4-80GB, 8.0, 81920", ResolvedGpuArch.BLACKWELL, GpuCompatibility.UNVALIDATED_LEGACY),
        ("0, NVIDIA RTX 4090, 8.9, 24564", ResolvedGpuArch.BLACKWELL, GpuCompatibility.UNVALIDATED_LEGACY),
        ("0, Tesla V100-SXM2-32GB, 7.0, 32768", None, GpuCompatibility.UNSUPPORTED),
    ],
)
def test_gpu_arch_mapping(
    smi_line: str,
    expected_arch: ResolvedGpuArch | None,
    expected_compat: GpuCompatibility,
) -> None:
    gpus = parse_nvidia_smi_output(smi_line)
    assert len(gpus) == 1
    assert gpus[0].recommended_arch is expected_arch
    assert gpus[0].compatibility is expected_compat
    assert gpus[0].unvalidated_path is (expected_compat is not GpuCompatibility.VALIDATED)
    if expected_arch is not None:
        assert resolve_gpu_arch(GpuArch.AUTO, gpus) is expected_arch
    else:
        with pytest.raises(ArchDetectionError):
            resolve_gpu_arch(GpuArch.AUTO, gpus)


def test_resolve_gpu_arch_refuses_no_gpu_and_mixed_gpus() -> None:
    with pytest.raises(ArchDetectionError, match="no `latest` tag"):
        resolve_gpu_arch(GpuArch.AUTO, ())

    mixed = parse_nvidia_smi_output("0, NVIDIA H100, 9.0, 81559\n1, NVIDIA B200, 10.0, 183359\n")
    with pytest.raises(ArchDetectionError, match="Mixed GPU architectures"):
        resolve_gpu_arch(GpuArch.AUTO, mixed)

    assert resolve_gpu_arch(GpuArch.BLACKWELL, ()) is ResolvedGpuArch.BLACKWELL
    assert resolve_gpu_arch(GpuArch.HOPPER, ()) is ResolvedGpuArch.HOPPER


def test_parse_findmnt_selects_largest_qualifying_local_volume() -> None:
    sample = "\n".join(
        [
            "/ 900000000000 ext4",
            "/etc/resolv.conf 950000000000 xfs",
            "/dev/shm 500000000000 tmpfs",
            "/mnt/small 10000000000 ext4",
            "/mnt/nfs 999000000000 nfs4",
            "/mnt/nvme0 250000000000 xfs",
            "/data 800000000000 ext4",
        ]
    )
    volume = parse_findmnt_output(sample)
    assert volume is not None
    assert volume.mount_point == Path("/data")
    assert volume.available_bytes == 800_000_000_000
    assert volume.filesystem_type == "ext4"


def test_discover_scratch_policies(tmp_path: Path) -> None:
    assert discover_scratch_volume(NoScratch(), cwd=tmp_path) is None
    explicit = discover_scratch_volume(ExplicitScratch(path=tmp_path), cwd=Path("/"))
    assert explicit is not None and explicit.mount_point == tmp_path.resolve()
    (tmp_path / "scratch").mkdir()
    relative = discover_scratch_volume(ExplicitScratch(path=Path("scratch")), cwd=tmp_path)
    assert relative is not None and relative.mount_point == (tmp_path / "scratch").resolve()

    with pytest.raises(ScratchUnavailableError):
        discover_scratch_volume(ExplicitScratch(path=tmp_path / "does-not-exist"), cwd=tmp_path)

    from_env = discover_scratch_volume(AutoScratch(), cwd=tmp_path, env={"HALO_SCRATCH": str(tmp_path)})
    assert from_env is not None and from_env.mount_point == tmp_path.resolve()


def test_execution_mode_env_override() -> None:
    assert detect_execution_mode({"HALO_IN_CONTAINER": "1"}) is ExecutionMode.CONTAINER
    assert detect_execution_mode({"HALO_IN_CONTAINER": "0"}) is ExecutionMode.DOCKER


DOCKER_MARK, PODMAN_MARK = "/.dockerenv", "/run/.containerenv"
ARCH, SCRIPTS, CLI = "/etc/cuda_arch", "/workspace/scripts/training", "halo"


@pytest.mark.parametrize(
    ("present", "expected"),
    [
        # A Kubernetes runtime leaves no container marker; Hugging Face Jobs is one.
        ({ARCH, SCRIPTS, CLI}, ExecutionMode.CONTAINER),
        ({ARCH, SCRIPTS}, ExecutionMode.CONTAINER),
        ({ARCH, CLI}, ExecutionMode.CONTAINER),
        ({DOCKER_MARK, SCRIPTS, CLI}, ExecutionMode.CONTAINER),
        ({PODMAN_MARK, SCRIPTS, CLI}, ExecutionMode.CONTAINER),
        # A host with Halo's CLI installed and a checkout at /workspace.
        ({SCRIPTS, CLI}, ExecutionMode.DOCKER),
        ({ARCH}, ExecutionMode.DOCKER),
        # Another image.
        ({DOCKER_MARK, CLI}, ExecutionMode.DOCKER),
        ({DOCKER_MARK, SCRIPTS}, ExecutionMode.DOCKER),
        (set[str](), ExecutionMode.DOCKER),
    ],
)
def test_execution_mode_from_what_the_image_holds(
    present: set[str], expected: ExecutionMode, monkeypatch: pytest.MonkeyPatch
) -> None:
    def is_present(path: Path) -> bool:
        return str(path) in present

    def which(name: str) -> str | None:
        return name if name in present else None

    for probe in ("exists", "is_file", "is_dir"):
        monkeypatch.setattr(Path, probe, is_present)
    monkeypatch.setattr(shutil, "which", which)
    assert detect_execution_mode({}) is expected


@pytest.mark.parametrize(
    ("role", "version", "expected_remote", "expected_local"),
    [
        (
            ImageRole.TRAINER,
            PinnedRelease(version="1.3.0rc2"),
            "public.ecr.aws/whitecircle/halo:blackwell-1.3.0rc2",
            "halo:blackwell",
        ),
        (
            ImageRole.TRAINER,
            MovingTag(),
            "public.ecr.aws/whitecircle/halo:blackwell",
            "halo:blackwell",
        ),
        (
            ImageRole.VLLM,
            PinnedRelease(version="1.3.0rc2"),
            f"public.ecr.aws/whitecircle/halo:vllm-{DEFAULT_CATALOG.vllm_version}-1.3.0rc2",
            f"halo:vllm-{DEFAULT_CATALOG.vllm_version}",
        ),
        (
            ImageRole.VLLM_INKLING2,
            PinnedRelease(version="1.3.0rc2"),
            f"public.ecr.aws/whitecircle/halo:vllm-{DEFAULT_CATALOG.vllm_inkling2_version}-1.3.0rc2",
            f"halo:vllm-{DEFAULT_CATALOG.vllm_inkling2_version}",
        ),
        (
            ImageRole.SGLANG,
            MovingTag(),
            f"public.ecr.aws/whitecircle/halo:sglang-{DEFAULT_CATALOG.sglang_version}",
            f"halo:sglang-{DEFAULT_CATALOG.sglang_version}",
        ),
    ],
)
def test_resolve_image_pair_matrix(
    role: ImageRole,
    version: PinnedRelease | MovingTag,
    expected_remote: str,
    expected_local: str,
) -> None:
    pair = resolve_image_pair(role, arch=ResolvedGpuArch.BLACKWELL, version=version)
    assert pair.remote.full_name == expected_remote
    assert pair.local_alias.full_name == expected_local
    if isinstance(version, PinnedRelease):
        assert pair.local_pinned is not None
        assert pair.local_pinned.tag.endswith(f"-{version.version}")
    else:
        assert pair.local_pinned is None


def test_driver_version_parsed_from_nvidia_smi() -> None:
    gpus = parse_nvidia_smi_output(
        "0, NVIDIA B300 SXM6, 10.3, 275000, 580.159.03\n1, NVIDIA H100, 9.0, 81559, 550.90.07\n"
    )
    assert gpus[0].driver_version == "580.159.03"
    assert gpus[0].driver_major == 580
    assert gpus[1].driver_version == "550.90.07"
    assert gpus[1].driver_major == 550


def test_supported_host_arch_and_tmpdir_length_and_env_hygiene(tmp_path: Path) -> None:
    assert is_supported_host_arch("x86_64") is True
    assert is_supported_host_arch("amd64") is True
    assert is_supported_host_arch("aarch64") is False
    assert is_supported_host_arch("arm64") is False

    short_vol = ScratchVolume(mount_point=Path("/mnt/nvme"), available_bytes=100_000_000_000, filesystem_type="xfs")
    assert check_tmpdir_length(short_vol) is None
    long_vol = ScratchVolume(
        mount_point=Path("/very/long/nested/directory/path/that/will/exceed/sixty/four/characters/scratch"),
        available_bytes=100_000_000_000,
        filesystem_type="xfs",
    )
    assert check_tmpdir_length(long_vol) is not None

    env_file = tmp_path / ".env"
    env_file.write_text(
        "# clean comment\nHF_TOKEN=hf_secret\nAWS_DEFAULT_REGION=\nWANDB_API_KEY=abc # inline comment\n",
        encoding="utf-8",
    )
    warnings = check_env_file_hygiene(env_file)
    assert len(warnings) == 2
    assert any("AWS_DEFAULT_REGION" in w for w in warnings)
    assert any("inline `#`" in w for w in warnings)
    assert all("hf_secret" not in w and "abc" not in w for w in warnings)


def test_detect_rdma_devices(tmp_path: Path) -> None:
    ib = tmp_path / "infiniband"
    ib.mkdir()
    (ib / "uverbs0").touch()
    (ib / "uverbs1").touch()
    assert detect_rdma_devices(RdmaMode.NONE, dev_root=ib) == ()
    assert detect_rdma_devices(RdmaMode.INFINIBAND, dev_root=ib) == (ib,)
    assert detect_rdma_devices(RdmaMode.EFA, dev_root=ib) == (ib / "uverbs0", ib / "uverbs1")
