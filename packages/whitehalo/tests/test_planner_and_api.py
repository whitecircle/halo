"""Tests for domain invariants, pure command planning, InlineConfig staging, and ``HaloClient``."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import msgspec
import pytest

from whitehalo import api as api_mod
from whitehalo._catalog import ReleaseCatalog
from whitehalo.api import HaloClient, custom_method, example, override
from whitehalo.docker_api import DockerEngineClient, InspectedImage, TcpHttpEndpoint, UnixSocketEndpoint
from whitehalo.errors import ErrorCode, ExitCode, GpuUnavailableError, InsufficientDiskError, InvalidRequestError
from whitehalo.executor import JobHandle, execute_plan
from whitehalo.planner import plan_launch, plan_run, plan_shell
from whitehalo.probe import GpuProbeResult
from whitehalo.types import (
    AllGpus,
    AutoRepo,
    BindMount,
    BuiltinExample,
    CheckStatus,
    CommandPlan,
    ConfigEntry,
    ConfigFile,
    ConfigList,
    ConfigOverride,
    ConfigSource,
    ContainerEngineInfo,
    ContainerOptions,
    CpuOnly,
    DeviceIndices,
    DoctorRequest,
    EndpointUrl,
    EnvEntry,
    ExecutionMode,
    ExplicitAwsMount,
    ExplicitEnvFile,
    ExplicitScratch,
    GpuArch,
    GpuDevice,
    GpuSelection,
    ImageRef,
    ImageWorkspace,
    InlineConfig,
    LaunchRequest,
    LocalRepo,
    NoAwsMount,
    NoEnvFile,
    NoScratch,
    NumaAffinity,
    PortNumber,
    RdmaMode,
    RepoMount,
    ResolvedContainerEngine,
    ResolvedGpuArch,
    RolloutBackend,
    RunRequest,
    RunResult,
    ScratchVolume,
    SetupRequest,
    ShellRequest,
    ToolName,
    TrainingMethod,
)


def _make_fake_halo_repo(root: Path) -> Path:
    (root / "halo").mkdir(parents=True)
    (root / "scripts" / "training").mkdir(parents=True)
    (root / "pyproject.toml").write_text('[project]\nname = "halo"\n', encoding="utf-8")
    return root


def test_illegal_states_rejected_at_construction() -> None:
    with pytest.raises(ValueError, match="between 1 and 65535"):
        PortNumber(value=0)
    with pytest.raises(ValueError, match="unique"):
        DeviceIndices(indices=(0, 0))
    with pytest.raises(ValueError, match="examples/"):
        BuiltinExample(relative_path="../secrets.yaml")
    with pytest.raises(ValueError, match="numa_binding"):
        LaunchRequest(
            method=TrainingMethod.SFT,
            config=example("examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml"),
            nproc=1,
            numa_binding=NumaAffinity.NODE,
        )
    with pytest.raises(ValueError, match="port applies only"):
        LaunchRequest(
            method=TrainingMethod.SFT,
            config=example("examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml"),
            nproc=1,
            port=PortNumber(value=29501),
        )
    with pytest.raises(ValueError, match="exceeds selected GPU count"):
        LaunchRequest(
            method=TrainingMethod.SFT,
            config=example("examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml"),
            nproc=4,
            container=ContainerOptions(gpus=DeviceIndices(indices=(0, 1))),
        )
    with pytest.raises(ValueError, match="reserved top-level field"):
        InlineConfig(
            model_name_or_path="Qwen/Qwen3-4B-Instruct-2507",
            output_dir=Path("/tmp/out"),
            extra=(ConfigEntry(key="output_dir", value="/other"),),
        )


def test_plan_launch_zero_clone_with_inline_config_and_custom_method(tmp_path: Path) -> None:
    scratch = ScratchVolume(mount_point=tmp_path / "scratch", available_bytes=100_000_000_000, filesystem_type="xfs")
    scratch.mount_point.mkdir()
    workdir = tmp_path / "project"
    workdir.mkdir()

    req = LaunchRequest(
        method=custom_method("custom/my-trainer"),
        config=InlineConfig(
            model_name_or_path="Qwen/Qwen3-4B-Instruct-2507",
            output_dir=Path("checkpoints/run1"),
            dataset=("HuggingFaceH4/ultrachat_200k@train_sft",),
            extra=(
                ConfigEntry(key="use_peft", value=True),
                ConfigEntry(key="lora_target_modules", value=ConfigList(items=("q_proj", "v_proj"))),
            ),
        ),
        nproc=2,
        overrides=(override("learning_rate", 1e-5), override("packing", True)),
        port=PortNumber(value=29505),
        numa_binding=NumaAffinity.NODE,
        rollout_backend=RolloutBackend.MODAL,
        container=ContainerOptions(
            gpus=DeviceIndices(indices=(0, 1)),
            repo=ImageWorkspace(),
            env_file=NoEnvFile(),
            aws=NoAwsMount(),
            env=(EnvEntry(name="WANDB_MODE", value="disabled"),),
            name="my-custom-job",
        ),
        detach=True,
    )

    plan = plan_launch(
        req,
        mode=ExecutionMode.DOCKER,
        image=ImageRef.parse("halo:blackwell"),
        scratch=scratch,
        cwd=workdir,
        needs_nvidia_runtime_flag=True,
        write_staged_file=True,
        host_env={},
    )

    assert plan.staged_config_path is not None and plan.staged_config_path.is_file()
    staged_yaml = msgspec.yaml.decode(plan.staged_config_path.read_bytes())
    assert staged_yaml["model_name_or_path"] == "Qwen/Qwen3-4B-Instruct-2507"
    assert staged_yaml["output_dir"] == (workdir / "checkpoints" / "run1").resolve().as_posix()
    assert staged_yaml["lora_target_modules"] == ["q_proj", "v_proj"]

    argv = list(plan.argv)
    assert argv[:4] == ["docker", "run", "-d", "--name"]
    assert "--runtime" in argv and argv[argv.index("--runtime") + 1] == "nvidia"
    assert "--gpus" in argv and argv[argv.index("--gpus") + 1] == '"device=0,1"'
    assert "--ipc=host" in argv
    assert "--network" in argv
    assert "halo:blackwell" in argv
    # Zero-clone mode must NOT bind-mount host over /workspace.
    assert not any(m.container_path == Path("/workspace") for m in plan.mounts)
    # Output dir is explicitly mounted so checkpoints persist on host.
    assert any(m.host_path == (workdir / "checkpoints" / "run1").resolve() for m in plan.mounts)

    inner_start = argv.index("halo:blackwell") + 1
    assert argv[inner_start:] == [
        "halo",
        "launch",
        "custom/my-trainer",
        plan.staged_config_path.as_posix(),
        "--nproc",
        "2",
        "--port",
        "29505",
        "--numa-binding",
        "node",
        "--halo-rollout-backend",
        "modal",
        "--",
        "--learning_rate=1e-05",
        "--packing=true",
    ]


def test_plan_launch_mounts_local_repo_checkout_over_workspace(tmp_path: Path) -> None:
    repo = _make_fake_halo_repo(tmp_path / "halo-fork")
    cfg = repo / "my_cfg.yaml"
    cfg.write_text("model_name_or_path: test\n", encoding="utf-8")

    req = LaunchRequest(
        method=TrainingMethod.SFT,
        config=ConfigFile(path=cfg),
        container=ContainerOptions(repo=LocalRepo(path=repo), env_file=NoEnvFile(), aws=NoAwsMount()),
    )
    plan = plan_launch(
        req,
        mode=ExecutionMode.DOCKER,
        image=ImageRef.parse("halo:hopper"),
        scratch=None,
        cwd=repo,
        host_env={},
    )
    assert any(m.host_path == repo.resolve() and m.container_path == Path("/workspace") for m in plan.mounts)
    assert plan.argv[-1] == "my_cfg.yaml"
    assert plan.warnings  # warns when no scratch volume is mounted for a GPU run


def test_plan_launch_in_container_mode_has_zero_docker_flags(tmp_path: Path) -> None:
    req = LaunchRequest(
        method=TrainingMethod.GRPO_ONLINE,
        config=example("examples/grpo/online/whitecircle/qwen3-4b-code-whitecircle.yaml"),
        nproc=4,
    )
    plan = plan_launch(req, mode=ExecutionMode.CONTAINER, image=None, scratch=None, cwd=tmp_path)
    assert plan.mode is ExecutionMode.CONTAINER
    assert plan.image is None
    assert "docker" not in plan.argv
    assert plan.argv[-5:] == (
        "launch",
        "grpo/online",
        "examples/grpo/online/whitecircle/qwen3-4b-code-whitecircle.yaml",
        "--nproc",
        "4",
    )


def test_plan_run_cpu_mode_uses_host_cwd_and_drops_gpu_flags(tmp_path: Path) -> None:
    req = RunRequest(
        tool=ToolName(value="merge-ep-shards"),
        args=("--input_dir", "./ckpt", "--output_dir", "./merged"),
        container=ContainerOptions(gpus=CpuOnly(), repo=ImageWorkspace(), env_file=NoEnvFile(), aws=NoAwsMount()),
    )
    plan = plan_run(
        req,
        mode=ExecutionMode.DOCKER,
        image=ImageRef.parse("halo:blackwell"),
        scratch=None,
        cwd=tmp_path,
        host_env={},
    )
    assert "--gpus" not in plan.argv
    assert "--shm-size=128g" not in plan.argv
    assert plan.working_dir == tmp_path
    assert any(m.host_path == tmp_path and m.container_path == tmp_path for m in plan.mounts)
    assert (
        plan.argv[-8:]
        == (
            "halo",
            "run",
            "merge-ep-shards",
            "--root",
            "/workspace",
            "--",
            "--input_dir",
            "./ckpt",
            "--output_dir",
            "./merged",
        )[-8:]
    )


@pytest.mark.parametrize("backend", list(RolloutBackend))
def test_every_rollout_backend_selects_its_sandbox_backend(tmp_path: Path, backend: RolloutBackend) -> None:
    req = RunRequest(
        tool=ToolName(value="eval-code-contests"),
        container=ContainerOptions(gpus=CpuOnly(), repo=ImageWorkspace(), env_file=NoEnvFile(), aws=NoAwsMount()),
        rollout_backend=backend,
    )
    plan = plan_run(
        req, mode=ExecutionMode.DOCKER, image=ImageRef.parse("halo:blackwell"), scratch=None, cwd=tmp_path, host_env={}
    )
    assert f"HALO_SANDBOX_BACKEND={backend.value}" in plan.argv
    assert plan.argv[plan.argv.index("--halo-rollout-backend") + 1] == backend.value


def test_in_container_setup_is_a_clean_noop(tmp_path: Path) -> None:
    with HaloClient(mode=ExecutionMode.CONTAINER, cwd=tmp_path) as client:
        res = client.setup(SetupRequest())
        assert res.already_in_container is True
        assert res.images == ()

        dry = client.sft(
            example("examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml"),
            container=ContainerOptions(scratch=NoScratch()),
            dry_run=True,
        )
        assert isinstance(dry, RunResult)
        assert dry.dry_run is True
        assert dry.mode is ExecutionMode.CONTAINER


def test_zero_clone_example_mounts_checkpoints_and_rewrites_output_dir_override(tmp_path: Path) -> None:
    req_default = LaunchRequest(
        method=TrainingMethod.SFT,
        config=example("examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml"),
        container=ContainerOptions(repo=ImageWorkspace(), env_file=NoEnvFile(), aws=NoAwsMount()),
    )
    plan_default = plan_launch(
        req_default,
        mode=ExecutionMode.DOCKER,
        image=ImageRef.parse("halo:blackwell-1.3.0rc2"),
        scratch=None,
        cwd=tmp_path,
        host_env={},
    )
    assert any(
        m.host_path == (tmp_path / "checkpoints").resolve() and m.container_path == Path("/workspace/checkpoints")
        for m in plan_default.mounts
    )

    accel = tmp_path / "custom_fsdp.yaml"
    accel.write_text("compute_environment: LOCAL_MACHINE\n", encoding="utf-8")
    req_override = LaunchRequest(
        method=TrainingMethod.SFT,
        config=example("examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml"),
        accelerate_config=accel,
        overrides=(override("output_dir", "out/run1"),),
        container=ContainerOptions(repo=ImageWorkspace(), env_file=NoEnvFile(), aws=NoAwsMount()),
    )
    plan_override = plan_launch(
        req_override,
        mode=ExecutionMode.DOCKER,
        image=ImageRef.parse("halo:blackwell-1.3.0rc2"),
        scratch=None,
        cwd=tmp_path,
        host_env={},
    )
    expected_out = (tmp_path / "out" / "run1").resolve()
    assert any(m.host_path == expected_out and m.container_path == expected_out for m in plan_override.mounts)
    assert f"--output_dir={expected_out.as_posix()}" in plan_override.argv
    assert any(
        m.host_path == accel.resolve() and m.container_path == accel.resolve() and m.read_only
        for m in plan_override.mounts
    )
    assert not any(m.host_path == tmp_path.resolve() for m in plan_override.mounts)


@pytest.mark.parametrize(
    ("use_scratch", "explicit"), [(False, None), (True, None), (False, "output_dir"), (False, "output-dir")]
)
def test_zero_clone_yaml_output_through_a_host_symlink_uses_the_mounted_path(
    tmp_path: Path, use_scratch: bool, explicit: str | None
) -> None:
    disk = tmp_path.resolve() / "disk"
    disk.mkdir()
    alias = tmp_path / "fast"
    alias.symlink_to(disk, target_is_directory=True)
    cfg = tmp_path / "train.yaml"
    cfg.write_text(f"model_name_or_path: test\noutput_dir: {alias}/run\n", encoding="utf-8")
    req = LaunchRequest(
        method=TrainingMethod.SFT,
        config=ConfigFile(path=cfg),
        container=ContainerOptions(repo=ImageWorkspace()),
        overrides=(override(explicit, "other"),) if explicit else (),
    )
    scratch = (
        ScratchVolume(mount_point=disk, available_bytes=100_000_000_000, filesystem_type="xfs")
        if use_scratch
        else None
    )
    plan = plan_launch(
        req,
        mode=ExecutionMode.DOCKER,
        image=ImageRef.parse("halo:blackwell"),
        scratch=scratch,
        cwd=tmp_path,
        host_env={},
    )

    target = tmp_path.resolve() / "other" if explicit else disk / "run"
    mounted = disk if use_scratch else target
    assert BindMount(host_path=mounted, container_path=mounted) in plan.mounts
    if use_scratch or explicit:
        assert all(m.container_path != disk / "run" for m in plan.mounts)
    assert [arg for arg in plan.argv if arg.startswith("--output_dir=")] == [f"--output_dir={target.as_posix()}"]
    assert not any(arg.startswith("--output-dir=") for arg in plan.argv)
    assert not target.exists()


def test_rootless_podman_launch_uses_cdi_and_selinux_label_disable(tmp_path: Path) -> None:
    req = LaunchRequest(
        method=TrainingMethod.SFT,
        config=example("examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml"),
        nproc=2,
        container=ContainerOptions(
            gpus=DeviceIndices(indices=(0, 1)),
            repo=ImageWorkspace(),
            env_file=NoEnvFile(),
            aws=NoAwsMount(),
            rdma=RdmaMode.EFA,
            devices=(Path("/dev/infiniband/uverbs0"),),
        ),
    )
    plan = plan_launch(
        req,
        mode=ExecutionMode.PODMAN,
        image=ImageRef.parse("halo:blackwell-1.3.0rc2"),
        scratch=None,
        cwd=tmp_path,
        rootless=True,
        host_env={},
    )
    argv = list(plan.argv)
    assert argv[:2] == ["podman", "run"]
    assert "--gpus" not in argv
    assert "--runtime" not in argv
    assert "--security-opt=label=disable" in argv
    assert "nvidia.com/gpu=0" in argv
    assert "nvidia.com/gpu=1" in argv
    assert "/dev/infiniband/uverbs0" in argv
    assert any(e.name == "FI_PROVIDER" and e.value == "efa" for e in plan.env)


def test_in_container_device_indices_sets_cuda_visible_devices(tmp_path: Path) -> None:
    req = LaunchRequest(
        method=TrainingMethod.SFT,
        config=example("examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml"),
        nproc=2,
        container=ContainerOptions(gpus=DeviceIndices(indices=(2, 3))),
    )
    plan = plan_launch(req, mode=ExecutionMode.CONTAINER, image=None, scratch=None, cwd=tmp_path)
    assert EnvEntry(name="CUDA_VISIBLE_DEVICES", value="2,3") in plan.env


class _FakeEngineClient(DockerEngineClient):
    """In-memory engine client for deterministic ``doctor()`` unit tests."""

    def __init__(
        self,
        *,
        info: ContainerEngineInfo,
        images: dict[str, InspectedImage],
        remote: bool = False,
    ) -> None:
        endpoint = (
            TcpHttpEndpoint(base_url=EndpointUrl(value="https://gpu-node.example:2376"), engine=info.engine)
            if remote
            else None
        )
        super().__init__(endpoint=endpoint)
        self._info = info
        self._images = images

    def ping(self) -> bool:
        return True

    def daemon_info(self) -> ContainerEngineInfo:
        return self._info

    def inspect_image(self, ref: ImageRef) -> InspectedImage | None:
        return self._images.get(ref.full_name)


def test_doctor_prefers_pinned_tag_and_handles_remote_and_arm64(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _fake_which(name: str) -> str:
        return f"/usr/bin/{name}"

    monkeypatch.setattr("whitehalo.api.shutil.which", _fake_which)

    # 1. Pinned image wins over stale moving alias
    info_x86 = ContainerEngineInfo(
        engine=ResolvedContainerEngine.DOCKER,
        server_version="29.1.3",
        default_runtime="runc",
        runtimes=("runc", "nvidia"),
        architecture="x86_64",
        ncpu=32,
        mem_total_bytes=256 * 1024**3,
        needs_nvidia_runtime_flag=False,
        has_nvidia_toolkit=True,
    )
    fake_pinned = _FakeEngineClient(
        info=info_x86,
        images={
            "halo:blackwell": InspectedImage(image_id="old", size_bytes=1, version_label="1.0.0", repo_tags=()),
            "halo:blackwell-1.3.2": InspectedImage(image_id="new", size_bytes=1, version_label="1.3.2", repo_tags=()),
        },
        remote=True,
    )
    with HaloClient(mode=ExecutionMode.DOCKER, docker_client=fake_pinned, cwd=tmp_path) as client:
        report = client.doctor(DoctorRequest(arch=GpuArch.BLACKWELL, scratch=NoScratch(), env_file=NoEnvFile()))
        assert report.ok is True
        assert report.target_image is not None and report.target_image.tag == "blackwell-1.3.2"
        assert report.image_version == "1.3.2"
        assert any(c.name == "gpu_hardware" and c.status is CheckStatus.SKIP for c in report.checks)

    # 2. ARM64 host fails host_architecture check deterministically
    info_arm = ContainerEngineInfo(
        engine=ResolvedContainerEngine.PODMAN,
        server_version="5.4.0",
        default_runtime="crun",
        runtimes=("crun",),
        architecture="aarch64",
        ncpu=72,
        mem_total_bytes=480 * 1024**3,
        needs_nvidia_runtime_flag=False,
        rootless=True,
        daemonless=True,
        has_cdi_nvidia=True,
    )
    fake_arm = _FakeEngineClient(info=info_arm, images={}, remote=True)
    with HaloClient(mode=ExecutionMode.PODMAN, docker_client=fake_arm, cwd=tmp_path) as client:
        report_arm = client.doctor(DoctorRequest(arch=GpuArch.BLACKWELL, scratch=NoScratch(), env_file=NoEnvFile()))
        assert report_arm.ok is False
        arch_check = next(c for c in report_arm.checks if c.name == "host_architecture")
        assert arch_check.status is CheckStatus.FAIL
        assert arch_check.error_code is ErrorCode.UNSUPPORTED_HOST_ARCH
        assert arch_check.exit_code is ExitCode.UNSUPPORTED_HOST_ARCH

    # 3. Explicit custom arm64 image passes doctor with WARN (not FAIL)
    custom_arm_ref = ImageRef.parse("custom/halo:arm64")
    fake_arm_custom = _FakeEngineClient(
        info=info_arm,
        images={
            custom_arm_ref.full_name: InspectedImage(image_id="arm", size_bytes=1, version_label="1.3.2", repo_tags=())
        },
        remote=True,
    )
    with HaloClient(mode=ExecutionMode.PODMAN, docker_client=fake_arm_custom, cwd=tmp_path) as client:
        report_custom = client.doctor(DoctorRequest(image=custom_arm_ref, scratch=NoScratch(), env_file=NoEnvFile()))
        assert report_custom.ok is True
        assert any(c.name == "host_architecture" and c.status is CheckStatus.WARN for c in report_custom.checks)

    # 4. Stale moving alias (1.0.0) does NOT satisfy PinnedRelease(1.3.2)
    fake_stale = _FakeEngineClient(
        info=info_x86,
        images={"halo:blackwell": InspectedImage(image_id="old", size_bytes=1, version_label="1.0.0", repo_tags=())},
        remote=True,
    )
    with HaloClient(mode=ExecutionMode.DOCKER, docker_client=fake_stale, cwd=tmp_path) as client:
        report_stale = client.doctor(DoctorRequest(arch=GpuArch.BLACKWELL, scratch=NoScratch(), env_file=NoEnvFile()))
        assert report_stale.ok is False
        assert report_stale.image_present is False


def test_explicit_ro_mount_overrides_writable_repo_mount_and_config_yaml_output_dir(tmp_path: Path) -> None:
    repo = _make_fake_halo_repo(tmp_path / "fork")
    req_ro = LaunchRequest(
        method=TrainingMethod.SFT,
        config=example("examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml"),
        container=ContainerOptions(
            repo=LocalRepo(path=repo),
            mounts=(BindMount(host_path=repo.resolve(), container_path=Path("/workspace"), read_only=True),),
            env_file=NoEnvFile(),
            aws=NoAwsMount(),
        ),
    )
    plan_ro = plan_launch(
        req_ro, mode=ExecutionMode.DOCKER, image=ImageRef.parse("halo:blackwell"), scratch=None, cwd=repo, host_env={}
    )
    ws_mounts = [m for m in plan_ro.mounts if m.container_path == Path("/workspace")]
    assert len(ws_mounts) == 1 and ws_mounts[0].read_only is True

    # Zero-clone ConfigFile with absolute output_dir inside YAML mounts that output_dir automatically
    abs_out = tmp_path.resolve() / "trained_out"
    cfg = tmp_path / "run.yaml"
    cfg.write_text(f"model_name_or_path: test\noutput_dir: {abs_out.as_posix()}\n", encoding="utf-8")
    req_abs = LaunchRequest(
        method=TrainingMethod.SFT,
        config=ConfigFile(path=cfg),
        container=ContainerOptions(repo=ImageWorkspace(), env_file=NoEnvFile(), aws=NoAwsMount()),
    )
    plan_abs = plan_launch(
        req_abs,
        mode=ExecutionMode.DOCKER,
        image=ImageRef.parse("halo:blackwell"),
        scratch=None,
        cwd=tmp_path,
        host_env={},
    )
    assert any(m.host_path == abs_out.resolve() and m.container_path == abs_out.resolve() for m in plan_abs.mounts)
    assert not any(arg.startswith("--output_dir=") for arg in plan_abs.argv)

    # Remote daemon rejects client-local InlineConfig staging
    with pytest.raises(InvalidRequestError, match="remote container daemon"):
        plan_launch(
            LaunchRequest(
                method=TrainingMethod.SFT,
                config=InlineConfig(model_name_or_path="m", output_dir=Path("out")),
                container=ContainerOptions(repo=ImageWorkspace(), env_file=NoEnvFile(), aws=NoAwsMount()),
            ),
            mode=ExecutionMode.DOCKER,
            image=ImageRef.parse("halo:blackwell"),
            scratch=None,
            cwd=tmp_path,
            is_remote_engine=True,
            host_env={},
        )


def test_setup_inherits_custom_client_catalog_and_detached_killpg_terminates_children(
    tmp_path: Path,
) -> None:
    custom_cat = ReleaseCatalog(registry="registry.internal", repository="team/halo")
    assert SetupRequest().registry is None and SetupRequest().repository is None

    # Verify detached in-container JobHandle.stop() terminates the spawned process group cleanly
    plan = CommandPlan(
        mode=ExecutionMode.CONTAINER,
        argv=(sys.executable, "-c", "import time; time.sleep(30)"),
        image=None,
        working_dir=tmp_path,
        mounts=(),
        env=(),
        staged_config_path=None,
        warnings=(),
    )
    handle = execute_plan(plan, detach=True, dry_run=False)
    assert isinstance(handle, JobHandle)
    assert handle.is_running() is True
    handle.stop(timeout_seconds=2)
    assert handle.is_running() is False
    assert custom_cat.registry == "registry.internal"


def test_review_defects_cpu_only_numa_mounts_redaction_dry_run_and_exit_codes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Defect 2: CpuOnly suppresses image's NVIDIA_VISIBLE_DEVICES=all on Docker & container paths
    run_plan = plan_run(
        RunRequest(
            tool=ToolName(value="prepare-dataset"),
            container=ContainerOptions(
                gpus=CpuOnly(),
                repo=ImageWorkspace(),
                env_file=NoEnvFile(),
                env=(EnvEntry(name="HF_TOKEN", value="hf_top_secret"),),
            ),
        ),
        mode=ExecutionMode.DOCKER,
        image=ImageRef.parse("halo:blackwell-1.3.0rc2"),
        scratch=None,
        cwd=tmp_path,
        host_env={},
    )
    assert "NVIDIA_VISIBLE_DEVICES=void" in run_plan.argv
    assert "CUDA_VISIBLE_DEVICES=" in run_plan.argv
    # Defect 8: user --env passed as -e KEY (never value in argv) and redacted in RunResult
    assert "-e" in run_plan.argv and "HF_TOKEN" in run_plan.argv
    assert not any("hf_top_secret" in tok for tok in run_plan.argv)
    dry_outcome = execute_plan(run_plan, detach=False, dry_run=True)
    assert isinstance(dry_outcome, RunResult)
    assert any(e.name == "HF_TOKEN" and e.value == "<redacted>" for e in dry_outcome.plan.env)

    # Defect 3: NumaAffinity matches torch.numa.binding.AffinityMode exactly
    assert {m.value for m in NumaAffinity} == {"node", "socket", "exclusive", "core-complex"}

    # Defect 6: default AWS is NoAwsMount; explicit AWS mounts read-only; ConfigFile mounts file :ro; output_dir=/ rejected
    assert isinstance(ContainerOptions().aws, NoAwsMount)
    fake_aws = tmp_path / "aws_creds"
    fake_aws.mkdir()
    cfg = tmp_path / "train.yaml"
    cfg.write_text("model_name_or_path: test\noutput_dir: checkpoints/run1\n", encoding="utf-8")
    aws_plan = plan_launch(
        LaunchRequest(
            method=TrainingMethod.SFT,
            config=ConfigFile(path=cfg),
            container=ContainerOptions(
                repo=ImageWorkspace(),
                env_file=NoEnvFile(),
                aws=ExplicitAwsMount(path=fake_aws),
            ),
        ),
        mode=ExecutionMode.DOCKER,
        image=ImageRef.parse("halo:blackwell-1.3.0rc2"),
        scratch=None,
        cwd=tmp_path,
        host_env={},
    )
    assert any(m.host_path == fake_aws.resolve() and m.read_only for m in aws_plan.mounts)
    assert any(
        m.host_path == cfg.resolve() and m.container_path == cfg.resolve() and m.read_only for m in aws_plan.mounts
    )
    assert not any(m.host_path == tmp_path.resolve() for m in aws_plan.mounts)

    with pytest.raises(InvalidRequestError, match="Refusing to bind-mount"):
        plan_launch(
            LaunchRequest(
                method=TrainingMethod.SFT,
                config=example("examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml"),
                overrides=(override("output_dir", "/"),),
                container=ContainerOptions(repo=ImageWorkspace(), env_file=NoEnvFile()),
            ),
            mode=ExecutionMode.DOCKER,
            image=ImageRef.parse("halo:blackwell-1.3.0rc2"),
            scratch=None,
            cwd=tmp_path,
            host_env={},
        )

    # Defect 4: dry-run queries daemon read-only so sysbox --runtime nvidia & exact image ref match real runs
    class _SysboxFakeClient(DockerEngineClient):
        def __init__(self, *, free_bytes: int) -> None:
            self._free_bytes = free_bytes
            super().__init__(TcpHttpEndpoint(base_url=EndpointUrl(value="http://127.0.0.1:2375")))

        @property
        def is_remote(self) -> bool:
            return False

        def ping(self) -> bool:
            return True

        def daemon_info(self) -> ContainerEngineInfo:
            return ContainerEngineInfo(
                engine=ResolvedContainerEngine.DOCKER,
                server_version="27.0.0",
                default_runtime="sysbox-runc",
                runtimes=("nvidia", "sysbox-runc"),
                architecture="x86_64",
                ncpu=64,
                mem_total_bytes=256 * 1024**3,
                needs_nvidia_runtime_flag=True,
                storage_root=tmp_path,
                storage_free_bytes=self._free_bytes,
                has_nvidia_toolkit=True,
            )

        def inspect_image(self, ref: ImageRef) -> InspectedImage | None:
            if ref.registry == "public.ecr.aws":
                return InspectedImage(
                    image_id="sha256:abc",
                    size_bytes=100,
                    version_label="1.3.0rc2",
                    repo_tags=(ref.full_name,),
                )
            return None

    b300 = GpuDevice(
        index=0,
        name="NVIDIA B300",
        compute_major=10,
        compute_minor=3,
        memory_mib=275040,
        recommended_arch=ResolvedGpuArch.BLACKWELL,
        driver_version="580.159.03",
        driver_major=580,
    )
    monkeypatch.setattr(api_mod, "probe_gpus", lambda: GpuProbeResult(devices=(b300,), nvidia_smi_found=True))
    with HaloClient(
        mode=ExecutionMode.DOCKER, cwd=tmp_path, docker_client=_SysboxFakeClient(free_bytes=200 * 1024**3)
    ) as client:
        dry_plan = client.plan_launch(
            LaunchRequest(
                method=TrainingMethod.SFT,
                config=example("examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml"),
                container=ContainerOptions(repo=ImageWorkspace(), env_file=NoEnvFile(), scratch=NoScratch()),
            )
        )
        assert "--runtime" in dry_plan.argv and "nvidia" in dry_plan.argv
        assert dry_plan.image is not None and dry_plan.image.registry == "public.ecr.aws"
        assert not any(w.startswith("Dry run without") for w in dry_plan.warnings)

    # Defect 9: failing nvidia-smi marks doctor NOT ready (ExitCode 13); low disk + missing image fails (ExitCode 21)
    monkeypatch.setattr(
        api_mod,
        "probe_gpus",
        lambda: GpuProbeResult(
            devices=(), nvidia_smi_found=True, error="`nvidia-smi` failed (exit 9): driver mismatch"
        ),
    )

    def _fake_which(name: str) -> str:
        return f"/usr/bin/{name}"

    def _fake_verify(*_args: object, **_kwargs: object) -> bool:
        return False

    with HaloClient(
        mode=ExecutionMode.DOCKER, cwd=tmp_path, docker_client=_SysboxFakeClient(free_bytes=10 * 1024**3)
    ) as client:
        monkeypatch.setattr(api_mod.shutil, "which", _fake_which)
        rep = client.doctor(DoctorRequest(arch=GpuArch.BLACKWELL, scratch=NoScratch(), env_file=NoEnvFile()))
        assert rep.ok is False
        gpu_chk = next(c for c in rep.checks if c.name == "gpu_hardware")
        assert gpu_chk.status is CheckStatus.FAIL and gpu_chk.exit_code is ExitCode.GPU_UNAVAILABLE
        assert gpu_chk.hint is not None and "`--gpus cpu` on `whitehalo launch` or `shell`" in gpu_chk.hint

        # Image missing + <50 GiB free -> container_storage FAIL with ExitCode 21, and setup() raises InsufficientDiskError
        class _EmptyImgClient(_SysboxFakeClient):
            def inspect_image(self, ref: ImageRef) -> InspectedImage | None:
                return None

        with HaloClient(
            mode=ExecutionMode.DOCKER, cwd=tmp_path, docker_client=_EmptyImgClient(free_bytes=10 * 1024**3)
        ) as low_client:
            rep_disk = low_client.doctor(
                DoctorRequest(arch=GpuArch.BLACKWELL, scratch=NoScratch(), env_file=NoEnvFile())
            )
            disk_chk = next(c for c in rep_disk.checks if c.name == "container_storage")
            assert disk_chk.status is CheckStatus.FAIL and disk_chk.exit_code is ExitCode.INSUFFICIENT_DISK
            with pytest.raises(InsufficientDiskError) as exc_disk:
                low_client.setup(SetupRequest(arch=GpuArch.BLACKWELL))
            assert exc_disk.value.detail.exit_code is ExitCode.INSUFFICIENT_DISK

        # Failed setup --verify raises GpuUnavailableError (ExitCode 13)
        monkeypatch.setattr(api_mod, "verify_container_gpu", _fake_verify)
        with HaloClient(
            mode=ExecutionMode.DOCKER, cwd=tmp_path, docker_client=_SysboxFakeClient(free_bytes=200 * 1024**3)
        ) as ok_disk_client:
            with pytest.raises(GpuUnavailableError) as exc_gpu:
                ok_disk_client.setup(SetupRequest(arch=GpuArch.BLACKWELL, retag=False, verify_gpu=True))
            assert exc_gpu.value.detail.exit_code is ExitCode.GPU_UNAVAILABLE

        # Explicit --image on a mixed-architecture GPU host warns instead of failing doctor
        h200 = GpuDevice(
            index=1,
            name="NVIDIA H200",
            compute_major=9,
            compute_minor=0,
            memory_mib=143771,
            recommended_arch=ResolvedGpuArch.HOPPER,
            driver_version="580.159.03",
            driver_major=580,
        )
        monkeypatch.setattr(api_mod, "probe_gpus", lambda: GpuProbeResult(devices=(b300, h200), nvidia_smi_found=True))
        custom_img = ImageRef.parse("public.ecr.aws/whitecircle/halo:blackwell-1.3.0rc2")
        with HaloClient(
            mode=ExecutionMode.DOCKER, cwd=tmp_path, docker_client=_SysboxFakeClient(free_bytes=200 * 1024**3)
        ) as mixed_client:
            rep_mixed = mixed_client.doctor(DoctorRequest(image=custom_img, scratch=NoScratch(), env_file=NoEnvFile()))
            assert rep_mixed.ok is True
            mixed_gpu_chk = next(c for c in rep_mixed.checks if c.name == "gpu_hardware")
            assert mixed_gpu_chk.status is CheckStatus.WARN
            assert mixed_gpu_chk.hint is None


# Resolves a container's env as the docker CLI does: env files first, then -e, where `-e NAME` reads the CLI's env.
_FAKE_DOCKER = """
import json, os, sys
argv = sys.argv[1:]
image_at = argv.index("-w") + 2
options = argv[:image_at]
env = {}
for flag, value in zip(options, options[1:]):
    if flag == "--env-file":
        with open(value, encoding="utf-8") as handle:
            env.update(line.split("=", 1) for line in handle.read().splitlines())
for flag, value in zip(options, options[1:]):
    if flag == "-e":
        name, has_value, given = value.partition("=")
        if has_value:
            env[name] = given
        elif name in os.environ:
            env[name] = os.environ[name]
        else:
            env.pop(name, None)
record = {"argv": argv, "command": argv[image_at + 1 :], "container_env": env,
          "cli_docker_host": os.environ.get("DOCKER_HOST"), "tmpdir": os.listdir(os.environ["TMPDIR"])}
with open(os.environ["FAKE_DOCKER_RECORD"], "w", encoding="utf-8") as handle:
    json.dump(record, handle)
print("0123456789abcdef")
"""


class _DockerCall(msgspec.Struct, frozen=True):
    argv: list[str]
    command: list[str]
    container_env: dict[str, str]
    cli_docker_host: str | None
    tmpdir: list[str]


@pytest.mark.parametrize("detach", [False, True])
def test_env_values_reach_the_container_without_argv_cli_env_or_a_file_on_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, detach: bool
) -> None:
    fake_docker = tmp_path / "docker.py"
    fake_docker.write_text(_FAKE_DOCKER, encoding="utf-8")
    env_tmp = tmp_path / "tmp"
    env_tmp.mkdir()
    record = tmp_path / "call.json"
    monkeypatch.setenv("TMPDIR", str(env_tmp))
    monkeypatch.setattr(tempfile, "tempdir", None)
    monkeypatch.setenv("FAKE_DOCKER_RECORD", str(record))
    monkeypatch.delenv("DOCKER_CONFIG", raising=False)
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    daemon = DockerEngineClient(UnixSocketEndpoint(socket_path=tmp_path / "absent.sock"))

    def shell_plan(*env: EnvEntry) -> CommandPlan:
        plan = plan_shell(
            ShellRequest(
                command=("grep", "-e", "PATTERN", "/etc/hostname"),
                container=ContainerOptions(
                    gpus=CpuOnly(), repo=ImageWorkspace(), env_file=NoEnvFile(), scratch=NoScratch(), env=env
                ),
            ),
            mode=ExecutionMode.DOCKER,
            image=ImageRef.parse("halo:blackwell-1.3.0rc2"),
            scratch=None,
            cwd=tmp_path,
            interactive_tty=False,
            host_env={},
        )
        return msgspec.structs.replace(plan, argv=(sys.executable, str(fake_docker), *plan.argv[1:]))

    pem = "-----BEGIN KEY-----\nAAAA\n-----END KEY-----"
    sent = {"PATTERN": "x", "DOCKER_HOST": "tcp://sidecar:2375", "MY_PEM": pem}
    open_fds = len(os.listdir("/dev/fd"))
    execute_plan(
        shell_plan(*(EnvEntry(name=k, value=v) for k, v in sent.items())),
        detach=detach,
        dry_run=False,
        docker_client=daemon,
    )
    call = msgspec.json.decode(record.read_bytes(), type=_DockerCall)
    assert call.command == ["grep", "-e", "PATTERN", "/etc/hostname"]
    assert {name: call.container_env.get(name) for name in sent} == sent
    assert call.cli_docker_host == f"unix://{tmp_path / 'absent.sock'}"
    assert not any("sidecar" in tok or "BEGIN" in tok for tok in call.argv)
    assert call.tmpdir == [] and not any(env_tmp.iterdir())
    assert len(os.listdir("/dev/fd")) == open_fds

    record.unlink()
    for name in ("DOCKER_CONFIG", "XDG_RUNTIME_DIR", "PATH"):
        with pytest.raises(InvalidRequestError, match=f"--env {name} has a multi-line value"):
            execute_plan(
                shell_plan(EnvEntry(name=name, value="/a\nb")), detach=detach, dry_run=False, docker_client=daemon
            )
    assert not record.exists()


def test_config_siblings_left_out_of_the_mount_are_named_and_dry_run_without_engine_warns(tmp_path: Path) -> None:
    proj = tmp_path / "proj"
    (proj / "templates").mkdir(parents=True)
    (proj / "train.jsonl").write_text("{}\n", encoding="utf-8")
    (proj / "templates" / "chat.jinja").write_text("{{ messages }}\n", encoding="utf-8")
    (tmp_path / "eval.jsonl").write_text("{}\n", encoding="utf-8")
    cfg = proj / "run.yaml"
    cfg.write_text(
        f"model_name_or_path: m\ndataset:\n- {proj}/train.jsonl\nchat_template_path: templates/chat.jinja\n"
        "eval_dataset: ../eval.jsonl\n",
        encoding="utf-8",
    )

    def launch_plan(*mounts: BindMount) -> CommandPlan:
        return plan_launch(
            LaunchRequest(
                method=TrainingMethod.SFT,
                config=ConfigFile(path=cfg),
                container=ContainerOptions(repo=ImageWorkspace(), env_file=NoEnvFile(), mounts=mounts),
            ),
            mode=ExecutionMode.DOCKER,
            image=ImageRef.parse("halo:blackwell-1.3.0rc2"),
            scratch=None,
            cwd=tmp_path,
            host_env={},
        )

    sibling_warnings = [w for w in launch_plan().warnings if w.startswith("Only the config file is mounted")]
    assert (
        len(sibling_warnings) == 1
        and "missing in the container: templates/chat.jinja, train.jsonl." in sibling_warnings[0]
    )
    mounted = launch_plan(BindMount(host_path=proj.resolve(), container_path=proj.resolve(), read_only=True))
    assert not any(w.startswith("Only the config file is mounted") for w in mounted.warnings)

    options = ContainerOptions(
        arch=GpuArch.BLACKWELL, repo=ImageWorkspace(), env_file=NoEnvFile(), scratch=NoScratch()
    )
    example_cfg = example("examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml")
    launch = LaunchRequest(method=TrainingMethod.SFT, config=example_cfg, container=options, dry_run=True)
    run = RunRequest(tool=ToolName(value="merge-ep-shards"), container=options, dry_run=True)
    shell = ShellRequest(container=options, dry_run=True)
    absent = UnixSocketEndpoint(socket_path=tmp_path / "absent.sock")
    with HaloClient(mode=ExecutionMode.DOCKER, cwd=tmp_path, docker_endpoint=absent) as client:
        plans = [
            client.plan_launch(launch),
            client.plan_run(run),
            client.plan_shell(shell),
            *(outcome.plan for outcome in (client.launch(launch), client.run(run), client.shell(shell))),
        ]
    assert len(plans) == 6 and all(plan.image is not None for plan in plans)
    assert {plan.image.full_name for plan in plans if plan.image is not None} == {
        f"halo:blackwell-{client.catalog.halo_version}"
    }
    assert all(any(w.startswith("Dry run without a container engine") for w in plan.warnings) for plan in plans)


def test_relative_request_paths_start_from_the_client_cwd_not_the_process_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project, elsewhere = tmp_path.resolve() / "project", tmp_path.resolve() / "elsewhere"
    for root in (project, elsewhere):
        _make_fake_halo_repo(root / "halo")
        for sub in ("aws", "scratch", "data"):
            (root / sub).mkdir()
    # Only the project's .env has an inline comment, so doctor WARNs only when it lints that one.
    (project / ".env").write_text("HF_TOKEN=project # note\n", encoding="utf-8")
    (elsewhere / ".env").write_text("HF_TOKEN=elsewhere\n", encoding="utf-8")
    monkeypatch.chdir(elsewhere)

    options = ContainerOptions(
        image=ImageRef.parse("halo:blackwell"),
        gpus=CpuOnly(),
        repo=LocalRepo(path=Path("halo")),
        scratch=ExplicitScratch(path=Path("scratch")),
        env_file=ExplicitEnvFile(path=Path(".env")),
        aws=ExplicitAwsMount(path=Path("aws")),
        mounts=(BindMount(host_path=Path("data"), container_path=Path("/data"), read_only=True),),
    )
    launch = LaunchRequest(
        method=TrainingMethod.SFT,
        config=example("examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml"),
        container=options,
        dry_run=True,
    )
    run = RunRequest(tool=ToolName(value="merge-ep-shards"), container=options, dry_run=True)
    shell = ShellRequest(container=options, dry_run=True)
    absent = UnixSocketEndpoint(socket_path=tmp_path / "absent.sock")
    with HaloClient(mode=ExecutionMode.DOCKER, cwd=project, docker_endpoint=absent) as client:
        plans = [
            client.plan_launch(launch),
            client.plan_run(run),
            client.plan_shell(shell),
            *(outcome.plan for outcome in (client.launch(launch), client.run(run), client.shell(shell))),
        ]
    assert len(plans) == 6
    for plan in plans:
        assert plan.argv[plan.argv.index("--env-file") + 1] == str(project / ".env")
        assert {(m.host_path, m.container_path) for m in plan.mounts} >= {
            (project / "halo", Path("/workspace")),
            (project / "aws", Path("/root/.aws")),
            (project / "data", Path("/data")),
            (project / "scratch", project / "scratch"),
        }
        assert f"{project / 'data'}:/data:ro" in plan.argv
        assert EnvEntry(name="HALO_DATA_ROOT", value=str(project / "scratch")) in plan.env

    doctor = DoctorRequest(scratch=ExplicitScratch(path=Path("scratch")), env_file=ExplicitEnvFile(path=Path(".env")))
    with HaloClient(mode=ExecutionMode.CONTAINER, cwd=project) as client:
        report = client.doctor(doctor)
    assert report.scratch is not None and report.scratch.mount_point == project / "scratch"
    assert [check.status for check in report.checks if check.name == "env_file"] == [CheckStatus.WARN]


def test_a_mount_from_home_or_an_absolute_link_keeps_its_own_spelling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home, real = tmp_path.resolve() / "home", tmp_path.resolve() / "real"
    (home / "data").mkdir(parents=True)
    real.mkdir()
    link = tmp_path.resolve() / "link"
    link.symlink_to(real)
    monkeypatch.setenv("HOME", str(home))
    options = ContainerOptions(
        image=ImageRef.parse("halo:blackwell"),
        gpus=CpuOnly(),
        repo=ImageWorkspace(),
        scratch=NoScratch(),
        env_file=NoEnvFile(),
        aws=NoAwsMount(),
        mounts=(
            BindMount(host_path=Path("~/data"), container_path=Path("/data")),
            BindMount(host_path=link, container_path=Path("/link")),
        ),
    )
    absent = UnixSocketEndpoint(socket_path=tmp_path / "absent.sock")
    with HaloClient(mode=ExecutionMode.DOCKER, cwd=tmp_path.resolve() / "project", docker_endpoint=absent) as client:
        plan = client.plan_shell(ShellRequest(container=options, dry_run=True))
    assert f"{home / 'data'}:/data" in plan.argv
    assert f"{link}:/link" in plan.argv


def _output_dir_plan(
    cwd: Path,
    output_dir: str | None,
    *overrides: ConfigOverride,
    config: ConfigSource | None = None,
    repo: RepoMount | None = None,
    mode: ExecutionMode = ExecutionMode.DOCKER,
    scratch: ScratchVolume | None = None,
    mounts: tuple[BindMount, ...] = (),
    detach: bool = False,
    is_remote_engine: bool = False,
    write_staged_file: bool = False,
    gpus: GpuSelection | None = None,
) -> CommandPlan:
    if config is None:
        path = cwd / "run.yaml"
        path.write_text(
            "model_name_or_path: m\n" + (f"output_dir: {output_dir}\n" if output_dir is not None else ""),
            encoding="utf-8",
        )
        config = ConfigFile(path=path)
    return plan_launch(
        LaunchRequest(
            method=TrainingMethod.SFT,
            config=config,
            overrides=overrides,
            container=ContainerOptions(
                repo=repo or AutoRepo(), env_file=NoEnvFile(), mounts=mounts, gpus=gpus or AllGpus()
            ),
            detach=detach,
        ),
        mode=mode,
        image=ImageRef.parse("halo:blackwell"),
        scratch=scratch,
        cwd=cwd,
        is_remote_engine=is_remote_engine,
        write_staged_file=write_staged_file,
        host_env={},
    )


# {root} is the test directory: {root}/halo is a checkout, {root}/work is not, and {root}/link points at {root}/data.
@pytest.mark.parametrize("mode", [ExecutionMode.DOCKER, ExecutionMode.PODMAN])
@pytest.mark.parametrize(
    ("cwd", "yaml_value", "override_arg", "host", "container"),
    [
        ("halo", "{root}/data/run", None, "data/run", "{root}/data/run"),
        ("halo", "checkpoints/x", ("output_dir", "{root}/data/run"), "data/run", "{root}/data/run"),
        ("halo", "checkpoints/x", ("output-dir", "{root}/data/run"), "data/run", "{root}/data/run"),
        ("halo", "{root}/data/%Y/run-%m", None, "data", "{root}/data"),
        ("halo", "{root}/link/run", None, "data/run", "{root}/link/run"),
        ("halo", "~/run", None, "home/run", "/root/run"),
        ("halo", "../data/run", None, "data/run", "/data/run"),
        ("work", "runs/sft-%m%d-%H%M", None, "work/runs", "{root}/work/runs"),
        ("work", "{root}/data/run-%Y", None, "data", "{root}/data"),
        ("work", "{root}/data/100%%/run", None, "data", "{root}/data"),
        ("work", None, ("output_dir", "runs/sft-%m%d"), "work/runs", "{root}/work/runs"),
        ("work", None, ("output-dir", "out/run"), "work/out/run", "{root}/work/out/run"),
        ("work", None, ("output-dir", "run-%Y"), "work", "{root}/work"),
        ("work", "~/run", None, "home/run", "{root}/home/run"),
        ("work", "checkpoints/../runs/x", None, "work/runs/x", "{root}/work/runs/x"),
        ("work", "~nobody-here/run", None, "work/~nobody-here/run", "{root}/work/~nobody-here/run"),
        ("work", "checkpoints/x", ("output-dir", "{root}/data/run"), "data/run", "{root}/data/run"),
        ("work", None, None, "work/trainer_output", "/workspace/trainer_output"),
    ],
)
def test_an_output_dir_no_mount_covers_is_mounted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: ExecutionMode,
    cwd: str,
    yaml_value: str | None,
    override_arg: tuple[str, str] | None,
    host: str,
    container: str,
) -> None:
    root = tmp_path.resolve()
    _make_fake_halo_repo(root / "halo")
    for name in ("work", "data", "home"):
        (root / name).mkdir()
    (root / "link").symlink_to(root / "data")
    monkeypatch.setenv("HOME", str(root / "home"))

    overrides = () if override_arg is None else (override(override_arg[0], override_arg[1].format(root=root)),)
    plan = _output_dir_plan(
        root / cwd,
        None if yaml_value is None else yaml_value.format(root=root),
        *overrides,
        mode=mode,
        write_staged_file=True,
    )
    expected = BindMount(host_path=root / host, container_path=Path(container.format(root=root)))
    assert expected in plan.mounts
    assert plan.argv[plan.argv.index(expected.to_docker_arg()) - 1] == "-v"
    # Podman refuses a bind mount whose host directory is missing.
    assert expected.host_path.is_dir()
    assert not list(root.rglob("*%*"))


def test_an_inline_or_edited_example_output_dir_no_mount_covers_is_mounted(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    repo = _make_fake_halo_repo(root / "halo")
    (root / "work").mkdir()
    inline = InlineConfig(model_name_or_path="m", output_dir=Path("runs/%Y"))
    assert BindMount(host_path=root / "work/runs", container_path=root / "work/runs") in (
        _output_dir_plan(root / "work", None, config=inline, write_staged_file=True).mounts
    )
    assert not list(root.rglob("*%*"))

    # A relative output_dir starts at the checkout, whatever directory the launch came from.
    (repo / "examples").mkdir()
    (repo / "examples" / "mine.yaml").write_text("output_dir: ../runs/x\n", encoding="utf-8")
    edited = BuiltinExample(relative_path="examples/mine.yaml")
    (root / "work" / "deeper").mkdir()
    assert BindMount(host_path=root / "runs/x", container_path=Path("/runs/x")) in (
        _output_dir_plan(root / "work" / "deeper", None, config=edited, repo=LocalRepo(path=repo)).mounts
    )


def test_a_covered_output_dir_leaves_the_plan_alone(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    repo, work = _make_fake_halo_repo(root / "halo"), root / "work"
    work.mkdir()
    checkout = BindMount(host_path=repo, container_path=Path("/workspace"))
    checkpoints = BindMount(host_path=work / "checkpoints", container_path=Path("/workspace/checkpoints"))
    config = BindMount(host_path=work / "run.yaml", container_path=work / "run.yaml", read_only=True)
    scratch = ScratchVolume(mount_point=root / "scratch", available_bytes=10**12, filesystem_type="xfs")
    scratch_mount = BindMount(host_path=scratch.mount_point, container_path=scratch.mount_point)

    assert _output_dir_plan(repo, "checkpoints/run-%Y").mounts == (checkout,)
    assert _output_dir_plan(repo, "/workspace/checkpoints/run").mounts == (checkout,)
    assert _output_dir_plan(repo, f"{root}/scratch/run", scratch=scratch).mounts == (checkout, scratch_mount)
    assert _output_dir_plan(work, f"{root}/scratch/%Y", scratch=scratch).mounts == (scratch_mount, config)
    for relative in ("checkpoints/run", "checkpoints/run-%Y", "checkpoints/sft/run"):
        assert _output_dir_plan(work, relative).mounts == (config, checkpoints)
    run = BindMount(host_path=work / "checkpoints/run", container_path=work / "checkpoints/run")
    hyphen = _output_dir_plan(work, None, override("output-dir", "checkpoints/run"))
    assert hyphen.mounts == (config, run)
    assert hyphen.argv[-1] == f"--output_dir={work}/checkpoints/run"
    data = BindMount(host_path=root / "data", container_path=Path("/data"))
    assert _output_dir_plan(repo, "/data/run-%Y", mounts=(data,)).mounts == (checkout, data)


def test_a_remote_launch_needs_a_mount_for_its_output_dir(tmp_path: Path) -> None:
    """The client cannot see a remote engine's directories, so the mount has to come from the user."""
    root = tmp_path.resolve()
    repo, work = _make_fake_halo_repo(root / "halo"), root / "work"
    work.mkdir()
    shipped = example("examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml")

    for cwd, output_dir, config, hint in (
        (work, None, shipped, "--mount HOST_DIR:/workspace/checkpoints."),
        (work, "checkpoints/sft", None, "--mount HOST_DIR:/workspace/checkpoints."),
        (repo, "/data/run-%Y", None, "--mount HOST_DIR:/data."),
        # A mount there would hide the image's code.
        (work, "run-%Y", None, "Give output_dir a subdirectory of its own"),
    ):
        with pytest.raises(InvalidRequestError, match="No writable mount covers output_dir") as refused:
            _output_dir_plan(cwd, output_dir, config=config, is_remote_engine=True)
        assert hint in (refused.value.detail.hint or "")

    # A detached container stays after the run, so its checkpoints can still be copied out.
    detached = _output_dir_plan(work, None, config=shipped, is_remote_engine=True, detach=True)
    assert detached.mounts == () and "--rm" not in detached.argv
    assert [warning for warning in detached.warnings if "No writable mount covers output_dir checkpoints" in warning]

    named = BindMount(host_path=Path("/srv/runs"), container_path=Path("/workspace/checkpoints"))
    covered = _output_dir_plan(
        work, None, config=shipped, is_remote_engine=True, mounts=(named,), write_staged_file=True
    )
    assert covered.mounts == (named,)
    run = BindMount(host_path=Path("/srv/sft"), container_path=Path("/workspace/checkpoints/sft"))
    assert run in _output_dir_plan(work, "checkpoints/sft/%Y", is_remote_engine=True, mounts=(run,)).mounts
    assert not [warning for warning in covered.warnings if "No writable mount covers" in warning]


def test_an_output_dir_whose_mount_is_too_broad_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path.resolve()
    repo, work = _make_fake_halo_repo(root / "halo"), root / "home/work"
    work.mkdir(parents=True)
    (root / "system").symlink_to("/usr")
    monkeypatch.setenv("HOME", str(root / "home"))
    for cwd, refused, directory in (
        (repo, "/tmp/run-%Y", "/tmp"),
        (repo, "/usr/run", "/usr/run"),
        (repo, f"{root}/system/run", "/usr/run"),
        (repo, "../run", "/run"),
        # The container runs as root, and a home directory holds keys.
        (repo, "~/run-%Y", f"{root}/home"),
        (work, "../run-%Y", f"{root}/home"),
        (work, f"{root}/run-%Y", f"{root}"),
        # A mount over /workspace would hide the image's code.
        (work, "/workspace/run-%Y", "/workspace"),
    ):
        with pytest.raises(InvalidRequestError, match=f"Refusing to bind-mount {directory} for output_dir "):
            _output_dir_plan(cwd, refused)


def test_an_output_dir_override_wins_over_the_config_in_every_spelling(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    work = root / "work"
    work.mkdir()
    for key, value, passed in (
        ("output_dir", f"{root}/disk/run", f"{root}/disk/run"),
        ("output_dir", "other", f"{work}/other"),
        ("output-dir", "other", f"{work}/other"),
        ("output_dir", 7, f"{work}/7"),
    ):
        plan = _output_dir_plan(work, "runs/sft", ConfigOverride(key=key, value=value))
        assert [arg for arg in plan.argv if arg.startswith(("--output_dir", "--output-dir"))] == [
            f"--output_dir={passed}"
        ]
        assert plan.mounts[-1] == BindMount(host_path=Path(passed), container_path=Path(passed))

    # The trainer refuses a repeated override, so both have to reach it.
    twice = _output_dir_plan(work, None, override("output_dir", f"{root}/disk/a"), override("output-dir", "b"))
    assert twice.argv[-2:] == (f"--output_dir={root}/disk/a", f"--output_dir={work}/b")


def test_a_mount_of_your_own_replaces_the_automatic_one(tmp_path: Path) -> None:
    """Docker refuses two mounts at one container path."""
    root = tmp_path.resolve()
    work = root / "work"
    work.mkdir()
    config = BindMount(host_path=work / "run.yaml", container_path=work / "run.yaml", read_only=True)
    data = BindMount(host_path=root / "disk", container_path=Path("/data"))
    checkpoints = BindMount(host_path=root / "disk", container_path=Path("/workspace/checkpoints"))
    assert _output_dir_plan(work, "/data/run-%Y", mounts=(data,)).mounts == (config, data)
    assert _output_dir_plan(work, "checkpoints/run", mounts=(checkpoints,)).mounts == (config, checkpoints)


def test_an_output_dir_under_a_read_only_mount_gets_a_writable_one(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    repo, work = _make_fake_halo_repo(root / "halo"), root / "work"
    work.mkdir()
    data = BindMount(host_path=root / "data", container_path=root / "data", read_only=True)
    run = BindMount(host_path=root / "data/run", container_path=root / "data/run")
    whole = BindMount(host_path=root, container_path=root)
    for cwd in (repo, work):
        assert _output_dir_plan(cwd, f"{root}/data/run", mounts=(data,)).mounts[1:] == (data, run)
        assert _output_dir_plan(cwd, f"{root}/data/run", mounts=(whole, data)).mounts[1:] == (whole, data, run)
        # The mount point itself is taken, and the trainer fails on it at startup.
        assert _output_dir_plan(cwd, f"{root}/data", mounts=(data,)).mounts[1:] == (data,)


def test_an_output_dir_in_shared_memory_needs_no_mount_with_gpus(tmp_path: Path) -> None:
    repo = _make_fake_halo_repo(tmp_path.resolve() / "halo")
    checkout = BindMount(host_path=repo, container_path=Path("/workspace"))
    plan = _output_dir_plan(repo, "/dev/shm/run")
    assert plan.mounts == (checkout,) and "--ipc=host" in plan.argv
    with pytest.raises(InvalidRequestError, match="Refusing to bind-mount /dev/shm/run"):
        _output_dir_plan(repo, "/dev/shm/run", gpus=CpuOnly())


def test_an_output_dir_that_cannot_be_created_is_named(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    repo = _make_fake_halo_repo(root / "halo")
    (root / "file").touch()
    with pytest.raises(InvalidRequestError, match=f"Cannot create {root}/file/run for output_dir"):
        _output_dir_plan(repo, f"{root}/file/run", write_staged_file=True)
