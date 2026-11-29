"""Command execution engine and live :class:`JobHandle` for detached runs."""

from __future__ import annotations

import os
import subprocess
import sys

from whitehalo.docker_api import DockerEngineClient
from whitehalo.errors import DockerApiError, ErrorCode, ExitCode, WhitehaloError
from whitehalo.types import (
    CommandPlan,
    ContainerId,
    ContainerStatus,
    ExecutionMode,
    JobSnapshot,
    RunResult,
)


class JobHandle:
    """Live handle for a detached Docker container or in-container background process."""

    def __init__(
        self,
        *,
        plan: CommandPlan,
        container_id: ContainerId | None = None,
        name: str | None = None,
        docker_client: DockerEngineClient | None = None,
        process: subprocess.Popen[bytes] | None = None,
    ) -> None:
        self._plan = plan
        self._container_id = container_id
        self._name = name
        self._docker_client = docker_client
        self._process = process

    @property
    def mode(self) -> ExecutionMode:
        """Execution mode that spawned this job."""
        return self._plan.mode

    @property
    def plan(self) -> CommandPlan:
        """The :class:`CommandPlan` that started this job."""
        return self._plan

    @property
    def container_id(self) -> ContainerId | None:
        """Docker container ID when running in :attr:`ExecutionMode.DOCKER`."""
        return self._container_id

    @property
    def pid(self) -> int | None:
        """OS process ID when running detached inside a container."""
        return self._process.pid if self._process is not None else None

    @property
    def name(self) -> str | None:
        """Optional container name."""
        return self._name

    def snapshot(self) -> JobSnapshot:
        """Fetch a point-in-time serializable :class:`JobSnapshot`."""
        if self._container_id is not None and self._docker_client is not None:
            return self._docker_client.inspect_container(self._container_id)
        if self._process is not None:
            polled = self._process.poll()
            status = ContainerStatus.RUNNING if polled is None else ContainerStatus.EXITED
            return JobSnapshot(
                mode=ExecutionMode.CONTAINER,
                container_id=None,
                pid=self._process.pid,
                name=self._name,
                status=status,
                exit_code=polled,
                image=None,
            )
        return JobSnapshot(
            mode=self._plan.mode,
            container_id=self._container_id,
            pid=None,
            name=self._name,
            status=ContainerStatus.UNKNOWN,
            exit_code=None,
            image=self._plan.image.full_name if self._plan.image is not None else None,
        )

    def status(self) -> ContainerStatus:
        """Current normalized :class:`ContainerStatus`."""
        return self.snapshot().status

    def is_running(self) -> bool:
        """Return ``True`` while the detached job is actively running."""
        return self.status() is ContainerStatus.RUNNING

    def logs(self, *, tail: int | None = None) -> str:
        """Retrieve logs from a Docker container via the Engine API."""
        if self._container_id is not None and self._docker_client is not None:
            return self._docker_client.container_logs(self._container_id, tail=tail)
        return ""

    def wait(self, *, timeout_seconds: float | None = None) -> int:
        """Wait for the job to terminate and return its exit code."""
        if self._container_id is not None and self._docker_client is not None:
            return self._docker_client.wait_container(self._container_id, timeout_seconds=timeout_seconds)
        if self._process is not None:
            return self._process.wait(timeout=timeout_seconds)
        return 0

    def stop(self, *, timeout_seconds: int = 10) -> None:
        """Gracefully stop the running container or background process."""
        if self._container_id is not None and self._docker_client is not None:
            self._docker_client.stop_container(self._container_id, timeout_seconds=timeout_seconds)
            return
        if self._process is not None and self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=timeout_seconds)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()

    def __repr__(self) -> str:
        ident = self._container_id.value if self._container_id is not None else f"pid={self.pid}"
        return f"JobHandle(mode={self.mode.value!r}, id={ident!r}, name={self._name!r})"


def _merged_local_env(plan: CommandPlan) -> dict[str, str]:
    merged = dict(os.environ)
    for entry in plan.env:
        merged[entry.name] = entry.value
    return merged


def execute_plan(
    plan: CommandPlan,
    *,
    detach: bool,
    dry_run: bool,
    docker_client: DockerEngineClient | None = None,
    name: str | None = None,
    stream_to_stderr: bool = False,
) -> RunResult | JobHandle:
    """Execute a :class:`CommandPlan` in Docker or in-container mode."""
    if dry_run:
        return RunResult(mode=plan.mode, returncode=0, plan=plan, dry_run=True)

    if plan.mode in (ExecutionMode.DOCKER, ExecutionMode.PODMAN):
        if detach:
            completed = subprocess.run(
                list(plan.argv),
                capture_output=True,
                text=True,
                check=False,
            )
            if completed.returncode != 0:
                detail = completed.stderr.strip() or completed.stdout.strip() or f"{plan.mode.value} run -d failed"
                raise DockerApiError(f"Failed to start detached Halo container: {detail}")
            raw_id = completed.stdout.strip().splitlines()[-1].strip()
            if not raw_id:
                raise DockerApiError(f"`{plan.mode.value} run -d` returned an empty container ID.")
            return JobHandle(
                plan=plan,
                container_id=ContainerId(value=raw_id[:12]),
                name=name,
                docker_client=docker_client,
            )

        out_stream = sys.stderr if stream_to_stderr else None
        completed_fg = subprocess.run(list(plan.argv), stdout=out_stream, check=False)
        return RunResult(mode=plan.mode, returncode=completed_fg.returncode, plan=plan, dry_run=False)

    env = _merged_local_env(plan)
    if detach:
        try:
            proc = subprocess.Popen(list(plan.argv), cwd=str(plan.working_dir), env=env)
        except OSError as exc:
            raise WhitehaloError(
                ErrorCode.COMMAND_FAILED,
                ExitCode.RUNTIME_FAILED,
                f"Failed to start in-container process: {exc}",
            ) from exc
        return JobHandle(plan=plan, name=name, process=proc)

    out_stream = sys.stderr if stream_to_stderr else None
    try:
        completed_local = subprocess.run(
            list(plan.argv),
            cwd=str(plan.working_dir),
            env=env,
            stdout=out_stream,
            check=False,
        )
    except OSError as exc:
        raise WhitehaloError(
            ErrorCode.COMMAND_FAILED,
            ExitCode.RUNTIME_FAILED,
            f"Failed to execute in-container command: {exc}",
        ) from exc
    return RunResult(mode=plan.mode, returncode=completed_local.returncode, plan=plan, dry_run=False)
