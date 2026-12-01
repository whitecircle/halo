"""Command execution engine and live :class:`JobHandle` for detached runs."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile

from whitehalo.docker_api import DockerEngineClient
from whitehalo.errors import (
    DockerApiError,
    DockerNotInstalledError,
    ErrorCode,
    ExitCode,
    InvalidRequestError,
    WhitehaloError,
)
from whitehalo.types import (
    CommandPlan,
    ContainerId,
    ContainerStatus,
    EnvEntry,
    ExecutionMode,
    JobSnapshot,
    RunResult,
)

# Name families the docker and podman clients read from their own environment.
_CLIENT_ENV_PREFIXES = ("DOCKER_", "CONTAINER_", "CONTAINERS_", "XDG_", "LD_", "DYLD_")


def _signal_process_group(proc: subprocess.Popen[bytes], sig: int) -> None:
    """Signal the detached process group on POSIX (killing torchrun and its worker ranks), else the process."""
    killpg = getattr(os, "killpg", None)
    if callable(killpg) and os.name == "posix":
        try:
            killpg(proc.pid, sig)
            return
        except ProcessLookupError:
            return
        except OSError:
            pass
    if sig == getattr(signal, "SIGKILL", -1):
        proc.kill()
    else:
        proc.terminate()


class JobHandle:
    """Live handle for a detached Docker/Podman container or in-container background process group."""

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
        """Container ID when running in :attr:`ExecutionMode.DOCKER` or :attr:`ExecutionMode.PODMAN`."""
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
        """Retrieve logs from a container via the Engine API."""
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
        """Gracefully stop the running container or in-container process group (including torchrun workers)."""
        if self._container_id is not None and self._docker_client is not None:
            self._docker_client.stop_container(self._container_id, timeout_seconds=timeout_seconds)
            return
        if self._process is not None and self._process.poll() is None:
            _signal_process_group(self._process, signal.SIGTERM)
            try:
                self._process.wait(timeout=timeout_seconds)
            except subprocess.TimeoutExpired:
                _signal_process_group(self._process, getattr(signal, "SIGKILL", signal.SIGTERM))
                self._process.wait()

    def __repr__(self) -> str:
        ident = self._container_id.value if self._container_id is not None else f"pid={self.pid}"
        return f"JobHandle(mode={self.mode.value!r}, id={ident!r}, name={self._name!r})"


def _merged_local_env(plan: CommandPlan) -> dict[str, str]:
    merged = dict(os.environ)
    for entry in plan.env:
        merged[entry.name] = entry.value
    return merged


def _stderr_has_fd() -> bool:
    try:
        sys.stderr.fileno()
    except (AttributeError, OSError, ValueError):
        return False
    return True


def _run_foreground(
    argv: list[str],
    *,
    cwd: str | None,
    env: dict[str, str] | None,
    stream_to_stderr: bool,
    pass_fds: tuple[int, ...],
) -> int:
    if not stream_to_stderr:
        return subprocess.run(argv, cwd=cwd, env=env, pass_fds=pass_fds, check=False).returncode
    if _stderr_has_fd():
        return subprocess.run(argv, cwd=cwd, env=env, stdout=sys.stderr, pass_fds=pass_fds, check=False).returncode
    completed = subprocess.run(
        argv, cwd=cwd, env=env, stdout=subprocess.PIPE, text=True, pass_fds=pass_fds, check=False
    )
    if completed.stdout:
        sys.stderr.write(completed.stdout)
    return completed.returncode


def _options_end(plan: CommandPlan) -> int:
    """Return where a container plan's options end: at the ``-w <working_dir> <image>`` the planner puts last."""
    image = plan.image.full_name if plan.image is not None else None
    for idx in range(len(plan.argv) - 2):
        if plan.argv[idx : idx + 3] == ("-w", plan.working_dir.as_posix(), image):
            return idx
    raise InvalidRequestError(
        "Container plan argv has no `-w <working_dir> <image>` sequence, so its options cannot be told apart "
        "from the container's own command.",
        hint="Build container plans with plan_launch, plan_run or plan_shell.",
    )


def _open_env_file(entries: list[EnvEntry]) -> int:
    """Return a descriptor, at offset 0, of an unnamed ``0600`` file holding ``NAME=VALUE`` lines."""
    with tempfile.TemporaryFile() as handle:
        handle.write("".join(f"{entry.name}={entry.value}\n" for entry in entries).encode("utf-8"))
        handle.flush()
        handle.seek(0)
        return os.dup(handle.fileno())


def _prepare_container_exec(
    plan: CommandPlan,
    docker_client: DockerEngineClient | None,
) -> tuple[list[str], dict[str, str], int | None]:
    """Return the argv, CLI environment and env-file descriptor that carry user ``--env`` values outside argv.

    Single-line values go in an unnamed file the CLI opens as ``/dev/fd/N``, so no signal can leave it on disk.
    Docker's env-file format ends a value at a newline, so a multi-line value goes in the CLI's own environment for
    its ``-e NAME``, and raises :class:`InvalidRequestError` where that would change how the CLI itself runs.
    """
    cli_env = docker_client.cli_env() if docker_client is not None else dict(os.environ)
    if not plan.redacted_env_names:
        return list(plan.argv), cli_env, None

    names = frozenset(plan.redacted_env_names)
    values = {entry.name: entry.value for entry in plan.env if entry.name in names}
    multiline = {name for name, value in values.items() if "\n" in value or "\r" in value}
    for name in sorted(multiline):
        if name.startswith(_CLIENT_ENV_PREFIXES) or cli_env.get(name, values[name]) != values[name]:
            raise InvalidRequestError(
                f"--env {name} has a multi-line value, which reaches the container only through the `{plan.argv[0]}` "
                f"CLI's own environment, where setting {name} could change how that CLI runs.",
                hint="Write the value to a file, mount it with --mount HOST:CONTAINER:ro and read it from there.",
            )
        cli_env[name] = values[name]

    options_end = _options_end(plan)
    file_names = names - multiline
    exec_argv: list[str] = []
    idx = 0
    while idx < options_end:
        if plan.argv[idx] == "-e" and plan.argv[idx + 1] in file_names:
            idx += 2
            continue
        exec_argv.append(plan.argv[idx])
        idx += 1
    env_fd = None
    if file_names:
        env_fd = _open_env_file([entry for entry in plan.env if entry.name in file_names])
        exec_argv.extend(["--env-file", f"/dev/fd/{env_fd}"])
    exec_argv.extend(plan.argv[options_end:])
    return exec_argv, cli_env, env_fd


def execute_plan(
    plan: CommandPlan,
    *,
    detach: bool,
    dry_run: bool,
    docker_client: DockerEngineClient | None = None,
    name: str | None = None,
    stream_to_stderr: bool = False,
) -> RunResult | JobHandle:
    """Execute a :class:`CommandPlan` in Docker, Podman, or in-container mode."""
    safe_plan = plan.redacted()
    if dry_run:
        return RunResult(mode=plan.mode, returncode=0, plan=safe_plan, dry_run=True)

    if plan.mode in (ExecutionMode.DOCKER, ExecutionMode.PODMAN):
        exec_argv, cli_env, env_fd = _prepare_container_exec(plan, docker_client)
        pass_fds = () if env_fd is None else (env_fd,)
        try:
            if detach:
                try:
                    completed = subprocess.run(
                        exec_argv,
                        capture_output=True,
                        text=True,
                        env=cli_env,
                        pass_fds=pass_fds,
                        check=False,
                    )
                except FileNotFoundError as exc:
                    raise DockerNotInstalledError(f"Container CLI `{plan.argv[0]}` not found on PATH.") from exc
                except OSError as exc:
                    raise DockerApiError(f"Failed to start `{plan.argv[0]}`: {exc}") from exc
                if completed.returncode != 0:
                    detail = completed.stderr.strip() or completed.stdout.strip() or f"{plan.mode.value} run -d failed"
                    raise DockerApiError(f"Failed to start detached Halo container: {detail}")
                lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
                if not lines:
                    raise DockerApiError(f"`{plan.mode.value} run -d` returned an empty container ID.")
                return JobHandle(
                    plan=safe_plan,
                    container_id=ContainerId(value=lines[-1][:12]),
                    name=name,
                    docker_client=docker_client,
                )

            try:
                rc = _run_foreground(
                    exec_argv, cwd=None, env=cli_env, stream_to_stderr=stream_to_stderr, pass_fds=pass_fds
                )
            except FileNotFoundError as exc:
                raise DockerNotInstalledError(f"Container CLI `{plan.argv[0]}` not found on PATH.") from exc
            except OSError as exc:
                raise DockerApiError(f"Failed to start `{plan.argv[0]}`: {exc}") from exc
            return RunResult(mode=plan.mode, returncode=rc, plan=safe_plan, dry_run=False)
        finally:
            if env_fd is not None:
                os.close(env_fd)

    env = _merged_local_env(plan)
    if detach:
        try:
            proc = subprocess.Popen(
                list(plan.argv),
                cwd=str(plan.working_dir),
                env=env,
                start_new_session=os.name == "posix",
            )
        except OSError as exc:
            raise WhitehaloError(
                ErrorCode.COMMAND_FAILED,
                ExitCode.RUNTIME_FAILED,
                f"Failed to start in-container process: {exc}",
            ) from exc
        return JobHandle(plan=safe_plan, name=name, process=proc)

    try:
        rc_local = _run_foreground(
            list(plan.argv),
            cwd=str(plan.working_dir),
            env=env,
            stream_to_stderr=stream_to_stderr,
            pass_fds=(),
        )
    except OSError as exc:
        raise WhitehaloError(
            ErrorCode.COMMAND_FAILED,
            ExitCode.RUNTIME_FAILED,
            f"Failed to execute in-container command: {exc}",
        ) from exc
    return RunResult(mode=plan.mode, returncode=rc_local, plan=safe_plan, dry_run=False)
