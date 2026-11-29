"""Command execution engine and live :class:`JobHandle` for detached runs."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

from whitehalo.docker_api import DockerEngineClient
from whitehalo.errors import DockerApiError, DockerNotInstalledError, ErrorCode, ExitCode, WhitehaloError
from whitehalo.types import (
    CommandPlan,
    ContainerId,
    ContainerStatus,
    ExecutionMode,
    JobSnapshot,
    RunResult,
)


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
) -> int:
    if not stream_to_stderr:
        return subprocess.run(argv, cwd=cwd, env=env, check=False).returncode
    if _stderr_has_fd():
        return subprocess.run(argv, cwd=cwd, env=env, stdout=sys.stderr, check=False).returncode
    completed = subprocess.run(argv, cwd=cwd, env=env, stdout=subprocess.PIPE, text=True, check=False)
    if completed.stdout:
        sys.stderr.write(completed.stdout)
    return completed.returncode


_CLI_CONTROL_ENV_VARS = frozenset(
    {
        "DOCKER_HOST",
        "DOCKER_CONTEXT",
        "DOCKER_TLS_VERIFY",
        "DOCKER_CERT_PATH",
        "CONTAINER_HOST",
        "PATH",
    }
)


def _prepare_container_exec(
    plan: CommandPlan,
    docker_client: DockerEngineClient | None,
) -> tuple[list[str], dict[str, str] | None, Path | None]:
    """Pass user ``--env`` secrets via a temporary ``0600`` ``--env-file`` so they neither appear in argv nor clobber CLI control env."""
    cli_env = docker_client.cli_env() if docker_client is not None else None
    if not plan.redacted_env_names:
        return list(plan.argv), cli_env, None

    secret_names = frozenset(plan.redacted_env_names)
    secret_entries = [entry for entry in plan.env if entry.name in secret_names]
    file_entries = [entry for entry in secret_entries if "\n" not in entry.value and "\r" not in entry.value]
    multiline_entries = {entry.name: entry.value for entry in secret_entries if entry not in file_entries}

    tmp_env_path: Path | None = None
    file_names = frozenset(entry.name for entry in file_entries)
    if file_entries:
        fd, tmp_name = tempfile.mkstemp(prefix="whitehalo-env-", suffix=".env")
        tmp_env_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                for entry in file_entries:
                    handle.write(f"{entry.name}={entry.value}\n")
        except BaseException:
            tmp_env_path.unlink(missing_ok=True)
            raise

    exec_argv: list[str] = []
    inserted_env_file = False
    idx = 0
    raw_argv = plan.argv
    while idx < len(raw_argv):
        if raw_argv[idx] == "-e" and idx + 1 < len(raw_argv):
            var_name = raw_argv[idx + 1]
            if var_name in file_names:
                if tmp_env_path is not None and not inserted_env_file:
                    exec_argv.extend(["--env-file", str(tmp_env_path)])
                    inserted_env_file = True
                idx += 2
                continue
            if var_name in multiline_entries:
                val = multiline_entries[var_name]
                if var_name in _CLI_CONTROL_ENV_VARS:
                    exec_argv.extend(["-e", f"{var_name}={val}"])
                else:
                    if cli_env is None:
                        cli_env = dict(os.environ)
                    cli_env[var_name] = val
                    exec_argv.extend(["-e", var_name])
                idx += 2
                continue
        exec_argv.append(raw_argv[idx])
        idx += 1

    return exec_argv, cli_env, tmp_env_path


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
        exec_argv, cli_env, tmp_env_path = _prepare_container_exec(plan, docker_client)
        try:
            if detach:
                try:
                    completed = subprocess.run(
                        exec_argv,
                        capture_output=True,
                        text=True,
                        env=cli_env,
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
                rc = _run_foreground(exec_argv, cwd=None, env=cli_env, stream_to_stderr=stream_to_stderr)
            except FileNotFoundError as exc:
                raise DockerNotInstalledError(f"Container CLI `{plan.argv[0]}` not found on PATH.") from exc
            except OSError as exc:
                raise DockerApiError(f"Failed to start `{plan.argv[0]}`: {exc}") from exc
            return RunResult(mode=plan.mode, returncode=rc, plan=safe_plan, dry_run=False)
        finally:
            if tmp_env_path is not None:
                tmp_env_path.unlink(missing_ok=True)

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
        )
    except OSError as exc:
        raise WhitehaloError(
            ErrorCode.COMMAND_FAILED,
            ExitCode.RUNTIME_FAILED,
            f"Failed to execute in-container command: {exc}",
        ) from exc
    return RunResult(mode=plan.mode, returncode=rc_local, plan=safe_plan, dry_run=False)
