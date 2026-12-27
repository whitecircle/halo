"""The trainer's side of the program runner: a session that sends Requests through a backend's sandbox and reads the
Replies as verdicts. A backend supplies :meth:`RunnerSession.exchange`."""

import os
import signal
from abc import abstractmethod
from dataclasses import dataclass

from halo.environments.sandbox.base import SANDBOX_DEFAULT_TIMEOUT, SandboxSession
from halo.environments.sandbox.languages import INTERPRETER_PLACEHOLDER, LanguageSpec, require_language, utf8_encodable
from halo.environments.sandbox.limits import TAMPERED_WORKDIR_RETURNCODE, ProgramLimits, build_program_env
from halo.environments.sandbox.results import (
    COMMAND_NOT_FOUND_RETURNCODE,
    SandboxInfraError,
    SandboxResult,
    compile_failure_verdict,
    compile_limit_verdict,
)
from halo.environments.sandbox.runner_messages import (
    Command,
    FileContent,
    FileList,
    ListFiles,
    Outcome,
    ProgramRan,
    ReadFile,
    Reply,
    Request,
    Reset,
    RunProgram,
    SourceFile,
    Tampered,
    WriteFile,
    decode,
)
from halo.environments.sandbox.workspace import PreparedEntry, SessionPathError

# Seconds a call may take beyond the program's own time limits: transport and the runner's start.
EXCHANGE_OVERHEAD_SECONDS = 30.0
# The users programs run as, within the 16 bits a user-namespaced container maps.
SESSION_UIDS = range(20_000, 60_000)
LOST_FILES = "the sandbox was replaced and the files this session wrote are gone"


def decode_reply(text: str) -> Reply:
    try:
        reply = decode(text)
    except (ValueError, KeyError, TypeError) as error:
        raise SandboxInfraError("sandbox runner returned malformed output") from error
    if not isinstance(reply, Reply):
        raise SandboxInfraError("sandbox runner returned malformed output")
    return reply


@dataclass(frozen=True)
class Program:
    language: str
    code: str
    files: tuple[SourceFile, ...]


@dataclass(frozen=True)
class Build:
    program: Program
    # None once the program is built and runnable.
    verdict: SandboxResult | None


class RunnerSession(SandboxSession):
    """A working directory in a sandbox. A compiled program is built once and rebuilt only when its language, source
    or files change, or when the sandbox lost the directory. A session whose written files went with a lost directory
    raises :class:`SandboxInfraError` from then on."""

    def __init__(self, workdir: str, *, uid: int, limits: ProgramLimits, interpreter: str):
        self.workdir = workdir
        self.uid = uid
        self.limits = limits
        self.interpreter = interpreter
        self._build: Build | None = None
        self._prepared: list[PreparedEntry] | None = None
        # write_file's inputs by normalized path, as the prepared tree keys them, which a reset writes again: no
        # prepare does.
        self._inputs: dict[str, str] = {}
        self._reset_pending = False
        self._wrote_files = False
        self._lost_files = False

    @abstractmethod
    def exchange(self, request: Request, *, deadline: float) -> Reply:
        """Run the runner on ``request`` in this session's sandbox. Raises :class:`SandboxInfraError` when the
        sandbox, the transport or the runner fails."""

    def run(
        self,
        code: str,
        *,
        stdin: str = "",
        timeout: float = SANDBOX_DEFAULT_TIMEOUT,
        language: str = "python",
        files: dict[str, str] | None = None,
    ) -> SandboxResult:
        try:
            spec = require_language(language)
        except ValueError as error:
            return SandboxResult(error=str(error))
        files = files or {}
        refused = self.refused_auxiliary_file(files)
        if refused is not None:
            return refused

        auxiliary = tuple(SourceFile(name, utf8_encodable(content)) for name, content in sorted(files.items()))
        program = Program(spec.name, code, auxiliary)
        built = spec.is_compiled and self._build is not None and self._build.program == program
        if built and self._build.verdict is not None:
            return self._build.verdict
        if not built:
            self._build = None

        operation = RunProgram(
            sources=[*auxiliary, SourceFile(spec.source_name, utf8_encodable(code))],
            stdin=utf8_encodable(stdin),
            env=build_program_env(self.workdir),
            run=Command(self._run_argv(spec), timeout, self.limits.for_run(spec, timeout)),
            build=self._build_command(spec),
            build_requested=not built,
        )
        deadline = EXCHANGE_OVERHEAD_SECONDS + timeout + (self.limits.compile_timeout if spec.is_compiled else 0)
        try:
            result = self._send(operation, deadline=deadline)
        except SandboxInfraError as error:
            return SandboxResult(error=str(error))
        if isinstance(result, Tampered):
            self._build = None
            return SandboxResult(
                stderr=f"working directory tampered: {result.reason}", returncode=TAMPERED_WORKDIR_RETURNCODE
            )
        return self._verdict(result, spec, program)

    def reset_to_prepared(self) -> None:
        self._reset_pending = self._prepared is not None

    def write_file(self, path: str, content: str) -> None:
        self.reject_unsafe_path(path)
        self._build = None
        content = utf8_encodable(content)
        result = self._send(WriteFile(SourceFile(path, content)))
        self._prepared = None
        if isinstance(result, Tampered):
            raise SessionPathError(result.reason)
        self._inputs[os.path.normpath(path)] = content
        self._wrote_files = True

    def read_file(self, path: str) -> str | None:
        self.reject_unsafe_path(path)
        result = self._send(ReadFile(path))
        return result.content if isinstance(result, FileContent) else None

    def list_files(self) -> list[str]:
        result = self._send(ListFiles())
        return result.names if isinstance(result, FileList) else []

    def directory_lost(self) -> None:
        """The sandbox no longer has this session's directory."""
        self._build = None
        self._prepared = None
        self._lost_files = self._wrote_files

    def raise_if_files_lost(self) -> None:
        if self._lost_files:
            raise SandboxInfraError(LOST_FILES)

    def _send(self, operation, *, deadline: float = EXCHANGE_OVERHEAD_SECONDS):
        self.raise_if_files_lost()
        reset = None
        if self._reset_pending:
            reset = Reset(self._prepared, [SourceFile(path, content) for path, content in self._inputs.items()])
        request = Request(workdir=self.workdir, uid=self.uid, closed_workdirs=[], reset=reset, operation=operation)
        reply = self.exchange(request, deadline=deadline)
        self._reset_pending = False
        if reply.reset_changed:
            self._build = None
        if reply.new_workspace:
            self.directory_lost()
            self.raise_if_files_lost()
        return reply.result

    def _run_argv(self, spec: LanguageSpec) -> list[str]:
        return [self.interpreter if token == INTERPRETER_PLACEHOLDER else token for token in spec.run_argv]

    def _build_command(self, spec: LanguageSpec) -> Command | None:
        if not spec.is_compiled:
            return None
        return Command(list(spec.compile_argv), self.limits.compile_timeout, self.limits.for_build())

    def _verdict(self, ran: ProgramRan, spec: LanguageSpec, program: Program) -> SandboxResult:
        if ran.build is not None:
            build_verdict = self._build_verdict(ran.build, spec)
            self._build = Build(program, build_verdict)
            if build_verdict is not None:
                return build_verdict
        if ran.build is not None or not spec.is_compiled:
            self._prepared = ran.prepared
        return SandboxResult(
            stdout=ran.run.stdout,
            stderr=ran.run.stderr,
            returncode=ran.run.returncode,
            timed_out=ran.run.timed_out or ran.run.returncode == -signal.SIGXCPU,
        )

    def _build_verdict(self, build: Outcome, spec: LanguageSpec) -> SandboxResult | None:
        """``None`` when the program was built. A missing compiler is the backend's fault, not the program's."""
        if build.timed_out:
            return compile_limit_verdict(f"compilation timed out after {self.limits.compile_timeout:g} s")
        if build.returncode == COMMAND_NOT_FOUND_RETURNCODE:
            return SandboxResult(error=f"compiler not found: {spec.compile_argv[0]!r}", stderr=build.stderr.strip())
        if build.returncode != 0:
            return compile_failure_verdict(build.stderr, build.stdout, build.returncode)
        return None


class SandboxGone(SandboxInfraError):
    """The service no longer has the sandbox: it expired while idle, or a delete removed it."""


class OwnSandboxSession(RunnerSession):
    """One sandbox, created on first use. If the service removed it, the next call creates another: a session that only
    ran programs continues with an empty directory, and one that had written files raises from then on."""

    def __init__(self, executor, workdir: str, *, uid: int):
        super().__init__(workdir, uid=uid, limits=executor.limits, interpreter=executor.interpreter)
        self.executor = executor
        self._sandbox = None
        self._holds_slot = False

    @abstractmethod
    def call_runner(self, sandbox, request: Request, *, deadline: float) -> Reply:
        """Run the runner on ``request`` in ``sandbox``. Raises :class:`SandboxGone` when the service no longer has it,
        :class:`SandboxInfraError` on any other failure."""

    def exchange(self, request: Request, *, deadline: float) -> Reply:
        sandbox = self._current_sandbox()
        try:
            return self.call_runner(sandbox, request, deadline=deadline)
        except SandboxGone:
            self.executor.forget_sandbox(sandbox)
            self._sandbox = None
            self.directory_lost()
            raise
        except SandboxInfraError:
            # The sandbox may still hold the program: the next call gets a new one.
            self.executor.delete_sandbox(sandbox)
            self._sandbox = None
            self.directory_lost()
            raise

    def read_file(self, path: str) -> str | None:
        self.reject_unsafe_path(path)
        self.raise_if_files_lost()
        if self._sandbox is None:
            return None
        return super().read_file(path)

    def list_files(self) -> list[str]:
        self.raise_if_files_lost()
        if self._sandbox is None:
            return []
        return super().list_files()

    def close(self) -> None:
        """Delete the sandbox and free its slot. Idempotent; never raises."""
        if self._sandbox is not None:
            self.executor.delete_sandbox(self._sandbox)
            self._sandbox = None
        if self._holds_slot:
            self._holds_slot = False
            self.executor.slots.release()

    def _current_sandbox(self):
        if self._sandbox is not None:
            return self._sandbox
        if not self._holds_slot:
            self.executor.take_slot()
            self._holds_slot = True
        try:
            self._sandbox = self.executor.create_sandbox()
        except BaseException:
            self._holds_slot = False
            self.executor.slots.release()
            raise
        return self._sandbox
