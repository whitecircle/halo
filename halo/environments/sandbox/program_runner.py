"""The half of the Modal, Baseten and Daytona backends that runs inside the sandbox. It is started as root once per
call, reads one Request, and writes one Reply.

Each session has its own directory and its own user. A program runs as that user, so it cannot signal the runner or
reach another session, and every process of that user is killed when the run ends."""

import errno
import functools
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

from halo.environments.sandbox.limits import apply_limits
from halo.environments.sandbox.runner_messages import (
    Command,
    FileContent,
    FileList,
    FileWritten,
    ListFiles,
    Outcome,
    ProgramRan,
    ReadFile,
    Reply,
    Request,
    RunProgram,
    SourceFile,
    Tampered,
    WriteFile,
    decode,
    encode,
)
from halo.environments.sandbox.workspace import Owner, SessionPathError, Workspace, walk_tree

COMMAND_NOT_FOUND = 127
COMMAND_NOT_EXECUTABLE = 126
DEFAULT_PATH = "/usr/local/bin:/usr/bin:/bin"


def kill_processes_of(uid: int) -> None:
    # A program can leave its process group but not its user: a child that becomes that user signals all of them.
    child = os.fork()
    if child == 0:
        try:
            os.setgid(uid)
            os.setuid(uid)
            os.kill(-1, signal.SIGKILL)
        finally:
            os._exit(0)
    os.waitpid(child, 0)


def text_of(capture) -> str:
    capture.seek(0)
    return capture.read().decode("utf-8", errors="replace")


def execute(workspace: Workspace, command: Command, stdin: str, env: dict[str, str]) -> Outcome:
    owner = workspace.owner
    returncode = None
    timed_out = False
    with tempfile.TemporaryFile() as stdin_file, tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        stdin_file.write(stdin.encode("utf-8"))
        stdin_file.seek(0)
        try:
            finished = subprocess.run(
                command.argv,
                stdin=stdin_file,
                stdout=out,
                stderr=err,
                timeout=command.timeout,
                check=False,
                cwd=workspace.path,
                env={"PATH": os.environ.get("PATH", DEFAULT_PATH), **env},
                start_new_session=True,
                user=owner.uid,
                group=owner.gid,
                extra_groups=[],
                preexec_fn=functools.partial(apply_limits, command.limits),
            )
            returncode = finished.returncode
        except subprocess.TimeoutExpired:
            timed_out = True
        except FileNotFoundError:
            err.write(f"{command.argv[0]}: not found".encode())
            returncode = COMMAND_NOT_FOUND
        except OSError as error:
            # A program can make its own executable unrunnable; anything else is the sandbox's failure.
            if error.errno not in (errno.EACCES, errno.ENOEXEC):
                raise
            err.write(f"{command.argv[0]}: cannot execute: {error.strerror}".encode())
            returncode = COMMAND_NOT_EXECUTABLE
        finally:
            kill_processes_of(owner.uid)
        return Outcome(stdout=text_of(out), stderr=text_of(err), returncode=returncode, timed_out=timed_out)


def write_source(workspace: Workspace, source: SourceFile) -> None:
    """Write ``source``. A file the program put in place of a directory on its path raises ``SessionPathError``, as a
    link there does."""
    try:
        workspace.write(source.name, source.content)
    except NotADirectoryError as error:
        raise SessionPathError(str(error)) from error


def run_program(workspace: Workspace, request: RunProgram, build_lost: bool) -> ProgramRan:
    building = request.build is not None and (request.build_requested or build_lost)
    if request.build is None or building:
        for source in request.sources:
            write_source(workspace, source)

    build = None
    if building:
        build = execute(workspace, request.build, stdin="", env=request.env)
        if build.failed:
            return ProgramRan(build=build, run=None, prepared=[])

    prepared = workspace.record()
    run = execute(workspace, request.run, stdin=request.stdin, env=request.env)
    return ProgramRan(build=build, run=run, prepared=prepared)


def perform(workspace: Workspace, operation, build_lost: bool):
    if isinstance(operation, RunProgram):
        return run_program(workspace, operation, build_lost)
    if isinstance(operation, WriteFile):
        write_source(workspace, operation.file)
        return FileWritten()
    if isinstance(operation, ReadFile):
        return FileContent(workspace.read(operation.name))
    if isinstance(operation, ListFiles):
        return FileList(workspace.files())
    raise TypeError(f"unknown operation {type(operation).__name__}")


def open_workspace(request: Request) -> tuple[Workspace, bool]:
    workspace = Workspace(request.workdir, Owner(uid=request.uid, gid=request.uid))
    directory = Path(workspace.path)
    if directory.is_dir():
        return workspace, False
    directory.mkdir(parents=True, mode=0o700)
    workspace.hand_over()
    return workspace, True


def handle(request: Request) -> Reply:
    for workdir in request.closed_workdirs:
        walk_tree(workdir, remove=True)
        if os.path.lexists(workdir):
            # What could not be removed is closed to every user, since a later session may get this one's.
            os.chown(workdir, 0, 0, follow_symlinks=False)
            os.chmod(workdir, 0)

    workspace, new_workspace = open_workspace(request)
    reset_changed = False
    if request.reset is not None and not new_workspace:
        inputs = {source.name: source.content for source in request.reset.inputs}
        reset_changed = workspace.reset_to(request.reset.prepared, inputs)

    try:
        result = perform(workspace, request.operation, new_workspace or reset_changed)
    except SessionPathError as problem:
        result = Tampered(str(problem))
    return Reply(new_workspace=new_workspace, reset_changed=reset_changed, result=result)


def read_request() -> Request:
    if len(sys.argv) > 1:
        return decode(Path(sys.argv[1]).read_text(encoding="utf-8"))
    return decode(sys.stdin.read())


def main() -> None:
    if os.geteuid() != 0:
        sys.exit("the sandbox image must run as root: each session runs as its own user")
    sys.stdout.write(encode(handle(read_request())))


if __name__ == "__main__":
    main()
