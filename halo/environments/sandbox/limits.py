"""The limits and the environment every backend gives a program, and the rlimits a process sets before it execs one.
Standard library only: the program runner and the batch jail's init use this file inside the sandbox."""

import math
import os
import resource
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from halo.environments.sandbox.languages import LanguageSpec

SANDBOX_DEFAULT_MEMORY_MB = 1024
# Build-step wall-clock cap (seconds); bounds an #include bomb in untrusted source.
SANDBOX_DEFAULT_COMPILE_TIMEOUT = 30.0
SANDBOX_DEFAULT_COMPILE_MEMORY_MB = 2048
# Bytes a child may write to one file; bounds disk fill and binary size.
LOCAL_FSIZE_LIMIT = 64 * 1024 * 1024
# RLIMIT_NPROC for the run step. The kernel exempts uid 0, so it binds every bubblewrap run (per user namespace) and
# `local` only in a container run as another user, where it counts the whole trainer+Ray task set.
LOCAL_NPROC_LIMIT = 4096
# RLIMIT_CPU headroom over the wall-clock timeout, so SIGXCPU only fires as the backstop.
RLIMIT_CPU_SLACK_SECONDS = 1.0
MIB = 1024 * 1024


# Host-sized math thread pools allocate per-thread buffers at load, which the address-space limit refuses; numpy's
# OpenBLAS then aborts a correct program at import.
_SINGLE_THREADED_MATH_ENV = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}

# A tampered working directory is the program's own runtime error; an infra fault would void the episode.
TAMPERED_WORKDIR_RETURNCODE = 1


@dataclass(frozen=True)
class Limits:
    cpu_seconds: int
    file_bytes: int
    memory_bytes: int | None
    stack_bytes: int | None
    processes: int | None


def build_program_env(workdir: str) -> dict[str, str]:
    """A program's environment but ``PATH``, which each backend takes from the host the program runs on."""
    return {
        "HOME": workdir,
        "TMPDIR": workdir,
        "LANG": os.environ.get("LANG", "C.UTF-8"),
        "LC_ALL": os.environ.get("LC_ALL", "C.UTF-8"),
        **_SINGLE_THREADED_MATH_ENV,
    }


@dataclass(frozen=True)
class ProgramLimits:
    memory_limit_mb: int
    compile_timeout: float
    compile_memory_limit_mb: int

    def for_run(self, spec: "LanguageSpec", timeout: float) -> Limits:
        """A compiled program's stack gets the whole memory limit, as on a contest judge. An interpreter's does not:
        glibc sizes every thread's stack by that limit and each worker thread would take it."""
        memory_bytes = self.memory_limit_mb * MIB if self.memory_limit_mb else None
        return Limits(
            cpu_seconds=math.ceil(timeout + RLIMIT_CPU_SLACK_SECONDS),
            file_bytes=LOCAL_FSIZE_LIMIT,
            memory_bytes=memory_bytes,
            stack_bytes=memory_bytes if spec.is_compiled else None,
            processes=LOCAL_NPROC_LIMIT,
        )

    def for_build(self) -> Limits:
        return Limits(
            cpu_seconds=math.ceil(self.compile_timeout + RLIMIT_CPU_SLACK_SECONDS),
            file_bytes=LOCAL_FSIZE_LIMIT,
            memory_bytes=self.compile_memory_limit_mb * MIB if self.compile_memory_limit_mb else None,
            stack_bytes=None,
            processes=None,
        )


def resolve_rlimits(limits: Limits) -> dict[int, int]:
    """Each rlimit ``limits`` sets, soft and hard alike, by ``resource`` constant, at most this process's hard limit,
    which a process without privilege cannot raise. ``RLIMIT_CORE`` is 0, or the host's crash handler stores a core at
    its full size."""
    wanted = {
        resource.RLIMIT_CPU: limits.cpu_seconds,
        resource.RLIMIT_FSIZE: limits.file_bytes,
        resource.RLIMIT_CORE: 0,
        resource.RLIMIT_AS: limits.memory_bytes,
        resource.RLIMIT_NPROC: limits.processes,
        resource.RLIMIT_STACK: limits.stack_bytes,
    }
    resolved = {}
    for kind, value in wanted.items():
        if value is not None:
            hard = resource.getrlimit(kind)[1]
            resolved[kind] = value if hard == resource.RLIM_INFINITY else min(value, hard)
    return resolved


def apply_limits(limits: Limits) -> None:
    for kind, value in resolve_rlimits(limits).items():
        resource.setrlimit(kind, (value, value))
