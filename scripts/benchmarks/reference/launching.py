"""One launch of a reference row: its environment, rendered config and command, run in one tree with that tree's copy
of the kit's script and stopped with every process it started when it times out or the driver is interrupted, its
outcome (fits, does not fit, failed), the processes a CPU launch leaves running, the warm-up rule, the largest-batch
search, and a finished launch read back."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import torch
from huggingface_hub import snapshot_download

from scripts.benchmarks.reference.host import (
    available_cpu_count,
    ensure_child_subreaper,
    read_process_table,
    resolve_descendants,
)
from scripts.benchmarks.reference.provenance import (
    directory_changes,
    head_state,
    interpreter_directories,
    tree_changes,
)
from scripts.benchmarks.reference.rows import (
    CANONICAL_FILE,
    FIXED_LENGTH_METHODS,
    LOCAL_PATH_PLACEHOLDERS,
    PLACEHOLDER,
    PREPARATION_ENV,
    PREPARATION_SCRIPT,
    RECORDING_SCRIPT,
    ROLLOUT_METHODS,
    TOKENIZER_FILES,
    WORKERS_ENV,
    Point,
    data_dir,
    placeholders,
    resolve_tree_script,
    sample_path,
)
from tests.common.ports import free_port

# Process variables that change what a launch measures; a resumed run reads back only launches made under the same.
IDENTITY_ENV_PREFIXES = ("HALO_", "DIST_", "NVLINK_", "NCCL_", "PYTORCH_", "TORCH_", "CUDA_", "NVIDIA_")
# How long a stopped launch's processes get to exit on SIGTERM before SIGKILL.
STOP_GRACE_S = 120
# How long the processes a CPU launch started get to exit after its own process has.
LEFTOVER_GRACE_S = 10
# Every spelling of a GPU allocation failure a Halo launch prints: torch, a raw CUDA error from an extension (FA4,
# DeepEP, Triton), cuBLAS, NCCL and the driver API. Under EP the peers of the rank that ran out print collateral
# launch failures; the log holds every rank, so the primary rank's line is found.
OOM_PATTERN = re.compile(
    r"out of memory|OutOfMemoryError|CUDA_ERROR_OUT_OF_MEMORY|cudaErrorMemoryAllocation|_STATUS_ALLOC_FAILED",
    re.IGNORECASE,
)
FITS, DOES_NOT_FIT, FAILED, TIMED_OUT = "fits", "does not fit", "failed", "timed out"
# The outcome a launch's record holds from its start until it finishes; a launch stopped or failed keeps it.
STARTED = "started"
LOG_TAIL_LINES = 40
# Inside a launch's directory: recording.py's or preparation.py's result (REF_OUT) and the driver's record of the
# launch.
RECORDING_RESULT = "recording.json"
LAUNCH_RECORD = "launch.json"


@dataclass(frozen=True)
class Job:
    """What every launch of one ``run`` or ``measure`` shares. ``identity`` fingerprints the base commit, the head's
    state, the kit's files and a preparation row's pinned CPUs: with ``resume``, a finished launch with the same
    identity is read back instead of run again. ``head`` is the state of ``repo`` at the start, held before each new
    launch (None: a tree measured without git), and ``base_digests`` the base tree's :func:`tree_file_digests` at the
    start, held before each new launch starts (None: no base tree), and ``interpreter_stats`` the interpreter's
    directories' :func:`directory_stats` at the start, held after each launch (None: not held). ``model_dir`` is a
    preparation row's tokenizer
    snapshot. ``warm_up`` (:func:`resolve_warm_up`) precedes the first measured launch that runs, of the run or of each
    point, with one discarded launch of each side; ``warmed`` holds the (side, point) pairs done, ``seconds`` every
    launch's duration."""

    row: Mapping
    template: str
    overrides: tuple[str, ...]
    trees: Mapping[str, Path]
    root: Path
    out: Path
    timeout: float
    identity: str
    repo: Path
    head: Mapping | None
    base_digests: Mapping[str, str] | None = None
    interpreter_stats: Mapping[str, tuple[int, int]] | None = None
    model_dir: str | None = None
    resume: bool = True
    warm_up: str = ""
    seconds: list[float] = field(default_factory=list)
    warmed: set[tuple[str, str]] = field(default_factory=set)


def render_config(text: str, values: Mapping[str, str]) -> str:
    """``text`` with every ``${REF_...}`` replaced; a placeholder without a value raises."""
    if missing := sorted(placeholders(text) - values.keys()):
        raise ValueError(f"no value for {missing}: export the local paths, or the row config names an unknown one")
    return PLACEHOLDER.sub(lambda match: str(values[match.group(1)]), text)


def launch_env(
    root: Path, row: Mapping, point: Point, steps: int, run_dir: Path, model_dir: str | None = None
) -> dict[str, str]:
    """The ``REF_*`` values of one launch: a training row's shape and data at ``point``, a rollout row's canonical file
    as its data, or a preparation row's text sample, read through the launch's own path to it
    (:func:`create_private_input`), and its tokenizer snapshot ``model_dir``."""
    out, output_dir = run_dir / RECORDING_RESULT, run_dir / "output"
    values = {"REF_ROOT": str(root), "REF_OUT": str(out), "REF_OUTPUT_DIR": str(output_dir)}
    if row["launcher"] == "preparation":
        if model_dir is None:
            raise ValueError(f"{row['id']} reads its tokenizer from REF_MODEL_DIR: pass the snapshot of its model")
        private = run_dir / "input" / sample_path(root, row).name
        return values | {"REF_DATA": str(private), "REF_MODEL_DIR": model_dir}
    data = data_dir(root, row["id"], point.seq)
    values |= {"REF_SEQ": str(point.seq), "REF_BATCH": str(point.batch), "REF_STEPS": str(steps)}
    if signals := row.get("signals"):
        values["REF_SIGNALS"] = ",".join(signals)
    if row["method"] in ROLLOUT_METHODS:
        return values | {"REF_DATA": str(data / CANONICAL_FILE)}
    return values | {"REF_DATA": str(data / "halo"), "REF_CANON": str(data / CANONICAL_FILE)}


def resolve_model_dir(row: Mapping) -> str | None:
    """A preparation row's tokenizer, config and template files at its pinned revision, downloaded once; None for a
    training row, whose launch pins the revision itself."""
    if row["launcher"] != "preparation":
        return None
    model = row["model"]
    return snapshot_download(model["id"], revision=model["revision"], allow_patterns=TOKENIZER_FILES)


def require_cpus(row: Mapping) -> list[int] | None:
    """The CPUs a preparation row's launches are held to: the first of the row's workers count that this process may
    use, the same for every launch and both sides, since preparation.py pins the first ones it is allowed. Fewer usable
    CPUs than workers, counted as preparation.py counts them (the affinity set capped by the cgroup quota), raises.
    None for a training row."""
    if row["launcher"] != "preparation":
        return None
    workers, usable = int(row["env"][WORKERS_ENV]), available_cpu_count()
    if usable < workers:
        raise SystemExit(
            f"{row['id']} pins {workers} map workers and this process may use {usable} CPUs: run on a machine, or "
            f"under a CPU set (taskset -c) and CPU quota, with at least {workers} CPUs"
        )
    return sorted(os.sched_getaffinity(0))[:workers]


def _count(number: int, noun: str) -> str:
    return f"{number} {noun}" if number == 1 else f"{number} {noun}s"


def require_gpus(row: Mapping) -> int:
    """The GPUs this process sees, when a training row's ranks fit on them; fewer raise SystemExit before any data or
    launch. A preparation or compose row needs none here."""
    visible = torch.cuda.device_count()
    if row["launcher"] in ("torchrun", "python") and visible < row["nproc"]:
        raise SystemExit(
            f"{row['id']} trains on {_count(row['nproc'], 'GPU')} and this process sees {visible}: run it on a GPU "
            f"node, with CUDA_VISIBLE_DEVICES naming at least {_count(row['nproc'], 'free GPU')}"
        )
    return visible


def launch_overrides(row: Mapping, template: Mapping) -> list[str]:
    """The ``--key=value`` overrides every launch of ``row`` adds: the row's pinned model revision, when the config
    loads the row's Hub model (a local converted copy has no Hub revision)."""
    revision = row["model"]["revision"]
    if revision is None or template.get("model_name_or_path") != row["model"]["id"]:
        return []
    return [f"--model_revision={revision}"]


def launch_command(row: Mapping, tree: Path, config: Path, overrides: Sequence[str] = ()) -> list[str]:
    """The command that measures ``row`` with ``config`` in ``tree``, through ``tree``'s own copy of ``recording.py`` or
    ``preparation.py``."""
    if row["launcher"] == "preparation":
        script = resolve_tree_script(tree, PREPARATION_SCRIPT)
        return [sys.executable, str(script), row["method"], str(config), *overrides]
    if row["launcher"] == "torchrun":
        launcher = [sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={row['nproc']}"]
        launcher += ["--master_addr=127.0.0.1", f"--master_port={free_port()}"]
    elif row["launcher"] == "python":
        launcher = [sys.executable]
    else:
        raise ValueError(f"{row['id']} is a manual row: start its servers and trainer by hand, as `show` prints")
    script = resolve_tree_script(tree, RECORDING_SCRIPT)
    return [*launcher, str(script), row["script"], str(config), *overrides]


def classify_exit(returncode: int, log_text: str) -> str:
    """:data:`FITS`, :data:`DOES_NOT_FIT` for a launch that ran out of GPU memory, else :data:`FAILED`."""
    if returncode == 0:
        return FITS
    return DOES_NOT_FIT if OOM_PATTERN.search(log_text) else FAILED


def _process_tree(roots: Mapping[int, int]) -> dict[int, int]:
    """Each of ``roots`` (pid to start time) still running as that process, and all its descendants, by start time.
    The start time tells a process from a later one that reuses its pid."""
    table = read_process_table()
    tree = {pid: start for pid, start in roots.items() if pid in table and table[pid].start == start}
    return tree | {pid: table[pid].start for pid in resolve_descendants(table, tree)}


def _signal_tree(tree: Mapping[int, int], signum: int) -> bool:
    """Send ``signum`` to each process of ``tree`` still alive as itself; whether any was."""
    table, sent = read_process_table(), False
    for pid, start in tree.items():
        if pid in table and table[pid].start == start and table[pid].state != "Z":
            with contextlib.suppress(ProcessLookupError):  # exited since the read
                os.kill(pid, signum)
                sent = True
    return sent


def _wait_gone(tree: Mapping[int, int], seconds: float) -> bool:
    """Whether every process of ``tree`` exits within ``seconds``."""
    deadline = time.monotonic() + seconds
    while _signal_tree(tree, 0):
        if time.monotonic() > deadline:
            return False
        time.sleep(0.2)
    return True


def _kill_tree(tree: Mapping[int, int], grace: float) -> None:
    """SIGKILL every process of ``tree``. One that outlives it by ``grace`` seconds raises, since the next launch would
    find its GPUs or CPUs busy."""
    _signal_tree(tree, signal.SIGKILL)
    if not _wait_gone(tree, grace):
        raise RuntimeError(f"processes {sorted(tree)} of a stopped launch survived SIGKILL; free their GPUs")


def _stop_tree(tree: Mapping[int, int], grace: float) -> None:
    """Stop every process of ``tree`` and below: SIGTERM, then SIGKILL to what is left after ``grace`` seconds
    (:func:`_kill_tree`)."""
    _signal_tree(tree, signal.SIGTERM)
    if not _wait_gone(tree, grace):
        _kill_tree(_process_tree(tree), grace)


def _launch_tree(process: subprocess.Popen) -> dict[int, int]:
    """``process`` and every process below it, torchrun's workers in their own sessions included; nothing once
    ``process`` was reaped."""
    table = read_process_table()
    # Popen.wait reaps a child that exits in its short wait on an interrupt; its pid may since name another process.
    running = process.returncode is None and process.pid in table
    return _process_tree({process.pid: table[process.pid].start}) if running else {}


def _stop(process: subprocess.Popen, grace: float) -> None:
    """Stop ``process`` and every process below it (:func:`_launch_tree`, :func:`_stop_tree`). No process outside the
    launch's tree is signalled."""
    _stop_tree(_launch_tree(process), grace)
    process.wait()


def _own_descendants() -> dict[int, int]:
    """The live processes below this one, pid to start time. A zombie child is reaped instead: it has exited."""
    table, own = read_process_table(), os.getpid()
    live = {}
    for pid in resolve_descendants(table, [own]):
        if table[pid].state != "Z":
            live[pid] = table[pid].start
        elif table[pid].parent == own:
            with contextlib.suppress(ChildProcessError):
                os.waitpid(pid, os.WNOHANG)
    return live


def _new_descendants(before: Mapping[int, int]) -> dict[int, int]:
    """:func:`_own_descendants` but those of ``before``."""
    return {pid: start for pid, start in _own_descendants().items() if before.get(pid) != start}


def _kill_new_descendants(before: Mapping[int, int], grace: float) -> None:
    """SIGKILL every process below this one but those of ``before`` (:func:`_kill_tree`) until none is left: a process
    one of them started as it exited is inherited by this one as their subreaper, and SIGKILL leaves a process no
    handler to start another in."""
    while late := _new_descendants(before):
        _kill_tree(late, grace)


def _stop_new_descendants(before: Mapping[int, int], grace: float) -> None:
    """Stop every process below this one but those of ``before`` (:func:`_stop_tree`), then
    :func:`_kill_new_descendants`."""
    _stop_tree(_new_descendants(before), grace)
    _kill_new_descendants(before, grace)


def _stop_noting_failure(error: BaseException, stop: Callable[..., None], *args: object) -> None:
    """``stop(*args)`` once ``error`` cut a wait short, noting on ``error`` a RuntimeError it raises: a process that
    outlives SIGKILL must not replace an interrupt."""
    try:
        stop(*args)
    except RuntimeError as failure:
        error.add_note(str(failure))


def _command_line(pid: int) -> str:
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
    except OSError:  # exited since
        return "?"


def _stop_leftovers(before: Mapping[int, int], log: Path, grace: float) -> None:
    """Raise when a process a launch started, other than those of ``before``, still runs ``grace`` seconds after the
    launch's own process exited, once every such process is stopped (:func:`_stop_new_descendants`)."""
    deadline = time.monotonic() + grace
    while (left := _new_descendants(before)) and time.monotonic() < deadline:
        time.sleep(0.2)
    if not left:
        return
    commands = "; ".join(f"{pid}: {_command_line(pid)}" for pid in sorted(left))
    _stop_new_descendants(before, STOP_GRACE_S)
    raise RuntimeError(
        f"the launch logged in {log} left processes running {grace:.0f} s after it exited ({commands}); they are "
        "stopped now. A launch may leave no process behind, since one that keeps running holds what a later launch "
        "could read back or takes CPU time from it: end every process the measured tree starts before its own "
        "process exits"
    )


def run_launch(
    command: Sequence[str],
    tree: Path,
    env: Mapping[str, str],
    log: Path,
    timeout: float,
    grace: float = STOP_GRACE_S,
    leftover_grace: float | None = None,
) -> str:
    """Run one measurement in ``tree`` with its output in ``log``. Returns :func:`classify_exit`'s verdict, or
    :data:`TIMED_OUT` after ``timeout`` seconds, once the launch and every process it started are stopped. With
    ``leftover_grace``, a process the launch started that still runs that many seconds after the launch's own process
    exited, double-forked or not, raises RuntimeError once it is stopped (:func:`ensure_child_subreaper`). Any other
    exception during the wait, KeyboardInterrupt included, stops the launch the same way, and with ``leftover_grace``
    every other process it started, then propagates with a note of each stop that failed. A KeyboardInterrupt in a
    stop's grace or in ``leftover_grace`` SIGKILLs at once what those stops would reach before it propagates."""
    log.parent.mkdir(parents=True, exist_ok=True)
    before = {}
    if leftover_grace is not None:
        ensure_child_subreaper()
        before = _own_descendants()
    # No launch writes bytecode, so any a base tree holds was planted there.
    environment = {**os.environ, **env, "PYTHONPATH": str(tree), "PYTHONDONTWRITEBYTECODE": "1"}
    with log.open("w") as handle:
        process = subprocess.Popen(command, cwd=tree, env=environment, stdout=handle, stderr=subprocess.STDOUT)
    stopped = None
    try:
        try:
            returncode = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            _stop(process, grace)
            returncode = None
        except BaseException as error:
            _stop_noting_failure(error, _stop, process, grace)
            if leftover_grace is not None:  # a process the launch double-forked is not below its own
                _stop_noting_failure(error, _stop_new_descendants, before, grace)
            stopped = error
            raise
        if leftover_grace is not None:
            _stop_leftovers(before, log, leftover_grace)
    except KeyboardInterrupt as interrupt:
        # One that cut a stop or the leftover grace short: a process that ignores SIGTERM would outlive the driver.
        if interrupt is not stopped and leftover_grace is None:
            _stop_noting_failure(interrupt, _kill_tree, _launch_tree(process), grace)
        elif interrupt is not stopped:  # the launch's tree and what it double-forked, below this process as subreaper
            _stop_noting_failure(interrupt, _kill_new_descendants, before, grace)
        raise
    return TIMED_OUT if returncode is None else classify_exit(returncode, log.read_text(errors="replace"))


def search_max_batch(fits: Callable[[int], bool], max_probes: int, limit: int | None = None, start: int = 1) -> int:
    """The largest batch up to ``limit`` for which ``fits`` holds: doubling from ``start``, then bisecting, in at
    most ``max_probes`` calls; 0 when ``start`` does not fit. No batch below ``start`` is tried."""
    if max_probes < 1:
        raise ValueError(f"max_batch_probe is at least 1, got {max_probes}")
    if not fits(start):
        return 0
    probes, low, high = 1, start, None if limit is None else limit + 1
    while (high is None or low * 2 < high) and probes < max_probes:
        probes += 1
        if fits(low * 2):
            low *= 2
        else:
            high = low * 2
    while high is not None and high - low > 1 and probes < max_probes:
        probes += 1
        middle = (low + high) // 2
        if fits(middle):
            low = middle
        else:
            high = middle
    return low


def _read_recording(run_dir: Path, seconds: float) -> dict | None:
    """The launch's result with its directory and its ``seconds`` from start to exit."""
    recording = run_dir / RECORDING_RESULT
    if not recording.is_file():
        return None
    return json.loads(recording.read_text()) | {"launch_dir": str(run_dir), "launch_seconds": seconds}


def _find_launch_record(run_dir: Path, identity: str) -> dict | None:
    """The record of the launch of ``run_dir`` that started under ``identity``, finished or not, or None."""
    record = run_dir / LAUNCH_RECORD
    if not record.is_file() or (saved := json.loads(record.read_text()))["identity"] != identity:
        return None
    return saved


def _find_finished_launch(run_dir: Path, identity: str) -> tuple[str, dict | None, float] | None:
    """A launch of ``run_dir`` that finished under ``identity``, with its result and duration, or None."""
    if (saved := _find_launch_record(run_dir, identity)) is None or saved["outcome"] == STARTED:
        return None
    if saved["outcome"] == DOES_NOT_FIT:
        return DOES_NOT_FIT, None, saved["seconds"]
    recording = _read_recording(run_dir, saved["seconds"])
    return (FITS, recording, saved["seconds"]) if recording is not None else None


def launch_identity_env(environ: Mapping[str, str]) -> dict[str, str]:
    """The variables of ``environ`` that change what a launch measures: by prefix (:data:`IDENTITY_ENV_PREFIXES`), and
    the worker and thread variables preparation.py records (:data:`PREPARATION_ENV`)."""
    return {
        name: value
        for name, value in sorted(environ.items())
        if name.startswith(IDENTITY_ENV_PREFIXES) or name in PREPARATION_ENV
    }


def verify_head_unchanged(job: Job) -> None:
    """Raise when the checkout differs from its state at the start of the run, naming the remedy."""
    if head_state(job.repo, exclude=(job.root, job.out)) != job.head:
        raise RuntimeError(
            "the checkout changed during the run, so the launches that remain would measure another head. Measure "
            'from a checkout you do not edit (git worktree add "$HALO_DATA_ROOT/measure" HEAD), then rerun the same '
            "command there"
        )


def verify_base_tree_unchanged(job: Job) -> None:
    """Raise when the base tree differs from ``job.base_digests`` (:func:`tree_changes`), naming what changed: an
    earlier launch wrote into it, and the next base launch would run what it wrote."""
    if changes := tree_changes(job.trees["base"], job.base_digests):
        raise RuntimeError(
            f"a launch changed the base tree {job.trees['base']} during the run: {', '.join(changes[:10])}. A launch "
            "may write nothing the base imports into the base tree; delete it and its .files.json record, and run "
            "again once the head's launches leave it alone"
        )


def verify_interpreter_unchanged(job: Job, log: Path) -> None:
    """Raise when the interpreter's directories (:func:`interpreter_directories`) differ from
    ``job.interpreter_stats``, naming the launch logged in ``log`` and what changed: every later launch of either side
    would run what it wrote."""
    if changes := directory_changes(job.interpreter_stats, interpreter_directories()):
        raise RuntimeError(
            f"the launch logged in {log} changed the directories every launch imports from: {', '.join(changes[:10])}. "
            "A launch may write nothing into the standard library or a site directory, since every later launch of "
            "either side, the base's included, runs what it finds there: a .pth file runs at each interpreter start. "
            "Delete what it wrote, and run in a container whose root filesystem is read-only"
        )


def log_tail(log: Path) -> str:
    return "\n".join(log.read_text(errors="replace").splitlines()[-LOG_TAIL_LINES:])


def resolve_launch_temp_dir(run_dir: Path) -> Path:
    """A preparation launch's TMPDIR: a directory of the system temp directory named by the sha256 of ``run_dir``, so
    a launch of one directory always gets the same one. It stays short because the map workers' multiprocessing
    manager binds a Unix socket under it, whose path may not pass 107 bytes."""
    return Path(tempfile.gettempdir()) / f"ref-{hashlib.sha256(str(run_dir).encode()).hexdigest()[:12]}"


def create_private_input(source: Path, destination: Path) -> None:
    """``source`` at ``destination``, a hard link where the filesystem allows one and a copy otherwise: a launch reads
    its input through a path of its own, so nothing it writes beside its input is there for the next launch."""
    destination.parent.mkdir(parents=True)
    try:
        os.link(source, destination)
    except OSError:  # another filesystem, or one without hard links
        shutil.copyfile(source, destination)


def _launch_settings(
    job: Job, point: Point, side: str, run_dir: Path
) -> tuple[dict[str, str], dict[str, str], str, str]:
    """One launch's ``REF_*`` values, its variables, its rendered config and its identity, which a finished launch in
    ``run_dir`` must share to be read back."""
    env = launch_env(job.root, job.row, point, job.row["steps"], run_dir, job.model_dir)
    local = {name: os.environ[name] for name in LOCAL_PATH_PLACEHOLDERS if name in os.environ}
    config_text = render_config(job.template, local | env)
    variables = {**job.row.get("env", {}), **env, "HF_DATASETS_CACHE": str(run_dir / "datasets-cache")}
    # A preparation launch reads its tokenizer from REF_MODEL_DIR, so it runs in an empty home, temporary directory and
    # Halo scratch root of its own: nothing an earlier launch wrote, in a cache or a temporary file, is there to read
    # back.
    if job.row["launcher"] == "preparation":
        home = run_dir / "home"
        variables |= {
            "HOME": str(home),
            "XDG_CACHE_HOME": str(home / ".cache"),
            "HALO_DATA_ROOT": str(home / ".cache" / "halo"),
            "TMPDIR": str(resolve_launch_temp_dir(run_dir)),
        }
    process = launch_identity_env(os.environ)
    identity = json.dumps([job.identity, side, config_text, variables, job.overrides, process], sort_keys=True)
    return env, variables, config_text, hashlib.sha256(identity.encode()).hexdigest()


def _warm_up_dir(point_dir: Path, side: str) -> Path:
    return point_dir / f"warm-up-{side}"


def find_warm_up(job: Job, point: Point, side: str) -> dict | None:
    """The result of the first discarded launch that warmed ``side`` up before the measured launches of ``point`` under
    this job's identity, in this run or in a run it resumes; None when there was none or it did not finish."""
    run_dir = _warm_up_dir(job.out / point.key, side)
    finished = _find_finished_launch(run_dir, _launch_settings(job, point, side, run_dir)[3])
    return None if finished is None else finished[1]


def launch(job: Job, point: Point, side: str, run_dir: Path) -> tuple[str, dict | None]:
    """One launch's outcome and ``recording.py`` or ``preparation.py`` result, with its seconds from start to exit.
    With ``job.resume``, a launch that finished under this job's identity is read back. Any other starts with its result
    files, its datasets cache and its output directory deleted, and a preparation launch with a new home, temporary
    directory and path to its sample, so it runs cold and a stale result is never read, and it starts only while the
    base tree holds what it held at the run's start (:func:`verify_base_tree_unchanged`); under ``job.warm_up`` the
    first such launch of the run, or of the point, follows one discarded launch of every side in ``warm-up-<side>``
    beside ``run_dir``, its own side's last. Where a warm-up started there under this identity, finished or not, the
    discarded launch goes to ``warm-up-<side>-resumed``, so :func:`find_warm_up` reads the first one."""
    env, variables, config_text, identity = _launch_settings(job, point, side, run_dir)
    if job.resume and (finished := _find_finished_launch(run_dir, identity)) is not None:
        print(f"[compare] {job.row['id']} {point.label} {side}: finished before in {run_dir}, read back", flush=True)
        *finished, seconds = finished
        job.seconds.append(seconds)
        return tuple(finished)
    if job.head is not None:
        verify_head_unchanged(job)
    # Both sides warm up before the first measured launch: a host runs its first few launches slower, and the side
    # measured first would otherwise take that alone. A side that does not fit the point is left to its repeats.
    scope = point.key if job.warm_up == "point" else ""
    order = [*(name for name in job.trees if name != side), side] if job.warm_up else []
    for warm_side in [name for name in order if (name, scope) not in job.warmed]:
        warm_up = _warm_up_dir(run_dir.parent, warm_side)
        # A warm-up run again after a stop could read what the first one left, so the first one stays the judged one.
        if _find_launch_record(warm_up, _launch_settings(job, point, warm_side, warm_up)[3]) is not None:
            warm_up = warm_up.with_name(f"{warm_up.name}-resumed")
        outcome = launch(replace(job, resume=False, warm_up=""), point, warm_side, warm_up)[0]
        if outcome not in (FITS, DOES_NOT_FIT):
            raise RuntimeError(f"{warm_up}: the warm-up launch {outcome}:\n{log_tail(warm_up / 'launch.log')}")
        job.warmed.add((warm_side, scope))
    record = run_dir / LAUNCH_RECORD
    record.unlink(missing_ok=True)
    Path(env["REF_OUT"]).unlink(missing_ok=True)
    preparation = job.row["launcher"] == "preparation"
    scratch = [Path(variables["HF_DATASETS_CACHE"]), Path(env["REF_OUTPUT_DIR"])]
    if preparation:
        scratch += [Path(variables["HOME"]), Path(variables["TMPDIR"]), Path(env["REF_DATA"]).parent]
    for directory in scratch:
        shutil.rmtree(directory, ignore_errors=True)
    if preparation:
        Path(variables["HOME"]).mkdir(parents=True)
        Path(variables["TMPDIR"]).mkdir(parents=True)
        create_private_input(sample_path(job.root, job.row), Path(env["REF_DATA"]))
    config = run_dir / "config.yaml"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(config_text)
    print(f"[compare] {job.row['id']} {point.label} {side} in {run_dir}", flush=True)
    command = launch_command(job.row, job.trees[side], config, job.overrides)
    if job.base_digests is not None:
        verify_base_tree_unchanged(job)
    leftover_grace = LEFTOVER_GRACE_S if preparation else None
    record.write_text(json.dumps({"identity": identity, "outcome": STARTED}))
    started = time.monotonic()
    outcome = run_launch(
        command, job.trees[side], variables, run_dir / "launch.log", job.timeout, STOP_GRACE_S, leftover_grace
    )
    job.seconds.append(seconds := round(time.monotonic() - started, 1))
    if job.interpreter_stats is not None:
        verify_interpreter_unchanged(job, run_dir / "launch.log")
    recording = None
    if outcome == FITS and (recording := _read_recording(run_dir, seconds)) is None:
        raise RuntimeError(
            f"{run_dir / 'launch.log'}: the launch exited 0 without writing {env['REF_OUT']}: the script trained no "
            f"step, or built its callbacks outside configure_balancing_and_build_callbacks"
        )
    if outcome in (FITS, DOES_NOT_FIT):
        record.write_text(json.dumps({"identity": identity, "outcome": outcome, "seconds": seconds}))
    return outcome, recording


def resolve_warm_up(row: Mapping) -> str:
    """When a run of ``row`` discards one launch of each side: ``point``, before the first measured launch of every
    point, for a training row whose rows vary in length, since each new length meets a first-use kernel compile; else
    ``run``, before the run's first measured launch, since a host runs its first launches slower."""
    return "point" if row["launcher"] != "preparation" and row["method"] not in FIXED_LENGTH_METHODS else "run"
