"""One launch of a reference row: its config and command, the largest-batch search, out-of-memory, timed-out and
interrupted launches with every process they started stopped, a finished launch read back, and the GPUs and CPUs a row
needs."""

import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

import pytest

from halo import hardware
from scripts.benchmarks.reference import launching, provenance
from scripts.benchmarks.reference.rows import WHOLE_SAMPLE, Point, sample_path
from tests.cpu.benchmarks.reference_stand_ins import _calls, _git, _preparation_row, _row


@pytest.mark.parametrize(("largest", "probes", "expected"), [(1, 6, 1), (5, 6, 5), (8, 6, 8), (13, 8, 13), (13, 4, 8)])
def test_search_max_batch_doubles_then_bisects_within_its_budget(largest, probes, expected):
    calls = []

    def fits(batch):
        calls.append(batch)
        return batch <= largest

    assert launching.search_max_batch(fits, probes) == expected
    assert len(calls) <= probes


@pytest.mark.parametrize(("limit", "expected"), [(8, 8), (12, 12), (100, 13), (1, 1)])
def test_search_max_batch_never_probes_past_its_limit(limit, expected):
    calls = []

    def fits(batch):
        calls.append(batch)
        return batch <= 13

    assert launching.search_max_batch(fits, 8, limit) == expected
    assert max(calls) <= limit


def test_search_max_batch_from_a_row_minimum_never_probes_below_it():
    calls = []

    def fits(batch):
        calls.append(batch)
        if batch < 2:
            raise AssertionError("TRL refuses the kto loss at batch 1; the search must not try it")
        return batch <= 12

    assert launching.search_max_batch(fits, 6, start=2) == 12
    assert min(calls) == 2
    assert launching.search_max_batch(lambda batch: batch == 1 or batch > 2, 6, start=2) == 0


def test_search_max_batch_finds_nothing_where_batch_one_does_not_fit():
    calls = []
    assert launching.search_max_batch(lambda batch: calls.append(batch) or False, 6) == 0
    assert calls == [1]
    with pytest.raises(ValueError, match="max_batch_probe is at least 1"):
        launching.search_max_batch(lambda batch: True, 0)


@pytest.mark.parametrize(
    "line",
    [
        "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB",
        "RuntimeError: CUDA error: out of memory",
        "RuntimeError: CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling `cublasCreate(handle)`",
        "NCCL WARN Cuda failure 2 'out of memory'",
        "cudaErrorMemoryAllocation",
        "CUDA_ERROR_OUT_OF_MEMORY",
    ],
)
def test_every_out_of_memory_spelling_does_not_fit(line):
    assert (
        launching.classify_exit(1, f"rank 3 starting\n{line}\nrank 0: DeepEP combine timeout")
        == launching.DOES_NOT_FIT
    )


def test_a_clean_exit_fits_and_another_failure_is_failed():
    assert launching.classify_exit(0, "") == launching.FITS
    assert (
        launching.classify_exit(1, "NCCL timeout; expect an OOM mid-run: lower per_device_train_batch_size")
        == launching.FAILED
    )


def _alive(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


def _torchrun_like_command(pids: Path) -> list[str]:
    """Like torchrun: a worker in its own session, here also deaf to SIGTERM, below a parent that waits. The parent
    writes its pid and the worker's to ``pids``."""
    worker = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(600)"
    parent = (
        "import os, subprocess, sys, time\n"
        f"child = subprocess.Popen([sys.executable, '-c', {worker!r}], start_new_session=True)\n"
        f"open({str(pids)!r}, 'w').write(f'{{os.getpid()}} {{child.pid}}')\n"
        "time.sleep(600)\n"
    )
    return [sys.executable, "-c", parent]


@pytest.fixture
def bystander():
    """A process outside every launch, which stopping a launch leaves running."""
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
    yield process
    process.kill()
    process.wait()


def test_a_timed_out_launch_stops_every_process_it_started(tmp_path, bystander):
    pids = tmp_path / "pids"
    started = time.monotonic()
    outcome = launching.run_launch(_torchrun_like_command(pids), tmp_path, {}, tmp_path / "log", timeout=3, grace=1)
    assert outcome == launching.TIMED_OUT
    assert time.monotonic() - started < 30
    worker_pid = int(pids.read_text().split()[1])
    assert not _alive(worker_pid)
    assert _alive(bystander.pid)
    assert (
        launching.run_launch([sys.executable, "-c", "pass"], tmp_path, {}, tmp_path / "log", timeout=30)
        == launching.FITS
    )


def test_an_interrupted_launch_stops_every_process_it_started_before_the_interrupt_propagates(tmp_path, bystander):
    pids = tmp_path / "pids"

    def interrupt():  # SIGINT to this process alone once the worker is up, as `kill -INT <driver>` sends it
        while not pids.is_file() or not pids.read_text():
            time.sleep(0.05)
        os.kill(os.getpid(), signal.SIGINT)

    threading.Thread(target=interrupt, daemon=True).start()
    try:
        with pytest.raises(KeyboardInterrupt):
            launching.run_launch(_torchrun_like_command(pids), tmp_path, {}, tmp_path / "log", timeout=60, grace=1)
        parent_pid, worker_pid = map(int, pids.read_text().split())
        assert not _alive(parent_pid)
        assert not _alive(worker_pid)
        assert _alive(bystander.pid)
    finally:
        for pid in map(int, pids.read_text().split() if pids.is_file() else ()):
            if _alive(pid):  # left running by a launch the interrupt did not stop
                os.kill(pid, signal.SIGKILL)


def test_stopping_a_launch_whose_child_was_reaped_signals_no_process_that_reuses_its_pid(bystander):
    launched = subprocess.Popen([sys.executable, "-c", "pass"])
    launched.wait()
    launched.pid = bystander.pid  # reaped in an interrupt's short wait in Popen.wait, its pid reused
    launching._stop(launched, grace=1)
    assert _alive(bystander.pid)


def _double_forking_command(pids: Path, linger: float, runs: float = 0) -> list[str]:
    """A launch that leaves a grandchild running ``linger`` seconds, moved away from it by a double fork in a session
    of its own, and itself runs ``runs`` seconds once the grandchild has written its pid to ``pids``."""
    script = (
        "import os, time\n"
        "if os.fork() == 0:\n"
        "    os.setsid()\n"
        "    if os.fork() == 0:\n"
        f"        open({str(pids)!r}, 'w').write(str(os.getpid()))\n"
        f"        time.sleep({linger})\n"
        "    os._exit(0)\n"
        f"while not os.path.exists({str(pids)!r}):\n"
        "    time.sleep(0.05)\n"
        f"time.sleep({runs})\n"
    )
    return [sys.executable, "-c", script]


def _forks_when_stopped_command(pids: Path) -> list[str]:
    """A launch that leaves a process running, double-forked into a session of its own, which on SIGTERM starts a
    child, writes the child's pid to ``pids``, then exits."""
    script = (
        "import os, signal, time\n"
        "def stopped(signum, frame):\n"
        "    if (child := os.fork()) == 0:\n"
        "        time.sleep(600)\n"
        "        os._exit(0)\n"
        f"    open({str(pids)!r}, 'w').write(str(child))\n"
        "    os._exit(0)\n"
        "if os.fork() == 0:\n"
        "    os.setsid()\n"
        "    if os.fork() == 0:\n"
        "        signal.signal(signal.SIGTERM, stopped)\n"
        f"        open({str(pids)!r} + '.up', 'w').close()\n"
        "        time.sleep(600)\n"
        "    os._exit(0)\n"
        f"while not os.path.exists({str(pids)!r} + '.up'):\n"
        "    time.sleep(0.05)\n"
    )
    return [sys.executable, "-c", script]


def test_a_cpu_launch_that_leaves_a_process_running_fails_once_the_process_is_stopped(tmp_path, bystander):
    """A process a launch leaves behind runs on through the later launches, outside every check: it can hold a cache
    a later launch reads back, or take its CPUs."""
    pids = tmp_path / "pids"
    with pytest.raises(RuntimeError, match=r"left processes running 1 s after it exited \(\d+: ") as stopped:
        launching.run_launch(_double_forking_command(pids, 600), tmp_path, {}, tmp_path / "log", 60, 1, 1)
    assert f"({pids.read_text()}: {sys.executable} -c import os" in str(stopped.value)
    assert not _alive(int(pids.read_text())) and _alive(bystander.pid)
    pids.unlink()
    outcome = launching.run_launch(_double_forking_command(pids, 0.5), tmp_path, {}, tmp_path / "log", 60, 1, 10)
    assert outcome == launching.FITS, "a process that exits within the grace is no leftover"
    assert not _alive(int(pids.read_text()))


def test_a_process_a_leftover_starts_as_it_is_stopped_is_stopped_too(tmp_path, bystander):
    """The driver is the subreaper of what a CPU launch starts, so a child the leftover forks as it exits on SIGTERM
    moves below the driver, outside the processes it signalled."""
    pids = tmp_path / "pids"
    try:
        with pytest.raises(RuntimeError, match="they are stopped now"):
            launching.run_launch(_forks_when_stopped_command(pids), tmp_path, {}, tmp_path / "log", 60, 1, 1)
        assert not _alive(int(pids.read_text())) and _alive(bystander.pid)
    finally:
        if pids.is_file() and _alive(pid := int(pids.read_text())):  # left running by a stop that missed it
            os.kill(pid, signal.SIGKILL)


@pytest.mark.parametrize("runs", [600, 0], ids=["while-the-launch-runs", "in-the-leftover-grace"])
def test_an_interrupted_cpu_launch_stops_what_it_double_forked_before_the_interrupt_propagates(
    tmp_path, bystander, runs
):
    """An interrupt while a CPU launch runs, or in the grace its processes get once it exited, stops a process the
    launch moved away from itself as well, without waiting out that grace."""
    pids = tmp_path / "pids"

    def interrupt():
        while not pids.is_file() or not pids.read_text():
            time.sleep(0.05)
        time.sleep(1)
        os.kill(os.getpid(), signal.SIGINT)

    threading.Thread(target=interrupt, daemon=True).start()
    started = time.monotonic()
    try:
        with pytest.raises(KeyboardInterrupt):
            launching.run_launch(_double_forking_command(pids, 600, runs), tmp_path, {}, tmp_path / "log", 60, 1, 30)
        assert time.monotonic() - started < 30
        assert not _alive(int(pids.read_text())) and _alive(bystander.pid)
    finally:
        if pids.is_file() and _alive(pid := int(pids.read_text())):  # left running by an interrupt that missed it
            os.kill(pid, signal.SIGKILL)


def test_a_stop_that_fails_after_an_interrupt_is_noted_on_the_interrupt(tmp_path, monkeypatch):
    failure = "processes [1] of a stopped launch survived SIGKILL; free their GPUs"
    up = tmp_path / "up"

    def unstoppable(process, grace):
        process.kill()
        process.wait()
        raise RuntimeError(failure)

    def interrupt():
        while not up.exists():
            time.sleep(0.05)
        os.kill(os.getpid(), signal.SIGINT)

    monkeypatch.setattr(launching, "_stop", unstoppable)
    threading.Thread(target=interrupt, daemon=True).start()
    command = [sys.executable, "-c", f"import time; open({str(up)!r}, 'w').close(); time.sleep(600)"]
    with pytest.raises(KeyboardInterrupt) as interrupted:
        launching.run_launch(command, tmp_path, {}, tmp_path / "log", 60, 1, 30)
    assert interrupted.value.__notes__ == [failure]


def _deaf_to_sigterm_command(pids: Path, launch: bool, leftover: bool | None, runs: bool) -> list[str]:
    """A launch that writes its pid to ``<pids>.launch`` once up and keeps running if ``runs``. Unless ``leftover`` is
    None it first double-forks a process into a session of its own, which writes ``<pids>.leftover`` and sleeps.
    ``launch`` and ``leftover`` make that process ignore SIGTERM, touching ``<pids>.<launch|leftover>.term`` on one."""
    script = (
        "import os, signal, time\n"
        f"pids = {str(pids)!r}\n"
        "def deaf(role):\n"
        "    signal.signal(signal.SIGTERM, lambda signum, frame: open(f'{pids}.{role}.term', 'a').close())\n"
        f"if {leftover is not None} and os.fork() == 0:\n"
        "    os.setsid()\n"
        "    if os.fork() == 0:\n"
        f"        if {bool(leftover)}:\n"
        "            deaf('leftover')\n"
        "        open(pids + '.leftover', 'w').write(str(os.getpid()))\n"
        "        time.sleep(600)\n"
        "    os._exit(0)\n"
        f"if {launch}:\n"
        "    deaf('launch')\n"
        f"while {leftover is not None} and not os.path.exists(pids + '.leftover'):\n"
        "    time.sleep(0.05)\n"
        "open(pids + '.launch', 'w').write(str(os.getpid()))\n"
        f"time.sleep({600 if runs else 0})\n"
    )
    return [sys.executable, "-c", script]


def _interrupt_after(*triggers: Path) -> None:
    """SIGINT to this process alone one second after each of ``triggers`` appears, as `kill -INT <driver>` sends it."""

    def interrupt():
        for trigger in triggers:
            while not trigger.exists():
                time.sleep(0.05)
            time.sleep(1)
            os.kill(os.getpid(), signal.SIGINT)

    threading.Thread(target=interrupt, daemon=True).start()


def _kill_left_running(pids: Path) -> None:
    """SIGKILL, by the pid it wrote, each process of :func:`_deaf_to_sigterm_command` still running."""
    for role in ("launch", "leftover"):
        if (path := Path(f"{pids}.{role}")).is_file() and _alive(pid := int(path.read_text())):
            os.kill(pid, signal.SIGKILL)


@pytest.mark.parametrize(
    ("launch", "leftover", "runs", "limits", "triggers"),
    [
        (False, True, False, {"timeout": 60, "grace": 60, "leftover_grace": 1}, ["leftover.term"]),
        (True, None, True, {"timeout": 2, "grace": 60}, ["launch.term"]),
        (True, False, True, {"timeout": 60, "grace": 60, "leftover_grace": 30}, ["launch", "launch.term"]),
        (False, True, True, {"timeout": 60, "grace": 60, "leftover_grace": 30}, ["launch", "leftover.term"]),
    ],
    ids=[
        "in-the-leftover-stop",
        "in-a-timed-out-gpu-launchs-stop",
        "again-in-the-launchs-stop",
        "again-in-the-leftovers-stop",
    ],
)
def test_an_interrupt_in_a_stops_grace_kills_every_process_the_launch_started_before_it_propagates(
    tmp_path, bystander, launch, leftover, runs, limits, triggers
):
    """A process deaf to SIGTERM holds a stop in its grace; an interrupt there, the first or one during the stop of an
    earlier one, ends the driver, and would leave that process running."""
    pids = tmp_path / "pids"
    _interrupt_after(*(Path(f"{pids}.{trigger}") for trigger in triggers))
    started = time.monotonic()
    try:
        with pytest.raises(KeyboardInterrupt):
            launching.run_launch(
                _deaf_to_sigterm_command(pids, launch, leftover, runs), tmp_path, {}, tmp_path / "log", **limits
            )
        assert time.monotonic() - started < 30
        roles = ["launch", "leftover"] if leftover is not None else ["launch"]
        assert not any(_alive(int(Path(f"{pids}.{role}").read_text())) for role in roles)
        assert _alive(bystander.pid)
    finally:
        _kill_left_running(pids)


def test_a_kill_that_fails_after_an_interrupt_in_a_stops_grace_is_noted_on_the_interrupt(tmp_path, monkeypatch):
    failure = "processes [1] of a stopped launch survived SIGKILL; free their GPUs"
    kill_tree = launching._kill_tree

    def surviving(tree, grace):
        kill_tree(tree, grace)
        raise RuntimeError(failure)

    monkeypatch.setattr(launching, "_kill_tree", surviving)
    pids = tmp_path / "pids"
    _interrupt_after(Path(f"{pids}.launch.term"))
    command = _deaf_to_sigterm_command(pids, launch=True, leftover=None, runs=True)
    try:
        with pytest.raises(KeyboardInterrupt) as interrupted:
            launching.run_launch(command, tmp_path, {}, tmp_path / "log", timeout=2, grace=60)
        assert interrupted.value.__notes__ == [failure]
    finally:
        _kill_left_running(pids)


def test_an_interrupt_whose_stop_ran_to_its_end_gets_no_second_kill(tmp_path, monkeypatch):
    """A process that outlives SIGKILL fails the stop the interrupt started once, not again in a pass of its own."""
    failure = "processes [1] of a stopped launch survived SIGKILL; free their GPUs"

    def surviving(tree, grace):
        raise RuntimeError(failure)

    monkeypatch.setattr(launching, "_kill_tree", surviving)
    pids = tmp_path / "pids"
    _interrupt_after(Path(f"{pids}.launch"))
    command = _deaf_to_sigterm_command(pids, launch=True, leftover=None, runs=True)
    try:
        with pytest.raises(KeyboardInterrupt) as interrupted:
            launching.run_launch(command, tmp_path, {}, tmp_path / "log", timeout=60, grace=1)
        assert interrupted.value.__notes__ == [failure]
    finally:
        _kill_left_running(pids)


def test_a_launch_writes_no_bytecode_into_its_tree(tmp_path, monkeypatch):
    """Bytecode in a tree after a run was then planted there, which the base tree's digests see."""
    monkeypatch.delenv("PYTHONDONTWRITEBYTECODE", raising=False)
    (tmp_path / "module.py").write_text("VALUE = 1\n")
    command = [sys.executable, "-c", "import module"]
    assert launching.run_launch(command, tmp_path, {}, tmp_path / "log", timeout=30) == launching.FITS
    assert not (tmp_path / "__pycache__").exists()


def test_a_private_input_is_a_hard_link_or_else_a_copy(tmp_path, monkeypatch):
    source = tmp_path / "sample.parquet"
    source.write_bytes(b"rows")
    linked = tmp_path / "linked" / "input" / source.name
    launching.create_private_input(source, linked)
    assert linked.samefile(source)

    def refuse(source, destination):
        raise OSError(18, "Invalid cross-device link")

    monkeypatch.setattr(launching.os, "link", refuse)
    copied = tmp_path / "copied" / "input" / source.name
    launching.create_private_input(source, copied)
    assert copied.read_bytes() == b"rows" and not copied.samefile(source)


def test_render_config_fills_known_placeholders_and_refuses_a_missing_value():
    text = "max_length: ${REF_SEQ}\ndataset: ${REF_DATA}\n"
    assert launching.render_config(text, {"REF_SEQ": "4096", "REF_DATA": "/d"}) == "max_length: 4096\ndataset: /d\n"
    with pytest.raises(ValueError, match="REF_DATA"):
        launching.render_config(text, {"REF_SEQ": "4096"})


def test_the_row_revision_pins_a_launch_that_loads_the_rows_hub_model():
    row = _row()
    assert launching.launch_overrides(row, {"model_name_or_path": "Qwen/Qwen3-4B"}) == ["--model_revision=abc"]
    assert launching.launch_overrides(row, {"model_name_or_path": "${REF_MISTRAL4_BF16}"}) == []
    assert launching.launch_overrides(_row(model={"id": "Qwen/Qwen3-4B", "revision": None}), {}) == []
    command = launching.launch_command(row, Path("/tree"), Path("c.yaml"), ["--model_revision=abc"])
    assert command[-4:] == [
        f"/tree/{provenance.KIT_PATH}/recording.py",
        "scripts/training/sft.py",
        "c.yaml",
        "--model_revision=abc",
    ]
    preparation = launching.launch_command(_preparation_row(), Path("/base"), Path("c.yaml"))
    assert preparation[1:] == [f"/base/{provenance.KIT_PATH}/preparation.py", "data-processing", "c.yaml"]


FAKE_RECORDING = """
import json, os, sys
from pathlib import Path
with open(os.environ["FAKE_CALLS"], "a") as calls:
    calls.write(os.environ["REF_OUT"] + "\\n")
if os.environ.get("FAKE_MODE") == "silent":
    sys.exit(0)
if os.environ.get("FAKE_MODE") == "oom":
    print("torch.OutOfMemoryError: CUDA out of memory.")
    sys.exit(1)
Path(os.environ["REF_OUT"]).write_text(json.dumps({"argv": sys.argv[1:], "cache": os.environ["HF_DATASETS_CACHE"]}))
"""


def _job(tmp_path: Path, monkeypatch, identity: str = "one") -> launching.Job:
    kit = tmp_path / provenance.KIT_PATH
    kit.mkdir(parents=True, exist_ok=True)
    (kit / "recording.py").write_text(FAKE_RECORDING)
    monkeypatch.setenv("FAKE_CALLS", str(tmp_path / "calls"))
    if not (tmp_path / ".git").exists():
        _git(tmp_path, "init", "-q")
        _git(tmp_path, "commit", "-q", "--allow-empty", "-m", "base")
    return launching.Job(
        row=_row(),
        template="model_name_or_path: Qwen/Qwen3-4B\nmax_length: ${REF_SEQ}\n",
        overrides=("--model_revision=abc",),
        trees={"base": tmp_path, "head": tmp_path},
        root=tmp_path,
        out=tmp_path / "out",
        timeout=60,
        identity=identity,
        repo=tmp_path,
        head=provenance.head_state(tmp_path, exclude=(tmp_path,)),
    )


def test_a_launch_reads_only_its_own_result_and_a_finished_one_is_read_back(tmp_path, monkeypatch):
    job, point = _job(tmp_path, monkeypatch), Point(1024, 1)
    run_dir = job.out / "1024x1" / "head-1"
    run_dir.mkdir(parents=True)
    (run_dir / "recording.json").write_text(json.dumps({"stale": True}))
    monkeypatch.setenv("FAKE_MODE", "silent")
    with pytest.raises(RuntimeError, match="without writing"):
        launching.launch(job, point, "head", run_dir)
    assert not (run_dir / "recording.json").exists()
    monkeypatch.delenv("FAKE_MODE")
    outcome, recording = launching.launch(job, point, "head", run_dir)
    assert outcome == launching.FITS and recording["argv"][-1] == "--model_revision=abc"
    assert recording["cache"] == str(run_dir / "datasets-cache")
    calls = _calls(tmp_path)
    assert launching.launch(job, point, "head", run_dir) == (outcome, recording)
    assert _calls(tmp_path) == calls
    launching.launch(_job(tmp_path, monkeypatch, identity="edited head"), point, "head", run_dir)
    assert _calls(tmp_path) == calls + 1
    for name, value in (
        ("HALO_FP32_MATMUL_PRECISION", "high"),
        ("PYTORCH_CUDA_ALLOC_CONF", "x"),
        ("NCCL_ALGO", "R"),
        ("TOKENIZERS_PARALLELISM", "true"),
        ("RAYON_NUM_THREADS", "3"),
        ("OMP_NUM_THREADS", "3"),
    ):
        monkeypatch.setenv(name, value)
        launching.launch(_job(tmp_path, monkeypatch, identity="edited head"), point, "head", run_dir)
        calls += 1
        assert _calls(tmp_path) == calls + 1, name
    monkeypatch.setenv("UNRELATED_VARIABLE", "1")
    launching.launch(_job(tmp_path, monkeypatch, identity="edited head"), point, "head", run_dir)
    assert _calls(tmp_path) == calls + 1


def test_an_out_of_memory_launch_is_recorded_and_read_back(tmp_path, monkeypatch):
    job, run_dir = _job(tmp_path, monkeypatch), tmp_path / "out" / "4096x64" / "base-1"
    monkeypatch.setenv("FAKE_MODE", "oom")
    assert launching.launch(job, Point(4096, 64), "base", run_dir) == (launching.DOES_NOT_FIT, None)
    assert launching.launch(job, Point(4096, 64), "base", run_dir) == (launching.DOES_NOT_FIT, None)
    assert _calls(tmp_path) == 1


FAKE_PREPARATION = """
import json, os
from pathlib import Path
temp = Path(os.environ["TMPDIR"])
left = sorted(path.name for path in temp.iterdir())
(temp / "written-by-a-launch").write_text("")
Path(os.environ["REF_OUT"]).write_text(json.dumps({"tmpdir": str(temp), "left": left}))
"""


def test_a_preparation_launch_gets_a_short_empty_temp_dir_named_by_its_run_directory(tmp_path, monkeypatch):
    job = replace(_job(tmp_path, monkeypatch), row=_preparation_row(), template="", model_dir="/s", resume=False)
    (tmp_path / provenance.KIT_PATH / "preparation.py").write_text(FAKE_PREPARATION)
    sample = sample_path(tmp_path, job.row)
    sample.parent.mkdir(parents=True)
    sample.write_bytes(b"rows")
    run_dir = tmp_path / "out"
    run_dir = run_dir / ("r" * (150 - len(str(run_dir)) - 1))
    assert len(str(run_dir)) == 150
    first = launching.launch(job, WHOLE_SAMPLE, "base", run_dir)[1]
    again = launching.launch(job, WHOLE_SAMPLE, "base", run_dir)[1]
    other = launching.launch(job, WHOLE_SAMPLE, "base", run_dir.with_name("other"))[1]
    temp_dirs = [Path(launched["tmpdir"]) for launched in (first, other)]
    for temp in temp_dirs:
        shutil.rmtree(temp)
    assert temp_dirs[0] == launching.resolve_launch_temp_dir(run_dir) and temp_dirs[0] != temp_dirs[1]
    assert len(os.fsencode(temp_dirs[0] / ("s" * 60))) <= 107, "a 60-byte socket name fits under the TMPDIR"
    first, again = (
        {key: value for key, value in launched.items() if key != "launch_seconds"} for launched in (first, again)
    )
    assert first == again and first["left"] == [], "the same, emptied, directory for a relaunch of one run directory"


def test_a_preparation_row_needs_as_many_usable_cpus_as_its_workers(monkeypatch):
    usable = launching.available_cpu_count()
    assert usable == hardware.available_cpu_count(), "the kit counts the CPUs as Halo does"
    assert launching.require_cpus(_row()) is None
    assert (
        launching.require_cpus(_preparation_row(env={"HALO_DATASET_NUM_PROC": "1"}))
        == sorted(os.sched_getaffinity(0))[:1]
    )
    with pytest.raises(SystemExit, match=f"at least {usable + 1}"):
        launching.require_cpus(_preparation_row(env={"HALO_DATASET_NUM_PROC": str(usable + 1)}))
    # A CPU quota below the affinity set counts, as preparation.py counts it.
    monkeypatch.setattr(launching, "available_cpu_count", lambda: 1)
    with pytest.raises(SystemExit, match="may use 1 CPUs"):
        launching.require_cpus(_preparation_row(env={"HALO_DATASET_NUM_PROC": "2"}))


def test_a_training_row_needs_as_many_visible_gpus_as_its_ranks(monkeypatch):
    monkeypatch.setattr(launching.torch.cuda, "device_count", lambda: 1)
    assert launching.require_gpus(_row()) == 1 and launching.require_gpus(_preparation_row()) == 1
    with pytest.raises(SystemExit, match="trains on 8 GPUs and this process sees 1"):
        launching.require_gpus(_row(nproc=8))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
