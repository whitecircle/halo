"""What the reference kit reads of the host: the process table's ancestors and descendants, the CPUs a process may
use, counted as Halo counts them, and the CPU time and processes of a cgroup."""

import subprocess
import sys
from pathlib import Path

import pytest

from halo import hardware
from scripts.benchmarks.reference import host
from scripts.benchmarks.reference.rows import REPO_ROOT

# pid: (parent, start, state, cpu ticks). 10 is the measuring process, 5 (the driver that started it) and 1 above it,
# 11 and 12 below it, 13 another process the driver started, 20 and 21 beside it; 21 has exited and waits to be reaped.
TABLE = {
    pid: host.ProcessStat(parent, 0, state, 0)
    for pid, (parent, state) in {
        1: (0, "S"),
        5: (1, "S"),
        10: (5, "R"),
        11: (10, "S"),
        12: (11, "R"),
        13: (5, "R"),
        20: (1, "S"),
        21: (1, "Z"),
    }.items()
}


def test_ancestors_and_descendants_follow_the_parents_of_the_table():
    assert host.resolve_ancestors(TABLE, 10) == {5, 1}
    assert host.resolve_descendants(TABLE, [10]) == {11, 12}
    assert host.resolve_descendants(TABLE, [11, 20]) == {12}
    assert host.resolve_ancestors(TABLE, 99) == set()


def test_the_processes_outside_a_run_are_the_live_ones_neither_above_nor_below_the_measuring_process():
    # Under pytest-xdist the measuring process is a worker whose parent started dozens of others: none of them is this
    # run's.
    listed = [1, 5, 10, 11, 12, 13, 20, 21, 30]
    assert host.resolve_processes_outside(listed, TABLE, 10) == [13, 20], "30 has exited, 21 waits to be reaped"
    assert host.resolve_processes_outside([1, 5, 10, 11], TABLE, 10) == []


def test_a_subreaper_keeps_a_process_its_child_double_forked_away_below_it(tmp_path):
    """preparation.py makes itself the subreaper before Halo's imports, so what the measured work double-forks stays in
    its process tree's count and in its own part of the cgroup."""
    pid_file = tmp_path / "pid"
    script = (
        "import os, sys, time\n"
        "if os.fork() == 0:\n"
        "    os.setsid()\n"
        "    if os.fork() == 0:\n"
        "        open(sys.argv[1], 'w').write(str(os.getpid()))\n"
        "        time.sleep(30)\n"
        "    os._exit(0)\n"
        "while not os.path.exists(sys.argv[1]) or not open(sys.argv[1]).read():\n"
        "    time.sleep(0.05)\n"
    )
    probe = (
        "import os, subprocess, sys\n"
        "from scripts.benchmarks.reference import host\n"
        "if sys.argv[2] == 'subreaper':\n"
        "    host.ensure_child_subreaper()\n"
        f"subprocess.run([sys.executable, '-c', {script!r}, sys.argv[1]], check=True)\n"
        "orphan = int(open(sys.argv[1]).read())\n"
        "below = orphan in host.resolve_descendants(host.read_process_table(), [os.getpid()])\n"
        "os.kill(orphan, 9)\n"
        "print(below)\n"
    )
    for mode, expected in (("subreaper", "True"), ("plain", "False")):
        pid_file.unlink(missing_ok=True)
        run = subprocess.run(
            [sys.executable, "-c", probe, str(pid_file), mode],
            capture_output=True,
            text=True,
            check=True,
            cwd=REPO_ROOT,
        )
        assert run.stdout.strip().splitlines()[-1] == expected, (mode, run.stderr[-500:])


def _cgroups(tmp_path: Path, monkeypatch, membership: str, files: dict[str, str]) -> Path:
    """A cgroup filesystem under ``tmp_path`` holding ``files``, and a ``/proc/self/cgroup`` reading ``membership``,
    for both the kit's and Halo's readers."""
    root = tmp_path / "cgroup"
    for relative, text in files.items():
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_text(text)
    (tmp_path / "self-cgroup").write_text(membership)
    monkeypatch.setattr(host, "CGROUP_ROOT", root)
    monkeypatch.setattr(host, "PROC_SELF_CGROUP", tmp_path / "self-cgroup")
    monkeypatch.setattr(hardware, "_CGROUP_ROOT", str(root))
    monkeypatch.setattr(hardware, "_PROC_SELF_CGROUP", str(tmp_path / "self-cgroup"))
    return root


LAYOUTS = {
    "v2 quota on a parent": ("0::/pod/run\n", {"pod/cpu.max": "300000 100000", "pod/run/cpu.max": "max 100000"}),
    "v2 rounded up": ("0::/run\n", {"run/cpu.max": "150000 100000"}),
    "v1 at the mount's root": (
        "4:memory:/docker/x\n3:cpu,cpuacct:/docker/x\n",
        {"cpu/cpu.cfs_quota_us": "200000", "cpu/cpu.cfs_period_us": "100000"},
    ),
    "v1 unlimited": ("3:cpu,cpuacct:/x\n", {"cpu/x/cpu.cfs_quota_us": "-1", "cpu/x/cpu.cfs_period_us": "100000"}),
    "no cgroup": ("", {}),
}


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_the_kit_counts_the_usable_cpus_as_halo_does(tmp_path, monkeypatch, layout):
    """The driver imports nothing of the tree it measures, so the kit keeps its own copy of Halo's count."""
    membership, files = LAYOUTS[layout]
    _cgroups(tmp_path, monkeypatch, membership, files)
    assert host.available_cpu_count() == hardware.available_cpu_count()


def test_a_v2_cgroup_reads_its_cpu_time_and_any_other_cgroup_reads_none(tmp_path, monkeypatch):
    root = _cgroups(tmp_path, monkeypatch, "0::/run\n", {"run/cpu.stat": "usage_usec 2500000\nuser_usec 2000000\n"})
    assert host.find_unified_cgroup() == root / "run"
    assert host.read_cgroup_cpu_seconds(root / "run") == 2.5
    (root / "run" / "cpu.stat").write_text("user_usec 1\n")
    with pytest.raises(ValueError, match="no usage_usec line"):
        host.read_cgroup_cpu_seconds(root / "run")
    _cgroups(tmp_path / "v1", monkeypatch, "3:cpu,cpuacct:/x\n", {"cpu/x/cpuacct.usage": "1"})
    assert host.find_unified_cgroup() is None
    _cgroups(tmp_path / "bare", monkeypatch, "0::/run\n", {"run/cgroup.procs": "1\n"})
    assert host.find_unified_cgroup() is None, "a v2 cgroup without CPU accounting"


def test_a_cgroups_processes_are_listed_from_it_and_every_cgroup_below_it(tmp_path, monkeypatch):
    root = _cgroups(tmp_path, monkeypatch, "0::/\n", {"cgroup.procs": "1\n5\n", "child/cgroup.procs": "20\n"})
    monkeypatch.setattr(host, "read_process_table", lambda: TABLE)
    assert host.resolve_cgroup_processes_outside(root, 10) == [20]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
