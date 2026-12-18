"""What the kit reads of the host from ``/proc`` and the cgroup filesystem: the process table, a process's ancestors and
descendants, the CPUs a process may use, and the CPU time and processes of its cgroup; and a process made the subreaper
of what it starts. The driver imports nothing from the tree it measures, so the CPU count is the kit's own copy of
Halo's rule (``halo.hardware.available_cpu_count``)."""

from __future__ import annotations

import ctypes
import math
import os
from collections import defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import NamedTuple

PROC_SELF_CGROUP = Path("/proc/self/cgroup")
CGROUP_ROOT = Path("/sys/fs/cgroup")
PR_SET_CHILD_SUBREAPER = 36


class ProcessStat(NamedTuple):
    """A process's ``/proc/<pid>/stat``: its parent, its start in clock ticks after boot, which tells it from a later
    process that reuses its pid, its state, and the CPU ticks it and the children it reaped used."""

    parent: int
    start: int
    state: str
    cpu_ticks: int


def read_process_table() -> dict[int, ProcessStat]:
    """Every process by pid."""
    table = {}
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = stat.read_text().rsplit(")", 1)[1].split()
        except OSError:  # exited between the listing and the read
            continue
        cpu_ticks = sum(int(ticks) for ticks in fields[11:15])
        table[int(stat.parent.name)] = ProcessStat(int(fields[1]), int(fields[19]), fields[0], cpu_ticks)
    return table


def resolve_descendants(table: Mapping[int, ProcessStat], pids: Iterable[int]) -> set[int]:
    """Every process of ``table`` below ``pids``, by parent; ``pids`` themselves are not among them."""
    children = defaultdict(list)
    for pid, stat in table.items():
        children[stat.parent].append(pid)
    found: set[int] = set()
    pending = [child for pid in pids for child in children[pid]]
    while pending:
        if (pid := pending.pop()) not in found:
            found.add(pid)
            pending += children[pid]
    return found


def resolve_ancestors(table: Mapping[int, ProcessStat], pid: int) -> set[int]:
    """Every process of ``table`` above ``pid``, by parent, up to the first one the table does not hold."""
    found: set[int] = set()
    while pid in table and (pid := table[pid].parent) in table and pid not in found:
        found.add(pid)
    return found


def _read_cgroup_file(path: Path) -> str | None:
    """``path`` stripped, or None where unreadable (another cgroup version, a level the mount hides, no cgroup)."""
    try:
        return path.read_text().strip()
    except OSError:
        return None


def _own_cgroup_dirs() -> list[Path]:
    """The directories of this process's cgroup and every ancestor up to the mount, in v2's unified hierarchy and v1's
    cpu controller. A level the mount does not show reads as no quota, so the walk still reaches the mount's root: v1
    Docker mounts the container's own cgroup there, which ``/proc/self/cgroup`` names by its host path."""
    dirs = []
    for line in (_read_cgroup_file(PROC_SELF_CGROUP) or "").splitlines():
        _, controllers, path = line.split(":", 2)
        if controllers and "cpu" not in controllers.split(","):
            continue
        mount = CGROUP_ROOT / "cpu" if controllers else CGROUP_ROOT
        parts = [part for part in path.split("/") if part]
        dirs += [mount.joinpath(*parts[:depth]) for depth in range(len(parts) + 1)]
    return dirs


def _cpu_quota_at(directory: Path) -> int | None:
    """CPUs the cgroup at ``directory`` allows, rounded up, or None: v2's ``cpu.max`` (``"<quota> <period>"``, ``max``
    when unlimited), else v1's ``cpu.cfs_quota_us`` (``-1`` when unlimited) over ``cpu.cfs_period_us``."""
    cpu_max = _read_cgroup_file(directory / "cpu.max")
    if cpu_max is not None:
        quota, period = cpu_max.split()
    else:
        quota = _read_cgroup_file(directory / "cpu.cfs_quota_us")
        period = _read_cgroup_file(directory / "cpu.cfs_period_us")
    if quota is None or period is None or quota == "max" or int(quota) < 0:
        return None
    return math.ceil(int(quota) / int(period))


def available_cpu_count() -> int:
    """This process's affinity set, capped by the tightest CPU quota on its cgroup and the cgroups above it, which
    affinity does not show (``docker --cpus``, a Kubernetes CPU limit, a systemd ``CPUQuota``)."""
    count = max(1, len(os.sched_getaffinity(0)))
    quotas = [quota for quota in map(_cpu_quota_at, _own_cgroup_dirs()) if quota is not None]
    return min([count, *quotas])


def find_unified_cgroup() -> Path | None:
    """This process's cgroup in the v2 hierarchy when it accounts CPU time there (``cpu.stat``), else None."""
    for line in (_read_cgroup_file(PROC_SELF_CGROUP) or "").splitlines():
        hierarchy, controllers, path = line.split(":", 2)
        if hierarchy == "0" and not controllers:
            cgroup = CGROUP_ROOT.joinpath(*(part for part in path.split("/") if part))
            return cgroup if (cgroup / "cpu.stat").is_file() else None
    return None


def read_cgroup_cpu_seconds(cgroup: Path) -> float:
    """The CPU seconds every process of ``cgroup`` and the cgroups below it has used, ``usage_usec`` of its
    ``cpu.stat``."""
    for line in (cgroup / "cpu.stat").read_text().splitlines():
        name, _, value = line.partition(" ")
        if name == "usage_usec":
            return int(value) / 1e6
    raise ValueError(f"{cgroup / 'cpu.stat'} holds no usage_usec line")


def ensure_child_subreaper() -> None:
    """Make this process the subreaper of every process it starts, so a process one of them leaves running, double-forked
    or not, stays below it instead of moving to init, where nothing would find it."""
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "prctl(PR_SET_CHILD_SUBREAPER) failed")


def resolve_processes_outside(listed: Iterable[int], table: Mapping[int, ProcessStat], pid: int) -> list[int]:
    """The live processes of ``listed`` that are not ``pid``, an ancestor of it or a descendant of it in ``table``. One
    the table does not hold has exited since it was listed."""
    own = {pid} | resolve_ancestors(table, pid) | resolve_descendants(table, [pid])
    return sorted(other for other in set(listed) - own if other in table and table[other].state != "Z")


def resolve_cgroup_processes_outside(cgroup: Path, pid: int) -> list[int]:
    """:func:`resolve_processes_outside` of every process of ``cgroup`` and the cgroups below it, listed before the
    process table is read."""
    listed = [int(line) for procs in cgroup.rglob("cgroup.procs") for line in (_read_cgroup_file(procs) or "").split()]
    return resolve_processes_outside(listed, read_process_table(), pid)
