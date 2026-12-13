"""Counts this process's gloo work-loop threads through procfs."""

import os


def gloo_work_loop_threads() -> int:
    """This process's live gloo work-loop threads, by the name torch gives them: a ``ProcessGroupGloo`` keeps its own
    until the object is freed, whether or not ``destroy_process_group`` ran. Zero where there is no procfs."""
    if not os.path.isdir("/proc/self/task"):
        return 0
    count = 0
    for thread in os.listdir("/proc/self/task"):
        try:
            with open(f"/proc/self/task/{thread}/comm") as name:
                count += name.read().strip() == "pt_gloo_runloop"
        except (FileNotFoundError, ProcessLookupError):  # the thread exited after the listing
            pass
    return count
