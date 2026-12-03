"""Runs the reference kit of the checkout in the current directory at 2 repeats a side, for the rows of EXCEPTED_ROWS
only. No kit file changes: the kit's repeat floor, and loss_mean's k for 2 launches a side, are set in this process.
From the root of the checkout, inside the Halo image: `python <this file> run <row> --base <commit> [compare.py's run
options]` or `python <this file> rl <row> [...]`, then `compare.py report <dir>` as usual."""

import os
import sys

# The checkout measured is the current directory. It takes the place Python gives this file's directory at the head
# of the import path, before any import searches that path, so nothing beside a downloaded copy is imported.
sys.path[0] = os.getcwd()
# Before the kit's import: compare.py sets it too, but Python caches an imported module's bytecode before running it.
sys.dont_write_bytecode = True

from collections.abc import Sequence  # noqa: E402
from pathlib import Path  # noqa: E402

from scripts.benchmarks.reference import compare, judging  # noqa: E402

FLOOR = 2
# Student's t at 99% two-sided with 2 degrees of freedom, those of the pooled variance at 2 launches a side: the kit's
# 4.55 at 3 a side sits at t's 4.604 with 4.
LOSS_MEAN_K_AT_FLOOR = 9.925
EXCEPTED_ROWS = frozenset(
    {
        "muse-spark-open-sft-lora-ep8",
        "muse-spark-open-offline-grpo-ep8",
        "muse-glimmer-30b-offline-grpo-fsdp2",
        "muse-glimmer-30b-weight-sync-fsdp2",
    }
)


def _refusal(argv: Sequence[str]) -> str | None:
    """Why ``argv`` keeps the kit's own floor; None for `run` or `rl` with a row of EXCEPTED_ROWS right after it."""
    if not argv or argv[0] not in ("run", "rl"):
        return "the command must be `run` or `rl`"
    if len(argv) < 2 or argv[1] not in EXCEPTED_ROWS:
        return f"the argument right after `{argv[0]}` must be one of the rows {', '.join(sorted(EXCEPTED_ROWS))}"
    return None


def main(argv: Sequence[str]) -> int:
    """``compare.main(argv)`` with the kit's repeat floor at :data:`FLOOR` and loss_mean's k for it. An invocation
    :func:`_refusal` gives a reason for, or a kit imported from another checkout than the current directory, raises
    SystemExit before the floor moves."""
    if reason := _refusal(argv):
        raise SystemExit(
            f"no {FLOOR}-repeat exception: {reason}. Run anything else with "
            f"`python scripts/benchmarks/reference/compare.py`, whose `run` and `rl` take {judging.MIN_REPEATS} "
            "repeats or more"
        )
    if (checkout := Path.cwd().resolve()) != compare.REPO_ROOT.resolve():
        raise SystemExit(
            f"the kit was imported from {compare.REPO_ROOT}, not from the current directory {checkout}: run this "
            "from the root of the checkout you measure"
        )
    judging.MIN_REPEATS = compare.MIN_REPEATS = FLOOR
    judging.LOSS_MEAN_SE_K = ((FLOOR, LOSS_MEAN_K_AT_FLOOR), *judging.LOSS_MEAN_SE_K)
    return compare.main(argv)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
