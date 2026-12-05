"""Runs the reference kit of the checkout in the current directory below its floor of repeats a side. No kit file
changes: every rule it moves is set in this process. From the root of the checkout, inside the Halo image: `python
<this file> run <row> --base <commit> [compare.py's run options]` or `rl <row> [...]` measures a row of EXCEPTED_ROWS at
2 repeats; `python <this file> preview run|rl <row> [...]` measures any row at 1 repeat (the default) or 2, a PREVIEW
that `compare.py report` gives no result block. Then `compare.py report <dir>` as usual."""

import os
import sys

# The checkout measured is the current directory. It takes the place Python gives this file's directory at the head
# of the import path, before any import searches that path, so nothing beside a downloaded copy is imported.
sys.path[0] = os.getcwd()
# Before the kit's import: compare.py sets it too, but Python caches an imported module's bytecode before running it.
sys.dont_write_bytecode = True

import functools  # noqa: E402
import json  # noqa: E402
from collections.abc import Callable, Mapping, Sequence  # noqa: E402
from pathlib import Path  # noqa: E402

from scripts.benchmarks.reference import compare, judging  # noqa: E402
from scripts.benchmarks.reference.rows import resolve_root  # noqa: E402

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
# The kit's own floor, read before this process moves it.
KIT_FLOOR = judging.MIN_REPEATS
PREVIEW_REPEATS = (1, 2)


def _refusal(argv: Sequence[str]) -> str | None:
    """Why ``argv`` keeps the kit's own floor; None for `run` or `rl` with a row of EXCEPTED_ROWS right after it."""
    if not argv or argv[0] not in ("run", "rl"):
        return "the command must be `run` or `rl`"
    if len(argv) < 2 or argv[1] not in EXCEPTED_ROWS:
        return f"the argument right after `{argv[0]}` must be one of the rows {', '.join(sorted(EXCEPTED_ROWS))}"
    return None


def _verify_checkout() -> None:
    """Raises SystemExit when the kit was imported from another checkout than the current directory."""
    if (checkout := Path.cwd().resolve()) != compare.REPO_ROOT.resolve():
        raise SystemExit(
            f"the kit was imported from {compare.REPO_ROOT}, not from the current directory {checkout}: run this "
            "from the root of the checkout you measure"
        )


def _patch_floor(floor: int) -> None:
    """The kit's repeat floor at ``floor``, and loss_mean's k for :data:`FLOOR` launches a side."""
    judging.MIN_REPEATS = compare.MIN_REPEATS = floor
    judging.LOSS_MEAN_SE_K = ((FLOOR, LOSS_MEAN_K_AT_FLOOR), *judging.LOSS_MEAN_SE_K)


def _preview_mark(repeats: int) -> str:
    """The failure a preview's verdict lists first, so that no result block comes of it."""
    unspread = (
        ". One launch a side has no spread: each point's speedup is the ratio of its two launches, with no noise margin "
        "and no verdict; loss_mean, where the row lists it, is not computed; a loss or signal check's band is its floor "
        "alone, so a FAIL there may be noise to confirm at 2 repeats"
        if repeats == 1
        else ""
    )
    return f"PREVIEW at {repeats} {'repeat' if repeats == 1 else 'repeats'} per side, never a judged result{unspread}"


def _no_margin(base: Sequence[float], head: Sequence[float]) -> None:
    """The noise rule at one launch a side: no margin, so no point counts as a change or as none, and the kit's
    speedup is then the bare ratio of the two launches."""
    return None


def _judge_point_at_one(judge_point: Callable, point, base, head, checks: Sequence[str], *rest, **options) -> dict:
    """``judge_point`` without loss_mean, whose k needs more than one launch a side."""
    return judge_point(point, base, head, [name for name in checks if name != "loss_mean"], *rest, **options)


def _judge_preview_row(judge_row: Callable, repeats: int, points: Sequence[Mapping]) -> dict:
    """``judge_row(points)`` as a preview's verdict: never a pass, :func:`_preview_mark` first among its failures. At 1
    repeat it carries no gain, since the report's gain line counts points outside a noise margin that no point has;
    the geometric mean of the points' bare ratios goes under ``preview_raw_gain``."""
    verdict = judge_row(points)
    unbanded = (
        {"gain": None, "points_outside_noise": None, "preview_raw_gain": verdict["gain"]} if repeats == 1 else {}
    )
    failed = [_preview_mark(repeats), *verdict["failed"]]
    return verdict | unbanded | {"failed": failed, "pass": False, "preview": True}


def _raw_gain_line(out: Path) -> str | None:
    """The last line of a 1-repeat preview, from the result under ``out``: the geometric mean of its points' bare
    ratios, which the report's gain line leaves out. None when the run wrote no such result."""
    path = out / "result.json"
    result = json.loads(path.read_text()) if path.is_file() else {}
    verdict = result.get("verdict", {})
    if "preview_raw_gain" not in verdict:
        return None
    gain = verdict["preview_raw_gain"]
    count = f"{verdict['points_measured']} of {len(result['points'])} points"
    if gain is None:
        return f"[preview] raw gain over {count}: -"
    return (
        f"[preview] raw gain over {count}: {gain:.3f} ({gain - 1:+.1%}), the geometric mean of one launch a side "
        "with no noise margin, never a judged result"
    )


def _run_preview(command: Callable, args, repeats: int) -> int:
    """compare.py's ``command`` (``run`` or ``rl``) on ``args`` as a preview at ``repeats`` a side, judged as
    :func:`_judge_preview_row` says, with :func:`_no_margin` and no loss_mean at 1 repeat, its result under
    ``<root>/previews/<row>`` unless ``--out`` names a directory. A 1-repeat preview ends with
    :func:`_raw_gain_line`. A count outside :data:`PREVIEW_REPEATS` raises SystemExit before any launch."""
    if repeats not in PREVIEW_REPEATS:
        raise SystemExit(
            f"a preview takes 1 or 2 repeats a side, got {repeats}: measure {KIT_FLOOR} or more with "
            "`python scripts/benchmarks/reference/compare.py`"
        )
    # Not the kit's <root>/results/<row>, so a later run at the kit's floor reads back none of the preview's launches.
    args.out = args.out or str(resolve_root(args.root)[0] / "previews" / args.row)
    if repeats == 1:
        judging.noise_margin = judging.is_within_noise = _no_margin
        compare.judge_point = functools.partial(_judge_point_at_one, compare.judge_point)
    compare.judge_row = functools.partial(_judge_preview_row, compare.judge_row, repeats)
    print(f"[preview] {_preview_mark(repeats)}", flush=True)  # noqa: T201
    status = command(args)
    if (line := _raw_gain_line(Path(args.out))) is not None:
        print(line, flush=True)  # noqa: T201
    return status


def _preview(argv: Sequence[str]) -> int:
    """``compare.main(argv)`` for `run` or `rl` of any row, each a preview (:func:`_run_preview`), with the kit's
    floor at 1, where `run`'s ``--repeats`` defaults. Another command, or a kit imported from another checkout than
    the current directory, raises SystemExit before any rule moves."""
    if not argv or argv[0] not in ("run", "rl"):
        raise SystemExit("a preview runs `preview run <row> [...]` or `preview rl <row> [...]`")
    _verify_checkout()
    _patch_floor(min(PREVIEW_REPEATS))
    run, judge_rl_results = compare.run, compare.judge_rl_results
    compare.run = lambda args: _run_preview(run, args, args.repeats)
    compare.judge_rl_results = lambda args: _run_preview(judge_rl_results, args, len(args.base_results))
    return compare.main(argv)


def main(argv: Sequence[str]) -> int:
    """``compare.main(argv)`` with the kit's repeat floor at :data:`FLOOR` and loss_mean's k for it, or
    :func:`_preview` after `preview`. An invocation :func:`_refusal` gives a reason for, or a kit imported from another
    checkout than the current directory, raises SystemExit before the floor moves."""
    if argv and argv[0] == "preview":
        return _preview(argv[1:])
    if reason := _refusal(argv):
        raise SystemExit(
            f"no {FLOOR}-repeat exception: {reason}. Run anything else with "
            f"`python scripts/benchmarks/reference/compare.py`, whose `run` and `rl` take {KIT_FLOOR} repeats or "
            "more, or try any row at 1 or 2 repeats as a preview that is never judged: `preview run <row> [...]`"
        )
    _verify_checkout()
    _patch_floor(FLOOR)
    return compare.main(argv)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
