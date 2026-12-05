"""competition/relaxed_repeats.py on the reference kit's stand-in checkouts: a listed row at 2 repeats a side through
``run`` and ``rl``, loss_mean's k at 2 launches a side, every other invocation refused with the kit's floor left as it
was, a later plain run at 3 reading the finished pairs back, and the script in a process of its own; a preview of any
row at 1 or 2, whose result no report gives a block."""

import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from scripts.benchmarks.reference import compare, judging
from scripts.benchmarks.reference.rows import load_rows
from tests.common.repo import REPO_ROOT, load_script_module
from tests.cpu.benchmarks.reference_stand_ins import _calls, _rl_result, _rl_row
from tests.cpu.benchmarks.test_reference_compare import (
    _checkout,
    _preparation_checkout,
    _private_interpreter_directories,  # noqa: F401 — autouse fixture: each test's launches watch their own directory
    _visible_gpus,  # noqa: F401 — autouse fixture: the stand-in rows see the GPUs they ask for
    _write_results,
)

SCRIPT = "competition/relaxed_repeats.py"
# What the script lowers, for the rest of its process.
LOWERED = ((judging, "MIN_REPEATS"), (compare, "MIN_REPEATS"), (judging, "LOSS_MEAN_SE_K"))
# What a preview replaces besides: its commands and the row's verdict, and at 1 repeat the noise rule and the point's
# checks.
PREVIEWED = ((compare, "run"), (compare, "judge_rl_results"), (compare, "judge_row"))
AT_ONE = ((judging, "noise_margin"), (judging, "is_within_noise"), (compare, "judge_point"))


@pytest.fixture
def plain_kit(monkeypatch):
    """Sets every rule the script moves back to the kit's own when called, as a fresh process of the plain kit starts,
    and after the test."""
    shipped = [(module, name, getattr(module, name)) for module, name in (*LOWERED, *PREVIEWED, *AT_ONE)]

    def restore():
        for module, name, value in shipped:
            monkeypatch.setattr(module, name, value)

    restore()
    return restore


@pytest.fixture
def relaxed(monkeypatch, plain_kit):
    """The script, loaded as its own process loads it; the import path and bytecode flag it sets are put back after
    the test."""
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(sys, "dont_write_bytecode", sys.dont_write_bytecode)
    return load_script_module(SCRIPT)


def _kit_values() -> list:
    return [getattr(module, name) for module, name in LOWERED]


def _kit_state() -> dict:
    """Every module-level name of the kit's modules in this process, with its value."""
    return {
        (name, key): value
        for name, module in list(sys.modules.items())
        if name.startswith("scripts.benchmarks.reference.")
        for key, value in vars(module).items()
        if not key.startswith("__")
    }


def _listed_checkout(tmp_path: Path, monkeypatch, row: str, **overrides) -> tuple[str, str]:
    """:func:`_checkout` with its first row named ``row``, entered at its root as the script is run; the base and head
    commits."""
    repo, base, head = _checkout(tmp_path, monkeypatch, **{**overrides, "id": row})
    monkeypatch.chdir(repo)
    return base, head


def _run_argv(tmp_path: Path, row: str, base: str, out: Path, *flags: str) -> list[str]:
    return ["run", row, "--base", base, "--out", str(out), "--root", str(tmp_path / "root"), "--timeout", "60", *flags]


def _launched(tmp_path: Path, out: Path) -> list[str]:
    """The run directories, relative to ``out``, of the stand-in launches into ``out`` so far, in launch order."""
    lines = (tmp_path / "calls").read_text().splitlines()
    return [str(Path(line).parent.relative_to(out)) for line in lines if line.startswith(f"{out}/")]


def test_a_listed_row_runs_at_two_repeats_into_a_block_of_two_that_a_plain_run_at_three_tops_up(
    tmp_path, monkeypatch, capsys, relaxed, plain_kit
):
    row = sorted(relaxed.EXCEPTED_ROWS)[0]
    base, _ = _listed_checkout(tmp_path, monkeypatch, row)
    out = tmp_path / "result"
    with pytest.raises(SystemExit, match="--repeats is at least 3, got 2"):
        compare.main(_run_argv(tmp_path, row, base, out, "--repeats", "2"))
    before = _kit_state()
    assert relaxed.main(_run_argv(tmp_path, row, base, out)) == 0, "through the script --repeats defaults to 2"
    moved = {key for key, value in _kit_state().items() if before.get(key) is not value}
    assert moved == {(module.__name__, name) for module, name in LOWERED}, "the script moves no other rule"
    two = json.loads((out / "result.json").read_text())
    assert two["repeats"] == 2 and judging.result_block_problems(two) == []
    assert all("loss_mean" in point["checks"] for point in two["points"])
    measured = [path for path in _launched(tmp_path, out) if path.rpartition("/")[2].startswith(("base-", "head-"))]
    assert sorted(measured) == [
        f"{point}/{side}-{repeat}" for point in ("1024x1", "1024x4") for side in ("base", "head") for repeat in (1, 2)
    ]

    # A fresh process of the plain kit: `report` holds no floor, so it prints the block of 2.
    plain_kit()
    capsys.readouterr()
    assert compare.main(["report", str(out)]) == 0
    block_text = judging.build_result_block(two)
    assert capsys.readouterr().out.endswith(block_text + "\n")
    block = yaml.safe_load(block_text)["result"]
    assert block["repeats"] == 2 and "2 interleaved repeats per side" in block["conditions"]

    finished = len(_launched(tmp_path, out))
    assert compare.main(_run_argv(tmp_path, row, base, out, "--repeats", "3")) == 0
    added = [path for path in _launched(tmp_path, out)[finished:] if "/warm-up-" not in path]
    assert sorted(added) == ["1024x1/base-3", "1024x1/head-3", "1024x4/base-3", "1024x4/head-3"], (
        "the two finished pairs of every point are read back"
    )
    three = json.loads((out / "result.json").read_text())
    assert three["repeats"] == 3 and judging.result_block_problems(three) == []


def test_loss_mean_takes_k_9_925_at_two_launches_a_side_and_the_kits_own_k_at_three(tmp_path, monkeypatch, relaxed):
    """Launch means 0.02 apart on each side make the standard error of the difference 0.02 / sqrt(2): a head 0.12 above
    the base passes at k 9.925 and would fail at 8.4, one 0.16 above fails and would pass at 11.4. At 3 launches a
    side the kit's own k holds: a head 0.1 above fails, as it would pass at 9.925."""
    row, kit_k = sorted(relaxed.EXCEPTED_ROWS)[0], dict(judging.LOSS_MEAN_SE_K)[3]
    checks = ["batch_digests", "step1_loss", "loss_mean"]
    base, _ = _listed_checkout(tmp_path, monkeypatch, row, points=[{"seq": 1024, "batch": 1}], checks=checks)
    launch, shifts = compare.launch, {}

    def shifted(job, point, side, run_dir):
        """The stand-in launch, its losses after step 1 moved by ``shifts`` at its run directory's name."""
        outcome, recording = launch(job, point, side, run_dir)
        first, *later = recording["losses"]
        return outcome, recording | {"losses": [first, *(loss + shifts.get(run_dir.name, 0.0) for loss in later)]}

    monkeypatch.setattr(compare, "launch", shifted)
    verdicts = {}
    for drift, code in ((0.12, 0), (0.16, 1)):
        shifts.update({"base-2": 0.02, "head-1": drift, "head-2": drift + 0.02})
        out = tmp_path / f"drift-{drift}"
        assert relaxed.main(_run_argv(tmp_path, row, base, out)) == code
        result = json.loads((out / "result.json").read_text())
        assert result["repeats"] == 2
        verdicts[drift] = result["points"][0]["checks"]["loss_mean"]
    allowed = 9.925 * 0.02 / math.sqrt(2)
    passed, failed = verdicts[0.12], verdicts[0.16]
    assert passed["pass"] and passed["allowed"] == pytest.approx(allowed)
    assert passed["head_mean"] - passed["base_mean"] == pytest.approx(0.12)
    assert not failed["pass"] and failed["allowed"] == pytest.approx(allowed)
    assert "9.925 standard errors of the difference at 2 launches a side" in failed["outside"][0]

    shifts.update({"base-2": 0.02, "base-3": 0.04, "head-1": 0.1, "head-2": 0.12, "head-3": 0.14})
    out = tmp_path / "three"
    assert relaxed.main(_run_argv(tmp_path, row, base, out, "--repeats", "3")) == 1
    three = json.loads((out / "result.json").read_text())["points"][0]["checks"]["loss_mean"]
    assert three["allowed"] == pytest.approx(kit_k * 0.02 * math.sqrt(2 / 3))
    assert f"{kit_k} standard errors of the difference at 3 launches a side" in three["outside"][0]


def test_rl_takes_two_results_a_side_for_a_listed_row_and_still_takes_three(tmp_path, monkeypatch, relaxed):
    row = sorted(relaxed.EXCEPTED_ROWS)[0]
    base, head = _listed_checkout(tmp_path, monkeypatch, row, **_rl_row())
    results = tmp_path / "rl-results"
    base_files = _write_results(results, "base", [_rl_result(rate, base) for rate in (10.0, 10.1, 9.9)])
    head_files = _write_results(results, "head", [_rl_result(12.0, head)] * 3)

    def rl(main, count: int, out: Path) -> int:
        given = ["--base-results", *base_files[:count], "--head-results", *head_files[:count]]
        return main(["rl", row, "--base", base, *given, "--root", str(tmp_path / "root"), "--out", str(out)])

    with pytest.raises(SystemExit, match="--base-results takes 3 or more results, one per launch, got 2"):
        rl(compare.main, 2, tmp_path / "plain")
    for count in (2, 3):
        assert rl(relaxed.main, count, tmp_path / f"relaxed-{count}") == 0
        result = json.loads((tmp_path / f"relaxed-{count}" / "result.json").read_text())
        assert judging.result_block_problems(result) == []
        block = yaml.safe_load(judging.build_result_block(result))["result"]
        assert result["repeats"] == block["repeats"] == count
        assert f"{count} interleaved repeats per side" in block["conditions"]


def test_every_other_invocation_is_refused_before_any_launch_and_leaves_the_kits_floor(
    tmp_path, monkeypatch, subtests, relaxed
):
    row = sorted(relaxed.EXCEPTED_ROWS)[0]
    base, _ = _listed_checkout(tmp_path, monkeypatch, row)
    root, kit = str(tmp_path / "root"), _kit_values()
    # The stand-in RL row, rl, is on no list.
    two = _write_results(tmp_path / "rl-results", "base", [_rl_result(10.0, base)] * 2)
    refused = {
        "no command": [],
        "an option for a command": ["--help"],
        "list": ["list"],
        "show": ["show", row],
        "data": ["data", row, "--root", root],
        "measure": ["measure", row, "--point", "1024x1", "--root", root],
        "report": ["report", str(tmp_path / "result")],
        "run without a row": ["run"],
        "an option before the row": ["run", "--base", base, row, "--repeats", "2", "--root", root],
        "run of a row not on the list": ["run", "rl", "--base", base, "--root", root],
        "rl of a row not on the list": ["rl", "rl", "--base", base, "--base-results", *two, "--head-results", *two],
        "a listed row's id with a suffix": ["run", f"{row}-x", "--base", base, "--root", root],
        "a prefix of a listed row's id": ["run", row[:-1], "--base", base, "--root", root],
        "report of a listed row's id": ["report", row],
    }
    for case, argv in refused.items():
        with subtests.test(case):
            with pytest.raises(SystemExit, match="compare.py`, whose `run` and `rl` take 3 repeats or more"):
                relaxed.main(argv)
            assert _kit_values() == kit
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="not from the current directory"):
        relaxed.main(["run", row, "--base", base, "--root", root])
    assert _kit_values() == kit and kit[:2] == [3, 3] and _calls(tmp_path) == 0


def test_the_listed_rows_are_rows_of_the_kit(relaxed):
    rows = load_rows()
    assert relaxed.EXCEPTED_ROWS, "an empty list excepts nothing"
    assert not relaxed.EXCEPTED_ROWS - rows.keys(), sorted(relaxed.EXCEPTED_ROWS - rows.keys())


def test_in_a_process_of_its_own_the_script_runs_the_kit_of_the_current_directory_and_writes_no_bytecode_there(
    tmp_path, relaxed
):
    """From the checkout's root, run in place or copied beside another kit and modules named as those it imports, which
    Python would import first, a listed row passes the floor at 2 and stops at the next check, and compare.py still
    refuses 2 after it; run from a directory other than the checkout it imports the kit of, the script stops before the
    floor moves."""
    rows = load_rows()
    # Past the floor a row run by hand says so and a training row stops at the GPU check; a preparation row would go on
    # to export the base and build its data.
    row = next(
        row
        for row in sorted(relaxed.EXCEPTED_ROWS)
        if rows[row]["status"] == "manual" or rows[row]["launcher"] in ("torchrun", "python")
    )
    past_the_floor = f"{row} is run by hand: " if rows[row]["status"] == "manual" else f"{row} trains on "
    outside = tmp_path / "outside"
    decoy = outside / Path(compare.__file__).relative_to(REPO_ROOT)
    decoy.parent.mkdir(parents=True)
    decoy.write_text('raise SystemExit("the kit beside the script")\n')
    for name in ("yaml.py", "pathlib.py"):
        (outside / name).write_text('raise SystemExit("a module beside the script")\n')
    shutil.copy(REPO_ROOT / SCRIPT, outside)
    cache = tmp_path / "pycache"
    environment = {name: value for name, value in os.environ.items() if name != "PYTHONDONTWRITEBYTECODE"}
    environment |= {"CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(REPO_ROOT), "PYTHONPYCACHEPREFIX": str(cache)}

    def stop(script: Path, cwd: Path) -> str:
        """The last line ``script`` prints, run on the listed row at 2 repeats; an exit's message comes last."""
        command = [sys.executable, str(script), "run", row, "--base", "HEAD", "--repeats", "2"]
        run = subprocess.run(command, cwd=cwd, env=environment, capture_output=True, text=True, check=False)
        return (run.stdout + run.stderr).strip().splitlines()[-1]

    for script in (REPO_ROOT / SCRIPT, outside / Path(SCRIPT).name):
        assert (line := stop(script, REPO_ROOT)).startswith(past_the_floor), line
    assert stop(Path(compare.__file__), REPO_ROOT) == "--repeats is at least 3, got 2"
    elsewhere = stop(REPO_ROOT / SCRIPT, tmp_path)
    assert elsewhere.startswith(f"the kit was imported from {REPO_ROOT}, not from the current directory"), elsewhere
    assert not list(cache.joinpath(*REPO_ROOT.parts[1:]).rglob("*.pyc"))


def _moved(before: dict) -> set[tuple[str, str]]:
    return {key for key, value in _kit_state().items() if before.get(key) is not value}


def test_a_preview_measures_a_cpu_row_at_one_and_two_repeats_into_a_result_no_report_gives_a_block(
    tmp_path, monkeypatch, capsys, relaxed, plain_kit
):
    """A head 0.4% faster than the base, on a row with no 2-repeat exception. At 1 repeat, the default, the point's
    speedup is the bare ratio of its two launches with no noise margin and no gain; at 2 the kit's noise rule counts
    it as no change. Each result lists the preview's mark as its only failure, so the plain kit's report prints no
    block. With no --out, a preview writes under <root>/previews/<row>."""
    repo, base, _ = _preparation_checkout(tmp_path, monkeypatch)
    monkeypatch.chdir(repo)
    monkeypatch.setenv("FAKE_HEAD_RATE", "1004")
    for repeats, flags, moved in (
        (1, [], {*LOWERED, *PREVIEWED, *AT_ONE}),
        (2, ["--repeats", "2"], {*LOWERED, *PREVIEWED}),
    ):
        plain_kit()
        before, out, mark = _kit_state(), tmp_path / f"preview-{repeats}", relaxed._preview_mark(repeats)
        capsys.readouterr()
        assert relaxed.main(["preview", *_run_argv(tmp_path, "p", base, out, *flags)]) == 1, "a preview never passes"
        assert _moved(before) == {(module.__name__, name) for module, name in moved}, "the preview moves no other rule"
        printed = capsys.readouterr().out
        assert printed.startswith(f"[preview] {mark}\n") and f"\nFAIL {mark}\n" in printed
        result = json.loads((out / "result.json").read_text())
        (point,) = result["points"]
        assert result["repeats"] == repeats and result["row"] == "p"
        assert result["verdict"]["preview"] and not result["verdict"]["pass"] and result["verdict"]["failed"] == [mark]
        assert {name: check["pass"] for name, check in point["checks"].items()} == dict.fromkeys(
            ("inputs", "batch_digests", "cold_launches", "whole_launch"), True
        )
        assert _launched(tmp_path, out) == [
            *("sample/warm-up-head", "sample/warm-up-base", "sample/base-1", "sample/head-1"),
            *(("sample/head-2", "sample/base-2") if repeats == 2 else ()),
        ]
        if repeats == 1:
            assert (point["noise_margin"], point["within_noise"]) == (None, None)
            assert point["speedup"] == pytest.approx(1005 / 1001)
            assert (result["verdict"]["gain"], result["verdict"]["points_outside_noise"]) == (None, None)
            assert result["verdict"]["preview_raw_gain"] == pytest.approx(1005 / 1001)
            assert printed.endswith(
                "[preview] raw gain over 1 of 1 points: 1.004 (+0.4%), the geometric mean of one launch a side with "
                "no noise margin, never a judged result\n"
            )
            assert "; loss_mean, where the row lists it, is not computed; " in mark
            assert mark.endswith("band is its floor alone, so a FAIL there may be noise to confirm at 2 repeats")
        else:
            assert mark == "PREVIEW at 2 repeats per side, never a judged result"
            assert "preview_raw_gain" not in result["verdict"] and "raw gain" not in printed
            assert point["within_noise"] and point["speedup"] == result["verdict"]["gain"] == 1.0
        # A fresh process of the plain kit.
        plain_kit()
        assert compare.main(["report", str(out)]) == 1
        report = capsys.readouterr().out
        assert f"\nFAIL {mark}\n" in report and report.endswith(f"No result block:\n- a check failed: {mark}\n")
        assert judging.result_block_problems(result) == [f"a check failed: {mark}"]
        with pytest.raises(ValueError, match="no result block: a check failed: PREVIEW"):
            judging.build_result_block(result)
        unbanded = "gain (geometric mean over 1 of 1 points): -\n"
        assert (unbanded in report) == (repeats == 1) and ("(within noise)" in report) == (repeats == 2)
    plain_kit()
    root = tmp_path / "root"
    assert relaxed.main(["preview", "run", "p", "--base", base, "--root", str(root), "--timeout", "60"]) == 1
    assert (root / "previews" / "p" / "result.json").is_file() and not (root / "results").exists(), (
        "with no --out a preview writes beside the kit's results, not where a later run would read it back"
    )


def test_a_preview_at_one_repeat_judges_each_check_one_launch_a_side_allows_and_a_plain_run_at_three_tops_it_up(
    tmp_path, monkeypatch, relaxed, plain_kit
):
    """A training row at 1 repeat: finite_loss, batch_digests, step1_loss and loss_band are judged, and a head whose
    loss drifts at step 3 fails loss_band; loss_mean is left out. A plain run at 3 into the same directory reads the
    preview's launches back, and its result, unmarked, gives a block."""
    base, _ = _listed_checkout(tmp_path, monkeypatch, "r")
    out, mark = tmp_path / "one", relaxed._preview_mark(1)
    assert relaxed.main(["preview", *_run_argv(tmp_path, "r", base, out)]) == 1
    one = json.loads((out / "result.json").read_text())
    assert one["repeats"] == 1 and one["verdict"]["failed"] == [mark]
    assert one["verdict"]["preview_raw_gain"] == pytest.approx(1501 / 1001) and one["verdict"]["gain"] is None
    assert [point["key"] for point in one["points"]] == ["1024x1", "1024x4"]
    for point in one["points"]:
        assert {name: check["pass"] for name, check in point["checks"].items()} == dict.fromkeys(
            ("finite_loss", "batch_digests", "step1_loss", "loss_band"), True
        )
        assert point["speedup"] == pytest.approx(1501 / 1001) and point["noise_margin"] is None

    monkeypatch.setenv("FAKE_HEAD", "late-loss")
    plain_kit()
    drift = tmp_path / "drift"
    assert relaxed.main(["preview", *_run_argv(tmp_path, "r", base, drift, "--points", "1024x1")]) == 1
    assert json.loads((drift / "result.json").read_text())["verdict"]["failed"] == [mark, "seq 1k, batch 1: loss_band"]
    monkeypatch.delenv("FAKE_HEAD")

    plain_kit()
    finished = len(_launched(tmp_path, out))
    assert compare.main(_run_argv(tmp_path, "r", base, out, "--repeats", "3")) == 0
    added = [path for path in _launched(tmp_path, out)[finished:] if "/warm-up-" not in path]
    assert sorted(added) == [
        f"{point}/{side}-{repeat}" for point in ("1024x1", "1024x4") for side in ("base", "head") for repeat in (2, 3)
    ], "the preview's launch of every point is read back"
    three = json.loads((out / "result.json").read_text())
    assert three["repeats"] == 3 and "preview" not in three["verdict"] and judging.result_block_problems(three) == []
    assert all("loss_mean" in point["checks"] for point in three["points"])


def test_a_preview_judges_an_rl_row_from_one_or_two_results_a_side(tmp_path, monkeypatch, capsys, relaxed, plain_kit):
    repo, base, head = _checkout(tmp_path, monkeypatch)
    monkeypatch.chdir(repo)
    results = tmp_path / "rl-results"
    base_files = _write_results(results, "base", [_rl_result(rate, base) for rate in (10.0, 10.2)])
    head_files = _write_results(results, "head", [_rl_result(12.0, head)] * 2)
    for count, speedup in ((1, 12.0 / 10.0), (2, 12.0 / 10.1)):
        plain_kit()
        out, mark = tmp_path / f"rl-{count}", relaxed._preview_mark(count)
        given = ["--base-results", *base_files[:count], "--head-results", *head_files[:count]]
        argv = ["preview", "rl", "rl", "--base", base, *given, "--root", str(tmp_path / "root"), "--out", str(out)]
        capsys.readouterr()
        assert relaxed.main(argv) == 1
        raw_gain = (
            "[preview] raw gain over 1 of 1 points: 1.200 (+20.0%), the geometric mean of one launch a side with no "
            "noise margin, never a judged result\n"
        )
        assert capsys.readouterr().out.endswith(
            f"No result block:\n- a check failed: {mark}\n" + (raw_gain if count == 1 else "")
        )
        result = json.loads((out / "result.json").read_text())
        assert result["verdict"].get("preview_raw_gain") == (pytest.approx(1.2) if count == 1 else None)
        (point,) = result["points"]
        assert result["repeats"] == count and result["verdict"]["failed"] == [mark]
        assert all(check["pass"] for check in point["checks"].values())
        assert point["speedup"] == pytest.approx(speedup) and (point["noise_margin"] is None) == (count == 1)


def test_a_preview_refuses_another_command_or_count_or_directory_and_judged_runs_keep_their_floors(
    tmp_path, monkeypatch, subtests, relaxed, plain_kit
):
    row = sorted(relaxed.EXCEPTED_ROWS)[0]
    base, _ = _listed_checkout(tmp_path, monkeypatch, row)
    root, kit, result = str(tmp_path / "root"), _kit_values(), str(tmp_path / "result")
    refused = {
        "no command": [],
        "list": ["list"],
        "show": ["show", row],
        "measure": ["measure", row, "--point", "1024x1", "--root", root],
        "report": ["report", result],
        "the row first": [row, "run"],
    }
    for case, argv in refused.items():
        with subtests.test(case):
            with pytest.raises(SystemExit, match=r"a preview runs `preview run <row> \[...\]`"):
                relaxed.main(["preview", *argv])
            assert _kit_values() == kit
    three = ["a.json", "b.json", "c.json"]
    counts = {
        "run at 3": _run_argv(tmp_path, row, base, Path(result), "--repeats", "3"),
        "rl at 3": ["rl", "rl", "--base", base, "--base-results", *three, "--head-results", *three, "--root", root],
    }
    for case, argv in counts.items():
        with subtests.test(case):
            plain_kit()
            with pytest.raises(SystemExit, match="a preview takes 1 or 2 repeats a side, got 3"):
                relaxed.main(["preview", *argv])
    for main, floor in ((relaxed.main, 2), (compare.main, 3)):
        plain_kit()
        with pytest.raises(SystemExit, match=f"--repeats is at least {floor}, got 1"):
            main(_run_argv(tmp_path, row, base, Path(result), "--repeats", "1"))
    monkeypatch.chdir(tmp_path)
    plain_kit()
    with pytest.raises(SystemExit, match="not from the current directory"):
        relaxed.main(["preview", "run", row, "--base", base, "--root", root])
    assert _kit_values() == kit and _calls(tmp_path) == 0


def test_in_a_process_of_its_own_a_preview_takes_any_row_at_one_repeat_and_refuses_three(tmp_path, relaxed):
    """Run from the checkout's root, a preview of a row with no 2-repeat exception passes the floor at 1 and stops at
    the GPU check, refuses 3, and compare.py still refuses 1 after it."""
    rows = load_rows()
    row = next(
        row
        for row in sorted(rows)
        if row not in relaxed.EXCEPTED_ROWS
        and rows[row]["status"] == "ready"
        and rows[row]["launcher"] in ("torchrun", "python")
    )
    cache = tmp_path / "pycache"
    environment = {name: value for name, value in os.environ.items() if name != "PYTHONDONTWRITEBYTECODE"}
    environment |= {"CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(REPO_ROOT), "PYTHONPYCACHEPREFIX": str(cache)}

    def lines(script: Path, *argv: str) -> list[str]:
        command = [sys.executable, str(script), *argv]
        run = subprocess.run(command, cwd=REPO_ROOT, env=environment, capture_output=True, text=True, check=False)
        return (run.stdout + run.stderr).strip().splitlines()

    preview = lines(REPO_ROOT / SCRIPT, "preview", "run", row, "--base", "HEAD")
    assert f"[preview] {relaxed._preview_mark(1)}" in preview and preview[-1].startswith(f"{row} trains on "), preview
    three = lines(REPO_ROOT / SCRIPT, "preview", "run", row, "--base", "HEAD", "--repeats", "3")
    assert three[-1].startswith("a preview takes 1 or 2 repeats a side, got 3"), three
    assert lines(Path(compare.__file__), "run", row, "--base", "HEAD", "--repeats", "1")[-1] == (
        "--repeats is at least 3, got 1"
    )
    assert not list(cache.joinpath(*REPO_ROOT.parts[1:]).rglob("*.pyc"))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
