"""competition/relaxed_repeats.py on the reference kit's stand-in checkouts: a listed row at 2 repeats a side through
``run`` and ``rl``, loss_mean's k at 2 launches a side, every other invocation refused with the kit's floor left as it
was, a later plain run at 3 reading the finished pairs back, and the script in a process of its own."""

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
    _private_interpreter_directories,  # noqa: F401 — autouse fixture: each test's launches watch their own directory
    _visible_gpus,  # noqa: F401 — autouse fixture: the stand-in rows see the GPUs they ask for
    _write_results,
)

SCRIPT = "competition/relaxed_repeats.py"
# What the script lowers, for the rest of its process.
LOWERED = ((judging, "MIN_REPEATS"), (compare, "MIN_REPEATS"), (judging, "LOSS_MEAN_SE_K"))


@pytest.fixture
def plain_kit(monkeypatch):
    """Sets the kit's floor and loss_mean's k back to the kit's own when called, as a fresh process of the plain kit
    starts, and after the test."""
    shipped = [(module, name, getattr(module, name)) for module, name in LOWERED]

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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
