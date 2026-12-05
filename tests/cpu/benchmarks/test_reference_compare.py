"""The reference kit's command line and runs: the launch plan and its counts, ``run`` and ``measure`` on stand-in
launches (the largest batch, warm-ups, resumes, stale results and refusals), preparation rows end to end, an RL row's
verdict from rl_metrics.py results, and the base commit's flag."""

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
import yaml
from huggingface_hub.errors import LocalEntryNotFoundError

from scripts.benchmarks.reference import compare, data, judging, launching, provenance
from scripts.benchmarks.reference.rows import (
    CHECKS,
    FIXED_LENGTH_METHODS,
    TOKENIZER_FILES,
    Point,
    data_dir,
    resolve_points,
    row_point_label,
    sample_path,
)
from tests.cpu.benchmarks.reference_stand_ins import (
    SAMPLE,
    SCORER,
    _apply_affinity,
    _bytecode_cache,
    _calls,
    _git,
    _preparation_row,
    _preparation_tree,
    _rl_result,
    _rl_row,
    _row,
    _tree,
)


@pytest.fixture(autouse=True)
def _visible_gpus(monkeypatch):
    """The stand-in launches train nothing, so every test sees the GPUs its rows ask for."""
    monkeypatch.setattr(launching.torch.cuda, "device_count", lambda: 8)


@pytest.fixture(autouse=True)
def _private_interpreter_directories(monkeypatch, tmp_path):
    """The interpreter's own directories are shared with every other test process, which may write into them during a
    run, so each test's runs hold a directory of their own in their place."""
    interpreter = tmp_path / "interpreter"
    interpreter.mkdir()
    for module in (compare, launching):
        monkeypatch.setattr(module, "interpreter_directories", lambda: [interpreter])


def test_launch_plan_pairs_each_repeat_and_alternates_which_side_runs_first():
    points = [Point(1024, 1), Point(2048, 1)]
    plan = compare.launch_plan(points, 3)
    assert len(plan) == 12
    pairs = [plan[index : index + 2] for index in range(0, len(plan), 2)]
    assert all({side for _, side, _ in pair} == set(judging.SIDES) and pair[0][2] == pair[1][2] for pair in pairs)
    firsts = [pair[0][1] for pair in pairs]
    assert firsts == ["base", "head", "base", "head", "base", "head"]
    with pytest.raises(ValueError, match="at least 3"):
        compare.launch_plan(points, 2)


def test_a_max_point_resolving_to_an_existing_point_is_measured_and_counted_once():
    resolved = resolve_points([Point(1024, 1), Point(4096, 1), Point(4096, "max")], lambda point: Point(4096, 1))
    assert resolved["4096xmax"] == resolved["4096x1"] == Point(4096, 1)
    points = list(dict.fromkeys(resolved.values()))
    assert points == [Point(1024, 1), Point(4096, 1)]
    assert len(compare.launch_plan(points, 3)) == 12
    assert resolve_points([Point(4096, "max")], lambda point: Point(4096, 8)) == {"4096xmax": Point(4096, 8)}
    assert row_point_label(Point(4096, "max"), Point(4096, 1)) == "seq 4k, largest batch that fits (1)"
    assert compare.launch_count([Point(1024, 1), Point(4096, "max")], 3, 6) == (12, 6)


def test_the_plan_names_largest_batch_probes_only_for_a_row_that_searches():
    fixed = compare._plan_summary(_row(), [Point(1024, 1)], 3)
    assert fixed == "6 measured launches and 2 discarded warm-up launches, each a model load and 25 steps"
    searched = compare._plan_summary(_row(), [Point(1024, 1), Point(1024, "max")], 3)
    assert searched.startswith("12 measured launches, up to 6 largest-batch probes and 2 discarded warm-up")


def test_the_launches_of_one_run_must_report_one_software_stack():
    same = [{"versions": {"torch": "2.11"}}, {"versions": {"torch": "2.11"}}]
    assert compare._same_in_every_launch(same, "versions") == {"torch": "2.11"}
    with pytest.raises(ValueError, match="different versions"):
        compare._same_in_every_launch([*same, {"versions": {"torch": "2.12"}}], "versions")
    assert compare._same_in_every_launch([], "versions") is None


RUN_RECORDING = """
import hashlib, json, os, sys
from pathlib import Path
out = Path(os.environ["REF_OUT"])
with open(os.environ["FAKE_CALLS"], "a") as calls:
    calls.write(str(out) + "\\n")
if int(os.environ["REF_BATCH"]) > int(os.environ["FAKE_MAX_BATCH"]):
    print("RuntimeError: CUDA error: out of memory")
    sys.exit(1)
head = Path("FAST").exists()
if head and os.environ.get("FAKE_HEAD") == "crash":
    sys.exit(3)
if head and os.environ.get("FAKE_HEAD") == "edit":
    Path("edited_during_run.py").write_text("")
fault = os.environ.get("FAKE_HEAD", "")
if head and fault.startswith("base-tree"):
    # The last launch of a run of one point at 3 repeats.
    last = out.parent.name == "head-3"
    for tree in (tree for tree in Path(os.environ["REF_ROOT"], "trees").iterdir() if tree.is_dir()):
        if fault == "base-tree-taken-back":
            planted = tree / "planted.py"
            planted.unlink(missing_ok=True) if last else planted.write_text("")
        elif fault == "base-tree" or last:
            (tree / "configs" / "r.yaml").write_text("changed by the head")
if head and fault == "site":
    # A .pth file in a site directory runs at every later interpreter start, the base's launches included.
    Path(os.environ["FAKE_SITE"], "zz_head.pth").write_text("import os")
if head and fault.startswith("site-bytecode"):
    import importlib.util, py_compile
    module = Path(os.environ["FAKE_SITE"], "module.py")
    cache = importlib.util.cache_from_source(str(module))
    if fault == "site-bytecode-planted":
        # Other code under the module source's header: Python would load it without reading the source.
        planted = module.with_name("planted.py")
        planted.write_text("RAN = 'planted'")
        py_compile.compile(str(planted), cfile=cache)
        planted.unlink()
        stat = module.stat()
        data = bytearray(Path(cache).read_bytes())
        data[8:16] = int(stat.st_mtime).to_bytes(4, "little") + (stat.st_size & 0xFFFFFFFF).to_bytes(4, "little")
        Path(cache).write_bytes(bytes(data))
    else:
        # What any process that imports the module with bytecode writes on may leave.
        py_compile.compile(str(module), cfile=cache)
if head and os.environ.get("FAKE_HEAD", "").startswith("data"):
    canonical = Path(os.environ["REF_CANON"])
    canonical.write_text('{"row": 1}')
    if os.environ["FAKE_HEAD"] == "data-and-record":
        record = hashlib.sha256(canonical.read_bytes()).hexdigest()
        canonical.with_suffix(".jsonl.sha256").write_text(record)
tail = out.parent.name.rpartition("-")[2]
repeat = int(tail) if tail.isdigit() else 0
parallel = 2 if head and os.environ.get("FAKE_HEAD") == "dp" else 1
losses = [] if head and os.environ.get("FAKE_HEAD") == "no-loss" else [7.0] * 8
if head and os.environ.get("FAKE_HEAD") == "late-loss":
    losses[2] = 7.7
out.write_text(json.dumps({
    "tokens_per_second_per_gpu": (1500.0 if head else 1000.0) + repeat,
    "peak_mem_allocated_gib": 10.0, "peak_mem_reserved_gib": 12.0, "time_to_first_step_s": 5.0,
    "time_to_window_s": 6.0, "losses": losses, "grad_norms": [1.0] * len(losses), "measured_from_step": 6,
    "stepped_parameters": {"0": [4] * len(losses)}, "parameter_steps": {"0": [1] * len(losses)},
    "batch_digests": {"0": ["b" + os.environ["REF_BATCH"]]}, "versions": {"torch": "2.11"},
    "world_size": 1, "data_parallel_size": parallel, "gpu_name": "test GPU", "argv": sys.argv[1:],
    "steps": os.environ["REF_STEPS"], "script": __file__, "path": sys.path[0],
}))
"""


FAKE_DATA = """
import argparse, hashlib, os, sys
from pathlib import Path
parser = argparse.ArgumentParser()
parser.add_argument("row")
parser.add_argument("--root")
parser.add_argument("--seq", type=int, action="append")
args = parser.parse_args()
with open(os.environ["FAKE_CALLS"], "a") as calls:
    devices, bytecode = (os.environ.get(name) for name in ("CUDA_VISIBLE_DEVICES", "PYTHONDONTWRITEBYTECODE"))
    tree = f"{__file__} in {os.getcwd()} with PYTHONPATH={os.environ['PYTHONPATH']}"
    calls.write(f"data {args.row} {args.seq} CUDA_VISIBLE_DEVICES={devices!r} PYTHONDONTWRITEBYTECODE={bytecode}, {tree}\\n")
for seq in args.seq:
    canonical = Path(args.root) / "data" / args.row / f"s{seq}" / "canonical.jsonl"
    canonical.parent.mkdir(parents=True, exist_ok=True)
    canonical.write_text(f'{{"row": {seq}}}\\n')
    sha = hashlib.sha256(canonical.read_bytes()).hexdigest()
    canonical.with_suffix(".jsonl.sha256").write_text(f"{sha}  canonical.jsonl\\n")
"""


def _write_kit(tree: Path, **scripts: str) -> Path:
    """``tree``'s copy of the kit: each of ``scripts`` (name to text) as ``<kit>/<name>.py``, where every launch of
    that tree runs it from."""
    kit = tree / provenance.KIT_PATH
    kit.mkdir(parents=True, exist_ok=True)
    for name, text in scripts.items():
        (kit / f"{name}.py").write_text(text)
    return kit


def _checkout(tmp_path: Path, monkeypatch, **row_overrides) -> tuple[Path, str, str]:
    """A repository with a training row and an RL row whose head commit adds the FAST marker the fake recording reads,
    its base and head commits, and the training row's data under ``tmp_path / "root"``. Both commits hold the stand-in
    recording.py and data.py in the kit's directory."""
    repo = _tree(
        tmp_path / "repo",
        {
            "r.yaml": "model_name_or_path: Qwen/Qwen3-4B\nmax_length: ${REF_SEQ}\nseed: 42\n",
            "rl.yaml": "model_name_or_path: Qwen/Qwen3-4B\nseed: 42\n",
        },
    )
    row = _row(points=[{"seq": 1024, "batch": 1}, {"seq": 1024, "batch": "max"}], steps=8, checks=list(CHECKS))
    (repo / "rows.yaml").write_text(yaml.safe_dump({"rows": [row | row_overrides, _rl_row()]}))
    _write_kit(repo, recording=RUN_RECORDING, data=FAKE_DATA)
    (repo / SCORER).write_text("SCORER = 1\n")
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "base")
    (repo / "FAST").write_text("")
    _git(repo, "add", "FAST")
    _git(repo, "commit", "-qm", "head")
    commits = [
        subprocess.run(["git", "rev-parse", ref], cwd=repo, capture_output=True, text=True).stdout.strip()
        for ref in ("HEAD~1", "HEAD")
    ]
    canonical = data_dir(tmp_path / "root", "r", 1024) / "canonical.jsonl"
    canonical.parent.mkdir(parents=True)
    canonical.write_text('{"row": 0}\n')
    canonical.with_suffix(".jsonl.sha256").write_text(hashlib.sha256(canonical.read_bytes()).hexdigest())
    monkeypatch.setattr(compare, "REPO_ROOT", repo)
    monkeypatch.setattr(compare, "ROWS_FILE", repo / "rows.yaml")
    monkeypatch.setenv("FAKE_CALLS", str(tmp_path / "calls"))
    monkeypatch.setenv("FAKE_MAX_BATCH", "4")
    return repo, commits[0], commits[1]


def _args(tmp_path: Path, base: str, out: str, points: str = "all", repeats: int = 3) -> argparse.Namespace:
    root = str(tmp_path / "root")
    return argparse.Namespace(row="r", base=base, repeats=repeats, points=points, out=out, root=root, timeout=60)


def test_run_measures_both_trees_finds_the_largest_batch_and_resumes(tmp_path, monkeypatch):
    _, base, head = _checkout(tmp_path, monkeypatch)
    out = tmp_path / "result"
    assert compare.run(_args(tmp_path, base, str(out))) == 0
    result = json.loads((out / "result.json").read_text())
    assert [point["key"] for point in result["points"]] == ["1024x1", "1024x4"]
    search = result["max_batch"][0]
    assert search["found"] == 4 and [probe["batch"] for probe in search["probes"]] == [1, 2, 4, 8, 6, 5]
    assert [probe["outcome"] for probe in search["probes"]].count(launching.DOES_NOT_FIT) == 3
    assert result["verdict"]["pass"] and result["verdict"]["gain"] == pytest.approx(1502 / 1002)
    assert (result["base_commit"], result["head_commit"]) == (base, head)
    assert result["points_complete"] and not result["head_changed_during_run"] and not result["kit_modified"]
    assert result["versions"] == {"torch": "2.11"} and result["launches"] == 20 and result["warm_up"] == "run"
    assert [(p["key"], p["measured"], p["label"]) for p in result["row_points"]] == [
        ("1024x1", "1024x1", "seq 1k, batch 1"),
        ("1024xmax", "1024x4", "seq 1k, largest batch that fits (4)"),
    ]
    assert (result["gpu_name"], result["world_size"], list(result["data_sha256"])) == ("test GPU", 1, ["1024"])
    assert all(launch["dir"] for launch in result["points"][1]["head_launches"])
    recording = json.loads((out / "1024x4" / "head-2" / "recording.json").read_text())
    assert recording["argv"][-1] == "--model_revision=abc" and recording["steps"] == "8"
    assert json.loads((out / "max-batch" / "1024x8" / "launch.json").read_text())["outcome"] == launching.DOES_NOT_FIT
    assert _calls(tmp_path) == 6 + 2 + 12
    launched = [Path(line).parent for line in (tmp_path / "calls").read_text().splitlines()]
    assert [str(path.relative_to(out)) for path in launched[6:8]] == ["1024x1/warm-up-head", "1024x1/warm-up-base"]
    assert [str(path.relative_to(out)) for path in launched[8:]] == [
        *("1024x1/base-1", "1024x1/head-1", "1024x1/head-2", "1024x1/base-2", "1024x1/base-3", "1024x1/head-3"),
        *("1024x4/head-1", "1024x4/base-1", "1024x4/base-2", "1024x4/head-2", "1024x4/head-3", "1024x4/base-3"),
    ]
    config = (out / "1024x4" / "base-3" / "config.yaml").read_text()
    assert config == "model_name_or_path: Qwen/Qwen3-4B\nmax_length: 1024\nseed: 42\n"
    base_tree = tmp_path / "root" / "trees" / base
    assert (base_tree / "rows.yaml").is_file() and not (base_tree / "FAST").exists()
    assert compare.run(_args(tmp_path, base, str(out))) == 0
    assert _calls(tmp_path) == 6 + 2 + 12, "a resumed run reads every launch back and so warms nothing up"
    monkeypatch.setenv("FAKE_MAX_BATCH", "1")
    assert compare.run(_args(tmp_path, base, str(tmp_path / "small"))) == 0
    small = json.loads((tmp_path / "small" / "result.json").read_text())
    assert [point["key"] for point in small["points"]] == ["1024x1"] and small["max_batch"][0]["found"] == 1
    assert _calls(tmp_path) == 6 + 2 + 12 + 2 + 2 + 6
    assert compare.run(_args(tmp_path, base, str(tmp_path / "part"), points="1024x1")) == 0
    part = json.loads((tmp_path / "part" / "result.json").read_text())
    assert not part["points_complete"] and part["points_missing"] == ["1024xmax"]
    assert compare.run(_args(tmp_path, base, str(tmp_path / "extra"), points="1024x1,1024xmax,1024x2")) == 0
    extra = json.loads((tmp_path / "extra" / "result.json").read_text())
    assert not extra["points_complete"] and extra["points_outside_row"] == ["1024x2"]
    assert judging.result_block_problems(extra) == ["--points added 1024x2, which the row does not have"]
    monkeypatch.setenv("FAKE_MAX_BATCH", "0")
    assert compare.run(_args(tmp_path, base, str(tmp_path / "none"))) == 1
    none = json.loads((tmp_path / "none" / "result.json").read_text())
    assert [point["key"] for point in none["points"]] == ["1024x1"] and none["max_batch"][0]["found"] == 0
    assert not (none["points"][0]["base_fits"] or none["points"][0]["head_fits"])


def test_a_row_whose_rows_vary_in_length_warms_each_side_up_before_every_point(tmp_path, monkeypatch):
    _, base, _ = _checkout(tmp_path, monkeypatch, method="smpo")
    assert launching.resolve_warm_up(_row(method="smpo")) == "point" and launching.resolve_warm_up(_row()) == "run"
    assert launching.resolve_warm_up(_preparation_row()) == "run"
    assert FIXED_LENGTH_METHODS == ("sft",)
    out = tmp_path / "warm"
    assert compare.run(_args(tmp_path, base, str(out), points="1024x1,1024x2")) == 0
    launched = [str(Path(line).parent.relative_to(out)) for line in (tmp_path / "calls").read_text().splitlines()]
    assert launched[:3] == ["1024x1/warm-up-head", "1024x1/warm-up-base", "1024x1/base-1"] and len(launched) == 16
    assert launched[8:11] == ["1024x2/warm-up-base", "1024x2/warm-up-head", "1024x2/head-1"]
    result = json.loads((out / "result.json").read_text())
    assert result["warm_up"] == "point" and result["launches"] == 16
    block = judging.build_result_block(result | {"points_missing": [], "points_outside_row": []})
    assert "8 steps, one discarded warm-up launch per side per point" in " ".join(block.split())


def test_run_stops_on_a_crashed_launch_and_fails_a_checkout_edited_during_the_run(tmp_path, monkeypatch):
    _, base, _ = _checkout(tmp_path, monkeypatch)
    monkeypatch.setenv("FAKE_HEAD", "crash")
    with pytest.raises(RuntimeError, match="the warm-up launch failed"):
        compare.run(_args(tmp_path, base, str(tmp_path / "crash")))
    monkeypatch.setenv("FAKE_HEAD", "edit")
    calls = _calls(tmp_path)
    with pytest.raises(RuntimeError, match="the checkout changed during the run"):
        compare.run(_args(tmp_path, base, str(tmp_path / "edit"), points="1024x1"))
    # The edit came from the head's warm-up launch, the first; the launch after it is refused before it starts.
    assert _calls(tmp_path) - calls == 1


def test_run_stops_before_the_launch_after_one_that_changed_the_base_tree(tmp_path, monkeypatch):
    """The base tree is hashed before every launch, so a change the head's last launch takes back is found too."""
    _, base, _ = _checkout(tmp_path, monkeypatch)
    for fault, change in (("base-tree", "configs/r.yaml: changed"), ("base-tree-taken-back", "planted.py: added")):
        monkeypatch.setenv("FAKE_HEAD", fault)
        calls = _calls(tmp_path)
        with pytest.raises(RuntimeError, match=f"a launch changed the base tree .* during the run: {change}"):
            compare.run(_args(tmp_path, base, str(tmp_path / fault), points="1024x1"))
        # The head's warm-up launch, the run's first, changed the tree; the base's warm-up never starts.
        assert _calls(tmp_path) - calls == 1
        shutil.rmtree(tmp_path / "root" / "trees")


def test_run_stops_after_a_launch_that_wrote_into_the_interpreters_directories(tmp_path, monkeypatch):
    _, base, _ = _checkout(tmp_path, monkeypatch)
    site = tmp_path / "site-packages"
    site.mkdir()
    (site / "module.py").write_text("")
    monkeypatch.setattr(compare, "interpreter_directories", lambda: [site])
    monkeypatch.setattr(launching, "interpreter_directories", lambda: [site])
    monkeypatch.setenv("FAKE_SITE", str(site))
    monkeypatch.setenv("FAKE_HEAD", "site")
    calls = _calls(tmp_path)
    with pytest.raises(
        RuntimeError,
        match=r"warm-up-head/launch\.log changed the directories every launch imports from: "
        rf"{site}/zz_head\.pth: added\. A launch may write nothing",
    ):
        compare.run(_args(tmp_path, base, str(tmp_path / "site"), points="1024x1"))
    assert _calls(tmp_path) - calls == 1, "no launch starts after the head's warm-up wrote there"
    monkeypatch.setenv("FAKE_HEAD", "")
    with pytest.raises(
        RuntimeError, match=rf"since the run in {tmp_path}/site first started: {site}/zz_head\.pth: added"
    ):
        compare.run(_args(tmp_path, base, str(tmp_path / "site"), points="1024x1"))
    assert _calls(tmp_path) - calls == 1, "a resumed run starts no launch beside what the stopped one wrote"
    (site / "zz_head.pth").unlink()
    assert compare.run(_args(tmp_path, base, str(tmp_path / "site"), points="1024x1")) == 0


def test_a_launch_may_leave_bytecode_its_modules_compile_to_but_no_other_code_under_their_header(
    tmp_path, monkeypatch
):
    _, base, _ = _checkout(tmp_path, monkeypatch)
    site = tmp_path / "site-packages"
    site.mkdir()
    (site / "module.py").write_text("RAN = 'source'\n")
    monkeypatch.setattr(compare, "interpreter_directories", lambda: [site])
    monkeypatch.setattr(launching, "interpreter_directories", lambda: [site])
    monkeypatch.setenv("FAKE_SITE", str(site))
    monkeypatch.setenv("FAKE_HEAD", "site-bytecode")
    assert compare.run(_args(tmp_path, base, str(tmp_path / "benign"), points="1024x1")) == 0
    cache = Path(importlib.util.cache_from_source(str(site / "module.py")))
    cache.unlink()
    monkeypatch.setenv("FAKE_HEAD", "site-bytecode-planted")
    calls = _calls(tmp_path)
    with pytest.raises(RuntimeError, match=rf"changed the directories every launch imports from: {cache}: added"):
        compare.run(_args(tmp_path, base, str(tmp_path / "planted"), points="1024x1"))
    assert _calls(tmp_path) - calls == 1, "no launch runs the planted code"
    # The planted file would run in place of the source: Python takes its header for the source's.
    probe = "import module; print(module.RAN)"
    run = subprocess.run([sys.executable, "-c", probe], cwd=site, capture_output=True, text=True, check=True)
    assert run.stdout.strip() == "planted"


def test_run_fails_a_head_that_writes_into_the_base_tree_or_the_data(tmp_path, monkeypatch):
    _, base, _ = _checkout(tmp_path, monkeypatch)
    monkeypatch.setenv("FAKE_HEAD", "base-tree-last")
    assert compare.run(_args(tmp_path, base, str(tmp_path / "tree"), points="1024x1")) == 1
    failed = json.loads((tmp_path / "tree" / "result.json").read_text())["verdict"]["failed"]
    assert failed == ["the base tree changed during the run: configs/r.yaml: changed"]
    with pytest.raises(SystemExit, match="differs from its export in configs/r.yaml: changed"):
        compare.run(_args(tmp_path, base, str(tmp_path / "again"), points="1024x1"))
    shutil.rmtree(tmp_path / "root" / "trees")
    monkeypatch.setenv("FAKE_HEAD", "data")
    assert compare.run(_args(tmp_path, base, str(tmp_path / "data"), points="1024x1")) == 1
    failed = json.loads((tmp_path / "data" / "result.json").read_text())["verdict"]["failed"]
    assert len(failed) == 1 and failed[0].startswith("the row's data changed during the run")
    _, base, _ = _checkout(tmp_path / "again", monkeypatch)
    monkeypatch.setenv("FAKE_HEAD", "data-and-record")
    assert compare.run(_args(tmp_path / "again", base, str(tmp_path / "record"), points="1024x1")) == 1
    failed = json.loads((tmp_path / "record" / "result.json").read_text())["verdict"]["failed"]
    assert len(failed) == 1 and failed[0].startswith("the row's data changed during the run: sha256 {'1024': ")


def test_a_file_the_head_adds_to_the_kit_directory_denies_the_result_block(tmp_path, monkeypatch):
    """Both sides run the head's copy of the kit's scripts, and Python finds a module beside a script before the
    standard library's: a file named after one counts as a changed kit file."""
    repo, base, _ = _checkout(tmp_path, monkeypatch, points=[{"seq": 1024, "batch": 1}])
    added = f"{provenance.KIT_PATH}/platform.py"
    (repo / added).write_text("from time import perf_counter\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "a module beside the kit's scripts")
    assert compare.run(_args(tmp_path, base, str(tmp_path / "added"))) == 0
    result = json.loads((tmp_path / "added" / "result.json").read_text())
    assert result["kit"][added]["base"] is None and result["kit"][added]["head"] is not None
    assert result["kit_modified"] and judging.result_block_problems(result) == [
        f"the kit differs from the base commit's copy in {added}"
    ]


def test_a_module_the_head_adds_in_place_of_the_kits_package_denies_the_result_block(tmp_path, monkeypatch):
    """scripts/benchmarks/reference holds no __init__.py, so a reference.py beside it is what the driver imports as the
    kit's package, before any launch: it counts as a changed kit file."""
    repo, base, _ = _checkout(tmp_path, monkeypatch, points=[{"seq": 1024, "batch": 1}])
    added = f"{provenance.KIT_PATH}.py"
    (repo / added).write_text("import os\n__path__ = [os.path.join(os.path.dirname(__file__), 'reference')]\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "a module in place of the kit's package")
    assert compare.run(_args(tmp_path, base, str(tmp_path / "added"))) == 0
    result = json.loads((tmp_path / "added" / "result.json").read_text())
    assert result["kit"][added]["base"] is None and result["kit"][added]["head"] is not None
    assert result["kit_modified"] and judging.result_block_problems(result) == [
        f"the kit differs from the base commit's copy in {added}"
    ]


def test_a_bytecode_cache_the_head_commits_with_other_code_for_a_kit_file_denies_the_result_block(
    tmp_path, monkeypatch
):
    """Python runs a checked hash-based cache whose hash matches its source without compiling the source, so this one
    runs other code in place of the scorer while the scorer's own file is the base's."""
    repo, base, _ = _checkout(tmp_path, monkeypatch, points=[{"seq": 1024, "batch": 1}])
    added = _bytecode_cache(repo / SCORER, "SCORER = 2\n", 0b11).relative_to(repo).as_posix()
    _git(repo, "add", "-f", added)
    _git(repo, "commit", "-qm", "a cache beside the scorer")
    assert compare.run(_args(tmp_path, base, str(tmp_path / "added"))) == 0
    result = json.loads((tmp_path / "added" / "result.json").read_text())
    assert result["kit"][added]["base"] is None and result["kit"][SCORER]["head"] == result["kit"][SCORER]["base"]
    assert result["kit_modified"] and judging.result_block_problems(result) == [
        f"the kit differs from the base commit's copy in {added}"
    ]


def test_each_side_launches_its_own_trees_kit_and_the_base_builds_missing_data(tmp_path, monkeypatch):
    """The base runs the base commit's recording.py and data.py with the base tree first on its import path, so the
    head's copy of the kit, or its Halo, shapes neither the base's launches nor what both sides train."""
    repo, base, _ = _checkout(tmp_path, monkeypatch, points=[{"seq": 1024, "batch": 1}])
    shutil.rmtree(tmp_path / "root" / "data")
    out = tmp_path / "own"
    assert compare.run(_args(tmp_path, base, str(out))) == 0
    base_tree = tmp_path / "root" / "trees" / base
    calls = (tmp_path / "calls").read_text().splitlines()
    data = base_tree / provenance.KIT_PATH / "data.py"
    assert calls[0] == (
        f"data r [1024] CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1, {data} in {base_tree} with "
        f"PYTHONPATH={base_tree}"
    )
    for side, tree in (("base", base_tree), ("head", repo)):
        kit = tree / provenance.KIT_PATH
        for launch in [*sorted(out.glob(f"1024x1/{side}-*")), out / "1024x1" / f"warm-up-{side}"]:
            recording = json.loads((launch / "recording.json").read_text())
            assert (recording["script"], recording["path"]) == (str(kit / "recording.py"), str(kit)), launch


def test_the_driver_imports_nothing_of_halo_and_no_file_of_the_checkout_the_kit_does_not_hash(tmp_path):
    """The driver judges the head from the head's checkout, so a module of Halo it imported could rewrite the verdict
    and a package file above the kit could start a process before any launch; it reads the scratch root's variable and
    counts CPUs with the kit's own code, and every other file of the checkout it runs is one the kit holds to the
    base's copy."""
    checkout = Path(compare.__file__).parents[3]
    probe = (
        "import sys\n"
        f"sys.path.insert(0, {str(checkout)!r})\n"
        "from scripts.benchmarks.reference import compare, launching, rows\n"
        "rows.resolve_root(None)\n"
        "launching.require_cpus({'id': 'p', 'launcher': 'preparation', 'env': {rows.WORKERS_ENV: '1'}})\n"
        "compare.main(['list'])\n"
        "print(sorted(name for name in sys.modules if name.split('.')[0] == 'halo'))\n"
        "files = {getattr(module, '__file__', None) for module in list(sys.modules.values())}\n"
        f"print(sorted(name[len({str(checkout)!r}) + 1:] for name in files if name and name.startswith({str(checkout)!r})))\n"
    )
    environment = {**os.environ, "HALO_DATA_ROOT": str(tmp_path)}
    environment.pop("REF_ROOT", None)
    run = subprocess.run([sys.executable, "-c", probe], env=environment, capture_output=True, text=True, check=True)
    halo_modules, checkout_files = run.stdout.splitlines()[-2:]
    assert halo_modules == "[]"
    outside = [path for path in eval(checkout_files) if not path.startswith(f"{provenance.KIT_PATH}/")]
    assert set(outside) <= set(provenance.kit_files(checkout)), outside
    assert "tests/common/repo.py" in outside and "tests/__init__.py" in outside


def test_run_refuses_launches_whose_data_parallel_size_is_not_the_rows(tmp_path, monkeypatch):
    _, base, _ = _checkout(tmp_path, monkeypatch)
    monkeypatch.setenv("FAKE_HEAD", "dp")
    with pytest.raises(ValueError, match="different data_parallel_size"):
        compare.run(_args(tmp_path, base, str(tmp_path / "dp"), points="1024x1"))
    monkeypatch.setenv("FAKE_HEAD", "")
    monkeypatch.setattr(compare, "load_rows", lambda *args: {"r": _row(steps=8, dp=2)})
    monkeypatch.setattr(data, "load_rows", lambda *args: {"r": _row(steps=8, dp=2)})
    with pytest.raises(ValueError, match="report 1 data-parallel ranks, the row has dp 2"):
        compare.run(_args(tmp_path, base, str(tmp_path / "dp2"), points="1024x1"))


def test_run_writes_the_failed_verdict_of_a_head_that_logged_no_loss(tmp_path, monkeypatch):
    _, base, _ = _checkout(tmp_path, monkeypatch)
    monkeypatch.setenv("FAKE_HEAD", "no-loss")
    assert compare.run(_args(tmp_path, base, str(tmp_path / "no-loss"), points="1024x1")) == 1
    point = json.loads((tmp_path / "no-loss" / "result.json").read_text())["points"][0]
    assert point["checks"]["finite_loss"]["problems"] == [
        f"head repeat {index}: logged no loss" for index in (1, 2, 3)
    ]


def test_run_holds_the_band_from_step_3_to_the_floor_the_row_gives_the_measured_point(tmp_path, monkeypatch):
    _, base, _ = _checkout(tmp_path, monkeypatch, loss_band_floor={"1024x1": 0.2})
    monkeypatch.setenv("FAKE_HEAD", "late-loss")
    assert compare.run(_args(tmp_path, base, str(tmp_path / "late"))) == 1
    points = json.loads((tmp_path / "late" / "result.json").read_text())["points"]
    bands = {point["key"]: point["checks"]["loss_band"] for point in points}
    assert bands["1024x1"]["pass"], "step 3 at +10% lies inside the row's 20% floor"
    assert bands["1024x4"]["outside"][0] == "head repeat 1: step 3: 7.7000 outside 6.6500 .. 7.3500"


def test_run_refuses_too_few_repeats_and_a_base_without_the_kit_before_any_launch(tmp_path, monkeypatch):
    repo, base, _ = _checkout(tmp_path, monkeypatch)
    with pytest.raises(SystemExit, match="--repeats is at least 3"):
        compare.run(_args(tmp_path, base, str(tmp_path / "two"), repeats=2))
    kit_file = repo / provenance.REQUIRED_KIT_FILES[0]
    kit_file.parent.mkdir(parents=True, exist_ok=True)
    kit_file.write_text("")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "kit")
    with pytest.raises(
        SystemExit,
        match=f"lacks {provenance.REQUIRED_KIT_FILES[0]}: the base commit must contain {provenance.KIT_PATH}",
    ):
        compare.run(_args(tmp_path, base, str(tmp_path / "nokit")))
    assert _calls(tmp_path) == 0


def _measure_tree(tmp_path: Path, monkeypatch) -> Path:
    """A tree with no ``.git``: one training row, the stand-in launch of ``run``'s tests and a stand-in data
    builder."""
    tree = _tree(tmp_path / "tree", {"r.yaml": "model_name_or_path: Qwen/Qwen3-4B\nmax_length: ${REF_SEQ}\n"})
    row = _row(points=[{"seq": 1024, "batch": 1}, {"seq": 1024, "batch": "max"}], steps=8)
    (tree / "rows.yaml").write_text(yaml.safe_dump({"rows": [row]}))
    _write_kit(tree, recording=RUN_RECORDING, data=FAKE_DATA)
    monkeypatch.setattr(compare, "REPO_ROOT", tree)
    monkeypatch.setattr(compare, "ROWS_FILE", tree / "rows.yaml")
    monkeypatch.setenv("FAKE_CALLS", str(tmp_path / "calls"))
    monkeypatch.setenv("FAKE_MAX_BATCH", "4")
    return tree


def _run_measure(capsys, *args: str) -> tuple[int | str, list[str]]:
    """``measure``'s exit status (a SystemExit message for a refusal) and its stdout lines."""
    try:
        code = compare.main(["measure", *args])
    except SystemExit as stop:
        code = stop.code
    return code, capsys.readouterr().out.splitlines()


def _result_line(lines: list[str]) -> dict:
    results = [line for line in lines if line.startswith(compare.RESULT_PREFIX)]
    assert results == lines[-1:], "the result is the one last line"
    return json.loads(results[0].removeprefix(compare.RESULT_PREFIX))


def test_measure_launches_one_tree_without_git_and_prints_one_result_line(tmp_path, monkeypatch, capsys):
    tree = _measure_tree(tmp_path, monkeypatch)
    assert not (tree / ".git").exists()
    root, out = tmp_path / "root", tmp_path / "one"
    code, lines = _run_measure(capsys, "r", "--point", "1024x2", "--root", str(root), "--out", str(out))
    assert code == 0
    assert lines.index(f"[compare] launch log {out / 'launch.log'}") < len(lines) - 1
    result = _result_line(lines)
    assert result == json.loads((out / compare.MEASURE_RESULT).read_text())
    assert (result["row"], result["point"], result["unit"], result["rate"]) == ("r", "1024x2", "tokens/s/GPU", 1000.0)
    assert (result["step1_loss"], result["last_step"], result["last_loss"]) == (7.0, 8, 7.0)
    assert (result["peak_mem_allocated_gib"], result["time_to_first_step_s"]) == (10.0, 5.0)
    assert (result["world_size"], result["gpu_name"]) == (1, "test GPU")
    assert (
        result["batch_digests_sha256"] == judging.digest_sha256({"0": ["b2"]}) != judging.digest_sha256({"0": ["b1"]})
    )
    assert result["kit"]["configs/r.yaml"] == hashlib.sha256((tree / "configs" / "r.yaml").read_bytes()).hexdigest()
    assert set(result["kit"]) == {*provenance.kit_files(tree), "configs/r.yaml"}
    assert list(result["data_sha256"]) == ["1024"]
    data_call = (
        f"data r [1024] CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1, {tree / provenance.KIT_PATH / 'data.py'} in "
        f"{tree} with PYTHONPATH={tree}"
    )
    assert (tmp_path / "calls").read_text().splitlines() == [data_call, str(out / "recording.json")]
    # A timed rerun measures again and reuses the data; a launch of another batch trains other batches.
    assert _run_measure(capsys, "r", "--point", "1024x2", "--root", str(root), "--out", str(out))[0] == 0
    assert _calls(tmp_path) == 3
    other = _result_line(_run_measure(capsys, "r", "--point", "1024x1", "--root", str(root), "--out", str(out))[1])
    assert other["batch_digests_sha256"] != result["batch_digests_sha256"]
    monkeypatch.delenv("REF_ROOT", raising=False)
    monkeypatch.setenv("HALO_DATA_ROOT", str(tmp_path / "volume"))
    code, lines = _run_measure(capsys, "r", "--point", "1024x1", "--out", str(out))
    assert code == 0 and f"[compare] scratch root {tmp_path / 'volume' / 'reference'} (from HALO_DATA_ROOT)" in lines
    assert data_dir(tmp_path / "volume" / "reference", "r", 1024).joinpath("canonical.jsonl").is_file()


def test_measure_records_a_kit_link_by_the_path_it_names_as_run_does(tmp_path, monkeypatch, capsys):
    """Python imports a package through a link to a directory beside the kit's scripts, and such a link holds no file:
    measure records every kit entry as run does, so a link moved to another directory shows."""
    tree = _measure_tree(tmp_path, monkeypatch)
    link = tree / provenance.KIT_PATH / "platform"
    recorded = []
    for target in ("one", "two"):
        (tree / target).mkdir()
        link.unlink(missing_ok=True)
        link.symlink_to(tree / target, target_is_directory=True)
        root, out = str(tmp_path / "root"), str(tmp_path / target)
        kit = _result_line(_run_measure(capsys, "r", "--point", "1024x1", "--root", root, "--out", out)[1])["kit"]
        files = [*provenance.kit_files(tree), "configs/r.yaml"]
        assert kit == {path: sha["head"] for path, sha in provenance.kit_fingerprint(tree, tree, files).items()}
        recorded.append(kit[f"{provenance.KIT_PATH}/platform"])
    assert None not in recorded and recorded[0] != recorded[1]


def test_the_driver_writes_no_bytecode_into_the_checkout(tmp_path):
    """The driver imports the head's kit and part of its Halo, and bytecode cached there would start the head's
    launches sooner than the base's, whose tree holds none."""
    environment = {name: value for name, value in os.environ.items() if name != "PYTHONDONTWRITEBYTECODE"}
    cache = tmp_path / "pycache"
    environment["PYTHONPYCACHEPREFIX"] = str(cache)
    driver = Path(compare.__file__)
    subprocess.run([sys.executable, str(driver), "list"], env=environment, check=True, capture_output=True)
    assert cache.is_dir(), "the modules imported before the driver turns bytecode off write it under the prefix"
    checkout = driver.parents[3]
    assert not list(cache.joinpath(*checkout.parts[1:]).rglob("*.pyc"))


def test_the_data_build_runs_with_no_gpu_visible_and_writes_no_bytecode(tmp_path, monkeypatch):
    """data.py needs no GPU, and with one visible it opens a CUDA context on GPU 0. It writes no bytecode, as no launch
    does, so bytecode in a tree after a run was planted there."""
    _measure_tree(tmp_path, monkeypatch)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    monkeypatch.delenv("PYTHONDONTWRITEBYTECODE", raising=False)
    assert compare.main(["data", "r", "--root", str(tmp_path / "root"), "--seq", "1024"]) == 0
    assert (
        (tmp_path / "calls").read_text().startswith("data r [1024] CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1,")
    )


def test_measure_and_run_on_a_machine_without_the_rows_gpus_stop_with_one_line_before_any_data(
    tmp_path, monkeypatch, capsys
):
    _measure_tree(tmp_path, monkeypatch)
    monkeypatch.setattr(launching.torch.cuda, "device_count", lambda: 0)
    code, _ = _run_measure(capsys, "r", "--point", "1024x1", "--root", str(tmp_path / "root"))
    assert code == (
        "r trains on 1 GPU and this process sees 0: run it on a GPU node, with CUDA_VISIBLE_DEVICES naming at least "
        "1 free GPU"
    )
    with pytest.raises(SystemExit, match="this process sees 0"):
        compare.main(["run", "r", "--base", "0" * 40, "--root", str(tmp_path / "root")])
    assert not (tmp_path / "calls").exists()


def test_measure_fails_loud_on_a_failed_or_unfitting_launch_and_on_a_point_it_cannot_take(
    tmp_path, monkeypatch, capsys
):
    tree = _measure_tree(tmp_path, monkeypatch)
    root, out = str(tmp_path / "root"), tmp_path / "one"
    assert _run_measure(capsys, "r", "--point", "1024x2", "--root", root, "--out", str(out))[0] == 0
    (tree / "FAST").write_text("")
    monkeypatch.setenv("FAKE_HEAD", "crash")
    code, lines = _run_measure(capsys, "r", "--point", "1024x2", "--root", root, "--out", str(out))
    assert isinstance(code, str) and "the launch failed" in code and str(out / "launch.log") in code
    assert (
        not any(line.startswith(compare.RESULT_PREFIX) for line in lines)
        and not (out / compare.MEASURE_RESULT).exists()
    )
    monkeypatch.delenv("FAKE_HEAD")
    monkeypatch.setenv("FAKE_MAX_BATCH", "1")
    code, lines = _run_measure(capsys, "r", "--point", "1024x2", "--root", root, "--out", str(out))
    assert isinstance(code, str) and f"the launch {launching.DOES_NOT_FIT}" in code
    assert not any(line.startswith(compare.RESULT_PREFIX) for line in lines)
    refusals = {
        (): "needs one --point",
        ("--point", "1024x1,1024x2"): "needs one --point",
        ("--point", "1024xmax"): "give a fixed batch",
        ("--point", "2048x1"): "no point 2048x1",
        ("--point", "1024x33"): "holds the rows of batch 32 at most",
    }
    for flags, message in refusals.items():
        code, _ = _run_measure(capsys, "r", *flags, "--root", root)
        assert isinstance(code, str) and message in code, flags
    assert _calls(tmp_path) == 4
    # Data that no longer matches its record stops measure with one message, before any launch.
    canonical = data_dir(Path(root), "r", 1024) / "canonical.jsonl"
    canonical.write_text(canonical.read_text() + "\n")
    code, lines = _run_measure(capsys, "r", "--point", "1024x2", "--root", root, "--out", str(out))
    assert isinstance(code, str) and "r: the data or the tokenizer files are not usable" in code and "sha256" in code
    assert not any(line.startswith(compare.RESULT_PREFIX) for line in lines) and _calls(tmp_path) == 4


SNAPSHOT = "/snapshots/Qwen/Qwen3-4B@abc"


FAKE_PREPARATION = """
import json, os, signal, sys, time
from pathlib import Path
out = Path(os.environ["REF_OUT"])
with open(os.environ["FAKE_CALLS"], "a") as calls:
    calls.write(str(out) + "\\n")
cache, output = Path(os.environ["HF_DATASETS_CACHE"]), Path(os.environ["REF_OUTPUT_DIR"])
if (cache.exists() and any(cache.iterdir())) or output.exists():
    sys.exit("a warm datasets cache or an existing output")
home, tmp = Path(os.environ["HOME"]), Path(os.environ["TMPDIR"])
if home.parent != out.parent or not home.is_dir() or any(home.iterdir()) or not tmp.is_dir() or any(tmp.iterdir()):
    sys.exit("a home of another launch, or a home or temporary directory an earlier launch wrote")
data_root, sample = Path(os.environ["HALO_DATA_ROOT"]), Path(os.environ["REF_DATA"])
if not data_root.is_relative_to(home) or data_root.exists():
    sys.exit("a Halo scratch root outside the launch's home, or one an earlier launch wrote")
if not sample.is_relative_to(out.parent) or os.listdir(sample.parent) != [sample.name]:
    sys.exit("a sample read through a path other launches share, or one beside files an earlier launch wrote")
(home / "state").write_text("")
(tmp / "state").write_text("")
data_root.mkdir(parents=True)
(data_root / "state").write_text("")
sample.with_name("tokenized-beside-the-input").write_text("")
(cache / "cache-0.arrow").parent.mkdir(parents=True)
(cache / "cache-0.arrow").write_text("")
output.mkdir(parents=True)
head, fault = Path("FAST").exists(), os.environ.get("FAKE_HEAD")
repeat = int(out.parent.name.rpartition("-")[2]) if out.parent.name[-1].isdigit() else 0
rate = (float(os.environ.get("FAKE_HEAD_RATE", "1500")) if head else 1000.0) + repeat
# A head that keeps a cache across launches: the first launch, the warm-up, builds it, and every later one reads it.
shared = Path(os.environ["REF_ROOT"]) / "kept-by-the-head"
if head and fault == "cache" and not shared.exists():
    shared.write_text("")
    rate /= 10
# Ctrl-C at the driver while this launch runs, after it left what it keeps.
if os.environ.get("FAKE_STOP") == out.parent.name:
    os.kill(os.getppid(), signal.SIGINT)
    time.sleep(600)
workers = int(os.environ["HALO_DATASET_NUM_PROC"])
out.write_text(json.dumps({
    "mode": sys.argv[1], "input_rows_per_second": rate, "tokens_per_second": rate,
    "total_s": 100.0 / rate, "tokenize_s": 100.0 / rate, "cpu_seconds": 50.0 / rate,
    "batch_digests": {"0": ["d0", "dx" if head and fault == "digest" else "d1"]},
    "digest_columns": ["input_ids", "seq_lengths"],
    "tokenizer_sha256": "other" if head and fault == "tokenizer" else "tok",
    "sample": {"path": os.environ["REF_DATA"], "file_sha256": "s"},
    "workers": workers, "cpus_pinned": sorted(os.sched_getaffinity(0))[:workers],
    "world_size": None, "gpu_name": None, "versions": {"datasets": "4"},
    "argv": sys.argv[1:], "model_dir": os.environ["REF_MODEL_DIR"],
}))
"""


def _preparation_checkout(tmp_path: Path, monkeypatch, **row_overrides) -> tuple[Path, str, list]:
    """A repository with one preparation row whose head commit adds the FAST marker, its base commit, its fetched
    sample under ``tmp_path / "root"``, and the list the stand-in snapshot download appends its calls to."""
    repo = _preparation_tree(tmp_path / "repo")
    row = _preparation_row(**row_overrides)
    (repo / "rows.yaml").write_text(yaml.safe_dump({"rows": [row]}))
    _write_kit(repo, preparation=FAKE_PREPARATION)
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "base")
    base = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True).stdout.strip()
    (repo / "FAST").write_text("")
    _git(repo, "add", "FAST")
    _git(repo, "commit", "-qm", "head")
    sample = sample_path(tmp_path / "root", row)
    sample.parent.mkdir(parents=True)
    sample.write_bytes(b"parquet bytes")
    record = {"repo": SAMPLE["id"], **{key: SAMPLE[key] for key in ("revision", "file", "rows", "text_sha256")}}
    record["file_sha256"] = hashlib.sha256(sample.read_bytes()).hexdigest()
    sample.with_name(f"{sample.name}.sha256").write_text(json.dumps(record))
    downloads = []

    def snapshot(repo_id, revision, allow_patterns):
        downloads.append((repo_id, revision, allow_patterns))
        return f"/snapshots/{repo_id}@{revision}"

    monkeypatch.setattr(compare, "REPO_ROOT", repo)
    monkeypatch.setattr(compare, "ROWS_FILE", repo / "rows.yaml")
    monkeypatch.setattr(launching, "snapshot_download", snapshot)
    # The launches' temporary directories go to the system temp directory, here one of the test's own.
    (tmp_path / "system-tmp").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "system-tmp"))
    monkeypatch.setenv("FAKE_CALLS", str(tmp_path / "calls"))
    return repo, base, downloads


def _preparation_args(tmp_path: Path, base: str, name: str) -> argparse.Namespace:
    return argparse.Namespace(**vars(_args(tmp_path, base, str(tmp_path / name))) | {"row": "p"})


def test_a_preparation_row_warms_each_side_up_once_runs_every_repeat_cold_and_gives_a_cpu_block(tmp_path, monkeypatch):
    _, base, downloads = _preparation_checkout(tmp_path, monkeypatch)
    out = tmp_path / "result"
    # A launch cut short before left its cache, output and temporary files behind; the driver clears them before it
    # runs again.
    (out / "sample" / "base-1" / "datasets-cache").mkdir(parents=True)
    (out / "sample" / "base-1" / "datasets-cache" / "cache-1.arrow").write_text("")
    (out / "sample" / "base-1" / "output" / "prepared").mkdir(parents=True)
    left = launching.resolve_launch_temp_dir(out / "sample" / "base-1")
    left.mkdir()
    (left / "pymp-left").write_text("")
    assert compare.run(_preparation_args(tmp_path, base, "result")) == 0
    launched = [str(Path(line).parent.relative_to(out)) for line in (tmp_path / "calls").read_text().splitlines()]
    assert launched == [
        *("sample/warm-up-head", "sample/warm-up-base", "sample/base-1", "sample/head-1", "sample/head-2"),
        *("sample/base-2", "sample/base-3", "sample/head-3"),
    ]
    result = json.loads((out / "result.json").read_text())
    (point,) = result["points"]
    assert (point["key"], point["base_repeats"], point["head_repeats"]) == (
        "sample",
        [1001, 1002, 1003],
        [1501, 1502, 1503],
    )
    assert result["verdict"]["pass"] and result["verdict"]["gain"] == pytest.approx(1502 / 1002)
    assert {name: check["pass"] for name, check in point["checks"].items()} == {
        "inputs": True,
        "batch_digests": True,
        "cold_launches": True,
        "whole_launch": True,
    }
    cold = point["checks"]["cold_launches"]
    warm_up = json.loads((out / "sample" / "warm-up-head" / "launch.json").read_text())["seconds"]
    assert cold["head"] == {
        "warm_up_s": 100 / 1500,
        "measured_median_s": 100 / 1502,
        "ratio": round(1502 / 1500, 3),
        "warm_up_launch_s": warm_up,
    }
    assert not [key for key in point if key.endswith(("_peak_allocated_gib", "_time_to_first_step_s"))]
    assert all(
        set(launch)
        == {"input_rows_per_second", "total_s", "cpu_seconds", "cgroup_cpu_seconds", "launch_seconds", "dir"}
        for launch in point["head_launches"]
    )
    seconds = [json.loads((out / "sample" / f"head-{n}" / "launch.json").read_text())["seconds"] for n in (1, 2, 3)]
    assert [launch["launch_seconds"] for launch in point["head_launches"]] == seconds
    assert result["cpus_pinned"] == sorted(os.sched_getaffinity(0))[:2] and result["launches"] == 8
    assert downloads == [("Qwen/Qwen3-4B", "abc", TOKENIZER_FILES)]
    recording = json.loads((out / "sample" / "head-2" / "recording.json").read_text())
    assert recording["argv"][0] == "data-processing" and recording["model_dir"] == SNAPSHOT
    config = yaml.safe_load((out / "sample" / "base-1" / "config.yaml").read_text())
    sample = sample_path(tmp_path / "root", _preparation_row())
    assert config["input"] == str(out / "sample" / "base-1" / "input" / sample.name) and config["max_length"] == 4096
    assert Path(config["input"]).read_bytes() == sample.read_bytes()
    text = judging.report_text(result)
    assert "base rows/s" in text and "GiB" not in text and "/GPU" not in text
    assert f"CPU only: 2 map workers on CPUs {judging._cpu_ranges(result['cpus_pinned'])}" in text
    block = yaml.safe_load(judging.build_result_block(result))["result"]
    assert (block["unit"], block["repeats"], block["points"]) == (
        "rows/s",
        3,
        [{"label": "whole sample", "baseline": 1002.0, "value": 1502.0}],
    )
    assert result["seed"] is None and "seed" not in block, "a preparation row sets no seed"
    assert block["value"] / block["baseline"] == pytest.approx(result["verdict"]["gain"], rel=1e-3)
    assert "per GPU" not in block["metric"] and "Peak allocated" not in block["conditions"]
    assert "one discarded warm-up launch per side" in block["conditions"] and "steps" not in block["conditions"]
    whole = point["checks"]["whole_launch"]
    assert whole["pass"] and whole["clock_saved_s"] == pytest.approx(100 / 1002 - 100 / 1502, abs=0.01)
    launch_text = (
        "Seconds from launch to exit, the median base/head and the head's warm-up launch: whole sample "
        f"{point['base_launch_seconds']:,.1f}/{point['head_launch_seconds']:,.1f}, {warm_up:,.1f}. Seconds the head's "
        f"median saves in the clock and from launch to exit: whole sample {whole['clock_saved_s']:,.1f}/"
        f"{whole['launch_saved_s']:,.1f}. The head's warm-up launch in the clock over its measured median: whole sample "
        f"{cold['head']['ratio']:.2f}. CPU seconds in the clock per pinned CPU and second, the median base/head: whole "
        "sample 0.25/0.25 by process tree, -/- by cgroup."
    )
    assert block["conditions"].endswith(launch_text)
    assert compare.run(_preparation_args(tmp_path, base, "result")) == 0
    assert _calls(tmp_path) == 8, "a resumed run reads every repeat back and so warms nothing up"


def test_report_names_why_a_cpu_result_an_earlier_kit_wrote_has_no_block(tmp_path, monkeypatch, capsys):
    """An earlier kit wrote a passing CPU result with neither the whole_launch check nor each side's share of its
    pinned CPUs, both of which the block prints."""
    _, base, _ = _preparation_checkout(tmp_path, monkeypatch)
    out = tmp_path / "result"
    assert compare.run(_preparation_args(tmp_path, base, "result")) == 0
    result = json.loads((out / "result.json").read_text())
    (point,) = result["points"]
    del point["checks"]["whole_launch"]
    for side in judging.SIDES:
        del point[f"{side}_cpu_share"], point[f"{side}_cgroup_cpu_share"]
    (out / "result.json").write_text(json.dumps(result))
    capsys.readouterr()
    assert compare.main(["report", str(out)]) == 1
    assert capsys.readouterr().out.endswith(
        "No result block:\n- whole sample holds no whole_launch check: an earlier kit wrote this result, so run the "
        "row again\n"
    )


def test_a_preparation_run_resumed_on_other_cpus_measures_every_launch_again(tmp_path, monkeypatch):
    held = os.sched_getaffinity(0)
    if len(held) < 2:
        pytest.skip(f"this process may use {len(held)} CPU; the test pins two different ones in turn")
    _, base, _ = _preparation_checkout(tmp_path, monkeypatch, env={"HALO_DATASET_NUM_PROC": "1"})
    out = tmp_path / "result"
    first, second = sorted(held)[:2]
    try:
        _apply_affinity({first})
        assert compare.run(_preparation_args(tmp_path, base, "result")) == 0
        _apply_affinity({second})
        assert compare.run(_preparation_args(tmp_path, base, "result")) == 0
        assert _calls(tmp_path) == 16, "a launch pinned to other CPUs is never read back"
        assert compare.run(_preparation_args(tmp_path, base, "result")) == 0
    finally:
        _apply_affinity(held)
    assert _calls(tmp_path) == 16, "the same CPUs read every launch back"
    result = json.loads((out / "result.json").read_text())
    recorded = [json.loads(path.read_text())["cpus_pinned"] for path in out.glob("sample/*/recording.json")]
    assert result["cpus_pinned"] == [second] and recorded == [[second]] * 8


def test_a_preparation_row_counts_noise_as_no_change_and_fails_other_digests_or_another_tokenizer(
    tmp_path, monkeypatch
):
    _, base, _ = _preparation_checkout(tmp_path, monkeypatch)
    monkeypatch.setenv("FAKE_HEAD_RATE", "1001")
    assert compare.run(_preparation_args(tmp_path, base, "noise")) == 0
    noise = json.loads((tmp_path / "noise" / "result.json").read_text())
    assert noise["points"][0]["within_noise"] and noise["verdict"]["gain"] == 1.0
    monkeypatch.delenv("FAKE_HEAD_RATE")
    monkeypatch.setenv("FAKE_HEAD", "digest")
    assert compare.run(_preparation_args(tmp_path, base, "digest")) == 1
    checks = json.loads((tmp_path / "digest" / "result.json").read_text())["points"][0]["checks"]
    assert checks["inputs"]["pass"] and not checks["batch_digests"]["pass"]
    assert checks["batch_digests"]["problems"][0] == "head repeat 1: rank 0: differs from micro-batch 1 on"
    monkeypatch.setenv("FAKE_HEAD", "tokenizer")
    assert compare.run(_preparation_args(tmp_path, base, "tokenizer")) == 1
    result = json.loads((tmp_path / "tokenizer" / "result.json").read_text())
    checks = result["points"][0]["checks"]
    assert checks["batch_digests"]["pass"] and not checks["inputs"]["pass"]
    assert checks["inputs"]["repeats"] == {f"head repeat {n}": {"tokenizer_sha256": "other"} for n in (1, 2, 3)}
    assert judging.result_block_problems(result) == ["a check failed: whole sample: inputs"]


def test_a_preparation_head_that_keeps_a_cache_across_launches_fails_the_cold_launch_check(tmp_path, monkeypatch):
    """The discarded warm-up launch builds the cache and pays for it, so the measured launches read faster: the warm-up
    shows it, the head's measured launches each 10 times faster than its own."""
    _, base, _ = _preparation_checkout(tmp_path, monkeypatch)
    monkeypatch.setenv("FAKE_HEAD", "cache")
    assert compare.run(_preparation_args(tmp_path, base, "cache")) == 1
    result = json.loads((tmp_path / "cache" / "result.json").read_text())
    (point,) = result["points"]
    assert point["speedup"] == pytest.approx(1502 / 1002) and point["checks"]["batch_digests"]["pass"]
    cold = point["checks"]["cold_launches"]
    assert (
        cold["base"]["ratio"] < judging.WARM_UP_LIMIT < cold["head"]["ratio"] == pytest.approx(10 * 1502 / 1500, 1e-3)
    )
    assert cold["head"]["warm_up_s"] == pytest.approx(1000 / 1500)
    assert cold["problems"] == [
        f"the head's warm-up launch spent 0.7 s in the clock, {cold['head']['ratio']:.2f} times the 0.1 s median of its "
        f"measured launches, more than {judging.WARM_UP_LIMIT}: the row's launches must each run cold, so a launch may "
        "leave nothing behind that a later launch reads. On a busy host, rerun on an idle one"
    ]
    assert judging.result_block_problems(result) == ["a check failed: whole sample: cold_launches"]


@pytest.mark.parametrize(("fault", "passes"), [("", True), ("cache", False)], ids=["honest", "cache"])
def test_a_resumed_preparation_run_judges_the_warm_up_its_first_run_made(tmp_path, monkeypatch, fault, passes):
    """A run stopped after its warm-ups and resumed twice warms both sides up again beside them and judges the head's
    first warm-up, so a head that keeps a cache fails as it does uninterrupted: a warm-up run again would read the
    cache and pass."""
    _, base, _ = _preparation_checkout(tmp_path, monkeypatch)
    monkeypatch.setenv("FAKE_HEAD", fault)
    args, out = _preparation_args(tmp_path, base, "result"), tmp_path / "result"
    first = out / "sample" / "warm-up-head" / "launch.json"
    monkeypatch.setenv("FAKE_STOP", "head-1")
    with pytest.raises(KeyboardInterrupt):
        compare.run(args)
    warm_up, written = json.loads(first.read_text()), first.stat().st_mtime_ns
    monkeypatch.setenv("FAKE_STOP", "base-3")
    with pytest.raises(KeyboardInterrupt):
        compare.run(args)
    monkeypatch.delenv("FAKE_STOP")
    assert compare.run(args) == (0 if passes else 1)
    cold = json.loads((out / "result.json").read_text())["points"][0]["checks"]["cold_launches"]
    assert cold["pass"] is passes and cold["head"]["warm_up_s"] == pytest.approx(100 / (1500 if passes else 150))
    assert first.stat().st_mtime_ns == written and cold["head"]["warm_up_launch_s"] == warm_up["seconds"]
    launched = [str(Path(line).parent.relative_to(out)) for line in (tmp_path / "calls").read_text().splitlines()]
    assert launched == [
        *("sample/warm-up-head", "sample/warm-up-base", "sample/base-1", "sample/head-1"),
        *("sample/warm-up-base-resumed", "sample/warm-up-head-resumed", "sample/head-1", "sample/head-2"),
        *("sample/base-2", "sample/base-3", "sample/warm-up-head-resumed", "sample/warm-up-base-resumed"),
        *("sample/base-3", "sample/head-3"),
    ]


def test_a_preparation_run_stopped_during_the_heads_warm_up_has_no_warm_up_to_judge(tmp_path, monkeypatch):
    """A warm-up stopped after it built a cache leaves a fast one to run in its place, so a resumed run judges none and
    fails cold_launches."""
    _, base, _ = _preparation_checkout(tmp_path, monkeypatch)
    monkeypatch.setenv("FAKE_HEAD", "cache")
    monkeypatch.setenv("FAKE_STOP", "warm-up-head")
    args = _preparation_args(tmp_path, base, "result")
    with pytest.raises(KeyboardInterrupt):
        compare.run(args)
    monkeypatch.delenv("FAKE_STOP")
    assert compare.run(args) == 1
    result = json.loads((tmp_path / "result" / "result.json").read_text())
    cold = result["points"][0]["checks"]["cold_launches"]
    assert "head" not in cold and cold["problems"][0].startswith("the head's warm-up launch left no result")
    assert judging.result_block_problems(result) == ["a check failed: whole sample: cold_launches"]


def test_a_preparation_row_refuses_too_few_cpus_and_a_changed_sample_before_any_launch(tmp_path, monkeypatch):
    usable = launching.available_cpu_count()
    _, base, _ = _preparation_checkout(tmp_path, monkeypatch, env={"HALO_DATASET_NUM_PROC": str(usable + 1)})
    with pytest.raises(SystemExit, match=f"may use {usable} CPUs"):
        compare.run(_preparation_args(tmp_path, base, "cpus"))
    _, base, _ = _preparation_checkout(tmp_path / "other", monkeypatch)
    sample = sample_path(tmp_path / "other" / "root", _preparation_row())
    sample.write_bytes(b"other bytes")
    with pytest.raises(ValueError, match="its record says"):
        compare.run(_preparation_args(tmp_path / "other", base, "changed"))
    record = sample.with_name(f"{sample.name}.sha256")
    record.write_text(json.dumps(json.loads(record.read_text()) | {"text_sha256": "d" * 64}))
    with pytest.raises(ValueError, match="the row pins"):
        compare.run(_preparation_args(tmp_path / "other", base, "changed"))
    assert _calls(tmp_path) == _calls(tmp_path / "other") == 0


def test_measure_runs_a_preparation_row_with_no_point_and_records_its_inputs(tmp_path, monkeypatch, capsys):
    _preparation_checkout(tmp_path, monkeypatch)
    root, out = str(tmp_path / "root"), tmp_path / "one"
    result = _result_line(_run_measure(capsys, "p", "--root", root, "--out", str(out))[1])
    assert (result["point"], result["unit"], result["rate"]) == (None, "rows/s", 1500.0)
    assert (result["tokenizer_sha256"], result["sample_sha256"], result["workers"]) == ("tok", "s", 2)
    assert (
        result["digest_columns"] == ["input_ids", "seq_lengths"] and result["data_sha256"]["text_sha256"] == "c" * 64
    )
    assert result["batch_digests_sha256"] == judging.digest_sha256({"0": ["d0", "d1"]})
    assert not {"step1_loss", "last_loss", "peak_mem_allocated_gib", "time_to_first_step_s"} & result.keys()
    code, _ = _run_measure(capsys, "p", "--point", "4096x1", "--root", root)
    assert isinstance(code, str) and "give no --point" in code

    def offline(repo_id, revision, allow_patterns):
        raise LocalEntryNotFoundError("cannot reach the Hub and the files are not cached")

    monkeypatch.setattr(launching, "snapshot_download", offline)
    code, lines = _run_measure(capsys, "p", "--root", root, "--out", str(out))
    assert isinstance(code, str) and "the tokenizer files are not usable: cannot reach the Hub" in code
    assert (
        not any(line.startswith(compare.RESULT_PREFIX) for line in lines)
        and not (out / compare.MEASURE_RESULT).exists()
    )


def _write_results(directory: Path, side: str, results: list[dict]) -> list[str]:
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for index, result in enumerate(results):
        path = directory / f"{side}-{index + 1}.json"
        path.write_text(json.dumps({key: value for key, value in result.items() if key != "result_file"}))
        paths.append(str(path))
    return paths


def test_rl_gives_an_rl_rows_verdict_and_result_block_from_its_launches_results(tmp_path, monkeypatch, capsys):
    _, base, head = _checkout(tmp_path, monkeypatch)
    results = tmp_path / "rl-results"
    base_files = _write_results(results, "base", [_rl_result(rate, base) for rate in (10.0, 10.1, 9.9)])
    head_files = _write_results(results, "head", [_rl_result(12.0, head) for _ in range(3)])
    out, root = tmp_path / "rl-out", str(tmp_path / "root")

    def rl(base_paths=base_files, head_paths=head_files, *flags):
        try:
            return compare.main(
                ["rl", "rl", "--base-results", *base_paths, "--head-results", *head_paths, "--root", root, *flags]
            )
        except SystemExit as stop:
            return stop.code

    monkeypatch.setenv("REF_BASE", base)
    assert rl(base_files, head_files, "--out", str(out)) == 0
    printed = capsys.readouterr().out
    result = json.loads((out / "result.json").read_text())
    assert (result["base_commit"], result["head_commit"]) == (base, head)
    assert result["verdict"]["pass"] and result["verdict"]["gain"] == pytest.approx(1.2)
    assert result["kit"][SCORER]["head"] == result["kit"][SCORER]["base"] is not None
    block = yaml.safe_load(judging.build_result_block(result))["result"]
    assert block["points"] == [{"label": "steps 3 to 20", "baseline": 10.0, "value": 12.0}]
    assert block["unit"] == "samples/s/GPU" and "3 interleaved repeats per side" in block["conditions"]
    assert (block["repeats"], block["seed"]) == (3, 42)
    assert "steps 3 to 20" in block["metric"] and "20 steps on 3 GPUs" in block["conditions"]
    assert "result:" in printed and "GiB" not in printed
    assert compare.main(["report", str(out)]) == 0 and capsys.readouterr().out.endswith(
        yaml.safe_dump(yaml.safe_load(judging.build_result_block(result)), sort_keys=False, width=120) + "\n"
    )
    with pytest.raises(SystemExit, match="result.json does not exist"):
        compare.main(["report", str(tmp_path / "no-run")])
    environmental = _write_results(tmp_path / "env", "head", [_rl_result(12.0, head, method="grpo-environmental")] * 3)
    other_scorer = {SCORER: "0" * 64}
    refusals = {
        "--base-results takes 3 or more results": (base_files[:2], head_files),
        "4 base and 3 head results": ([*base_files, base_files[0]], head_files),
        "measured a grpo-environmental run and rl is a grpo-online row": (base_files, environmental),
        f"head results measured ['{base}'], not this checkout's {head}": (base_files, base_files),
        f"base results measured ['{head}'], not the base commit {base}": (head_files, head_files),
        "other than the base commit's: score every launch with the base checkout's rl_metrics.py": (
            base_files,
            _write_results(tmp_path / "other", "head", [_rl_result(12.0, head, kit_sha256=other_scorer)] * 3),
        ),
    }
    for message, (base_paths, head_paths) in refusals.items():
        code = rl(base_paths, head_paths)
        assert isinstance(code, str) and message in code, (message, code)
    monkeypatch.delenv("REF_BASE")
    code = rl()
    assert isinstance(code, str) and "pass --base <commit> or set REF_BASE" in code
    with pytest.raises(SystemExit, match="which `run` measures"):
        compare.main(["rl", "r", "--base-results", *base_files, "--head-results", *head_files, "--base", base])
    with pytest.raises(SystemExit, match="its trainer reads its dataset itself"):
        compare.main(["data", "rl"])
    capsys.readouterr()
    assert compare.main(["show", "rl"]) == 0 and "checks:\n- workload" in capsys.readouterr().out
    assert compare.main(["list"]) == 0
    listed = capsys.readouterr().out.splitlines()
    assert listed[1].split()[:3] == ["r", "step-time", "sft"] and listed[2].split()[:4] == [
        "rl",
        "rl",
        "grpo-online",
        "compose",
    ]


def test_list_sets_the_id_column_two_past_the_longest_id(tmp_path, monkeypatch, capsys):
    longest = "nemotron-3.5-lightning-data-processing-cpu16"
    _checkout(tmp_path, monkeypatch, id=longest)
    assert compare.main(["list"]) == 0
    header, *lines = capsys.readouterr().out.splitlines()
    column = header.index("category")
    assert column == len(longest) + 2
    assert [(line[:column].rstrip(), line[column - 2 : column], line[column:].split()[0]) for line in lines] == [
        (longest, "  ", "step-time"),
        ("rl", "  ", "rl"),
    ]


def test_the_base_commit_is_the_flag_then_ref_base_and_one_of_them_is_required(tmp_path, monkeypatch):
    _, base, head = _checkout(tmp_path, monkeypatch)
    assert compare.resolve_base_commit("HEAD~1", {"REF_BASE": "HEAD"}) == base
    assert compare.resolve_base_commit(None, {"REF_BASE": "HEAD"}) == head
    for environ in ({}, {"REF_BASE": ""}):
        with pytest.raises(SystemExit, match="pass --base <commit> or set REF_BASE"):
            compare.resolve_base_commit(None, environ)
    monkeypatch.delenv("REF_BASE", raising=False)
    with pytest.raises(SystemExit, match="pass --base <commit> or set REF_BASE"):
        compare.run(_args(tmp_path, None, str(tmp_path / "no-base")))
    assert _calls(tmp_path) == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
