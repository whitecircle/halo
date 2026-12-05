"""The reference-benchmark driver: its command line and how ``list``, ``show``, ``data``, ``run``, ``measure``, ``rl``
and ``report`` put a row's data, launches and verdict together. Run inside the Halo container from your checkout:
``python scripts/benchmarks/reference/compare.py list | show <row> | data <row> | run <row> [...] | measure <row> [...]
| rl <row> [...] | report <dir>``. The driver imports torch only to count GPUs, and nothing of Halo: the training, data
and preparation code runs in the processes it launches, each in its own tree."""

from __future__ import annotations

import argparse
import functools
import json
import os
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
# `python scripts/benchmarks/reference/compare.py` puts only this folder on the import path.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
# The driver imports the head's kit, and bytecode it cached there would start the head's launches sooner than the
# base's, which find none.
sys.dont_write_bytecode = True

from scripts.benchmarks.reference import rl_metrics  # noqa: E402
from scripts.benchmarks.reference.judging import (  # noqa: E402
    MIN_REPEATS,
    SIDES,
    build_measurement,
    build_result_block,
    judge_point,
    judge_rl_point,
    judge_row,
    report_text,
    result_block_problems,
)
from scripts.benchmarks.reference.launching import (  # noqa: E402
    FAILED,
    FITS,
    TIMED_OUT,
    Job,
    find_warm_up,
    launch,
    launch_overrides,
    log_tail,
    require_cpus,
    require_gpus,
    resolve_model_dir,
    resolve_warm_up,
    search_max_batch,
)
from scripts.benchmarks.reference.provenance import (  # noqa: E402
    KIT_PATH,
    REQUIRED_KIT_FILES,
    create_base_tree,
    directory_changes,
    directory_stats,
    ensure_git_trusts_checkout,
    entry_sha256,
    file_sha256,
    head_state,
    interpreter_directories,
    kit_files,
    kit_fingerprint,
    require_data,
    tree_changes,
    tree_file_digests,
)
from scripts.benchmarks.reference.rows import (  # noqa: E402
    DATA_SCRIPT,
    PREPARATION_SCRIPT,
    ROOT_HELP,
    ROWS_FILE,
    WHOLE_SAMPLE,
    WORKERS_ENV,
    Point,
    load_rows,
    resolve_points,
    resolve_root,
    resolve_row_points,
    resolve_tree_script,
    row_point_label,
    sample_path,
    select_points,
)
from tests.common.equivalence.revisions import resolve_commit  # noqa: E402

# The variable that names the base commit when `run` or `rl` gets no --base.
BASE_ENV = "REF_BASE"
LAUNCH_TIMEOUT_S = 1800
# `measure` writes its result here in --out and prints it on its last stdout line after this prefix.
MEASURE_RESULT = "measure.json"
RESULT_PREFIX = "REFERENCE_RESULT "
# In a run's --out: the interpreter's directories as the run first found them.
INTERPRETER_RECORD = "interpreter.json"


def launch_plan(points: Sequence[Point], repeats: int) -> list[tuple[Point, str, int]]:
    """Per point, ``repeats`` pairs of one base and one head launch. The order inside a pair alternates, so neither
    side always runs first."""
    if repeats < MIN_REPEATS:
        raise ValueError(f"at least {MIN_REPEATS} repeats per side, got {repeats}")
    plan = []
    for index, point in enumerate(points):
        for repeat in range(repeats):
            sides = SIDES if (index + repeat) % 2 == 0 else SIDES[::-1]
            plan += [(point, side, repeat) for side in sides]
    return plan


def launch_count(points: Sequence[Point], repeats: int, max_batch_probe: int) -> tuple[int, int]:
    """The measured launches of a run over ``points``, and the most probe launches its largest-batch searches take."""
    return len(points) * repeats * len(SIDES), max_batch_probe * sum(point.batch == "max" for point in points)


def build_data(root: Path, row: Mapping, lengths: Sequence[int], tree: Path) -> dict[str, str]:
    """Build the row's data under ``root`` with ``tree``'s own kit and Halo, then return :func:`require_data`'s
    sha256s: the canonical rows at ``lengths`` (``data.py``), or a preparation row's text sample (``preparation.py
    fetch``). Both need the Hub and run with no GPU visible; a build that fails raises SystemExit."""
    if row["launcher"] == "preparation":
        rows, script = row["dataset"]["rows"], resolve_tree_script(tree, PREPARATION_SCRIPT)
        command = [sys.executable, str(script), "fetch", str(sample_path(root, row)), f"--rows={rows}"]
    else:
        script = resolve_tree_script(tree, DATA_SCRIPT)
        command = [sys.executable, str(script), row["id"], f"--root={root}", *(f"--seq={n}" for n in lengths)]
    # With a GPU visible, the build opens a CUDA context on GPU 0 that it never uses. It writes no bytecode, as no
    # launch does.
    environment = {**os.environ, "PYTHONPATH": str(tree), "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"}
    if code := subprocess.run(command, cwd=tree, env=environment, check=False).returncode:
        raise SystemExit(f"building the data of {row['id']} failed with exit status {code}; its output is above")
    return require_data(root, row, lengths)


def ensure_data(root: Path, row: Mapping, lengths: Sequence[int], tree: Path) -> dict[str, str]:
    """:func:`require_data`, building the data with ``tree`` first when it is missing (:func:`build_data`); data that
    differs from its record raises."""
    try:
        return require_data(root, row, lengths)
    except FileNotFoundError:
        return build_data(root, row, lengths, tree)


def resolve_base_commit(given: str | None, environ: Mapping[str, str]) -> str:
    """The base commit, resolved in the checkout: ``given`` (--base), else :data:`BASE_ENV`; neither raises
    SystemExit."""
    requested = given or environ.get(BASE_ENV)
    if not requested:
        raise SystemExit(
            f"no base commit: pass --base <commit> or set {BASE_ENV}, a commit whose tree holds {KIT_PATH}"
        )
    return resolve_commit(REPO_ROOT, requested)


def _measure(job: Job, point: Point, side: str, repeat: int) -> dict | None:
    """One measured launch's ``recording.py`` result, or None when it does not fit; a failed or timed-out launch
    raises."""
    run_dir = job.out / point.key / f"{side}-{repeat + 1}"
    outcome, recording = launch(job, point, side, run_dir)
    if outcome == TIMED_OUT:
        raise RuntimeError(
            f"{run_dir}: the launch ran past {job.timeout:.0f} s and was stopped; raise --timeout or "
            f"look for a hang. Rerun the same command to resume:\n{log_tail(run_dir / 'launch.log')}"
        )
    if outcome == FAILED:
        raise RuntimeError(
            f"{run_dir}: the launch failed with no out-of-memory error. Fix it and rerun the same "
            f"command to resume:\n{log_tail(run_dir / 'launch.log')}"
        )
    return recording


def _resolve_max_batch(job: Job, point: Point, history: list[dict]) -> Point:
    """The base's largest fitting batch at ``point.seq`` from the row's ``min_batch``, each probe a full launch of
    the row's steps, or ``min_batch`` when even that does not fit, so a head that fits it counts. A probe that fails
    or times out counts as not fitting; ``history`` gets the search."""
    probes = []

    def fits(batch: int) -> bool:
        probe = Point(point.seq, batch)
        run_dir = job.out / "max-batch" / probe.key
        outcome, _ = launch(replace(job, warm_up=""), probe, "base", run_dir)
        probes.append({"batch": batch, "outcome": outcome, "dir": str(run_dir)})
        return outcome == FITS

    tokens, start = job.row.get("max_batch_tokens"), job.row.get("min_batch", 1)
    limit = None if tokens is None else tokens // point.seq
    found = search_max_batch(fits, job.row["max_batch_probe"], limit, start)
    print(f"[compare] {point.label}: the base fits batch {found or f'- (not even {start})'}", flush=True)
    history.append({"seq": point.seq, "found": found, "max_batch_tokens": tokens, "probes": probes})
    return Point(point.seq, max(found, start))


def _same_in_every_launch(recordings: Sequence[Mapping], key: str):
    """The value every recording holds under ``key`` (None for no recording); a run whose launches disagree raises."""
    values = {json.dumps(recording.get(key), sort_keys=True) for recording in recordings}
    if len(values) > 1:
        raise ValueError(f"the launches of one run report different {key}: {sorted(values)}")
    return json.loads(values.pop()) if values else None


def _base_tree_and_kit(base_commit: str, root: Path, config: str) -> tuple[Path, dict[str, dict[str, str | None]]]:
    """The base commit's tree under ``root`` and :func:`kit_fingerprint` of every kit file of either tree
    (:func:`kit_files`) and ``config``. A base that lacks one of :data:`REQUIRED_KIT_FILES` the head holds, or
    ``config``, raises SystemExit, since every change between the two would count as the head's; any other file only
    one tree holds counts as a changed kit file."""
    base_tree = create_base_tree(REPO_ROOT, base_commit, root / "trees" / base_commit)
    required = [*REQUIRED_KIT_FILES, config]
    if missing := [path for path in required if (REPO_ROOT / path).is_file() and not (base_tree / path).is_file()]:
        raise SystemExit(
            f"the base commit {base_commit[:12]} lacks {', '.join(missing)}: the base commit must contain {KIT_PATH} "
            "with the head's kit files and the row's config, or every change between the two counts as the head's"
        )
    files = list(dict.fromkeys([*kit_files(REPO_ROOT, base_tree), config]))
    return base_tree, kit_fingerprint(REPO_ROOT, base_tree, files)


def _require_row(row_id: str) -> dict:
    """The validated row ``row_id``; an unknown id raises SystemExit."""
    rows = load_rows(ROWS_FILE, REPO_ROOT)
    if row_id not in rows:
        raise SystemExit(f"no row {row_id}: `python scripts/benchmarks/reference/compare.py list` names them")
    return rows[row_id]


def _open_root(given: str | None) -> Path:
    root, source = resolve_root(given)
    root.mkdir(parents=True, exist_ok=True)
    print(f"[compare] scratch root {root} (from {source})", flush=True)
    return root


def _plan_summary(row: Mapping, points: Sequence[Point], repeats: int) -> str:
    measured, probes = launch_count(points, repeats, row["max_batch_probe"])
    warm_ups = len(SIDES) * (len(points) if resolve_warm_up(row) == "point" else 1)
    warm_up = f" and {warm_ups} discarded warm-up launches"
    if row["launcher"] == "preparation":
        return (
            f"{measured} measured launches{warm_up}, each a cold {row['method']} run over the whole sample on "
            f"{row['env'][WORKERS_ENV]} pinned CPUs"
        )
    probing = f", up to {probes} largest-batch probes" if probes else ""
    return f"{measured} measured launches{probing}{warm_up}, each a model load and {row['steps']} steps"


def _inputs_changed(
    root: Path,
    row: Mapping,
    lengths: Sequence[int],
    data_sha256: Mapping[str, str],
    base_tree: Path,
    exported: Mapping[str, str],
) -> list[str]:
    """Why the base tree or the row's data no longer hold what the run started from, after its launches; ``[]`` when
    both are unchanged. A launch of either side can write into both."""
    problems = [f"the base tree changed during the run: {change}" for change in tree_changes(base_tree, exported)]
    try:
        after = require_data(root, row, lengths)
    except (OSError, ValueError) as error:
        return [*problems, f"the row's data changed during the run: {error}"]
    if after != data_sha256:
        problems.append(f"the row's data changed during the run: sha256 {data_sha256} before, {after} after")
    return problems


def _interpreter_baseline(out: Path) -> dict[str, tuple[int, int]]:
    """The interpreter's directories as the run in ``out`` first found them (:func:`directory_stats`), recorded there
    on its first start. A resumed run holds its launches to that record and raises when they differ from it already,
    so a file a stopped run's launch wrote there still fails the run."""
    record = out / INTERPRETER_RECORD
    if not record.is_file():
        out.mkdir(parents=True, exist_ok=True)
        record.write_text(json.dumps(stats := directory_stats(interpreter_directories())))
        return stats
    recorded = {path: tuple(stat) for path, stat in json.loads(record.read_text()).items()}
    if changes := directory_changes(recorded, interpreter_directories()):
        raise RuntimeError(
            f"the directories every launch imports from changed since the run in {out} first started: "
            f"{', '.join(changes[:10])}. A launch of that run may have written there, and every later launch would run "
            "it: run again with a new --out, in a fresh container"
        )
    return recorded


def run(args) -> int:
    started = time.monotonic()
    if args.repeats < MIN_REPEATS:
        raise SystemExit(f"--repeats is at least {MIN_REPEATS}, got {args.repeats}")
    row = _require_row(args.row)
    if row["status"] == "manual":
        print(f"{row['id']} is run by hand: {row['notes']}")
        return 0
    require_gpus(row)
    base_commit = resolve_base_commit(args.base, os.environ)
    cpus = require_cpus(row)
    root = _open_root(args.root)
    out = Path(args.out).absolute() if args.out else root / "results" / row["id"]
    row_points = resolve_row_points(row)
    selected = select_points(row, args.points)
    print(
        f"[compare] {row['id']}: {_plan_summary(row, selected, args.repeats)}. A launch an earlier run of the same "
        "base, head and kit finished is read back."
    )
    lengths = sorted({point.seq for point in selected})
    base_tree, kit = _base_tree_and_kit(base_commit, root, row["config"])
    exported = tree_file_digests(base_tree)
    # Built by the base, so the head cannot shape what both sides train.
    data_sha256 = ensure_data(root, row, lengths, base_tree)
    head = head_state(REPO_ROOT, exclude=(root, out))
    template = (REPO_ROOT / row["config"]).read_text()
    job = Job(
        row=row,
        template=template,
        overrides=tuple(launch_overrides(row, yaml.safe_load(template))),
        trees={"base": base_tree, "head": REPO_ROOT},
        root=root,
        out=out,
        timeout=args.timeout,
        identity=json.dumps({"base": base_commit, "head": head, "kit": kit, "cpus": cpus}, sort_keys=True),
        repo=REPO_ROOT,
        head=head,
        base_digests=exported,
        interpreter_stats=_interpreter_baseline(out),
        model_dir=resolve_model_dir(row),
        warm_up=resolve_warm_up(row),
    )
    max_batch: list[dict] = []
    resolved = resolve_points(selected, functools.partial(_resolve_max_batch, job, history=max_batch))
    points = list(dict.fromkeys(resolved.values()))
    launches: dict[tuple[str, str], list[dict | None]] = {}
    for point, side, repeat in launch_plan(points, args.repeats):
        launches.setdefault((point.key, side), []).append(_measure(job, point, side, repeat))
    preparation = row["launcher"] == "preparation"
    judged = [
        judge_point(
            p,
            launches[p.key, "base"],
            launches[p.key, "head"],
            row["checks"],
            row["unit"],
            warm_ups={side: find_warm_up(job, p, side) for side in SIDES} if preparation else None,
            loss_band_floor=row.get("loss_band_floor", {}).get(p.key),
        )
        for p in points
    ]
    verdict = judge_row(judged)
    changed = head_state(REPO_ROOT, exclude=(root, out)) != head
    inputs_changed = _inputs_changed(root, row, lengths, data_sha256, base_tree, exported)
    if changed or inputs_changed:
        failed = [*verdict["failed"], *(["the checkout changed during the run"] if changed else []), *inputs_changed]
        verdict = verdict | {"failed": failed, "pass": False}
    recordings = [recording for results in launches.values() for recording in results if recording is not None]
    world_size = _same_in_every_launch(recordings, "world_size")
    if world_size not in (None, row["nproc"]):
        raise ValueError(f"the launches ran on {world_size} ranks, the row on {row['nproc']}")
    data_parallel_size = _same_in_every_launch(recordings, "data_parallel_size")
    if data_parallel_size not in (None, row["dp"]):
        raise ValueError(
            f"the launches report {data_parallel_size} data-parallel ranks, the row has dp {row['dp']}: the rate "
            "counts each data-parallel rank's micro-batches once, so the measured tree's parallelism differs"
        )
    row_keys, selected_keys = [p.key for p in row_points], [p.key for p in selected]
    result = {
        "row": row["id"],
        "method": row["method"],
        "launcher": row["launcher"],
        "unit": row["unit"],
        "model": row["model"],
        "cpus_pinned": cpus,
        "warm_up": job.warm_up,
        "base_commit": base_commit,
        "head_commit": head["commit"],
        "head": head,
        "head_changed_during_run": changed,
        "config": row["config"],
        "kit": kit,
        "kit_modified": any(sha["head"] != sha["base"] for sha in kit.values()),
        "gpu_name": _same_in_every_launch(recordings, "gpu_name"),
        "world_size": world_size,
        "versions": _same_in_every_launch(recordings, "versions"),
        "data_sha256": data_sha256,
        "repeats": args.repeats,
        "steps": row["steps"],
        "seed": yaml.safe_load(template).get("seed"),
        "points_complete": set(row_keys) == set(selected_keys),
        "points_missing": [key for key in row_keys if key not in selected_keys],
        "points_outside_row": [key for key in selected_keys if key not in row_keys],
        "row_points": [
            {"key": key, "measured": resolved[key].key, "label": row_point_label(point, resolved[key])}
            for key, point in zip(selected_keys, selected, strict=True)
        ],
        "max_batch": max_batch,
        "points": judged,
        "verdict": verdict,
        "wall_seconds": round(time.monotonic() - started, 1),
        "launch_seconds": round(sum(job.seconds), 1),
        "launches": len(job.seconds),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(result, indent=1))
    print(report_text(result))
    print(f"[compare] wrote {out / 'result.json'}")
    return 0 if result["verdict"]["pass"] else 1


def resolve_measure_point(row: Mapping, key: str | None) -> Point:
    """The point ``measure`` launches: :data:`WHOLE_SAMPLE` for a preparation row, which takes no ``--point``; else
    ``key``, one ``<seq>x<batch>`` with a fixed batch that :func:`select_points` accepts. Anything else raises
    SystemExit."""
    if row["launcher"] == "preparation":
        if key is not None:
            raise SystemExit(f"{row['id']} measures its whole sample in one launch: give no --point")
        return WHOLE_SAMPLE
    lengths = sorted({point.seq for point in resolve_row_points(row)})
    if key is None or key == "all" or "," in key:
        raise SystemExit(f"{row['id']} needs one --point <seq>x<batch>, at one of its lengths {lengths}")
    try:
        (point,) = select_points(row, key)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    if point.batch == "max":
        raise SystemExit(
            f"--point {key}: give a fixed batch. `run` finds the largest batch that fits on the base; measure the "
            "batch it found"
        )
    return point


def measure(args) -> int:
    """One launch of ``args.row`` in this tree, with no base, no export and no git: the row's data is built first
    when missing, then the launch log path is printed, and last one :data:`RESULT_PREFIX` line with
    :func:`build_measurement`'s object, which ``<out>/measure.json`` also holds. A launch that fails, times out or
    does not fit raises SystemExit with the reason and the end of its log; data that differs from its record, or a
    Hub download that fails, raises SystemExit with the reason."""
    row = _require_row(args.row)
    if row["status"] != "ready":
        raise SystemExit(f"{row['id']} has status {row['status']}: measure launches ready rows only")
    point = resolve_measure_point(row, args.point)
    require_cpus(row)
    require_gpus(row)
    root = _open_root(args.root)
    out = Path(args.out).absolute() if args.out else root / "measure" / row["id"] / point.key
    (out / MEASURE_RESULT).unlink(missing_ok=True)
    try:
        data_sha256 = ensure_data(root, row, [point.seq], REPO_ROOT)
        model_dir = resolve_model_dir(row)
    except (OSError, ValueError) as error:
        raise SystemExit(f"{row['id']}: the data or the tokenizer files are not usable: {error}") from error
    template = (REPO_ROOT / row["config"]).read_text()
    job = Job(
        row=row,
        template=template,
        overrides=tuple(launch_overrides(row, yaml.safe_load(template))),
        trees={"tree": REPO_ROOT},
        root=root,
        out=out,
        timeout=args.timeout,
        identity="measure",
        repo=REPO_ROOT,
        head=None,
        model_dir=model_dir,
        resume=False,
    )
    log = out / "launch.log"
    print(f"[compare] launch log {log}", flush=True)
    print(
        "[compare] one launch, no warm-up, and this launch does not know whether the kernel caches are warm: the "
        "first launch in a fresh container compiles kernels inside its measured steps too, so read a second one",
        flush=True,
    )
    try:
        outcome, recording = launch(job, point, "tree", out)
        if outcome != FITS:
            raise RuntimeError(f"{row['id']} {point.label}: the launch {outcome}. The end of {log}:\n{log_tail(log)}")
        kit = {path: entry_sha256(REPO_ROOT / path) for path in [*kit_files(REPO_ROOT), row["config"]]}
        result = build_measurement(row, point, recording, job.seconds[-1], data_sha256, kit)
    except (RuntimeError, ValueError) as error:
        raise SystemExit(str(error)) from error
    (out / MEASURE_RESULT).write_text(json.dumps(result, indent=1) + "\n")
    print(RESULT_PREFIX + json.dumps(result, separators=(",", ":")), flush=True)
    return 0


def _read_rl_results(row: Mapping, paths: Sequence[str], option: str) -> list[dict]:
    """The rl_metrics.py results at ``paths``, one per launch, each of ``row``'s method; fewer than
    :data:`MIN_REPEATS` raise SystemExit."""
    if len(paths) < MIN_REPEATS:
        raise SystemExit(f"{option} takes {MIN_REPEATS} or more results, one per launch, got {len(paths)}")
    results = []
    for path in map(Path, paths):
        result = json.loads(path.read_text())
        if result["method"] != row["method"]:
            raise SystemExit(f"{path} measured a {result['method']} run and {row['id']} is a {row['method']} row")
        results.append(result | {"result_file": str(path.absolute())})
    return results


def judge_rl_results(args) -> int:
    """The verdict of an RL row from the rl_metrics.py results of its base and head launches (:func:`judge_rl_point`),
    written to ``<out>/result.json`` and printed with its result block like ``report``. Every head result names this
    checkout's commit, a base result that names a commit names the base's, and every result was scored by the base
    commit's rl_metrics.py. Anything else raises SystemExit."""
    row = _require_row(args.row)
    if row["method"] not in rl_metrics.METHODS:
        raise SystemExit(f"{row['id']} is a {row['method']} row, which `run` measures; `rl` reads RL rows only")
    base = _read_rl_results(row, args.base_results, "--base-results")
    head = _read_rl_results(row, args.head_results, "--head-results")
    if len(base) != len(head):
        raise SystemExit(f"{len(base)} base and {len(head)} head results: give as many repeats of each side")
    base_commit = resolve_base_commit(args.base, os.environ)
    head_commit = resolve_commit(REPO_ROOT, "HEAD")
    if stray := sorted({str(result["halo_commit"]) for result in head} - {head_commit}):
        raise SystemExit(
            f"head results measured {stray}, not this checkout's {head_commit}: score every head launch with "
            "rl_metrics.py --tree <the head checkout>, and run `rl` from that checkout"
        )
    if stray := sorted({result["halo_commit"] for result in base} - {None, base_commit}):
        raise SystemExit(f"base results measured {stray}, not the base commit {base_commit}")
    root = _open_root(args.root)
    out = Path(args.out).absolute() if args.out else root / "results" / row["id"]
    base_tree, kit = _base_tree_and_kit(base_commit, root, row["config"])
    for result in (*base, *head):
        if other := sorted(path for path, sha in result["kit_sha256"].items() if sha != file_sha256(base_tree / path)):
            raise SystemExit(
                f"{result['result_file']} was scored with {', '.join(other)} other than the base commit's: score "
                "every launch with the base checkout's rl_metrics.py"
            )
    point = judge_rl_point(base, head, row["unit"], row["checks"])
    result = {
        "row": row["id"],
        "method": row["method"],
        "launcher": row["launcher"],
        "unit": row["unit"],
        "model": row["model"],
        "base_commit": base_commit,
        "head_commit": head_commit,
        "config": row["config"],
        "kit": kit,
        "kit_modified": any(sha["head"] != sha["base"] for sha in kit.values()),
        "gpus": base[0]["gpus"],
        "repeats": len(base),
        "steps": base[0]["num_steps"],
        "measured_from_step": base[0]["measured_from_step"],
        "seed": base[0]["training_args"].get("seed"),
        "points_complete": True,
        "points_missing": [],
        "points_outside_row": [],
        "row_points": [{"key": point["key"], "measured": point["key"], "label": point["point"]}],
        "points": [point],
        "verdict": judge_row([point]),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(result, indent=1))
    print(f"[compare] wrote {out / 'result.json'}")
    return _print_result(result)


def _show(row: Mapping) -> None:
    print(yaml.safe_dump(dict(row), sort_keys=False, width=120))
    if row["status"] != "manual":
        print(f"A full run at {MIN_REPEATS} repeats is {_plan_summary(row, resolve_row_points(row), MIN_REPEATS)}.")


def _print_result(result: Mapping) -> int:
    """Print ``result``'s table, then its result block or why it has none; 0 when it has one."""
    print(report_text(result))
    print()
    if problems := result_block_problems(result):
        print("No result block:\n" + "\n".join(f"- {problem}" for problem in problems))
        return 1
    print(build_result_block(result))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ensure_git_trusts_checkout(REPO_ROOT)
    parser = argparse.ArgumentParser(description="Halo's reference benchmarks: base and head in one job.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="the reference rows")
    commands.add_parser("show", help="one row in full").add_argument("row")
    base_help = f"base commit, whose tree holds {KIT_PATH} (default: ${BASE_ENV}; one of the two is required)"
    data = commands.add_parser("data", help="build a row's data (canonical rows, or a preparation row's text sample)")
    data.add_argument("row")
    data.add_argument("--root", help=ROOT_HELP)
    data.add_argument("--seq", type=int, action="append", help="one of the row's lengths (default: all of them)")
    both = commands.add_parser("run", help="measure the base commit and this checkout, interleaved")
    both.add_argument("row")
    both.add_argument("--base", help=base_help)
    both.add_argument(
        "--repeats", type=int, default=MIN_REPEATS, help=f"launches per side per point, at least {MIN_REPEATS}"
    )
    both.add_argument(
        "--points",
        default="all",
        help="all, or <seq>x<batch>,...: points of the row, or another batch its data holds at one of its lengths "
        "(diagnosis only: the result block needs every point of the row and no other)",
    )
    both.add_argument("--out", help="result directory (default: <root>/results/<row>)")
    both.add_argument("--root", help=ROOT_HELP)
    both.add_argument("--timeout", type=float, default=LAUNCH_TIMEOUT_S, help="seconds per launch")
    one = commands.add_parser("measure", help="one launch of this tree at one point, its result on the last line")
    one.add_argument("row")
    one.add_argument("--point", help="<seq>x<batch> with a fixed batch; a training row needs one, a preparation none")
    one.add_argument("--root", help=ROOT_HELP)
    one.add_argument("--out", help="launch directory (default: <root>/measure/<row>/<seq>x<batch>, or .../sample)")
    one.add_argument("--timeout", type=float, default=LAUNCH_TIMEOUT_S, help="seconds for the launch")
    rl = commands.add_parser("rl", help="an RL row's verdict from the rl_metrics.py results of its launches")
    rl.add_argument("row")
    rl.add_argument("--base-results", nargs="+", required=True, help="one result per base launch, at least 3")
    rl.add_argument("--head-results", nargs="+", required=True, help="one result per head launch, as many")
    rl.add_argument("--base", help=base_help)
    rl.add_argument("--out", help="result directory (default: <root>/results/<row>)")
    rl.add_argument("--root", help=ROOT_HELP)
    commands.add_parser("report", help="a run's table and its result block").add_argument("dir")
    args = parser.parse_args(argv)
    if args.command == "list":
        rows = load_rows(ROWS_FILE, REPO_ROOT).values()
        width = max(len(row["id"]) for row in rows) + 2
        print(f"{'row':<{width}}{'category':<17}{'method':<19}{'launcher':<12}{'trainer GPUs':>12}  status")
        for row in rows:
            gpus = "-" if row["launcher"] == "preparation" else row["nproc"]
            layout = f"{row['method']:<19}{row['launcher']:<12}{gpus:>12}"
            print(f"{row['id']:<{width}}{row['category']:<17}{layout}  {row['status']}")
        return 0
    if args.command == "show":
        _show(_require_row(args.row))
        return 0
    if args.command == "data":
        row = _require_row(args.row)
        if row["launcher"] == "compose":
            raise SystemExit(f"{row['id']} is an RL row: its trainer reads its dataset itself")
        if row["launcher"] == "preparation" and args.seq:
            raise SystemExit(f"{row['id']} has no lengths: its data is one text sample")
        lengths = args.seq or sorted({point.seq for point in resolve_row_points(row)})
        for name, sha in build_data(_open_root(args.root), row, lengths, REPO_ROOT).items():
            print(f"[compare] {row['id']} {name}: sha256 {sha}")
        return 0
    if args.command == "run":
        return run(args)
    if args.command == "measure":
        return measure(args)
    if args.command == "rl":
        return judge_rl_results(args)
    result = Path(args.dir) / "result.json"
    if not result.is_file():
        raise SystemExit(f"{result} does not exist: `report` reads the directory a `run` or `rl` wrote with --out")
    return _print_result(json.loads(result.read_text()))


if __name__ == "__main__":
    raise SystemExit(main())
