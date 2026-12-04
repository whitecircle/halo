"""The reference row table: ``rows.yaml`` validated and loaded, a row's points parsed and selected, the paths of a
row's data under the scratch root and the scratch-root rule, and the values the driver reads from the scripts it
launches."""

from __future__ import annotations

import ast
import os
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import yaml

from scripts.benchmarks.reference import rl_metrics

REPO_ROOT = Path(__file__).resolve().parents[3]
KIT_DIR = Path(__file__).resolve().parent
ROWS_FILE = KIT_DIR / "rows.yaml"
RECORDING_SCRIPT = KIT_DIR / "recording.py"
DATA_SCRIPT = KIT_DIR / "data.py"
PREPARATION_SCRIPT = KIT_DIR / "preparation.py"
# Filled per launch by the driver: a training row's, and a preparation row's, whose REF_DATA is the text sample and
# REF_MODEL_DIR the tokenizer snapshot at the row's revision (prepare_dataset.py takes no revision).
TRAINING_PLACEHOLDERS = frozenset(
    {"REF_ROOT", "REF_SEQ", "REF_BATCH", "REF_STEPS", "REF_DATA", "REF_CANON", "REF_OUT", "REF_OUTPUT_DIR"}
)
PREPARATION_PLACEHOLDERS = frozenset({"REF_ROOT", "REF_DATA", "REF_MODEL_DIR", "REF_OUT", "REF_OUTPUT_DIR"})
LAUNCH_PLACEHOLDERS = TRAINING_PLACEHOLDERS | PREPARATION_PLACEHOLDERS
# Set per launch beside the placeholders, so a row's env may not name them either.
DRIVER_ENV = LAUNCH_PLACEHOLDERS | {"HF_DATASETS_CACHE", "PYTHONPATH", "PYTHONDONTWRITEBYTECODE"}
# Local paths exported before the run (a converted checkpoint).
LOCAL_PATH_PLACEHOLDERS = frozenset({"REF_MISTRAL4_BF16"})
PLACEHOLDER = re.compile(r"\$\{(REF_[A-Z0-9_]+)\}")
# Methods whose canonical file is the training set itself, a fixed rollout set each launch renders and tokenizes:
# the launch reads it as REF_DATA and gets no REF_CANON, since it holds no token rows with labels to check against.
ROLLOUT_METHODS = frozenset({"grpo-offline"})
ROW_FIELDS = (
    "id",
    "category",
    "method",
    "recipe",
    "script",
    "config",
    "launcher",
    "nproc",
    "dp",
    "unit",
    "model",
    "dataset",
    "points",
    "steps",
    "max_batch_probe",
    "checks",
    "fits",
    "status",
    "notes",
)
# Fields a row may leave out: the variables its launch sets, the bounds of its largest-batch search, the scalars of its
# signals check and the floors of its loss band from step 3 at the points its own identical launches measured.
OPTIONAL_ROW_FIELDS = ("env", "max_batch_tokens", "min_batch", "signals", "loss_band_floor")
CATEGORIES = ("step-time", "data-processing", "tokenization", "rl", "weight-sync")
# preparation: one CPU process of preparation.py, which times Halo's data preparation; it trains nothing and uses no
# GPU. compose: a trainer beside rollout servers a person starts; the row's notes are its commands.
LAUNCHERS = ("torchrun", "python", "preparation", "compose")
STATUSES = ("ready", "manual")
# What a row reports; the driver measures the rates (per GPU for a training row, per process for a preparation row),
# and an RL row's runs are measured by rl_metrics.py, a weight-sync row's in seconds per push.
UNITS = ("tokens", "samples", "rows", "text-tokens", "seconds")
# The unit of a preparation row of each preparation.py mode, its method.
PREPARATION_UNITS = {"data-processing": "rows", "tokenization": "text-tokens"}
CPU_UNITS = frozenset(PREPARATION_UNITS.values())
# A preparation row's text sample: the dataset fields preparation.py fetch records and the driver holds the row to.
SAMPLE_FIELDS = ("id", "revision", "file", "rows", "text_sha256")
# The variable a preparation row pins its map workers with; preparation.py holds its process to that many CPUs.
WORKERS_ENV = "HALO_DATASET_NUM_PROC"
# A training row lists the checks its loss supports, or signals for the logged scalars it names; batch_digests, which
# also runs the order and data checks where the launch records them, it always lists.
CHECKS = ("batch_digests", "step1_loss", "loss_band", "loss_mean")
# An RL row's checks, rl_metrics.py's own: every run trained one workload, and the head's reward, trainer-engine
# log-prob gap and generation length are no worse than the base's. Rollouts differ between launches by sampling, so
# no digest or loss check applies; workload it always lists.
RL_CHECKS = ("workload", "reward", "logprob_gap", "generation_length")
# The canonical rows data.py writes at each length, its sha256 record beside it.
CANONICAL_FILE = "canonical.jsonl"
# Halo's scratch volume, which the driver reads itself rather than through halo.env: it imports nothing from the tree
# it measures.
DATA_ROOT_ENV = "HALO_DATA_ROOT"
# The --root help of every command that writes under the scratch root, as resolve_root picks it.
ROOT_HELP = f"scratch directory (default: $REF_ROOT, else ${DATA_ROOT_ENV}/reference, else ~/.cache/halo-reference)"


def _script_constant(script: Path, name: str):
    """A module-level literal of ``script``, read from its source: importing recording.py would load Halo's trainers,
    and importing data.py or canonical.py Halo's data pipeline and, through data.py, every data writer."""
    for node in ast.parse(script.read_text()).body:
        targets = (
            node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
        )
        if any(isinstance(target, ast.Name) and target.id == name for target in targets):
            return ast.literal_eval(node.value)
    raise ValueError(f"{script.name} defines no module-level {name}, which the driver reads")


# The first step (1-based) recording.py counts throughput from; a row trains past it, so its window holds two or more.
MEASURED_FROM_STEP = _script_constant(RECORDING_SCRIPT, "MEASURED_FROM_STEP")
# Tokenizer, config and template files of a model snapshot, as canonical.py downloads them for data.py's bake.
TOKENIZER_FILES = _script_constant(KIT_DIR / "canonical.py", "TOKENIZER_FILES")
# The methods whose rows data.py packs to exactly a point's length; every other training method's rows vary in length.
FIXED_LENGTH_METHODS = _script_constant(DATA_SCRIPT, "TOKEN_ROW_METHODS")
# Each unit's rate, read from recording.py's key or, for a preparation row, from the key preparation.py judges its mode
# by.
RATE_KEYS = {
    "tokens": "tokens_per_second_per_gpu",
    "samples": "samples_per_second_per_gpu",
    **{PREPARATION_UNITS[mode]: key for mode, key in _script_constant(PREPARATION_SCRIPT, "RATE_KEYS").items()},
}
# A preparation row's unit and the key of the seconds preparation.py's clock ran in that mode.
CLOCK_KEYS = {PREPARATION_UNITS[mode]: key for mode, key in _script_constant(PREPARATION_SCRIPT, "CLOCK_KEYS").items()}
# The variables preparation.py records with each launch: its worker count and thread settings.
PREPARATION_ENV = _script_constant(PREPARATION_SCRIPT, "RECORDED_ENV")


@dataclass(frozen=True)
class Point:
    """One shape of a row; ``batch`` is ``"max"`` until the base's largest fitting batch replaces it. A preparation row
    has one point with no shape, :data:`WHOLE_SAMPLE` (seq 0): each launch measures its whole text sample."""

    seq: int
    batch: int | str

    @property
    def label(self) -> str:
        if self.seq == 0:
            return "whole sample"
        seq = f"{self.seq // 1024}k" if self.seq % 1024 == 0 else str(self.seq)
        return f"seq {seq}, batch {self.batch}"

    @property
    def key(self) -> str:
        return "sample" if self.seq == 0 else f"{self.seq}x{self.batch}"


WHOLE_SAMPLE = Point(0, 0)


def row_point_label(row_point: Point, measured: Point) -> str:
    """The result block's label of a row point: a ``batch: max`` point names its role and the batch it measured."""
    if row_point.batch != "max":
        return measured.label
    return f"{measured.label.partition(',')[0]}, largest batch that fits ({measured.batch})"


def parse_point(entry: Mapping) -> Point:
    """A ``{seq: <int>, batch: <int> | max}`` entry of ``rows.yaml``; anything else raises."""
    if set(entry) != {"seq", "batch"}:
        raise ValueError(f"a point is {{seq: <int>, batch: <int> | max}}, got {dict(entry)}")
    seq, batch = entry["seq"], entry["batch"]
    if not isinstance(seq, int) or seq < 1:
        raise ValueError(f"a point's seq is a positive integer, got {seq!r}")
    if batch != "max" and (not isinstance(batch, int) or batch < 1):
        raise ValueError(f"a point's batch is a positive integer or max, got {batch!r}")
    return Point(seq, batch)


def resolve_row_points(row: Mapping) -> list[Point]:
    """The points of ``row`` in row order: :data:`WHOLE_SAMPLE` alone for a preparation row."""
    return [WHOLE_SAMPLE] if row["launcher"] == "preparation" else [parse_point(point) for point in row["points"]]


def resolve_largest_batch(row: Mapping, seq: int) -> int:
    """The largest per-device batch a launch of ``row`` may train at ``seq``: a fixed point's batch, or the largest
    :func:`search_max_batch` can reach from ``min_batch`` in ``max_batch_probe`` launches, held to
    ``max_batch_tokens / seq`` where the row caps the search. ``data.py`` builds the rows of this batch."""
    batches = [parse_point(point).batch for point in row["points"] if point["seq"] == seq]
    if not batches:
        raise ValueError(f"{row['id']} has no point at seq {seq}")
    start = row.get("min_batch", 1)
    searched = start * 2 ** (row["max_batch_probe"] - 1)
    if cap := row.get("max_batch_tokens"):
        searched = min(searched, max(start, cap // seq))
    return max(searched if batch == "max" else batch for batch in batches)


def select_points(row: Mapping, selection: str) -> list[Point]:
    """``all``, or a comma list of ``<seq>x<batch>`` keys: a point of ``row``, or another integer batch at one of the
    row's sequence lengths, up to the largest batch its data holds rows for. A point named twice is measured once. A
    preparation row takes ``all`` only."""
    points = resolve_row_points(row)
    if selection == "all":
        return points
    if row["launcher"] == "preparation":
        raise ValueError(f"{row['id']} measures its whole sample in every launch: it has no points to select")
    by_key = {point.key: point for point in points}
    lengths = sorted({point.seq for point in points})
    selected = []
    for key in (key.strip() for key in selection.split(",") if key.strip()):
        if key in by_key:
            selected.append(by_key[key])
            continue
        seq, _, batch = key.partition("x")
        if not (seq.isdigit() and batch.isdigit() and int(seq) in lengths and int(batch) >= 1):
            raise ValueError(f"no point {key}: give <seq>x<batch> at one of the row's lengths {lengths}")
        if int(batch) > (largest := resolve_largest_batch(row, int(seq))):
            raise ValueError(
                f"no point {key}: the data at {seq} tokens holds the rows of batch {largest} at most, so a larger "
                "batch would train some rows twice"
            )
        selected.append(Point(int(seq), int(batch)))
    return list(dict.fromkeys(selected))


def resolve_points(points: Sequence[Point], resolve_max: Callable[[Point], Point]) -> dict[str, Point]:
    """Each of ``points`` by its key, with each ``batch: max`` point replaced by the point ``resolve_max`` finds.
    Two keys may resolve to one shape, which is measured and counted once."""
    return {point.key: resolve_max(point) if point.batch == "max" else point for point in points}


def resolve_tree_script(tree: Path, script: Path) -> Path:
    """``script``, one of the kit's own scripts (:data:`RECORDING_SCRIPT` and the like), in ``tree``'s copy of the
    kit: each side launches its own."""
    return tree / script.relative_to(REPO_ROOT)


def placeholders(text: str) -> set[str]:
    return set(PLACEHOLDER.findall(text))


def _model_problems(row: Mapping, template: Mapping) -> list[str]:
    """The config loads the row's model (or a local path placeholder) and pins no revision other than the row's."""
    model, loads = row["model"], template.get("model_name_or_path")
    problems = []
    if loads != model["id"] and not PLACEHOLDER.fullmatch(str(loads)):
        problems.append(f"config loads {loads!r}, the row names model {model['id']!r}")
    if "model_revision" in template and template["model_revision"] != model["revision"]:
        problems.append(f"config pins model_revision {template['model_revision']!r}, the row {model['revision']!r}")
    return problems


def _preparation_row_problems(row: Mapping) -> list[str]:
    """A preparation row runs its method, a preparation.py mode and its category, once per launch over its whole
    pinned text sample, with the map workers its env pins; nothing trains, so it has no points, steps or GPUs, and its
    one check is the digests."""
    problems = []
    if row["method"] not in PREPARATION_UNITS:
        problems.append(f"method {row['method']!r} is not a preparation.py mode, one of {sorted(PREPARATION_UNITS)}")
    elif row["unit"] != PREPARATION_UNITS[row["method"]]:
        problems.append(f"a {row['method']} row reports unit {PREPARATION_UNITS[row['method']]}, not {row['unit']!r}")
    if row["category"] != row["method"]:
        problems.append(f"category {row['category']!r} is not its method {row['method']!r}")
    for name in ("nproc", "dp", "steps", "max_batch_probe"):
        if row[name] != 0:
            problems.append(f"{name} {row[name]!r} is not 0: a preparation row trains nothing and probes no batch")
    if row["points"]:
        problems.append("a preparation row has no points: every launch measures the whole sample")
    if row["checks"] != ["batch_digests"]:
        problems.append(f"checks {row['checks']!r} are not [batch_digests]: a preparation row has no loss to check")
    workers = row.get("env", {}).get(WORKERS_ENV) if isinstance(row.get("env", {}), Mapping) else None
    if not (isinstance(workers, str) and workers.isdigit() and int(workers) >= 1):
        problems.append(f"env pins no positive {WORKERS_ENV}: the rate depends on the worker count")
    if not isinstance(row["dataset"], Mapping) or not set(SAMPLE_FIELDS) <= row["dataset"].keys():
        problems.append(f"dataset is not the text sample {{{', '.join(SAMPLE_FIELDS)}}}")
    return problems


def _check_problems(row: Mapping) -> list[str]:
    """A training or RL row lists its checks from the ones its kind knows, and always the one that holds what every
    launch trained: batch_digests for a training row, workload for an RL row."""
    is_rl = row["method"] in rl_metrics.METHODS
    known, required = (RL_CHECKS, "workload") if is_rl else ((*CHECKS, "signals"), "batch_digests")
    checks = row["checks"]
    if not isinstance(checks, list):
        return [f"checks {checks!r} is not a list"]
    problems = [f"checks {unknown} are not among {known}"] if (unknown := sorted(set(checks) - set(known))) else []
    if required not in checks:
        problems.append(f"checks {checks} lack {required}, which holds what every launch trained")
    signals = row.get("signals")
    if signals is not None and not (
        isinstance(signals, list) and signals and all(isinstance(name, str) and name for name in signals)
    ):
        problems.append(f"signals {signals!r} is not a list of the names of scalars the trainer logs")
    elif ("signals" in checks) != (signals is not None):
        problems.append("a row lists the signals check exactly when it names its signals")
    return problems


def _loss_band_floor_problems(row: Mapping, points: Sequence[Point]) -> list[str]:
    """A row's ``loss_band_floor`` maps the key of one of its points with a fixed batch to a fraction of the loss, and
    only a row that lists loss_band declares one: a ``batch: max`` point is judged under the batch the search finds."""
    if "loss_band_floor" not in row:
        return []
    floors = row["loss_band_floor"]
    if not isinstance(floors, Mapping) or not floors:
        return [f"loss_band_floor {floors!r} is not a mapping of point keys to floors: leave it out for no floor"]
    problems = [] if "loss_band" in row["checks"] else ["loss_band_floor is set on a row that does not list loss_band"]
    fixed = [point.key for point in points if point.batch != "max"]
    for key, floor in floors.items():
        if key not in fixed:
            problems.append(f"loss_band_floor names {key!r}, not one of the row's points with a fixed batch {fixed}")
        if isinstance(floor, bool) or not isinstance(floor, int | float) or not 0 < floor < 1:
            problems.append(f"loss_band_floor at {key} is {floor!r}, not a fraction of the loss between 0 and 1")
    return problems


def _dataset_problems(dataset: Mapping, method: str) -> list[str]:
    """A training row's dataset may name one ``file`` of its repo and pin the ``sha256`` of the row's canonical file;
    a rollout row pins it, since its canonical file is the training set."""
    problems = []
    if "file" in dataset and not (isinstance(dataset["file"], str) and dataset["file"]):
        problems.append(f"dataset file {dataset['file']!r} is not a path in the dataset repo")
    pinned = dataset.get("sha256")
    if pinned is not None and not (isinstance(pinned, str) and re.fullmatch(r"[0-9a-f]{64}", pinned)):
        problems.append(f"dataset sha256 {pinned!r} is not a sha256 hex digest")
    if method in ROLLOUT_METHODS and pinned is None:
        problems.append("dataset pins no sha256: a rollout row pins its canonical file, the set it trains on")
    return problems


def _launch_placeholders(row: Mapping) -> frozenset[str]:
    """The placeholders a launch of ``row`` fills (:func:`launch_env`), and the local paths of a training row."""
    if row["launcher"] == "preparation":
        return PREPARATION_PLACEHOLDERS
    filled = TRAINING_PLACEHOLDERS | LOCAL_PATH_PLACEHOLDERS
    return filled - {"REF_CANON"} if row["method"] in ROLLOUT_METHODS else filled


def _row_problems(row: Mapping, root: Path) -> list[str]:
    problems = [f"lacks {name}" for name in ROW_FIELDS if name not in row]
    problems += [f"has unknown field {name}" for name in row if name not in ROW_FIELDS + OPTIONAL_ROW_FIELDS]
    if problems:
        return problems
    preparation = row["launcher"] == "preparation"
    problems += _preparation_row_problems(row) if preparation else _check_problems(row)
    if row["category"] not in CATEGORIES:
        problems.append(f"category {row['category']!r} is not one of {CATEGORIES}")
    if row["launcher"] not in LAUNCHERS:
        problems.append(f"launcher {row['launcher']!r} is not one of {LAUNCHERS}")
    if row["status"] not in STATUSES:
        problems.append(f"status {row['status']!r} is not one of {STATUSES}")
    if row["unit"] not in UNITS:
        problems.append(f"unit {row['unit']!r} is not one of {UNITS}")
    if row["status"] != "manual" and (row["launcher"] == "compose" or row["unit"] not in RATE_KEYS):
        problems.append("a compose row and a row measured in seconds carry status: manual")
    for name in () if preparation else ("nproc", "dp", "steps", "max_batch_probe"):
        if not isinstance(row[name], int) or row[name] < 1:
            problems.append(f"{name} {row[name]!r} is not a positive integer")
    if not isinstance(start := row.get("min_batch", 1), int) or start < 1:
        problems.append(f"min_batch {start!r} is not a positive integer")
    if isinstance(row["nproc"], int) and isinstance(row["dp"], int) and row["dp"] >= 1 and row["nproc"] % row["dp"]:
        problems.append(f"dp {row['dp']} does not divide nproc {row['nproc']}")
    window = isinstance(row["steps"], int) and not preparation and row["status"] != "manual"
    if window and row["steps"] <= MEASURED_FROM_STEP:
        problems.append(
            f"steps {row['steps']} leaves no measured window: throughput counts steps {MEASURED_FROM_STEP} to the "
            f"end, so a row trains at least {MEASURED_FROM_STEP + 1}"
        )
    env = row.get("env", {})
    if not isinstance(env, Mapping) or not all(isinstance(value, str) for value in env.values()):
        problems.append(f"env {env!r} is not a mapping of variable names to strings")
    elif reserved := sorted(env.keys() & DRIVER_ENV):
        problems.append(f"env sets {reserved}, which the driver sets per launch")
    for name in ("model", "dataset"):
        if not isinstance(row[name], Mapping) or not {"id", "revision"} <= row[name].keys():
            problems.append(f"{name} is not {{id: ..., revision: ...}}")
        elif name == "dataset" and not preparation:
            problems += _dataset_problems(row["dataset"], row["method"])
    try:
        points = [parse_point(point) for point in row["points"]]
    except (TypeError, ValueError) as error:
        problems.append(str(error))
    else:
        problems += _loss_band_floor_problems(row, points)
        limit = row.get("max_batch_tokens")
        searched = [point.seq for point in points if point.batch == "max"]
        if limit is not None and (not isinstance(limit, int) or any(seq > limit for seq in searched)):
            problems.append(f"max_batch_tokens {limit!r} is not an integer of at least every batch: max length")
    if not (root / row["script"]).is_file():
        problems.append(f"script {row['script']} does not exist")
    config = root / row["config"]
    if not config.is_file():
        return [*problems, f"config {row['config']} does not exist"]
    text = config.read_text()
    if unknown := sorted(placeholders(text) - _launch_placeholders(row)):
        problems.append(
            f"config {row['config']} uses placeholders {unknown} that a launch of a {row['method']} row lacks"
        )
    if isinstance(row["model"], Mapping) and {"id", "revision"} <= row["model"].keys():
        problems += _model_problems(row, yaml.safe_load(text) or {})
    return problems


def validate_rows(entries: Sequence[Mapping], root: Path = REPO_ROOT) -> dict[str, dict]:
    """The rows by id. A missing or unknown field, a duplicate id, an unknown category, launcher, status or
    placeholder, checks the row's kind does not know or that lack the one it always lists, a malformed dataset file or
    sha256, too few steps for a measured window, an env that sets a per-launch variable, a malformed point, a
    ``loss_band_floor`` that breaks :func:`_loss_band_floor_problems`'s rules, a missing script or config, a config
    that loads another model or pins another revision, or a preparation row that breaks
    :func:`_preparation_row_problems`'s rules raises, naming every problem."""
    rows, problems = {}, []
    for index, row in enumerate(entries):
        name = row.get("id", f"entry {index}") if isinstance(row, Mapping) else f"entry {index}"
        if not isinstance(row, Mapping):
            problems.append(f"{name}: is not a mapping")
            continue
        if name in rows:
            problems.append(f"{name}: the id is used twice")
        problems += [f"{name}: {problem}" for problem in _row_problems(row, root)]
        rows[name] = dict(row)
    if problems:
        raise ValueError("rows.yaml is invalid:\n  " + "\n  ".join(problems))
    return rows


def load_rows(path: Path = ROWS_FILE, root: Path = REPO_ROOT) -> dict[str, dict]:
    """The validated rows of ``path``, each over the file's ``defaults:`` mapping."""
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, Mapping) or not isinstance(data.get("rows"), list):
        raise ValueError(f"{path} holds a mapping with a `rows:` list")
    defaults = data.get("defaults", {})
    if unknown := sorted(set(defaults) - set(ROW_FIELDS + OPTIONAL_ROW_FIELDS)):
        raise ValueError(f"{path}: defaults name unknown fields {unknown}")
    return validate_rows([defaults | row if isinstance(row, Mapping) else row for row in data["rows"]], root)


def data_dir(root: Path, row_id: str, seq: int) -> Path:
    """Where ``data.py`` writes a row's canonical rows at one sequence length."""
    return root / "data" / row_id / f"s{seq}"


def sample_path(root: Path, row: Mapping) -> Path:
    """Where ``preparation.py fetch`` writes a preparation row's text sample, its ``.sha256`` record beside it."""
    dataset = row["dataset"]
    name = f"{dataset['id'].replace('/', '--')}-{dataset['revision'][:12]}-{dataset['rows']}.parquet"
    return root / "data" / "samples" / name


def resolve_root(given: str | None) -> tuple[Path, str]:
    """The scratch root every command uses, and where it came from: ``given`` (--root), else ``REF_ROOT``, else
    ``HALO_DATA_ROOT/reference``, else ``~/.cache/halo-reference``; absolute, since launches run in other trees."""
    if given:
        return Path(given).expanduser().absolute(), "--root"
    if ref_root := os.environ.get("REF_ROOT"):
        return Path(ref_root).expanduser().absolute(), "REF_ROOT"
    if data_root := os.environ.get(DATA_ROOT_ENV):
        return Path(data_root).expanduser().absolute() / "reference", DATA_ROOT_ENV
    return Path.home() / ".cache" / "halo-reference", "the default"
