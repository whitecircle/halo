"""Halo's own data preparation measured on CPU, cold on every run: the packed raw-text bake of ``prepare_dataset.py
--mode text --pack_sequences`` (``data-processing``) or its tokenize stage with the loads that feed it
(``tokenization``), timed and held to the pinned CPUs, with a digest of every output row. ``fetch`` writes the pinned
text sample. Run from the measured tree: ``preparation.py <mode> <config.yaml> [--key=value ...]`` (the result goes to
``REF_OUT``) or ``preparation.py fetch <out.parquet>``.
"""

import argparse
import contextlib
import hashlib
import json
import logging
import os
import platform
import re
import resource
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import datasets
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import tokenizers
import transformers
from datasets import Dataset, load_from_disk
from huggingface_hub import HfFileSystem
from transformers import PreTrainedTokenizerBase

# The measured tree is the working directory, so a base tree measured with the head's copy of this file imports the
# base's Halo.
sys.path.insert(0, str(Path.cwd()))

from scripts.benchmarks.reference.host import (  # noqa: E402
    available_cpu_count,
    ensure_child_subreaper,
    find_unified_cgroup,
    read_cgroup_cpu_seconds,
    read_process_table,
    resolve_cgroup_processes_outside,
    resolve_descendants,
)

if __name__ == "__main__":
    # Before Halo's imports run the tree's code: a process it double-forks away then stays below this one, in the
    # process tree's count and in this run's cgroup reading.
    ensure_child_subreaper()

from halo.configs.parser import HaloArgumentParser  # noqa: E402
from halo.data.pipeline.coordinated_map import dataset_num_proc_override, scratch_dataset_maps  # noqa: E402
from halo.data.preprocessed.metadata import PreprocessingConfig, load_preprocessed_metadata  # noqa: E402
from halo.data.preprocessed.prepare_dataset_tool import (  # noqa: E402
    PrepareDatasetArguments,
    load_input_dataset,
    load_tokenizer,
    require_declared_columns,
    run_dataset_preparation,
)
from halo.data.preprocessed.tokenization import tokenize_dataset  # noqa: E402
from halo.log import configure_cli_logging  # noqa: E402

# Each mode and the key of the rate it is judged by, and of the seconds its clock ran.
RATE_KEYS = {"data-processing": "input_rows_per_second", "tokenization": "tokens_per_second"}
CLOCK_KEYS = {"data-processing": "total_s", "tokenization": "tokenize_s"}
MODES = tuple(RATE_KEYS)
PREPARATION_SCRIPT = "scripts/before_training/prepare_dataset.py"
# Map workers when HALO_DATASET_NUM_PROC is unset. Rows per second scales with cores, so a row pins the count and
# the process is held to that many CPUs.
DEFAULT_WORKERS = 16
DIGEST_HEX_CHARS = 16
# Output rows per entry of `batch_digests`, so a mismatch names the block it starts in.
DIGEST_BLOCK_ROWS = 256
# The baked columns a training run reads, in digest order; a packed text artifact holds both PACKED_COLUMNS.
TRAINED_COLUMNS = ("input_ids", "labels", "seq_lengths")
PACKED_COLUMNS = ("input_ids", "seq_lengths")
TOKEN_COLUMNS = ("input_ids",)
# The pinned raw-text sample: the first rows of one file of the corpus Halo's pre-training docs name.
SAMPLE_REPO = "HuggingFaceFW/fineweb-edu"
SAMPLE_REVISION = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
SAMPLE_FILE = "sample/10BT/000_00000.parquet"
SAMPLE_COLUMNS = ("id", "text")
# At 20,000 rows fixed costs hide a doubling of workers; at 100,000 the bake takes 20 to 28 s on 16 workers and scales.
SAMPLE_ROWS = 100_000
# Halo's coordinated dataset operations log "[<operation>] Main (rank <r>)..." and "... completed" around each one.
OPERATION_LOG = re.compile(r"^\[(?P<operation>.+)\] Main \(rank \d+\)(?P<end>\.\.\.| completed)$")
READ_CHUNK_BYTES = 1 << 24
RECORDED_ENV = ("HALO_DATASET_NUM_PROC", "TOKENIZERS_PARALLELISM", "RAYON_NUM_THREADS", "OMP_NUM_THREADS")
# The CPU seconds the clocked work may use: this many per second per pinned CPU, plus CPU_SECONDS_SLACK for the
# accounting's grain on a short clock. Work held to its pinned CPUs cannot pass 1 per second per CPU.
PINNED_CPU_LIMIT = 1.05
CPU_SECONDS_SLACK = 1.0
# The most times the CPU seconds are read while a child is reaped during the read; the last read then stands.
CPU_READ_ATTEMPTS = 3


class OperationClock(logging.Handler):
    """The wall-clock start and end of every coordinated dataset operation Halo logs while it is attached."""

    def __init__(self) -> None:
        super().__init__(level=logging.INFO)
        self.starts: dict[str, float] = {}
        self.spans: list[tuple[str, float, float]] = []

    def emit(self, record: logging.LogRecord) -> None:
        match = OPERATION_LOG.match(record.getMessage())
        if match is None:
            return
        if match["end"] == "...":
            self.starts[match["operation"]] = record.created
        elif match["operation"] in self.starts:
            self.spans.append((match["operation"], self.starts.pop(match["operation"]), record.created))


def resolve_stage_seconds(spans: Sequence[tuple[str, float, float]], start: float, end: float) -> dict[str, float]:
    """Seconds per stage of a bake run from ``start`` to ``end`` (``time.time()``): ``load`` up to the first logged
    operation, each operation by name, ``write`` after the last one; ``{}`` when no operation was logged."""
    if not spans:
        return {}
    stages = {"load": spans[0][1] - start}
    for name, began, ended in spans:
        stages[name] = stages.get(name, 0.0) + ended - began
    stages["write"] = end - spans[-1][2]
    return {name: round(seconds, 3) for name, seconds in stages.items()}


def _integer_lists(table: pa.Table, column: str) -> tuple[np.ndarray, np.ndarray]:
    """Row offsets and little-endian int64 values of an integer-list column; a null row or value raises."""
    array = table.column(column).combine_chunks()
    kind = array.type
    if not (pa.types.is_list(kind) or pa.types.is_large_list(kind)) or not pa.types.is_integer(kind.value_type):
        raise ValueError(f"column {column!r} is {kind}, not a list of integers: the digest reads token ids only")
    values = array.flatten()
    if array.null_count or values.null_count:
        raise ValueError(f"column {column!r} holds a null row or value: an output row lost its ids")
    offsets = array.offsets.to_numpy()
    return offsets - offsets[0], values.to_numpy().astype("<i8", copy=False)


def digest_rows(dataset: Dataset, columns: Sequence[str]) -> dict:
    """sha256 over every row in order: per row, per column of ``columns`` in that order, the column name, the row's
    length and its values as little-endian int64, so a storage width is no data change but one id, a row boundary or
    the row order is. Also one digest per :data:`DIGEST_BLOCK_ROWS` rows, the row count and the ``input_ids`` count.
    A missing column or an empty dataset raises."""
    missing = [column for column in columns if column not in dataset.column_names]
    if missing:
        raise ValueError(f"the output has no column {missing} (it holds {dataset.column_names})")
    if len(dataset) == 0:
        raise ValueError("the output holds no row")
    total, blocks, tokens = hashlib.sha256(), [], 0
    for table in dataset.with_format("arrow").iter(batch_size=DIGEST_BLOCK_ROWS):
        block = hashlib.sha256()
        lists = [(column, *_integer_lists(table, column)) for column in columns]
        for row in range(table.num_rows):
            for column, offsets, values in lists:
                start, end = offsets[row], offsets[row + 1]
                header, payload = f"{column}|({end - start},)".encode(), values[start:end].tobytes()
                for sha in (total, block):
                    sha.update(header)
                    sha.update(payload)
        blocks.append(block.hexdigest()[:DIGEST_HEX_CHARS])
        tokens += sum(int(offsets[-1]) for column, offsets, _ in lists if column == "input_ids")
    return {
        "content_sha256": total.hexdigest(),
        "batch_digests": {"0": blocks},
        "digest_columns": list(columns),
        "digest_block_rows": DIGEST_BLOCK_ROWS,
        "rows": len(dataset),
        "tokens": tokens,
    }


def file_sha256(path: Path) -> str:
    """Reads the whole file, which also leaves it in the page cache for every run alike."""
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(READ_CHUNK_BYTES):
            sha.update(chunk)
    return sha.hexdigest()


def text_sha256(texts: Sequence[str]) -> str:
    """sha256 over each text's UTF-8 length and bytes in order: the sample's identity, whatever wrote the file."""
    sha = hashlib.sha256()
    for text in texts:
        encoded = text.encode()
        sha.update(len(encoded).to_bytes(8, "little"))
        sha.update(encoded)
    return sha.hexdigest()


def fetch_sample(out: Path, rows: int = SAMPLE_ROWS) -> dict:
    """Write the first ``rows`` rows of the pinned sample file to ``out``, with a ``.sha256`` JSON beside it; an
    existing ``out`` is verified against that JSON instead, and any difference raises."""
    sidecar = out.with_name(f"{out.name}.sha256")
    expected = {"repo": SAMPLE_REPO, "revision": SAMPLE_REVISION, "file": SAMPLE_FILE, "rows": rows}
    if out.exists():
        if not sidecar.is_file():
            raise FileExistsError(f"{out} exists without {sidecar.name}: delete it and fetch again")
        record = json.loads(sidecar.read_text())
        pinned = {key: record.get(key) for key in expected}
        if pinned != expected or file_sha256(out) != record["file_sha256"]:
            raise ValueError(f"{out} is not the pinned sample {expected} it was fetched as: delete it and fetch again")
        return record
    with HfFileSystem().open(f"datasets/{SAMPLE_REPO}@{SAMPLE_REVISION}/{SAMPLE_FILE}", "rb") as handle:
        parquet = pq.ParquetFile(handle)
        groups, held = [], 0
        while held < rows:
            if len(groups) == parquet.metadata.num_row_groups:
                raise ValueError(f"{SAMPLE_FILE} holds {held} rows, fewer than the {rows} asked for")
            held += parquet.metadata.row_group(len(groups)).num_rows
            groups.append(len(groups))
        table = parquet.read_row_groups(groups, columns=list(SAMPLE_COLUMNS)).slice(0, rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Named per process: several builds may fetch the one sample of a root at once, and each renames its own file.
    partial = out.with_name(f"{out.name}.{os.getpid()}.partial")
    pq.write_table(table, partial)
    os.replace(partial, out)
    record = expected | {
        "columns": list(SAMPLE_COLUMNS),
        "file_sha256": file_sha256(out),
        "text_sha256": text_sha256(table.column("text").to_pylist()),
    }
    sidecar.write_text(json.dumps(record, indent=1) + "\n")
    return record


def find_tree_commit(tree: Path) -> str | None:
    """``tree``'s checked-out commit, or None for an exported tree, which has no ``.git``: git is never asked there,
    since it would walk up and answer for an enclosing checkout."""
    if not (tree / ".git").exists():
        return None
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=tree, capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else None


def resolve_workers() -> int:
    """``HALO_DATASET_NUM_PROC``, the variable Halo's maps read, else :data:`DEFAULT_WORKERS`."""
    override = dataset_num_proc_override()
    return DEFAULT_WORKERS if override is None else override


def apply_cpu_pin(count: int) -> list[int]:
    """Hold every thread of this process, and so every worker it starts, to the first ``count`` CPUs it may use, so
    no change can buy its rate with more cores than the row pins. Fewer usable CPUs than ``count`` raises."""
    allowed = sorted(os.sched_getaffinity(0))
    if available_cpu_count() < count:
        raise SystemExit(
            f"this process may use {available_cpu_count()} CPUs, fewer than the {count} workers the row pins: give "
            f"the container at least {count} CPUs"
        )
    chosen = allowed[:count]
    for thread in os.listdir("/proc/self/task"):
        with contextlib.suppress(ProcessLookupError):  # a thread that exited needs no pin
            os.sched_setaffinity(int(thread), chosen)
    return chosen


def _descendant_cpu_seconds() -> float:
    """The CPU seconds every live descendant of this process has used, each with the children it has reaped, from
    /proc: a worker the measured work has not joined yet. A process a double fork moved away is one while this process
    is the subreaper (:func:`ensure_child_subreaper`); a process that left the tree another way is not."""
    table = read_process_table()
    ticks = sum(table[pid].cpu_ticks for pid in resolve_descendants(table, [os.getpid()]))
    return ticks / os.sysconf("SC_CLK_TCK")


def _rusage_seconds(who: int) -> float:
    usage = resource.getrusage(who)
    return usage.ru_utime + usage.ru_stime


def read_cpu_seconds() -> float:
    """The CPU seconds this process, every child it has reaped and every live descendant have used
    (:func:`_descendant_cpu_seconds`), so a pool's workers count whether or not the pool is joined when it is read. A
    child reaped while the live descendants are read is in neither count, so the read repeats until no child was
    reaped during it, :data:`CPU_READ_ATTEMPTS` times at most; the last attempt can only count such a child twice."""
    for _ in range(CPU_READ_ATTEMPTS):
        reaped = _rusage_seconds(resource.RUSAGE_CHILDREN)
        live = _descendant_cpu_seconds()
        if (after := _rusage_seconds(resource.RUSAGE_CHILDREN)) == reaped:
            break
    return _rusage_seconds(resource.RUSAGE_SELF) + after + live


class CpuMeter:
    """The CPU seconds the clocked work used, read just outside the clock: by the measured process tree
    (:func:`read_cpu_seconds`) and by this process's cgroup, which also counts a process that left the tree. The cgroup's
    count is None where the cgroup accounts no CPU time (no cgroup v2) or held a process outside this run at either read
    (:func:`resolve_cgroup_processes_outside`), such as another job's in a shared container."""

    def __init__(self) -> None:
        self.cgroup = find_unified_cgroup()
        self.outside: set[int] = set()
        self.began: tuple[float, float | None] = (0.0, None)

    def start(self) -> None:
        """Read both counts; call just before the clock starts."""
        self._find_outside()
        cgroup = None if self.cgroup is None else read_cgroup_cpu_seconds(self.cgroup)
        self.began = (read_cpu_seconds(), cgroup)

    def stop(self) -> dict:
        """Read both counts again just after the clock stops: ``cpu_seconds``, ``cgroup_cpu_seconds``, and
        ``cgroup_outside_run``, the processes outside this run the cgroup held (None without a cgroup count)."""
        tree = read_cpu_seconds() - self.began[0]
        cgroup = None if self.cgroup is None else read_cgroup_cpu_seconds(self.cgroup) - self.began[1]
        self._find_outside()
        metered = cgroup is not None and not self.outside
        return {
            "cpu_seconds": round(tree, 3),
            "cgroup_cpu_seconds": round(cgroup, 3) if metered else None,
            "cgroup_outside_run": None if self.cgroup is None else sorted(self.outside),
        }

    def _find_outside(self) -> None:
        if self.cgroup is not None:
            self.outside.update(resolve_cgroup_processes_outside(self.cgroup, os.getpid()))


def verify_cpu_seconds(cpu_seconds: float, seconds: float, pinned: int, counted: str = "the measured work") -> None:
    """Raise SystemExit when ``counted`` used more CPU seconds than ``pinned`` CPUs give in ``seconds``
    (:data:`PINNED_CPU_LIMIT`, :data:`CPU_SECONDS_SLACK`): a process or thread of it ran on CPUs past the pin."""
    limit = PINNED_CPU_LIMIT * pinned * seconds + CPU_SECONDS_SLACK
    if cpu_seconds > limit:
        raise SystemExit(
            f"{counted} used {cpu_seconds:.1f} CPU seconds in {seconds:.1f} s, more than the {limit:.1f} its {pinned} "
            "pinned CPUs give: a worker widened its CPU affinity past the pin, so the rate bought more cores than the "
            "row pins. Keep every process and thread on the CPUs the process starts with"
        )


def require_cold_cache() -> Path:
    """``HF_DATASETS_CACHE``, which must name an absent or empty directory: a cache any earlier run wrote would turn
    the input load and the maps warm."""
    cache = os.environ.get("HF_DATASETS_CACHE")
    if not cache:
        raise SystemExit("set HF_DATASETS_CACHE to a fresh directory: every measured run starts with an empty cache")
    path = Path(cache)
    if path.exists() and any(path.iterdir()):
        raise SystemExit(f"HF_DATASETS_CACHE={path} is not empty: point each run at a new directory, so it runs cold")
    return path


def parse_preparation_config(
    config: str, overrides: Sequence[str], workers: int
) -> tuple[PrepareDatasetArguments, PreprocessingConfig]:
    """``prepare_dataset.py``'s arguments from ``config`` and its ``--key=value`` overrides, as its parser reads
    them, with ``num_proc`` set to ``workers``. Only the packed raw-text bake of a local parquet file with a local
    tokenizer directory is measured."""
    parser = HaloArgumentParser((PrepareDatasetArguments, PreprocessingConfig))
    values = parser.load_values([config, *overrides])
    if "num_proc" in values:
        raise ValueError("drop num_proc from the config: the worker count comes from HALO_DATASET_NUM_PROC")
    if values.get("mode") != "text" or values.get("pack_sequences") is not True:
        raise ValueError("the reference preparation is the packed raw-text bake: set mode: text, pack_sequences: true")
    if values.get("overwrite") or values.get("dry_run"):
        raise ValueError("a measured bake writes a fresh output and runs for real: drop overwrite and dry_run")
    if not str(values.get("input", "")).endswith(".parquet") or not Path(values["input"]).is_file():
        raise ValueError(
            f"input must be a local .parquet file (preparation.py fetch writes one), got {values.get('input')!r}"
        )
    if not Path(str(values.get("model_name_or_path", ""))).is_dir():
        raise ValueError(
            "model_name_or_path must be a local directory of the tokenizer's files (the driver passes the row's "
            f"snapshot as REF_MODEL_DIR), got {values.get('model_name_or_path')!r}"
        )
    return parser.parse_dict(values | {"num_proc": workers})


def tokenizer_sha256(tokenizer: PreTrainedTokenizerBase) -> str | None:
    """sha256 of the fast tokenizer's serialized model, or None for a slow one."""
    backend = getattr(tokenizer, "backend_tokenizer", None)
    return hashlib.sha256(backend.to_str().encode()).hexdigest() if backend is not None else None


def read_artifact(output: str, config: PreprocessingConfig) -> Dataset:
    """The baked ``train`` split as training loads it, after checking the stamp against ``config``."""
    metadata = load_preprocessed_metadata(output)
    train = load_from_disk(output)["train"]
    if not metadata.packed or metadata.max_length != config.max_length:
        raise ValueError(f"{output} is stamped packed={metadata.packed}, max_length={metadata.max_length}")
    if metadata.total_train_examples != len(train):
        raise ValueError(f"{output} is stamped {metadata.total_train_examples} rows and holds {len(train)}")
    missing = [column for column in PACKED_COLUMNS if column not in train.column_names]
    if missing:
        raise ValueError(f"{output} has no {missing} column: a packed row would train as one document")
    return train


def measure_data_processing(args: PrepareDatasetArguments, config: PreprocessingConfig) -> dict:
    """The whole bake of ``prepare_dataset.py``, timed from its call until its published output is read back, so the
    clock waits for whatever the bake left to finish; then digested."""
    clock, meter = OperationClock(), CpuMeter()
    halo_logger = logging.getLogger("halo")
    halo_logger.addHandler(clock)
    try:
        meter.start()
        start, began = time.time(), time.perf_counter()
        run_dataset_preparation(args, config)
        train = read_artifact(args.output, config)
        ended, end = time.perf_counter(), time.time()
        cpu = meter.stop()
    finally:
        halo_logger.removeHandler(clock)
    seconds = ended - began
    digest = digest_rows(train, [column for column in TRAINED_COLUMNS if column in train.column_names])
    rows = digest.pop("rows")
    tokens = digest.pop("tokens")
    return {
        "total_s": round(seconds, 3),
        **cpu,
        "stage_seconds": resolve_stage_seconds(clock.spans, start, end),
        "output_rows": rows,
        "output_tokens": tokens,
        "output_columns": sorted(train.column_names),
        "output_tokens_per_second": tokens / seconds,
        **digest,
    }


def measure_tokenization(args: PrepareDatasetArguments, config: PreprocessingConfig, cache: Path) -> dict:
    """Halo's tokenize stage (``tokenize_dataset``) over the sample, timed together with the tokenizer and sample loads
    that feed it, so no work moves out of the clock into them; then digested. ``load_s`` is the loads' share."""
    meter = CpuMeter()
    meter.start()
    began = time.perf_counter()
    tokenizer = load_tokenizer(config)
    dataset = load_input_dataset(args)
    load_seconds = time.perf_counter() - began
    require_declared_columns(dataset, config, args.input)
    with scratch_dataset_maps(str(cache / "tokenization-maps")):
        tokenized = tokenize_dataset(dataset["train"], tokenizer, config, "train")
        ended = time.perf_counter()
        cpu = meter.stop()
        digest = digest_rows(tokenized, TOKEN_COLUMNS)
    seconds = ended - began
    rows = digest.pop("rows")
    tokens = digest.pop("tokens")
    return {
        "tokenize_s": round(seconds, 3),
        "load_s": round(load_seconds, 3),
        **cpu,
        "tokenized_rows": rows,
        "total_tokens": tokens,
        "tokens_per_second": tokens / seconds,
        **digest,
    }


def measure(mode: str, config: str, overrides: Sequence[str]) -> dict:
    """One cold measurement of ``mode`` in the working directory's tree: the result ``REF_OUT`` receives."""
    if mode not in MODES:
        raise SystemExit(f"unknown mode {mode!r}: one of {', '.join(MODES)}, or fetch")
    cache = require_cold_cache()
    workers = resolve_workers()
    usable = available_cpu_count()
    cpus = apply_cpu_pin(workers)
    args, preparation = parse_preparation_config(config, overrides, workers)
    configure_cli_logging(verbose=args.verbose)
    sample = Path(args.input)
    sample_sha256 = file_sha256(sample)
    input_rows = pq.ParquetFile(sample).metadata.num_rows
    if input_rows == 0:
        raise ValueError(f"the sample {sample} holds no row: fetch it again")
    # Read before the clock starts in either mode, so the tokenizer's files are in the page cache for every run alike;
    # the measured tree loads its tokenizer inside the clock.
    for path in sorted(Path(preparation.model_name_or_path).iterdir()):
        if path.is_file():
            file_sha256(path)
    load_start = os.getloadavg()
    if mode == "data-processing":
        measured = measure_data_processing(args, preparation)
        measured["input_rows_per_second"] = input_rows / measured["total_s"]
    else:
        measured = measure_tokenization(args, preparation, cache)
    verify_cpu_seconds(measured["cpu_seconds"], measured[CLOCK_KEYS[mode]], len(cpus))
    if measured["cgroup_cpu_seconds"] is not None:
        counted = "the processes of the launch's cgroup, one that left the measured process tree among them,"
        verify_cpu_seconds(measured["cgroup_cpu_seconds"], measured[CLOCK_KEYS[mode]], len(cpus), counted)
    # Loaded again for the record only, once the clock has stopped.
    tokenizer = load_tokenizer(preparation)
    return {
        "mode": mode,
        **measured,
        "input_rows": input_rows,
        "sample": {"path": str(sample), "file_sha256": sample_sha256},
        "workers": workers,
        "cpu_count": os.cpu_count(),
        "cpus_usable": usable,
        "cpus_pinned": cpus,
        "loadavg_start": list(load_start),
        "loadavg_end": list(os.getloadavg()),
        "env": {name: os.environ.get(name) for name in RECORDED_ENV},
        "tokenizer": preparation.model_name_or_path,
        "tokenizer_sha256": tokenizer_sha256(tokenizer),
        "tokenizer_backend": preparation.tokenizer_backend,
        "max_length": preparation.max_length,
        "packing_strategy": preparation.packing_strategy,
        "halo_commit": find_tree_commit(Path.cwd()),
        "versions": {
            "python": platform.python_version(),
            "transformers": transformers.__version__,
            "datasets": datasets.__version__,
            "tokenizers": tokenizers.__version__,
            "pyarrow": pa.__version__,
        },
        "world_size": None,
        "gpu_name": None,
        "script": PREPARATION_SCRIPT,
        "config_sha256": file_sha256(Path(config)),
    }


def main(argv: Sequence[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["fetch"]:
        parser = argparse.ArgumentParser(prog="preparation.py fetch", description=fetch_sample.__doc__)
        parser.add_argument("out", type=Path)
        parser.add_argument("--rows", type=int, default=SAMPLE_ROWS)
        fetched = parser.parse_args(argv[1:])
        print(json.dumps(fetch_sample(fetched.out, fetched.rows), indent=1))
        return
    if len(argv) < 2:
        modes = ",".join(MODES)
        raise SystemExit(f"usage: preparation.py {{{modes}}} <config.yaml> [--key=value ...] | fetch <out.parquet>")
    if "REF_OUT" not in os.environ:
        raise SystemExit("preparation.py writes its result to $REF_OUT; set it to a JSON path")
    out = Path(os.environ["REF_OUT"])
    # A stale result must never be read as this run's.
    out.unlink(missing_ok=True)
    result = measure(argv[0], argv[1], argv[2:])
    out.write_text(json.dumps(result, indent=1))
    summary = {key: result[key] for key in (RATE_KEYS[argv[0]], "content_sha256", "workers")}
    print(f"[preparation] RESULT {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
