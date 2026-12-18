"""The reference kit's data-preparation measurement: the row digest (every id, row boundary and the row order, not the
storage width or batching), Halo's packed raw-text bake and tokenize stage digested alike at any worker count and
tokenizer backend that agrees, the refusals (no text column, no rows, a warm cache, a tampered sample) and the result
keys the driver reads."""

import ast
import itertools
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from datasets import Dataset, Features, Sequence, Value
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import GraniteConfig, PreTrainedTokenizerFast

from halo.data.preprocessed import prepare_dataset_tool
from scripts.benchmarks.reference import compare, judging, launching, preparation
from scripts.benchmarks.reference.rows import CLOCK_KEYS, PREPARATION_UNITS, RATE_KEYS, sample_path
from tests.cpu.benchmarks.reference_stand_ins import _apply_affinity

WORDS = ["alpha", "beta", "gamma", "delta", "kappa", "lambda", "sigma", "omega", "theta", "zeta", "rho", "tau"]
ROWS = 48
MAX_LENGTH = 32
EOS = "<eos>"


def _texts(rows: int = ROWS) -> list[str]:
    rng = random.Random(0)
    return [" ".join(rng.choice(WORDS) for _ in range(rng.randrange(2, 30))) for _ in range(rows)]


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    """A byte-level BPE tokenizer trained here, the kind both of Halo's tokenizer backends encode, and the model config
    the bake's packing check reads; no network."""
    path = tmp_path_factory.mktemp("tiny-model")
    backend = Tokenizer(models.BPE())
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=300, special_tokens=[EOS, "<pad>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
    )
    backend.train_from_iterator(_texts(), trainer)
    PreTrainedTokenizerFast(tokenizer_object=backend, eos_token=EOS, pad_token="<pad>").save_pretrained(path)
    GraniteConfig(
        vocab_size=backend.get_vocab_size(),
        hidden_size=8,
        intermediate_size=8,
        num_hidden_layers=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        eos_token_id=backend.token_to_id(EOS),
    ).save_pretrained(path)
    return path


def _sample(path, texts: list[str], column: str = "text"):
    pq.write_table(
        pa.table({"id": [f"doc-{i}" for i in range(len(texts))], column: pa.array(texts, pa.string())}), path
    )
    return path


def _config(tmp_path, model_dir, sample, name: str = "config.yaml", **knobs):
    values = {
        "input": str(sample),
        "output": str(tmp_path / "unset"),
        "model_name_or_path": str(model_dir),
        "mode": "text",
        "pack_sequences": True,
        "packing_strategy": "bfd",
        "max_length": MAX_LENGTH,
        "tokenizer_backend": "hf",
    } | knobs
    path = tmp_path / name
    path.write_text(yaml.safe_dump(values))
    return path


@pytest.fixture(autouse=True)
def _restore_cpu_affinity():
    """A measurement pins this process's CPUs; later tests get them all back."""
    held = os.sched_getaffinity(0)
    yield
    _apply_affinity(held)


class Runner:
    """Cold measurements in one directory: a new datasets cache and output per run, the worker count by env, and the
    CPUs a measurement pinned given back after it, as a fresh process would have them."""

    def __init__(self, tmp_path, monkeypatch):
        self.tmp_path, self.monkeypatch, self.count = tmp_path, monkeypatch, 0

    def measure(self, mode: str, config, workers: int = 1, *overrides: str) -> dict:
        self.count += 1
        self.monkeypatch.setenv("HF_DATASETS_CACHE", str(self.tmp_path / f"cache-{self.count}"))
        self.monkeypatch.setenv("HALO_DATASET_NUM_PROC", str(workers))
        output = f"--output={self.tmp_path / f'out-{self.count}'}"
        held = os.sched_getaffinity(0)
        try:
            return preparation.measure(mode, str(config), [output, *overrides])
        finally:
            _apply_affinity(held)


@pytest.fixture
def runner(tmp_path, monkeypatch):
    return Runner(tmp_path, monkeypatch)


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    return _sample(tmp_path_factory.mktemp("sample") / "sample.parquet", _texts())


def _ids(rows, dtype: str = "int64", **columns) -> Dataset:
    features = Features({"input_ids": Sequence(Value(dtype)), **{name: Sequence(Value(dtype)) for name in columns}})
    return Dataset.from_dict({"input_ids": rows, **columns}, features=features)


# ---------------- the row digest ----------------


def test_digest_changes_with_one_id_a_row_boundary_or_the_row_order():
    rows = [[1, 2, 3], [4, 5], [6]]
    base = preparation.digest_rows(_ids(rows), ["input_ids"])
    changed = preparation.digest_rows(_ids([[1, 2, 3], [4, 7], [6]]), ["input_ids"])
    swapped = preparation.digest_rows(_ids([[4, 5], [1, 2, 3], [6]]), ["input_ids"])
    moved = preparation.digest_rows(_ids([[1, 2], [3, 4, 5], [6]]), ["input_ids"])
    assert len({digest["content_sha256"] for digest in (base, changed, swapped, moved)}) == 4
    assert changed["batch_digests"] != base["batch_digests"]
    assert (base["rows"], base["tokens"]) == (3, 6)


def test_digest_names_the_block_a_change_starts_in():
    rows = [[index, index + 1] for index in range(3 * preparation.DIGEST_BLOCK_ROWS)]
    base = preparation.digest_rows(_ids(rows), ["input_ids"])["batch_digests"]["0"]
    rows[preparation.DIGEST_BLOCK_ROWS + 5][1] += 1
    changed = preparation.digest_rows(_ids(rows), ["input_ids"])["batch_digests"]["0"]
    assert len(base) == 3
    assert [a == b for a, b in zip(base, changed, strict=True)] == [True, False, True]


def test_digest_reads_values_not_storage_width_or_layout():
    rows = [[index % 7, 300 + index] for index in range(preparation.DIGEST_BLOCK_ROWS + 10)]
    lengths = [[2] for _ in rows]
    wide = preparation.digest_rows(_ids(rows, seq_lengths=lengths), ["input_ids", "seq_lengths"])
    narrow = preparation.digest_rows(_ids(rows, "int32", seq_lengths=lengths), ["input_ids", "seq_lengths"])
    # A filtered or selected dataset reads its rows through an indices mapping, not the table in place.
    padded = _ids([[9]] + rows, seq_lengths=[[1]] + lengths).filter(lambda row: row["input_ids"] != [9])
    assert wide == narrow
    assert preparation.digest_rows(padded, ["input_ids", "seq_lengths"]) == wide


def test_digest_refuses_a_missing_column_and_an_empty_output():
    with pytest.raises(ValueError, match="no column"):
        preparation.digest_rows(_ids([[1]]), ["input_ids", "seq_lengths"])
    with pytest.raises(ValueError, match="no row"):
        preparation.digest_rows(_ids([]), ["input_ids"])


def test_stage_seconds_split_the_bake_at_its_logged_operations():
    spans = [("tokenize", 12.0, 15.0), ("filter", 15.0, 15.5), ("pack", 15.5, 17.0)]
    assert preparation.resolve_stage_seconds(spans, 10.0, 18.0) == {
        "load": 2.0,
        "tokenize": 3.0,
        "filter": 0.5,
        "pack": 1.5,
        "write": 1.0,
    }
    assert preparation.resolve_stage_seconds([], 10.0, 18.0) == {}


# ---------------- Halo's bake and tokenize stage, measured ----------------


def test_data_processing_digest_is_stable_across_runs_and_worker_counts(runner, tmp_path, model_dir, sample):
    config = _config(tmp_path, model_dir, sample)
    first, second, wide = (runner.measure("data-processing", config, workers) for workers in (1, 1, 4))
    assert first["content_sha256"] == second["content_sha256"] == wide["content_sha256"]
    assert first["batch_digests"] == wide["batch_digests"]
    assert first["output_rows"] == wide["output_rows"] > 0
    assert first["digest_columns"] == ["input_ids", "seq_lengths"]
    assert (wide["workers"], len(wide["cpus_pinned"])) == (4, 4)
    assert first["input_rows"] == ROWS and first["input_rows_per_second"] > 0
    assert first["stage_seconds"].keys() >= {"load", "write"}


@pytest.mark.parametrize("mode", preparation.MODES)
def test_one_changed_word_changes_the_digest(runner, tmp_path, model_dir, sample, mode):
    texts = _texts()
    # Another word of the trained vocabulary: the row keeps its length and changes one id.
    first, *rest = texts[5].split()
    texts[5] = " ".join([WORDS[(WORDS.index(first) + 1) % len(WORDS)], *rest])
    edited = _sample(tmp_path / "edited.parquet", texts)
    base = runner.measure(mode, _config(tmp_path, model_dir, sample))
    changed = runner.measure(mode, _config(tmp_path, model_dir, edited, "edited.yaml"))
    assert base["content_sha256"] != changed["content_sha256"]


def test_data_processing_digest_changes_with_the_packing_length(runner, tmp_path, model_dir, sample):
    config = _config(tmp_path, model_dir, sample)
    base = runner.measure("data-processing", config)
    shorter = runner.measure("data-processing", config, 1, f"--max_length={MAX_LENGTH // 2}")
    assert base["content_sha256"] != shorter["content_sha256"]


def test_tokenization_digest_is_the_same_for_every_backend_and_batching_that_agree(
    runner, tmp_path, model_dir, sample
):
    config = _config(tmp_path, model_dir, sample)
    hf = runner.measure("tokenization", config, 1)
    batched = runner.measure("tokenization", config, 4)
    gigatoken = runner.measure("tokenization", config, 1, "--tokenizer_backend=gigatoken")
    # The tokenizer's own batch encoder, every document closed with EOS as the text bake closes it.
    backend = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    encoded = backend.encode_batch(_texts(), add_special_tokens=False)
    direct = preparation.digest_rows(
        _ids([e.ids + [backend.token_to_id(EOS)] for e in encoded], "int32"), ["input_ids"]
    )
    assert hf["content_sha256"] == batched["content_sha256"] == gigatoken["content_sha256"]
    assert hf["content_sha256"] == direct["content_sha256"]
    assert hf["total_tokens"] == direct["tokens"] and hf["tokens_per_second"] > 0
    assert gigatoken["tokenizer_backend"] == "gigatoken"


SLOW_S = 0.5


def _slow(function, calls: list[str], name: str, first_only: bool = False):
    """``function`` that takes :data:`SLOW_S` longer, on its first call only when ``first_only``, as a tree that does
    work in a load, or remembers a load, would; ``calls`` gets ``name`` per call."""

    def slow(*args, **kwargs):
        if not first_only or name not in calls:
            time.sleep(SLOW_S)
        calls.append(name)
        return function(*args, **kwargs)

    return slow


def test_the_tokenization_clock_covers_the_trees_tokenizer_and_sample_loads(
    runner, tmp_path, model_dir, sample, monkeypatch
):
    """Work a tree moves from the tokenize stage into its tokenizer or sample load, or a tokenizer it remembers from a
    load before the clock, stays inside the clock."""
    calls = []
    loader = _slow(prepare_dataset_tool.load_tokenizer, calls, "tokenizer", first_only=True)
    monkeypatch.setattr(preparation, "load_tokenizer", loader)
    monkeypatch.setattr(preparation, "load_input_dataset", _slow(preparation.load_input_dataset, calls, "sample"))
    result = runner.measure("tokenization", _config(tmp_path, model_dir, sample))
    assert result["tokenize_s"] >= result["load_s"] >= 2 * SLOW_S
    assert result["tokens_per_second"] == pytest.approx(result["total_tokens"] / result["tokenize_s"], rel=0.01)
    assert calls == ["tokenizer", "sample", "tokenizer"], "the record's tokenizer is loaded after the clock"


def test_the_data_processing_clock_waits_for_the_artifact_to_be_read_back(
    runner, tmp_path, model_dir, sample, monkeypatch
):
    """A bake that returns before its output is complete, with the tree's reader waiting for it, and a tokenizer the
    tree remembers from a load before the clock, both stay inside the clock."""
    calls = []
    loader = _slow(prepare_dataset_tool.load_tokenizer, calls, "tokenizer", first_only=True)
    monkeypatch.setattr(prepare_dataset_tool, "load_tokenizer", loader)
    monkeypatch.setattr(preparation, "load_tokenizer", loader)
    reader = _slow(preparation.load_preprocessed_metadata, calls, "reader")
    monkeypatch.setattr(preparation, "load_preprocessed_metadata", reader)
    result = runner.measure("data-processing", _config(tmp_path, model_dir, sample))
    assert result["total_s"] >= 2 * SLOW_S
    assert result["input_rows_per_second"] == pytest.approx(ROWS / result["total_s"], rel=0.01)
    assert calls[:2] == ["tokenizer", "reader"]


def test_work_held_to_its_pinned_cpus_passes_and_work_past_them_fails_loud():
    preparation.verify_cpu_seconds(preparation.PINNED_CPU_LIMIT * 8 * 30.0, 30.0, 8)
    with pytest.raises(SystemExit, match="widened its CPU affinity past the pin"):
        preparation.verify_cpu_seconds(
            preparation.PINNED_CPU_LIMIT * 8 * 30.0 + preparation.CPU_SECONDS_SLACK + 0.1, 30.0, 8
        )


# Four workers that leave the pinned CPU for every CPU the test may use, each using one CPU second.
WIDENING_WORKERS = """
import os, time
os.sched_setaffinity(0, {cpus})
children = []
for _ in range(4):
    if (pid := os.fork()) == 0:
        while time.process_time() < 1.0:
            pass
        os._exit(0)
    children.append(pid)
for pid in children:
    os.waitpid(pid, 0)
"""


def test_a_stage_whose_workers_widen_their_affinity_past_the_pin_fails_the_launch(
    runner, tmp_path, model_dir, sample, monkeypatch
):
    """Workers that leave the pinned CPU use more CPU seconds than one CPU gives in the clocked time, which the launch
    refuses, naming the cause. The test's clock reads 1 s over the stage, so the four CPU seconds the workers use
    decide, not how a busy host schedules them."""
    usable, tokenize = sorted(os.sched_getaffinity(0)), preparation.tokenize_dataset

    def widening(*args, **kwargs):
        subprocess.run([sys.executable, "-c", WIDENING_WORKERS.format(cpus=usable)], check=True)
        return tokenize(*args, **kwargs)

    ticks = itertools.count()
    clock = SimpleNamespace(perf_counter=lambda: next(ticks) / 2, time=time.time)
    monkeypatch.setattr(preparation, "time", clock)
    monkeypatch.setattr(preparation, "tokenize_dataset", widening)
    with pytest.raises(SystemExit, match=r"in 1\.0 s, more than the 2\.0 its 1 pinned CPUs give: a worker widened"):
        runner.measure("tokenization", _config(tmp_path, model_dir, sample))


# A worker that uses 0.6 CPU seconds in a child it reaps and 0.6 itself, says so, and stays alive.
KEPT_WORKER = """
import os, time
def burn():
    began = time.process_time()
    while time.process_time() - began < 0.6:
        pass
if (pid := os.fork()) == 0:
    burn()
    os._exit(0)
os.waitpid(pid, 0)
burn()
print("done", flush=True)
time.sleep(600)
"""


def test_the_cpu_seconds_count_a_worker_the_measured_work_has_not_joined():
    """A pool kept until the interpreter exits is never reaped inside the clock, and its workers' CPU seconds count
    all the same, with what each reaped of its own children."""
    began = preparation.read_cpu_seconds()
    worker = subprocess.Popen([sys.executable, "-c", KEPT_WORKER], stdout=subprocess.PIPE, text=True)
    try:
        assert worker.stdout.readline() == "done\n"
        assert preparation.read_cpu_seconds() - began >= 1.1
    finally:
        worker.kill()
        worker.wait()


# A child that uses 0.6 CPU seconds and exits.
SPENT_CHILD = """
import time
while time.process_time() < 0.6:
    pass
"""


@pytest.mark.parametrize("reaped", ["before", "after"])
def test_a_child_reaped_while_the_cpu_seconds_are_read_counts_once(monkeypatch, reaped):
    """A pool's thread may reap a worker while the CPU seconds are read, before the read of the live processes reaches
    it or after: either way its CPU seconds count once, not nowhere and not twice."""
    began = preparation.read_cpu_seconds()
    child = subprocess.Popen([sys.executable, "-c", SPENT_CHILD])
    while Path(f"/proc/{child.pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z":  # exited, not reaped
        time.sleep(0.01)
    scan = preparation._descendant_cpu_seconds

    def reaping_scan() -> float:
        if child.returncode is not None:
            return scan()
        if reaped == "before":
            child.wait()
            return scan()
        live = scan()
        child.wait()
        return live

    monkeypatch.setattr(preparation, "_descendant_cpu_seconds", reaping_scan)
    assert 0.55 <= preparation.read_cpu_seconds() - began < 0.9


def test_the_cgroup_reading_counts_the_cgroups_cpu_time_across_the_clock_only_while_it_holds_this_run_alone(
    tmp_path, monkeypatch
):
    """A process that left the measured tree uses CPU time the process-tree count misses and its cgroup counts.
    Another job's process in the cgroup would count too, so then the cgroup is not read."""
    cgroup = tmp_path / "cgroup"
    cgroup.mkdir()
    (cgroup / "cpu.stat").write_text("usage_usec 1000000\n")
    outside: list[list[int]] = [[], []]
    monkeypatch.setattr(preparation, "find_unified_cgroup", lambda: cgroup)
    monkeypatch.setattr(preparation, "resolve_cgroup_processes_outside", lambda found, pid: outside.pop(0))
    meter = preparation.CpuMeter()
    meter.start()
    (cgroup / "cpu.stat").write_text("usage_usec 41500000\n")
    reading = meter.stop()
    assert (reading["cgroup_cpu_seconds"], reading["cgroup_outside_run"]) == (40.5, [])
    assert reading["cpu_seconds"] >= 0
    outside[:] = [[], [4242]]
    meter = preparation.CpuMeter()
    meter.start()
    assert meter.stop() | {"cpu_seconds": None} == {
        "cpu_seconds": None,
        "cgroup_cpu_seconds": None,
        "cgroup_outside_run": [4242],
    }
    monkeypatch.setattr(preparation, "find_unified_cgroup", lambda: None)
    meter = preparation.CpuMeter()
    meter.start()
    assert (stopped := meter.stop())["cgroup_cpu_seconds"] is None and stopped["cgroup_outside_run"] is None


def test_a_launch_whose_cgroup_used_more_cpu_seconds_than_its_pinned_cpus_give_fails(
    runner, tmp_path, model_dir, sample, monkeypatch
):
    """A worker that left the measured process tree escapes the process-tree count; its cgroup's count holds it to the
    same limit."""
    cgroup = tmp_path / "cgroup"
    cgroup.mkdir()
    readings = iter([0.0, 10_000.0])
    monkeypatch.setattr(preparation, "find_unified_cgroup", lambda: cgroup)
    monkeypatch.setattr(preparation, "resolve_cgroup_processes_outside", lambda found, pid: [])
    monkeypatch.setattr(preparation, "read_cgroup_cpu_seconds", lambda found: next(readings))
    with pytest.raises(
        SystemExit, match=r"the processes of the launch's cgroup, one that left the measured process tree"
    ):
        runner.measure("tokenization", _config(tmp_path, model_dir, sample))
    readings = iter([0.0, 0.5])
    result = runner.measure("tokenization", _config(tmp_path, model_dir, sample, name="again.yaml"))
    assert (result["cgroup_cpu_seconds"], result["cgroup_outside_run"]) == (0.5, [])


@pytest.mark.parametrize("mode", preparation.MODES)
def test_a_sample_without_its_text_column_fails_loud(runner, tmp_path, model_dir, mode):
    sample = _sample(tmp_path / "body.parquet", _texts(), column="body")
    with pytest.raises(ValueError, match="text_field='text'"):
        runner.measure(mode, _config(tmp_path, model_dir, sample))


@pytest.mark.parametrize("mode", preparation.MODES)
@pytest.mark.parametrize("texts", [[], ["", ""]], ids=["no-rows", "empty-texts"])
def test_a_sample_with_no_text_fails_loud(runner, tmp_path, model_dir, mode, texts):
    sample = _sample(tmp_path / "empty.parquet", texts)
    with pytest.raises(ValueError, match="no row|dropped"):
        runner.measure(mode, _config(tmp_path, model_dir, sample))


def test_a_warm_cache_and_an_unpinned_or_unpacked_config_are_refused(runner, tmp_path, model_dir, sample, monkeypatch):
    warm = tmp_path / "warm"
    warm.mkdir()
    (warm / "cache-0.arrow").write_text("")
    monkeypatch.setenv("HF_DATASETS_CACHE", str(warm))
    with pytest.raises(SystemExit, match="not empty"):
        preparation.measure("data-processing", str(_config(tmp_path, model_dir, sample)), [])
    with pytest.raises(ValueError, match="HALO_DATASET_NUM_PROC"):
        runner.measure("data-processing", _config(tmp_path, model_dir, sample, "procs.yaml", num_proc=2))
    with pytest.raises(ValueError, match="pack_sequences"):
        runner.measure("data-processing", _config(tmp_path, model_dir, sample, "flat.yaml", pack_sequences=False))


def test_a_reused_sample_is_verified_against_its_record(tmp_path):
    sample = _sample(tmp_path / "sample.parquet", _texts())
    record = {
        "repo": preparation.SAMPLE_REPO,
        "revision": preparation.SAMPLE_REVISION,
        "file": preparation.SAMPLE_FILE,
        "rows": ROWS,
        "file_sha256": preparation.file_sha256(sample),
    }
    sidecar = tmp_path / "sample.parquet.sha256"
    sidecar.write_text(json.dumps(record))
    assert preparation.fetch_sample(sample, ROWS) == record
    with pytest.raises(ValueError, match="not the pinned sample"):
        preparation.fetch_sample(sample, ROWS + 1)
    _sample(sample, _texts()[:-1])
    with pytest.raises(ValueError, match="not the pinned sample"):
        preparation.fetch_sample(sample, ROWS)
    sidecar.unlink()
    with pytest.raises(FileExistsError):
        preparation.fetch_sample(sample, ROWS)


def test_a_fetch_stages_the_sample_under_its_own_process_name(tmp_path, monkeypatch):
    source = _sample(tmp_path / "hub.parquet", _texts())

    class _Hub:
        def open(self, path, mode):
            return source.open(mode)

    staged = []
    write_table = pq.write_table

    def record_write(table, path):
        staged.append(path)
        write_table(table, path)

    monkeypatch.setattr(preparation, "HfFileSystem", _Hub)
    monkeypatch.setattr(preparation.pq, "write_table", record_write)
    out = tmp_path / "root" / "sample.parquet"
    other = out.with_name(f"{out.name}.partial")
    other.parent.mkdir()
    other.write_text("another build's file")
    record = preparation.fetch_sample(out, ROWS)
    assert [path.name for path in staged] == [f"{out.name}.{os.getpid()}.partial"]
    assert record["rows"] == ROWS and out.is_file() and not staged[0].exists()
    assert other.read_text() == "another build's file", "a build never writes through a name another build may hold"


# ---------------- the result the driver judges ----------------


@pytest.mark.parametrize(("mode", "rate"), preparation.RATE_KEYS.items())
def test_the_result_file_holds_every_key_the_driver_reads(tmp_path, monkeypatch, model_dir, sample, mode, rate):
    config = _config(tmp_path, model_dir, sample)
    results = []
    for repeat in range(2):
        out = tmp_path / f"result-{repeat}.json"
        monkeypatch.setenv("REF_OUT", str(out))
        monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / f"cache-{repeat}"))
        monkeypatch.setenv("HALO_DATASET_NUM_PROC", "1")
        preparation.main([mode, str(config), f"--output={tmp_path / f'out-{repeat}'}"])
        results.append(json.loads(out.read_text()))
    first, second = results
    stale = tmp_path / "result-failed.json"
    stale.write_text('{"stale": true}')
    monkeypatch.setenv("REF_OUT", str(stale))
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache-failed"))
    with pytest.raises(ValueError, match="pack_sequences"):
        preparation.main([mode, str(_config(tmp_path, model_dir, sample, "flat.yaml", pack_sequences=False))])
    assert not stale.exists()
    assert first.keys() >= {rate, "batch_digests", "world_size", "gpu_name", "halo_commit", "script", "config_sha256"}
    assert first["cpu_seconds"] > 0 and first[preparation.CLOCK_KEYS[mode]] > 0
    assert first["mode"] == mode and first[rate] > 0 and first["world_size"] is None and first["gpu_name"] is None
    assert judging.compare_digests(first["batch_digests"], second["batch_digests"]) == []
    tampered = {"0": [*first["batch_digests"]["0"][:-1], "0" * preparation.DIGEST_HEX_CHARS]}
    assert judging.compare_digests(first["batch_digests"], tampered) != []


def test_the_driver_judges_each_preparation_mode_by_the_keys_preparation_py_names():
    assert set(PREPARATION_UNITS) == set(preparation.MODES)
    units = PREPARATION_UNITS.items()
    assert {mode: RATE_KEYS[unit] for mode, unit in units} == preparation.RATE_KEYS
    assert {mode: CLOCK_KEYS[unit] for mode, unit in units} == preparation.CLOCK_KEYS


def test_measure_launches_the_real_preparation_py_on_a_preparation_row(
    tmp_path, monkeypatch, capsys, runner, model_dir, sample
):
    """``compare.py measure`` of a preparation row runs this tree's preparation.py on the fetched sample with the row's
    worker count and a cold cache, and prints the digest of the same rows an in-process measurement gives."""
    root = tmp_path / "root"
    dataset = {
        "id": preparation.SAMPLE_REPO,
        "revision": preparation.SAMPLE_REVISION,
        "file": preparation.SAMPLE_FILE,
        "rows": ROWS,
    }
    dataset["text_sha256"] = preparation.text_sha256(_texts())
    config = tmp_path / "row.yaml"
    config.write_text(
        "input: ${REF_DATA}\noutput: ${REF_OUTPUT_DIR}/prepared\nmodel_name_or_path: ${REF_MODEL_DIR}\nmode: text\n"
        f"pack_sequences: true\npacking_strategy: bfd\nmax_length: {MAX_LENGTH}\ntokenizer_backend: hf\n"
    )
    row = {
        "id": "tiny-data-processing",
        "category": "data-processing",
        "method": "data-processing",
        "recipe": str(config),
        "script": preparation.PREPARATION_SCRIPT,
        "config": str(config),
        "launcher": "preparation",
        "nproc": 0,
        "dp": 0,
        "unit": "rows",
        "env": {"HALO_DATASET_NUM_PROC": "1"},
        "model": {"id": "tiny/bpe", "revision": "0" * 40},
        "dataset": dataset,
        "points": [],
        "steps": 0,
        "max_batch_probe": 0,
        "checks": ["batch_digests"],
        "fits": "",
        "status": "ready",
        "notes": "",
    }
    rows_file = tmp_path / "rows.yaml"
    rows_file.write_text(yaml.safe_dump({"rows": [row]}))
    fetched = sample_path(root, row)
    fetched.parent.mkdir(parents=True)
    fetched.write_bytes(sample.read_bytes())
    record = {
        "repo": preparation.SAMPLE_REPO,
        **{key: dataset[key] for key in ("revision", "file", "rows", "text_sha256")},
    }
    fetched.with_name(f"{fetched.name}.sha256").write_text(
        json.dumps(record | {"file_sha256": preparation.file_sha256(fetched)})
    )
    monkeypatch.setattr(compare, "ROWS_FILE", rows_file)
    monkeypatch.setattr(launching, "snapshot_download", lambda repo_id, revision, allow_patterns: str(model_dir))
    run_dir = tmp_path / "launch"
    try:
        assert compare.main(["measure", row["id"], "--root", str(root), "--out", str(run_dir)]) == 0
    finally:
        # The launch's TMPDIR is under the system temp directory, outside tmp_path.
        shutil.rmtree(launching.resolve_launch_temp_dir(run_dir), ignore_errors=True)
    line = capsys.readouterr().out.splitlines()[-1]
    result = json.loads(line.removeprefix(compare.RESULT_PREFIX))
    direct = runner.measure("data-processing", _config(tmp_path, model_dir, sample))
    assert line.startswith(compare.RESULT_PREFIX) and result["batch_digests_sha256"] == judging.digest_sha256(
        direct["batch_digests"]
    )
    assert (result["unit"], result["workers"], result["cpus_pinned"]) == ("rows/s", 1, direct["cpus_pinned"])
    assert result["rate"] > 0 and result["tokenizer_sha256"] == direct["tokenizer_sha256"]
    assert (
        result["sample_sha256"] == preparation.file_sha256(sample)
        and result["digest_columns"] == direct["digest_columns"]
    )


def test_preparation_makes_itself_the_subreaper_before_any_code_of_the_measured_tree_runs():
    """Halo's imports are the first code of the tree a launch runs; a process it double-forks before the call would
    leave the measuring process's tree."""
    with open(preparation.__file__) as source:
        body = ast.parse(source.read()).body
    first_halo = next(
        index
        for index, node in enumerate(body)
        if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "halo"
    )
    calls = [index for index, node in enumerate(body) if "ensure_child_subreaper()" in ast.unparse(node)]
    assert calls and calls[0] < first_halo


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
