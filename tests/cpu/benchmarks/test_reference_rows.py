"""The reference kit's row table: points parsed, selected and labelled, every problem of a row named, the file's
defaults, the measured window read from recording.py, the scratch-root rule, the rules of a preparation, a rollout
and an RL row, and the checks the shipped rows of each training method list."""

import hashlib
from pathlib import Path

import pytest
import torch
import yaml

from halo.trainers.embedding.trainer import EmbeddingTrainer
from scripts.benchmarks.reference import data, launching, provenance
from scripts.benchmarks.reference.rows import (
    CHECKS,
    MEASURED_FROM_STEP,
    RATE_KEYS,
    RECORDING_SCRIPT,
    UNITS,
    WHOLE_SAMPLE,
    Point,
    data_dir,
    load_rows,
    parse_point,
    resolve_root,
    select_points,
    validate_rows,
)
from tests.cpu.benchmarks.reference_stand_ins import (
    DATASET,
    _preparation_row,
    _preparation_tree,
    _rl_row,
    _row,
    _tree,
)

LOG_PROBABILITIES = ["logps/chosen", "logps/rejected"]
# The checks and signals of every row of a training method: a loss that scatters between identical launches is left
# unjudged, and offline GRPO's per-step loss sits near zero and changes sign. The reward, classification and embedding
# rows hold their first loss, which two identical launches repeated bit for bit.
METHOD_CHECKS = {
    "sft": (list(CHECKS), None),
    "self-distill": (list(CHECKS), None),
    "grpo-offline": (["batch_digests", "step1_loss", "loss_mean"], None),
    "dpo": (["batch_digests", "signals"], LOG_PROBABILITIES),
    "smpo": (["batch_digests", "signals"], LOG_PROBABILITIES),
    "kto": (["batch_digests", "signals"], LOG_PROBABILITIES),
    "embedding": (["batch_digests", "step1_loss", "signals"], ["embed/mrr", "embed/std"]),
    "reward": (["batch_digests", "step1_loss"], None),
    "classification": (["batch_digests", "step1_loss"], None),
}
# A row launched once on its GPUs has no identical pair to show that its first loss repeats, so it leaves step1_loss
# out.
ROW_CHECKS = {"gemma4-26b-a4b-reward-ep8": (["batch_digests"], None)}


def test_points_parse_select_and_label():
    assert parse_point({"seq": 4096, "batch": "max"}) == Point(4096, "max")
    for bad in ({"seq": 4096}, {"seq": 0, "batch": 1}, {"seq": 4096, "batch": 0}, {"seq": 4096, "batch": "big"}):
        with pytest.raises(ValueError):
            parse_point(bad)
    points = [Point(1024, 1), Point(4096, "max")]
    row = _row(points=[{"seq": 1024, "batch": 1}, {"seq": 4096, "batch": "max"}])
    assert select_points(row, "all") == points
    assert select_points(row, "4096xmax") == [Point(4096, "max")]
    assert select_points(row, "4096x8,1024x1,4096x8") == [Point(4096, 8), Point(1024, 1)]
    for unknown in ("2048x1", "4096x0", "4096xbig", "1024x2"):
        with pytest.raises(ValueError, match="no point"):
            select_points(row, unknown)
    assert select_points(row, "4096x32") == [Point(4096, 32)]
    with pytest.raises(ValueError, match="holds the rows of batch 32 at most"):
        select_points(row, "4096x33")
    assert Point(131072, 2).label == "seq 128k, batch 2"


def test_validate_rows_names_every_problem(tmp_path):
    root = _tree(
        tmp_path,
        {
            "r.yaml": "dataset: ${REF_DATA}\nmodel_name_or_path: Qwen/Qwen3-4B\nmodel_revision: abc\n",
            "local.yaml": "model_name_or_path: ${REF_MISTRAL4_BF16}\n",
            "bad.yaml": "model_name_or_path: Qwen/Qwen3-4B\ndataset: ${REF_DATASET}\n",
            "other.yaml": "model_name_or_path: Qwen/Qwen3-8B\n",
            "pinned.yaml": "model_name_or_path: Qwen/Qwen3-4B\nmodel_revision: zzz\n",
        },
    )
    assert set(validate_rows([_row(), _row(id="local", config="configs/local.yaml")], root)) == {"r", "local"}
    cases = {
        "uses placeholders ['REF_DATASET'] that a launch of a sft row lacks": _row(config="configs/bad.yaml"),
        "config configs/none.yaml does not exist": _row(config="configs/none.yaml"),
        "config loads 'Qwen/Qwen3-8B'": _row(config="configs/other.yaml"),
        "config pins model_revision 'zzz'": _row(config="configs/pinned.yaml"),
        "launcher 'srun'": _row(launcher="srun"),
        "a compose row and a row measured in seconds carry status: manual": _row(launcher="compose"),
        "carry status: manual": _row(unit="seconds"),
        "unit 'bytes'": _row(unit="bytes"),
        "dp 2 does not divide nproc 1": _row(dp=2),
        "max_batch_tokens 2048": _row(points=[{"seq": 4096, "batch": "max"}], max_batch_tokens=2048),
        "status 'done'": _row(status="done"),
        "unknown field repeats": _row(repeats=3),
        "env sets ['REF_SEQ']": _row(env={"REF_SEQ": "1"}),
        "env sets ['HF_DATASETS_CACHE']": _row(env={"HF_DATASETS_CACHE": "/c"}),
        "env {'A': 1}": _row(env={"A": 1}),
        "max_batch_probe 0": _row(max_batch_probe=0),
        "min_batch 0": _row(min_batch=0),
        f"steps {MEASURED_FROM_STEP} leaves no measured window": _row(steps=MEASURED_FROM_STEP),
        "checks ['speed']": _row(checks=["speed"]),
        "model is not": _row(model="Qwen/Qwen3-4B"),
        "a point's batch": _row(points=[{"seq": 1024, "batch": -1}]),
        "lacks fits": {key: value for key, value in _row().items() if key != "fits"},
        "category 'sft-step-time' is not one of": _row(category="sft-step-time"),
        "status 'needs-revision' is not one of": _row(status="needs-revision"),
        "launcher 'prep' is not one of": _row(launcher="prep"),
        "checks ['loss_band'] lack batch_digests": _row(checks=["loss_band"]),
        "checks ['workload'] are not among": _row(checks=["batch_digests", "workload"]),
        "dataset file '' is not a path": _row(dataset=DATASET | {"file": ""}),
        "dataset sha256 'abc' is not a sha256": _row(dataset=DATASET | {"sha256": "abc"}),
        "lists the signals check exactly when it names its signals": _row(checks=["batch_digests", "signals"]),
        "the signals check exactly": _row(signals=["logps/chosen"]),
        "signals '' is not a list": _row(signals="", checks=["batch_digests", "signals"]),
    }
    for message, row in cases.items():
        with pytest.raises(ValueError, match=message.replace("[", r"\[").replace("(", r"\(")):
            validate_rows([row], root)
    with pytest.raises(ValueError, match="used twice"):
        validate_rows([_row(), _row()], root)
    assert validate_rows([_row(steps=MEASURED_FROM_STEP + 1)], root)
    assert validate_rows([_row(signals=["logps/chosen"], checks=["batch_digests", "signals"])], root)
    manual = _row(launcher="torchrun", nproc=8, dp=8, unit="seconds", status="manual", steps=1)
    assert validate_rows([manual, _row(id="one-file", dataset=DATASET | {"file": "data/train.jsonl"})], root)
    assert set(RATE_KEYS) == set(UNITS) - {"seconds"}


def test_a_loss_band_floor_names_points_of_the_row_with_a_fixed_batch_on_a_row_that_lists_loss_band(tmp_path):
    root = _tree(tmp_path, {"r.yaml": "model_name_or_path: Qwen/Qwen3-4B\n"})
    points = [{"seq": 1024, "batch": 1}, {"seq": 1024, "batch": "max"}, {"seq": 4096, "batch": 1}]
    banded = {"points": points, "checks": ["batch_digests", "loss_band"]}
    rows = validate_rows([_row(**banded, loss_band_floor={"1024x1": 0.245, "4096x1": 0.05})], root)
    assert rows["r"]["loss_band_floor"] == {"1024x1": 0.245, "4096x1": 0.05}
    cases = {
        "loss_band_floor names '2048x1', not one of the row's points with a fixed batch ['1024x1', '4096x1']": _row(
            **banded, loss_band_floor={"2048x1": 0.1}
        ),
        "loss_band_floor names '1024xmax'": _row(**banded, loss_band_floor={"1024xmax": 0.1}),
        "loss_band_floor at 1024x1 is 0, not a fraction": _row(**banded, loss_band_floor={"1024x1": 0}),
        "loss_band_floor at 1024x1 is 1.5": _row(**banded, loss_band_floor={"1024x1": 1.5}),
        "loss_band_floor at 1024x1 is True": _row(**banded, loss_band_floor={"1024x1": True}),
        "loss_band_floor at 1024x1 is '0.1'": _row(**banded, loss_band_floor={"1024x1": "0.1"}),
        "loss_band_floor [0.1] is not a mapping": _row(**banded, loss_band_floor=[0.1]),
        "loss_band_floor {} is not a mapping": _row(**banded, loss_band_floor={}),
        "loss_band_floor None is not a mapping": _row(**banded, loss_band_floor=None),
        "on a row that does not list loss_band": _row(points=points, loss_band_floor={"1024x1": 0.1}),
    }
    for message, row in cases.items():
        with pytest.raises(ValueError, match=message.replace("[", r"\[").replace("(", r"\(")):
            validate_rows([row], root)


def test_the_measured_window_is_read_from_recording_py():
    assert f"\nMEASURED_FROM_STEP = {MEASURED_FROM_STEP}\n" in RECORDING_SCRIPT.read_text()


def test_rows_take_the_file_defaults_and_refuse_an_unknown_default(tmp_path):
    root = _tree(tmp_path, {"r.yaml": "model_name_or_path: Qwen/Qwen3-4B\nmax_length: ${REF_SEQ}\n"})
    row = {key: value for key, value in _row().items() if key not in ("steps", "checks")}
    rows_file = root / "rows.yaml"
    checks = ["batch_digests", "loss_band"]
    rows_file.write_text(yaml.safe_dump({"defaults": {"steps": 25, "checks": checks}, "rows": [row]}))
    assert load_rows(rows_file, root)["r"]["checks"] == checks
    rows_file.write_text(yaml.safe_dump({"defaults": {"steps": 25, "checks": [], "repeats": 3}, "rows": [row]}))
    with pytest.raises(ValueError, match="unknown fields"):
        load_rows(rows_file, root)


def test_the_scratch_root_is_the_flag_then_ref_root_then_halo_data_root_then_the_home_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("REF_ROOT", "/r")
    monkeypatch.setenv("HALO_DATA_ROOT", "/h")
    assert resolve_root("/flag") == (Path("/flag"), "--root")
    assert resolve_root("relative") == (tmp_path / "relative", "--root")
    assert resolve_root(None) == (Path("/r"), "REF_ROOT")
    monkeypatch.setenv("REF_ROOT", "")
    assert resolve_root(None) == (Path("/h/reference"), "HALO_DATA_ROOT")
    default = (tmp_path / "home" / ".cache" / "halo-reference", "the default")
    monkeypatch.setenv("HALO_DATA_ROOT", "")
    assert resolve_root(None) == default
    monkeypatch.delenv("REF_ROOT")
    monkeypatch.delenv("HALO_DATA_ROOT")
    assert resolve_root(None) == default
    built = []
    monkeypatch.setattr(data, "build_row", lambda row, root, lengths: built.append((row["id"], root)))
    monkeypatch.setenv("HALO_DATA_ROOT", str(tmp_path / "scratch"))
    with pytest.raises(SystemExit, match="from HALO_DATA_ROOT"):
        data.main(["qwen3-4b-sft-1gpu"])
    (tmp_path / "scratch" / "reference").mkdir(parents=True)
    assert data.main(["qwen3-4b-sft-1gpu"]) == 0
    assert built == [("qwen3-4b-sft-1gpu", tmp_path / "scratch" / "reference")]


def test_a_preparation_row_trains_nothing_reports_its_modes_unit_and_pins_its_workers(tmp_path):
    root = _preparation_tree(tmp_path)
    tokenization = _preparation_row(id="t", category="tokenization", method="tokenization", unit="text-tokens")
    assert set(validate_rows([_preparation_row(), tokenization], root)) == {"p", "t"}
    cases = {
        "nproc 1 is not 0": _preparation_row(nproc=1),
        "steps 25 is not 0": _preparation_row(steps=25),
        "max_batch_probe 6 is not 0": _preparation_row(max_batch_probe=6),
        "a tokenization row reports unit text-tokens, not 'rows'": _preparation_row(method="tokenization"),
        "method 'sft' is not a preparation.py mode": _preparation_row(method="sft"),
        "a preparation row has no points": _preparation_row(points=[{"seq": 4096, "batch": 1}]),
        "are not [batch_digests]": _preparation_row(checks=["batch_digests", "step1_loss"]),
        "env pins no positive HALO_DATASET_NUM_PROC": _preparation_row(env={"HALO_DATASET_NUM_PROC": "0"}),
        "dataset is not the text sample": _preparation_row(dataset={"id": "x", "revision": "y"}),
        "uses placeholders ['REF_SEQ'] that a launch of a data-processing row lacks": _preparation_row(
            config="configs/seq.yaml"
        ),
        "uses placeholders ['REF_MODEL_DIR'] that a launch of a sft row lacks": _row(config="configs/model_dir.yaml"),
        "category 'tokenization' is not its method 'data-processing'": _preparation_row(category="tokenization"),
    }
    for message, row in cases.items():
        with pytest.raises(ValueError, match=message.replace("[", r"\[").replace("(", r"\(")):
            validate_rows([row], root)
    assert RATE_KEYS["rows"] == "input_rows_per_second" and RATE_KEYS["text-tokens"] == "tokens_per_second"
    assert select_points(_preparation_row(), "all") == [WHOLE_SAMPLE]
    with pytest.raises(ValueError, match="no points to select"):
        select_points(_preparation_row(), "4096x1")


ROLLOUT_SHA256 = "e" * 64


def test_a_rollout_row_pins_its_set_reads_it_as_its_data_and_gets_no_canonical_rows(tmp_path):
    root = _tree(
        tmp_path,
        {
            "g.yaml": "model_name_or_path: Qwen/Qwen3-4B\ndataset: ${REF_DATA}\n",
            "canon.yaml": "model_name_or_path: Qwen/Qwen3-4B\ndataset: ${REF_DATA}\ncanonical: ${REF_CANON}\n",
        },
    )
    dataset = {"id": "openbmb/UltraFeedback", "revision": "40b4", "file": "ultrachat.jsonl", "sha256": ROLLOUT_SHA256}
    rollout = _row(
        id="g", category="rl", method="grpo-offline", config="configs/g.yaml", unit="samples", dataset=dataset
    )
    assert set(validate_rows([rollout], root)) == {"g"}
    cases = {
        "dataset pins no sha256": rollout | {"dataset": {key: dataset[key] for key in ("id", "revision", "file")}},
        "uses placeholders ['REF_CANON'] that a launch of a grpo-offline row lacks": rollout
        | {"config": "configs/canon.yaml"},
    }
    for message, row in cases.items():
        with pytest.raises(ValueError, match=message.replace("[", r"\[")):
            validate_rows([row], root)
    assert validate_rows([_row(config="configs/canon.yaml")], root), "an SFT row's launch fills REF_CANON"
    data = data_dir(tmp_path / "ref", "g", 6144)
    values = launching.launch_env(tmp_path / "ref", rollout, Point(6144, 1), 25, tmp_path / "run")
    assert values["REF_DATA"] == str(data / "canonical.jsonl") and "REF_CANON" not in values
    sft = launching.launch_env(tmp_path / "ref", _row(id="g"), Point(6144, 1), 25, tmp_path / "run")
    assert (sft["REF_DATA"], sft["REF_CANON"]) == (str(data / "halo"), str(data / "canonical.jsonl"))
    canonical = data / "canonical.jsonl"
    canonical.parent.mkdir(parents=True)
    canonical.write_text('{"prompt": "p"}\n')
    sha = hashlib.sha256(canonical.read_bytes()).hexdigest()
    canonical.with_suffix(".jsonl.sha256").write_text(f"{sha}  canonical.jsonl\n")
    pinned = rollout | {"dataset": dataset | {"sha256": sha}}
    assert provenance.require_data(tmp_path / "ref", pinned, [6144]) == {"6144": sha}
    with pytest.raises(ValueError, match=f"and the row pins {ROLLOUT_SHA256}"):
        provenance.require_data(tmp_path / "ref", rollout, [6144])


def test_an_rl_row_lists_rl_metrics_checks_and_always_its_workload(tmp_path):
    root = _tree(tmp_path, {"rl.yaml": "model_name_or_path: Qwen/Qwen3-4B\n"})
    assert validate_rows([_rl_row(), _rl_row(id="sync", category="weight-sync", unit="seconds")], root)
    cases = {
        "checks ['step1_loss'] are not among ('workload'": _rl_row(checks=["workload", "step1_loss"]),
        "checks ['reward'] lack workload": _rl_row(checks=["reward"]),
        "a compose row and a row measured in seconds carry status: manual": _rl_row(status="ready"),
    }
    for message, row in cases.items():
        with pytest.raises(ValueError, match=message.replace("[", r"\[").replace("(", r"\(")):
            validate_rows([row], root)


def test_the_shipped_row_table_is_valid():
    rows = load_rows()
    assert rows, "rows.yaml holds no row"


def test_every_training_method_has_rows_that_list_its_settled_checks():
    rows = [row for row in load_rows().values() if row["launcher"] in ("torchrun", "python")]
    assert sorted({row["method"] for row in rows}) == sorted(METHOD_CHECKS)
    assert set(ROW_CHECKS) <= {row["id"] for row in rows}
    for row in rows:
        expected = ROW_CHECKS.get(row["id"], METHOD_CHECKS[row["method"]])
        assert (row["checks"], row.get("signals")) == expected, row["id"]


def test_the_embedding_signals_are_metrics_the_embedding_trainer_logs_for_a_pair():
    question, answer = torch.randn(4, 8), torch.randn(4, 8)
    logged = EmbeddingTrainer._compute_embedding_metrics([question, answer])
    assert set(METHOD_CHECKS["embedding"][1]) <= set(logged)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
