#!/usr/bin/env python
"""Trainer-side and GRPO-script ``dataset.map`` passes resolve an unset ``dataset_num_proc`` to ``DATASET_NUM_PROC``,
not one worker. A bound method would ship the model and EP process groups to workers, so ``reject_self_capturing_fn``
refuses it."""

import inspect
import types
from functools import partial

import pytest
from datasets import Dataset, DatasetDict
from trl import GRPOConfig

import halo.trainers.preference.smpo as smpo_module
import scripts.training.grpo.environmental as environmental_script
import scripts.training.grpo.online as online_script
from halo.configs.grpo_environmental import EnvironmentalGRPOScriptArguments
from halo.configs.grpo_online import OnlineGRPOScriptArguments
from halo.configs.parser import HaloArgumentParser
from halo.data.pipeline.coordinated_map import (
    DATASET_NUM_PROC,
    coordinated_filter,
    coordinated_map,
    reject_self_capturing_fn,
    resolve_map_num_proc,
)
from halo.data.pipeline.preferences import tokenize_preference_row
from halo.trainers.grpo.offline.group_rows import tokenize_offline_grpo_rows
from halo.trainers.preference.smpo import SMPOTrainer

# >1 is what makes datasets pickle the mapped callable.
_WORKERS = 2


def test_unset_resolves_to_toolkit_default():
    assert resolve_map_num_proc(None) == DATASET_NUM_PROC
    assert DATASET_NUM_PROC > 1  # else an unset value and one worker are indistinguishable


def test_explicit_value_wins():
    assert resolve_map_num_proc(3) == 3


class _Unpicklable:
    """Stands in for a trainer holding a ProcessGroup."""

    def __reduce__(self):
        raise TypeError("cannot pickle 'ProcessGroup' object")

    def row_fn(self, row):
        return row


def test_bound_method_rejected_for_multi_worker_map():
    with pytest.raises(TypeError, match="bound method _Unpicklable.row_fn"):
        coordinated_map(Dataset.from_dict({"a": [1]}), _Unpicklable().row_fn, num_proc=_WORKERS)


def test_bound_method_rejected_for_multi_worker_filter():
    with pytest.raises(TypeError, match="bound method _Unpicklable.row_fn"):
        coordinated_filter(Dataset.from_dict({"a": [1]}), _Unpicklable().row_fn, num_proc=_WORKERS)


def test_single_worker_map_leaves_bound_methods_alone():
    # num_proc<=1 pickles nothing, so firing the guard would break every serial path.
    for num_proc in (None, 0, 1):
        reject_self_capturing_fn(_Unpicklable().row_fn, num_proc, "map operation")


def test_guard_sees_through_partial():
    with pytest.raises(TypeError, match="bound method"):
        reject_self_capturing_fn(partial(_Unpicklable().row_fn, row=None), _WORKERS, "map operation")


class _FakeDataset:
    column_names = ["prompt", "chosen", "rejected"]

    def cast_column(self, *_args, **_kwargs):  # the VLM branch recasts the images feature
        return self


def _smpo_self(*, dataset_num_proc, is_vlm=False):
    return types.SimpleNamespace(
        is_vlm=is_vlm,
        args=types.SimpleNamespace(dataset_num_proc=dataset_num_proc, truncation_mode="keep_end"),
        max_prompt_length=17,
        max_completion_length=23,
        _eos_token_ids=frozenset({2}),
    )


def _run_smpo_prepare(me):
    captured = {}

    def _fake_map(dataset, fn, **kwargs):
        captured["fn"] = fn
        captured["num_proc"] = kwargs["num_proc"]
        captured["fn_kwargs"] = kwargs["fn_kwargs"]
        return dataset

    original = smpo_module.coordinated_map
    smpo_module.coordinated_map = _fake_map
    try:
        SMPOTrainer._prepare_dataset(me, _FakeDataset(), None, me.args, "train")
    finally:
        smpo_module.coordinated_map = original
    return captured


def test_smpo_tokenize_uses_toolkit_default_when_unset():
    assert _run_smpo_prepare(_smpo_self(dataset_num_proc=None))["num_proc"] == DATASET_NUM_PROC


def test_smpo_tokenize_honours_explicit_value():
    assert _run_smpo_prepare(_smpo_self(dataset_num_proc=2))["num_proc"] == 2


def test_smpo_passes_a_self_free_callable_with_state_in_fn_kwargs():
    # Tunables go in fn_kwargs: the map cache key fingerprints those, never values off self.
    for is_vlm in (False, True):
        captured = _run_smpo_prepare(_smpo_self(dataset_num_proc=4, is_vlm=is_vlm))
        assert not inspect.ismethod(captured["fn"]), f"is_vlm={is_vlm}: bound method reached the map"
        assert captured["fn_kwargs"]["max_prompt_length"] == 17
        assert captured["fn_kwargs"]["max_completion_length"] == 23
        assert captured["fn_kwargs"]["truncation_mode"] == "keep_end"
        # Terminators too, else a model swap silently reuses a stale cached map.
        assert captured["fn_kwargs"]["eos_token_ids"] == frozenset({2})


class PicklableTokenizer:
    """Module-level so workers can load it."""

    bos_token_id = 1
    eos_token_id = 2
    bos_token = "<bos>"

    def __call__(self, text, add_special_tokens=False, truncation=False, max_length=None, **kwargs):
        ids = [10 + (len(word) % 50) for word in text.split()]
        if truncation and max_length is not None:
            ids = ids[:max_length]
        if add_special_tokens:
            ids = [self.bos_token_id] + ids
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    def decode(self, ids, **kwargs):
        return " ".join(str(i) for i in ids)


def test_smpo_tokenize_row_runs_in_worker_processes():
    ds = Dataset.from_dict(
        {
            "prompt": [f"prompt number {i} here" for i in range(16)],
            "chosen": [f" good answer {i}" for i in range(16)],
            "rejected": [f" bad {i}" for i in range(16)],
        }
    )
    kwargs = {
        "processing_class": PicklableTokenizer(),
        "max_prompt_length": None,
        "max_completion_length": None,
        "truncation_mode": "keep_end",
    }
    parallel = ds.map(
        tokenize_preference_row,
        fn_kwargs=kwargs,
        remove_columns=ds.column_names,
        num_proc=_WORKERS,
        load_from_cache_file=False,
    )
    serial = ds.map(
        tokenize_preference_row,
        fn_kwargs=kwargs,
        remove_columns=ds.column_names,
        load_from_cache_file=False,
    )
    assert parallel.to_dict() == serial.to_dict(), "multi-worker tokenize diverged from serial"
    assert parallel[0]["chosen_input_ids"][-1] == PicklableTokenizer.eos_token_id


def test_offline_grpo_tokenize_rows_runs_in_worker_processes():
    ds = Dataset.from_dict(
        {
            "prompt": [f"question {i} text" for i in range(16)],
            "completions": [[f"answer {i} a", f"answer {i} b"] for i in range(16)],
            "rewards": [[1.0, 0.0] for _ in range(16)],
        }
    )
    kwargs = {
        "processing_class": PicklableTokenizer(),
        "max_prompt_length": 8,
        "max_completion_length": 8,
        "advantage_method": "z_norm",
        "best_completion_emphasis": 0.0,
    }
    map_kwargs = {
        "batched": True,
        "batch_size": 4,
        "with_indices": True,
        "fn_kwargs": kwargs,
        "remove_columns": ds.column_names,
        "load_from_cache_file": False,
    }
    parallel = ds.map(tokenize_offline_grpo_rows, num_proc=_WORKERS, **map_kwargs)
    serial = ds.map(tokenize_offline_grpo_rows, **map_kwargs)
    assert parallel.to_dict() == serial.to_dict(), "multi-worker tokenize diverged from serial"
    assert len(parallel) == 2 * len(ds)  # one row per completion
    assert parallel[0]["advantage"] > 0 > parallel[1]["advantage"]


_GRPO_SCRIPTS = [
    pytest.param(online_script, OnlineGRPOScriptArguments, id="online"),
    pytest.param(environmental_script, EnvironmentalGRPOScriptArguments, id="environmental"),
]


def _grpo_dataset_splits() -> DatasetDict:
    turns = [{"role": "user", "content": "q"}]
    return DatasetDict(
        {
            "train": Dataset.from_dict({"prompt": [turns], "answer": ["1"]}),
            "test": Dataset.from_dict({"prompt": [turns], "answer": ["2"]}),
        }
    )


def _capture_grpo_map_num_procs(script_module, args, monkeypatch) -> dict[str, int]:
    captured: dict[str, int] = {}

    def _fake_map_and_filter(dataset_dict, _fn, **kwargs):
        split_name = next(iter(dataset_dict.keys()))
        captured[split_name] = kwargs["num_proc"]
        return dataset_dict

    monkeypatch.setattr(script_module, "coordinated_map_and_filter", _fake_map_and_filter)
    script_module.process_dataset(args, None, _grpo_dataset_splits())
    return captured


@pytest.mark.parametrize(("script_module", "args_cls"), _GRPO_SCRIPTS)
def test_grpo_script_map_uses_toolkit_default_when_unset(script_module, args_cls, monkeypatch):
    captured = _capture_grpo_map_num_procs(script_module, args_cls(), monkeypatch)
    assert captured == {"train": DATASET_NUM_PROC, "test": DATASET_NUM_PROC}


@pytest.mark.parametrize(("script_module", "args_cls"), _GRPO_SCRIPTS)
@pytest.mark.parametrize("num_proc", [1, 3])
def test_grpo_script_map_honours_explicit_value(script_module, args_cls, num_proc, monkeypatch):
    captured = _capture_grpo_map_num_procs(script_module, args_cls(dataset_num_proc=num_proc), monkeypatch)
    assert captured == {"train": num_proc, "test": num_proc}


_GRPO_ARGS = [
    pytest.param(OnlineGRPOScriptArguments, id="online"),
    pytest.param(EnvironmentalGRPOScriptArguments, id="environmental"),
]


@pytest.mark.parametrize("args_cls", _GRPO_ARGS)
@pytest.mark.parametrize("bad", [0, -1, True, 2.5])
def test_grpo_script_dataset_num_proc_rejects_invalid_values(args_cls, bad):
    with pytest.raises(ValueError, match="dataset_num_proc"):
        args_cls(dataset_num_proc=bad)


@pytest.mark.parametrize("args_cls", _GRPO_ARGS)
def test_grpo_script_dataset_num_proc_parses_yaml_and_cli_override(args_cls, tmp_path):
    config_path = tmp_path / "grpo.yaml"
    config_path.write_text(
        f"output_dir: {tmp_path / 'out'}\nbf16: false\nuse_cpu: true\ndataset_num_proc: 2\n",
        encoding="utf-8",
    )
    parser = HaloArgumentParser((args_cls, GRPOConfig))
    parsed_yaml, _ = parser.parse_dict(parser.load_values([str(config_path)]))
    assert parsed_yaml.dataset_num_proc == 2

    parsed_cli, _ = parser.parse_dict(parser.load_values([str(config_path), "--dataset_num_proc=1"]))
    assert parsed_cli.dataset_num_proc == 1

    with pytest.raises(ValueError, match="dataset_num_proc"):
        parser.parse_dict(parser.load_values([str(config_path), "--dataset_num_proc=0"]))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
