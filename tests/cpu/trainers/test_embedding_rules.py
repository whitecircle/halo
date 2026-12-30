#!/usr/bin/env python
"""The embedding trainer's refusals (``embedding_rules``): each fires on its own condition, and ``EmbeddingTrainer`` runs
every one at construction."""

import ast
import inspect
import textwrap

import pytest
from datasets import Dataset, DatasetDict

from halo.configs.embedding import EmbeddingConfig
from halo.trainers.embedding import embedding_rules
from halo.trainers.embedding.embedding_rules import (
    reject_batch_sampler_on_toolkit_loader,
    reject_injected_lora_parallelism,
    reject_uneven_sentence_transformers_batches,
    reject_unresolved_max_length,
)
from halo.trainers.embedding.trainer import EmbeddingTrainer
from tests.common.parallelism import make_parallelism_config
from tests.common.repo import REPO_ROOT
from tests.common.source_sweep import call_name, called_names

REFUSAL = "LoRA for embedding training is not supported with Expert Parallelism"
_ROWS = Dataset.from_dict({"anchor": ["a", "b", "c"], "positive": ["x", "y", "z"]})
_SCRIPT = REPO_ROOT / "scripts" / "training" / "embedding.py"


def _trainer_init() -> ast.Module:
    return ast.parse(textwrap.dedent(inspect.getsource(EmbeddingTrainer.__init__)))


def _check_sampler(batch_sampler: str, *, toolkit_loader: bool, tmp_path) -> None:
    args = EmbeddingConfig(output_dir=str(tmp_path), batch_sampler=batch_sampler, bf16=False, use_cpu=True)
    reject_batch_sampler_on_toolkit_loader(args, toolkit_loader=toolkit_loader)


@pytest.mark.parametrize("batch_sampler", ["no_duplicates", "no_duplicates_hashed", "group_by_label"])
def test_a_non_plain_sampler_is_refused_on_the_toolkit_loader(batch_sampler, tmp_path):
    with pytest.raises(ValueError, match=f"batch_sampler: {batch_sampler} is not applied"):
        _check_sampler(batch_sampler, toolkit_loader=True, tmp_path=tmp_path)


def test_plain_batches_pass_on_the_toolkit_loader(tmp_path):
    _check_sampler("batch_sampler", toolkit_loader=True, tmp_path=tmp_path)


def test_the_sentence_transformers_loader_keeps_its_samplers(tmp_path):
    _check_sampler("no_duplicates", toolkit_loader=False, tmp_path=tmp_path)


def _length_args(max_length, tmp_path) -> EmbeddingConfig:
    return EmbeddingConfig(output_dir=str(tmp_path), max_length=max_length, bf16=False, use_cpu=True)


@pytest.mark.parametrize("max_length", [0, -1])
def test_an_unresolved_length_is_refused(max_length, tmp_path):
    with pytest.raises(ValueError, match=f"max_length={max_length} reached the embedding trainer unresolved"):
        reject_unresolved_max_length(_length_args(max_length, tmp_path))


@pytest.mark.parametrize("max_length", [None, 16])
def test_a_resolved_or_absent_length_passes(max_length, tmp_path):
    reject_unresolved_max_length(_length_args(max_length, tmp_path))


def _check_remainder(
    *,
    drop_last: bool = False,
    world_size: int = 2,
    toolkit_loader: bool = False,
    tmp_path,
    monkeypatch,
    train_dataset=_ROWS,
    dispatch_batches: bool | None = None,
    split_batches: bool = False,
) -> None:
    monkeypatch.setattr(embedding_rules, "launcher_global_world_size", lambda: world_size)
    args = EmbeddingConfig(
        output_dir=str(tmp_path),
        dataloader_drop_last=drop_last,
        bf16=False,
        use_cpu=True,
        accelerator_config={"dispatch_batches": dispatch_batches, "split_batches": split_batches},
    )
    reject_uneven_sentence_transformers_batches(args, train_dataset, toolkit_loader=toolkit_loader)


def _sharded_iterable(n_shards: int):
    return Dataset.from_dict({"anchor": [str(i) for i in range(13)]}).to_iterable_dataset(num_shards=n_shards)


@pytest.mark.parametrize("train_dataset", [_ROWS, DatasetDict(first=_ROWS, second=_ROWS)], ids=["dataset", "dict"])
def test_a_kept_remainder_is_refused_on_the_sentence_transformers_loader(train_dataset, tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="Set dataloader_drop_last: true"):
        _check_remainder(tmp_path=tmp_path, monkeypatch=monkeypatch, train_dataset=train_dataset)


@pytest.mark.parametrize(
    "n_shards, dispatch_batches, drop_last",
    [
        pytest.param(3, False, False, id="shard-split-False"),
        pytest.param(1, None, False, id="default-False"),
        pytest.param(1, True, False, id="dispatched-False"),
        pytest.param(1, None, True, id="default-True"),
    ],
)
def test_an_iterable_the_loader_cannot_split_evenly_is_refused(
    n_shards, dispatch_batches, drop_last, tmp_path, monkeypatch
):
    """Split by shard, the ranks' row counts differ.
    Dispatched (accelerate's default for an iterable), the collator's string modality fields cannot concatenate."""
    with pytest.raises(
        ValueError,
        match="Set dispatch_batches: false, and either reshard the dataset to at most 2 shards or set split_batches: true",
    ):
        _check_remainder(
            drop_last=drop_last,
            tmp_path=tmp_path,
            monkeypatch=monkeypatch,
            train_dataset=_sharded_iterable(n_shards),
            dispatch_batches=dispatch_batches,
        )


@pytest.mark.parametrize(
    "n_shards, split_batches", [(2, False), (1, False), (3, True)], ids=["2-shards", "1-shard", "split-batches"]
)
def test_an_evenly_sharded_iterable_passes(n_shards, split_batches, tmp_path, monkeypatch):
    """With at most one shard per process or split batches, ``IterableDatasetShard`` gives every rank equal batches."""
    _check_remainder(
        tmp_path=tmp_path,
        monkeypatch=monkeypatch,
        train_dataset=_sharded_iterable(n_shards),
        dispatch_batches=False,
        split_batches=split_batches,
    )


def test_a_single_process_keeps_its_remainder(tmp_path, monkeypatch):
    _check_remainder(world_size=1, tmp_path=tmp_path, monkeypatch=monkeypatch)
    _check_remainder(
        world_size=1,
        tmp_path=tmp_path,
        monkeypatch=monkeypatch,
        train_dataset=_sharded_iterable(3),
        dispatch_batches=False,
    )


def test_the_toolkit_loader_keeps_its_remainder(tmp_path, monkeypatch):
    _check_remainder(toolkit_loader=True, tmp_path=tmp_path, monkeypatch=monkeypatch)


def test_drop_last_passes_on_the_sentence_transformers_loader(tmp_path, monkeypatch):
    _check_remainder(drop_last=True, tmp_path=tmp_path, monkeypatch=monkeypatch)


@pytest.mark.parametrize(
    "shape", [{"ep_size": 2}, {"ep_size": 1, "expert_tp_size": 2}, {"ep_size": 2, "expert_tp_size": 2}]
)
def test_injected_lora_is_refused_wherever_an_ep_group_holds_expert_shards(shape):
    with pytest.raises(ValueError, match=REFUSAL):
        reject_injected_lora_parallelism(make_parallelism_config(**shape), has_injected_lora=True, has_ep_layers=True)


def test_injected_lora_is_refused_on_the_grouped_gemm_ep_layers_without_an_ep_group():
    config = make_parallelism_config(use_grouped_gemm=True)
    assert not config.has_ep_group, "premise: expert_parallel_size 1 forms no EP group"

    with pytest.raises(ValueError, match="use_grouped_gemm: false"):
        reject_injected_lora_parallelism(config, has_injected_lora=True, has_ep_layers=True)


def test_injected_lora_passes_on_stock_experts_and_ep_passes_without_it():
    reject_injected_lora_parallelism(make_parallelism_config(), has_injected_lora=True, has_ep_layers=False)
    reject_injected_lora_parallelism(
        make_parallelism_config(use_grouped_gemm=False), has_injected_lora=True, has_ep_layers=False
    )
    reject_injected_lora_parallelism(make_parallelism_config(ep_size=2), has_injected_lora=False, has_ep_layers=True)


def test_the_gate_runs_in_the_trainers_init_on_the_models_own_ep_layers():
    """``use_grouped_gemm`` alone leaves dense or stock-expert MoEs without EP layers, and the fold uses hub names."""
    calls = (node for node in ast.walk(_trainer_init()) if isinstance(node, ast.Call))
    (call,) = [call for call in calls if call_name(call) == "reject_injected_lora_parallelism"]
    (probe,) = [ast.unparse(keyword.value) for keyword in call.keywords if keyword.arg == "has_ep_layers"]
    assert "self._ep_layers()" in probe, probe


@pytest.mark.parametrize("gate", sorted(name for name in vars(embedding_rules) if name.startswith("reject_")))
def test_every_gate_runs_in_the_trainers_init(gate):
    assert gate in called_names(_trainer_init())


def test_the_uneven_batch_gate_runs_in_the_script():
    assert "reject_uneven_sentence_transformers_batches" in called_names(ast.parse(_SCRIPT.read_text()))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
