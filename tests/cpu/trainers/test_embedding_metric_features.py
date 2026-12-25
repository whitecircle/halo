#!/usr/bin/env python
"""The embedding metrics read the sentence embeddings the loss forward already computed, with no second encode.
The forwards run anchors alone, candidates column-major, cached losses by chunk, so rows lie group after group.
An evaluation reports their row-weighted mean over the world, one value on every rank."""

import datetime
import itertools
import math
import os
from collections.abc import Iterable
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from datasets import Dataset
from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer
from sentence_transformers.models import Pooling
from sentence_transformers.sentence_transformer import losses
from transformers import Qwen3Config, Qwen3Model

from halo.configs.embedding import EmbeddingConfig
from halo.distributed import fsdp, mesh
from halo.trainers.embedding.preloaded_transformer import PreloadedTransformer
from halo.trainers.embedding.trainer import _METRIC_MAX_SAMPLES, EmbeddingTrainer, _group_heads, _group_samples
from halo.trainers.metrics.world_metrics import WorldMetrics
from tests.common.gloo import run_gloo_ranks
from tests.common.models import TINY_QWEN3_CONFIG
from tests.common.parallelism import make_parallelism_config
from tests.common.repo import probe_findings
from tests.common.tiny_models import word_level_tokenizer

_WORDS = ("alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel")
_COLUMNS = {
    "anchor": ["alpha bravo", "charlie", "delta echo foxtrot", "golf"],
    "positive": ["bravo alpha", "charlie delta", "foxtrot", "golf hotel alpha"],
    "negative": ["hotel", "echo echo", "alpha golf bravo charlie", "delta"],
}
_PAIR = ("anchor", "positive")
_WORLD = 2
_PG_TIMEOUT = datetime.timedelta(seconds=120)


def test_the_trainer_imports_no_deprecated_sentence_transformers_path():
    script = """
import warnings
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    import halo.trainers.embedding.trainer
print("FINDINGS:" + "|".join(str(w.message) for w in caught if "from 'sentence_transformers" in str(w.message)))
"""
    assert not probe_findings(script, "FINDINGS:")


def _pipeline() -> SentenceTransformer:
    torch.manual_seed(0)
    backbone = PreloadedTransformer(
        Qwen3Model(Qwen3Config(**TINY_QWEN3_CONFIG, attn_implementation="eager")), word_level_tokenizer(_WORDS)
    )
    model = SentenceTransformer(modules=[backbone, Pooling(backbone.get_embedding_dimension())], device="cpu")
    return model.eval()


def _inputs(model: SentenceTransformer, columns: tuple[str, ...], texts: dict[str, list[str]] = _COLUMNS) -> dict:
    inputs = {}
    for column in columns:
        for key, value in model[0].preprocess(texts[column]).items():
            inputs[f"{column}_{key}"] = value
    return inputs


def _eval_trainer(model: SentenceTransformer, loss) -> EmbeddingTrainer:
    trainer = object.__new__(EmbeddingTrainer)
    trainer.model, trainer.model_wrapped, trainer.loss = model, None, loss
    trainer._in_eval_loop, trainer._eval_embedding_accum = True, []
    trainer._eval_world_metrics = WorldMetrics()
    return trainer


def _backbone_forwards(model: SentenceTransformer) -> list[int]:
    calls = []
    model[0].auto_model.register_forward_hook(lambda *_: calls.append(1))
    return calls


def _reference_metrics(model: SentenceTransformer, inputs: dict, columns: tuple[str, ...]) -> dict[str, float]:
    with torch.no_grad():
        embeddings = [
            model({key[len(column) + 1 :]: value for key, value in inputs.items() if key.startswith(f"{column}_")})[
                "sentence_embedding"
            ]
            for column in columns
        ]
    return EmbeddingTrainer._compute_embedding_metrics(embeddings)


_LOSSES = {
    "mnrl-merged": (lambda model: losses.MultipleNegativesRankingLoss(model), ("anchor", "positive", "negative")),
    "cached-chunks": (
        lambda model: losses.CachedMultipleNegativesRankingLoss(model, mini_batch_size=3),
        ("anchor", "positive", "negative"),
    ),
    "matryoshka": (
        lambda model: losses.MatryoshkaLoss(
            model, losses.MultipleNegativesRankingLoss(model), matryoshka_dims=[64, 32]
        ),
        ("anchor", "positive"),
    ),
    "triplet": (lambda model: losses.TripletLoss(model), ("anchor", "positive", "negative")),
}


@pytest.mark.parametrize("loss_name", sorted(_LOSSES))
def test_eval_metrics_come_from_the_loss_forward_without_a_second_one(loss_name):
    build_loss, columns = _LOSSES[loss_name]
    model = _pipeline()
    loss = build_loss(model)
    inputs = _inputs(model, columns)
    forwards = _backbone_forwards(model)
    with torch.no_grad():
        loss(*_eval_trainer(model, loss).collect_features(dict(inputs)))
    loss_forwards = len(forwards)

    trainer = _eval_trainer(model, loss)
    with torch.no_grad():
        trainer.compute_loss(model, dict(inputs), return_outputs=True)

    assert len(forwards) == 2 * loss_forwards, "the metrics must add no forward of their own"
    expected = _reference_metrics(model, inputs, columns)
    assert trainer._eval_embedding_accum == [(4, pytest.approx(expected, rel=1e-4, abs=1e-5))]


def test_group_heads_take_each_groups_leading_rows_across_chunks():
    rows = torch.arange(15.0).unsqueeze(1)
    heads = _group_heads(list(rows.split([4, 7, 2, 2])), [5, 4, 6])
    assert [head.squeeze(1).tolist() for head in heads] == [[0, 1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12, 13, 14]]


def test_group_heads_cap_every_group_and_refuse_rows_the_groups_do_not_account_for():
    rows = torch.arange(2.0 * (_METRIC_MAX_SAMPLES + 3)).unsqueeze(1)
    heads = _group_heads(list(rows.split(97)), [_METRIC_MAX_SAMPLES + 3] * 2)
    assert [head.size(0) for head in heads] == [_METRIC_MAX_SAMPLES, _METRIC_MAX_SAMPLES]
    assert heads[1][0].item() == _METRIC_MAX_SAMPLES + 3, "the second group starts past the first's uncapped rows"
    # A loss that forwards its first column alone (the batch triplet losses) over a two-column batch.
    assert _group_heads([torch.zeros(4, 1)], [4, 4]) is None
    assert _group_heads([], [4]) is None


def test_group_samples_count_padded_rows_and_packed_sequences():
    inputs = {
        "anchor_input_ids": torch.ones(3, 7, dtype=torch.long),
        "anchor_attention_mask": torch.ones(3, 7, dtype=torch.long),
        "positive_input_ids": torch.ones(1, 20, dtype=torch.long),
        "positive_cu_seq_lens_q": torch.tensor([0, 5, 12, 20], dtype=torch.int32),
        "label": torch.zeros(3),
    }
    assert _group_samples(inputs) == [3, 3]


def _pairs(rows: int, seed: int) -> dict[str, list[str]]:
    """Distinct texts, so no two candidates tie, and unrelated columns, so the ranking differs from batch to batch."""
    texts = [" ".join(words) for words in itertools.permutations(_WORDS, 3)]
    order = torch.randperm(len(texts), generator=torch.Generator().manual_seed(seed)).tolist()
    return {"anchor": [texts[i] for i in order[:rows]], "positive": [texts[i] for i in order[rows : 2 * rows]]}


def _score_batches(self, dataloader, description, prediction_loss_only, ignore_keys, metric_key_prefix):
    """transformers' loop without its per-batch gather, so the ranks may hold different batches."""
    for inputs in dataloader:
        with torch.no_grad():
            self.compute_loss(self.model, dict(inputs), return_outputs=True)
    return SimpleNamespace(metrics={f"{metric_key_prefix}_loss": 0.0})


def _evaluate(trainer: EmbeddingTrainer, batches: Iterable[dict], prefix: str) -> dict[str, float]:
    with patch.object(SentenceTransformerTrainer, "evaluation_loop", _score_batches):
        return trainer.evaluation_loop(batches, "Evaluation", metric_key_prefix=prefix).metrics


def _expected_means(model: SentenceTransformer, batches: list[dict], prefix: str) -> dict[str, float]:
    """The row-weighted mean of each metric over the batches that define it; one row has no std."""
    scored = [(inputs["anchor_input_ids"].size(0), _reference_metrics(model, inputs, _PAIR)) for inputs in batches]
    expected = {f"{prefix}_loss": 0.0}
    for key in {key for _, metrics in scored for key in metrics}:
        values = [(rows, metrics[key]) for rows, metrics in scored if key in metrics]
        expected[f"{prefix}_{key}"] = sum(rows * value for rows, value in values) / sum(rows for rows, _ in values)
    return expected


# Per evaluation, the rows of each batch on rank 0 and on rank 1. Only 12 rows define recall@10, and one row no std.
_BATCH_ROWS_BY_RANK = {
    "ragged": ([12, 1], [3]),
    "rank_without_a_batch": ([], [5, 4]),
    "one_row_batches": ([1], [1]),
    "no_batch": ([], []),
}


def _ragged_ranks_worker(rank: int) -> None:
    model = _pipeline()
    trainer = _eval_trainer(model, losses.MultipleNegativesRankingLoss(model))
    for seed, (prefix, rows_by_rank) in enumerate(_BATCH_ROWS_BY_RANK.items()):
        by_rank = [
            [_inputs(model, _PAIR, _pairs(rows, 100 * seed + 10 * peer + index)) for index, rows in enumerate(batches)]
            for peer, batches in enumerate(rows_by_rank)
        ]
        metrics = _evaluate(trainer, by_rank[rank], prefix)
        expected = _expected_means(model, [inputs for batches in by_rank for inputs in batches], prefix)
        assert metrics == pytest.approx(expected, rel=1e-4, abs=1e-5), f"{prefix}: {metrics}, expected {expected}"
        assert (f"{prefix}_embed/recall@10" in metrics) == (12 in rows_by_rank[0]), prefix
        ranks = [None] * _WORLD
        dist.all_gather_object(ranks, metrics)
        assert ranks[0] == ranks[1], f"{prefix}: {ranks}"


def test_ranks_holding_different_batches_and_keys_report_one_row_weighted_mean():
    run_gloo_ranks(_ragged_ranks_worker, _WORLD, pg_timeout=_PG_TIMEOUT)


def test_one_process_weighs_batches_by_rows_and_drops_an_evaluation_that_raised():
    model = _pipeline()
    trainer = _eval_trainer(model, losses.MultipleNegativesRankingLoss(model))
    batches = [_inputs(model, _PAIR, _pairs(rows, seed)) for seed, rows in enumerate((4, 1))]

    def interrupted():
        yield _inputs(model, _PAIR, _pairs(6, seed=2))
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        _evaluate(trainer, interrupted(), "eval")
    metrics = _evaluate(trainer, batches, "eval")

    assert math.isfinite(metrics["eval_embed/std"])
    assert metrics == pytest.approx(_expected_means(model, batches, "eval"), rel=1e-4, abs=1e-5)


def _best_model_worker(rank: int, root: str) -> None:
    args = EmbeddingConfig(
        output_dir=os.path.join(root, "run"),
        use_cpu=True,
        bf16=False,
        use_liger_kernel=False,
        gradient_checkpointing=False,
        max_length=16,
        max_steps=3,
        learning_rate=1e-3,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        eval_strategy="steps",
        eval_steps=1,
        save_strategy="steps",
        save_steps=1,
        logging_steps=1,
        load_best_model_at_end=True,
        metric_for_best_model="first_embed/mrr",
        greater_is_better=True,
        report_to="none",
        disable_tqdm=True,
    )
    # The data-parallel FSDP2 wrap of a two-rank run, on the CPU mesh gloo runs.
    with patch.object(fsdp, "build_dp_mesh", partial(mesh.build_dp_mesh, device_type="cpu")):
        trainer = EmbeddingTrainer(
            model=_pipeline(),
            args=args,
            train_dataset=Dataset.from_dict(_pairs(32, seed=0)),
            eval_dataset={
                "first": Dataset.from_dict(_pairs(16, seed=1)),
                "second": Dataset.from_dict(_pairs(8, seed=2)),
            },
            parallelism_config=make_parallelism_config(world_size=_WORLD, gpus_per_node=_WORLD, rank=rank),
        )
    trainer.train()

    own_mrr = []
    compute = EmbeddingTrainer._compute_embedding_metrics

    def recording(heads):
        metrics = compute(heads)
        own_mrr.append(metrics["embed/mrr"])
        return metrics

    with patch.object(EmbeddingTrainer, "_compute_embedding_metrics", staticmethod(recording)):
        evaluated = trainer.evaluate(Dataset.from_dict(_pairs(16, seed=3)))

    reported = [
        {key: value for key, value in entry.items() if "embed/" in key or key.endswith("_loss")}
        for entry in trainer.state.log_history
        if any(key.startswith("eval_") for key in entry)
    ]
    ranks = [None] * _WORLD
    dist.all_gather_object(ranks, (own_mrr, evaluated["eval_embed/mrr"], reported, trainer.state.best_metric))
    checkpoints = [None] * _WORLD
    dist.all_gather_object(checkpoints, trainer.state.best_model_checkpoint)

    own, evaluated_mrr, reported, best_metric = zip(*ranks, strict=True)
    assert [len(batches) for batches in own] == [2, 2]
    assert sum(own[0]) != sum(own[1]), "premise: the ranks' own shards score differently"
    assert evaluated_mrr == pytest.approx([sum(own[0] + own[1]) / 4] * _WORLD), f"own {own}, reported {evaluated_mrr}"
    assert reported[0] == reported[1], reported
    first = [entry["eval_first_embed/mrr"] for entry in reported[0] if "eval_first_embed/mrr" in entry]
    assert len(first) == 3
    assert sum("eval_second_embed/mrr" in entry and "eval_second_loss" in entry for entry in reported[0]) == 3
    assert best_metric == (max(first), max(first))
    assert checkpoints[0] == checkpoints[1]
    assert checkpoints[0].endswith(f"checkpoint-{first.index(max(first)) + 1}")


def test_every_rank_of_a_training_run_ranks_its_checkpoints_on_one_value(tmp_path):
    run_gloo_ranks(_best_model_worker, _WORLD, str(tmp_path), pg_timeout=_PG_TIMEOUT)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
