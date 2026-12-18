#!/usr/bin/env python
"""Halo's policy load of Qwen4's tiny release computes what stock transformers 5.26.0 computed on it
(``tests/common/qwen4_moe_release.json``): logits, QSA key sets and gradients up to each row's first exact tie at a
group cutoff, where the two may pick different tied blocks; packed documents as stock runs each alone; and bf16 no
farther from stock's fp32 than stock's own bf16."""

from pathlib import Path

import pytest
import torch

from tests.common.qwen4_exp import transformers_forwards
from tests.common.qwen4_moe import (
    build_tiny_qwen4_release,
    document_spans,
    key_mask,
    load_tiny_release_policy,
    packed_release_row,
    recorded_qsa_keys,
    release_row,
)
from tests.common.qwen4_moe_release import (
    DOCUMENT_LENGTHS,
    TEXT_SIZES,
    grad_summary,
    label_logprobs,
    labels_before,
    load_record,
    logits_projections,
)

ROWS = ("single", "right_padded", "left_padded", "tied")
DOCUMENTS = tuple(f"document_{index}" for index in range(len(DOCUMENT_LENGTHS)))
# fp32 reassociation between two implementations of the same sums; a wrong unit moves a log-probability by 1e-2.
FP32_BAND = 1e-5
GRAD_BAND = 2e-3
# Halo's bf16 against stock's fp32, over stock's bf16 against stock's fp32.
BF16_RATIO = 1.5
# How far a document that reads the one before it moves from its run alone.
LEAK_FLOOR = 1e-2
# Queries past the indexer's budget compared per row, so the QSA comparison is not over dense queries only.
MIN_SPARSE_QUERIES = 8
_COMPRESS_RATIO = load_record()["config"]["text_config"]["indexer_compress_ratio"]
_GROUP_BUDGET = TEXT_SIZES["indexer_budget"] // _COMPRESS_RATIO


@pytest.fixture(scope="module")
def release(tmp_path_factory) -> Path:
    return build_tiny_qwen4_release(tmp_path_factory.mktemp("qwen4_release"))


@pytest.fixture(scope="module")
def policy(release):
    model, _ = load_tiny_release_policy(release, torch.float32)
    return model


def _outputs(name: str) -> dict:
    return load_record()["outputs"][name]


def _valid(row: dict) -> torch.Tensor:
    mask = row.get("attention_mask")
    return torch.ones_like(row["input_ids"], dtype=torch.bool) if mask is None else mask.bool()


def _clean_queries(row: dict, first_ties: list) -> torch.Tensor:
    """``[batch, length]``: the valid queries before the row's first tie, whose outputs no tie reaches."""
    clean = _valid(row).clone()
    for batch_row, query in enumerate(first_ties):
        if query is not None:
            clean[batch_row, query:] = False
    return clean


def _sparse_queries(row: dict) -> torch.Tensor:
    """``[batch, length]``: the queries whose complete blocks outnumber the indexer's group budget."""
    valid = _valid(row)
    return valid & (valid.cumsum(dim=-1) // _COMPRESS_RATIO > _GROUP_BUDGET)


def _assert_forward_matches(logits: torch.Tensor, ids: torch.Tensor, recorded: dict, clean: torch.Tensor) -> None:
    labelled = clean[:, :-1] & clean[:, 1:]
    gaps = (label_logprobs(logits, ids) - torch.tensor(recorded["label_logprobs"]).double()).abs()[labelled]
    assert gaps.max() <= FP32_BAND, f"next-token log-probability off by {gaps.max():.3e}"
    projections = (logits_projections(logits) - torch.tensor(recorded["projections"]).double()).abs()[clean]
    assert projections.max() <= FP32_BAND, f"logits off by {projections.max():.3e} along a fixed direction"
    assert torch.equal(logits.argmax(-1)[clean], torch.tensor(recorded["argmax"])[clean])


def _assert_key_sets_match(selections: list[torch.Tensor], recorded: dict, clean: torch.Tensor, span=None) -> None:
    """Each indexed layer's key set per clean query; ``span`` reads one document of a packed row."""
    assert len(selections) == len(recorded["selections"]), "an indexed layer selected no keys"
    start, stop = span or (0, clean.shape[1])
    for layer, (keys, stock) in enumerate(zip(selections, recorded["selections"], strict=True)):
        local = keys[:, start:stop, start:stop]
        assert torch.equal(keys[:, start:stop].sum(dim=-1), local.sum(dim=-1)), f"layer {layer} reads another document"
        for batch_row, query in clean.nonzero().tolist():
            expected = key_mask(stock[batch_row][query], stop - start)
            assert torch.equal(local[batch_row, query], expected), f"layer {layer} row {batch_row} query {query}"


@pytest.mark.parametrize("name", ROWS)
def test_fp32_forwards_match_stock_up_to_the_first_tie(policy, name):
    row, recorded = release_row(name), _outputs(name)
    with torch.no_grad(), recorded_qsa_keys() as selections:
        logits = policy.eval()(**row, use_cache=False).logits
    clean = _clean_queries(row, recorded["first_tie"])
    compared = (clean & _sparse_queries(row)).sum(dim=-1)
    assert (compared >= MIN_SPARSE_QUERIES).all(), f"only {compared.tolist()} sparse queries come before a tie"

    _assert_forward_matches(logits, row["input_ids"], recorded, clean)
    _assert_key_sets_match(selections, recorded, clean)


def test_at_the_tie_halo_picks_among_the_tied_blocks(policy):
    """The tie is exact in stock's fp32 scores, so either pick is right; any other block is a selection bug."""
    row, recorded = release_row("tied"), _outputs("tied")
    [tie] = [tie for tie in recorded["ties"] if tie["query"] == recorded["first_tie"][tie["row"]]]
    length = row["input_ids"].shape[1]
    with torch.no_grad(), recorded_qsa_keys() as selections:
        policy.eval()(**row, use_cache=False)
    halo = selections[tie["call"]][tie["row"], tie["query"]]
    stock = key_mask(recorded["selections"][tie["call"]][tie["row"]][tie["query"]], length)
    tied = key_mask(tie["keys"], length)
    assert tied.sum() > 4, "premise: more tied keys than one block holds"
    assert not ((halo ^ stock) & ~tied).any(), "Halo's pick differs from stock's outside the tied blocks"


@pytest.mark.parametrize("name", ROWS)
def test_fp32_gradients_match_stock_before_the_first_tie(policy, name):
    row, recorded = release_row(name), _outputs(name)
    labels = labels_before(row["input_ids"], row.get("attention_mask"), recorded["first_tie"])
    grads, loss = _gradients(policy, {**row, "labels": labels})

    assert abs(loss - recorded["loss"]) <= FP32_BAND
    _assert_gradients_match(grads, {name: 1.0})


def _gradients(model, batch: dict) -> tuple[dict[str, torch.Tensor], float]:
    model.train()
    model.zero_grad(set_to_none=True)
    loss = model(**batch, use_cache=False).loss
    loss.backward()
    grads = {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    model.eval()
    return grads, loss.item()


def _assert_gradients_match(grads: dict, weights: dict[str, float]) -> None:
    """``weights`` combines recorded rows linearly: their projections sum, their norms bound the band."""
    summaries = {row: _outputs(row)["grads"] for row in weights}
    expected_names = set(next(iter(summaries.values())))
    assert set(grads) == expected_names, f"gradient sets differ: {sorted(set(grads) ^ expected_names)[:8]}"
    off = {}
    for name in sorted(expected_names):
        band = GRAD_BAND * sum(weight * summaries[row][name][0] for row, weight in weights.items()) + 1e-9
        projections = [sum(w * summaries[row][name][1 + i] for row, w in weights.items()) for i in range(2)]
        measured = grad_summary(name, grads[name])
        if any(abs(a - b) > band for a, b in zip(measured[1:], projections, strict=True)):
            off[name] = (measured[1:], projections)
        if len(weights) == 1 and abs(measured[0] - summaries[next(iter(weights))][name][0]) > band:
            off[name] = (measured[0], summaries[next(iter(weights))][name][0])
    assert not off, f"{len(off)} gradients off: {dict(list(off.items())[:4])}"


def test_a_packed_row_computes_each_document_as_stock_runs_it_alone(policy):
    packed = packed_release_row(policy.config)
    inputs = {key: value for key, value in packed.items() if key != "labels"}
    with torch.no_grad(), recorded_qsa_keys() as selections:
        logits = policy.eval()(**inputs, use_cache=False).logits
    for name, (start, stop) in zip(DOCUMENTS, document_spans(), strict=True):
        recorded = _outputs(name)
        assert recorded["first_tie"] == [None], "premise: the documents hold no tie"
        clean = torch.ones(1, stop - start, dtype=torch.bool)
        _assert_forward_matches(logits[:, start:stop], packed["input_ids"][:, start:stop], recorded, clean)
        _assert_key_sets_match(selections, recorded, torch.ones(1, stop - start, dtype=torch.bool), (start, stop))


def test_a_packed_rows_gradient_is_its_documents_alone_weighted_by_their_labels(policy):
    grads, loss = _gradients(policy, packed_release_row(policy.config))
    counts = {name: _outputs(name)["label_count"] for name in DOCUMENTS}
    weights = {name: count / sum(counts.values()) for name, count in counts.items()}

    assert abs(loss - sum(weight * _outputs(name)["loss"] for name, weight in weights.items())) <= FP32_BAND
    _assert_gradients_match(grads, weights)


def _later_document_gaps(logits: torch.Tensor, input_ids: torch.Tensor) -> list[torch.Tensor]:
    """Per document after the first, how far its label log-probabilities sit from stock's run of it alone."""
    gaps = []
    for name, (start, stop) in zip(DOCUMENTS[1:], document_spans()[1:], strict=True):
        recorded = torch.tensor(_outputs(name)["label_logprobs"]).double()
        gaps.append((label_logprobs(logits[:, start:stop], input_ids[:, start:stop]) - recorded).abs().max())
    return gaps


def test_the_row_read_as_one_document_moves_the_later_documents(policy):
    """The control: a later document that reads the ones before it moves past the floor, so the documents' test has
    teeth."""
    ids = packed_release_row(policy.config)["input_ids"]
    with torch.no_grad():
        logits = policy.eval()(input_ids=ids, position_ids=torch.arange(ids.shape[1])[None], use_cache=False).logits
    assert max(_later_document_gaps(logits, ids)) > LEAK_FLOOR


def test_transformers_own_forwards_hold_the_documents_apart_given_the_markers(policy):
    """Premise: transformers 5.26's forwards read the packing markers too, so on this tie-free row they agree with each
    document alone; Halo's document forwards are there for memory linear in the row and the CUDA PLE conv."""
    packed = packed_release_row(policy.config)
    inputs = {key: value for key, value in packed.items() if key != "labels"}
    with torch.no_grad(), transformers_forwards():
        logits = policy.eval()(**inputs, use_cache=False).logits
    assert max(_later_document_gaps(logits, packed["input_ids"])) <= FP32_BAND


def test_bf16_sits_no_farther_from_stock_fp32_than_stock_bf16(release):
    model, _ = load_tiny_release_policy(release, torch.bfloat16)
    halo, stock = [], []
    for name in ("single", "right_padded", "left_padded"):
        row, recorded = release_row(name), _outputs(name)
        with torch.no_grad():
            logits = model.eval()(**row, use_cache=False).logits.float()
        valid = _valid(row)
        labelled = valid[:, :-1] & valid[:, 1:]
        fp32 = torch.tensor(recorded["label_logprobs"]).double()
        halo.append((label_logprobs(logits, row["input_ids"]) - fp32).abs()[labelled])
        stock.append((torch.tensor(recorded["bf16_label_logprobs"]).double() - fp32).abs()[labelled])
    quantiles = torch.tensor([0.5, 0.9], dtype=torch.float64)
    halo_q, stock_q = torch.quantile(torch.cat(halo), quantiles), torch.quantile(torch.cat(stock), quantiles)
    assert (halo_q <= BF16_RATIO * stock_q).all(), f"p50/p90: Halo {halo_q.tolist()}, stock {stock_q.tolist()}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
