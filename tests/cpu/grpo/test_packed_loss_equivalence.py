#!/usr/bin/env python
"""TRL's real loss over packed micro-batches (filler rows, leading no-op slots) sums to the legacy one-row-per-chunk
window for every admitted loss type, because row-mean losses are rescaled by ``rows_per_bin * steps_per_generation /
round_rows`` and token-global ones are not."""

import dataclasses
import re
from functools import partial

import pytest
import torch
from trl import GRPOConfig

from halo.trainers.grpo.rounds.microbatch_plan import MicrobatchPlan
from halo.trainers.grpo.rounds.packed_rounds import LOSS_SCALE_KEY, SLOT_IS_ACTIVE_KEY
from halo.trainers.grpo.rounds.row_order import (
    MICROBATCH_INVARIANT_LOSS_TYPES,
    ROW_MEAN_LOSS_TYPES,
    TOKEN_GLOBAL_LOSS_TYPES,
)
from tests.common.length_deal import (
    packed_host,
    plan_for,
    ragged_round,
    random_ragged_round,
    single_process_accelerator,
    stacked,
    tiny_llama,
    train_window,
    windows_close,
)

_VOCAB = 64
_ROWS, _SLOTS, _BUDGET = 16, 4, 40
# TRL's loss types that read no micro-batch's composition; bnpo reads it and vespo is refused at construction.
_ADMITTED = ("grpo", "sapo", "dr_grpo", "dapo", "cispo", "luspo")


def _round() -> dict:
    return random_ragged_round(_ROWS, _VOCAB, 9)[0]


def _plan(batch: dict):
    plan = plan_for(batch, _BUDGET, _SLOTS, _ROWS)
    assert plan.num_bins < _SLOTS and plan.rows_per_bin != _ROWS // _SLOTS, "the geometry must differ from the legacy"
    return plan


def _legacy(batch: dict, loss_type: str, iterations: int) -> tuple[float, list[torch.Tensor]]:
    host = packed_host(
        tiny_llama(_VOCAB, 0),
        slots=_SLOTS,
        iterations=iterations,
        loss_type=loss_type,
        accelerator=single_process_accelerator(),
    )
    host._packs_microbatches = False
    return train_window(host, batch)


def _packed(batch: dict, loss_type: str, iterations: int, *, scaled: bool = True):
    host = packed_host(
        tiny_llama(_VOCAB, 0),
        slots=_SLOTS,
        iterations=iterations,
        loss_type=loss_type,
        accelerator=single_process_accelerator(),
    )
    if not scaled:
        host._scale_packed_loss = lambda loss, inputs: loss
    return train_window(host, batch, _plan(batch))


_close = partial(windows_close, rel=1e-5, grad_rtol=1e-4)


@pytest.mark.parametrize("iterations", [1, 2])
@pytest.mark.parametrize("loss_type", _ADMITTED)
def test_a_packed_window_sums_to_the_legacy_window(loss_type, iterations):
    batch = _round()
    legacy = _legacy(batch, loss_type, iterations)
    assert abs(legacy[0]) > 1e-4, "a vanishing loss compares nothing"
    assert _close(_packed(batch, loss_type, iterations), legacy)


@pytest.mark.parametrize("loss_type", _ADMITTED)
def test_without_the_rescale_only_the_token_global_losses_survive_packing(loss_type):
    """Negative control: the packed loss with the scale dropped, and with ``gradient_accumulation_steps`` read in
    place of ``steps_per_generation``, equals the legacy window only where the loss reads no row count."""
    iterations = 2
    batch = _round()
    legacy = _legacy(batch, loss_type, iterations)
    raw = _packed(batch, loss_type, iterations, scaled=False)
    rows, ga = _plan(batch).rows_per_bin, _SLOTS * iterations
    if loss_type in TOKEN_GLOBAL_LOSS_TYPES:
        assert _close(raw, legacy)
        return
    assert not _close(raw, legacy)
    exact = rows * _SLOTS / _ROWS
    assert _close((raw[0] * exact, [g * exact for g in raw[1]]), legacy)
    off = rows * ga / _ROWS
    assert not _close((raw[0] * off, [g * off for g in raw[1]]), legacy), "num_iterations would multiply the gradient"


def test_bnpos_loss_reads_which_rows_share_a_bin():
    """Why bnpo is refused: its legacy window changes with the rows' grouping, packed or not."""
    batch = _round()
    legacy = _legacy(batch, "bnpo", 1)
    packed = _packed(batch, "bnpo", 1, scaled=False)
    assert abs(packed[0] - legacy[0]) > 1e-3 * abs(legacy[0])


def test_the_loss_type_sets_partition_what_the_trainer_admits():
    assert not set(ROW_MEAN_LOSS_TYPES) & set(TOKEN_GLOBAL_LOSS_TYPES)
    assert set(MICROBATCH_INVARIANT_LOSS_TYPES) == set(ROW_MEAN_LOSS_TYPES) | set(TOKEN_GLOBAL_LOSS_TYPES)
    help_text = next(f for f in dataclasses.fields(GRPOConfig) if f.name == "loss_type").metadata["help"]
    declared = re.findall(r"'(\w+)'", help_text.split("Supported values are")[1].split(". ")[0])
    assert set(declared) - set(MICROBATCH_INVARIANT_LOSS_TYPES) == {"bnpo", "vespo"}, (
        "a loss type TRL added is neither admitted nor refused for packing: classify it as row-mean or token-global"
    )
    assert set(ROW_MEAN_LOSS_TYPES) | set(TOKEN_GLOBAL_LOSS_TYPES) == set(_ADMITTED)


def test_the_view_a_micro_step_trains_on_holds_each_row_once_and_inert_filler():
    batch = _round() | {"row_id": torch.arange(1, _ROWS + 1)}
    host = packed_host(tiny_llama(_VOCAB, 0), slots=_SLOTS, loss_type="grpo", accelerator=single_process_accelerator())
    plan = _plan(batch)
    host._generate_and_score_completions = lambda _inputs: host._lay_out_packed_round(dict(batch), plan)
    host._step, host._buffered_inputs = 0, None
    seen, idle = [], 0
    for _ in range(_SLOTS):
        view = host._prepare_inputs({})
        host._step += 1
        if view[SLOT_IS_ACTIVE_KEY] is False:
            idle += 1
            assert set(view) == {SLOT_IS_ACTIVE_KEY}
            continue
        assert view["advantages"].shape == (plan.rows_per_bin,)
        assert view[LOSS_SCALE_KEY] == pytest.approx(plan.rows_per_bin * _SLOTS / _ROWS)
        filler = view["row_id"] == 0
        seen += view["row_id"][~filler].tolist()
        assert not view["completion_mask"][filler].any() and not view["tool_mask"][filler].any()
        assert (view["prompt_mask"][filler].sum(1) == 1).all() and view["prompt_mask"][filler][:, -1].all()
        assert (view["importance_sampling_ratio"][filler] == 1).all() and not view["advantages"][filler].any()
        assert (view["completion_ids"][filler] == host.pad_token_id).all()
        for key in ("advantages", "completion_ids", "importance_sampling_ratio"):
            rows = view["row_id"][~filler] - 1
            assert torch.equal(view[key][~filler], batch[key][rows]), f"{key} left its row"
    assert idle == _SLOTS - plan.num_bins and sorted(seen) == list(range(1, _ROWS + 1))


def _slot_window_host():
    """A host and a four-row round whose last slot holds one row under a three-row view."""
    host = packed_host(tiny_llama(_VOCAB, 0), slots=2, loss_type="grpo", accelerator=single_process_accelerator())
    batch = ragged_round([5, 3, 6, 4], [4, 6, 2, 5], vocab=_VOCAB, seed=3)
    return host, batch, MicrobatchPlan(((1, 2, 3), (0,)), 3, 2, 4)


def _scores(host, batch: dict) -> torch.Tensor:
    ids, mask, keep = stacked(batch)
    with torch.no_grad():
        return host._get_per_token_logps_and_entropies(host.model, ids, mask, keep, compute_entropy=False)[0]


def test_a_scoring_call_after_a_slots_loss_scores_every_row_it_is_handed():
    """The next round's no-grad passes run on the same trainer: a call as wide as the last slot's view must not be
    narrowed to that slot's one row."""
    host, batch, plan = _slot_window_host()
    three_rows = {
        key: value[:3] if isinstance(value, torch.Tensor) and value.dim() else value for key, value in batch.items()
    }
    want = _scores(host, three_rows)
    assert (want[:, 0] != 0).all()
    train_window(host, batch, plan)
    torch.testing.assert_close(_scores(host, three_rows), want)


def test_a_scoring_call_inside_a_slots_loss_over_another_row_count_raises():
    host, batch, plan = _slot_window_host()
    scorer = type(host)._get_per_token_logps_and_entropies
    host._get_per_token_logps_and_entropies = lambda model, ids, mask, keep, **kw: scorer(
        host, model, ids[:-1], mask[:-1], keep, **kw
    )
    with pytest.raises(RuntimeError, match="holds 2 rows, not the slot's 3"):
        train_window(host, batch, plan)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
