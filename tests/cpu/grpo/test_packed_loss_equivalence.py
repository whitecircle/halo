#!/usr/bin/env python
"""TRL's real loss over packed micro-batches (bins of unequal row counts, leading no-op slots) sums to the legacy
one-row-per-chunk window for every admitted loss type, because row-mean losses are rescaled by a slot's ``rows *
steps_per_generation / round_rows`` and token-global ones are not."""

import dataclasses
import re
from functools import partial

import pytest
import torch
from trl import GRPOConfig

from halo.trainers.grpo.rounds.packed_rounds import LOSS_SCALE_KEY, SLOT_IS_ACTIVE_KEY
from halo.trainers.grpo.rounds.row_order import (
    MICROBATCH_INVARIANT_LOSS_TYPES,
    ROW_MEAN_LOSS_TYPES,
    TOKEN_GLOBAL_LOSS_TYPES,
)
from tests.common.length_deal import (
    packed_host,
    plan_for,
    random_ragged_round,
    single_process_accelerator,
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


def _packed(batch: dict, loss_type: str, iterations: int, *, rescale: float | None = 1.0):
    """``rescale`` multiplies the trainer's own loss scale; ``None`` drops the scale."""
    host = packed_host(
        tiny_llama(_VOCAB, 0),
        slots=_SLOTS,
        iterations=iterations,
        loss_type=loss_type,
        accelerator=single_process_accelerator(),
    )
    scale_packed_loss = host._scale_packed_loss
    host._scale_packed_loss = (
        lambda loss, inputs: loss if rescale is None else scale_packed_loss(loss, inputs) * rescale
    )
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
    raw = _packed(batch, loss_type, iterations, rescale=None)
    if loss_type in TOKEN_GLOBAL_LOSS_TYPES:
        assert _close(raw, legacy)
        return
    assert not _close(raw, legacy)
    off = _packed(batch, loss_type, iterations, rescale=iterations)
    assert not _close(off, legacy), "num_iterations would multiply the gradient"


def test_bnpos_loss_reads_which_rows_share_a_bin():
    """Why bnpo is refused: its legacy window changes with the rows' grouping, packed or not."""
    batch = _round()
    legacy = _legacy(batch, "bnpo", 1)
    packed = _packed(batch, "bnpo", 1, rescale=None)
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


def test_the_view_a_micro_step_trains_on_holds_its_bins_rows_and_no_filler():
    batch = _round() | {"row_id": torch.arange(_ROWS)}
    host = packed_host(tiny_llama(_VOCAB, 0), slots=_SLOTS, loss_type="grpo", accelerator=single_process_accelerator())
    plan = _plan(batch)
    assert len(set(plan.bin_sizes)) > 1, "bins of one size never show a slot padded to the widest"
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
        rows = view["row_id"]
        seen.append(tuple(rows.tolist()))
        assert view[LOSS_SCALE_KEY] == pytest.approx(len(rows) * _SLOTS / _ROWS)
        for key in ("advantages", "completion_ids", "completion_mask", "prompt_mask", "importance_sampling_ratio"):
            assert torch.equal(view[key], batch[key][rows]), f"{key} left its row"
    assert idle == _SLOTS - plan.num_bins and tuple(seen) == plan.bins


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
