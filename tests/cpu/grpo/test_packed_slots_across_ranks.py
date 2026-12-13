#!/usr/bin/env python
"""Two ranks whose packed bins hold different row counts, one of them empty, train a window through the trainer's
``compute_loss`` and TRL's loss: TRL gathers a per-row tensor on every micro-step, which needs one length on every
rank, while each rank's forward carries its bin's rows only."""

import datetime

import pytest
import torch
import torch.distributed as dist

import halo.trainers.grpo.logprob_scoring as logprob_scoring
from halo.trainers.grpo.rounds.microbatch_plan import MicrobatchPlan
from tests.common.gloo import run_gloo_ranks
from tests.common.length_deal import packed_host, ragged_round, tiny_llama, train_window, world_accelerator

_VOCAB, _SLOTS, _ROWS_PER_BIN = 64, 2, 3
# Rank 0 pads its first slot with two filler rows; rank 1 holds no row for the second and forwards an inert one.
_BINS = (((0,), (1, 2, 3)), ((0, 1, 2), ()))


def _window(rank: int, loss_type: str) -> None:
    bins = _BINS[rank]
    rows = sum(len(bin_rows) for bin_rows in bins)
    batch = ragged_round([5, 3, 6, 4][:rows], [4, 6, 2, 5][:rows], vocab=_VOCAB, seed=rank)
    host = packed_host(tiny_llama(_VOCAB, 0), slots=_SLOTS, loss_type=loss_type, accelerator=world_accelerator())
    gathered, carried = [], []
    gather, build = host.accelerator.gather, logprob_scoring.build_packed_rows

    def recording_gather(tensor):
        gathered.append(tuple(tensor.shape))
        return gather(tensor)

    def recording_build(input_ids, *args):
        carried.append(input_ids.size(0))
        return build(input_ids, *args)

    host.accelerator.gather, logprob_scoring.build_packed_rows = recording_gather, recording_build
    loss, grads = train_window(host, batch, MicrobatchPlan(bins, _ROWS_PER_BIN, _SLOTS, rows))
    assert carried == [max(len(bin_rows), 1) for bin_rows in bins], "a slot forwards its bin's rows, or one inert row"
    assert (_ROWS_PER_BIN,) in gathered and all(shape in ((), (_ROWS_PER_BIN,)) for shape in gathered), gathered
    assert torch.isfinite(torch.tensor(loss)) and all(torch.isfinite(grad).all() for grad in grads)
    assert any(grad.abs().sum() > 0 for grad in grads)
    dist.barrier()


@pytest.mark.parametrize("loss_type", ["grpo", "dapo"])
def test_ranks_with_unequal_bins_gather_per_row_tensors_of_one_length(loss_type):
    run_gloo_ranks(_window, 2, loss_type, pg_timeout=datetime.timedelta(seconds=60))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
