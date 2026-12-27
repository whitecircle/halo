"""Build-time check that a finished request stores the recurrent state of the depth it names.

Drives the installed decode bookkeeping through the overlap loop's launch orders on both buffer strategies and asserts that
a finish picks the slot written at the last boundary. Only this image has sglang, so the image build is the one gate.

    python3 verify_decode_checkpoint_slot.py
"""

from array import array
from itertools import chain, combinations
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
from sglang.srt.managers.scheduler_components.batch_result_processor import SchedulerBatchResultProcessor
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool
from sglang.srt.mem_cache.unified_cache.components.mamba import MambaComponent
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams

INTERVAL = 4
LAST_DEPTH = 3 * INTERVAL
STOP, TOKEN = 9, 5


class _Allocator:
    def __init__(self):
        self.free_slots = [6, 5, 4, 3, 2, 1]

    def alloc(self, n: int) -> torch.Tensor:
        return torch.tensor([self.free_slots.pop() for _ in range(n)])

    def free(self, slots: torch.Tensor) -> None:
        self.free_slots.extend(slots.tolist())


class _Pool(HybridReqToTokenPool):
    """The installed slot bookkeeping over three slots per request, with no device state behind it."""

    def __init__(self, lazy: bool):
        self.mamba_ping_pong_track_buffer_size = 2
        self.mamba_initial_tracking_slots = 1 if lazy else 2
        self.enable_mamba_extra_buffer_lazy = lazy
        self.mamba_allocator = _Allocator()
        self.req_index_to_mamba_ping_pong_track_buffer_mapping = torch.full((2, 2), -1)


def _processor(tree_cache) -> SchedulerBatchResultProcessor:
    return SchedulerBatchResultProcessor(
        is_generation=True,
        disaggregation_mode=None,
        enable_overlap=True,
        enable_overlap_mlx=False,
        model_config=SimpleNamespace(think_end_ids=None),
        token_to_kv_pool_allocator=MagicMock(),
        tree_cache=tree_cache,
        hisparse_coordinator=None,
        beam_coordinator=MagicMock(),
        req_to_token_pool=None,
        decode_offload_manager=None,
        metrics_collector=None,
        metrics_reporter=MagicMock(num_generated_tokens=0, forward_ct_decode=0),
        draft_worker=None,
        model_worker=MagicMock(),
        logprob_result_processor=None,
        output_streamer=MagicMock(),
        abort_request=MagicMock(),
    )


def _start(prompt_lens: list[int], pool: _Pool, tree_cache) -> ScheduleBatch:
    """The running batch of requests whose prefills sampled their first tokens."""
    reqs = []
    for row, prompt_len in enumerate(prompt_lens):
        params = SamplingParams(max_new_tokens=1000, stop_token_ids=[STOP])
        params.normalize(None)
        req = Req(f"req{row}", "", array("q", [TOKEN] * prompt_len), params, vocab_size=128)
        req.output_ids.append(TOKEN)
        req.kv.kv_committed_len = prompt_len
        req.kv.req_pool_idx = row
        pool._alloc_ping_pong_buffer(req)
        pool.set_mamba_ping_pong_slot(req, 0, req.kv.mamba_ping_pong_track_buffer[0].clone())
        reqs.append(req)

    batch = ScheduleBatch(reqs=reqs)
    batch.tree_cache, batch.req_to_token_pool, batch.device = tree_cache, pool, "cpu"
    batch.model_config = SimpleNamespace(is_encoder_decoder=False)
    batch.enable_overlap = True
    batch.spec_algorithm = SimpleNamespace(is_none=lambda: True)
    batch.sampling_info = SimpleNamespace(penalizer_orchestrator=SimpleNamespace(is_required=False))
    batch.req_pool_indices = torch.tensor(range(len(reqs)))
    batch.seq_lens = torch.tensor(prompt_lens)
    batch.seq_lens_cpu = torch.tensor(prompt_lens)
    batch.orig_seq_lens = torch.tensor(prompt_lens, dtype=torch.int32)
    return batch


def _stored(lazy: bool, prompt_len: int, stop_depth: int, prefills: frozenset[int]) -> tuple[int, int | None] | None:
    """(depth named, depth written) of the state a request stopping on ``stop_depth``'s token stores, or None. The row
    before it holds a request at another depth, which never stops.

    A prefill launched after the decode at a depth in ``prefills`` has that decode's result read before the next one is
    launched; otherwise the next decode is in flight by then.
    """
    pool = _Pool(lazy)
    tree_cache = SimpleNamespace(page_size=INTERVAL)
    batch = _start([prompt_len + 1, prompt_len], pool, tree_cache)
    req = batch.reqs[1]
    processor = _processor(tree_cache)
    written: dict[int, int] = {}
    stored = []

    def release(req: Req, tree_cache, *, checkpoint: bool) -> None:
        component = SimpleNamespace(cache=SimpleNamespace(req_to_token_pool=pool))
        picked = MambaComponent._select_finished_checkpoint(component, req, req.owned_kv_len()) if checkpoint else None
        if picked is not None and picked[0] > 0:
            named, position = picked
            stored.append((named, written.get(int(req.kv.mamba_ping_pong_track_buffer[position]))))

    def read_result(launched: ScheduleBatch, depth: int) -> None:
        result = GenerationBatchResult(
            logits_output=SimpleNamespace(hidden_states=None, customized_info=None, sampling_mask_output=None),
            next_token_ids=[TOKEN, STOP if depth == stop_depth else TOKEN],
            speculative_num_draft_tokens=0,
        )
        processor.process_batch_result_decode(launched, result)

    with patch(f"{SchedulerBatchResultProcessor.__module__}.release_kv_cache", side_effect=release):
        pending = None
        for depth in range(prompt_len + 1, stop_depth + 2):
            batch.prepare_for_decode()
            if batch.mamba_track_mask_cpu[1]:
                written[int(batch.mamba_track_indices[1])] = depth
            if pending is not None:
                read_result(*pending)
            pending = (batch.copy(), depth)
            if depth in prefills:
                read_result(*pending)
                pending = None
            if req.finished():
                return stored[0] if stored else None
    raise SystemExit(f"the request never stopped at depth {stop_depth}")


_tensor = torch.tensor


def _unpinned_tensor(*args, pin_memory: bool = False, **kwargs) -> torch.Tensor:
    """The build has no GPU driver, which pinning needs."""
    return _tensor(*args, **kwargs)


def _allocate_kv(batch: ScheduleBatch, token_per_req: int) -> torch.Tensor:
    for req in batch.reqs:
        req.kv.kv_committed_len += token_per_req
    return torch.zeros(len(batch.reqs), dtype=torch.long)


def main() -> None:
    depths = range(2, LAST_DEPTH + 1)
    schedules = [frozenset(c) for c in chain.from_iterable(combinations(depths, n) for n in range(3))]
    ran = 0
    for strategy in ("extra_buffer", "extra_buffer_lazy"):
        with (
            get_context().override_server_args(
                mamba_radix_cache_strategy=strategy,
                mamba_track_interval=INTERVAL,
                _mamba_cache_chunk_size=INTERVAL,
            ),
            patch(f"{ScheduleBatch.__module__}.alloc_for_decode", side_effect=_allocate_kv),
            patch.object(torch, "tensor", _unpinned_tensor),
            patch.object(torch.Tensor, "pin_memory", lambda tensor: tensor),
        ):
            for prompt_len in range(1, INTERVAL + 1):
                for stop_depth in range(prompt_len + 1, LAST_DEPTH + 1):
                    boundary = stop_depth // INTERVAL * INTERVAL
                    expected = (boundary, boundary) if boundary > prompt_len else None
                    for prefills in schedules:
                        if prefills and max(prefills) > stop_depth:
                            continue
                        stored = _stored(strategy.endswith("lazy"), prompt_len, stop_depth, prefills)
                        ran += 1
                        if stored != expected:
                            raise SystemExit(
                                f"{strategy}: a {prompt_len}-token prompt stopped at depth {stop_depth}, prefills after "
                                f"{sorted(prefills)}, stores (depth named, depth written) {stored}, expected {expected}"
                            )
    print(f"decode checkpoint slot: OK ({ran} overlap schedules store the state of the depth they name)")


if __name__ == "__main__":
    main()
