#!/usr/bin/env python
"""Gradient-checkpoint recompute replays EP's dispatch and combine through a live dispatcher. A second dispatch
reuses the buffer the backward node names and corrupts gradients silently. A looped layer (Inkling-2-Mini) calls its
block once per pass, each call its own frame, which the backward replays once."""

import re
import weakref
from collections import defaultdict
from types import SimpleNamespace

import pytest
import torch

from halo.distributed.expert_parallel.deepep import dispatcher as ep_dispatcher
from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase, named_ep_layers
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.models.gradient_checkpointing import active_recompute_scope, enable_scoped_gradient_checkpointing
from halo.models.introspection.loops import module_calls
from halo.models.moe.family_specs import find_moe_family_spec
from tests.common.ep_stubs import LoopbackBackend
from tests.common.parallelism import single_process_ep_config
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

BATCH, SEQ = 2, 8
CHECKPOINT_MODES = {"reentrant": True, "non_reentrant": False}
CHECKPOINTED_FAMILIES = tuple(
    name for name in TINY_MOE_FAMILIES if find_moe_family_spec(name).supports_gradient_checkpointing
)


@pytest.fixture(autouse=True)
def loopback_transport(monkeypatch):
    """DeepEP's index dtype without the native extension."""
    monkeypatch.setattr(ep_dispatcher, "deep_ep", lambda: SimpleNamespace(topk_idx_t=torch.int64))
    monkeypatch.setattr(ep_dispatcher, "_live_dispatchers", weakref.WeakValueDictionary())


def _live_model(name: str, log: list, *, use_reentrant: bool | None) -> torch.nn.Module:
    """``use_reentrant=None`` is unchecked."""
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[name]).train()
    apply_ep_layers(model, single_process_ep_config())
    layers = named_ep_layers(model)
    assert layers, f"{name}: the EP patch wrapped no MoE block"
    for _, layer in layers:
        layer.dispatcher._noop = False
        layer.dispatcher.backend = LoopbackBackend(layer.dispatcher, log)
    if use_reentrant is not None:
        enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": use_reentrant})
    return model


def _microbatch(model: torch.nn.Module, seed: int) -> torch.Tensor:
    vocab_size = model.get_input_embeddings().num_embeddings
    return torch.randint(0, vocab_size, (BATCH, SEQ), generator=torch.Generator().manual_seed(seed))


def _loss(model: torch.nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
    """Uncached, as a checkpointed forward runs: a cache-building reference takes another path, whose gradients
    differ in rounding where a layer convolves its cached state (Flash-Next's PLE conv)."""
    return model(input_ids=input_ids, use_cache=False).logits.float().square().mean()


def _ops_by_layer(model: torch.nn.Module, log: list) -> dict[str, list[tuple[str, str]]]:
    path_of = {layer.dispatcher: path for path, layer in named_ep_layers(model)}
    ops = {path: [] for path in path_of.values()}
    for op, dispatcher, handle in log:
        ops[path_of[dispatcher]].append((op, handle))
    return ops


def _record_passes(model: torch.nn.Module) -> dict[str, list]:
    """``(checkpoint scope, is recompute)`` of every forward pass."""
    passes = defaultdict(list)
    for path, layer in named_ep_layers(model):

        def record(_module, _args, path=path):
            scope = active_recompute_scope()
            passes[path].append((scope, scope is not None and scope.is_recompute))

        layer.register_forward_pre_hook(record)
    return passes


# Inkling 2's attention residuals sum each layer's gradient into every earlier block; a reentrant backward runs one
# nested backward per layer, which orders those sums differently, so its gradients agree to rounding, not bitwise.
_ROUNDING_UNDER_REENTRANT = {"inkling2_text", "inkling2_loop_text"}


def _calls(model: torch.nn.Module) -> dict[str, int]:
    """Each EP layer's block calls per forward: one, or a looped layer's passes."""
    calls = module_calls(model)
    return {path: calls.get(id(layer), 1) for path, layer in named_ep_layers(model)}


def _assert_replayed(ops: list, path: str, calls: int, microbatches: int = 1) -> list[str]:
    """Every call dispatches and combines in the forward, in order, each under its own handle; the backward runs each
    microbatch's calls whole, before the next's, each call's combine backward then its dispatch backward. Returns the
    forward handles."""
    total = calls * microbatches
    forward, backward = ops[: 2 * total], ops[2 * total :]
    handles = [handle for _, handle in forward[::2]]
    assert forward == [op for handle in handles for op in (("dispatch_forward", handle), ("combine_forward", handle))]
    assert len(set(handles)) == total, path
    backward_handles = [handle for _, handle in backward[::2]]
    assert backward == [
        op for handle in backward_handles for op in (("combine_backward", handle), ("dispatch_backward", handle))
    ], path
    for start in range(0, total, calls):
        assert sorted(backward_handles[start : start + calls]) == sorted(handles[start : start + calls]), path
    return handles


def _assert_same_gradients(model: torch.nn.Module, reference: torch.nn.Module, *, exact: bool = True) -> None:
    for (name, param), (_, expected) in zip(model.named_parameters(), reference.named_parameters(), strict=True):
        assert (param.grad is None) == (expected.grad is None), name
        if param.grad is None:
            continue
        if exact:
            assert torch.equal(param.grad, expected.grad), name
        else:
            torch.testing.assert_close(param.grad, expected.grad, rtol=0, atol=2e-6 * expected.grad.abs().max().item())
    for path, layer in named_ep_layers(model):
        ungraded = [name for name, param in layer.expert_named_params() if param.grad is None]
        assert not ungraded, f"{path}: no gradient reached the experts {ungraded}"


@pytest.mark.parametrize("mode", CHECKPOINT_MODES)
@pytest.mark.parametrize("name", CHECKPOINTED_FAMILIES)
def test_the_recompute_replays_the_forwards_dispatch_and_combine(name, mode):
    log = []
    model = _live_model(name, log, use_reentrant=CHECKPOINT_MODES[mode])
    reference = _live_model(name, [], use_reentrant=None)
    passes = _record_passes(model)
    input_ids = _microbatch(model, seed=1)
    _loss(model, input_ids).backward()
    _loss(reference, input_ids).backward()

    calls = _calls(model)
    for path, ops in _ops_by_layer(model, log).items():
        _assert_replayed(ops, path, calls[path])
        originals, replays = passes[path][: calls[path]], passes[path][calls[path] :]
        assert all(scope is not None and not recompute for scope, recompute in originals), path
        assert len(replays) == calls[path] and all(recompute for _, recompute in replays), path
        # Each call's recompute runs in that call's own scope.
        assert sorted(id(scope) for scope, _ in replays) == sorted(id(scope) for scope, _ in originals), path
        assert len({id(scope) for scope, _ in originals}) == calls[path], path
    _assert_same_gradients(model, reference, exact=not (name in _ROUNDING_UNDER_REENTRANT and mode == "reentrant"))


@pytest.mark.parametrize("mode", CHECKPOINT_MODES)
@pytest.mark.parametrize("name", CHECKPOINTED_FAMILIES)
def test_the_recompute_replays_the_forwards_receive_counts(name, mode, monkeypatch):
    """The grouped sort sizes its compaction off these host-side counts."""
    model = _live_model(name, [], use_reentrant=CHECKPOINT_MODES[mode])
    seen = defaultdict(list)
    compute = EPMoELayerBase._compute_experts

    def spy(self, tokens, experts, weights, output_dtype, *, recv_counts):
        seen[id(self)].append(recv_counts)
        return compute(self, tokens, experts, weights, output_dtype, recv_counts=recv_counts)

    monkeypatch.setattr(EPMoELayerBase, "_compute_experts", spy)
    _loss(model, _microbatch(model, seed=1)).backward()

    calls = _calls(model)
    for path, layer in named_ep_layers(model):
        reported = layer.dispatcher.backend.counts
        assert len(reported) == calls[path] and all(sum(counts) > 0 for counts in reported), path
        forwards, recomputes = seen[id(layer)][: calls[path]], seen[id(layer)][calls[path] :]
        assert all(forward is counts for forward, counts in zip(forwards, reported, strict=True)), path
        assert sorted(map(id, recomputes)) == sorted(map(id, reported)), path


@pytest.mark.parametrize("mode", CHECKPOINT_MODES)
@pytest.mark.parametrize("name", CHECKPOINTED_FAMILIES)
def test_microbatches_in_flight_replay_their_own_frames(name, mode):
    log = []
    model = _live_model(name, log, use_reentrant=CHECKPOINT_MODES[mode])
    reference = _live_model(name, [], use_reentrant=None)
    microbatches = [_microbatch(model, seed) for seed in (1, 2)]
    losses = [_loss(model, input_ids) for input_ids in microbatches]
    for loss in losses:
        loss.backward()
    for input_ids in microbatches:
        _loss(reference, input_ids).backward()

    calls = _calls(model)
    for path, ops in _ops_by_layer(model, log).items():
        _assert_replayed(ops, path, calls[path], microbatches=2)
    _assert_same_gradients(model, reference, exact=not (name in _ROUNDING_UNDER_REENTRANT and mode == "reentrant"))


@pytest.mark.parametrize("mode", CHECKPOINT_MODES)
@pytest.mark.parametrize("name", CHECKPOINTED_FAMILIES)
def test_checkpointing_without_the_ep_scopes_raises_naming_the_family(name, mode):
    model = _live_model(name, [], use_reentrant=None)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": CHECKPOINT_MODES[mode]})
    (family_class,) = {type(layer).__name__ for _, layer in named_ep_layers(model)}
    with pytest.raises(RuntimeError, match=re.escape(f"{family_class}: training forward inside backward")):
        _loss(model, _microbatch(model, seed=1)).backward()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
