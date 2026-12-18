#!/usr/bin/env python
"""Routing replay through the whole tiny text towers of Qwen3.8-Flash-Next and Qwen4, loaded as a run loads them (the
family patches, the host n-gram table) under EP layers at one rank: a recorded selection replays the forward bit for
bit at the tokens it routed, a forced one is what the forward dispatches and still trains the router, and a reentrant
recompute replays the slice its forward consumed."""

import pytest
import torch

from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.models.gradient_checkpointing import install_recompute_scopes
from halo.trainers.grpo.environmental.routing_replay import build_routing_replay_injector
from tests.common.parallelism import single_process_ep_config
from tests.common.qwen4_exp import (
    build_tiny_qwen4_exp_checkpoint,
    load_host_table_model,
    packed_markers,
    packed_positions,
)
from tests.common.routing import dense_rows
from tests.common.tiny_models import TINY_MOE_FAMILIES

FAMILIES = ("qwen4_exp_text", "qwen4_moe_text")
# Past either tiny family's QSA budget plus a block, so the rows hold queries whose key blocks are a choice.
LENGTH = 48
PADDING = 11
DOCUMENTS = (19, 29)
# A reentrant recompute reorders no reduction on the CPU, so the two backwards agree to fp32 rounding of the sums.
TOLERANCE = 1e-6


@pytest.fixture(scope="module", params=FAMILIES)
def checkpoint(request, tmp_path_factory) -> str:
    directory = str(tmp_path_factory.mktemp(request.param))
    build_tiny_qwen4_exp_checkpoint(directory, family=TINY_MOE_FAMILIES[request.param])
    return directory


def _load(checkpoint: str, *, checkpointed: bool = False) -> torch.nn.Module:
    """The run's load in fp32 with live norms (the stock ``1 + weight`` zero init would hide a skipped one), EP layers
    over every block."""
    model = load_host_table_model(checkpoint)
    torch.manual_seed(0)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "norm" in name:
                parameter.normal_(std=0.3)
    apply_ep_layers(model, single_process_ep_config())
    if checkpointed:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
        assert install_recompute_scopes(model) > 0
    return model.train()


def _rows(model, kind: str) -> dict[str, torch.Tensor]:
    """``padded``: two rows, the second right-padded; ``packed``: one row of two documents with its segment markers."""
    vocab = model.config.vocab_size
    if kind == "packed":
        ids = torch.randint(2, vocab, (1, sum(DOCUMENTS)), generator=torch.Generator().manual_seed(1))
        positions = packed_positions([list(DOCUMENTS)])
        return {"input_ids": ids, "position_ids": positions, **packed_markers(model.config, positions)}
    ids = torch.randint(2, vocab, (2, LENGTH), generator=torch.Generator().manual_seed(1))
    mask = torch.ones_like(ids)
    mask[1, -PADDING:] = 0
    return {"input_ids": ids, "attention_mask": mask}


def _recorded(model, injector, batch) -> tuple[torch.Tensor, torch.Tensor]:
    """``(logits, mask)`` of a no-grad pass, as the recompute pass that R2 pins the update to records them."""
    with injector.capture(*batch["input_ids"].shape) as captured, torch.no_grad():
        logits = model(**batch, use_cache=False).logits
    return logits, dense_rows(captured[0])


def _misplaced(mask: torch.Tensor) -> torch.Tensor:
    """Every token forced onto its predecessor's selection, the first of each row left natural."""
    shifted = torch.full_like(mask, -1)
    shifted[:, 1:] = mask[:, :-1]
    return shifted


@pytest.mark.parametrize("kind", ["padded", "packed"])
def test_a_recorded_selection_replays_the_forward_bit_for_bit(checkpoint, kind):
    model = _load(checkpoint)
    injector = build_routing_replay_injector(model)
    batch = _rows(model, kind)
    expected, mask = _recorded(model, injector, batch)

    assert injector.num_ep_layers == model.config.num_hidden_layers, "a decoder layer's block holds no EP layer"
    assert mask.shape == (*batch["input_ids"].shape, model.config.num_hidden_layers, model.config.num_experts_per_tok)
    assert (mask >= 0).all() and (mask < model.config.num_experts).all()
    injector.arm(mask)
    try:
        replayed = model(**batch, use_cache=False).logits
    finally:
        injector.disarm()
    assert torch.equal(replayed, expected)
    assert injector.drain_flip_rate() == 0.0


def _edited(batch: dict[str, torch.Tensor], position: int, vocab: int) -> dict[str, torch.Tensor]:
    """``batch`` with the first row's token at ``position`` moved to another id above the two special ones."""
    ids = batch["input_ids"].clone()
    ids[0, position] = 2 + (ids[0, position] - 1) % (vocab - 2)
    return {**batch, "input_ids": ids}


@pytest.mark.parametrize("kind", ["padded", "packed"])
def test_a_captured_row_holds_the_routing_of_the_token_at_its_position(checkpoint, kind):
    """``rollout`` arms the engine's rows in the batch's row-major token order, which a replay of the trainer's own
    capture cannot check: both would follow any order the layers see. Editing the last token of a document moves the
    routing at that token and nowhere else."""
    model = _load(checkpoint)
    injector = build_routing_replay_injector(model)
    batch = _rows(model, kind)
    position = DOCUMENTS[0] - 1 if kind == "packed" else LENGTH - 1
    _, before = _recorded(model, injector, batch)
    _, after = _recorded(model, injector, _edited(batch, position, model.config.vocab_size))

    moved = (before != after).flatten(2).any(dim=-1)
    assert moved[0, position], "editing a token left its own routing where it was"
    moved[0, position] = False
    assert not moved.any(), f"routing moved at tokens the edit cannot reach: {moved.nonzero().tolist()}"


def test_a_forced_selection_is_dispatched_and_trains_the_router(checkpoint):
    model = _load(checkpoint)
    injector = build_routing_replay_injector(model)
    batch = _rows(model, "padded")
    natural, mask = _recorded(model, injector, batch)
    forced = _misplaced(mask)

    injector.arm(forced)
    try:
        with injector.capture(*batch["input_ids"].shape) as captured:
            logits = model(**batch, use_cache=False).logits
        logits.float().square().mean().backward()
    finally:
        injector.disarm()

    dispatched = dense_rows(captured[0])
    replayed = forced[:, :, 0, 0] >= 0
    assert torch.equal(dispatched[replayed], forced[replayed]), "the forward dispatched other experts than forced"
    assert torch.equal(dispatched[~replayed], mask[~replayed]), "an unforced token left its natural selection"
    assert injector.drain_flip_rate() > 0.5
    assert (logits.detach() - natural).abs().max() > 1e-2, "the forced selection left the logits where they were"
    silent = [name for name, layer in named_ep_layers(model) if not layer.gate.weight.grad.any()]
    assert not silent, f"routers with no gradient under replay: {silent}"


def _replayed_step(model, batch, forced: torch.Tensor) -> dict[str, torch.Tensor]:
    injector = build_routing_replay_injector(model)
    injector.arm(forced)
    try:
        model(**batch, use_cache=False).logits.float().square().mean().backward()
    finally:
        injector.disarm()
    return {name: parameter.grad for name, parameter in model.named_parameters() if parameter.grad is not None}


def test_a_reentrant_recompute_replays_the_slice_its_forward_consumed(checkpoint):
    plain_model = _load(checkpoint)
    batch = _rows(plain_model, "packed")
    _, mask = _recorded(plain_model, build_routing_replay_injector(plain_model), batch)
    forced = _misplaced(mask)

    plain = _replayed_step(plain_model, batch, forced)
    checkpointed = _replayed_step(_load(checkpoint, checkpointed=True), batch, forced)
    assert checkpointed.keys() == plain.keys()
    for name, gradient in plain.items():
        scale = gradient.abs().max().clamp_min(1.0)
        assert ((checkpointed[name] - gradient).abs().max() / scale) <= TOLERANCE, name


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
