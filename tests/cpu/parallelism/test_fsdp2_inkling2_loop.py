#!/usr/bin/env python
"""Inkling-2-Mini under FSDP2. Each looped layer of a later pass takes its messages as an fp32 positional input in a
forward without gradient, which one process keeps fp32, so the wrap does too: a bf16 forward matches the unwrapped model
bit for bit, where the wrap's forward-input cast would round the messages at every looped layer. A ZeRO-2 unit never
pairs a looped layer with an unlooped one, and on two ranks the message read inside each reentrant checkpoint trains."""

from __future__ import annotations

import copy

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh

from halo.distributed.fsdp import (
    IdentityParamSet,
    _should_cast_forward_inputs,
    apply_fsdp2_per_layer,
    complete_fsdp2_post_backward,
    fsdp2_param_groups,
    mixed_precision_policy,
    reject_unfinished_fsdp2_backward,
)
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.introspection.loops import layer_passes
from tests.common.composite_rows import composite_model_and_rows
from tests.common.gloo import run_gloo_ranks
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages
from tests.common.tiny_models import TINY_MOE_FAMILIES, TINY_MOE_VLM_FAMILIES, tiny_family_model


@pytest.fixture(autouse=True, scope="module")
def _patched():
    apply_inkling2_patches()


@pytest.fixture
def single_rank_mesh(tmp_path):
    dist.init_process_group("gloo", rank=0, world_size=1, init_method=f"file://{tmp_path / 'pg'}")
    try:
        yield init_device_mesh("cpu", (1,))
    finally:
        dist.destroy_process_group()


def _tiny(family: str) -> torch.nn.Module:
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[family])
    excite_messages(model)
    # Values bf16 holds exactly, so FSDP2's bf16 compute copy and the one-process bf16 parameters agree.
    with torch.no_grad():
        for param in model.parameters():
            param.copy_(param.to(torch.bfloat16))
    return model.train()


def _loss(model, input_ids) -> torch.Tensor:
    return model(input_ids=input_ids, use_cache=False).logits.float().square().mean()


def _one_process_bf16(model) -> torch.nn.Module:
    """The parameters at bf16 and the buffers as they are, as FSDP2's policy casts them."""
    reference = copy.deepcopy(model)
    for param in reference.parameters():
        param.data = param.data.to(torch.bfloat16)
    return reference


@pytest.mark.parametrize(("family", "casts"), [("inkling2_text", True), ("inkling2_loop_text", False)])
def test_the_wrap_casts_inputs_unless_a_layer_takes_fp32(family, casts):
    assert _should_cast_forward_inputs(_tiny(family)) is casts


@pytest.mark.parametrize("grad", [False, True], ids=["no grad", "grad"])
@pytest.mark.parametrize("cast_forward_inputs", [None, True], ids=["as resolved", "forced cast (control)"])
def test_a_bf16_fsdp2_forward_keeps_minis_fp32_messages(single_rank_mesh, cast_forward_inputs, grad):
    """A training forward reads each looped layer's messages inside the layer, from the previous pass's states and the
    layer's query slice, which cross the layer's boundary at the run dtype. Only a forward without gradient hands fp32
    messages across it, where a cast would round them."""
    model = _tiny("inkling2_loop_text")
    input_ids = torch.randint(
        3, TINY_INKLING2_LOOP_TEXT["vocab_size"], (1, 40), generator=torch.Generator().manual_seed(1)
    )
    with torch.set_grad_enabled(grad):
        expected = _loss(_one_process_bf16(model), input_ids)

    cast = _should_cast_forward_inputs(model) if cast_forward_inputs is None else cast_forward_inputs
    policy = mixed_precision_policy(torch.bfloat16, fp32_reduce=True, cast_forward_inputs=cast)
    apply_fsdp2_per_layer(model, single_rank_mesh, policy, False, IdentityParamSet())
    with torch.set_grad_enabled(grad):
        loss = _loss(model, input_ids)

    if cast_forward_inputs is None or grad:
        assert torch.equal(loss, expected)
    else:
        assert not torch.equal(loss, expected), "premise: the cast rounds the messages"


def test_an_image_row_runs_at_bf16_with_fp32_pixels():
    """With the cast off, the root hands the vision tower the processor's fp32 pixels, as one process does."""
    torch.manual_seed(0)
    model, image_row, _ = composite_model_and_rows("inkling2_loop")
    model = _one_process_bf16(model)
    row = {key: value for key, value in image_row.items() if key != "labels"}
    assert row["pixel_values"].dtype == torch.float32
    assert torch.isfinite(model(**row, use_cache=False).logits).all()


# Blocks of three with layers 3-8 looped, so ZeRO-2's pairs [2, 3] and [8, 9] would each hold a looped and an unlooped
# layer. The release's span (6-17 in blocks of six) never splits a pair.
_STRADDLING = {
    "num_hidden_layers": 12,
    "n_layers_per_attn_res_block": 3,
    "loop_layer_index_start": 3,
    "loop_layer_index_end": 9,
}


def test_zero2_units_stop_at_the_loop_bounds_and_train(single_rank_mesh):
    """A unit gathers at its first layer and reduces after its last, which a layer called alone between them skips:
    each unit holds layers of one call count, and a ZeRO-2 step's gradients match the unwrapped model's."""
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"], overrides=_STRADDLING)
    excite_messages(model)
    model.train()
    reference = copy.deepcopy(model)
    input_ids = torch.randint(
        3, TINY_INKLING2_LOOP_TEXT["vocab_size"], (1, 40), generator=torch.Generator().manual_seed(1)
    )
    _loss(reference, input_ids).backward()

    policy = mixed_precision_policy(torch.float32, fp32_reduce=True, cast_forward_inputs=False)
    apply_fsdp2_per_layer(model, single_rank_mesh, policy, False, IdentityParamSet())
    layers = model.model.layers
    passes = layer_passes(model.config)
    units: dict[int, list[int]] = {}
    for index, layer in enumerate(layers):
        units.setdefault(id(layer._get_fsdp_state()), []).append(index)
    assert any(len(unit) == 2 for unit in units.values()), "premise: ZeRO-2 pairs the layers"
    assert all(len({passes[index] for index in unit}) == 1 for unit in units.values()), sorted(units.values())

    _loss(model, input_ids).backward()
    expected = dict(reference.named_parameters())
    for name, param in model.named_parameters():
        if expected[name].grad is None:
            assert param.grad is None, name
            continue
        assert torch.allclose(param.grad.full_tensor(), expected[name].grad, rtol=1e-5, atol=1e-7), name


def _reentrant_rank(rank: int, reshard_after_forward: bool, composite: bool) -> None:
    """Each rank its own row through a ZeRO-2 or ZeRO-3 wrap under reentrant layer checkpoints, against one
    uncheckpointed process averaging both rows' gradients. The composite, the release's class, holds the message read's
    query in its inner model's group rather than the text model's."""
    apply_inkling2_patches()
    torch.manual_seed(0)
    family = TINY_MOE_VLM_FAMILIES["inkling2_loop"] if composite else TINY_MOE_FAMILIES["inkling2_loop_text"]
    reference = tiny_family_model(family)
    excite_messages(reference)
    reference.train()
    model = copy.deepcopy(reference)
    input_ids = torch.randint(
        3, TINY_INKLING2_LOOP_TEXT["vocab_size"], (1, 40), generator=torch.Generator().manual_seed(1 + rank)
    )
    _loss(reference, input_ids).backward()
    expected = {name: param.grad for name, param in reference.named_parameters()}
    for grad in expected.values():
        if grad is not None:
            dist.all_reduce(grad)
            grad /= dist.get_world_size()

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    policy = mixed_precision_policy(torch.float32, fp32_reduce=True, cast_forward_inputs=False)
    mesh = init_device_mesh("cpu", (dist.get_world_size(),))
    apply_fsdp2_per_layer(model, mesh, policy, reshard_after_forward, IdentityParamSet())
    _loss(model, input_ids).backward()
    groups = fsdp2_param_groups(model)
    complete_fsdp2_post_backward(groups)
    reject_unfinished_fsdp2_backward(groups)

    grads = {
        name: None if param.grad is None else param.grad.full_tensor() for name, param in model.named_parameters()
    }
    (query,) = (grad for name, grad in grads.items() if name.endswith("message_input.query"))
    assert query.abs().sum() > 0, "premise: the later passes read messages"
    mismatched = [
        name
        for name, grad in grads.items()
        if (grad is None) != (expected[name] is None)
        or (grad is not None and not torch.allclose(grad, expected[name], rtol=1e-5, atol=1e-7))
    ]
    assert not mismatched, mismatched


@pytest.mark.parametrize("composite", [False, True], ids=["text", "composite"])
@pytest.mark.parametrize("reshard_after_forward", [False, True], ids=["zero2", "zero3"])
def test_reentrant_checkpoints_train_minis_message_read_on_two_ranks(reshard_after_forward, composite):
    """A looped layer of a later pass reads its messages inside its checkpoint, from its slice of the backbone's query,
    which the checkpoint keeps as an input across the backbone's ZeRO-3 reshard: both ranks' gradients, the query's
    included, match one process's average."""
    run_gloo_ranks(_reentrant_rank, 2, reshard_after_forward, composite)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
