#!/usr/bin/env python
"""PLE gate logits captured off a run and pinned on a reference (``tests.common.ple_gates``): pinned on its own logits
a model computes the same gradients, a pin moves the gradient through the gate's slope, the pins must tile the
calls, and a reentrant checkpoint's recomputes pair with their forwards, their distance from them reported."""

import pytest
import torch
import torch.nn.functional as F

from halo.models.families.qwen4_exp.forwards import patch_qwen4_exp_document_forwards
from halo.models.families.qwen4_exp.releases import QWEN4_MOE_CLASSES
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from tests.common.ple_gates import GateCalls, captured_gate_logits, gate_logits_pinned, gate_pins
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

SEED = 7
ROW_LENGTHS = (29, 41)
KEY_PROJ = "model.layers.1.ple.key_proj.weight"
# Under the logits' own spread (~1) and above the 1e-6 clamp: a slope 0.5/sqrt(1e-4) = 50 against ~0.5 at a typical
# one.
NEAR_ZERO = 1e-4


@pytest.fixture(scope="module")
def model():
    """The tiny Qwen4 text model on the toolkit's document forwards, which compute the gate through
    ``ple_gate_logits``."""
    patch_qwen4_exp_document_forwards(QWEN4_MOE_CLASSES)
    torch.manual_seed(SEED)
    built = tiny_family_model(TINY_MOE_FAMILIES["qwen4_moe_text"])
    assert any(layer.ple is not None for layer in built.model.layers), "premise: the tiny model has a PLE layer"
    return built.train()


def _rows(model) -> list[torch.Tensor]:
    generator = torch.Generator().manual_seed(SEED)
    return [torch.randint(0, model.config.vocab_size, (1, n), generator=generator) for n in ROW_LENGTHS]


def _grads(model) -> dict[str, torch.Tensor]:
    """One backward of every row's summed loss, each row in its own forward."""
    model.zero_grad(set_to_none=True)
    loss = sum(
        F.cross_entropy(model(input_ids=row).logits[0, :-1].float(), row[0, 1:], reduction="sum")
        for row in _rows(model)
    )
    loss.backward()
    return {name: param.grad.clone() for name, param in model.named_parameters() if param.grad is not None}


def test_a_model_pinned_on_its_own_gate_logits_computes_the_same_gradients(model):
    with captured_gate_logits() as calls:
        own = _grads(model)
    assert len(calls.forwards) == len(ROW_LENGTHS) and not calls.recomputes
    with gate_logits_pinned(calls.forwards) as pinned:
        again = _grads(model)
    assert pinned.calls == len(ROW_LENGTHS) and pinned.shift == 0.0
    assert own.keys() == again.keys()
    assert all(torch.equal(own[name], again[name]) for name in own)


def test_a_pin_near_zero_weighs_its_pair_by_the_slope_there(model):
    """The key projection reaches the loss only through the gate, so its gradient follows a pin moving one pair's logit
    from its own value to near zero, the slope there 50 times a typical one."""
    with captured_gate_logits() as calls:
        own = _grads(model)
    pins = [logits.clone() for logits in calls.forwards]
    flat = pins[0].view(-1)
    smallest = flat.abs().argmin()
    flat[smallest] = NEAR_ZERO * flat[smallest].sign()
    with gate_logits_pinned(pins) as pinned:
        moved = _grads(model)
    change = (moved[KEY_PROJ] - own[KEY_PROJ]).norm() / own[KEY_PROJ].norm()
    assert change > 0.1, f"a near-zero pin moved the key projection's gradient by only {change:.3e} of its norm"
    # The shift the GPU row bars is the moved pin's distance from the logit its call computed, every other pin at 0.
    assert pinned.shift == (flat[smallest].double() - calls.forwards[0].view(-1)[smallest].double()).abs().item()


@pytest.mark.parametrize(("drop", "add"), [(1, 0), (0, 1)], ids=["too_few", "too_many"])
def test_pins_must_tile_the_calls(model, drop, add):
    with captured_gate_logits() as calls:
        _grads(model)
    pins = calls.forwards[: len(calls.forwards) - drop] + calls.forwards[:add]
    with pytest.raises(AssertionError, match="do not tile"), gate_logits_pinned(pins):
        _grads(model)


def test_a_pin_of_another_shape_is_refused(model):
    with captured_gate_logits() as calls:
        _grads(model)
    with pytest.raises(AssertionError, match="pin for"), gate_logits_pinned(list(reversed(calls.forwards))):
        _grads(model)


def test_reentrant_recomputes_pair_with_their_forwards(model):
    """Each checkpointed row's gate runs again inside the backward; the pins are those recomputes in forward order, and
    pinned on them the unchecked model computes the checkpointed model's gradients."""
    with captured_gate_logits() as plain:
        own = _grads(model)
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    try:
        with captured_gate_logits() as checkpointed:
            recomputed = _grads(model)
    finally:
        model.gradient_checkpointing_disable()
    assert len(checkpointed.recomputes) == len(checkpointed.forwards) == len(ROW_LENGTHS)
    pins, drift = gate_pins(checkpointed)
    assert drift == 0.0
    assert all(torch.equal(pin, forward) for pin, forward in zip(pins, plain.forwards, strict=True))
    with gate_logits_pinned(pins):
        pinned = _grads(model)
    assert all(torch.equal(pinned[name], recomputed[name]) and torch.equal(own[name], pinned[name]) for name in own)


def test_gate_pins_report_a_recompute_off_its_forward_and_pin_the_recompute():
    """The GPU row requires every recompute to equal its forward; the drift it checks is the largest distance, and the
    pin is the recompute the gradient read, matched to its forward across a backward that runs them in reverse."""
    first, second = torch.zeros(1, 3, 4, 1), torch.ones(1, 3, 4, 1)
    off = second.clone()
    off[0, 1, 2, 0] += 1e-4
    pins, drift = gate_pins(GateCalls(forwards=[first, second], recomputes=[off, first]))
    assert drift == (off.double() - second.double()).abs().max().item() > 0
    assert torch.equal(pins[0], first) and torch.equal(pins[1], off)


def test_gate_pins_refuse_a_forward_without_its_recompute():
    one = torch.zeros(1, 3, 4, 1)
    with pytest.raises(AssertionError, match="recomputes once per forward"):
        gate_pins(GateCalls(forwards=[one, one], recomputes=[one]))
    with pytest.raises(AssertionError, match="no gate recompute"):
        gate_pins(GateCalls(forwards=[one], recomputes=[torch.zeros(1, 5, 4, 1)]))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
