#!/usr/bin/env python
"""PLE gate logits captured off a run and pinned on a reference (``tests.common.ple_gates``): pinned on its own logits
a model computes the same gradients, a pin moves the gradient through the gate's slope, the pins must tile the
calls, a forward no backward reads takes no pin, and a reentrant checkpoint's recomputes pair with their forwards, their
distance from them reported."""

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard

from halo.distributed.pipeline_parallel.runner import PipelineRunner
from halo.distributed.pipeline_parallel.stage import build_pipeline_stage
from halo.distributed.pipeline_parallel.stage_losses import TokenLoss
from halo.models.families.qwen4_exp.forwards import patch_qwen4_exp_document_forwards
from halo.models.families.qwen4_exp.releases import QWEN4_MOE_CLASSES
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from tests.common.ple_gates import GateCalls, captured_gate_logits, gate_logits_pinned, gate_pins
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

SEED = 7
ROW_LENGTHS = (29, 41)
MICROBATCHES = 2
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


def _with_one_near_zero(forwards: list[torch.Tensor]) -> tuple[list[torch.Tensor], int]:
    """``forwards`` with the first call's smallest logit moved to ``NEAR_ZERO`` of its sign, and that logit's flat
    index."""
    pins = [logits.clone() for logits in forwards]
    flat = pins[0].view(-1)
    smallest = int(flat.abs().argmin())
    flat[smallest] = NEAR_ZERO * flat[smallest].sign()
    return pins, smallest


def _relative(moved: torch.Tensor, own: torch.Tensor) -> float:
    return ((moved - own).norm() / own.norm()).item()


@pytest.mark.parametrize("slope_only", [False, True], ids=["value", "slope_only"])
def test_a_model_pinned_on_its_own_gate_logits_computes_the_same_gradients(model, slope_only):
    with captured_gate_logits() as calls:
        own = _grads(model)
    assert len(calls.forwards) == len(ROW_LENGTHS) and not calls.recomputes
    with gate_logits_pinned(calls.forwards, slope_only=slope_only) as pinned:
        again = _grads(model)
    assert pinned.calls == len(ROW_LENGTHS) and pinned.shift == 0.0
    assert own.keys() == again.keys()
    assert all(torch.equal(own[name], again[name]) for name in own)


def test_a_pin_near_zero_weighs_its_pair_by_the_slope_there(model):
    """The key projection reaches the loss only through the gate, so its gradient follows a pin moving one pair's logit
    from its own value to near zero, the slope there 50 times a typical one."""
    with captured_gate_logits() as calls:
        own = _grads(model)
    pins, smallest = _with_one_near_zero(calls.forwards)
    with gate_logits_pinned(pins) as pinned:
        moved = _grads(model)
    change = _relative(moved[KEY_PROJ], own[KEY_PROJ])
    assert change > 0.1, f"a near-zero pin moved the key projection's gradient by only {change:.3e} of its norm"
    # The shift the GPU row bars is the moved pin's distance from the logit its call computed, every other pin at 0.
    assert (
        pinned.shift
        == (pins[0].view(-1)[smallest].double() - calls.forwards[0].view(-1)[smallest].double()).abs().item()
    )


def test_a_slope_pin_keeps_the_forward_and_moves_the_gradient_as_the_pin_does(model):
    """With ``slope_only`` the model's forward is its own to the bit, and the key projection's gradient, which reads the
    pinned pair's gate only through its slope there, lands where a value pin puts it."""
    with captured_gate_logits() as calls:
        own = _grads(model)
    pins, _ = _with_one_near_zero(calls.forwards)
    with torch.no_grad():
        plain = [model(input_ids=row).logits for row in _rows(model)]
        with gate_logits_pinned(pins, slope_only=True):
            kept = [model(input_ids=row).logits for row in _rows(model)]
    assert all(torch.equal(a, b) for a, b in zip(plain, kept, strict=True))
    with gate_logits_pinned(pins, slope_only=True):
        sloped = _grads(model)
    with gate_logits_pinned(pins):
        valued = _grads(model)
    change, apart = _relative(sloped[KEY_PROJ], own[KEY_PROJ]), _relative(sloped[KEY_PROJ], valued[KEY_PROJ])
    assert change > 0.1, f"a near-zero slope pin moved the key projection's gradient by only {change:.3e}"
    assert apart < 0.1 * change, f"the slope pin's gradient sits {apart:.3e} from the value pin's, {change:.3e} moved"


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


def test_a_no_grad_forward_takes_no_pin(model):
    """A forward no backward reads, run under ``no_grad`` inside the body, is left out of the pins."""
    with captured_gate_logits() as plain:
        _grads(model)
    with captured_gate_logits() as calls:
        with torch.no_grad():
            model(input_ids=_rows(model)[0])
        _grads(model)
    assert len(calls.forwards) == len(plain.forwards) == len(ROW_LENGTHS) and not calls.recomputes
    assert all(torch.equal(a, b) for a, b in zip(calls.forwards, plain.forwards, strict=True))


def test_a_pipeline_stages_shape_inference_forward_takes_no_pin(tmp_path):
    """A pipeline stage's first step runs torch's shape inference, a no-grad forward of the stage, before its
    microbatches; the pins are one per microbatch, each the logits its microbatch's forward computed."""
    patch_qwen4_exp_document_forwards(QWEN4_MOE_CLASSES)
    torch.manual_seed(SEED)
    stage_model = tiny_family_model(TINY_MOE_FAMILIES["qwen4_moe_text"]).train()
    generator = torch.Generator().manual_seed(SEED)
    rows = torch.randint(0, stage_model.config.vocab_size, (MICROBATCHES, ROW_LENGTHS[0]), generator=generator)
    with captured_gate_logits() as alone:
        for row in rows.split(1):
            stage_model(input_ids=row)
    dist.init_process_group("gloo", rank=0, world_size=1, init_method=f"file://{tmp_path / 'pg'}")
    try:
        stage = build_pipeline_stage(stage_model, 0, 1, moe_balancing="none")
        fully_shard(stage, mesh=init_device_mesh("cpu", (1,)), reshard_after_forward=False)
        config = SimpleNamespace(
            pp_rank=0, pp_size=1, pp_schedule="gpipe", is_first_pp_stage=True, is_last_pp_stage=True
        )
        runner = PipelineRunner(stage, config, dist.group.WORLD, torch.device("cpu"), MICROBATCHES, TokenLoss())
        with captured_gate_logits() as calls:
            runner.step(rows, rows.clone())
    finally:
        dist.destroy_process_group()
    assert len(calls.forwards) == len(alone.forwards) == MICROBATCHES and not calls.recomputes
    assert all(torch.equal(a, b) for a, b in zip(calls.forwards, alone.forwards, strict=True))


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
