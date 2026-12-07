"""The PLE gate logits (``ple_gate_logits``) a run computes, captured off its forwards and pinned on a reference, as EP
routing is pinned on a run's picks: the gate's signed square root weighs a logit within bf16 rounding of zero by a slope
bf16 cannot resolve, so two bf16 paths through one row weigh that pair's gradient their own ways."""

import contextlib
import dataclasses
from collections.abc import Iterator

import torch

import halo.models.families.qwen4_exp.documents as qwen4_exp_documents
from halo.models.gradient_checkpointing import counts_toward_expert_load, in_backward_pass


@dataclasses.dataclass
class GateCalls:
    """Each gate call's logits in call order: the forwards a backward reads, and the recomputes a checkpoint runs inside
    the backward."""

    forwards: list[torch.Tensor] = dataclasses.field(default_factory=list)
    recomputes: list[torch.Tensor] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class PinnedGates:
    """The calls a pinned body ran, and the largest distance between a pin and the logits the call computed itself."""

    calls: int = 0
    shift: float = 0.0


@contextlib.contextmanager
def captured_gate_logits() -> Iterator[GateCalls]:
    """The gate logits of every training forward and recompute over the body, a model without a PLE layer capturing
    none. A no-grad forward no backward reads is left out: a pipeline stage's first step runs one for torch's shape
    inference."""
    calls = GateCalls()
    compute = qwen4_exp_documents.ple_gate_logits

    def capture(key_normed, query_normed, hidden_size):
        logits = compute(key_normed, query_normed, hidden_size)
        if in_backward_pass():
            calls.recomputes.append(logits.detach().clone())
        elif counts_toward_expert_load():
            calls.forwards.append(logits.detach().clone())
        return logits

    qwen4_exp_documents.ple_gate_logits = capture
    try:
        yield calls
    finally:
        qwen4_exp_documents.ple_gate_logits = compute


def gate_pins(calls: GateCalls) -> tuple[list[torch.Tensor], float]:
    """The logits each forward's gradient read, in forward order, and the largest distance between a recompute and its
    forward. Under reentrant checkpointing those are its recompute's, whose order the backward sets: each is matched to
    the forward of its shape it sits closest to."""
    if not calls.recomputes:
        return list(calls.forwards), 0.0
    if len(calls.recomputes) != len(calls.forwards):
        raise AssertionError(
            f"{len(calls.recomputes)} gate recomputes for {len(calls.forwards)} forwards: a checkpointed PLE layer "
            f"recomputes once per forward"
        )
    left = list(calls.recomputes)
    pins, drift = [], 0.0
    for forward in calls.forwards:
        same_shape = [i for i, recompute in enumerate(left) if recompute.shape == forward.shape]
        if not same_shape:
            raise AssertionError(f"no gate recompute of a {tuple(forward.shape)} forward")
        distances = {i: (left[i].double() - forward.double()).abs().max().item() for i in same_shape}
        nearest = min(distances, key=distances.get)
        drift = max(drift, distances[nearest])
        pins.append(left.pop(nearest))
    return pins, drift


def _gate_slope(logits: torch.Tensor) -> torch.Tensor:
    """The slope of ``ple_gate`` at each of ``logits``, in fp32."""
    with torch.enable_grad():
        point = logits.detach().float().requires_grad_()
        (slope,) = torch.autograd.grad(qwen4_exp_documents.ple_gate(point).sum(), point)
    return slope


@contextlib.contextmanager
def gate_logits_pinned(pins: list[torch.Tensor], *, slope_only: bool = False) -> Iterator[PinnedGates]:
    """Each gate call over the body takes the next of ``pins`` as its logits, the gradient still flowing through its
    own; with ``slope_only`` the call keeps its own logits and only its gradient takes the gate's slope at the pin.
    Raises unless the pins tile the calls."""
    queue = list(pins)
    pinned = PinnedGates()
    compute = qwen4_exp_documents.ple_gate_logits

    def pin(key_normed, query_normed, hidden_size):
        logits = compute(key_normed, query_normed, hidden_size)
        if not queue:
            raise AssertionError(f"gate call {pinned.calls + 1} past the {len(pins)} pins: the pins do not tile it")
        value = queue.pop(0).to(device=logits.device, dtype=logits.dtype)
        if value.shape != logits.shape:
            raise AssertionError(f"a {tuple(value.shape)} pin for {tuple(logits.shape)} gate logits")
        pinned.calls += 1
        pinned.shift = max(pinned.shift, (value.double() - logits.detach().double()).abs().max().item())
        if slope_only:
            # Under the gate's floor its own slope is zero, and no factor carries the pin's.
            own = _gate_slope(logits)
            scale = torch.where(own > 0, _gate_slope(value) / own, 0.0).to(logits.dtype)
            return logits.detach() + (logits - logits.detach()) * scale
        # The pin's value exactly, as x - x.detach() is exactly zero; the gradient is the call's own.
        return value + (logits - logits.detach())

    qwen4_exp_documents.ple_gate_logits = pin
    try:
        yield pinned
    finally:
        qwen4_exp_documents.ple_gate_logits = compute
    if queue:
        raise AssertionError(f"{len(queue)} of {len(pins)} gate pins left after the body: the pins do not tile it")
