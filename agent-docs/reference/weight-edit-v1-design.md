# Weight-Edit Trainer Version One

Version one of `WeightEditTrainer` (`halo/trainers/weight_edit/trainer.py`) proves one thing: its `train()` changes
a weight by an exact, known amount without a backward pass or an optimizer step. It runs on one CPU tensor with a
fixed mock LoRA adapter, and a before-and-after check confirms the change. This page is the plan for that version.
The trainer's place among the others, and the `SKIPS_GRADIENT_UPDATE` flag that keeps it out of the shared
loop, are on [Trainer Architecture](trainer-architecture.md#training-loop-integration).

## Goal

`train()` applies one edit to one weight and verifies it. A wrong delta, an edit that changes nothing, or an edit
applied twice fails the check. Version one passes when that check passes on every run and fails when the apply
step breaks.

## Components

`train()` calls three pieces in order: build the tensor, apply the mock LoRA, and check the change.

### Tensor fixture

A plain `torch.Tensor` stands in for one model weight. It is a 4 × 4 `float32` tensor filled with
`torch.arange(16.0).reshape(4, 4)`: a fixed, readable value, with no model loading, no `nn.Module` and no
checkpoint. Small whole numbers in `float32` add exactly, so the check needs no tolerance.

### Mock LoRA apply

LoRA changes a weight `W` by the product of two small matrices: `W' = W + B @ A`, with `B` of shape `[out, r]` and
`A` of shape `[r, in]`. The mock uses rank `r = 1`, with `B = torch.ones(4, 1)` and `A = torch.ones(1, 4)`.
`B @ A` is then a 4 × 4 matrix of ones, so the apply adds exactly +1 to every element.

`build_perturbation` returns that fixed `(B, A)` pair, and `apply_edit(perturbation, reward=None)` adds `B @ A` to
the trainer's `weight` in place. In
version one `train()` does not call `resolve_reward`, because nothing is scored yet.

### Before-and-after assertion

`train()` clones the weight before the apply and compares it with the weight after:
`torch.equal(after - before, B @ A)`. A mismatch raises `RuntimeError` naming the expected delta, with both
tensors in the message. The check uses exact
equality, not `allclose`: version one claims an exact delta, and a tolerance would let a close-but-wrong apply
pass.

## Deterministic contract

- The same fixture and the same adapter on every run: no random numbers, no seed, no reading the clock.
- One call to `apply_edit` adds exactly `B @ A`, here +1 everywhere, and does nothing else.
- `before` is a copy taken ahead of the apply, so the apply cannot change it.
- The CPU test in `tests/cpu/trainers/test_weight_edit_trainer.py` runs `train()` and checks the weight. It also
  replaces `apply_edit` with one that adds nothing, and one that adds `B @ A` twice, and confirms both raise. Those
  two cases are what make the test fail when the behavior breaks.

## Out of scope for version one

- Real models: no model loading, no `nn.Module`, no PEFT LoRA layer.
- Rewards: `resolve_reward` stays a stub, and nothing is scored or compared.
- Random perturbations or evolution strategies: the delta is fixed.
- Training machinery: no backward pass, no optimizer, no shared training loop and no step counter.
- Distributed runs: no `torchrun`, no multiple GPUs, no FSDP2, EP, TP, CP or PP, and no collective.
- Rollouts: no model server, no Ray workers and no episodes.
- Checkpoints and resume, configs, a launch script and an example YAML.
- The stock `Trainer` constructor: `__init__` takes only `weight=` and refuses any other argument, and without a
  weight `train()` starts from the fixture.

## Version two

Version two replaces the fixed +1 with seeded random LoRA nudges on a real LoRA layer, scored by
`resolve_reward` on a few fixed prompts, and keeps the edit the scores favor.
