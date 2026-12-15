#!/usr/bin/env python
"""A resume inside a generation round trains the batches an uninterrupted run trains. TRL serves a round's micro-steps
from a buffer indexed by ``_step``, which no checkpoint holds, while the loop skips the trained batches, so each
on-policy trainer starts the resumed epoch's counter at the batches the loop skips. Run through TRL's real
``_prepare_inputs`` under each trainer's own method order, with the epoch loop as transformers runs it."""

import ast
import inspect
import math
import textwrap
from types import SimpleNamespace

import pytest
import torch
from transformers import Trainer
from trl import GRPOTrainer

from halo.trainers.distillation.sdpg import DistributedSDPGTrainer
from halo.trainers.grpo.environmental.trainer import DistributedAsyncEnvironmentalGRPOTrainer
from halo.trainers.grpo.online import DistributedOnlineGRPOTrainer

_TRAINERS = pytest.mark.parametrize(
    "trainer_cls",
    [DistributedOnlineGRPOTrainer, DistributedAsyncEnvironmentalGRPOTrainer, DistributedSDPGTrainer],
    ids=lambda cls: cls.__name__,
)
# The keywords the epoch loop below reads, which transformers' outer loop passes to ``_run_epoch``.
_RESUME_KEYWORDS = ("resume_from_checkpoint", "epochs_trained", "steps_trained_in_current_epoch")
_EPOCHS = 2
# (steps_per_generation, num_iterations, gradient_accumulation_steps, rounds per epoch, global step resumed at)
_GEOMETRIES = {
    "two-iterations": (2, 2, 2, 3, 1),
    "round-over-two-steps": (4, 1, 2, 3, 7),
    "short-last-window": (3, 1, 2, 3, 6),
    "step-over-one-and-a-half-rounds": (2, 1, 3, 3, 1),
    "aligned-default": (2, 1, 2, 3, 4),
}


def _epoch_loop(self, model, epoch, train_dataloader, *, resume_from_checkpoint, epochs_trained, **kwargs):
    """transformers' epoch: the resumed one skips the batches it is told were trained, then each batch is a micro-step
    that prepares its inputs, which TRL counts once the step ends."""
    resumed = epoch == epochs_trained and resume_from_checkpoint is not None
    for batch in train_dataloader[kwargs["steps_trained_in_current_epoch"] if resumed else 0 :]:
        inputs = self._prepare_inputs(batch)
        piece = next(i for i, buffered in enumerate(self._buffered_inputs) if buffered is inputs)
        self.trained.append((batch["position"], int(inputs["round"][0]), piece))
        self._step += 1


def _host(trainer_cls, steps_per_generation: int, iterations: int, accumulation: int, ignore_data_skip: bool):
    host = object.__new__(trainer_cls)
    host.model = SimpleNamespace(training=True)
    host.args = SimpleNamespace(
        steps_per_generation=steps_per_generation,
        gradient_accumulation_steps=accumulation,
        ignore_data_skip=ignore_data_skip,
        report_to=[],
    )
    host.num_iterations = iterations
    host.accelerator = SimpleNamespace(is_main_process=True)
    host._step, host._buffered_inputs = 0, None
    # One row per micro-step, each carrying the round it was generated for.
    host._generate_and_score_completions = lambda batch: {"round": torch.full((steps_per_generation,), batch["round"])}
    host._broadcast_tensors_from_tp_leader = lambda inputs: inputs
    host.trained = []
    return host


def _train(host, rounds_per_epoch: int, resume_at: int | None = None) -> list:
    """transformers' outer loop, from the start or from a checkpoint at global step ``resume_at``: an epoch is
    ``rounds_per_epoch`` rounds of ``steps_per_generation × num_iterations`` batches each, as TRL's RepeatSampler yields
    them. Returns ``(position, round trained, buffer piece)`` per micro-step."""
    args = host.args
    per_round = args.steps_per_generation * host.num_iterations
    batches = rounds_per_epoch * per_round
    updates_per_epoch = math.ceil(batches / args.gradient_accumulation_steps)
    step = resume_at or 0
    epochs_trained = step // updates_per_epoch
    skipped = 0 if args.ignore_data_skip else (step % updates_per_epoch) * args.gradient_accumulation_steps
    host.state = SimpleNamespace(global_step=step)
    for epoch in range(epochs_trained, _EPOCHS):
        loader = [{"position": (epoch, i), "round": epoch * rounds_per_epoch + i // per_round} for i in range(batches)]
        host._run_epoch(
            model=None,
            epoch=epoch,
            train_dataloader=loader,
            steps_in_epoch=batches,
            num_update_steps_per_epoch=updates_per_epoch,
            trial=None,
            ignore_keys_for_eval=None,
            start_time=0.0,
            resume_from_checkpoint=None if resume_at is None else "checkpoint",
            epochs_trained=epochs_trained,
            steps_trained_in_current_epoch=skipped,
        )
    return host.trained


def _uninterrupted(trained: list, rounds_per_epoch: int, steps_per_generation: int, iterations: int) -> list:
    """What an uninterrupted run trains at each of these positions: the batch's own round, at the buffer piece its
    micro-step counter selects."""
    per_round = steps_per_generation * iterations
    return [
        ((epoch, i), epoch * rounds_per_epoch + i // per_round, i % steps_per_generation)
        for (epoch, i), _, _ in trained
    ]


@pytest.fixture(autouse=True)
def _transformers_epoch(monkeypatch):
    monkeypatch.setattr(GRPOTrainer, "_run_epoch", _epoch_loop)


@_TRAINERS
@pytest.mark.parametrize("geometry", _GEOMETRIES)
def test_an_uninterrupted_run_trains_each_batch_on_its_own_round(trainer_cls, geometry):
    """The control the resumed runs are held to."""
    steps_per_generation, iterations, accumulation, rounds, _ = _GEOMETRIES[geometry]
    host = _host(trainer_cls, steps_per_generation, iterations, accumulation, ignore_data_skip=False)
    trained = _train(host, rounds)
    assert len(trained) == _EPOCHS * rounds * steps_per_generation * iterations
    assert trained == _uninterrupted(trained, rounds, steps_per_generation, iterations)


@_TRAINERS
@pytest.mark.parametrize("geometry", _GEOMETRIES)
def test_a_resume_trains_what_the_uninterrupted_run_trains(trainer_cls, geometry):
    """From the first batch after the skipped ones: the interrupted round is generated again and continues at the piece
    the uninterrupted run reached, and every later round starts where it starts there."""
    steps_per_generation, iterations, accumulation, rounds, resume_at = _GEOMETRIES[geometry]
    host = _host(trainer_cls, steps_per_generation, iterations, accumulation, ignore_data_skip=False)
    trained = _train(host, rounds, resume_at=resume_at)
    per_round = steps_per_generation * iterations
    updates_per_epoch = math.ceil(rounds * per_round / accumulation)
    first = (resume_at // updates_per_epoch, (resume_at % updates_per_epoch) * accumulation)
    assert trained[0][0] == first
    assert trained == _uninterrupted(trained, rounds, steps_per_generation, iterations)


@_TRAINERS
def test_a_resume_that_skips_no_batches_starts_a_round(trainer_cls):
    """``ignore_data_skip``: the loop re-reads the resumed epoch from its first batch, a round's start."""
    steps_per_generation, iterations, accumulation, rounds, resume_at = _GEOMETRIES["two-iterations"]
    host = _host(trainer_cls, steps_per_generation, iterations, accumulation, ignore_data_skip=True)
    trained = _train(host, rounds, resume_at=resume_at)
    assert trained[0][0] == (0, 0)
    assert trained == _uninterrupted(trained, rounds, steps_per_generation, iterations)


def test_transformers_hands_the_epoch_loop_what_the_resume_reads():
    """The keywords the restore reads off ``_run_epoch``: renamed or passed by position, they would raise or go unread."""
    assert set(_RESUME_KEYWORDS) <= set(inspect.signature(Trainer._run_epoch).parameters)
    loop = ast.parse(textwrap.dedent(inspect.getsource(Trainer._inner_training_loop)))
    [call] = [
        node
        for node in ast.walk(loop)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "_run_epoch"
    ]
    assert not call.args
    assert set(_RESUME_KEYWORDS) <= {keyword.arg for keyword in call.keywords}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
