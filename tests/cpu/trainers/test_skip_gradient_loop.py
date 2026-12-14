"""SKIPS_GRADIENT_UPDATE refuses the shared loop, which backward-passes and steps an optimizer together.

The default stays false, and that path still enters the stock loop. A true flag raises before any of that body.
"""

import pytest

from halo.trainers.construction.accelerator import AcceleratorMixin
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.loop.dataloaders import DataParallelLoaderMixin


class _Parallelism:
    is_tp_mode = False
    is_expert_tp_mode = False
    is_pp_mode = False
    needs_ep_layers = False


class _LoopBase:
    def __init__(self):
        self.entered = False

    def _inner_training_loop(self, *args, **kwargs):
        self.entered = True
        return "base"

    def _run_epoch(self, *args, **kwargs):
        self.entered = True
        return "base"


class _GradientTrainer(AcceleratorMixin, DataParallelLoaderMixin, _LoopBase):
    parallelism_config = _Parallelism()
    _fsdp_wrapped = False
    _qlora_grad_sync = False
    _accelerate_manages_fsdp = False
    _accelerate_manages_ddp = False


class _Sampler:
    def __init__(self):
        self.epochs: list[int] = []

    def set_epoch(self, epoch: int) -> None:
        self.epochs.append(epoch)


class _Loader:
    def __init__(self):
        self.batch_sampler = None
        self.sampler = _Sampler()


def test_every_trainer_still_enters_the_gradient_loop():
    assert DistributedTrainerMixin.SKIPS_GRADIENT_UPDATE is False
    trainer = _GradientTrainer()

    assert trainer._inner_training_loop() == "base"
    assert trainer.entered is True

    trainer.entered = False
    loader = _Loader()
    assert trainer._run_epoch("model", 3, loader, 4) == "base"
    assert trainer.entered is True
    assert loader.sampler.epochs == [3]


def test_a_weight_edit_trainer_never_enters_the_gradient_loop():
    trainer = _GradientTrainer()
    trainer.SKIPS_GRADIENT_UPDATE = True
    loader = _Loader()

    with pytest.raises(RuntimeError, match="SKIPS_GRADIENT_UPDATE"):
        trainer._inner_training_loop()
    with pytest.raises(RuntimeError, match="backward pass or an optimizer step"):
        trainer._run_epoch("model", 3, loader, 4)

    assert trainer.entered is False
    assert loader.sampler.epochs == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
