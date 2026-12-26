"""RepeatSampler geometry and epoch order for the on-policy GRPO trainers. Consumed at the DP rate, TRL's world-rate
sampler re-rolls the leading ``dp/world`` of every prompt block and silently skips the rest. It also seeds its generator
once, so a run resumed into a later epoch would train the first epoch's order again."""

from types import SimpleNamespace

import pytest
import torch
from accelerate.data_loader import prepare_data_loader, skip_first_batches
from torch.utils.data import DataLoader
from trl.trainer.utils import RepeatSampler

from halo.trainers.grpo.on_policy import GenerationRoundMixin
from halo.trainers.grpo.online import DistributedOnlineGRPOTrainer
from halo.trainers.loop.dataloaders import set_sampler_epoch
from tests.common.rosters import generation_round_trainer_classes

_TRAINERS = pytest.mark.parametrize(
    "trainer_cls",
    generation_round_trainer_classes(),
    ids=lambda cls: cls.__name__,
)
# (data-parallel ranks, ranks sharing each one's rows, pre-sharded per data-parallel rank)
_LAYOUTS = {
    "one-process": (1, 1, False),
    "dp4": (4, 1, False),
    "dp2-tp2": (2, 2, False),
    "dp4-tp2": (4, 2, False),
    "dp4-presharded": (4, 1, True),
}
_PROMPTS = 48
_SEED = 42


class _TrlWorldRateBase:
    """Mirror of ``trl.GRPOTrainer._get_train_sampler`` (world-rate geometry)."""

    def _get_train_sampler(self, dataset=None):
        if dataset is None:
            dataset = self.train_dataset
        return RepeatSampler(
            data_source=dataset,
            mini_repeat_count=self.num_generations,
            batch_size=self.args.generation_batch_size // self.num_generations,
            repeat_count=self.num_iterations * self.args.steps_per_generation,
            shuffle=self.shuffle_dataset,
            seed=self.args.seed,
        )


class _Trainer(GenerationRoundMixin, _TrlWorldRateBase):
    def __init__(
        self,
        *,
        world_size,
        dp_size,
        num_generations,
        steps_per_generation,
        num_iterations,
        per_device_batch,
        dataset_size,
        presharded=False,
        custom=True,
    ):
        self.args = SimpleNamespace(
            steps_per_generation=steps_per_generation,
            generation_batch_size=per_device_batch * world_size * steps_per_generation,
            seed=42,
        )
        self._train_batch_size = per_device_batch
        self.accelerator = SimpleNamespace(num_processes=world_size)
        self.num_generations = num_generations
        self.num_iterations = num_iterations
        self.shuffle_dataset = False
        self.train_dataset = list(range(dataset_size))
        self._dataset_presharded = presharded
        self.parallelism_config = SimpleNamespace(data_parallel_size=dp_size)
        self._custom = custom

    def _needs_custom_dataloader(self):
        return self._custom


def _generated_prompts_per_round(sampler, *, loader_batch, shard_processes, consumer_ranks, generate_every):
    """Prompt sets each generation round trains on. Mirrors the runtime path: ``BatchSamplerShard`` hands fetch ``f``
    on process ``p`` the batch ``f * shard_processes + p``, and TRL's ``_prepare_inputs`` generates only where
    ``step % generate_every == 0``."""
    stream = list(sampler)
    batches = [stream[i : i + loader_batch] for i in range(0, len(stream), loader_batch)]
    rounds = []
    for r in range(len(batches)):
        generated = set()
        for p in range(consumer_ranks):
            b = r * generate_every * shard_processes + p
            if b >= len(batches) or len(batches[b]) < loader_batch:
                return rounds
            generated.update(batches[b])
        rounds.append(generated)
    return rounds


@pytest.mark.parametrize("num_iterations", [1, 2])
def test_dp_geometry_covers_every_prompt_once_per_epoch(num_iterations):
    trainer = _Trainer(
        world_size=8,
        dp_size=4,
        num_generations=4,
        steps_per_generation=4,
        num_iterations=num_iterations,
        per_device_batch=1,
        dataset_size=32,
    )
    sampler = trainer._get_train_sampler()
    rounds = _generated_prompts_per_round(
        sampler,
        loader_batch=4,  # _train_batch_size * steps_per_generation
        shard_processes=4,  # _prepare_dataloader shards over dp_size
        consumer_ranks=4,
        generate_every=4 * num_iterations,  # steps_per_generation * num_iterations
    )
    # Under TRL's world-rate geometry this is [{0..3}, {0..3}, {8..11}, {8..11}, ...] instead.
    assert rounds == [set(range(4 * r, 4 * r + 4)) for r in range(8)]


def test_world_rate_geometry_rerolls_and_skips_under_dp_consumption():
    trainer = _Trainer(
        world_size=8,
        dp_size=4,
        num_generations=4,
        steps_per_generation=4,
        num_iterations=1,
        per_device_batch=1,
        dataset_size=32,
    )
    sampler = _TrlWorldRateBase._get_train_sampler(trainer)
    rounds = _generated_prompts_per_round(
        sampler, loader_batch=4, shard_processes=4, consumer_ranks=4, generate_every=4
    )
    # Each 8-prompt block: first half re-rolled every round of its window, second half never seen.
    assert rounds == [set(range(8 * (r // 2), 8 * (r // 2) + 4)) for r in range(8)]
    assert set().union(*rounds).isdisjoint({4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23, 28, 29, 30, 31})


def test_stock_path_keeps_trl_world_geometry():
    """Without the custom dataloader (EP-only / plain DP) the TRL sampler is used unchanged."""
    trainer = _Trainer(
        world_size=8,
        dp_size=8,
        num_generations=4,
        steps_per_generation=4,
        num_iterations=1,
        per_device_batch=1,
        dataset_size=32,
        custom=False,
    )
    sampler = trainer._get_train_sampler()
    assert (sampler.mini_repeat_count, sampler.batch_size, sampler.repeat_count) == (4, 8, 4)
    rounds = _generated_prompts_per_round(
        sampler, loader_batch=4, shard_processes=8, consumer_ranks=8, generate_every=4
    )
    assert rounds == [set(range(8 * r, 8 * r + 8)) for r in range(4)]


def test_presharded_geometry_is_per_rank():
    """Pre-sharded: each DP rank iterates its own shard, so the consumption rate is one rank's."""
    trainer = _Trainer(
        world_size=8,
        dp_size=4,
        num_generations=4,
        steps_per_generation=2,
        num_iterations=1,
        per_device_batch=2,
        dataset_size=8,  # this rank's shard
        presharded=True,
    )
    sampler = trainer._get_train_sampler()
    assert (sampler.mini_repeat_count, sampler.batch_size, sampler.repeat_count) == (4, 1, 2)
    rounds = _generated_prompts_per_round(
        sampler, loader_batch=4, shard_processes=1, consumer_ranks=1, generate_every=2
    )
    assert rounds == [{r} for r in range(8)]


def test_indivisible_dp_generation_batch_raises():
    trainer = _Trainer(
        world_size=8,
        dp_size=4,
        num_generations=8,
        steps_per_generation=4,
        num_iterations=1,
        per_device_batch=1,
        dataset_size=32,
        presharded=True,  # per-rank rate: 1 * 4 = 4, not divisible by 8
    )
    with pytest.raises(ValueError, match="divisible by num_generations"):
        trainer._get_train_sampler()


def test_tp_group_spanning_dp_ranks_raises():
    """The DP-rate gate alone passes (16 % 8 == 0) but a prompt group spans two DP ranks, and TRL's world-order reward
    gather would regroup TP-duplicated blocks and silently corrupt the advantages."""
    trainer = _Trainer(
        world_size=8,
        dp_size=4,
        num_generations=8,
        steps_per_generation=4,
        num_iterations=1,
        per_device_batch=1,
        dataset_size=32,
    )
    with pytest.raises(ValueError, match="spanning DP ranks"):
        trainer._get_train_sampler()


def _host(trainer_cls, layout: str, *, dp_rank: int = 0, shuffle: bool = True):
    """A real trainer class holding only what its train loader reads."""
    dp_size, ranks_per_replica, presharded = _LAYOUTS[layout]
    world_size = dp_size * ranks_per_replica
    host = object.__new__(trainer_cls)
    host.args = SimpleNamespace(
        seed=_SEED, data_seed=7, steps_per_generation=2, generation_batch_size=2 * world_size * 2
    )
    host._train_batch_size = 2
    host.accelerator = SimpleNamespace(num_processes=world_size)
    host.num_generations = 2
    host.num_iterations = 1
    host.shuffle_dataset = shuffle
    host.train_dataset = list(range(_PROMPTS))
    host._dataset_presharded = presharded
    host.parallelism_config = SimpleNamespace(
        data_parallel_size=dp_size,
        non_dp_replication_factor=ranks_per_replica,
        get_data_parallel_rank=lambda: dp_rank,
    )
    return host


def _loader(host) -> DataLoader:
    num_processes, process_index = host.dp_shard_geometry()
    return prepare_data_loader(
        DataLoader(host.train_dataset, batch_size=host._train_loader_batch_size(), sampler=host._get_train_sampler()),
        num_processes=num_processes,
        process_index=process_index,
    )


def _epoch_batches(loader, epoch: int, *, trained: int = 0) -> list[list[int]]:
    """What a rank reads in ``epoch``, in the trainer's order: the mixin's stamp, then the base's skip of the batches
    already ``trained`` and its ``set_epoch``."""
    set_sampler_epoch(loader, epoch)
    if trained:
        loader = skip_first_batches(loader, trained)
    loader.set_epoch(epoch)
    return [batch.tolist() for batch in loader]


@_TRAINERS
@pytest.mark.parametrize("layout", _LAYOUTS)
def test_a_resumed_epoch_continues_the_uninterrupted_prompt_order(trainer_cls, layout):
    for dp_rank in range(_LAYOUTS[layout][0]):
        uninterrupted = _loader(_host(trainer_cls, layout, dp_rank=dp_rank))
        epochs = [_epoch_batches(uninterrupted, epoch) for epoch in range(3)]
        assert epochs[0] != epochs[1] != epochs[2] != epochs[0], "two epochs drew one order"
        for epoch in range(3):
            for trained in (0, 3):
                resumed = _loader(_host(trainer_cls, layout, dp_rank=dp_rank))
                assert _epoch_batches(resumed, epoch, trained=trained) == epochs[epoch][trained:], (
                    f"data-parallel rank {dp_rank} resumed after {trained} batches of epoch {epoch} trains another "
                    f"epoch's order"
                )


@_TRAINERS
@pytest.mark.parametrize("layout", _LAYOUTS)
def test_the_first_epoch_draws_the_order_of_seed(trainer_cls, layout):
    """TRL seeds the sampler with ``seed``, never ``data_seed``, and the first epoch's stamp keeps that order."""
    sampler = _host(trainer_cls, layout)._get_train_sampler()
    set_sampler_epoch(DataLoader(range(_PROMPTS), sampler=sampler), 0)
    seeded = torch.randperm(_PROMPTS, generator=torch.Generator().manual_seed(_SEED)).tolist()
    assert list(dict.fromkeys(sampler)) == seeded


@pytest.mark.parametrize("layout", ["dp4", "dp4-tp2"])
def test_an_unshuffled_run_reads_the_dataset_order_every_epoch(layout):
    """``RepeatSampler`` holds no generator then, so the stamp has nothing to reseed."""
    sampler = _host(DistributedOnlineGRPOTrainer, layout, shuffle=False)._get_train_sampler()
    for epoch in range(2):
        set_sampler_epoch(DataLoader(range(_PROMPTS), sampler=sampler), epoch)
        assert list(dict.fromkeys(sampler)) == list(range(_PROMPTS))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
