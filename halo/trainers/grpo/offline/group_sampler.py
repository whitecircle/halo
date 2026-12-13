"""Offline GRPO's DP-sharded group sampler and the train and eval loaders built on it."""

import logging
import random
from collections import defaultdict
from functools import partial

import datasets
from torch.utils.data import BatchSampler, DataLoader, Dataset, Sampler
from transformers.trainer_utils import seed_worker

from halo.runtime.consensus import rank_min
from halo.runtime.ranks import get_global_world_size, is_global_main_process
from halo.trainers.loop.dataloaders import resolve_data_seed

logger = logging.getLogger(__name__)


class MultiGroupSampler(Sampler):
    """Cut contiguously across DP ranks, then shuffled with a rank-independent seed: row by row, or with
    ``group_contiguous`` group by group, each group's rows kept together and in order. A group may straddle ranks:
    advantages are precomputed and the ``1/group_size`` weight rides each row. :class:`GroupedLoaderMixin` equalizes
    per-rank counts."""

    def __init__(self, group_ids, rank, world_size, shuffle=True, seed=0, group_contiguous=False):
        self.shuffle = shuffle
        self._group_ids = group_ids
        self._group_contiguous = group_contiguous
        # Rank-independent seed: the ranks sharing one DP slice (TP/ETP/CP siblings, a pipeline chain) must
        # iterate it in identical order.
        self.seed = seed
        self._epoch = 0
        groups = defaultdict(list)
        for idx, gid in enumerate(group_ids):
            groups[gid].append(idx)
        indices = [idx for group in groups.values() for idx in group]
        if world_size > 1:
            per_rank, remainder = divmod(len(indices), world_size)
            start = rank * per_rank + min(rank, remainder)
            indices = indices[start : start + per_rank + (1 if rank < remainder else 0)]
        if shuffle:
            indices = self._shuffled(indices, seed)
        self.indices_sequence = indices
        if is_global_main_process():
            logger.info(
                f"MultiGroupSampler (rank {rank}): "
                f"Created sequence of {len(self.indices_sequence)} indices from {len(groups)} groups"
            )

    def set_epoch(self, epoch: int) -> None:
        self._epoch = epoch

    def __iter__(self):
        if not self.shuffle:
            return iter(self.indices_sequence)
        # +1 offset so epoch 0 differs from the init shuffle.
        return iter(self._shuffled(self.indices_sequence, self.seed + self._epoch + 1))

    def _shuffled(self, indices: list[int], seed: int) -> list[int]:
        if not self._group_contiguous:
            shuffled = indices.copy()
            random.Random(seed).shuffle(shuffled)
            return shuffled
        groups = defaultdict(list)
        for idx in indices:
            groups[self._group_ids[idx]].append(idx)
        runs = list(groups.values())
        random.Random(seed).shuffle(runs)
        return [idx for run in runs for idx in run]

    def __len__(self):
        return len(self.indices_sequence)


class GroupedLoaderMixin:
    """Mixed in ahead of the spine's DP loader mixin, whose loaders these replace."""

    def _cache_group_ids(self, train_dataset, eval_dataset) -> None:
        if self.accelerator.is_main_process:
            logger.info("Extracting group_ids from training dataset...")
        self._cached_train_group_ids = list(train_dataset["group_id"])
        if self.accelerator.is_main_process:
            logger.info(
                f"Training dataset info: {len(train_dataset)} examples, {len(set(self._cached_train_group_ids))} unique groups"
            )

        if eval_dataset is not None:
            if self.accelerator.is_main_process:
                logger.info("Extracting group_ids from evaluation dataset...")
            self._cached_eval_group_ids = list(eval_dataset["group_id"])
            if self.accelerator.is_main_process:
                logger.info(
                    f"Eval dataset info: {len(eval_dataset)} examples, {len(set(self._cached_eval_group_ids))} unique groups"
                )
        else:
            self._cached_eval_group_ids = None

    def get_train_dataloader(self) -> DataLoader:
        if self.train_dataset is None:
            raise ValueError("Trainer: training requires a train_dataset.")

        dataloader = self._build_grouped_dataloader(
            self.train_dataset,
            self._cached_train_group_ids,
            batch_size=self.args.per_device_train_batch_size,
            shuffle=True,
        )
        return self._prepare_dataloader(dataloader, num_processes=1, process_index=0)

    def get_eval_dataloader(self, eval_dataset: str | Dataset | None = None) -> DataLoader:
        def build(dataset):
            group_ids = self._cached_eval_group_ids if dataset is self.eval_dataset else None
            if group_ids is None and dataset is not None and "group_id" in dataset.column_names:
                group_ids = list(dataset["group_id"])
            eval_dataloader = self._build_grouped_dataloader(
                dataset, group_ids, batch_size=self.args.per_device_eval_batch_size, shuffle=False
            )
            # Already sharded by the sampler; num_processes=1 avoids accelerator re-sharding.
            return self._prepare_dataloader(eval_dataloader, num_processes=1, process_index=0)

        if eval_dataset is None or isinstance(eval_dataset, str) or eval_dataset is self.eval_dataset:
            return self._cached_eval_dataloader(eval_dataset, build)
        if isinstance(eval_dataset, datasets.Dataset):
            # Not the constructor's "eval" split: keyed by its fingerprint, which an attached reference
            # column derives from the scores' digest.
            return self._cached_eval_dataloader(eval_dataset, build, key=f"eval/{eval_dataset._fingerprint}")
        raise ValueError(
            f"Offline GRPO evaluates a map-style datasets.Dataset, since its sampler cuts rows by group and equalizes "
            f"the batch counts across ranks; got {type(eval_dataset).__name__}."
        )

    def _build_grouped_dataloader(self, dataset, group_ids, *, batch_size: int, shuffle: bool) -> DataLoader:
        """COLLECTIVE when the world has peers. Batch count equalized to the world minimum, else faster ranks exit and
        block the next all-reduce. The sampler already shards, so accelerate places devices only."""
        dp_size, dp_rank = self.dp_shard_geometry()
        sampler = MultiGroupSampler(
            group_ids=group_ids,
            rank=dp_rank,
            world_size=dp_size,
            shuffle=shuffle,
            seed=resolve_data_seed(self.args) if shuffle else 0,
            group_contiguous=shuffle and self.args.group_contiguous_batches,
        )
        if get_global_world_size() > 1:
            # compute_loss gathers every batch: a rank with an extra batch blocks its peers.
            (min_batches,) = rank_min([len(sampler) // batch_size])
            if min_batches == 0:
                raise ValueError(
                    f"Batch-count equalization left 0 full batches on the smallest rank "
                    f"(batch_size={batch_size}, world min over ranks) — the dataset split is too "
                    f"small for this world size; eval/training would silently run on nothing."
                )
            if min_batches * batch_size < len(sampler.indices_sequence):
                sampler.indices_sequence = sampler.indices_sequence[: min_batches * batch_size]

        dataset, params = self._loader_params(dataset, batch_size, "grouped")
        del params["batch_size"]
        params["batch_sampler"] = BatchSampler(sampler=sampler, batch_size=batch_size, drop_last=True)
        if self.args.dataloader_num_workers > 0:
            params["worker_init_fn"] = partial(seed_worker, num_workers=self.args.dataloader_num_workers, rank=dp_rank)
        return DataLoader(dataset, **params)
