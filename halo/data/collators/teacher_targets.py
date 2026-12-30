"""The collator of a batch trained on cached teacher targets: the student's columns through the run's own collator, and
each supervised position's sampled teacher tokens and draw counts placed beside its shifted label."""

import itertools
from collections.abc import Callable
from typing import Any

import torch

from halo.kernels.logprobs import LABEL_IGNORE_INDEX

# A cached split's per-row targets, one list per supervised position; what the collator adds to the batch under the
# same names, none of it a student-forward input.
TEACHER_TARGET_COLUMNS = ("teacher_target_ids", "teacher_target_counts")
# Each row's supervised positions as the producer's collator masked them, indices into the row's shifted labels.
TEACHER_TARGET_POSITIONS = "teacher_target_positions"
TEACHER_TARGET_CACHE_COLUMNS = (*TEACHER_TARGET_COLUMNS, TEACHER_TARGET_POSITIONS)


class TeacherTargetsCollator:
    """Wraps ``inner``, the student's collator, which never sees :data:`TEACHER_TARGET_CACHE_COLUMNS`. Emits
    :data:`TEACHER_TARGET_COLUMNS` as ``[B, S - 1, K]`` tensors aligned with ``labels[:, 1:]``: the ids as int64, the
    counts as uint8, ``K`` the most unique tokens any position of the batch holds, and zeros wherever a position holds
    fewer or is not supervised. A row whose collated labels supervise other positions than the producer's raises, as
    its targets belong to those positions."""

    def __init__(self, inner: Callable[[list[dict[str, Any]]], dict[str, Any]]):
        self.inner = inner

    def __call__(self, examples: list[dict[str, Any]]) -> dict[str, Any]:
        missing = [name for name in TEACHER_TARGET_CACHE_COLUMNS if name not in examples[0]]
        if missing:
            raise ValueError(
                f"The rows lack the cached teacher-target columns {missing}: the dataset was not attached to its "
                f"teacher_targets split, or remove_unused_columns dropped them."
            )
        targets = [tuple(example[name] for name in TEACHER_TARGET_CACHE_COLUMNS) for example in examples]
        batch = self.inner(
            [{k: v for k, v in example.items() if k not in TEACHER_TARGET_CACHE_COLUMNS} for example in examples]
        )
        supervised = batch["labels"][:, 1:] != LABEL_IGNORE_INDEX
        width = max((len(position) for ids, _, _ in targets for position in ids), default=0)
        target_ids = torch.zeros(*supervised.shape, max(width, 1), dtype=torch.long)
        target_counts = torch.zeros(*supervised.shape, max(width, 1), dtype=torch.uint8)
        for row, (ids, counts, cached_positions) in enumerate(targets):
            positions = supervised[row].nonzero().squeeze(-1)
            # The cache indexes the unpadded row; a left-padded row starts at its first attended token.
            start = int(batch["attention_mask"][row].argmax()) if "attention_mask" in batch else 0
            if positions.tolist() != [start + position for position in cached_positions]:
                raise ValueError(
                    f"Row {row} supervises {positions.numel()} positions after collation, other than the "
                    f"{len(cached_positions)} its cached teacher targets were drawn at: the collator masks other "
                    f"positions than the producer's run did (a changed train_on_completions_only, "
                    f"assistant_message_template or eos set). Score the targets again under this run's settings."
                )
            lengths = torch.tensor([len(position) for position in ids], dtype=torch.long)
            if not lengths.sum():
                continue
            starts = lengths.cumsum(0) - lengths
            slots = torch.arange(int(lengths.sum())) - starts.repeat_interleave(lengths)
            at = positions.repeat_interleave(lengths)
            target_ids[row, at, slots] = torch.tensor(list(itertools.chain.from_iterable(ids)), dtype=torch.long)
            target_counts[row, at, slots] = torch.tensor(
                list(itertools.chain.from_iterable(counts)), dtype=torch.uint8
            )
        batch.update(teacher_target_ids=target_ids, teacher_target_counts=target_counts)
        return batch
