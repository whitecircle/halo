"""The collator of a batch trained on cached teacher targets: the student's columns through the run's own collator, and
each supervised position's sampled teacher tokens and draw counts placed beside its shifted label."""

import itertools
from collections.abc import Callable
from typing import Any

import torch

from halo.kernels.logprobs import LABEL_IGNORE_INDEX

# A cached split's per-row columns, each one list per supervised position; what the collator adds to the batch under
# the same names, none of it a student-forward input.
TEACHER_TARGET_COLUMNS = ("teacher_target_ids", "teacher_target_counts")


class TeacherTargetsCollator:
    """Wraps ``inner``, the student's collator, which never sees :data:`TEACHER_TARGET_COLUMNS`. Emits them as ``[B,
    S - 1, K]`` tensors aligned with ``labels[:, 1:]``: the ids as int64, the counts as uint8, ``K`` the most unique
    tokens any position of the batch holds, and zeros wherever a position holds fewer or is not supervised. A row's
    targets are its supervised positions in order, so a row whose collated labels supervise another count raises."""

    def __init__(self, inner: Callable[[list[dict[str, Any]]], dict[str, Any]]):
        self.inner = inner

    def __call__(self, examples: list[dict[str, Any]]) -> dict[str, Any]:
        missing = [name for name in TEACHER_TARGET_COLUMNS if name not in examples[0]]
        if missing:
            raise ValueError(
                f"The rows lack the cached teacher-target columns {missing}: the dataset was not attached to its "
                f"teacher_targets split, or remove_unused_columns dropped them."
            )
        targets = [tuple(example[name] for name in TEACHER_TARGET_COLUMNS) for example in examples]
        batch = self.inner(
            [{k: v for k, v in example.items() if k not in TEACHER_TARGET_COLUMNS} for example in examples]
        )
        supervised = batch["labels"][:, 1:] != LABEL_IGNORE_INDEX
        width = max((len(position) for ids, _ in targets for position in ids), default=0)
        target_ids = torch.zeros(*supervised.shape, max(width, 1), dtype=torch.long)
        target_counts = torch.zeros(*supervised.shape, max(width, 1), dtype=torch.uint8)
        for row, (ids, counts) in enumerate(targets):
            positions = supervised[row].nonzero().squeeze(-1)
            if positions.numel() != len(ids):
                raise ValueError(
                    f"Row {row} supervises {positions.numel()} positions after collation but its cached teacher "
                    f"targets hold {len(ids)}: the collator masks other positions than the producer's run did (a "
                    f"changed train_on_completions_only, assistant_message_template or eos set). Score the targets "
                    f"again under this run's settings."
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
