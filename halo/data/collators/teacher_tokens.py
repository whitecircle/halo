"""The collator of a teacher-aligned text batch: the student's columns through the run's own collator, the teacher's
tokens and both sides' group ids padded beside them."""

from collections.abc import Callable
from typing import Any

import torch

from halo.data.token_alignment import ALIGNED_ROW_COLUMNS

# What the collator adds to the student's batch, none of it a student-forward input.
TEACHER_BATCH_COLUMNS = (*ALIGNED_ROW_COLUMNS, "teacher_attention_mask")


class TeacherTokensCollator:
    """Wraps ``inner``, the student's collator, which never sees :data:`ALIGNED_ROW_COLUMNS`. ``teacher_input_ids`` are
    right-padded with ``teacher_attention_mask`` beside them; ``student_group_ids`` sit at the student's attended
    positions, so any padding side and ``pad_to_multiple_of`` keep them in step, and ``-1`` pads both group columns."""

    def __init__(self, inner: Callable[[list[dict[str, Any]]], dict[str, Any]]):
        self.inner = inner

    def __call__(self, examples: list[dict[str, Any]]) -> dict[str, Any]:
        missing = [name for name in ALIGNED_ROW_COLUMNS if name not in examples[0]]
        if missing:
            raise ValueError(
                f"The teacher-aligned rows lack {missing}: the dataset was mapped without the teacher tokenizer, or "
                f"remove_unused_columns dropped them. Map it through prepare_chat_text_split with teacher_tokenizer."
            )
        aligned = [{name: example[name] for name in ALIGNED_ROW_COLUMNS} for example in examples]
        batch = self.inner(
            [{k: v for k, v in example.items() if k not in ALIGNED_ROW_COLUMNS} for example in examples]
        )
        if "attention_mask" not in batch:
            raise ValueError("The student's collator returned no attention_mask to place the student's group ids by.")
        attended = batch["attention_mask"].bool()
        student_groups = torch.full_like(batch["input_ids"], -1)
        for row, columns in enumerate(aligned):
            if attended[row].sum() != len(columns["student_group_ids"]):
                raise ValueError(
                    f"Row {row} attends {int(attended[row].sum())} student positions but carries "
                    f"{len(columns['student_group_ids'])} student group ids: the student's collator changed its tokens."
                )
            student_groups[row, attended[row]] = torch.as_tensor(columns["student_group_ids"], dtype=torch.long)
        width = max(len(columns["teacher_input_ids"]) for columns in aligned)
        teacher_ids = torch.zeros(len(aligned), width, dtype=torch.long)
        teacher_mask = torch.zeros_like(teacher_ids)
        teacher_groups = torch.full_like(teacher_ids, -1)
        for row, columns in enumerate(aligned):
            length = len(columns["teacher_input_ids"])
            teacher_ids[row, :length] = torch.as_tensor(columns["teacher_input_ids"], dtype=torch.long)
            teacher_mask[row, :length] = 1
            teacher_groups[row, :length] = torch.as_tensor(columns["teacher_group_ids"], dtype=torch.long)
        batch.update(
            teacher_input_ids=teacher_ids,
            teacher_attention_mask=teacher_mask,
            student_group_ids=student_groups,
            teacher_group_ids=teacher_groups,
        )
        return batch
