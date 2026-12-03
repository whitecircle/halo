#!/usr/bin/env python
"""``uld`` through the teacher-distillation trainer's ``compute_loss``: the value TRL 1.19.0's GOLD ``ULDLoss`` gives on
the same row, and the groups a micro-batch compares."""

import types

import pytest
import torch
from torch import nn

from halo.data.token_alignment import align_byte_spans
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.trainers.distillation.teacher_distillation import DistributedTeacherDistillationTrainer
from halo.trainers.distillation.uld import require_group_comparison, resolve_aligned_groups

# One row of TRL's GOLD inputs: byte spans of a 13-byte text, the first token of each side the unsupervised prompt.
STUDENT_VOCAB, TEACHER_VOCAB, TEMPERATURE = 11, 9, 2.0
STUDENT_SPANS = [(0, 2), (2, 3), (3, 6), (6, 8), (8, 9), (9, 12), (12, 13)]
TEACHER_SPANS = [(0, 2), (2, 4), (4, 6), (6, 9), (9, 10), (10, 13)]
STUDENT_IDS = [3, 1, 4, 1, 5, 9, 2]
TEACHER_IDS = [2, 7, 1, 8, 2, 8]
# trl.experimental.gold.ULDLoss at TRL 1.19.0, uld_token_merge_strategy=bayesian, use_extended_uld=True, both
# temperatures TEMPERATURE, uld_crossentropy_weight=0.
GOLD_LOSS = 0.40357062220573425
# GOLD runs the same fp32 ops in another order (a padded L1 sum, logsumexp of a stack): a few fp32 ulps.
GOLD_RTOL = 1e-6


def _gold_logits(rows: int, vocab: int, phase: float) -> torch.Tensor:
    t = torch.arange(rows, dtype=torch.float64).unsqueeze(1)
    v = torch.arange(vocab, dtype=torch.float64)
    return (3 * torch.sin(0.7 * t * vocab + 1.3 * v + phase) + 0.5 * torch.cos(2.1 * v - t)).float()


class _FixedLogits(nn.Module):
    def __init__(self, logits: torch.Tensor):
        super().__init__()
        self.logits = nn.Parameter(logits.unsqueeze(0).clone())

    def forward(self, input_ids, attention_mask=None, use_cache=None):
        return types.SimpleNamespace(logits=self.logits)


def _trainer(alpha: float = 1.0):
    trainer = object.__new__(DistributedTeacherDistillationTrainer)
    trainer.model = _FixedLogits(_gold_logits(len(STUDENT_IDS), STUDENT_VOCAB, 0.1))
    trainer.teacher_model = _FixedLogits(_gold_logits(len(TEACHER_IDS), TEACHER_VOCAB, 0.4)).requires_grad_(False)
    trainer.args = types.SimpleNamespace(
        distill_loss="uld",
        distill_alpha=alpha,
        distill_temperature=TEMPERATURE,
        use_chunked_distillation_loss=False,
    )
    trainer._aligned_groups = True
    trainer._vocab_widths = (STUDENT_VOCAB, TEACHER_VOCAB)
    trainer._group_comparison = require_group_comparison("uld")
    trainer._peft_has_been_casted_to_bf16 = False
    trainer.accelerator = types.SimpleNamespace(device=torch.device("cpu"))
    trainer._warned_empty_labels = True
    trainer.stored = {}
    trainer.store_metrics = lambda metrics, train_eval, rows=1: trainer.stored.update(metrics)
    return trainer


def _gold_batch() -> dict[str, torch.Tensor]:
    student_groups, teacher_groups = align_byte_spans(STUDENT_SPANS, TEACHER_SPANS)
    input_ids = torch.tensor([STUDENT_IDS])
    labels = input_ids.clone()
    labels[0, 0] = LABEL_IGNORE_INDEX
    return {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
        "labels": labels,
        "teacher_input_ids": torch.tensor([TEACHER_IDS]),
        "teacher_attention_mask": torch.ones(1, len(TEACHER_IDS), dtype=torch.long),
        "student_group_ids": torch.tensor([student_groups]),
        "teacher_group_ids": torch.tensor([teacher_groups]),
    }


def test_the_loss_is_trl_gold_s_on_the_same_row():
    trainer = _trainer()
    loss = trainer.compute_loss(trainer.model, _gold_batch())
    torch.testing.assert_close(loss.item(), GOLD_LOSS, rtol=GOLD_RTOL, atol=0)
    assert trainer.stored["aligned_token_frac"].item() == 1.0
    loss.backward()
    assert trainer.model.logits.grad.abs().sum() > 0


def test_the_cross_entropy_term_trains_under_alpha_below_one():
    trainer = _trainer(alpha=0.25)
    batch = _gold_batch()
    loss = trainer.compute_loss(trainer.model, batch)
    logits = trainer.model.logits.detach()[0, :-1]
    cross_entropy = nn.functional.cross_entropy(logits, batch["labels"][0, 1:])
    expected = 0.25 * GOLD_LOSS + 0.75 * cross_entropy.item()
    torch.testing.assert_close(loss.item(), expected, rtol=GOLD_RTOL, atol=0)
    torch.testing.assert_close(trainer.stored["sft_loss"], cross_entropy, rtol=GOLD_RTOL, atol=0)


def _groups(student, teacher, supervised):
    student_ids = torch.arange(len(student[0])).repeat(len(student), 1)
    teacher_ids = 100 + torch.arange(len(teacher[0])).repeat(len(teacher), 1)
    return resolve_aligned_groups(
        torch.tensor(student),
        torch.tensor(teacher),
        student_ids,
        teacher_ids,
        torch.tensor(supervised, dtype=torch.bool),
    )


def test_only_groups_fully_supervised_and_predicted_on_both_sides_are_compared():
    """Row 0: group 0 holds a teacher token at position 0, which no logit predicts; group 2 holds an unsupervised
    student token. Row 1: a zero-width student token and padding join no group, and every other group compares."""
    groups = _groups(
        student=[[-1, 0, 1, 1, 2, 2, 3], [-1, 0, 1, 1, 2, -1, -1]],
        teacher=[[0, 1, 2, 3, 3], [0, 0, 1, 2, -1]],
        supervised=[[1, 1, 1, 0, 1, 1], [1, 1, 1, 1, 0, 0]],
    )
    assert groups.count == 4
    # Row 0's groups 1 and 3, then row 1's 1 and 2, each side's last token in group order, then the earlier tokens.
    assert groups.student.rows.tolist() == [0, 0, 1, 1, 0, 1]
    assert groups.student.columns.tolist() == [2, 5, 2, 3, 1, 1]
    assert groups.student.token_ids.tolist() == [2, 2]
    assert groups.student.token_groups.tolist() == [0, 2]
    assert groups.teacher.rows.tolist() == [0, 0, 1, 1, 0]
    assert groups.teacher.columns.tolist() == [0, 3, 1, 2, 2]
    assert groups.teacher.token_ids.tolist() == [103]
    assert groups.teacher.token_groups.tolist() == [1]
    assert groups.aligned_tokens.item() == 6


def test_a_micro_batch_with_no_supervised_group_scores_zero_and_still_backpropagates():
    trainer = _trainer()
    batch = _gold_batch()
    batch["labels"][:] = LABEL_IGNORE_INDEX
    loss = trainer.compute_loss(trainer.model, batch)
    assert loss.item() == 0
    loss.backward()
    assert trainer.model.logits.grad is not None


def test_a_batch_collated_without_the_teacher_columns_is_refused():
    trainer = _trainer()
    batch = {k: v for k, v in _gold_batch().items() if k not in ("teacher_attention_mask", "student_group_ids")}
    with pytest.raises(ValueError, match=r"lacks \['student_group_ids', 'teacher_attention_mask'\]"):
        trainer.compute_loss(trainer.model, batch)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
