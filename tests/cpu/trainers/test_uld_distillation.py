#!/usr/bin/env python
"""``uld`` and ``uld_hybrid`` through the teacher-distillation trainer's ``compute_loss``: the values TRL 1.19.0's GOLD
``ULDLoss`` gives on the same row, the groups a micro-batch compares, a real tool-use row's, zero for one tokenizer on
both sides, ``jensen_shannon`` left bitwise as it was when its log-prob core was split out for the hybrid's matched
term, and the GPU rows that run every aligned loss."""

import math
import shlex
import types
from collections import defaultdict
from typing import get_args

import pytest
import torch
from torch import nn

from halo.configs.distillation import AlignedGroupDistillLoss
from halo.data.collators.factory import select_data_collator
from halo.data.collators.teacher_tokens import TeacherTokensCollator
from halo.data.pipeline.text_rows import build_chat_row_processor
from halo.data.token_alignment import align_byte_spans
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.trainers.distillation.divergences import generalized_jsd_loss, softened_log_probs, temperature_rescaled
from halo.trainers.distillation.teacher_distillation import DistributedTeacherDistillationTrainer
from halo.trainers.distillation.uld import build_group_comparison, hybrid_uld_comparison, resolve_aligned_groups
from tests.common.models import GLM4_FLASH, QWEN3_0_6B
from tests.common.tokenizers import load_cached_tokenizer
from tests.gpu.manifest import MANIFEST

# One row of TRL's GOLD inputs: byte spans of a 13-byte text, the first token of each side the unsupervised prompt.
STUDENT_VOCAB, TEACHER_VOCAB, TEMPERATURE = 11, 9, 2.0
STUDENT_SPANS = [(0, 2), (2, 3), (3, 6), (6, 8), (8, 9), (9, 12), (12, 13)]
TEACHER_SPANS = [(0, 2), (2, 4), (4, 6), (6, 9), (9, 10), (10, 13)]
STUDENT_IDS = [3, 1, 4, 1, 5, 9, 2]
TEACHER_IDS = [2, 7, 1, 8, 2, 8]
# (student id, teacher id) of the entries both vocabularies spell alike; adaptive weight 4 / TEACHER_VOCAB.
MATCHED = [(4, 0), (1, 2), (7, 5), (9, 8)]
# trl.experimental.gold.ULDLoss at TRL 1.19.0, uld_token_merge_strategy=bayesian, use_extended_uld=True, both
# temperatures TEMPERATURE, uld_crossentropy_weight=0: (distill_loss, beta, matched weight, logit scale) -> (loss,
# matched, unmatched). At scale 12 the matched log-probs fall below the 1e-8 floor GOLD clamps them to.
GOLD_VALUES = {
    ("uld", 0.5, None, 1.0): (0.40357062220573425, None, None),
    ("uld_hybrid", 0.5, None, 1.0): (0.1697036474943161, 0.03896164521574974, 0.27429723739624023),
    ("uld_hybrid", 0.3, 0.7, 1.0): (0.10916686058044434, 0.038396697491407394, 0.27429723739624023),
    ("uld_hybrid", 0.5, None, 12.0): (0.1867624968290329, 1.8314127601115615e-06, 0.3361710011959076),
}
# GOLD runs the same fp32 ops in another order (a padded L1 sum, logsumexp of a stack): a few fp32 ulps.
GOLD_RTOL = 1e-6
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "add",
            "description": "Add two numbers.",
            "parameters": {"type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}}},
        },
    }
]
USER_TEXT, TOOL_RESULT = "What is 2+2? Use the tool.", "4"
# The call's arguments are JSON text, the wire form.
TOOL_CONVERSATION = [
    {"role": "user", "content": USER_TEXT},
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "add", "arguments": '{"a": 2, "b": 2}'}}
        ],
    },
    {"role": "tool", "tool_call_id": "call_1", "content": TOOL_RESULT},
    {"role": "assistant", "content": "The sum is 4."},
]


def _gold_logits(rows: int, vocab: int, phase: float, scale: float) -> torch.Tensor:
    t = torch.arange(rows, dtype=torch.float64).unsqueeze(1)
    v = torch.arange(vocab, dtype=torch.float64)
    return scale * (3 * torch.sin(0.7 * t * vocab + 1.3 * v + phase) + 0.5 * torch.cos(2.1 * v - t)).float()


class _FixedLogits(nn.Module):
    def __init__(self, logits: torch.Tensor):
        """``logits`` of one row, ``[T, V]``, or of a batch, ``[B, T, V]``."""
        super().__init__()
        self.logits = nn.Parameter((logits if logits.dim() == 3 else logits.unsqueeze(0)).clone())

    def forward(self, input_ids, attention_mask=None, use_cache=None):
        return types.SimpleNamespace(logits=self.logits)


def _trainer(
    distill_loss: str = "uld",
    jsd_beta: float = 0.5,
    matched_weight: float | None = None,
    scale: float = 1.0,
    alpha: float = 1.0,
    teacher_vocab: int = TEACHER_VOCAB,
):
    trainer = object.__new__(DistributedTeacherDistillationTrainer)
    trainer.model = _FixedLogits(_gold_logits(len(STUDENT_IDS), STUDENT_VOCAB, 0.1, scale))
    trainer.teacher_model = _FixedLogits(_gold_logits(len(TEACHER_IDS), teacher_vocab, 0.4, scale)).requires_grad_(
        False
    )
    trainer.args = types.SimpleNamespace(
        distill_loss=distill_loss,
        distill_alpha=alpha,
        distill_temperature=TEMPERATURE,
        use_chunked_distillation_loss=False,
    )
    trainer._aligned_groups = True
    trainer._vocab_widths = (STUDENT_VOCAB, teacher_vocab)
    vocabulary_map = tuple(torch.tensor(ids) for ids in zip(*sorted(MATCHED, key=lambda pair: pair[1]), strict=True))
    trainer._group_comparison = (
        hybrid_uld_comparison(
            vocabulary_map, jsd_beta=jsd_beta, matched_weight=matched_weight, teacher_width=teacher_vocab
        )
        if distill_loss == "uld_hybrid"
        else build_group_comparison(trainer.args, None, None, "cpu")
    )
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


@pytest.mark.parametrize(("case", "expected"), GOLD_VALUES.items(), ids=[str(case) for case in GOLD_VALUES])
def test_the_loss_is_trl_gold_s_on_the_same_row(case, expected):
    trainer = _trainer(*case)
    loss = trainer.compute_loss(trainer.model, _gold_batch())
    loss_value, matched, unmatched = expected
    assert torch.isfinite(loss)
    torch.testing.assert_close(loss.item(), loss_value, rtol=GOLD_RTOL, atol=0)
    if matched is not None:
        torch.testing.assert_close(trainer.stored["uld_matched_loss"].item(), matched, rtol=GOLD_RTOL, atol=0)
        torch.testing.assert_close(trainer.stored["uld_unmatched_loss"].item(), unmatched, rtol=GOLD_RTOL, atol=0)
    assert trainer.stored["aligned_token_frac"].item() == 1.0
    loss.backward()
    assert trainer.model.logits.grad.abs().sum() > 0


def _reference_loss(trainer) -> float:
    """The mean over the GOLD row's compared groups, in fp64, one group at a time: each side's softened log-probs at
    its group's last token plus those of its earlier tokens, then the L1 distance of the sorted probabilities, the
    narrower side padded with zeros. A group holding a token at position 0 is not compared."""
    student_groups, teacher_groups = align_byte_spans(STUDENT_SPANS, TEACHER_SPANS)

    def merged(model, ids, groups, group):
        logprobs = torch.log_softmax(model.logits[0].detach().double() / TEMPERATURE, dim=-1)
        *earlier, last = [position for position, member in enumerate(groups) if member == group]
        return logprobs[last - 1] + sum(logprobs[position - 1, ids[position]] for position in earlier)

    terms = []
    for group in sorted(set(student_groups) - {-1}):
        if student_groups.index(group) == 0 or teacher_groups.index(group) == 0:
            continue
        student = merged(trainer.model, STUDENT_IDS, student_groups, group).exp().sort(descending=True).values
        teacher = merged(trainer.teacher_model, TEACHER_IDS, teacher_groups, group).exp().sort(descending=True).values
        width = max(student.numel(), teacher.numel())
        padded = [nn.functional.pad(side, (0, width - side.numel())) for side in (student, teacher)]
        terms.append((padded[0] - padded[1]).abs().sum())
    return torch.stack(terms).mean().item()


def test_a_teacher_wider_than_the_student_adds_its_probabilities_past_the_student_s_width():
    """The recipes' teacher has the larger vocabulary. The reference reproduces GOLD's value on the row first."""
    torch.testing.assert_close(
        _reference_loss(_trainer()), GOLD_VALUES[("uld", 0.5, None, 1.0)][0], rtol=GOLD_RTOL, atol=0
    )
    trainer = _trainer(teacher_vocab=STUDENT_VOCAB + 4)
    loss = trainer.compute_loss(trainer.model, _gold_batch())
    torch.testing.assert_close(loss.item(), _reference_loss(trainer), rtol=GOLD_RTOL, atol=0)


def test_the_cross_entropy_term_trains_under_alpha_below_one():
    trainer = _trainer("uld", 0.5, None, alpha=0.25)
    batch = _gold_batch()
    loss = trainer.compute_loss(trainer.model, batch)
    logits = trainer.model.logits.detach()[0, :-1]
    cross_entropy = nn.functional.cross_entropy(logits, batch["labels"][0, 1:])
    expected = 0.25 * GOLD_VALUES[("uld", 0.5, None, 1.0)][0] + 0.75 * cross_entropy.item()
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


@pytest.mark.parametrize("distill_loss", ["uld", "uld_hybrid"])
def test_a_micro_batch_with_no_supervised_group_scores_zero_and_still_backpropagates(distill_loss):
    trainer = _trainer(distill_loss, 0.5, None)
    batch = _gold_batch()
    batch["labels"][:] = LABEL_IGNORE_INDEX
    loss = trainer.compute_loss(trainer.model, batch)
    assert loss.item() == 0
    assert trainer.stored["aligned_token_frac"].item() == 0
    loss.backward()
    assert trainer.model.logits.grad is not None


def test_a_batch_collated_without_the_teacher_columns_is_refused():
    trainer = _trainer("uld", 0.5, None)
    batch = {k: v for k, v in _gold_batch().items() if k not in ("teacher_attention_mask", "student_group_ids")}
    with pytest.raises(ValueError, match=r"lacks \['student_group_ids', 'teacher_attention_mask'\]"):
        trainer.compute_loss(trainer.model, batch)


def _tool_batch(student, teacher) -> dict[str, torch.Tensor]:
    """The tool-use row through the training data path: rendered with the student's template and its tools, aligned with
    the teacher's tokens of the same text, and collated completions-only."""
    process = build_chat_row_processor(
        student,
        4096,
        "messages",
        tools_field="tools",
        eos_token_ids=frozenset({student.eos_token_id}),
        teacher_tokenizer=teacher,
    )
    row = process({"messages": TOOL_CONVERSATION, "tools": TOOLS})
    inner = select_data_collator(
        student, train_on_completions_only=True, assistant_message_template="<|im_start|>assistant\n"
    )
    return TeacherTokensCollator(inner)([row])


def _fragment_positions(tokenizer, ids: list[int], fragment: str) -> list[int]:
    """The positions of the tokens spelling the first ``fragment`` in the text ``ids`` decode to."""
    ends = [len(tokenizer.decode(ids[: index + 1])) for index in range(len(ids))]
    start = tokenizer.decode(ids).index(fragment)
    stop = start + len(fragment)
    spans = zip([0, *ends[:-1]], ends, strict=True)
    return [index for index, (begin, end) in enumerate(spans) if end > start and begin < stop]


def _seeded_logits(rows: int, vocab: int, seed: int) -> torch.Tensor:
    return torch.randn(rows, vocab, generator=torch.Generator().manual_seed(seed))


def _trainer_on(student_logits: torch.Tensor, teacher_logits: torch.Tensor, distill_loss: str = "uld"):
    trainer = _trainer(distill_loss)
    trainer.model = _FixedLogits(student_logits)
    trainer.teacher_model = _FixedLogits(teacher_logits).requires_grad_(False)
    trainer._vocab_widths = (student_logits.size(-1), teacher_logits.size(-1))
    return trainer


def test_a_tool_row_compares_only_the_groups_inside_its_assistant_spans():
    """Qwen3's template renders the tools, the call and the tool result. GLM-4.7-Flash reads Qwen3's ChatML markers as
    plain text, so a group joins a supervised ``<|im_end|>`` to the unsupervised newline after it: it crosses a span
    edge, and is dropped like the user and tool-result groups."""
    student, teacher = load_cached_tokenizer(QWEN3_0_6B), load_cached_tokenizer(GLM4_FLASH)
    batch = _tool_batch(student, teacher)
    ids = batch["input_ids"][0].tolist()
    supervised = (batch["labels"][0] != LABEL_IGNORE_INDEX).tolist()
    tool_result = _fragment_positions(student, ids, f"<tool_response>\n{TOOL_RESULT}\n</tool_response>")
    user = _fragment_positions(student, ids, USER_TEXT)
    assert tool_result and user and not any(supervised[index] for index in tool_result + user)

    student_groups, teacher_groups = batch["student_group_ids"][0].tolist(), batch["teacher_group_ids"][0].tolist()
    members = defaultdict(list)
    for index, group in enumerate(student_groups):
        members[group].append(supervised[index])
    compared = {group for group, flags in members.items() if group >= 0 and all(flags)}
    crossing = {group for group, flags in members.items() if any(flags) and not all(flags)}
    assert crossing, "the row must hold a group with a supervised and an unsupervised token"
    # Logit row r predicts token r + 1.
    dropped_rows = [index - 1 for index, group in enumerate(student_groups) if group not in compared and index]
    compared_rows = [index - 1 for index, group in enumerate(student_groups) if group in compared]
    crossing_rows = [
        index - 1 for index, group in enumerate(student_groups) if group in crossing and supervised[index]
    ]
    teacher_dropped_rows = [index - 1 for index, group in enumerate(teacher_groups) if group not in compared and index]
    teacher_compared_rows = [index - 1 for index, group in enumerate(teacher_groups) if group in compared]

    student_logits = _seeded_logits(len(ids), len(student), seed=0)
    teacher_logits = _seeded_logits(len(teacher_groups), len(teacher), seed=1)
    trainer = _trainer_on(student_logits, teacher_logits)
    loss = trainer.compute_loss(trainer.model, batch)
    loss.backward()
    gradient = trainer.model.logits.grad[0]
    assert (gradient[crossing_rows] == 0).all(), "a group crossing a span edge must not train its supervised tokens"
    assert (gradient[dropped_rows] == 0).all()
    assert (gradient[compared_rows].abs().sum(-1) > 0).all()

    noise = 5 * _seeded_logits(*teacher_logits.shape, seed=2)
    at_dropped, at_compared = teacher_logits.clone(), teacher_logits.clone()
    at_dropped[teacher_dropped_rows] += noise[teacher_dropped_rows]
    at_compared[teacher_compared_rows] += noise[teacher_compared_rows]
    for perturbed, unchanged in ((at_dropped, True), (at_compared, False)):
        trainer = _trainer_on(student_logits, perturbed)
        assert torch.equal(trainer.compute_loss(trainer.model, batch).detach(), loss.detach()) == unchanged


def test_one_tokenizer_on_both_sides_with_equal_logits_scores_zero():
    """Below the refusal of one tokenizer for ``uld`` (``resolve_aligned_vocab_widths``), every group is one token per
    side, so equal logits give equal sorted probabilities: the same fp32 ops on the same values, exactly zero."""
    qwen = load_cached_tokenizer(QWEN3_0_6B)
    batch = _tool_batch(qwen, qwen)
    positions = torch.arange(batch["input_ids"].size(1)).unsqueeze(0)
    assert torch.equal(batch["teacher_input_ids"], batch["input_ids"])
    assert torch.equal(batch["student_group_ids"], positions) and torch.equal(batch["teacher_group_ids"], positions)

    logits = _seeded_logits(positions.size(1), len(qwen), seed=0)
    trainer = _trainer_on(logits, logits)
    assert trainer.compute_loss(trainer.model, batch).item() == 0
    assert trainer.stored["aligned_token_frac"].item() == 1.0, "every supervised token must be compared"
    trainer = _trainer_on(logits, logits + 0.5 * _seeded_logits(*logits.shape, seed=1))
    assert trainer.compute_loss(trainer.model, batch).item() > 1e-2


# Compared groups per row, one token on each side each; the first token of a row is its unsupervised prompt.
# (compared groups, student tokens per group) of each row; the teacher spells every group as one token.
POOLED_ROWS = ((10, 1), (3, 2), (4, 1))
_STUDENT_COLUMNS = ("input_ids", "attention_mask", "labels", "student_group_ids")


def _pooled_batch() -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    """``(batch, student logits, teacher logits)`` of :data:`POOLED_ROWS`, right-padded. Each row's first token is a
    group of its own that no logit predicts, so it is never compared."""
    student_lengths = [1 + groups * tokens for groups, tokens in POOLED_ROWS]
    student_groups = torch.full((len(POOLED_ROWS), max(student_lengths)), -1)
    teacher_groups = torch.full((len(POOLED_ROWS), max(groups for groups, _ in POOLED_ROWS) + 1), -1)
    for row, (groups, tokens) in enumerate(POOLED_ROWS):
        student_groups[row, : student_lengths[row]] = torch.arange(groups + 1).repeat_interleave(
            torch.tensor([1] + [tokens] * groups)
        )
        teacher_groups[row, : groups + 1] = torch.arange(groups + 1)
    student_attended, teacher_attended = student_groups >= 0, teacher_groups >= 0
    generator = torch.Generator().manual_seed(0)
    input_ids = torch.randint(0, STUDENT_VOCAB, student_groups.shape, generator=generator) * student_attended
    labels = input_ids.masked_fill(~student_attended, LABEL_IGNORE_INDEX)
    labels[:, 0] = LABEL_IGNORE_INDEX
    batch = {
        "input_ids": input_ids,
        "attention_mask": student_attended.long(),
        "labels": labels,
        "teacher_input_ids": torch.randint(0, TEACHER_VOCAB, teacher_groups.shape, generator=generator)
        * teacher_attended,
        "teacher_attention_mask": teacher_attended.long(),
        "student_group_ids": student_groups,
        "teacher_group_ids": teacher_groups,
    }
    student_logits = 3 * torch.randn(*student_groups.shape, STUDENT_VOCAB, generator=generator)
    teacher_logits = 3 * torch.randn(*teacher_groups.shape, TEACHER_VOCAB, generator=generator)
    return batch, student_logits, teacher_logits


@pytest.mark.parametrize("distill_loss", ["uld", "uld_hybrid"])
def test_the_loss_and_its_terms_pool_every_compared_group_of_the_micro_batch(distill_loss):
    """One mean over the micro-batch's groups: each row's own value weighted by its group count. A mean of the rows'
    means, or a mean weighted by each row's student tokens, differs here by more than the tolerance."""
    batch, student_logits, teacher_logits = _pooled_batch()
    trainer = _trainer_on(student_logits, teacher_logits, distill_loss)
    loss = trainer.compute_loss(trainer.model, batch).item()
    pooled = {"loss": loss, **{name: trainer.stored[name].item() for name in trainer._group_comparison.metric_names}}
    per_row = defaultdict(list)
    for row, (groups, tokens) in enumerate(POOLED_ROWS):
        student_length, teacher_length = 1 + groups * tokens, 1 + groups
        row_batch = {
            key: value[row : row + 1, : student_length if key in _STUDENT_COLUMNS else teacher_length]
            for key, value in batch.items()
        }
        row_trainer = _trainer_on(
            student_logits[row, :student_length], teacher_logits[row, :teacher_length], distill_loss
        )
        per_row["loss"].append(row_trainer.compute_loss(row_trainer.model, row_batch).item())
        for name in row_trainer._group_comparison.metric_names:
            per_row[name].append(row_trainer.stored[name].item())
    assert pooled.keys() == per_row.keys() == ({"loss"} | set(trainer._group_comparison.metric_names))
    group_counts = [groups for groups, _ in POOLED_ROWS]
    token_counts = [groups * tokens for groups, tokens in POOLED_ROWS]
    for name, values in per_row.items():
        weighted = sum(count * value for count, value in zip(group_counts, values, strict=True)) / sum(group_counts)
        torch.testing.assert_close(pooled[name], weighted, rtol=1e-6, atol=0)
        by_tokens = sum(count * value for count, value in zip(token_counts, values, strict=True)) / sum(token_counts)
        assert abs(sum(values) / len(values) - weighted) > 1e-3, f"{name}: the row means do not tell the two apart"
        assert abs(by_tokens - weighted) > 1e-3, f"{name}: the student-token weights do not tell the two apart"


def _reference_generalized_jsd(student_logits, teacher_logits, temperature, jsd_beta):
    """GKD's generalized JSD (arXiv:2306.13649 Eq. 1), ``β·KL(q || M) + (1 - β)·KL(p || M)`` with
    ``M = β·q + (1 - β)·p``, of the student's ``p`` and the teacher's ``q``, from the softened logits to the ``T**2``
    rescale in one function, the exact forward and reverse KL at ``β = 0`` and ``β = 1``."""
    student_logprobs = softened_log_probs(student_logits, temperature)
    teacher_logprobs = softened_log_probs(teacher_logits.detach(), temperature)
    if jsd_beta == 0.0:
        return temperature_rescaled(teacher_logprobs.exp() * (teacher_logprobs - student_logprobs), temperature)
    if jsd_beta == 1.0:
        return temperature_rescaled(student_logprobs.exp() * (student_logprobs - teacher_logprobs), temperature)
    mixture_logprobs = torch.logaddexp(teacher_logprobs + math.log(jsd_beta), student_logprobs + math.log1p(-jsd_beta))
    teacher_term = teacher_logprobs.exp() * (teacher_logprobs - mixture_logprobs)
    student_term = student_logprobs.exp() * (student_logprobs - mixture_logprobs)
    return temperature_rescaled(jsd_beta * teacher_term + (1.0 - jsd_beta) * student_term, temperature)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("temperature", [1.0, 2.0])
@pytest.mark.parametrize("beta", [0.0, 0.3, 0.5, 1.0])
def test_jensen_shannon_is_gkd_eq1_bitwise(beta, temperature, dtype):
    generator = torch.Generator().manual_seed(0)
    student = (4 * torch.randn(3, 5, 64, generator=generator)).to(dtype).requires_grad_()
    teacher = (4 * torch.randn(3, 5, 64, generator=generator)).to(dtype)
    teacher[0, 0, :7] = -math.inf
    loss = generalized_jsd_loss(student, teacher, temperature, jsd_beta=beta)
    (gradient,) = torch.autograd.grad(loss.sum(), student)
    reference = _reference_generalized_jsd(student, teacher, temperature, beta)
    (reference_gradient,) = torch.autograd.grad(reference.sum(), student)
    # Bitwise, a NaN where the reference gradient has one: the floored -inf logits overflow reverse KL's gradient.
    torch.testing.assert_close(loss, reference, rtol=0, atol=0)
    torch.testing.assert_close(gradient, reference_gradient, rtol=0, atol=0, equal_nan=True)


def test_the_gpu_rows_run_every_aligned_loss_in_every_mode_with_and_without_chunks():
    """A loss added to ``AlignedGroupDistillLoss`` and missing from the manifest's rows would run on no GPU."""
    launched = [
        shlex.split(args) for args, _ in MANIFEST["trainers/other/test_uld_distillation_parallel.py"].launches()
    ]
    rows = [(args[args.index("--mode") + 1], args[args.index("--loss") + 1], "--chunked" in args) for args in launched]
    modes = {mode for mode, _, _ in rows}
    assert modes == {"ep2", "tp2", "single"}
    expected = {
        (mode, loss, chunked)
        for mode in modes
        for loss in get_args(AlignedGroupDistillLoss)
        for chunked in (False, True)
    }
    assert sorted(rows) == sorted(expected)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
