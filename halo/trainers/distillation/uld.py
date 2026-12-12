"""Universal Logit Distillation (ULD, arXiv:2402.12030) against a teacher of another tokenizer, on the token groups
:mod:`halo.data.token_alignment` aligns by bytes: each side's distribution at a group merged by the chain rule, then
compared by sorted probabilities (``uld``) or, on the vocabulary entries both tokenizers spell alike, by the generalized
JSD with sorted probabilities on the rest (``uld_hybrid``). The terms are those of TRL GOLD's ``ULDLoss`` under
``uld_token_merge_strategy: bayesian``, pinned by a test to TRL 1.19.0's values."""

import functools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from halo.data.token_alignment import (
    build_vocabulary_map,
    reject_tokenizer_without_byte_offsets,
    resolve_unicode_form,
)
from halo.kernels.logprobs import checkpointed_chunks, logit_chunk_rows
from halo.trainers.distillation.divergences import generalized_jsd_terms, has_same_token_ids, softened_log_probs

# GOLD scores the matched entries as log(p.clamp_min(1e-8)) of the merged probabilities.
_MATCHED_LOGPROB_FLOOR = math.log(1e-8)
# fp32-plane equivalents a compared chunk holds per side: its log-probs, their exp, and the sort's values and int64
# indices, where a token divergence's chunk holds about one. The hybrid's matched JSD and its zeroed copies add about
# 30%.
_SORTED_CHUNK_PLANES = 5
_HYBRID_CHUNK_PLANES = 7


@dataclass(frozen=True)
class GroupSide:
    """One model's rows of a micro-batch's compared groups, at ``(rows, columns)`` of its shifted ``[B, T - 1]``
    logits: each group's last token first, in group order, then every earlier token of a group, whose id
    ``token_ids`` and group ``token_groups`` hold."""

    rows: torch.Tensor
    columns: torch.Tensor
    token_ids: torch.Tensor
    token_groups: torch.Tensor

    def positions(self, width: int) -> torch.Tensor:
        """The rows as flat positions over a ``[B, width]`` hidden state."""
        return self.rows * width + self.columns


@dataclass(frozen=True)
class AlignedGroups:
    """The compared groups of a micro-batch: ``count`` of them, holding ``aligned_tokens`` student tokens."""

    student: GroupSide
    teacher: GroupSide
    count: int
    aligned_tokens: torch.Tensor


def _group_tokens(group_ids: torch.Tensor, key_width: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(rows, columns, keys)`` of every token in a group, ``keys`` naming its group across the batch."""
    rows, columns = (group_ids >= 0).nonzero().unbind(-1)
    return rows, columns, rows * key_width + group_ids[rows, columns]


def _kept_side(
    rows: torch.Tensor, columns: torch.Tensor, keys: torch.Tensor, input_ids: torch.Tensor, rank: torch.Tensor
) -> GroupSide:
    """Tokens come in row-major order and groups in text order, so the last tokens come in group order."""
    ranks = rank[keys]
    kept = ranks >= 0
    rows, columns, keys, ranks = rows[kept], columns[kept], keys[kept], ranks[kept]
    last_column = torch.full_like(rank, -1).scatter_reduce(0, keys, columns, "amax")
    is_last = columns == last_column[keys]
    earlier = ~is_last
    return GroupSide(
        rows=torch.cat([rows[is_last], rows[earlier]]),
        columns=torch.cat([columns[is_last], columns[earlier]]) - 1,
        token_ids=input_ids[rows[earlier], columns[earlier]],
        token_groups=ranks[earlier],
    )


def resolve_aligned_groups(
    student_group_ids: torch.Tensor,
    teacher_group_ids: torch.Tensor,
    input_ids: torch.Tensor,
    teacher_input_ids: torch.Tensor,
    supervised: torch.Tensor,
) -> AlignedGroups:
    """The groups the loss compares: each has a token on both sides, every student token supervised (``supervised`` is
    the shifted ``[B, T - 1]`` mask, so token ``t`` is supervised at ``t - 1``), and no token at position 0, which no
    logit predicts."""
    key_width = max(student_group_ids.size(1), teacher_group_ids.size(1))
    total_keys = student_group_ids.size(0) * key_width
    student_rows, student_columns, student_keys = _group_tokens(student_group_ids, key_width)
    teacher_rows, teacher_columns, teacher_keys = _group_tokens(teacher_group_ids, key_width)
    token_supervised = F.pad(supervised, (1, 0))[student_rows, student_columns]

    def count(keys: torch.Tensor) -> torch.Tensor:
        return torch.bincount(keys, minlength=total_keys)

    student_tokens = count(student_keys)
    kept = (
        (student_tokens > 0)
        & (count(student_keys[token_supervised]) == student_tokens)
        & (count(teacher_keys) > 0)
        & (count(teacher_keys[teacher_columns == 0]) == 0)
    )
    kept_keys = kept.nonzero().squeeze(-1)
    rank = torch.full((total_keys,), -1, dtype=torch.long, device=kept.device)
    rank[kept_keys] = torch.arange(kept_keys.numel(), device=kept.device)
    return AlignedGroups(
        student=_kept_side(student_rows, student_columns, student_keys, input_ids, rank),
        teacher=_kept_side(teacher_rows, teacher_columns, teacher_keys, teacher_input_ids, rank),
        count=kept_keys.numel(),
        aligned_tokens=student_tokens[kept_keys].sum(),
    )


def sorted_probability_l1(student_logprobs: torch.Tensor, teacher_logprobs: torch.Tensor) -> torch.Tensor:
    """``[rows]`` L1 distance between the two sides' probabilities sorted in descending order, the narrower side
    padded with zeros: a comparison that needs no shared vocabulary."""
    student = student_logprobs.exp().sort(dim=-1, descending=True).values
    teacher = teacher_logprobs.exp().sort(dim=-1, descending=True).values
    width = min(student.size(-1), teacher.size(-1))
    shared = (student[..., :width] - teacher[..., :width]).abs().sum(-1)
    return shared + student[..., width:].sum(-1) + teacher[..., width:].sum(-1)


def uld_terms(student_logprobs: torch.Tensor, teacher_logprobs: torch.Tensor) -> torch.Tensor:
    """``[rows, 1]``: :func:`sorted_probability_l1`."""
    return sorted_probability_l1(student_logprobs, teacher_logprobs).unsqueeze(-1)


def hybrid_uld_terms(
    student_logprobs: torch.Tensor,
    teacher_logprobs: torch.Tensor,
    *,
    vocabulary_map: tuple[torch.Tensor, torch.Tensor],
    jsd_beta: float,
) -> torch.Tensor:
    """``[rows, 2]``: the generalized JSD summed over the matched entries ``vocabulary_map`` pairs, then
    :func:`sorted_probability_l1` of the unmatched ones, the matched entries zeroed so they sort past every other."""
    student_ids, teacher_ids = vocabulary_map
    matched = generalized_jsd_terms(
        student_logprobs[..., student_ids].clamp_min(_MATCHED_LOGPROB_FLOOR),
        teacher_logprobs[..., teacher_ids].clamp_min(_MATCHED_LOGPROB_FLOOR),
        jsd_beta,
    ).sum(-1)
    unmatched = sorted_probability_l1(
        student_logprobs.index_fill(-1, student_ids, -math.inf),
        teacher_logprobs.index_fill(-1, teacher_ids, -math.inf),
    )
    return torch.stack([matched, unmatched], dim=-1)


@dataclass(frozen=True)
class GroupComparison:
    """An aligned-group loss bound to its run: ``terms`` gives ``[rows, len(weights)]`` columns of the two sides' merged
    log-probs, the loss sums them by ``weights``, ``metric_names`` names each column where there are several, and a
    compared chunk holds ``planes`` fp32 planes per side."""

    terms: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
    weights: tuple[float, ...]
    metric_names: tuple[str, ...]
    planes: int

    def combine(self, terms: torch.Tensor) -> torch.Tensor:
        """``[rows]``: the ``[rows, C]`` ``terms`` summed by ``weights``."""
        columns = terms.unbind(-1)
        combined = self.weights[0] * columns[0]
        for weight, column in zip(self.weights[1:], columns[1:], strict=True):
            combined = combined + weight * column
        return combined


def hybrid_uld_comparison(
    vocabulary_map: tuple[torch.Tensor, torch.Tensor],
    *,
    jsd_beta: float,
    matched_weight: float | None,
    teacher_width: int,
) -> GroupComparison:
    """:func:`hybrid_uld_terms` over ``vocabulary_map``, its matched term weighed by ``matched_weight`` or, where it is
    ``None``, by the matched entries' share of the teacher's ``teacher_width`` entries."""
    weight = vocabulary_map[1].numel() / teacher_width if matched_weight is None else matched_weight
    return GroupComparison(
        terms=functools.partial(hybrid_uld_terms, vocabulary_map=vocabulary_map, jsd_beta=jsd_beta),
        weights=(weight, 1 - weight),
        metric_names=("uld_matched_loss", "uld_unmatched_loss"),
        planes=_HYBRID_CHUNK_PLANES,
    )


def _build_uld_comparison(args, tokenizer, teacher_tokenizer, device) -> GroupComparison:
    return GroupComparison(terms=uld_terms, weights=(1.0,), metric_names=(), planes=_SORTED_CHUNK_PLANES)


def _build_hybrid_uld_comparison(args, tokenizer, teacher_tokenizer, device) -> GroupComparison:
    student_ids, teacher_ids = build_vocabulary_map(tokenizer, teacher_tokenizer)
    return hybrid_uld_comparison(
        (torch.tensor(student_ids, device=device), torch.tensor(teacher_ids, device=device)),
        jsd_beta=args.distill_jsd_beta,
        matched_weight=args.distill_uld_matched_weight,
        teacher_width=len(teacher_tokenizer),
    )


# Pinned by a test, with ``divergences.DIVERGENCES``, to TeacherDistillationConfig.distill_loss.
GROUP_COMPARISONS: dict[str, Callable[..., GroupComparison]] = {
    "uld": _build_uld_comparison,
    "uld_hybrid": _build_hybrid_uld_comparison,
}


def build_group_comparison(args, tokenizer, teacher_tokenizer, device: torch.device | str) -> GroupComparison:
    """``args.distill_loss`` bound to the two tokenizers, its tensors on ``device``. Raises where ``uld_hybrid``'s
    vocabularies spell no entry alike (:func:`~halo.data.token_alignment.build_vocabulary_map`). Reads tokenizers and
    config only, so a script calls it before any weight loads."""
    if args.distill_loss not in GROUP_COMPARISONS:
        raise ValueError(f"Unsupported group comparison {args.distill_loss!r}. Available: {sorted(GROUP_COMPARISONS)}")
    return GROUP_COMPARISONS[args.distill_loss](args, tokenizer, teacher_tokenizer, device)


def _earlier_token_logprobs(
    logits: Callable[..., torch.Tensor],
    rows: Sequence[torch.Tensor],
    side: GroupSide,
    count: int,
    temperature: float,
    chunk_rows: int,
) -> torch.Tensor:
    """``[count]``: per group, the summed softened log-probs of its earlier tokens."""

    def per_token(token_ids: torch.Tensor, *chunk: torch.Tensor) -> torch.Tensor:
        logprobs = softened_log_probs(logits(*chunk), temperature)
        return logprobs.gather(-1, token_ids.unsqueeze(-1)).squeeze(-1)

    logprobs = torch.cat(list(checkpointed_chunks(per_token, side.token_ids, *rows, chunk_rows=chunk_rows)))
    return logprobs.new_zeros(count).index_add(0, side.token_groups, logprobs)


def aligned_group_terms(
    student_logits: Callable[..., torch.Tensor],
    student_rows: Sequence[torch.Tensor],
    teacher_logits: Callable[..., torch.Tensor],
    teacher_rows: Sequence[torch.Tensor],
    groups: AlignedGroups,
    comparison: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    temperature: float,
    *,
    chunk_rows: int,
) -> torch.Tensor:
    """``[groups.count, C]`` ``comparison`` terms of each group's merged log-distributions. Each side's ``rows`` are
    its inputs at its :class:`GroupSide` rows, which its callable projects to ``[rows, vocab]`` logits, the teacher's
    with no gradient. A group merges by the chain rule: the softened log-probs at its last token's row plus the
    log-probs of its earlier tokens, so a one-token group keeps its plain distribution. Every pass runs a chunk of rows
    under a non-reentrant checkpoint, so no fp32 plane or sort outlives its chunk."""
    count = groups.count
    student_offsets = _earlier_token_logprobs(
        student_logits, [rows[count:] for rows in student_rows], groups.student, count, temperature, chunk_rows
    )
    with torch.no_grad():
        teacher_offsets = _earlier_token_logprobs(
            teacher_logits, [rows[count:] for rows in teacher_rows], groups.teacher, count, temperature, chunk_rows
        )
    student_inputs = len(student_rows)

    def per_group(student_offset: torch.Tensor, teacher_offset: torch.Tensor, *rows: torch.Tensor) -> torch.Tensor:
        student = softened_log_probs(student_logits(*rows[:student_inputs]), temperature)
        with torch.no_grad():
            teacher = softened_log_probs(teacher_logits(*rows[student_inputs:]), temperature)
        return comparison(student + student_offset.unsqueeze(-1), teacher + teacher_offset.unsqueeze(-1))

    last_rows = [rows[:count] for rows in (*student_rows, *teacher_rows)]
    chunks = checkpointed_chunks(per_group, student_offsets, teacher_offsets, *last_rows, chunk_rows=chunk_rows)
    return torch.cat(list(chunks))


def resolve_aligned_chunk_rows(vocab_widths: tuple[int, int], comparison: GroupComparison) -> int:
    """Rows per :func:`aligned_group_terms` chunk, sized for ``comparison``'s planes at the wider vocabulary."""
    return max(1, logit_chunk_rows(max(vocab_widths)) // comparison.planes)


def resolve_aligned_vocab_widths(config, teacher_config, tokenizer, teacher_tokenizer) -> tuple[int, int]:
    """``(student, teacher)`` widths of the compared logits, each its tokenizer's length: rows past it are embedding
    padding no token reaches. Raises where the two tokenizers share their ids, which a token-level loss compares
    exactly; where either carries no byte offsets; where a model has fewer logit rows than its tokenizer has ids; or
    where their Unicode forms are refused (:func:`resolve_unicode_form`). Reads configs and tokenizers only, so a
    script calls it before any weight loads."""
    if has_same_token_ids(tokenizer, teacher_tokenizer):
        raise ValueError(
            "The teacher's tokenizer has the student's vocabulary, ids included, so a token-level distill_loss "
            "(kl_divergence, reverse_kl, jensen_shannon, ...) compares the two exactly, logit row by logit row. uld "
            "and uld_hybrid are for a teacher of another tokenizer."
        )
    for role, model_config, role_tokenizer in (
        ("student", config, tokenizer),
        ("teacher", teacher_config, teacher_tokenizer),
    ):
        reject_tokenizer_without_byte_offsets(role_tokenizer, role)
        rows = model_config.get_text_config().vocab_size
        if rows < len(role_tokenizer):
            raise ValueError(
                f"The {role} has vocab_size={rows} logit rows and its tokenizer {len(role_tokenizer)} ids, so some "
                f"token has no logit to compare. Use the {role} checkpoint's own tokenizer."
            )
    resolve_unicode_form(tokenizer, teacher_tokenizer)
    return len(tokenizer), len(teacher_tokenizer)
