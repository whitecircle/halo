#!/usr/bin/env python3
"""The two completion-span policies of ``resolve_completion_spans`` on identical rows. Collator: starts at the
marker, a terminator must precede the next marker (else an empty ``-1`` span), a global ``eos_fallback_to_end``.
Self-distill: starts after the marker, runs to the first terminator through later markers, falls back to the row end
per span. Under both, another role's turn ends a span where the bounds name the turn opener."""

import warnings

import numpy as np
import pytest
import torch

from halo.data.completion_spans import (
    PACKED_SPAN_POLICY,
    PADDED_SPAN_POLICY,
    SELF_DISTILL_SPAN_POLICY,
    SpanBounds,
    build_training_labels,
    mask_batch_to_completion_spans,
    resolve_completion_spans,
)
from halo.data.preprocessed.tokenization import _completion_only_labels

EOS = 1
M1, M2 = 10, 11
MARKER = [M1, M2]
U, A = 20, 30
IMG = 77
IGNORE = -100

# gpt-oss's shape: every turn opens at M1, the marker M1 M2 opens only a final answer, which ends at an untracked
# <|end|> (END); another role's turn (M1 U) and a call turn (M1 C) follow, the call ending at a served stop (EOS).
END, C = 2, 40
FINAL_THEN_CALL = [M1, M2, A, END, M1, U, U, END, M1, C, A, EOS, M1, M2, A, EOS]
TURN_BOUNDS = SpanBounds(turn_opener=M1)


def _collator_spans(sequence, eos_fallback_to_end=False):
    return resolve_completion_spans(sequence, MARKER, frozenset({EOS}), eos_fallback_to_end=eos_fallback_to_end)


def _self_distill_spans(sequence):
    return resolve_completion_spans(
        sequence,
        MARKER,
        frozenset({EOS}),
        eos_fallback_to_end=True,
        include_marker=False,
        bound_by_next_start=False,
    )


def test_marker_inclusion_divergence():
    row = [U, U, M1, M2, A, A, EOS, U, M1, M2, A, A, EOS]

    assert _collator_spans(row) == ([2, 8], [6, 12])
    assert _self_distill_spans(row) == ([4, 10], [6, 12])


def test_bounding_divergence_terminator_less_turn():
    """A turn missing its EOS: the collator yields an empty -1 span; self-distill runs through the next marker to
    the first EOS, consuming that marker."""
    row = [M1, M2, A, M1, M2, A, EOS]

    assert _collator_spans(row) == ([0, 3], [-1, 6])
    assert _self_distill_spans(row) == ([2], [6])


def test_fallback_divergence_no_terminator_at_all():
    """The collator yields no usable span unless the global fallback is on; self-distill falls back to the row end
    per span."""
    row = [U, M1, M2, A, A]

    assert _collator_spans(row) == ([1], [-1])
    assert _collator_spans(row, eos_fallback_to_end=True) == ([1], [4])
    assert _self_distill_spans(row) == ([3], [4])


def test_fallback_scope_divergence_partial_terminators():
    """The collator's fallback is global, so inert here; self-distill's is per span."""
    row = [M1, M2, A, EOS, U, M1, M2, A, A]

    assert _collator_spans(row, eos_fallback_to_end=True) == ([0, 5], [3, -1])
    assert _self_distill_spans(row) == ([2, 7], [3, 8])


@pytest.mark.parametrize(
    ("bounds", "collator", "self_distill"),
    [
        # Only the markers bound a span: the first final runs on through the user turn to the call's stop.
        (None, ([0, 12], [11, 15]), ([2, 14], [11, 15])),
        (TURN_BOUNDS, ([0, 12], [-1, 15]), ([2, 14], [-1, 15])),
    ],
    ids=["markers", "turns"],
)
def test_another_roles_turn_ends_a_span_under_both_policies(bounds, collator, self_distill):
    eos = frozenset({EOS})
    assert resolve_completion_spans(FINAL_THEN_CALL, MARKER, eos, span_bounds=bounds) == collator
    assert (
        resolve_completion_spans(FINAL_THEN_CALL, MARKER, eos, span_bounds=bounds, **SELF_DISTILL_SPAN_POLICY)
        == self_distill
    )


def test_the_self_distill_scan_still_runs_through_its_own_markers():
    """gpt-oss's analysis and final blocks each open at the marker and are one completion: a turn opener the marker
    follows is no other role's turn."""
    row = [M1, M2, A, END, M1, M2, A, EOS]
    spans = resolve_completion_spans(
        row, MARKER, frozenset({EOS}), span_bounds=TURN_BOUNDS, **SELF_DISTILL_SPAN_POLICY
    )
    assert spans == ([2], [7])


def _reference_self_distill_labels(input_ids: torch.Tensor, marker: list[int], eos_ids: set[int]) -> torch.Tensor:
    """Independent reference implementation of the self-distill span loop."""
    labels = torch.full_like(input_ids, IGNORE)
    marker_t = torch.tensor(marker)
    m = marker_t.numel()
    for i in range(input_ids.shape[0]):
        row = input_ids[i]
        j = 0
        while j < row.numel() - m + 1:
            if torch.equal(row[j : j + m], marker_t):
                start = j + m
                end = row.numel()
                for k in range(start, row.numel()):
                    if row[k].item() in eos_ids:
                        end = k + 1
                        break
                labels[i, start:end] = row[start:end]
                j = end
            else:
                j += 1
    return labels


class _MarkerTokenizer:
    pad_token_id = 0
    eos_token_id = EOS
    bos_token = None

    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        return list(MARKER)

    def decode(self, ids, **kwargs):
        # A no-span row is reported through warn_completion_span_miss, which decodes the offender.
        return " ".join(str(int(token)) for token in ids)


@pytest.mark.parametrize(
    "row",
    [
        [U, U, M1, M2, A, A, EOS, U, M1, M2, A, A, EOS],  # well-formed two turns
        [M1, M2, A, M1, M2, A, EOS],  # first turn terminator-less (marker consumed)
        [U, M1, M2, A, A],  # no terminator at all (fallback to row end)
        [M1, M2, EOS, U, M1, M2, A, EOS, U],  # empty completion + trailing user
        [U, U, U],  # no marker: everything stays masked
    ],
)
def test_build_training_labels_matches_reference(row):
    """Fails if the self-distill policy drifts toward the collator policy."""
    input_ids = torch.tensor([row], dtype=torch.long)
    labels = build_training_labels(
        input_ids,
        _MarkerTokenizer(),
        response_prompt_template="<marker>",
        train_on_completions_only=True,
        eos_token_ids=frozenset({EOS}),
    )
    expected = _reference_self_distill_labels(input_ids, MARKER, {EOS})
    assert torch.equal(labels, expected), f"row={row}: got {labels.tolist()}, expected {expected.tolist()}"


@pytest.mark.parametrize("padding_side", ["right", "left"])
def test_padded_terminator_less_span_never_trains_padding(padding_side):
    """``eos_fallback_to_end`` ends such a span at the row's last position, which in a padded row is a pad, so every
    pad would become a target."""
    real = [U, M1, M2, A, A]  # marker present, NO terminator
    pad_len = 6
    pads = [_MarkerTokenizer.pad_token_id] * pad_len
    if padding_side == "right":
        row, mask = real + pads, [1] * len(real) + [0] * pad_len
    else:
        row, mask = pads + real, [0] * pad_len + [1] * len(real)

    labels = build_training_labels(
        torch.tensor([row], dtype=torch.long),
        _MarkerTokenizer(),
        response_prompt_template="<marker>",
        train_on_completions_only=True,
        attention_mask=torch.tensor([mask], dtype=torch.long),
        eos_token_ids=frozenset({EOS}),
    )[0]

    trained_pads = [i for i, v in enumerate(labels.tolist()) if v != IGNORE and mask[i] == 0]
    assert not trained_pads, f"padding trained at {trained_pads}: {labels.tolist()}"
    offset = 0 if padding_side == "right" else pad_len
    assert labels.tolist()[offset + 3 : offset + 5] == [A, A], labels.tolist()


def test_padded_terminated_span_is_unchanged_by_the_pad_guard():
    real = [U, M1, M2, A, A, EOS]
    row = real + [_MarkerTokenizer.pad_token_id] * 4
    mask = [1] * len(real) + [0] * 4
    labels = build_training_labels(
        torch.tensor([row], dtype=torch.long),
        _MarkerTokenizer(),
        response_prompt_template="<marker>",
        train_on_completions_only=True,
        attention_mask=torch.tensor([mask], dtype=torch.long),
        eos_token_ids=frozenset({EOS}),
    )[0]
    assert labels.tolist() == [IGNORE, IGNORE, IGNORE, A, A, EOS] + [IGNORE] * 4, labels.tolist()


@pytest.mark.parametrize(
    "span_policy", [SELF_DISTILL_SPAN_POLICY, PADDED_SPAN_POLICY], ids=["self_distill", "collator"]
)
def test_extra_ignore_ids_inside_a_span_stay_masked(span_policy):
    """The span refill copies from ``input_ids``, so extras masked before it come back as targets. The offline bake
    applies them after the refill, and both paths must agree."""
    row = [U, M1, M2, A, IMG, A, EOS]
    labels = build_training_labels(
        torch.tensor([row], dtype=torch.long),
        _MarkerTokenizer(),
        response_prompt_template="<marker>",
        train_on_completions_only=True,
        extra_ignore_token_ids=(IMG,),
        eos_token_ids=frozenset({EOS}),
        span_policy=span_policy,
    )[0].tolist()

    assert labels[4] == IGNORE, f"image token inside the span was restored as a target: {labels}"
    assert labels[3] == A and labels[5] == A, labels


@pytest.mark.parametrize("span_policy", [PADDED_SPAN_POLICY, PACKED_SPAN_POLICY], ids=["padded", "packed"])
@pytest.mark.parametrize(
    ("row", "extra_ignore", "span_bounds"),
    [
        ([], (), None),
        ([U, M1, M2, A, A, EOS, U, M1, M2, A, EOS], (), None),
        ([U, M1, M2, A, IMG, A, EOS], (IMG,), None),
        ([U, M1, M2, A, A], (), None),
        ([U, U, U], (), None),
        (FINAL_THEN_CALL, (), TURN_BOUNDS),
    ],
    ids=["empty", "multi_turn", "extra_ignore", "unterminated", "span_miss", "span_bounds"],
)
def test_offline_completion_only_labels_match_batch_masking(span_policy, row, extra_ignore, span_bounds):
    """The list-only offline bake path must produce bitwise-identical labels and warnings to
    ``mask_batch_to_completion_spans`` under both padded and packed policies, including with ``span_bounds`` set."""
    tok = _MarkerTokenizer()
    eos = frozenset({EOS})
    with warnings.catch_warnings(record=True) as baked_warnings:
        warnings.simplefilter("always")
        baked = _completion_only_labels(
            row,
            tok,
            "<marker>",
            [M1, M2],
            eos,
            extra_ignore_token_ids=extra_ignore,
            span_policy=span_policy,
            span_bounds=span_bounds,
        )
    ids = torch.tensor(row, dtype=torch.long).unsqueeze(0)
    with warnings.catch_warnings(record=True) as expected_warnings:
        warnings.simplefilter("always")
        expected = mask_batch_to_completion_spans(
            {"input_ids": ids, "labels": ids.clone()},
            [M1, M2],
            eos,
            train_on_last_assistant_only=False,
            response_prompt_template="<marker>",
            tokenizer=tok,
            span_policy=span_policy,
            extra_ignore_token_ids=extra_ignore,
            span_bounds=span_bounds,
        )["labels"][0].tolist()

    assert baked == expected
    assert [str(w.message) for w in baked_warnings] == [str(w.message) for w in expected_warnings]
    if not row:
        assert not baked_warnings, f"empty row must not warn: {[str(w.message) for w in baked_warnings]}"


@pytest.mark.parametrize("row", [[], [U, M1, M2, A, A, EOS]], ids=["empty", "non_empty"])
def test_offline_completion_only_labels_accept_torch_and_numpy_rows(row):
    """A dataset formatted as torch or numpy hands rows to ``_completion_only_labels`` as arrays."""
    tok = _MarkerTokenizer()
    eos = frozenset({EOS})
    expected = _completion_only_labels(row, tok, "<marker>", [M1, M2], eos, span_policy=PADDED_SPAN_POLICY)
    for array in (torch.tensor(row, dtype=torch.long), np.array(row, dtype=np.int64)):
        assert (
            _completion_only_labels(array, tok, "<marker>", [M1, M2], eos, span_policy=PADDED_SPAN_POLICY) == expected
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
