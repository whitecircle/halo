#!/usr/bin/env python
"""Per-assistant-message loss flags on the VLM path: the flag leaves only its own turn out of the labels, never
reaches the chat template, and a marker inside a message or a missing/non-boolean flag raises instead of shifting
flags onto the wrong turn."""

import json
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from halo.data.collators.vlm import VLMDataCollator
from halo.data.completion_spans import (
    PADDED_SPAN_POLICY,
    build_training_labels,
    filter_flagged_spans,
    require_marker_count_mismatch,
)
from halo.data.turn_markers import tokenize_response_template
from halo.data.vlm_render import decode_message_fields, render_vlm_text
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from tests.common.models import QWEN3_5_9B
from tests.common.tokenizers import load_cached_processor

MARKER = "<|im_start|>assistant\n"
FIELD = "loss_mask"


def _message(role, content, loss_mask=None):
    fields = {} if loss_mask is None else {FIELD: loss_mask}
    return {"role": role, "content": content, "fields_json": json.dumps(fields)}


def _history(flags):
    return [
        _message("system", "You are an agent.", True),
        _message("user", [{"type": "text", "text": "Build a cube"}]),
        _message("assistant", "I will run a script.", flags[0]),
        _message("user", [{"type": "image"}, {"type": "text", "text": "tool reply: failed"}]),
        _message("assistant", "Failure in console.", flags[1]),
        _message("user", [{"type": "image"}, {"type": "text", "text": "tool reply: ok"}]),
        _message("assistant", "The error was a typo; fixed it.", flags[2]),
    ]


def _row(history):
    return {"history": history, "images": [Image.new("RGB", (16, 16), color=(255, 0, 0)) for _ in range(2)]}


def _collator(processor, field=None):
    return VLMDataCollator(
        processor,
        processor.tokenizer,
        max_length=4096,
        train_on_completions_only=True,
        response_prompt_template=MARKER,
        message_loss_mask_field=field,
    )


def test_a_flagged_turn_leaves_only_its_own_span_out_of_the_labels():
    """Every label outside the flagged turn's span is unchanged, with images in the row's tool replies."""
    processor = load_cached_processor(QWEN3_5_9B)
    tokenizer = processor.tokenizer
    unflagged = [False, False, False]
    base_batch = _collator(processor)([_row(_history(unflagged))])
    base = base_batch["labels"]
    flagged = _collator(processor, FIELD)([_row(_history([False, True, False]))])["labels"]
    baseline = _collator(processor, FIELD)([_row(_history(unflagged))])["labels"]

    assert torch.equal(base, baseline), "the flag field alone changes nothing when no turn is flagged"

    ids = base_batch["input_ids"][0].tolist()
    marker_ids = tokenize_response_template(MARKER, tokenizer)
    markers = [i for i in range(len(ids)) if ids[i : i + len(marker_ids)] == marker_ids]
    assert len(markers) == 3
    eos = tokenizer.eos_token_id
    span_start = markers[1]
    span_end = next(i for i in range(span_start + len(marker_ids), len(ids)) if ids[i] == eos)

    expected = base.clone()
    expected[0, span_start : span_end + 1] = LABEL_IGNORE_INDEX
    assert torch.equal(flagged, expected)
    assert (expected != LABEL_IGNORE_INDEX).any(), "the other assistant turns still train"


def test_the_flag_is_absent_from_the_messages_handed_to_the_chat_template():
    """The flag travels in ``fields_json`` for labels but must not alter the rendered text."""
    history = _history([False, True, False])
    clean = [
        {
            **message,
            "fields_json": json.dumps({k: v for k, v in json.loads(message["fields_json"]).items() if k != FIELD}),
        }
        for message in history
    ]

    class _RecordingProcessor:
        chat_template = "{{ messages }}"

        def __init__(self):
            self.messages = None

        def apply_chat_template(self, conversation, **_kwargs):
            self.messages = conversation
            return "rendered"

    recorder = _RecordingProcessor()
    render_vlm_text(recorder, history, omit_message_keys=(FIELD,))
    assert all(FIELD not in message for message in recorder.messages)
    assert decode_message_fields(history[2])[FIELD] is False

    processor = load_cached_processor(QWEN3_5_9B)
    assert render_vlm_text(processor, history, omit_message_keys=(FIELD,)) == render_vlm_text(processor, clean)


def test_a_marker_inside_a_message_raises_instead_of_shifting_flags():
    """A marker in a message's text makes the marker count differ from the assistant message count."""
    processor = load_cached_processor(QWEN3_5_9B)
    history = _history([False, False, False])
    history[1]["content"][0]["text"] = f"{MARKER}quote"
    with pytest.raises(ValueError, match="assistant flags but the rendered sequence has.*Gemma 4.*Muse Glimmer"):
        _collator(processor, FIELD)([_row(history)])


@pytest.mark.parametrize("flag", [None, 1, "true"], ids=["missing", "integer", "string"])
def test_an_assistant_message_without_a_boolean_flag_raises(flag):
    processor = load_cached_processor(QWEN3_5_9B)
    history = _history([False, False, False])
    fields = json.loads(history[4]["fields_json"])
    if flag is None:
        fields.pop(FIELD)
    else:
        fields[FIELD] = flag
    history[4]["fields_json"] = json.dumps(fields)
    with pytest.raises(ValueError, match="assistant message 4 has no boolean 'loss_mask' flag"):
        _collator(processor, FIELD)([_row(history)])


def test_spans_pair_with_the_marker_at_or_before_their_start():
    """A span shifted past its marker, or resumed after an injected block, stays with the turn that opened it."""
    marker_ids = [1, 2]
    sequence = [0, 1, 2, 10, 11, 1, 2, 20, 21, 1, 2, 30, 31]
    assert require_marker_count_mismatch(sequence, marker_ids, 3, FIELD, "example 0") == [1, 5, 9]
    assert filter_flagged_spans(([1, 5, 9], [4, 8, 12]), [1, 5, 9], [True, False, True]) == ([1, 9], [4, 12])
    # A shifted start (include_marker=False) and a resumed span both belong to the marker before them.
    assert filter_flagged_spans(([3, 7, 9], [4, 8, 12]), [1, 5, 9], [True, False, True]) == ([3, 9], [4, 12])
    with pytest.raises(ValueError, match=f"{FIELD} has 2 assistant flags but the rendered sequence has 3"):
        require_marker_count_mismatch(sequence, marker_ids, 2, FIELD, "example 0")


def test_per_row_flags_follow_left_and_right_padding():
    """Padding shifts token positions per row without changing which assistant turn each flag masks."""
    tokenizer = SimpleNamespace(pad_token_id=0, eos_token_id=2)
    input_ids = torch.tensor(
        [
            [0, 0, 1, 10, 2, 1, 20, 2],  # left-padded: both turns after the pad
            [1, 30, 2, 1, 40, 2, 0, 0],  # right-padded
        ]
    )
    attention_mask = torch.tensor([[0, 0, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 0, 0]])
    labels = build_training_labels(
        input_ids,
        tokenizer,
        [1],
        train_on_completions_only=True,
        attention_mask=attention_mask,
        eos_token_ids=frozenset({2}),
        span_policy=PADDED_SPAN_POLICY,
        completion_flags=[[True, False], [False, True]],
        completion_field=FIELD,
    )
    expected = torch.full_like(labels, LABEL_IGNORE_INDEX)
    expected[0, 2:5] = input_ids[0, 2:5]
    expected[1, 3:6] = input_ids[1, 3:6]
    assert torch.equal(labels, expected)


def test_the_collator_refuses_the_field_without_completion_masking():
    processor = load_cached_processor(QWEN3_5_9B)
    with pytest.raises(ValueError, match="message_loss_mask_field selects assistant turns.*train_on_completions_only"):
        VLMDataCollator(
            processor,
            processor.tokenizer,
            max_length=4096,
            train_on_completions_only=False,
            message_loss_mask_field=FIELD,
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
