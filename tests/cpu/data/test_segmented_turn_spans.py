#!/usr/bin/env python
"""A turn the chat template writes in segments, each opening at the marker and all but the last closed by a special
token that ends no turn (Muse Glimmer's ``<|eom|>``), trains as one span under the marker-bound policies: the probe
reads that closer off the template, and the padded collator trains the reasoning and every tool call. A closer before
another role's turn or not right before the next marker, a cut last segment and a template writing one segment per
reply keep the spans they had. gpt-oss under ``<|start|>assistant`` closes its analysis channel the same way."""

import pytest

from halo.data.collators.padded import DataCollatorForCompletionOnlyLM
from halo.data.completion_spans import (
    PACKED_SPAN_POLICY,
    PADDED_SPAN_POLICY,
    SELF_DISTILL_SPAN_POLICY,
    SpanBounds,
    find_segment_closer,
    resolve_completion_spans,
    resolve_span_bounds,
)
from tests.common.models import GPT_OSS_20B
from tests.common.repo import REPO_ROOT
from tests.common.tiny_models import word_level_tokenizer
from tests.common.tokenizers import load_cached_tokenizer, resolve_cached_eos_token_ids
from tests.common.trained_spans import trained_pieces

START, ASSISTANT, USER, TOOL, CLOSER, EOS = 9, 10, 11, 12, 7, 8
MARKER = [START, ASSISTANT]
BOUNDS = SpanBounds(turn_opener=START, segment_closer=CLOSER)
# A user turn, then one model turn in two segments: reasoning closed by the closer, the answer by the terminator.
TWO_SEGMENTS = [START, USER, 20, EOS, START, ASSISTANT, 30, 31, CLOSER, START, ASSISTANT, 40, EOS]
GLIMMER_TEMPLATE = REPO_ROOT / "jinja-templates" / "muse-glimmer" / "muse-glimmer-reasoning-effort.jinja"
GLIMMER_SPECIALS = ["<|begin_of_text|>", "<|start|>", "<|message|>", "<|eot|>", "<|eom|>"]
GLIMMER_WORDS = "system user assistant tool to = self probe q a t r Hi Hello ! Think add".split()
GPT_OSS_HARMONY_TEMPLATE = REPO_ROOT / "jinja-templates" / "gpt-oss" / "gpt-oss-harmony.jinja"
GPT_OSS_FINAL = "<|start|>assistant<|channel|>final<|message|>"


def _spans(sequence, bounds=BOUNDS, policy=PADDED_SPAN_POLICY, **kwargs):
    starts, ends = resolve_completion_spans(sequence, MARKER, frozenset({EOS}), span_bounds=bounds, **policy, **kwargs)
    return list(zip(starts, ends, strict=True))


@pytest.mark.parametrize("policy", [PADDED_SPAN_POLICY, PACKED_SPAN_POLICY], ids=["padded", "packed"])
def test_a_turn_written_in_segments_is_one_span(policy):
    assert _spans(TWO_SEGMENTS, policy=policy) == [(4, 12)]
    # Without the closer the reasoning segment has no terminator before the next marker and trains nothing.
    assert _spans(TWO_SEGMENTS, bounds=BOUNDS._replace(segment_closer=None), policy=policy) == [(4, -1), (9, 12)]


def test_every_segment_of_a_turn_joins_it():
    """Reasoning, then two tool calls: the closer ends all but the last."""
    sequence = [START, ASSISTANT, 30, CLOSER, START, ASSISTANT, 31, CLOSER, START, ASSISTANT, 32, EOS]
    assert _spans(sequence) == [(0, 11)]


def test_a_closer_before_another_roles_turn_ends_no_segment():
    """A segment followed by a tool's turn, not the model's, keeps today's no-op span."""
    sequence = [START, ASSISTANT, 30, CLOSER, START, TOOL, 50, EOS, START, ASSISTANT, 40, EOS]
    assert _spans(sequence) == [(0, -1), (8, 11)]


def test_a_one_token_marker_joins_its_segments_and_never_another_roles_message():
    """Where the marker is one token it is the turn opener too (Inkling's ``<|message_model|>``), so no opener bounds a
    span at another role's message, which the same token closes."""
    model, other = 13, 14
    bounds = SpanBounds(turn_opener=model, segment_closer=CLOSER)

    def spans(sequence, span_bounds=bounds):
        found = resolve_completion_spans(
            sequence, [model], frozenset({EOS}), span_bounds=span_bounds, **PADDED_SPAN_POLICY
        )
        return list(zip(*found, strict=True))

    assert spans([other, 20, CLOSER, model, 30, CLOSER, model, 40, CLOSER, EOS]) == [(3, 9)]
    # A model message no terminator ends, then a user message, then the next model message: it trains nothing, as
    # without the rule, and the user message stays untrained.
    interrupted = [other, 20, CLOSER, model, 30, CLOSER, other, 21, CLOSER, model, 40, CLOSER, EOS]
    assert spans(interrupted) == [(3, -1), (9, 12)]
    assert spans(interrupted, bounds._replace(segment_closer=None)) == [(3, -1), (9, 12)]
    # A user message whose text spells the marker: the quoted marker opens no message, so nothing after it trains.
    quoting = [other, 20, model, 21, CLOSER, model, 40, CLOSER, EOS]
    assert spans(quoting) == [(2, -1), (5, 8)]


@pytest.mark.parametrize("policy", [PADDED_SPAN_POLICY, PACKED_SPAN_POLICY], ids=["padded", "packed"])
def test_a_segment_joins_the_next_marker_only_where_the_closer_stands_right_before_it(policy):
    """A closer earlier in the segment, or none at all (an answer quoting the marker), joins nothing: the first span
    stays untrained and the second starts at the inner marker."""
    closer_earlier = [START, ASSISTANT, 30, CLOSER, 31, START, ASSISTANT, 40, EOS]
    assert _spans(closer_earlier, policy=policy) == [(0, -1), (5, 8)]
    quoting = [START, ASSISTANT, 30, START, ASSISTANT, 40, EOS]
    assert _spans(quoting, policy=policy) == [(0, -1), (3, 6)]


def test_a_cut_last_segment_leaves_the_turn_untrained():
    """The turn has no terminator, so its earlier segments do not train on their own; a packed row's end closes it."""
    sequence = [START, ASSISTANT, 30, CLOSER, START, ASSISTANT, 40]
    assert _spans(sequence) == [(0, -1)]
    assert _spans(sequence, policy=PACKED_SPAN_POLICY) == [(0, 6)]


def test_the_last_turn_trains_whole_under_last_assistant_only():
    sequence = [*TWO_SEGMENTS, START, USER, 21, EOS, START, ASSISTANT, 32, CLOSER, START, ASSISTANT, 41, EOS]
    assert _spans(sequence, train_on_last_assistant_only=True) == [(17, 24)]


def test_a_span_after_the_marker_takes_the_inner_marker():
    """The model writes the inner marker itself, so it trains where the first one does not."""
    policy = {**PADDED_SPAN_POLICY, "include_marker": False}
    assert _spans(TWO_SEGMENTS, policy=policy) == [(6, 12)]


def test_the_single_scan_already_runs_through_a_turns_markers():
    assert _spans(TWO_SEGMENTS, policy=SELF_DISTILL_SPAN_POLICY) == [(6, 12)]
    assert _spans(TWO_SEGMENTS, bounds=SpanBounds(turn_opener=START), policy=SELF_DISTILL_SPAN_POLICY) == [(6, 12)]


def _glimmer_tokenizer(template: str):
    tokenizer = word_level_tokenizer(GLIMMER_WORDS)
    tokenizer.add_tokens(GLIMMER_SPECIALS, special_tokens=True)
    tokenizer.bos_token, tokenizer.eos_token = "<|begin_of_text|>", "<|eot|>"
    tokenizer.chat_template = template
    return tokenizer


def test_the_probe_reads_the_segment_closer_off_the_template():
    tokenizer = _glimmer_tokenizer(GLIMMER_TEMPLATE.read_text())
    eot, eom = tokenizer.convert_tokens_to_ids(["<|eot|>", "<|eom|>"])
    assert find_segment_closer(tokenizer, "<|start|>assistant", frozenset({eot})) == eom
    # A closer that is itself a terminator already ends its segment, so there is none to find.
    assert find_segment_closer(tokenizer, "<|start|>assistant", frozenset({eot, eom})) is None


def test_a_template_writing_one_segment_per_reply_has_no_closer():
    """The reasoning inside the reply's one segment, as every other recipe's template writes it."""
    template = (
        "{% for m in messages %}<|start|>{{ m['role'] }}<|message|>{% if m.get('reasoning_content') %}"
        "{{ m['reasoning_content'] }}<|eom|>{% endif %}{{ m['content'] }}<|eot|>{% endfor %}"
    )
    tokenizer = _glimmer_tokenizer(template)
    assert find_segment_closer(tokenizer, "<|start|>assistant", frozenset({tokenizer.eos_token_id})) is None


def test_the_padded_collator_trains_the_reasoning_and_every_call():
    tokenizer = _glimmer_tokenizer(GLIMMER_TEMPLATE.read_text())
    eos = frozenset({tokenizer.eos_token_id})
    call = {"type": "function", "function": {"name": "add", "arguments": {"a": "1"}}}
    conversation = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "", "reasoning_content": "Think", "tool_calls": [call, call]},
        {"role": "tool", "content": "r"},
        {"role": "tool", "content": "r"},
        {"role": "assistant", "content": "Hello !"},
    ]
    ids = tokenizer(tokenizer.apply_chat_template(conversation, tokenize=False), add_special_tokens=False)["input_ids"]
    collator = DataCollatorForCompletionOnlyLM("<|start|>assistant", tokenizer=tokenizer, eos_token_ids=eos)
    assert collator.span_bounds == resolve_span_bounds(tokenizer, "<|start|>assistant", eos)
    labels = collator([{"input_ids": ids}])["labels"][0].tolist()
    calling, answer = trained_pieces(tokenizer, ids, labels)
    assert calling.startswith("<|start|> assistant to = self <|message|> Think <|eom|> <|start|> assistant to = add")
    assert calling.count("<|start|> assistant to = add") == 2 and calling.endswith("<|eot|>"), calling
    assert answer == "<|start|> assistant to = user <|message|> Hello ! <|eot|>"


def test_gpt_oss_trains_the_last_turns_analysis_under_the_turn_marker():
    """Under ``<|start|>assistant`` the harmony template closes the last turn's analysis channel with ``<|end|>``, no
    terminator, and opens the final channel at the marker, so the analysis trains with the answer. The final-channel
    marker the shipped recipes pass opens no second segment, and finds no closer."""
    tokenizer = load_cached_tokenizer(GPT_OSS_20B)
    tokenizer.chat_template = GPT_OSS_HARMONY_TEMPLATE.read_text(encoding="utf-8")
    eos = resolve_cached_eos_token_ids(GPT_OSS_20B, tokenizer)
    conversation = [
        {"role": "user", "content": "USER-ONE"},
        {"role": "assistant", "content": "ANSWER-ONE", "thinking": "REASONING-ONE"},
        {"role": "user", "content": "USER-TWO"},
        {"role": "assistant", "content": "ANSWER-TWO", "thinking": "REASONING-TWO"},
    ]
    ids = tokenizer(tokenizer.apply_chat_template(conversation, tokenize=False), add_special_tokens=False)["input_ids"]
    final = "<|start|>assistant<|channel|>final<|message|>ANSWER-TWO<|return|>"
    for marker, closer, trained in [
        (
            "<|start|>assistant",
            tokenizer.convert_tokens_to_ids("<|end|>"),
            ["<|start|>assistant<|channel|>analysis<|message|>REASONING-TWO<|end|>" + final],
        ),
        (GPT_OSS_FINAL, None, [final]),
    ]:
        collator = DataCollatorForCompletionOnlyLM(marker, tokenizer=tokenizer, eos_token_ids=eos)
        assert collator.span_bounds.segment_closer == closer
        labels = collator([{"input_ids": ids}])["labels"][0].tolist()
        assert trained_pieces(tokenizer, ids, labels) == trained, marker


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
