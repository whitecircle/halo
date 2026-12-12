#!/usr/bin/env python
"""Every VLM render goes through ``render_vlm_text`` with ``add_generation_prompt=False``, and a mapped row declares
its template variables through ``vlm_row_template_kwargs``, whose ``tools`` branch tells ``is None`` from falsiness.
A re-spelled call opts out of both, so one conversation can tokenize differently in a preference pair than in SFT.
Pins the conversation and kwargs of each render, which a stub can see, and that a split passes ``turns_follow`` only
to a template that reads it, which a real processor's log shows."""

import copy
import logging
from functools import partial

import pytest
from PIL import Image

from halo.data.chat_render import render_chat_template
from halo.data.pipeline.preferences import render_vlm_preference_row, tokenize_vlm_preference_row
from halo.data.pipeline.prompt_completion import render_prompt_completions
from halo.data.vlm_render import render_vlm_text, vlm_row_template_kwargs
from tests.common.models import QWEN3_5_9B
from tests.common.tokenizers import load_cached_processor

IMAGE_TOKEN = "<image>"
# The prompt of :func:`_row` as the seam hands it over, its image a bare placeholder, then each side whole, its reply a
# string as written.
PROMPT = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Describe the picture"}]}]
SIDES = [[*PROMPT, {"role": "assistant", "content": reply}] for reply in ("A red square", "A blue circle")]
# A template that reads the split's variable, as Gemma 4's shipped ones do, and one that reads none of Halo's.
READS_TURNS_FOLLOW = "{{ turns_follow }}"
READS_MESSAGES = "{{ messages }}"


class _RecordingProcessor:
    """Records every ``apply_chat_template`` call's conversation and kwargs; renders a stable, prefix-safe string.
    ``chat_template`` only declares the variables the template reads."""

    def __init__(self, chat_template: str = READS_MESSAGES):
        self.chat_template = chat_template
        self.calls: list[tuple[list[dict], dict]] = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append((copy.deepcopy(messages), kwargs))
        rendered = []
        for message in messages:
            content = message["content"]
            if isinstance(content, list):
                content = " ".join(
                    IMAGE_TOKEN if part.get("type") == "image" else part.get("text", "") for part in content
                )
            rendered.append(f"[{message['role']}] {content} [end]\n")
        return "".join(rendered)

    def kwargs_rendering(self, conversation: list[dict]) -> list[dict]:
        """The kwargs of each call that rendered ``conversation``; a template probe renders one of its own."""
        return [kwargs for messages, kwargs in self.calls if messages == conversation]


class _RecordingTokenizer:
    """The surface SMPO's tokenize step reads off the resolved tokenizer."""

    bos_token_id = None
    eos_token_id = 2
    pad_token_id = 0

    def __call__(self, text, add_special_tokens=True, **_kwargs):
        return {"input_ids": [len(text)]}

    def decode(self, token_ids, **_kwargs):
        return " ".join(f"t{token_id}" for token_id in token_ids)


def _row():
    return {
        "prompt": [{"role": "user", "content": "Describe the picture"}],
        "chosen": [{"role": "assistant", "content": "A red square"}],
        "rejected": [{"role": "assistant", "content": "A blue circle"}],
        "images": [Image.new("RGB", (7, 5))],
    }


def _seam_contract(processor):
    """The kwargs the seam passes for a conversation carrying no tools. Leaves the processor's template probed, so the
    renders that follow are the row's alone."""
    conversation = [{"role": "user", "content": "x"}]
    render_vlm_text(processor, conversation)
    (contract,) = processor.kwargs_rendering(conversation)
    return contract


def test_the_preference_map_renders_through_the_seam():
    """The reward head scores a complete conversation, so a generation prompt on one side is a silent difference."""
    processor = _RecordingProcessor()
    contract = _seam_contract(processor)

    processor.calls.clear()
    render_vlm_preference_row(_row(), processor)

    assert processor.calls == [(side, contract) for side in SIDES], (
        f"the preference map must render each side through the seam, which passes {contract}"
    )
    assert contract["add_generation_prompt"] is False
    assert "tools" not in contract, "a toolless row must pass NO tools key (templates test `is defined`)"


def test_the_smpo_vlm_row_renders_through_the_seam(monkeypatch):
    """Otherwise the prefix-strip invariant compares two dialects of one conversation. The prompt's render alone adds
    ``turns_follow``, as the sides follow it."""
    processor = _RecordingProcessor(READS_TURNS_FOLLOW)
    contract = _seam_contract(processor)
    monkeypatch.setattr("halo.data.pipeline.preferences.resolve_tokenizer", lambda _p: _RecordingTokenizer())

    processor.calls.clear()
    tokenize_vlm_preference_row(
        _row(),
        processor,
        max_prompt_length=None,
        max_completion_length=None,
        truncation_mode="keep_end",
    )

    assert processor.calls == [(PROMPT, {**contract, "turns_follow": True}), *[(side, contract) for side in SIDES]], (
        f"SMPO must render the prompt and each side through the seam, which passes {contract}"
    )


@pytest.mark.parametrize("reads", [True, False], ids=["template-reads-it", "template-reads-none"])
@pytest.mark.parametrize("renderer", [render_chat_template, render_vlm_text], ids=["text", "image"])
def test_a_split_passes_turns_follow_only_to_a_template_that_reads_it(renderer, reads):
    """``turns_follow`` is Halo's own variable, and a processor logs every variable its template does not read as a
    stray processor kwarg. A variable the caller passes reaches the template either way."""
    processor = _RecordingProcessor(READS_TURNS_FOLLOW if reads else READS_MESSAGES)

    render_prompt_completions(
        partial(renderer, processor, reasoning_effort="high"), PROMPT, [("chosen", SIDES[0][1:])]
    )

    (prompt_kwargs,) = processor.kwargs_rendering(PROMPT)
    assert prompt_kwargs.get("turns_follow") is (True if reads else None)
    assert prompt_kwargs["reasoning_effort"] == "high"


def _stray_kwarg_warnings(caplog, render) -> int:
    """How many times ``render()`` logs transformers' warning for a variable the processor's template does not read.
    Captured on transformers' own logger, which stops its records from reaching the root one."""
    caplog.clear()
    library_logger = logging.getLogger("transformers")
    library_logger.addHandler(caplog.handler)
    try:
        render()
    finally:
        library_logger.removeHandler(caplog.handler)
    return sum("processor.__call__" in record.getMessage() for record in caplog.records)


def test_a_split_through_a_processor_whose_template_reads_no_turns_follow_logs_no_stray_kwarg(caplog):
    """Through Qwen3.5's processor, which reads no ``turns_follow``; a variable the caller passes still draws the
    warning, so the capture sees it."""
    processor = load_cached_processor(QWEN3_5_9B)
    render = partial(render_vlm_text, processor)

    assert _stray_kwarg_warnings(caplog, partial(render, PROMPT, unread_variable=True)) == 1
    split = partial(render_prompt_completions, render, PROMPT, [("chosen", SIDES[0][1:])])
    assert _stray_kwarg_warnings(caplog, split) == 0


@pytest.mark.parametrize(
    ("row", "declared"),
    [
        ({"tools_json": "[]", "reasoning_effort": None}, {"tools": []}),
        ({"tools_json": None, "reasoning_effort": None}, {}),
        ({"tools_json": None, "reasoning_effort": "high"}, {"reasoning_effort": "high"}),
        ({}, {}),
    ],
    ids=["empty-tools", "none", "level", "unmapped"],
)
def test_a_mapped_row_declares_only_the_variables_it_carries(row, declared):
    """An explicit ``tools: []`` still declares the key, so the row renders under the template's tool branch; a null
    level declares none, so a template's own default applies."""
    processor = _RecordingProcessor()
    conversation = [{"role": "user", "content": "x"}]

    render_vlm_text(processor, conversation, **vlm_row_template_kwargs(row))

    (kwargs,) = processor.kwargs_rendering(conversation)
    assert {key: kwargs[key] for key in ("tools", "reasoning_effort") if key in kwargs} == declared


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
