#!/usr/bin/env python
"""A VLM row trains on the text its chat template writes for the row as stored: a string content reaches the template
as that string through the row map's pinned schema, JSON text included, and as one text part only under a template
that writes no string. Rendered on every cached hub template of the seed, every bundled template and every committed
hub template copy, each beside ``apply_chat_template`` on the row."""

import base64
import copy
import io
import json
from pathlib import Path

import numpy as np
import pytest
from datasets import Dataset
from huggingface_hub import try_to_load_from_cache
from PIL import Image
from transformers import PixtralImageProcessor, PixtralProcessor

from halo.data.chat_render import supports_string_content
from halo.data.collators.vlm import VLMDataCollator
from halo.data.pipeline.map_column_types import build_pinned_map_fn
from halo.data.pipeline.vlm_rows import _VLM_SIGNATURE_COLUMNS, build_vlm_row_processor, vlm_map_features
from halo.data.vlm_render import render_vlm_text, vlm_row_template_kwargs
from tests.common.hub_seed import seed_repos
from tests.common.models import MISTRAL3_119B_MOE
from tests.common.repo import REPO_ROOT
from tests.common.tokenizers import TemplateTokenizer, load_cached_processor, load_cached_tokenizer

MINISTRAL_TEMPLATE = REPO_ROOT / "tests" / "common" / "hub_templates" / "ministral-3.jinja"
# The bundled templates and the hub templates the tests keep a copy of.
TEMPLATE_FILES = sorted(
    path for root in ("jinja-templates", "tests/common/hub_templates") for path in (REPO_ROOT / root).rglob("*.jinja")
)
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "inspect_scene",
            "description": "Inspect the scene.",
            "parameters": {"type": "object", "properties": {"detail": {"type": "string"}}, "required": ["detail"]},
        },
    }
]
# Nine alphanumerics, the only call id the Mistral templates take.
CALL = {"id": "abcdef123", "type": "function", "function": {"name": "inspect_scene", "arguments": {"detail": "full"}}}
# Strings the datasets Json feature reads back as the value they spell when stored as they are; two it would not.
JSON_TEXTS = ["42", "true", "null", '{"a": 1}', "[1, 2]", '"quoted"', " 42", "42\n", "1e5", "NaN", "Infinity", "-0"]
PLAIN_TEXTS = ["", "line one\nline two"]
# Loops over the content with no string branch, as LLaVA's does, and marks a turn with no content.
PARTS_ONLY_TEMPLATE = (
    "{% for m in messages %}<{{ m['role'] }}>{% if not m['content'] %}-{% endif %}{% for p in m['content'] %}"
    "{% if p['type'] == 'image' %}<image>{% else %}{{ p['text'] }}{% endif %}{% endfor %}</{{ m['role'] }}>{% endfor %}"
)
STRING_ONLY_TEMPLATE = "{% for m in messages %}<{{ m['role'] }}>{{ m['content'] }}</{{ m['role'] }}>{% endfor %}"


def _image_part() -> dict:
    image = Image.fromarray(np.random.RandomState(0).randint(0, 255, (56, 56, 3), dtype=np.uint8))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return {"type": "image", "image": "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()}


IMAGE_PART = _image_part()


def _tool_round(call_content, reply, user) -> list[dict]:
    return [
        user("Inspect it."),
        {"role": "assistant", "content": call_content, "tool_calls": [CALL]},
        {"role": "tool", "tool_call_id": CALL["id"], "name": "inspect_scene", "content": reply},
        {"role": "assistant", "content": "Done."},
    ]


def _rows(user) -> dict[str, list[dict]]:
    """Each content shape a message takes, the first user turn built by ``user``."""
    return {
        "system-string": [
            {"role": "system", "content": "Be brief."},
            user("Shown?"),
            {"role": "assistant", "content": "Noise."},
        ],
        "system-parts": [
            {"role": "system", "content": [{"type": "text", "text": "Be brief."}]},
            user("Shown?"),
            {"role": "assistant", "content": "Noise."},
        ],
        "two-exchanges": [
            user("Look."),
            {"role": "assistant", "content": "Done."},
            {"role": "user", "content": "Colour?"},
            {"role": "assistant", "content": "Grey."},
        ],
        "assistant-parts": [user("Describe."), {"role": "assistant", "content": [{"type": "text", "text": "Noise."}]}],
        "call-text-reply-plain": _tool_round("Let me check.", "The scene is empty.", user),
        "call-none-reply-plain": _tool_round(None, "The scene is empty.", user),
        "call-empty-reply-json": _tool_round("", '{"width": 768, "layers": []}', user),
        **{f"reply-{text}": _tool_round("", text, user) for text in ("42", "true", "null")},
        "reply-parts": _tool_round("", [{"type": "text", "text": '{"width": 768}'}], user),
        "json-text-turns": [
            user("Answer in JSON."),
            {"role": "assistant", "content": '{"a": 1}'},
            {"role": "user", "content": "null"},
            {"role": "assistant", "content": "42"},
        ],
        "assistant-empty": [user("Say nothing."), {"role": "assistant", "content": ""}],
        "user-parts-text": [
            {"role": "user", "content": [{"type": "text", "text": "Hi."}]},
            {"role": "assistant", "content": "Hello."},
        ],
    }


ROWS = {
    **{
        f"image/{name}": row
        for name, row in _rows(
            lambda text: {"role": "user", "content": [IMAGE_PART, {"type": "text", "text": text}]}
        ).items()
    },
    **{f"text/{name}": row for name, row in _rows(lambda text: {"role": "user", "content": text}).items()},
}


def _has_tool_round(row: list[dict]) -> bool:
    return any(message.get("tool_calls") or message["role"] == "tool" for message in row)


def _map(rows: list[list[dict]]) -> Dataset:
    """``rows`` as the runtime VLM map writes them, through the pinned schema."""
    dataset = Dataset.from_list(
        [
            {"conversation": json.dumps(row), "tools": json.dumps(TOOLS) if _has_tool_round(row) else None}
            for row in rows
        ]
    )
    process = build_vlm_row_processor(conversation_field="conversation", tools_field="tools")
    return dataset.map(
        build_pinned_map_fn(process, vlm_map_features(), batched=False),
        remove_columns=sorted(set(dataset.column_names) - set(_VLM_SIGNATURE_COLUMNS)),
        features=vlm_map_features(),
        load_from_cache_file=False,
    )


@pytest.fixture(scope="module")
def mapped_rows() -> dict[str, dict]:
    return dict(zip(ROWS, _map(list(ROWS.values())), strict=True))


def _as_written(row: list[dict]) -> list[dict]:
    """The row with each image part as the bare placeholder the VLM path hands the template."""
    row = copy.deepcopy(row)
    for message in row:
        if isinstance(message["content"], list):
            message["content"] = [
                {"type": "image"} if part["type"] == "image" else part for part in message["content"]
            ]
    return row


def _as_text_parts(row: list[dict]) -> list[dict]:
    return [
        {**message, "content": [{"type": "text", "text": message["content"]}]}
        if isinstance(message["content"], str) and message["content"]
        else message
        for message in row
    ]


def _outcome(render) -> tuple[bool, str]:
    """``(rendered, text or exception type)``: a row both sides refuse is a row both sides agree on."""
    try:
        return True, render()
    except Exception as exc:  # a template's own raise on a turn it does not render
        return False, type(exc).__name__


def _render_differences(owner, label: str, mapped_rows: dict[str, dict]) -> list[str]:
    """Each row whose VLM render differs from the template's text for the row as written (as text parts under a
    template that writes no string)."""
    written = _as_written if supports_string_content(owner) else lambda row: _as_text_parts(_as_written(row))
    differences, rendered_any = [], False
    for name, row in ROWS.items():
        mapped = mapped_rows[name]
        template_kwargs = vlm_row_template_kwargs(mapped)
        expected = _outcome(lambda: owner.apply_chat_template(written(row), tokenize=False, **template_kwargs))
        rendered = _outcome(lambda: render_vlm_text(owner, mapped["history"], **template_kwargs))
        rendered_any |= expected[0]
        if rendered != expected:
            differences.append(f"{name}: template {expected[1][-160:]!r}, VLM path {rendered[1][-160:]!r}")
    if not rendered_any:
        pytest.skip(f"The chat template of {label} renders none of the rows")
    return differences


def _load_owner(repo: str, revision: str | None):
    """The processor where the snapshot holds one with a chat template, else the tokenizer; skips where neither is
    cached."""
    if any(
        isinstance(try_to_load_from_cache(repo, name, revision=revision), str)
        for name in ("processor_config.json", "preprocessor_config.json")
    ):
        processor = load_cached_processor(repo, revision=revision, trust_remote_code=True)
        if getattr(processor, "chat_template", None):
            return processor
    return load_cached_tokenizer(repo, revision=revision, trust_remote_code=True)


def _ministral_processor() -> PixtralProcessor:
    """Ministral 3's processor geometry and hub template over the cached Mistral Small 4 tokenizer, which carries the
    same control tokens."""
    return PixtralProcessor(
        image_processor=PixtralImageProcessor(patch_size=14, size={"longest_edge": 1540}),
        tokenizer=load_cached_tokenizer(MISTRAL3_119B_MOE),
        patch_size=14,
        spatial_merge_size=2,
        chat_template=MINISTRAL_TEMPLATE.read_text(),
    )


def test_a_ministral_tool_reply_trains_as_its_template_writes_it():
    """The row map and collator write the reply as the template writes the stored string, not a parts list's repr."""
    processor = _ministral_processor()
    reply = '{"width": 768, "layers": []}'
    row = _tool_round(
        "", reply, lambda text: {"role": "user", "content": [IMAGE_PART, {"type": "text", "text": text}]}
    )
    collator = VLMDataCollator(processor, processor.tokenizer, 4096, train_on_completions_only=False)

    decoded = processor.tokenizer.decode(collator([_map([row])[0]])["input_ids"][0])

    assert f"[TOOL_RESULTS]{reply}[/TOOL_RESULTS]" in decoded
    assert f"[TOOL_RESULTS]{reply}[/TOOL_RESULTS]" in processor.apply_chat_template(
        _as_written(row), tokenize=False, tools=TOOLS
    )


def test_completion_masking_is_probed_on_rows_as_written():
    """The collator checks the response marker on conversations shaped as its rows reach the template, strings as
    written: Mistral 4's bundled multi-turn template raises on a parts list, which would leave a marker it never
    writes unchecked."""
    processor = _ministral_processor()
    processor.chat_template = (REPO_ROOT / "jinja-templates" / "mistral4" / "mistral4-multiturn.jinja").read_text()

    with pytest.raises(ValueError, match="does not occur in this tokenizer's rendered chat template"):
        VLMDataCollator(
            processor,
            processor.tokenizer,
            4096,
            train_on_completions_only=True,
            response_prompt_template="<|im_start|>assistant\n",
        )


@pytest.mark.parametrize("role", ["user", "assistant", "tool"])
def test_json_text_content_reads_back_as_the_string_written(role):
    """The pinned schema's Json content stores a string holding JSON as that JSON, which would read back as 42 for
    "42": every string reaches the render as written."""
    texts = [*JSON_TEXTS, *PLAIN_TEXTS]
    rows = [[{"role": role, "content": text}] for text in texts]
    assert [mapped["history"][0]["content"] for mapped in _map(rows)] == texts


@pytest.mark.parametrize(
    "template,writes_strings",
    [
        (PARTS_ONLY_TEMPLATE, False),
        (STRING_ONLY_TEMPLATE, True),
        # Writes a user turn's string but loops over an assistant turn's content: only parts write every turn.
        (
            "{% for m in messages %}{% if m['role'] == 'user' and m['content'] is string %}{{ m['content'] }}"
            "{% else %}{% for p in m['content'] %}{{ p['text'] }}{% endfor %}{% endif %}{% endfor %}",
            False,
        ),
        # Writes neither form's text, so it takes the content as given.
        ("{% for m in messages %}<{{ m['role'] }}>{% endfor %}", True),
        ("{{ raise_exception('no') }}", True),
    ],
    ids=["parts-only", "string-only", "strings-in-user-turns", "no-text", "raises"],
)
def test_the_string_content_probe(template, writes_strings):
    assert supports_string_content(TemplateTokenizer(template)) is writes_strings


def test_a_parts_only_template_takes_string_content_as_text_parts():
    """Under a template that writes no string, a string renders as one text part, so its text trains; an empty one
    stays empty, as an empty part would read as content."""
    owner = TemplateTokenizer(PARTS_ONLY_TEMPLATE)
    history = [
        {"role": "user", "content": "Shown?"},
        {"role": "assistant", "content": "Noise."},
        {"role": "user", "content": ""},
    ]
    assert render_vlm_text(owner, history) == "<user>Shown?</user><assistant>Noise.</assistant><user>-</user>"


@pytest.mark.parametrize("repo,revision", seed_repos(), ids=lambda value: value or "main")
def test_every_cached_hub_template_renders_rows_as_written(repo, revision, mapped_rows):
    owner = _load_owner(repo, revision)
    assert _render_differences(owner, f"{repo}@{revision or 'main'}", mapped_rows) == []


@pytest.fixture(scope="module")
def ministral_processor() -> PixtralProcessor:
    return _ministral_processor()


@pytest.mark.parametrize("path", TEMPLATE_FILES, ids=lambda path: str(path.relative_to(REPO_ROOT)))
def test_every_template_file_renders_rows_as_written(path: Path, ministral_processor, mapped_rows):
    """On Ministral 3's processor, so each renders through a processor, as every VLM row does. Each writes string
    content, so its rows reach it as written."""
    ministral_processor.chat_template = path.read_text()
    assert supports_string_content(ministral_processor), f"{path.name} reads as a template that writes no string"
    assert _render_differences(ministral_processor, path.name, mapped_rows) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
