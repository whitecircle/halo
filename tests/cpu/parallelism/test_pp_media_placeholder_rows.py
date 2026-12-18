#!/usr/bin/env python
"""Under pipeline parallelism stage 0 embeds the raw token ids, so on a composite whose forward embeds a media placeholder
as another id (Muse Glimmer's ``<|patch|>``) a text row whose text spells one is refused before the first step, naming
the token, its row and column. Outside pipeline parallelism, on rows that hold no placeholder, and on a composite that
embeds a placeholder with its own row, as stage 0 does, nothing is refused and that composite's rows are not read."""

import types
from unittest import mock

import pytest
import torch
from datasets import Dataset, Features, List, Value
from transformers import MuseGlimmerConfig, Qwen3_5Config

from halo.data.pipeline.text_rows import build_chat_row_processor
from halo.entrypoints import data_setup
from halo.entrypoints.data_setup import reject_pp_media_placeholder_rows
from halo.entrypoints.script import run_trainer
from tests.common.models import (
    TINY_MUSE_GLIMMER_TEXT_CONFIG,
    TINY_MUSE_GLIMMER_VISION_CONFIG,
    TINY_MUSE_GLIMMER_WRAPPER_CONFIG,
    TINY_QWEN35_CONFIG,
    TINY_QWEN35_VISION_CONFIG,
)
from tests.common.repo import REPO_ROOT
from tests.common.tiny_models import word_level_tokenizer

GLIMMER_TEMPLATE = REPO_ROOT / "jinja-templates" / "muse-glimmer" / "muse-glimmer-reasoning-effort.jinja"
SPECIALS = ["<|begin_of_text|>", "<|start|>", "<|message|>", "<|eot|>", "<|eom|>", "<|patch|>", "<|video|>"]
WORDS = "system user assistant to = self Explain the token . It marks a patch Hello".split()
QUOTING = [
    {"role": "user", "content": "Hello"},
    {"role": "assistant", "content": "Hello ."},
    {"role": "user", "content": "Explain the <|patch|> token ."},
    {"role": "assistant", "content": "It marks a patch ."},
]
PLAIN = [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hello ."}]


def _tokenizer():
    tokenizer = word_level_tokenizer(WORDS)
    tokenizer.add_tokens(SPECIALS, special_tokens=True)
    tokenizer.bos_token, tokenizer.eos_token = "<|begin_of_text|>", "<|eot|>"
    tokenizer.chat_template = GLIMMER_TEMPLATE.read_text(encoding="utf-8")
    return tokenizer


def _config(tokenizer) -> MuseGlimmerConfig:
    """The tiny composite with its placeholder ids on the tokenizer's, as the release's are on its own."""
    patch, video = tokenizer.convert_tokens_to_ids(["<|patch|>", "<|video|>"])
    wrapper = {**TINY_MUSE_GLIMMER_WRAPPER_CONFIG, "image_token_id": patch, "video_token_id": video}
    return MuseGlimmerConfig(
        text_config=TINY_MUSE_GLIMMER_TEXT_CONFIG, vision_config=TINY_MUSE_GLIMMER_VISION_CONFIG, **wrapper
    )


def _own_row_config(tokenizer) -> Qwen3_5Config:
    """A composite whose forward embeds a placeholder with its own row, its placeholder ids on the tokenizer's."""
    patch, video = tokenizer.convert_tokens_to_ids(["<|patch|>", "<|video|>"])
    return Qwen3_5Config(
        text_config=TINY_QWEN35_CONFIG,
        vision_config=TINY_QWEN35_VISION_CONFIG,
        image_token_id=patch,
        video_token_id=video,
    )


def _rows(tokenizer, conversations) -> Dataset:
    """Through the text row map an SFT run tokenizes with."""
    processor = build_chat_row_processor(
        tokenizer=tokenizer,
        max_length=512,
        conversation_field="messages",
        eos_token_ids=frozenset({tokenizer.eos_token_id}),
    )
    return Dataset.from_list([{"messages": conversation} for conversation in conversations]).map(
        processor, remove_columns=["messages"]
    )


def test_a_row_spelling_a_placeholder_is_refused_naming_it():
    tokenizer = _tokenizer()
    rows = _rows(tokenizer, [PLAIN, PLAIN, QUOTING])
    patch = tokenizer.convert_tokens_to_ids("<|patch|>")
    assert patch in rows[2]["input_ids"], "the text row map no longer turns the spelled placeholder into its id"
    with pytest.raises(ValueError) as refused:
        reject_pp_media_placeholder_rows((rows, None), _config(tokenizer), tokenizer)
    message = str(refused.value)
    assert (
        f"Row 2 of the 'input_ids' column holds '<|patch|>' (id {patch}, the model config's image_token_id)" in message
    )
    assert "composite's forward embeds a media placeholder as another id even when the batch holds no media" in message
    assert "stage 0 runs the text model on the raw ids and embeds the placeholder's own row" in message
    assert "without pipeline parallelism" in message


def test_an_eval_split_and_any_token_id_column_are_read(monkeypatch):
    """Preference and reward rows carry their ids under other names; the row count runs across scan batches."""
    tokenizer = _tokenizer()
    video = tokenizer.convert_tokens_to_ids("<|video|>")
    clean = list(range(2, 9))
    held_out = Dataset.from_dict(
        {"chosen_input_ids": [clean] * 5, "rejected_input_ids": [clean] * 4 + [[*clean, video]]}
    )
    monkeypatch.setattr(data_setup, "PLACEHOLDER_SCAN_ROWS", 2)
    with pytest.raises(ValueError, match=r"Row 4 of the 'rejected_input_ids' column holds '<\|video\|>'"):
        reject_pp_media_placeholder_rows(
            (_rows(tokenizer, [PLAIN]), {"held_out": held_out}), _config(tokenizer), tokenizer
        )


def test_rows_without_a_placeholder_and_a_config_naming_none_pass():
    tokenizer = _tokenizer()
    reject_pp_media_placeholder_rows((_rows(tokenizer, [PLAIN] * 3), None), _config(tokenizer), tokenizer)
    text_config = _config(tokenizer).get_text_config()
    reject_pp_media_placeholder_rows((_rows(tokenizer, [QUOTING]), None), text_config, tokenizer)


def test_a_composite_embedding_a_placeholder_with_its_own_row_is_neither_read_nor_refused():
    """Its forward and stage 0 embed the row alike, so no row is scanned and no rank agrees on a verdict."""
    tokenizer = _tokenizer()
    rows = _rows(tokenizer, [PLAIN, QUOTING])
    config = _own_row_config(tokenizer)
    assert config.image_token_id in rows[1]["input_ids"]
    with (
        mock.patch.object(data_setup, "_first_row_holding", side_effect=AssertionError("scanned the rows")),
        mock.patch.object(data_setup, "reject_across_ranks", side_effect=AssertionError("agreed on a verdict")),
    ):
        reject_pp_media_placeholder_rows((rows, {"held_out": rows}), config, tokenizer)


def test_a_column_narrower_than_a_placeholder_id_holds_none_of_it():
    """The release's ids (200091, 200092) do not fit an int16 column, which therefore cannot hold them."""
    narrow = Dataset.from_dict({"input_ids": [[2, 3, 4]]}, features=Features({"input_ids": List(Value("int16"))}))
    release_ids = MuseGlimmerConfig(
        text_config=TINY_MUSE_GLIMMER_TEXT_CONFIG,
        vision_config=TINY_MUSE_GLIMMER_VISION_CONFIG,
        **TINY_MUSE_GLIMMER_WRAPPER_CONFIG,
    )
    reject_pp_media_placeholder_rows((narrow, None), release_ids, _tokenizer())


@pytest.mark.parametrize(
    ("pp", "build_config", "refused"),
    [(True, _config, True), (False, _config, False), (True, _own_row_config, False)],
    ids=["pp", "no-pp", "pp-own-row-composite"],
)
def test_the_runner_refuses_before_training_under_pipeline_parallelism_on_a_replacing_composite_only(
    pp, build_config, refused
):
    tokenizer = _tokenizer()
    events = []
    model = torch.nn.Module()
    model.config = build_config(tokenizer)
    trainer = types.SimpleNamespace(
        callback_handler=types.SimpleNamespace(callbacks=[]),
        state=types.SimpleNamespace(global_step=1, max_steps=1),
        model=model,
        train_dataset=_rows(tokenizer, [QUOTING]),
        eval_dataset=None,
        processing_class=tokenizer,
        train=lambda resume_from_checkpoint=None: events.append("train"),
        cleanup_ep=lambda: events.append("cleanup"),
    )
    parallelism = types.SimpleNamespace(
        has_ep_group=False,
        is_cp_mode=False,
        is_tp_mode=False,
        is_expert_tp_mode=False,
        is_pp_mode=pp,
        pp_size=2 if pp else 1,
        data_parallel_size=1,
    )
    context = types.SimpleNamespace(parallelism_config=parallelism, resume_checkpoint=None, mode_suffix="test")
    if refused:
        with pytest.raises(ValueError, match="holds '<\\|patch\\|>'"):
            run_trainer(trainer, context, method_name="SFT")
        assert events == []
    else:
        run_trainer(trainer, context, method_name="SFT")
        assert events == ["train", "cleanup"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
