#!/usr/bin/env python
"""A conversation rendered through a tokenizer or processor that holds no chat template raises naming the run's
``chat_template`` field and the raw-text path, where transformers' message names only its own attribute. Every other
render error passes through unchanged."""

import pytest

from halo.data.chat_render import render_chat_template, render_conversation, render_generation_prompt
from halo.data.vlm_render import render_vlm_text
from halo.model_loading.tokenizer_setup import set_run_chat_template
from tests.common.tiny_models import word_level_tokenizer
from tests.common.tiny_processors import tiny_processor

_TURNS = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
_REMEDY = r"chat_template is unset.*Set chat_template to a \.jinja file.*prepare_dataset\.py --mode text"
_TEMPLATE = "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}"


def _base_tokenizer():
    """A tokenizer as a base release ships it: no chat template."""
    tokenizer = word_level_tokenizer(["hi", "hello"])
    tokenizer.name_or_path = "org/base-model"
    assert tokenizer.chat_template is None
    return tokenizer


def _sft_row(tokenizer):
    return render_conversation(tokenizer, _TURNS, {}, conversation_field="messages")


def _generation_prompt(tokenizer):
    return render_generation_prompt(tokenizer, _TURNS[:1])


@pytest.mark.parametrize("render", [_sft_row, _generation_prompt], ids=["sft-row", "generation-prompt"])
def test_a_tokenizer_with_no_chat_template_names_the_remedy(render):
    with pytest.raises(ValueError, match=_REMEDY) as raised:
        render(_base_tokenizer())
    assert str(raised.value).startswith("org/base-model ships no chat template")


def test_a_processor_with_no_chat_template_names_the_remedy():
    processor = tiny_processor("qwen3_5_moe")
    processor.chat_template = None
    with pytest.raises(ValueError, match=_REMEDY):
        render_vlm_text(processor, [{"role": "user", "content": [{"type": "text", "text": "hi"}]}])


def test_the_run_chat_template_renders_where_the_release_ships_none():
    tokenizer = _base_tokenizer()
    set_run_chat_template(tokenizer, _TEMPLATE)
    assert _sft_row(tokenizer) == "user: hi\nassistant: hello\n"


class _TemplateFreeTokenizer:
    """mistral-common's shape: renders with no jinja template, so its ``chat_template`` stays None."""

    chat_template = None

    def apply_chat_template(self, conversation, tokenize=False, add_generation_prompt=False, **kwargs):
        return "".join(f"[{m['role']}]{m['content']}" for m in conversation)


def test_a_tokenizer_rendering_without_a_jinja_template_is_not_refused():
    assert render_chat_template(_TemplateFreeTokenizer(), _TURNS) == "[user]hi[assistant]hello"


def test_another_template_error_passes_through():
    tokenizer = _base_tokenizer()
    tokenizer.chat_template = {"tool_use": _TEMPLATE}
    with pytest.raises(ValueError, match="multiple chat templates with no default") as raised:
        _sft_row(tokenizer)
    assert "chat_template is unset" not in str(raised.value)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
