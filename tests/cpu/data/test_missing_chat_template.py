#!/usr/bin/env python
"""A conversation rendered through a tokenizer or processor that holds no chat template raises naming the run's
``chat_template`` field and the raw-text path, where transformers' message names only its own attribute. A render
error passes through unchanged where a template is passed or held by the tokenizer, the processor or its tokenizer, and
where the tokenizer renders without transformers' jinja path."""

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


def test_a_processor_whose_tokenizer_holds_a_template_keeps_transformers_error():
    """The checkpoint ships a template, on its tokenizer, so a message saying it ships none would send the run to set
    one again."""
    processor = tiny_processor("qwen3_5_moe")
    processor.tokenizer.chat_template = _TEMPLATE
    processor.chat_template = None
    with pytest.raises(ValueError, match="processor does not have a chat template"):
        render_vlm_text(processor, [{"role": "user", "content": [{"type": "text", "text": "hi"}]}])


def test_an_error_rendering_a_passed_template_passes_through():
    with pytest.raises(ValueError, match="continue_final_message") as raised:
        render_chat_template(
            _base_tokenizer(),
            _TURNS,
            add_generation_prompt=True,
            chat_template=_TEMPLATE,
            continue_final_message=True,
        )
    assert "chat_template is unset" not in str(raised.value)


class _TemplateFreeTokenizer:
    """mistral-common's shape: renders with no jinja template, so its ``chat_template`` stays None."""

    chat_template = None

    def apply_chat_template(self, conversation, tokenize=False, add_generation_prompt=False, **kwargs):
        if add_generation_prompt and conversation[-1]["role"] == "assistant":
            raise ValueError("The last message in the conversation is already an assistant message.")
        return "".join(f"[{m['role']}]{m['content']}" for m in conversation)


def test_a_tokenizer_rendering_without_a_jinja_template_is_not_refused():
    assert render_chat_template(_TemplateFreeTokenizer(), _TURNS) == "[user]hi[assistant]hello"


def test_a_tokenizer_rendering_without_a_jinja_template_keeps_its_own_error():
    with pytest.raises(ValueError, match="already an assistant message") as raised:
        render_chat_template(_TemplateFreeTokenizer(), _TURNS, add_generation_prompt=True)
    assert "chat_template is unset" not in str(raised.value)


def test_another_template_error_passes_through():
    tokenizer = _base_tokenizer()
    tokenizer.chat_template = {"tool_use": _TEMPLATE}
    with pytest.raises(ValueError, match="multiple chat templates with no default") as raised:
        _sft_row(tokenizer)
    assert "chat_template is unset" not in str(raised.value)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
