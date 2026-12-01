"""What the effort-template tests share: each effort level's line as the templates state it (the level and what it asks
for, never a token count), the repo's Qwen3.6 effort template, a tool to declare, a render of a template's text, and a
hub template from the local cache."""

from pathlib import Path

from huggingface_hub import try_to_load_from_cache
from transformers.utils.chat_template_utils import _compile_jinja_template

from tests.common.repo import REPO_ROOT
from tests.common.tokenizers import skip_uncached

QWEN3_6_EFFORT_TEMPLATE = REPO_ROOT / "jinja-templates" / "qwen3" / "qwen3.6-reasoning-effort.jinja"

LEVEL_LINES = {
    "low": "Reasoning effort: low. Keep your reasoning short: take the most direct approach and act on it.",
    "medium": "Reasoning effort: medium. Reason as far as the problem needs, without exhaustive exploration.",
    "high": "Reasoning effort: high. Reason thoroughly: weigh alternatives and check your work before you act.",
}

# A boolean argument besides the program: templates write a non-string argument each their own way.
FLAGGED_RUN_CODE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_code",
            "description": "Run a program.",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string"}, "verbose": {"type": "boolean"}},
                "required": ["code"],
            },
        },
    }
]

RUN_CODE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_code",
            "description": "Run a program.",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string"}, "language": {"type": "string"}},
                "required": ["code", "language"],
            },
        },
    }
]


def render_template(template_text: str, messages, **variables) -> str:
    return _compile_jinja_template(template_text).render(messages=messages, **variables)


def stock_template(repo: str, revision: str | None = None) -> str:
    """The hub template at ``revision``, else the one ``from_pretrained`` loads, from the local cache only (skips when
    uncached): a glob over the snapshots could compare against a template the repo's file was never cut from."""
    path = try_to_load_from_cache(repo, "chat_template.jinja", revision=revision)
    if not isinstance(path, str):
        skip_uncached(repo, "chat template of", revision)
    return Path(path).read_text()


def build_run_code_call(**arguments) -> list[dict]:
    """One assistant turn's tool calls: a single ``run_code`` call with ``arguments`` as a mapping."""
    return [{"function": {"name": "run_code", "arguments": arguments}}]


def as_text_parts(conversation: list[dict]) -> list[dict]:
    """The OpenAI content-parts form a vLLM server renders for a template that loops over a message's content; vLLM
    hands a tool reply over as a string, and the trainer renders strings throughout."""
    return [
        {**message, "content": [{"type": "text", "text": message["content"]}]}
        if message["role"] != "tool"
        else message
        for message in conversation
    ]
