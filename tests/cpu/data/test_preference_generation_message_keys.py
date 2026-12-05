#!/usr/bin/env python
"""The preference generation map over pairs with no ``prompt`` column: each pair keeps its replies and its generation
prompt at any worker count, where messages that differ in keys would give each worker its own type for a copied
prompt."""

import json

import datasets
import pytest
from accelerate import PartialState

PartialState()

from halo.data.pipeline.preferences import prepare_generative_dataset
from halo.data.sources.loading import load_datasets
from tests.common.models import QWEN3_0_6B
from tests.common.tokenizers import load_cached_tokenizer


@pytest.fixture(autouse=True)
def _isolated_datasets_cache(tmp_path, monkeypatch):
    """A fresh map cache per test: a hit would hide a map that raises. ``datasets`` read its own cache root at import,
    so the JSON loader's files follow only the attribute."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))
    monkeypatch.setattr(datasets.config, "HF_DATASETS_CACHE", tmp_path / "hf_datasets")


@pytest.fixture(scope="module")
def tokenizer():
    return load_cached_tokenizer(QWEN3_0_6B)


def _message(role: str, content: str, thinking: str | None) -> dict:
    return {"role": role, "content": content} | ({"thinking": thinking} if thinking else {})


def _pair(i: int, *, keys_differ: bool) -> dict:
    """A shared user turn, assistant draft and follow-up, then each side's reply. From row 2 on, where ``keys_differ``,
    the draft and the chosen reply carry ``thinking``."""
    thinking = "t" if keys_differ and i >= 2 else None
    shared = [
        _message("user", f"What is {i} + 2?", None),
        _message("assistant", "5", thinking),
        _message("user", "Check it again.", None),
    ]
    return {
        "chosen": [*shared, _message("assistant", str(i + 2), thinking)],
        "rejected": [*shared, _message("assistant", "I cannot tell.", None)],
    }


@pytest.mark.parametrize("num_proc", [1, 2], ids=["one-worker", "two-workers"])
@pytest.mark.parametrize("keys_differ", [True, False], ids=["keys-differ-from-row-2", "uniform-keys"])
def test_each_pair_keeps_its_replies_and_generation_prompt(tmp_path, tokenizer, keys_differ, num_proc):
    rows = [_pair(i, keys_differ=keys_differ) for i in range(4)]
    path = tmp_path / "pairs.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    split = load_datasets(str(path), None, None, template_columns={})["train"]

    generate = prepare_generative_dataset(split, tokenizer, 64, num_proc=num_proc)

    assert generate["chosen"][:] == [row["chosen"][3:] for row in rows]
    assert generate["rejected"][:] == [row["rejected"][3:] for row in rows]
    prompts = [tokenizer.decode(ids) for ids in generate["input_ids"][:]]
    for i, prompt in enumerate(prompts):
        assert f"What is {i} + 2?" in prompt and "Check it again." in prompt, prompt
        assert prompt.endswith("<|im_start|>assistant\n"), prompt


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
