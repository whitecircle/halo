#!/usr/bin/env python
"""Environment GRPO's map writes ``prompt`` from another ``prompt_field`` and ``answer`` from another ``answer_field``:
every row keeps its messages, answer and context as they loaded at any worker count, where messages that differ in
keys would give each worker its own type for the copy, or every message every key of the file."""

import json
from functools import partial

import datasets
import pytest
from accelerate import PartialState
from datasets import Dataset, DatasetDict, Features, Json, List, Value

PartialState()

import scripts.training.grpo.environmental as env_script
from halo.configs.grpo_environmental import EnvironmentalGRPOScriptArguments
from halo.data.pipeline.coordinated_map import coordinated_map_and_filter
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


def _turns(thinking: str | None) -> list[dict]:
    """A user turn, an assistant draft and the user's follow-up; only a draft with ``thinking`` carries the key."""
    draft = {"role": "assistant", "content": "5"} | ({"thinking": thinking} if thinking else {})
    return [{"role": "user", "content": "What is 2 + 2?"}, draft, {"role": "user", "content": "Check it again."}]


def _rows(prompt_field: str, *, keys_differ: bool) -> list[dict]:
    """From row 2 on, where ``keys_differ``, the draft carries ``thinking`` and the answer a ``checker``."""
    rows = []
    for i in range(4):
        differs = keys_differ and i >= 2
        solution = {"tests": [str(i)]} | ({"checker": "exact"} if differs else {})
        rows.append({prompt_field: _turns("t" if differs else None), "solution": solution, "level": f"l{i}"})
    return rows


def _process(tmp_path, monkeypatch, tokenizer, rows: list[dict], prompt_field: str, num_proc: int, **script_kwargs):
    """``rows`` through the load and the map ``main()`` runs, at ``num_proc`` workers."""
    path = tmp_path / "rows.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    args = EnvironmentalGRPOScriptArguments(
        dataset=str(path),
        prompt_field=prompt_field,
        answer_field="solution",
        context_fields=["level"],
        **script_kwargs,
    )
    ds = load_datasets(str(path), None, None, conversation_field=prompt_field, conversation_knob="prompt_field")
    monkeypatch.setattr(
        env_script, "coordinated_map_and_filter", partial(coordinated_map_and_filter, num_proc=num_proc)
    )
    return env_script.process_dataset(args, tokenizer, ds)


@pytest.mark.parametrize("num_proc", [1, 2], ids=["one-worker", "two-workers"])
@pytest.mark.parametrize("keys_differ", [True, False], ids=["keys-differ-from-row-2", "uniform-keys"])
@pytest.mark.parametrize("prompt_field", ["messages", "prompt"])
def test_every_row_keeps_its_messages_answer_and_context(
    tmp_path, monkeypatch, tokenizer, prompt_field, keys_differ, num_proc
):
    rows = _rows(prompt_field, keys_differ=keys_differ)

    mapped = _process(tmp_path, monkeypatch, tokenizer, rows, prompt_field, num_proc)

    for split in ("train", "test"):
        processed = mapped[split]
        assert sorted(processed.column_names) == ["answer", "level", "prompt"], split
        assert processed["prompt"][:] == [row[prompt_field] for row in rows], split
        assert processed["answer"][:] == [row["solution"] for row in rows], split
        assert processed["level"][:] == [row["level"] for row in rows], split


@pytest.mark.parametrize("prompt_field", ["messages", "prompt"])
def test_a_row_over_the_prompt_budget_is_dropped_with_a_thinking_part(tmp_path, monkeypatch, tokenizer, prompt_field):
    """The row is dropped through a blank copy of its prompt, which a ``thinking`` part must not keep counting as
    content. The long row is long in turns: this template renders no content parts."""
    question = [{"type": "text", "text": "What is 2 + 2?"}]
    reply = [{"type": "thinking", "thinking": "Two and two."}, {"type": "text", "text": "4"}]
    turns = [{"role": "user", "content": question}, {"role": "assistant", "content": reply}]
    rows = [
        {prompt_field: turns * (40 if i == 2 else 1) + turns[:1], "solution": str(i), "level": f"l{i}"}
        for i in range(6)
    ]

    train = _process(tmp_path, monkeypatch, tokenizer, rows, prompt_field, num_proc=1, max_prompt_length=100)["train"]

    assert train["level"][:] == [row["level"] for i, row in enumerate(rows) if i != 2]
    assert train["prompt"][:] == [row[prompt_field] for i, row in enumerate(rows) if i != 2]


@pytest.mark.parametrize("num_proc", [1, 2], ids=["one-worker", "two-workers"])
def test_an_answer_of_mixed_types_reads_back_as_it_loaded(tmp_path, monkeypatch, tokenizer, num_proc):
    """The loader types an answer column mixing a dict, a string and a list as ``Json``; the copy under ``answer``
    keeps each value's own type, where a type inferred from the first value cannot take the others."""
    solutions = [{"tests": ["1"]}, "exact", [1, 2], {"tests": ["2"], "checker": "exact"}]
    rows = [{"messages": _turns(None), "solution": solution, "level": "l0"} for solution in solutions]

    mapped = _process(tmp_path, monkeypatch, tokenizer, rows, "messages", num_proc)

    assert mapped["train"]["answer"][:] == solutions


def test_a_float_in_struct_typed_messages_reads_back_as_it_loaded(tmp_path, monkeypatch, tokenizer):
    """Every message carries every key, so the loader types the messages as a struct, which holds a float exactly;
    ``Json`` would store ``1e-12`` as ``0.0`` and ``1/3`` to ten decimals."""
    arguments = {"tolerance": 1e-12, "weight": 1 / 3}
    call = {"type": "function", "function": {"name": "check", "arguments": arguments}}
    messages = [
        {"role": "user", "content": "Check it.", "tool_calls": None},
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "user", "content": "Again.", "tool_calls": None},
    ]
    rows = [{"messages": messages, "solution": 1e-12, "level": "l0"} for _ in range(2)]

    train = _process(tmp_path, monkeypatch, tokenizer, rows, "messages", num_proc=2)["train"]

    assert train["prompt"][:] == [messages, messages]
    assert train["answer"][:] == [1e-12, 1e-12]


def test_a_string_prompt_is_written_as_its_one_user_turn(tmp_path, monkeypatch, tokenizer):
    rows = [{"question": f"What is {i} + 2?", "solution": str(i + 2), "level": "l0"} for i in range(4)]

    train = _process(tmp_path, monkeypatch, tokenizer, rows, "question", num_proc=2)["train"]

    assert train.features["prompt"] == List({"role": Value("string"), "content": Value("string")})
    assert train["prompt"][:] == [[{"role": "user", "content": row["question"]}] for row in rows]


_TEXT_MESSAGE = {"role": Value("string"), "content": Value("string")}


def test_each_split_is_written_at_its_own_types(tokenizer):
    """A source's splits can type the same column apart: the test split's messages differ in keys and its answers
    are numbers, where train's are a struct and text."""
    args = EnvironmentalGRPOScriptArguments(dataset="org/env", prompt_field="messages", answer_field="solution")
    train_rows = [{"messages": [{"role": "user", "content": f"q{i}"}], "solution": str(i)} for i in range(2)]
    test_rows = [
        {"messages": [{"role": "user", "content": "t0"}], "solution": 2},
        {"messages": [{"role": "user", "content": "t1", "name": "alice"}], "solution": 3},
    ]
    ds = DatasetDict(
        train=Dataset.from_list(train_rows, features=Features(messages=List(_TEXT_MESSAGE), solution=Value("string"))),
        test=Dataset.from_list(test_rows, features=Features(messages=List(Json()), solution=Value("int64"))),
    )

    mapped = env_script.process_dataset(args, tokenizer, ds)

    for split, rows in (("train", train_rows), ("test", test_rows)):
        assert mapped[split].features == Features(
            prompt=ds[split].features["messages"], answer=ds[split].features["solution"]
        )
        assert mapped[split]["prompt"][:] == [row["messages"] for row in rows], split
        assert mapped[split]["answer"][:] == [row["solution"] for row in rows], split


@pytest.mark.parametrize("own_answer_is_context", [False, True], ids=["renamed-wins", "context-answer-wins"])
def test_a_renamed_answer_goes_over_the_rows_own_unless_a_context_field_names_it(tokenizer, own_answer_is_context):
    rows = [
        {"messages": [{"role": "user", "content": f"q{i}"}], "solution": f"s{i}", "answer": f"own{i}"}
        for i in range(3)
    ]
    args = EnvironmentalGRPOScriptArguments(
        dataset="org/env",
        prompt_field="messages",
        answer_field="solution",
        context_fields=["answer"] if own_answer_is_context else [],
    )
    split = Dataset.from_list(rows)

    train = env_script.process_dataset(args, tokenizer, DatasetDict(train=split, test=split))["train"]

    assert sorted(train.column_names) == ["answer", "prompt"]
    assert train["answer"][:] == [row["answer" if own_answer_is_context else "solution"] for row in rows]


@pytest.mark.parametrize("keeps_source", [False, True], ids=["source-dropped", "source-a-context-field"])
@pytest.mark.parametrize("prompt_field", ["messages", "prompt"])
def test_a_string_of_json_text_under_a_json_field_reads_back_the_string(tokenizer, prompt_field, keeps_source):
    """``datasets`` stores a str of JSON text at a ``Json`` leaf as the value it parses to: the task and the answer
    the environment grades against are such strs. A context field that is also the answer's source is read by the
    map and not returned."""
    contents = ["42", "[3, 1, 2]", '{"n": 7, "op": "square"}', "plain"]
    solutions = ["42", "null", "true", "exact"]
    rows = [
        {prompt_field: [{"role": "user", "content": content}], "solution": solution}
        for content, solution in zip(contents, solutions, strict=True)
    ]
    text = Features({prompt_field: List(_TEXT_MESSAGE), "solution": Value("string")})
    stored = Features({prompt_field: List(_TEXT_MESSAGE | {"content": Json()}), "solution": Json()})
    split = Dataset.from_list(rows, features=text).cast(stored)
    assert split[prompt_field][:] == [row[prompt_field] for row in rows]
    args = EnvironmentalGRPOScriptArguments(
        dataset="org/env",
        prompt_field=prompt_field,
        answer_field="solution",
        context_fields=["solution"] if keeps_source else [],
    )

    train = env_script.process_dataset(args, tokenizer, DatasetDict(train=split, test=split))["train"]

    assert train["prompt"][:] == [row[prompt_field] for row in rows]
    assert train["answer"][:] == solutions
    if keeps_source:
        assert train["solution"][:] == solutions


def test_a_split_the_run_does_not_read_is_left_out(tokenizer):
    """A source may carry a third split without the prompt column, which no feature could be read from."""
    args = EnvironmentalGRPOScriptArguments(dataset="org/env", prompt_field="messages", answer_field="solution")
    split = Dataset.from_list([{"messages": [{"role": "user", "content": "q"}], "solution": "s"}])
    ds = DatasetDict(train=split, test=split, fewshot=Dataset.from_list([{"text": "worked example"}]))

    mapped = env_script.process_dataset(args, tokenizer, ds)

    assert list(mapped) == ["train", "test"]
    assert mapped["train"]["answer"][:] == ["s"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
