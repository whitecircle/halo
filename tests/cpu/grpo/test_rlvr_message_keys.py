#!/usr/bin/env python
"""Online GRPO's map adds the ``conversation`` column its judges read, which ``datasets`` would type from each worker's
first rows: prompt messages that differ in keys, or a key null in all of a worker's first rows, gave workers types that
do not concatenate, or a type a later writer batch does not cast to. Pinned to the type of the prompt's messages,
every row keeps its messages as they loaded at any worker count, a struct's floats included."""

import json
from functools import partial

import datasets
import pytest
from accelerate import PartialState
from datasets import Dataset, DatasetDict, Features, Json, List, Value

PartialState()

import scripts.training.grpo.online as online_script
from halo.configs.grpo_online import OnlineGRPOScriptArguments
from halo.data.conversation import template_column_kwargs
from halo.data.pipeline.coordinated_map import coordinated_map_and_filter
from halo.data.sources.loading import load_datasets
from tests.common.models import QWEN3_0_6B
from tests.common.tokenizers import load_cached_tokenizer

# Past the 1,000 rows a row map's writer types its columns from.
_ROWS_PAST_FIRST_WRITE = 1100
_LATE_ROW = 1050


@pytest.fixture(autouse=True)
def _isolated_datasets_cache(tmp_path, monkeypatch):
    """A fresh map cache per test: a hit would hide a map that raises. ``datasets`` read its own cache root at import,
    so the JSON loader's files follow only the attribute."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))
    monkeypatch.setattr(datasets.config, "HF_DATASETS_CACHE", tmp_path / "hf_datasets")


@pytest.fixture(scope="module")
def tokenizer():
    return load_cached_tokenizer(QWEN3_0_6B)


def _turns(thinking: str | None, *, every_message_keyed: bool) -> list[dict]:
    """A user turn, an assistant draft and the user's follow-up. Only a draft with ``thinking`` carries the key,
    unless ``every_message_keyed``."""
    user = {"role": "user", "content": "What is 2 + 2?"}
    draft = {"role": "assistant", "content": "5"}
    follow_up = {"role": "user", "content": "Check it again."}
    if every_message_keyed:
        return [user | {"thinking": None}, draft | {"thinking": thinking}, follow_up | {"thinking": None}]
    return [user, draft | ({"thinking": thinking} if thinking else {}), follow_up]


def _keys_differ_from(row: int, num_rows: int) -> list[dict]:
    """The draft carries ``thinking`` from ``row`` on, as in the report."""
    return [
        {"prompt": _turns("t" if i >= row else None, every_message_keyed=False), "answer": str(i)}
        for i in range(num_rows)
    ]


def _thinking_null_until(row: int, num_rows: int) -> list[dict]:
    """Every message carries ``thinking``, null in every row before ``row``: one key set, which loads as a struct."""
    return [
        {"prompt": _turns("t" if i >= row else None, every_message_keyed=True), "answer": str(i)}
        for i in range(num_rows)
    ]


_ROWS = {
    "keys-differ-from-row-2": _keys_differ_from(2, 4),
    "keys-differ-past-the-first-write": _keys_differ_from(_LATE_ROW, _ROWS_PAST_FIRST_WRITE),
    "thinking-null-until-past-the-first-write": _thinking_null_until(_LATE_ROW, _ROWS_PAST_FIRST_WRITE),
}

# Floats a ``Json`` node writes as text rounded to ten decimal places (``0.0``), or reads back off in the last digit.
_ARGUMENTS = {"tiny": 1e-12, "lr": 5e-6, "t": 0.3}


def _one_key_set(num_rows: int) -> list[dict]:
    """Every message keyed alike, a struct on load, the assistant's tool call carrying :data:`_ARGUMENTS`."""
    call = {"type": "function", "function": {"name": "set", "arguments": _ARGUMENTS}}
    turns = [
        {"role": "user", "content": "Set it.", "tool_calls": None},
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "user", "content": "Again.", "tool_calls": None},
    ]
    return [{"prompt": turns, "answer": str(i)} for i in range(num_rows)]


def _process(
    tmp_path,
    monkeypatch,
    tokenizer,
    rows: list[dict],
    num_proc: int,
    system_prompt: str | None = None,
    **script_kwargs,
) -> tuple[DatasetDict, DatasetDict]:
    """``rows`` as they load, and through the map ``main()`` runs at ``num_proc`` workers."""
    path = tmp_path / "rows.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    args = OnlineGRPOScriptArguments(
        dataset=str(path), **{"prompt_field": "prompt", "system_prompt": system_prompt} | script_kwargs
    )
    ds = load_datasets(
        str(path),
        args.test_size,
        args.dataset_ratio,
        conversation_field=args.prompt_field,
        conversation_knob="prompt_field",
        template_columns=template_column_kwargs(args),
    )
    monkeypatch.setattr(
        online_script, "coordinated_map_and_filter", partial(coordinated_map_and_filter, num_proc=num_proc)
    )
    return ds, online_script.process_dataset(args, tokenizer, ds)


@pytest.mark.parametrize("num_proc", [1, 2], ids=["one-worker", "two-workers"])
@pytest.mark.parametrize("shape", list(_ROWS))
def test_every_row_keeps_its_messages_at_any_worker_count(tmp_path, monkeypatch, tokenizer, shape, num_proc):
    rows = _ROWS[shape]

    loaded, mapped = _process(tmp_path, monkeypatch, tokenizer, rows, num_proc)

    train = mapped["train"]
    assert train.features["conversation"] == loaded["train"].features["prompt"]
    assert len(train) == len(rows)
    assert train["conversation"][:] == [row["prompt"] for row in rows]
    assert train["answer"][:] == [row["answer"] for row in rows]
    assert all(prompt.endswith("<|im_start|>assistant\n") for prompt in train["prompt"][:])
    assert mapped["test"].features["conversation"] == loaded["test"].features["prompt"]


@pytest.mark.parametrize("num_proc", [1, 2], ids=["one-worker", "two-workers"])
@pytest.mark.parametrize("system_prompt", [None, "Be brief."], ids=["no-system-prompt", "system-prompt"])
def test_floats_in_messages_of_one_key_set_read_back_as_they_loaded(
    tmp_path, monkeypatch, tokenizer, system_prompt, num_proc
):
    """The prompt loads as a struct that holds the added system turn too, so ``conversation`` stays that struct and
    each float reads back as it loaded."""
    rows = _one_key_set(4)

    loaded, mapped = _process(tmp_path, monkeypatch, tokenizer, rows, num_proc, system_prompt)

    assert loaded["train"]["prompt"][:] == [row["prompt"] for row in rows]
    system = [{"role": "system", "content": system_prompt, "tool_calls": None}] if system_prompt else []
    assert mapped["train"]["conversation"][:] == [system + row["prompt"] for row in rows]


_PARTS = [{"type": "text", "text": "What is 2 + 2?"}]
_PARTS_PROMPT = [{"role": "user", "content": _PARTS}]
_SYSTEM_TURN_SHAPES = {
    # A string's turns are text, so they hold the system turn.
    "string": ("What is 2 + 2?", List({"role": Value("string"), "content": Value("string")})),
    # The system turn's text content does not fit a list of parts.
    "content-parts": (_PARTS_PROMPT, List(Json())),
}


@pytest.mark.parametrize("shape", list(_SYSTEM_TURN_SHAPES))
def test_the_system_turn_takes_json_only_where_the_prompt_type_cannot_hold_it(tmp_path, monkeypatch, tokenizer, shape):
    prompt, feature = _SYSTEM_TURN_SHAPES[shape]
    rows = [{"prompt": prompt, "answer": str(i)} for i in range(4)]

    _, mapped = _process(tmp_path, monkeypatch, tokenizer, rows, num_proc=1, system_prompt="Be brief.")

    turns = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
    assert mapped["train"].features["conversation"] == feature
    assert mapped["train"]["conversation"][:] == [[{"role": "system", "content": "Be brief."}, *turns]] * len(rows)


def test_content_parts_without_a_system_prompt_keep_their_struct(tmp_path, monkeypatch, tokenizer):
    rows = [{"prompt": _PARTS_PROMPT, "answer": str(i)} for i in range(4)]

    loaded, mapped = _process(tmp_path, monkeypatch, tokenizer, rows, num_proc=1)

    assert mapped["train"].features["conversation"] == loaded["train"].features["prompt"] != List(Json())
    assert mapped["train"]["conversation"][:] == [_PARTS_PROMPT] * len(rows)


@pytest.mark.parametrize("num_proc", [1, 2], ids=["one-worker", "two-workers"])
def test_a_string_of_json_text_in_json_typed_content_reads_back_the_string(tmp_path, monkeypatch, tokenizer, num_proc):
    """Content that is text in some rows and parts in others loads as a ``Json`` field of the message struct, which
    holds the system turn, and a dataset list types text content beside it the same. ``datasets`` would store a str
    of JSON text there as the value it parses to."""
    texts = ["42", '{"n": 7, "op": "square"}', "null", "[3, 1, 2]"]
    text_rows = [{"prompt": [{"role": "user", "content": text}], "answer": text} for text in texts]
    mixed_rows = [{"prompt": [{"role": "user", "content": content}], "answer": "4"} for content in ("Hi.", _PARTS)]
    paths = []
    for name, rows in (("text", text_rows), ("mixed", mixed_rows)):
        paths.append(str(tmp_path / f"{name}.jsonl"))
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    system_prompt = '{"task": "math"}'
    args = OnlineGRPOScriptArguments(dataset=paths, prompt_field="prompt", system_prompt=system_prompt)
    ds = load_datasets(
        paths, args.test_size, args.dataset_ratio, conversation_field="prompt", conversation_knob="prompt_field"
    )
    monkeypatch.setattr(
        online_script, "coordinated_map_and_filter", partial(coordinated_map_and_filter, num_proc=num_proc)
    )

    mapped = online_script.process_dataset(args, tokenizer, ds)

    feature = List({"role": Value("string"), "content": Json()})
    assert ds["train"].features["prompt"] == mapped["train"].features["conversation"] == feature
    assert sorted(ds["train"]["answer"][:]) == sorted([*texts, "4", "4"])
    system = {"role": "system", "content": system_prompt}
    by_answer = dict(zip(mapped["train"]["answer"][:], mapped["train"]["conversation"][:], strict=True))
    assert [by_answer[text] for text in texts] == [[system, {"role": "user", "content": text}] for text in texts]


def test_a_prompt_field_of_another_name_types_the_conversation(tmp_path, monkeypatch, tokenizer):
    """The recipes' shape: a string column the map reads and removes."""
    rows = [{"question": f"What is {i} + 2?", "answer": str(i + 2)} for i in range(4)]

    _, mapped = _process(tmp_path, monkeypatch, tokenizer, rows, num_proc=2, prompt_field="question")

    train = mapped["train"]
    assert train.features["conversation"] == List({"role": Value("string"), "content": Value("string")})
    assert train.column_names == ["prompt", "conversation", "answer"]
    assert train["conversation"][:] == [[{"role": "user", "content": row["question"]}] for row in rows]


def test_a_row_over_the_prompt_budget_is_dropped_beside_a_turn_without_content(tmp_path, monkeypatch, tokenizer):
    """The dropped row's blank conversation keeps the null content of its tool-call turn, which ``""`` beside the
    other turns' part lists would not fit. The long row is long in turns: this template renders no content parts."""
    turns = [{"role": "user", "content": _PARTS}, {"role": "assistant", "content": None}]
    rows = [{"prompt": turns * (40 if i == 2 else 1) + _PARTS_PROMPT, "answer": str(i)} for i in range(6)]

    loaded, mapped = _process(tmp_path, monkeypatch, tokenizer, rows, num_proc=1, max_prompt_length=100)

    assert mapped["train"].features["conversation"] == loaded["train"].features["prompt"]
    assert mapped["train"]["answer"][:] == [row["answer"] for i, row in enumerate(rows) if i != 2]


def test_a_row_over_the_prompt_budget_is_dropped_with_a_thinking_part(tmp_path, monkeypatch, tokenizer):
    """A ``thinking`` part is text to a template, so its row is dropped like any other over the budget."""
    reply = [{"type": "thinking", "thinking": "Two and two."}, {"type": "text", "text": "4"}]
    turns = [{"role": "user", "content": _PARTS}, {"role": "assistant", "content": reply}]
    rows = [{"prompt": turns * (40 if i == 2 else 1) + _PARTS_PROMPT, "answer": str(i)} for i in range(6)]

    loaded, mapped = _process(tmp_path, monkeypatch, tokenizer, rows, num_proc=1, max_prompt_length=100)

    assert mapped["train"].features["conversation"] == loaded["train"].features["prompt"]
    assert mapped["train"]["answer"][:] == [row["answer"] for i, row in enumerate(rows) if i != 2]
    assert mapped["train"]["conversation"][:] == [row["prompt"] for i, row in enumerate(rows) if i != 2]


@pytest.mark.parametrize("system_prompt", [None, "Be brief."], ids=["no-system-prompt", "system-prompt"])
def test_a_prompt_list_of_fixed_length_takes_the_system_turn(tokenizer, system_prompt):
    """A list typed at one message has no room for the added turn."""
    message = {"role": Value("string"), "content": Value("string")}
    rows = [{"prompt": [{"role": "user", "content": f"q{i}"}], "answer": str(i)} for i in range(3)]
    split = Dataset.from_list(rows, features=Features(prompt=List(message, length=1), answer=Value("string")))
    args = OnlineGRPOScriptArguments(dataset="org/rlvr", prompt_field="prompt", system_prompt=system_prompt)

    train = online_script.process_dataset(args, tokenizer, DatasetDict(train=split, test=split))["train"]

    lead = [{"role": "system", "content": system_prompt}] if system_prompt else []
    assert train["conversation"][:] == [[*lead, *row["prompt"]] for row in rows]


def test_a_column_only_the_test_split_holds_is_removed(tokenizer):
    """The pinned schema names every column the map writes, so a column the train split lacks leaves the test split
    too, where the writer would refuse it."""
    args = OnlineGRPOScriptArguments(dataset="org/rlvr", prompt_field="prompt")
    rows = _keys_differ_from(1, 2)
    ds = DatasetDict(
        train=Dataset.from_list(rows[:1]),
        test=Dataset.from_list([rows[1] | {"source": "held-out"}]),
    )

    mapped = online_script.process_dataset(args, tokenizer, ds)

    for split in ("train", "test"):
        assert set(mapped[split].column_names) == {"prompt", "conversation", "answer"}, split
    assert mapped["test"]["conversation"][:] == ds["test"]["prompt"][:]


def test_a_split_the_run_does_not_read_is_left_out(tokenizer):
    """A source may carry a third split without the prompt column, which no feature could be read from."""
    args = OnlineGRPOScriptArguments(dataset="org/rlvr", prompt_field="prompt")
    rows = _keys_differ_from(1, 2)
    ds = DatasetDict(
        train=Dataset.from_list(rows[:1]),
        test=Dataset.from_list(rows[1:]),
        fewshot=Dataset.from_list([{"text": "worked example"}]),
    )

    mapped = online_script.process_dataset(args, tokenizer, ds)

    assert list(mapped) == ["train", "test"]
    assert mapped["train"]["conversation"][:] == ds["train"]["prompt"][:]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
