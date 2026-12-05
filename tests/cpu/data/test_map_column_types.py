#!/usr/bin/env python
"""Message dicts whose keys differ load as ``List(Json)``, under which ``datasets`` stores a rendered prompt written back
over the column as its characters: offline GRPO's and the preference tokenizers raise on them, or tokenize each
character alone. A coordinated map writes such a value as the type it is, raises on a column holding both shapes at any
worker count, and maps a dataset with no ``Json`` column exactly as ``datasets`` does, under the cache name it had."""

import copy
import importlib
import inspect
import json
import os
from functools import partial
from unittest import mock

import pytest
from accelerate import PartialState
from datasets import ClassLabel, Dataset, DatasetDict, Features, Json, List, Value, load_dataset
from transformers.utils import chat_template_utils

PartialState()

import scripts.training.grpo.offline as offline_script
from halo.configs.grpo_offline import OfflineGRPOConfig
from halo.data.pipeline import map_cache_key, map_column_types
from halo.data.pipeline.coordinated_map import coordinated_map, datasets_cache_dir
from halo.data.pipeline.map_cache_key import map_cache_file_name
from halo.data.pipeline.preferences import (
    prepare_preference_datasets,
    render_preference_row,
    tokenize_preference_row,
)
from halo.trainers.grpo.offline.group_rows import tokenize_offline_splits
from tests.common.datasets import CHAT_TEMPLATE_NOW
from tests.common.models import GPT_OSS_20B, QWEN3_0_6B
from tests.common.repo import REPO_ROOT
from tests.common.tokenizers import load_cached_tokenizer

_SYSTEM = {"role": "system", "content": "You are helpful."}
_USER = {"role": "user", "content": "Turn 1 task"}
# Only the second prompt's history turn carries ``thinking``, so the column loads as ``List(Json)``.
_PROMPTS = [
    [_SYSTEM, _USER],
    [
        _SYSTEM,
        _USER,
        {"role": "assistant", "thinking": "plan", "content": "draft"},
        {"role": "user", "content": "Fix"},
    ],
]
_MIXED_GROUP = [[{"role": "assistant", "thinking": "t", "content": "a"}], [{"role": "assistant", "content": "b"}]]
# Tool-call arguments whose keys differ load as a ``Json`` field of the message struct.
_ARGUMENTS = [{"city": "Paris"}, {"days": 3}]

_UNIFORM_FEATURES = Features(
    {
        "prompt": List({"role": Value("string"), "content": Value("string")}),
        "label": ClassLabel(names=["neg", "pos"]),
        "count": Value("int64"),
    }
)

_calls: list[int] = []


@pytest.fixture(autouse=True)
def _isolated_datasets_cache(tmp_path, monkeypatch):
    """A fresh map cache per test: a hit would hide a map that raises."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))
    _calls.clear()


@pytest.fixture(autouse=True)
def _pinned_template_clock(monkeypatch):
    """Harmony stamps today's date, so a test crossing midnight UTC would compare two dates. Workers fork with it."""
    monkeypatch.setattr(chat_template_utils, "datetime", mock.Mock(now=mock.Mock(return_value=CHAT_TEMPLATE_NOW)))


def _load_jsonl(tmp_path, rows: list[dict]) -> Dataset:
    """``rows`` through the JSON loader a local ``.jsonl`` source takes."""
    path = tmp_path / f"rows-{len(list(tmp_path.glob('rows-*')))}.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return load_dataset("json", data_files=str(path), split="train", cache_dir=str(tmp_path / "loaded"))


def _harmony_tokenizer():
    tokenizer = load_cached_tokenizer(GPT_OSS_20B)
    tokenizer.chat_template = (REPO_ROOT / "jinja-templates" / "gpt-oss" / "gpt-oss-harmony.jinja").read_text()
    return tokenizer


def _splits(dataset: Dataset) -> DatasetDict:
    return DatasetDict(train=dataset, test=dataset)


def _each_split(mapped: Dataset | DatasetDict) -> list[Dataset]:
    return list(mapped.values()) if isinstance(mapped, DatasetDict) else [mapped]


def _offline_render(tokenizer, reasoning_effort_field: str | None = None):
    return partial(
        offline_script.render_offline_grpo_row,
        tokenizer=tokenizer,
        tools_field=None,
        reasoning_effort_field=reasoning_effort_field,
    )


def _reporter_rows(task: str) -> list[dict]:
    """The issue's two offline GRPO rows, the first user turn reading ``task``."""
    user = {"role": "user", "content": task}
    history = [
        {"role": "assistant", "thinking": "", "content": "draft"},
        {"role": "user", "content": "Feedback: fix it"},
    ]
    return [
        {
            "prompt": [_SYSTEM, user],
            "completions": [
                [{"role": "assistant", "thinking": "plan", "content": "ans1"}],
                [{"role": "assistant", "thinking": "plan2", "content": "ans2"}],
            ],
            "rewards": [1.0, 0.0],
            "reasoning_effort": "low",
        },
        {
            "prompt": [_SYSTEM, user, *history],
            "completions": [
                [{"role": "assistant", "thinking": "fix", "content": "fixed"}],
                [{"role": "assistant", "thinking": "bad", "content": "draft"}],
            ],
            "rewards": [0.9, 0.1],
            "reasoning_effort": "low",
        },
    ]


@pytest.mark.parametrize("num_proc", [1, 2])
@pytest.mark.parametrize(("template", "task"), [("harmony", "Turn 1 task"), ("qwen3", "Turn one task")])
def test_the_reporters_offline_grpo_rows_render_and_tokenize(tmp_path, template, task, num_proc):
    """Harmony's render holds digits, which fail the tokenizer as characters; the Qwen3 render holds none, and its
    characters would tokenize one id each with no error."""
    tokenizer = _harmony_tokenizer() if template == "harmony" else load_cached_tokenizer(QWEN3_0_6B)
    rows = _reporter_rows(task)
    loaded = _load_jsonl(tmp_path, rows)
    assert loaded.features["prompt"] == List(Json())
    render = _offline_render(tokenizer, reasoning_effort_field="reasoning_effort")
    rendered = coordinated_map(_splits(loaded), render, desc="render", num_proc=num_proc)

    expected = [render(copy.deepcopy(row)) for row in rows]
    assert rendered["train"].column_names == loaded.column_names
    assert rendered["train"].features["prompt"] == Value("string")
    assert rendered["train"]["prompt"][:] == [row["prompt"] for row in expected]
    assert rendered["train"]["completions"][:] == [row["completions"] for row in expected]
    config = OfflineGRPOConfig(
        output_dir=str(tmp_path / "out"), use_cpu=True, bf16=False, report_to="none", dataset_num_proc=num_proc
    )
    train, _ = tokenize_offline_splits(rendered["train"], rendered["test"], config, tokenizer, None, None)
    assert {tokenizer.decode(ids) for ids in train["prompt_input_ids"]} == {row["prompt"] for row in expected}


@pytest.mark.parametrize("num_proc", [1, 2])
def test_preference_rows_render_and_tokenize(tmp_path, num_proc):
    tokenizer = _harmony_tokenizer()
    chosen = [
        [{"role": "assistant", "thinking": "t", "content": "Paris."}],
        [{"role": "assistant", "content": "Rome."}],
    ]
    rows = [
        {"prompt": prompt, "chosen": reply, "rejected": [{"role": "assistant", "content": "Lyon."}]}
        for prompt, reply in zip(_PROMPTS, chosen, strict=True)
    ]
    loaded = _load_jsonl(tmp_path, rows)
    train, _ = prepare_preference_datasets(loaded, loaded, tokenizer, num_proc=num_proc)

    assert [train.features[field] for field in ("prompt", "chosen", "rejected")] == [Value("string")] * 3
    for row, raw in zip(train, rows, strict=True):
        assert row == render_preference_row(copy.deepcopy(raw), tokenizer)
        ids = tokenize_preference_row(
            row, tokenizer, max_prompt_length=None, max_completion_length=None, truncation_mode="keep_end"
        )
        assert tokenizer.decode(ids["prompt_input_ids"] + ids["chosen_input_ids"]) == row["prompt"] + row["chosen"]


@pytest.mark.parametrize("num_proc", [1, 2])
@pytest.mark.parametrize("empty_group_row", [None, 1], ids=["full", "empty-group"])
def test_completions_whose_messages_differ_in_keys_render_as_strings(tmp_path, num_proc, empty_group_row):
    """An empty group fits either shape and renders to an empty list beside the rendered ones."""
    rows = [{"prompt": [_USER], "completions": _MIXED_GROUP, "rewards": [1.0, 0.0]} for _ in range(4)]
    if empty_group_row is not None:
        rows[empty_group_row] = {"prompt": [_USER], "completions": [], "rewards": []}
    loaded = _load_jsonl(tmp_path, rows)
    assert loaded.features["completions"] == List(List(Json()))
    render = _offline_render(load_cached_tokenizer(QWEN3_0_6B))
    rendered = coordinated_map(loaded, render, desc="render completions", num_proc=num_proc)

    assert rendered.features["completions"] == List(Value("string"))
    assert rendered["completions"][:] == [render(copy.deepcopy(row))["completions"] for row in rows]


def _joined(messages: list[dict]) -> str:
    return "".join(f"<{message['role']}>{message['content']}" for message in messages)


def _render_fresh(row):
    return {"prompt": _joined(row["prompt"])}


def _render_batch(batch):
    return {"prompt": [_joined(prompt) for prompt in batch["prompt"]]}


def _render_batch_in_place(batch):
    batch["prompt"] = [_joined(prompt) for prompt in batch["prompt"]]
    return batch


@pytest.mark.parametrize("num_proc", [1, 2])
def test_a_batched_render_stays_strings(tmp_path, num_proc):
    loaded = _load_jsonl(tmp_path, [{"prompt": prompt} for prompt in _PROMPTS * 2])
    mapped = coordinated_map(loaded, _render_batch, desc="batched render", num_proc=num_proc, batched=True)
    assert mapped.features["prompt"] == Value("string")
    assert mapped["prompt"][:] == [_joined(prompt) for prompt in _PROMPTS * 2]


@pytest.mark.parametrize("num_proc", [1, 2])
def test_a_batch_returned_in_place_keeps_the_json_column_it_never_read(tmp_path, num_proc):
    """``datasets`` writes the unread ``completions`` from the input batch, and its temporary column takes a None per
    row of each batch, the last one short."""
    rows = [{"prompt": _PROMPTS[index % 2], "completions": _MIXED_GROUP} for index in range(5)]
    loaded = _load_jsonl(tmp_path, rows)
    mapped = coordinated_map(
        loaded, _render_batch_in_place, desc="batch in place", num_proc=num_proc, batched=True, batch_size=3
    )
    assert mapped.column_names == loaded.column_names
    assert mapped.features["completions"] == loaded.features["completions"]
    assert mapped["completions"][:] == [_MIXED_GROUP] * 5
    assert mapped["prompt"][:] == [_joined(row["prompt"]) for row in rows]


async def _render_async(row):
    return {"prompt": _joined(row["prompt"])}


@pytest.mark.parametrize("num_proc", [1, 2])
def test_an_async_render_stays_strings(tmp_path, num_proc):
    loaded = _load_jsonl(tmp_path, [{"prompt": prompt} for prompt in _PROMPTS])
    mapped = coordinated_map(loaded, _render_async, desc="async render", num_proc=num_proc)
    assert mapped.features["prompt"] == Value("string")
    assert mapped["prompt"][:] == [_joined(prompt) for prompt in _PROMPTS]


def _rendered_group(group):
    return [_joined(completion) for completion in group]


def _kept_group(group):
    return group


def _first_group_replaced(row, first, others):
    return {"completions": first if row["index"] == 0 else others(row["completions"])}


@pytest.mark.parametrize("num_proc", [1, 2])
@pytest.mark.parametrize("first", [[], [None, None]], ids=["empty", "none-items"])
@pytest.mark.parametrize("others", [_rendered_group, _kept_group], ids=["beside-rendered", "beside-kept"])
def test_an_empty_or_all_none_group_fits_either_shape(tmp_path, num_proc, first, others):
    loaded = _load_jsonl(tmp_path, [{"index": index, "completions": _MIXED_GROUP} for index in range(4)])
    fn = partial(_first_group_replaced, first=first, others=others)
    mapped = coordinated_map(loaded, fn, desc="first group replaced", num_proc=num_proc)
    assert mapped["completions"][:] == [first, *(others(_MIXED_GROUP) for _ in range(3))]


def _str_of_answer(row):
    return {"answer": str(row["answer"])}


def _dict_of_prompt(row):
    return {"prompt": {"first": row["prompt"][0]["content"]}}


def _appended_message(row):
    return {"prompt": [*row["prompt"], {"role": "assistant", "content": "7"}]}


def _json_text_items(row):
    return {"prompt": ["7", '{"a": 1}', "null", "plain"]}


def _arguments_as_text(row):
    """Tool-call arguments as the JSON text OpenAI-format messages carry."""
    return {"messages": [{**message, "arguments": json.dumps(message["arguments"])} for message in row["messages"]]}


@pytest.mark.parametrize("num_proc", [1, 2])
@pytest.mark.parametrize("container", [Dataset, DatasetDict])
@pytest.mark.parametrize(
    ("rows", "fn", "column", "feature", "expected"),
    [
        # A mixed column loads as Json, which reads a str of JSON text back as the value it parses to.
        ([{"answer": "1/2"}, {"answer": 7}, {"answer": "x"}], _str_of_answer, "answer", Json(), ["1/2", "7", "x"]),
        (
            [{"prompt": prompt} for prompt in _PROMPTS],
            _dict_of_prompt,
            "prompt",
            {"first": Value("string")},
            [{"first": "You are helpful."}] * 2,
        ),
        (
            [{"prompt": prompt} for prompt in _PROMPTS],
            _appended_message,
            "prompt",
            List(Json()),
            [[*prompt, {"role": "assistant", "content": "7"}] for prompt in _PROMPTS],
        ),
        (
            [{"prompt": prompt} for prompt in _PROMPTS],
            _json_text_items,
            "prompt",
            List(Json()),
            [["7", '{"a": 1}', "null", "plain"]] * 2,
        ),
        (
            [{"messages": [{"role": "assistant", "content": "", "arguments": arguments}]} for arguments in _ARGUMENTS],
            _arguments_as_text,
            "messages",
            List({"role": Value("string"), "content": Value("string"), "arguments": Json()}),
            [[{"role": "assistant", "content": "", "arguments": json.dumps(arguments)}] for arguments in _ARGUMENTS],
        ),
    ],
    ids=["json-text-under-json", "dict-over-list", "list-in-its-shape", "json-text-items", "json-text-in-a-struct"],
)
def test_a_returned_json_column_reads_back_as_returned(
    tmp_path, num_proc, container, rows, fn, column, feature, expected
):
    loaded = _load_jsonl(tmp_path, rows)
    mapped = coordinated_map(
        loaded if container is Dataset else _splits(loaded), fn, desc="returned shapes", num_proc=num_proc
    )
    for split in _each_split(mapped):
        assert split.features[column] == feature
        assert split[column][:] == expected
        assert split.column_names == loaded.column_names


_RENDERED = {"prompt": "<rendered>"}


def _same_dict_every_row(row):
    return _RENDERED


def test_the_dict_a_function_returns_is_left_as_returned(tmp_path):
    loaded = _load_jsonl(tmp_path, [{"prompt": prompt} for prompt in _PROMPTS])
    mapped = coordinated_map(loaded, _same_dict_every_row, desc="same dict", num_proc=1)
    assert mapped["prompt"][:] == ["<rendered>"] * 2
    assert _RENDERED == {"prompt": "<rendered>"}


def _rendered_meta(row):
    return {"meta": f"{row['meta']['id']}:{row['meta']['tags']}"}


def test_a_string_over_a_struct_with_a_json_field_is_written_as_a_string():
    """A struct holding a ``Json`` field takes a dict, so a string returned over it moves, never walked as a dict."""
    features = Features({"meta": {"tags": Json(), "id": Value("int64")}})
    rows = Dataset.from_dict({"meta": [{"tags": ["a"], "id": 1}, {"tags": {"b": 2}, "id": 2}]}, features=features)
    mapped = coordinated_map(rows, _rendered_meta, desc="struct as string", num_proc=1)
    assert mapped.features == Features({"meta": Value("string")})
    assert mapped["meta"][:] == ["1:['a']", "2:{'b': 2}"]


def _indexed_rows(tmp_path, count: int) -> Dataset:
    return _load_jsonl(tmp_path, [{"index": index, "prompt": _PROMPTS[index % 2]} for index in range(count)])


def _nothing(batch):
    return {}


def test_a_batch_returning_nothing_is_left_to_datasets(tmp_path):
    loaded = _indexed_rows(tmp_path, 2)
    mapped = coordinated_map(loaded, _nothing, desc="nothing", num_proc=1, batched=True)
    assert mapped.features == loaded.features
    assert mapped.to_list() == loaded.to_list()


def _render_odd_rows(row):
    return {"prompt": _joined(row["prompt"])} if row["index"] % 2 else {}


def _first_message_of_even_rows(row):
    return {} if row["index"] % 2 else {"prompt": row["prompt"][:1]}


@pytest.mark.parametrize("num_proc", [1, 2])
@pytest.mark.parametrize("container", [Dataset, DatasetDict])
def test_a_column_rendered_in_some_rows_and_left_out_of_others_raises(tmp_path, num_proc, container):
    """A row that leaves the column out keeps the input's messages, beside the rendered rows."""
    loaded = _indexed_rows(tmp_path, 4)
    with pytest.raises(TypeError, match="returned column 'prompt' both in the shape its feature List"):
        coordinated_map(
            loaded if container is Dataset else _splits(loaded), _render_odd_rows, desc="left out", num_proc=num_proc
        )


@pytest.mark.parametrize("num_proc", [1, 2])
@pytest.mark.parametrize("container", [Dataset, DatasetDict])
def test_a_column_returned_in_its_shape_in_some_rows_writes_what_datasets_writes(tmp_path, num_proc, container):
    loaded = _indexed_rows(tmp_path, 4)
    data = loaded if container is Dataset else _splits(loaded)
    reference = data.map(_first_message_of_even_rows)
    mapped = coordinated_map(data, _first_message_of_even_rows, desc="returned in some", num_proc=num_proc)
    for split, reference_split in zip(_each_split(mapped), _each_split(reference), strict=True):
        assert split.features == reference_split.features
        assert split.to_list() == reference_split.to_list()


def _render_from_the_third_row(row):
    return {"prompt": _joined(row["prompt"]) if row["index"] >= 2 else row["prompt"]}


@pytest.mark.parametrize("num_proc", [1, 2])
def test_a_column_holding_both_shapes_raises(tmp_path, num_proc):
    """At two workers each sees one shape, which only the check after the map can tell."""
    with pytest.raises(TypeError, match="returned column 'prompt' both in the shape its feature List"):
        coordinated_map(_indexed_rows(tmp_path, 4), _render_from_the_third_row, desc="both shapes", num_proc=num_proc)


def _train_and_test(tmp_path) -> DatasetDict:
    rows = _load_jsonl(tmp_path, [{"split": "", "prompt": prompt} for prompt in _PROMPTS])
    return DatasetDict(train=rows.map(lambda row: {"split": "train"}), test=rows.map(lambda row: {"split": "test"}))


def _render_train_only(row):
    return {"prompt": _joined(row["prompt"]) if row["split"] == "train" else row["prompt"]}


@pytest.mark.parametrize("num_proc", [1, 2])
def test_a_column_one_split_renders_and_another_keeps_raises(tmp_path, num_proc):
    with pytest.raises(TypeError, match="returned column 'prompt' both in the shape"):
        coordinated_map(_train_and_test(tmp_path), _render_train_only, desc="split shapes", num_proc=num_proc)


def _render_train_and_drop_test(row):
    return {"prompt": _joined(row["prompt"]) if row["split"] == "train" else None}


@pytest.mark.parametrize("num_proc", [1, 2])
def test_a_split_returning_only_none_keeps_its_feature(tmp_path, num_proc):
    splits = _train_and_test(tmp_path)
    mapped = coordinated_map(splits, _render_train_and_drop_test, desc="none split", num_proc=num_proc)
    assert mapped["train"].features["prompt"] == Value("string")
    assert mapped["test"].features["prompt"] == splits["test"].features["prompt"]
    assert mapped["test"]["prompt"][:] == [None, None]


def _keep_then_render(row):
    _calls.append(row["index"])
    return {"prompt": _joined(row["prompt"]) if row["index"] >= 1050 else row["prompt"]}


def _leave_out_then_render(row):
    _calls.append(row["index"])
    return {"prompt": _joined(row["prompt"])} if row["index"] >= 1050 else {}


@pytest.mark.parametrize("fn", [_keep_then_render, _leave_out_then_render], ids=["kept", "left-out"])
def test_a_worker_raises_at_the_row_that_mixes_shapes(tmp_path, fn):
    """The writer flushes 1,000 rows at a time, so the temporary column's first batch holds only None, and the string a
    later row moves there would fail its cast with no column named. The worker raises first, mid-map."""
    with pytest.raises(TypeError, match="returned column 'prompt' both in the shape"):
        coordinated_map(_indexed_rows(tmp_path, 1100), fn, desc="mixed late", num_proc=1)
    assert _calls == list(range(1051))


def _none_until(row, first):
    return {"prompt": _joined(row["prompt"]) if row["index"] >= first else None}


def _none_until_in_batch(batch, first):
    rows = zip(batch["index"], batch["prompt"], strict=True)
    return {"prompt": [_joined(prompt) if index >= first else None for index, prompt in rows]}


@pytest.mark.parametrize(
    ("count", "fn", "map_kwargs", "row"),
    [
        (1100, partial(_none_until, first=1050), {}, 1050),
        (8, partial(_none_until, first=6), {"writer_batch_size": 4}, 6),
        (8, partial(_none_until_in_batch, first=4), {"batched": True, "batch_size": 4}, 4),
    ],
    ids=["rows", "writer-batch-size", "batched"],
)
def test_a_shape_first_returned_after_the_first_write_raises_by_name(tmp_path, count, fn, map_kwargs, row):
    """The writer typed the temporary column from rows that held only None there, so a later string cannot fit it."""
    late = f"returned column 'prompt' in a shape .* only from a worker's row {row} on"
    with pytest.raises(TypeError, match=late):
        coordinated_map(_indexed_rows(tmp_path, count), fn, desc="late shape", num_proc=1, **map_kwargs)


def _render_held_prompts(row):
    return {} if row["prompt"] is None else {"prompt": _joined(row["prompt"])}


@pytest.mark.parametrize("num_proc", [1, 2])
def test_rows_that_leave_out_a_null_column_read_back_none_beside_rendered_rows(tmp_path, num_proc):
    """A row that leaves the column out keeps the input's None, which either shape takes."""
    prompts = [_PROMPTS[0], None, _PROMPTS[1], None]
    loaded = _load_jsonl(tmp_path, [{"prompt": prompt} for prompt in prompts])
    assert loaded.features["prompt"] == List(Json())
    mapped = coordinated_map(loaded, _render_held_prompts, desc="null left out", num_proc=num_proc)
    assert mapped.features["prompt"] == Value("string")
    assert mapped["prompt"][:] == [None if prompt is None else _joined(prompt) for prompt in prompts]


def _render_in_place(row):
    _calls.append(1)
    row["prompt"] = _joined(row["prompt"])
    return row


def _index_alone(row):
    return {"index": row["index"]}


@pytest.mark.parametrize("num_proc", [1, 2])
@pytest.mark.parametrize("fn", [_render_in_place, _index_alone], ids=["set-in-place", "left-out"])
def test_a_removed_column_is_not_written(tmp_path, num_proc, fn):
    """Neither the column nor a temporary one for it reaches the cache file."""
    loaded = _load_jsonl(tmp_path, [{"index": index, "prompt": prompt} for index, prompt in enumerate(_PROMPTS)])
    mapped = coordinated_map(loaded, fn, desc="removed", num_proc=num_proc, remove_columns=["prompt"])
    assert mapped.to_list() == [{"index": 0}, {"index": 1}]
    written = {tuple(Dataset.from_file(cache["filename"]).column_names) for cache in mapped.cache_files}
    assert written == {("index",)}


def test_a_rerun_reads_the_retyped_column_from_the_cache(tmp_path):
    loaded = _load_jsonl(tmp_path, [{"prompt": prompt} for prompt in _PROMPTS])
    first = coordinated_map(loaded, _render_in_place, desc="cached render", num_proc=1)
    _calls.clear()
    again = coordinated_map(loaded, _render_in_place, desc="cached render", num_proc=1)
    assert not _calls
    assert again.features == first.features == Features({"prompt": Value("string")})
    assert again.to_list() == first.to_list()


def test_a_cache_written_before_the_typing_is_not_served(tmp_path):
    loaded = _load_jsonl(tmp_path, [{"prompt": prompt} for prompt in _PROMPTS])
    stale_name = map_cache_file_name("map", _render_in_place, loaded, "stale", {})
    stale = loaded.map(_render_in_place, cache_file_name=os.path.join(datasets_cache_dir(), stale_name))
    assert isinstance(stale["prompt"][0], list)  # what datasets alone writes: the characters
    _calls.clear()
    rendered = coordinated_map(loaded, _render_in_place, desc="stale", num_proc=1)
    assert _calls
    assert rendered["prompt"][:] == [_joined(prompt) for prompt in _PROMPTS]


def test_an_edit_to_the_typing_re_keys_its_maps():
    """The re-key hashes the typing module's source, so a cache written before an edit to it is not served after."""
    getsource = inspect.getsource

    def edited_source(obj):
        return getsource(obj) + ("\nedited = 1" if obj is map_column_types else "")

    before = map_cache_key._JSON_COLUMN_TYPING_ID
    try:
        with mock.patch.object(inspect, "getsource", edited_source):
            edited = importlib.reload(map_cache_key)._JSON_COLUMN_TYPING_ID
    finally:
        importlib.reload(map_cache_key)
    assert edited != before
    assert before == map_cache_key._JSON_COLUMN_TYPING_ID


def _uniform_rows() -> Dataset:
    prompts = [prompt[:2] for prompt in _PROMPTS] * 2
    return Dataset.from_dict(
        {"prompt": prompts, "label": [0, 1, 1, 0], "count": [1, 2, 3, 12]}, features=_UNIFORM_FEATURES
    )


def test_a_dataset_without_a_json_column_maps_as_datasets_maps_it(monkeypatch):
    rows = _uniform_rows()
    cache_name = map_cache_file_name("map", _render_in_place, rows, "plain", {})
    monkeypatch.setattr(map_cache_key, "_JSON_COLUMN_TYPING_ID", "another")
    with mock.patch.object(Dataset, "map", autospec=True, side_effect=Dataset.map) as spied:
        mapped = coordinated_map(rows, _render_in_place, desc="plain", num_proc=1)
    assert spied.call_args.args[1] is _render_in_place
    written = mapped.cache_files[0]["filename"]
    assert os.path.basename(written) == cache_name
    assert Dataset.from_file(written).column_names == rows.map(_render_in_place).column_names


def test_a_json_column_in_a_later_split_is_typed(tmp_path):
    splits = DatasetDict(
        train=Dataset.from_dict({"prompt": [_PROMPTS[0]] * 2}),
        test=_load_jsonl(tmp_path, [{"prompt": prompt} for prompt in _PROMPTS]),
    )
    mapped = coordinated_map(splits, _render_fresh, desc="later split", num_proc=1)
    assert mapped["test"].features["prompt"] == Value("string")
    assert mapped["test"]["prompt"][:] == [_joined(prompt) for prompt in _PROMPTS]


def test_a_typed_split_lacking_a_removed_column_maps_with_the_columns_it_holds(tmp_path):
    train = _load_jsonl(tmp_path, [{"extra": 1, "prompt": prompt} for prompt in _PROMPTS])
    test = _load_jsonl(tmp_path, [{"prompt": prompt} for prompt in _PROMPTS])
    splits = DatasetDict(train=train, test=test)
    mapped = coordinated_map(splits, _render_fresh, desc="split columns", num_proc=1, remove_columns=["extra"])
    for split in mapped.values():
        assert split.column_names == ["prompt"]
        assert split["prompt"][:] == [_joined(prompt) for prompt in _PROMPTS]


def test_a_split_without_a_json_column_maps_its_function_as_given(tmp_path):
    splits = DatasetDict(
        train=_load_jsonl(tmp_path, [{"prompt": prompt} for prompt in _PROMPTS]),
        test=_load_jsonl(tmp_path, [{"prompt": _PROMPTS[0]}] * 2),
    )
    with mock.patch.object(DatasetDict, "map", autospec=True, side_effect=DatasetDict.map) as spied:
        mapped = coordinated_map(splits, _render_in_place, desc="one split typed", num_proc=1)
    mapped_fns = {name: call.args[1] for call in spied.call_args_list for name in call.args[0]}
    assert mapped_fns["test"] is _render_in_place
    assert mapped_fns["train"] is not _render_in_place
    reference = splits["test"].map(_render_in_place)
    assert mapped["test"].features == reference.features
    assert mapped["test"].to_list() == reference.to_list()
    assert mapped["train"]["prompt"][:] == [_joined(prompt) for prompt in _PROMPTS]


def _count_messages(row):
    return {"n": len(row["prompt"]), "label": row["label"]}


def _first_content(prompt):
    return {"first": prompt[0]["content"]}


def _str_of_count(row):
    return {"count": str(row["count"])}


def _bool_of_count(row):
    return {"count": row["count"] > 1}


@pytest.mark.parametrize("num_proc", [1, 2])
@pytest.mark.parametrize("container", [Dataset, DatasetDict])
@pytest.mark.parametrize(
    ("fn", "map_kwargs"),
    [
        (_render_in_place, {}),
        (_render_batch_in_place, {"batched": True}),
        (_count_messages, {"remove_columns": ["prompt"]}),
        (_first_content, {"input_columns": ["prompt"]}),
        (_str_of_count, {}),
        (_bool_of_count, {}),
    ],
    ids=["in-place", "batched", "removed", "input-columns", "str-over-int", "bool-over-int"],
)
def test_columns_with_no_json_leaf_are_written_as_datasets_writes_them(num_proc, container, fn, map_kwargs):
    """``datasets`` keeps an input column's type where the cast succeeds, ``"12"`` over int64 read back as 12."""
    rows = _uniform_rows() if container is Dataset else _splits(_uniform_rows())
    reference = rows.map(fn, **map_kwargs)
    mapped = coordinated_map(rows, fn, desc="uniform", num_proc=num_proc, **map_kwargs)
    for split, reference_split in zip(_each_split(mapped), _each_split(reference), strict=True):
        assert split.features == reference_split.features
        assert split.column_names == reference_split.column_names
        assert split.to_list() == reference_split.to_list()


@pytest.mark.parametrize("features", [Features({"prompt": Value("string")}), None], ids=["given", "none"])
def test_features_given_type_the_columns_and_none_types_as_returned(tmp_path, features):
    loaded = _load_jsonl(tmp_path, [{"prompt": prompt} for prompt in _PROMPTS])
    mapped = coordinated_map(loaded, _render_fresh, desc="features", num_proc=1, features=features)
    assert mapped.features == Features({"prompt": Value("string")})
    assert mapped["prompt"][:] == [_joined(prompt) for prompt in _PROMPTS]


_PINNED = Features(
    {
        "index": Value("int64"),
        "answer": Json(),
        "messages": List({"role": Value("string"), "content": Json()}),
        "items": List(Json()),
    }
)
# Strs of JSON text at each ``Json`` leaf, beside a str that is none and values that are no str.
_PINNED_ROW = {
    "answer": "42",
    "messages": [
        {"role": "system", "content": '{"task": "math"}'},
        {"role": "user", "content": "null"},
        {"role": "user", "content": "plain"},
        {"role": "user", "content": [{"type": "text", "text": "q"}]},
    ],
    "items": ["[3, 1, 2]", {"a": 1}, 7],
}


def _pinned_row(row):
    _calls.append(row["index"])
    return _PINNED_ROW


def _pinned_batch(batch):
    return {name: [value] * len(batch["index"]) for name, value in _PINNED_ROW.items()}


async def _pinned_row_async(row):
    return _PINNED_ROW


@pytest.mark.parametrize("num_proc", [1, 2])
@pytest.mark.parametrize(
    ("fn", "map_kwargs"),
    [(_pinned_row, {}), (_pinned_batch, {"batched": True}), (_pinned_row_async, {})],
    ids=["rows", "batched", "async"],
)
def test_a_string_of_json_text_under_pinned_features_reads_back_the_string(num_proc, fn, map_kwargs):
    """``datasets`` stores a str of JSON text at a ``Json`` leaf as the JSON it already is, under ``features=`` too."""
    loaded = Dataset.from_dict({"index": list(range(4))})

    mapped = coordinated_map(loaded, fn, desc="pinned", num_proc=num_proc, features=_PINNED, **map_kwargs)

    assert mapped.features == _PINNED
    assert mapped.remove_columns("index").to_list() == [_PINNED_ROW] * len(loaded)


_STORED = Features(
    {"index": Value("int64"), "answer": Json(), "messages": List({"role": Value("string"), "content": Json()})}
)
_STORED_ROW = {"answer": "42", "messages": [{"role": "user", "content": "null"}, {"role": "user", "content": "plain"}]}


def _stored_json_text() -> Dataset:
    """Rows whose ``Json`` leaves store strs of JSON text, quoted as a cast from a string column keeps them."""
    quoted = {
        "answer": json.dumps(_STORED_ROW["answer"]),
        "messages": [message | {"content": json.dumps(message["content"])} for message in _STORED_ROW["messages"]],
    }
    text = Features(
        {
            "index": Value("int64"),
            "answer": Value("string"),
            "messages": List({"role": Value("string"), "content": Value("string")}),
        }
    )
    return Dataset.from_list([{"index": i} | quoted for i in range(4)], features=text).cast(_STORED)


def _count_read_messages(row):
    return {"count": len(row["messages"]) + len(row["answer"])}


def _count_read_messages_in_batch(batch):
    return {
        "count": [
            len(messages) + len(answer) for messages, answer in zip(batch["messages"], batch["answer"], strict=False)
        ]
    }


def _append_in_place(row):
    row["messages"].append({"role": "user", "content": "true"})
    return {"count": len(row["messages"])}


@pytest.mark.parametrize("num_proc", [1, 2])
@pytest.mark.parametrize("pinned", [False, True], ids=["input-features", "features-given"])
@pytest.mark.parametrize(
    ("fn", "map_kwargs"),
    [(_count_read_messages, {}), (_count_read_messages_in_batch, {"batched": True})],
    ids=["rows", "batched"],
)
def test_a_column_the_function_only_reads_keeps_its_strings_of_json_text(num_proc, pinned, fn, map_kwargs):
    """``datasets`` writes a column the function read and did not return from the value it read, so a stored str of
    JSON text would come back as the value it parses to."""
    loaded = _stored_json_text()
    assert loaded.remove_columns("index").to_list() == [_STORED_ROW] * len(loaded)
    if pinned:
        map_kwargs = map_kwargs | {"features": Features({**_STORED, "count": Value("int64")})}

    mapped = coordinated_map(loaded, fn, desc="read only", num_proc=num_proc, **map_kwargs)

    assert mapped.remove_columns(["index", "count"]).to_list() == [_STORED_ROW] * len(loaded)
    assert mapped["count"][:] == [4] * len(loaded)


def test_a_column_changed_in_place_and_not_returned_is_written_as_changed():
    loaded = _stored_json_text()

    mapped = coordinated_map(loaded, _append_in_place, desc="in place", num_proc=1)

    assert mapped["messages"][:] == [[*_STORED_ROW["messages"], {"role": "user", "content": "true"}]] * len(loaded)


def test_a_pinned_cache_written_before_the_escaping_is_not_served():
    loaded = Dataset.from_dict({"index": list(range(4))})
    stale_name = map_cache_file_name("map", _pinned_row, loaded, "stale pinned", {"features": _PINNED})
    stale = loaded.map(_pinned_row, features=_PINNED, cache_file_name=os.path.join(datasets_cache_dir(), stale_name))
    assert stale["answer"][0] == 42  # what datasets alone writes: the value the str parses to
    _calls.clear()

    mapped = coordinated_map(loaded, _pinned_row, desc="stale pinned", num_proc=1, features=_PINNED)

    assert _calls
    assert mapped["answer"][:] == ["42"] * len(loaded)


def test_a_value_off_its_pinned_feature_is_left_for_the_writer():
    """No escape walks a value whose containers are not the feature's: the writer raises on it as ``datasets`` does."""
    loaded = Dataset.from_dict({"index": [0]})

    with pytest.raises(Exception, match="messages|struct|dict|list|str"):
        coordinated_map(
            loaded, lambda row: _PINNED_ROW | {"messages": "42"}, desc="off shape", num_proc=1, features=_PINNED
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
