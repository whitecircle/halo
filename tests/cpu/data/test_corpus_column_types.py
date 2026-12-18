#!/usr/bin/env python
"""A ``dataset:`` list whose entries type a shared column apart, such as one file whose messages differ in keys
(``List(Json)``) beside one whose do not, agrees on one type before the concatenation. The column stays, each row
reading back as it loaded, where the schema intersection dropped it or the declared-column pin refused it; where no
type holds every entry's values, the pin refuses and names the entries. A corpus whose entries agree is not rewritten."""

import json
import logging
import shutil

import datasets
import pytest
from accelerate import PartialState
from datasets import Dataset, DatasetDict, Features, Json, List, Value

PartialState()

from halo.data.pipeline.preferences import prepare_preference_datasets
from halo.data.sources import corpus
from halo.data.sources.loading import load_datasets
from tests.common.models import QWEN3_0_6B
from tests.common.tokenizers import load_cached_tokenizer

_CORPUS_LOGGER = "halo.data.sources.corpus"
_USER = {"role": "user", "content": "What is 2 + 2?"}
_FOLLOW_UP = {"role": "user", "content": "Check it again."}
_PAYLOAD_MESSAGE = {"role": Value("string"), "content": Value("string"), "payload": Json()}


@pytest.fixture(autouse=True)
def _isolated_datasets_cache(tmp_path, monkeypatch):
    """A fresh map cache per test: a hit would hide a map that raises. ``datasets`` read its own cache root at import,
    so the JSON loader's files follow only the attribute."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))
    monkeypatch.setattr(datasets.config, "HF_DATASETS_CACHE", tmp_path / "hf_datasets")


def _draft(thinking: str | None = None, content: str = "5") -> dict:
    return {"role": "assistant", "content": content} | ({"thinking": thinking} if thinking is not None else {})


def _history(thinking: str | None = None) -> list[dict]:
    return [_USER, _draft(thinking), _FOLLOW_UP]


def _write(tmp_path, rows: list[dict]) -> str:
    path = tmp_path / f"entry-{len(list(tmp_path.glob('entry-*')))}.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return str(path)


def _preference(keyed: bool) -> dict:
    thinking = "t" if keyed else None
    return {"prompt": _history(thinking), "chosen": [_draft(thinking, "4")], "rejected": [_draft(None, "5")]}


def _offline_grpo(keyed: bool) -> dict:
    return {
        "prompt": _history(),
        "completions": [[_draft("t" if keyed else None, "4")], [_draft(None, "5")]],
        "rewards": [1.0, 0.0],
    }


def _sft(keyed: bool) -> dict:
    return {"conversation": [*_history("t" if keyed else None), _draft(None, "4")]}


def _tools(keyed: bool) -> dict:
    tool = {"name": "add", "description": "Adds."} | ({"strict": True} if keyed else {})
    return {"conversation": [_USER, _draft(None, "4")], "tools": [tool]}


# Each method's row, given whether it carries the extra key, the load kwargs its script passes, and the columns the
# two entries type apart: the second entry's rows differ in keys, which loads those columns as ``Json``.
_METHODS = {
    "preference": (_preference, {}, ("prompt", "chosen")),
    "offline-grpo": (
        _offline_grpo,
        {"conversation_field": "prompt", "conversation_knob": "prompt_field"},
        ("completions",),
    ),
    "sft": (_sft, {"conversation_field": "conversation"}, ("conversation",)),
    "tools": (
        _tools,
        {"conversation_field": "conversation", "template_columns": {"tools_field": "tools"}},
        ("tools",),
    ),
}


def _load(paths: list[str], **kwargs) -> DatasetDict:
    return load_datasets(paths, None, None, **kwargs)


@pytest.mark.parametrize("method", list(_METHODS))
def test_a_column_typed_apart_is_kept_with_every_row_as_it_loaded(tmp_path, caplog, method):
    """The corpus takes the types one file holding both entries' rows loads with."""
    build, load_kwargs, typed_apart = _METHODS[method]
    uniform = [build(False) for _ in range(3)]
    mixed = [build(i % 2 == 1) for i in range(4)]
    paths = [_write(tmp_path, uniform), _write(tmp_path, mixed)]
    entries = [Dataset.from_json(path) for path in paths]
    assert all(entries[0].features[column] != entries[1].features[column] for column in typed_apart)

    with caplog.at_level(logging.WARNING, logger=_CORPUS_LOGGER):
        ds = _load(paths, **load_kwargs)

    assert ds["train"].features == Dataset.from_json(_write(tmp_path, uniform + mixed)).features
    assert ds["train"].to_list() == uniform + mixed
    assert not [message for message in caplog.messages if "mismatch" in message or "dropped" in message]


def test_entries_whose_messages_differ_in_keys_each_keep_their_own(tmp_path):
    """Each entry's file is uniform, the two key sets differ: a row of the first reads no ``thinking`` key, where the
    union of the keys would read it as null, which a template testing ``is defined`` renders apart."""
    plain = [{"conversation": _history()}] * 2
    thinking = [{"conversation": [_USER | {"thinking": None}, _draft("t"), _FOLLOW_UP | {"thinking": None}]}] * 2
    paths = [_write(tmp_path, plain), _write(tmp_path, thinking)]
    assert all(isinstance(Dataset.from_json(path).features["conversation"].feature, dict) for path in paths)

    ds = _load(paths, conversation_field="conversation")

    assert ds["train"].features["conversation"] == List(Json())
    assert ds["train"]["conversation"][:] == [row["conversation"] for row in plain + thinking]


def test_a_key_one_entry_holds_only_as_null_takes_the_others_type(tmp_path):
    """Arrow types a key null in every row ``null``; the struct holding it takes the other entry's string, a key null
    in both stays null, and the rows read back their nulls."""
    unnamed = {"thinking": None, "name": None}
    nulls = [{"conversation": [_USER | unnamed, _draft() | unnamed]}] * 2
    texts = [{"conversation": [_USER | unnamed, _draft("t") | {"name": None}]}] * 2
    paths = [_write(tmp_path, nulls), _write(tmp_path, texts)]
    entries = [Dataset.from_json(path) for path in paths]
    assert entries[0].features["conversation"].feature["thinking"] == Value("null")

    ds = _load(paths, conversation_field="conversation")

    assert ds["train"].features["conversation"] == entries[1].features["conversation"]
    assert ds["train"]["conversation"][:] == [row["conversation"] for row in nulls + texts]


def test_a_list_of_one_whose_splits_type_a_column_apart(tmp_path):
    """One entry's train and test meet in one intersection, so their types agree as two entries' do."""
    train = Dataset.from_list([{"prompt": _history()}] * 2)
    test_rows = [{"prompt": _history()}, {"prompt": _history("t")}]
    test = Dataset.from_list(test_rows, features=Features({"prompt": List(Json())}))
    path = str(tmp_path / "saved")
    DatasetDict(train=train, test=test).save_to_disk(path)

    ds = _load([path], conversation_field="prompt", conversation_knob="prompt_field")

    assert ds["train"]["prompt"][:] == [_history()] * 2
    assert ds["test"]["prompt"][:] == [row["prompt"] for row in test_rows]


def _tool_call_turns(arguments) -> list[dict]:
    """Every message carries ``tool_calls``, so the messages share one key set and load as a struct."""
    call = {"type": "function", "function": {"name": "add", "arguments": arguments}}
    return [_USER | {"tool_calls": None}, {"role": "assistant", "content": "", "tool_calls": [call]}]


def test_tool_call_arguments_as_json_text_beside_arguments_as_dicts(tmp_path):
    """Arguments as JSON text load as a string field and arguments whose keys differ as a ``Json`` one, deep in the
    message struct: the field becomes ``Json``, and a string of JSON text still reads back as the string."""
    texts = [{"conversation": _tool_call_turns('{"a": 2, "b": 2}')}] * 2
    dicts = [{"conversation": _tool_call_turns({"a": 2, "b": 2})}, {"conversation": _tool_call_turns({"x": "2+2"})}]
    paths = [_write(tmp_path, texts), _write(tmp_path, dicts)]
    entries = [Dataset.from_json(path) for path in paths]
    assert entries[1].features["conversation"].feature["tool_calls"].feature["function"]["arguments"] == Json()

    ds = _load(paths, conversation_field="conversation")

    assert ds["train"].features["conversation"] == entries[1].features["conversation"]
    assert ds["train"]["conversation"][:] == [row["conversation"] for row in texts + dicts]


def test_a_declared_column_some_entries_lack_takes_the_type_of_those_holding_it(tmp_path):
    """The rows of the entry without the column render with no tools, as a mixed corpus does."""
    plain, keyed, bare = _tools(False), _tools(True), {"conversation": [_USER, _draft(None, "4")]}
    paths = [_write(tmp_path, [plain] * 2), _write(tmp_path, [plain, keyed]), _write(tmp_path, [bare])]

    ds = _load(paths, conversation_field="conversation", template_columns={"tools_field": "tools"})

    assert ds["train"].features["tools"] == List(Json())
    assert ds["train"]["tools"][:] == [plain["tools"], plain["tools"], plain["tools"], keyed["tools"], None]


def test_an_entry_holding_a_declared_column_only_as_nulls_beside_two_types(tmp_path):
    """Its split is rewritten with the others, a None in every row."""
    plain, keyed, untooled = _tools(False), _tools(True), {"conversation": [_USER, _draft(None, "4")], "tools": None}
    paths = [_write(tmp_path, [plain] * 2), _write(tmp_path, [plain, keyed]), _write(tmp_path, [untooled] * 2)]

    ds = _load(paths, conversation_field="conversation", template_columns={"tools_field": "tools"})

    assert ds["train"].features["tools"] == List(Json())
    assert ds["train"]["tools"][:] == [plain["tools"]] * 3 + [keyed["tools"], None, None]


def test_integer_and_boolean_message_fields_join_json(tmp_path):
    """JSON text gives integers and booleans back as they were, so a struct holding them joins a ``Json`` entry."""
    weighted = [{"conversation": [_USER | {"weight": 0, "train": False}, _draft() | {"weight": 1, "train": True}]}] * 2
    mixed = [{"conversation": _history()}, {"conversation": _history("t")}]
    paths = [_write(tmp_path, weighted), _write(tmp_path, mixed)]

    ds = _load(paths, conversation_field="conversation")

    assert ds["train"].features["conversation"] == List(Json())
    assert ds["train"]["conversation"][:2] == [row["conversation"] for row in weighted]


def test_one_entry_takes_each_corpus_type_through_one_cache(tmp_path):
    """Beside an entry typing ``thinking`` as text the null field becomes text, beside one typing the messages as
    ``Json`` the messages do: each rewrite of the same split gets its own cache file."""
    nulls = _write(tmp_path, [{"conversation": [_USER | {"thinking": None}, _draft() | {"thinking": None}]}] * 2)
    texts = _write(tmp_path, [{"conversation": [_USER | {"thinking": "t"}, _draft("t")]}] * 2)
    mixed = _write(tmp_path, [{"conversation": _history()}, {"conversation": _history("t")}])

    with_texts = _load([nulls, texts], conversation_field="conversation")
    with_mixed = _load([nulls, mixed], conversation_field="conversation")

    assert with_texts["train"].features["conversation"] == Dataset.from_json(texts).features["conversation"]
    assert with_mixed["train"].features["conversation"] == List(Json())


def test_an_entry_saved_again_in_place_is_rewritten_from_its_new_rows(tmp_path):
    """The same path and row count, other rows: the rewrite keys on the split's fingerprint, not its file paths."""
    saved, staged = tmp_path / "saved", tmp_path / "staged"
    mixed = _write(tmp_path, [_preference(False), _preference(True)])
    rows = [_preference(False) for _ in range(2)]
    DatasetDict(train=Dataset.from_list(rows)).save_to_disk(str(saved))
    _load([str(saved), mixed])
    rows[0]["chosen"] = [_draft(None, "four")]
    DatasetDict(train=Dataset.from_list(rows)).save_to_disk(str(staged))
    shutil.rmtree(saved)
    staged.rename(saved)

    ds = _load([str(saved), mixed])

    assert ds["train"]["chosen"][:2] == [row["chosen"] for row in rows]


def _save(tmp_path, name: str, split: Dataset) -> str:
    path = str(tmp_path / name)
    DatasetDict(train=split).save_to_disk(path)
    return path


def _thinking_texts() -> Dataset:
    return Dataset.from_list(
        [{"conversation": [_draft("t") | {"payload": "{}"}]}],
        features=Features({"conversation": List(_PAYLOAD_MESSAGE | {"thinking": Value("string")})}),
    )


@pytest.mark.parametrize("other", ["field-typed-apart", "keys-differ"])
def test_a_json_field_an_entry_holds_keeps_its_stored_text(tmp_path, other):
    """JSON text given to ``Json`` is stored as it is, and ``datasets`` reads a float from it off in its last digit:
    the rewrite keeps that text, where text written again from the value read reads back another (``1e-12`` as
    ``0.0``, ``5e-6`` a digit off). The field is rewritten inside its struct beside a field the other entry types as
    text, and inside a message that becomes ``Json`` beside an entry whose messages differ in keys."""
    held = Dataset.from_list(
        [{"conversation": [_USER | {"payload": '{"tiny":1e-12,"lr":5e-6}', "thinking": None}]}],
        features=Features({"conversation": List(_PAYLOAD_MESSAGE | {"thinking": Value("null")})}),
    )
    assert held[0]["conversation"][0]["payload"]["tiny"] == 1e-12
    if other == "field-typed-apart":
        other_path = _save(tmp_path, "texts", _thinking_texts())
    else:
        other_path = _write(tmp_path, [{"conversation": _history()}, {"conversation": _history("t")}])

    ds = _load([_save(tmp_path, "held", held), other_path], conversation_field="conversation")

    assert ds["train"][0]["conversation"] == held[0]["conversation"]


def test_json_text_datasets_cannot_read_raises_in_the_rewrite(tmp_path):
    """``Json``'s cast reads only the first five texts of a column, so storage can hold text ``datasets`` cannot read.
    The rewrite raises on it, as reading the row does, where its writer would store every text of the batch as a str.
    No conversation column: its empty-row filter reads every column first."""
    call = {"name": Value("string"), "payload": Json()}
    texts = ['{"a": 1}'] * 5 + ["hello"]
    held = Dataset.from_list(
        [{"prompt": "hi", "calls": [{"name": "f", "payload": text, "note": None}]} for text in texts]
    ).cast_column("calls", List(call | {"note": Value("null")}))
    other = Dataset.from_list([{"prompt": "hi", "calls": [{"name": "f", "payload": "{}", "note": "n"}]}]).cast_column(
        "calls", List(call | {"note": Value("string")})
    )
    paths = [_save(tmp_path, "held", held.select([5, 0, 1, 2, 3, 4])), _save(tmp_path, "other", other)]

    with pytest.raises(ValueError, match="stores text that is not JSON \\('hello'\\)"):
        _load(paths)


@pytest.mark.parametrize(("dtype", "value"), [("binary", b"\x00"), ("float64", 0.3)], ids=["bytes", "float"])
def test_no_type_holding_every_entrys_values_is_refused_naming_the_entries(tmp_path, dtype, value):
    """Bytes and floats do not read back as themselves from JSON text, so a struct holding them takes no ``Json``
    join with an entry that loads the column as ``Json``: the declared column is refused, not dropped or rounded."""
    held = str(tmp_path / "held")
    features = Features({"prompt": List({"role": Value("string"), "content": Value("string"), "extra": Value(dtype)})})
    rows = [{"prompt": [_USER | {"extra": value}]}]
    DatasetDict(
        train=Dataset.from_list(rows, features=features), test=Dataset.from_list(rows, features=features)
    ).save_to_disk(held)
    mixed = _write(tmp_path, [{"prompt": _history()}, {"prompt": _history("t")}])

    with pytest.raises(ValueError, match="prompt_field='prompt' is a type mismatch") as excinfo:
        _load([held, mixed], conversation_field="prompt", conversation_knob="prompt_field")

    assert f"{held} (train)" in str(excinfo.value) and f"{mixed} (train)" in str(excinfo.value)


def test_entries_that_agree_are_not_rewritten(tmp_path, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a corpus whose entries agree was rewritten")

    monkeypatch.setattr(corpus, "retype_columns", refuse)
    paths = [_write(tmp_path, [_preference(False)] * 2), _write(tmp_path, [_preference(False)] * 3)]

    _load(paths)


def test_a_declared_column_one_entry_holds_only_as_nulls_is_filled_not_rewritten(tmp_path, monkeypatch):
    """The pin adds the null column at the other entry's type, which rewrites none of the entry's rows."""

    def refuse(*args, **kwargs):
        raise AssertionError("an entry holding the column only as nulls was rewritten")

    monkeypatch.setattr(corpus, "retype_columns", refuse)
    plain, untooled = _tools(False), {"conversation": [_USER, _draft(None, "4")], "tools": None}
    paths = [_write(tmp_path, [plain] * 2), _write(tmp_path, [untooled] * 2)]

    ds = _load(paths, conversation_field="conversation", template_columns={"tools_field": "tools"})

    assert ds["train"]["tools"][:] == [plain["tools"]] * 2 + [None] * 2


def test_a_rewritten_entry_loads_from_its_cache_on_the_next_run(tmp_path, monkeypatch):
    written = []
    retype_columns = corpus.retype_columns

    def record(*args, **kwargs):
        split = retype_columns(*args, **kwargs)
        written.append([cache_file["filename"] for cache_file in split.cache_files])
        return split

    monkeypatch.setattr(corpus, "retype_columns", record)
    paths = [_write(tmp_path, [_sft(False)] * 2), _write(tmp_path, [_sft(False), _sft(True)])]

    first = _load(paths, conversation_field="conversation")
    second = _load(paths, conversation_field="conversation")

    assert len(written) == 2 and written[0] and written[0] == written[1], written
    assert second["train"]._fingerprint == first["train"]._fingerprint


@pytest.mark.parametrize("num_proc", [1, 2], ids=["one-worker", "two-workers"])
def test_a_preference_corpus_typed_apart_renders_every_row(tmp_path, num_proc):
    """The report's corpus through the preference render: the dropped prompt left every row with nothing to render."""
    uniform = [_preference(False)] * 4
    mixed = [_preference(False), _preference(True)] * 2
    ds = _load([_write(tmp_path, uniform), _write(tmp_path, mixed)])
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)

    train, _ = prepare_preference_datasets(ds["train"], ds["test"], tokenizer, num_proc=num_proc)

    assert len(train) == len(uniform) + len(mixed)
    assert all("What is 2 + 2?" in prompt for prompt in train["prompt"])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
