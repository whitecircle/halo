#!/usr/bin/env python
"""Online GRPO's map adds the ``conversation`` column its judges read, which ``datasets`` would type from each worker's
first rows: prompt messages that differ in keys, or a key null in all of a worker's first rows, gave workers types that
do not concatenate, or a type a later writer batch does not cast to. Pinned, every row keeps its messages as they
loaded, at any worker count."""

import json
from functools import partial

import pytest
from accelerate import PartialState
from datasets import Dataset, DatasetDict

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
    """A fresh map cache per test: a hit would hide a map that raises."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))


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


def _process(tmp_path, monkeypatch, tokenizer, rows: list[dict], num_proc: int) -> DatasetDict:
    """``rows`` through the load and the map ``main()`` runs, at ``num_proc`` workers."""
    path = tmp_path / "rows.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    args = OnlineGRPOScriptArguments(dataset=str(path), prompt_field="prompt")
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
    return online_script.process_dataset(args, tokenizer, ds)


@pytest.mark.parametrize("num_proc", [1, 2], ids=["one-worker", "two-workers"])
@pytest.mark.parametrize("shape", list(_ROWS))
def test_every_row_keeps_its_messages_at_any_worker_count(tmp_path, monkeypatch, tokenizer, shape, num_proc):
    rows = _ROWS[shape]

    mapped = _process(tmp_path, monkeypatch, tokenizer, rows, num_proc)

    train = mapped["train"]
    assert train.features == online_script.rlvr_map_features()
    assert len(train) == len(rows)
    assert train["conversation"][:] == [row["prompt"] for row in rows]
    assert train["answer"][:] == [row["answer"] for row in rows]
    assert all(prompt.endswith("<|im_start|>assistant\n") for prompt in train["prompt"][:])
    assert mapped["test"].features == online_script.rlvr_map_features()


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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
