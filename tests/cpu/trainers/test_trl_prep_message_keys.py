#!/usr/bin/env python
"""Reward, KTO and DPO pairs as their trainers hand them to TRL, whose maps write messages into a column that
``datasets`` would type from each worker's rows. Each trainer is built from Python, and the reward and KTO ones also
through their script's ``main()``, the model load and the training loop stubbed, at 1 and 2 workers: every pair keeps
its messages and token ids, KTO keeps TRL's order and DPO TRL's prompts, a rank with nothing to map rewrites its shard
in step with one that maps, and the pairs no preparation can hold are refused on every rank."""

import datetime
import json
import os
import re
import subprocess
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import datasets
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from accelerate import PartialState
from datasets import Dataset, Json, List, load_dataset
from transformers import Qwen3Config, Qwen3ForSequenceClassification
from trl import DPOConfig, DPOTrainer, KTOConfig, KTOTrainer, RewardConfig

PartialState()

from halo.data.pipeline import preferences
from halo.data.pipeline.map_cache_key import CACHE_KEY_ATTR
from halo.distributed import fsdp, mesh
from halo.distributed.parallelism_config import ParallelismConfig
from halo.trainers.preference.dpo import DistributedDPOTrainer
from halo.trainers.preference.kto import DistributedKTOTrainer
from halo.trainers.reward.bradley_terry import DistributedRewardTrainer
from tests.common.gloo import run_gloo_ranks
from tests.common.models import QWEN3_0_6B, TINY_QWEN3_CONFIG
from tests.common.parallelism import make_parallelism_config
from tests.common.repo import REPO_ROOT
from tests.common.script_main import run_script_to_trainer
from tests.common.tiny_models import TINY_DENSE_FAMILY, padded_vocab_size, tiny_family_model
from tests.common.tokenizers import load_cached_tokenizer

# Past the 1,000 rows a row map's writer types its columns from.
_ROWS_PAST_FIRST_WRITE = 1100
_LATE_ROW = 1050

_QUESTION = {"role": "user", "content": "What is 2 + 2?"}
_FOLLOW_UP = {"role": "user", "content": "Check it again."}
# Floats JSON text rounds to ten decimal places (1e-12 to 0.0) or reads back off in the last digit.
_ARGUMENTS = {"tiny": 1e-12, "lr": 5e-6, "t": 0.3}
_CALL = {"type": "function", "function": {"name": "set", "arguments": _ARGUMENTS}}
# Every message carries both keys, so a column of them loads as one struct.
_KEYED = {"thinking": None, "tool_calls": None}
_VIDEO_TURN = {"role": "user", "content": [{"type": "video", "video": "a.mp4"}, {"type": "text", "text": "Why?"}]}
_IMAGE_TURN = {
    "role": "user",
    "content": [{"type": "image", "image": "http://example.com/a.png"}, {"type": "text", "text": "Why?"}],
}
_WORKERS = pytest.mark.parametrize("num_proc", [None, 2], ids=["one-worker", "two-workers"])
# Pairs of the reply-type shapes, enough that two workers' order differs from one's.
_PAIRS = 8
_STRING, _LARGE_STRING = pa.string(), pa.large_string()
_MESSAGE = pa.struct([("role", _STRING), ("content", _STRING)])
_LARGE_MESSAGE = pa.struct([("role", _LARGE_STRING), ("content", _LARGE_STRING)])
_LARGE_THINKING_MESSAGE = pa.struct([("role", _LARGE_STRING), ("content", _LARGE_STRING), ("thinking", _LARGE_STRING)])
_GLOO_TIMEOUT = datetime.timedelta(seconds=20)
_ONE_FORMAT = "Store every shard of the corpus in one format"


def _use_datasets_cache(monkeypatch, path) -> None:
    """``datasets`` reads its own cache root at import, so the JSON loader's files follow only the attribute."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(path))
    monkeypatch.setattr(datasets.config, "HF_DATASETS_CACHE", path)


@pytest.fixture(autouse=True)
def _isolated_datasets_cache(tmp_path, monkeypatch):
    """A fresh map cache per test: a hit would hide a map that raises."""
    _use_datasets_cache(monkeypatch, tmp_path / "hf_datasets")


@pytest.fixture(scope="module")
def tokenizer():
    return load_cached_tokenizer(QWEN3_0_6B)


def _history(i: int, thinking: str | None, *, one_key_set: bool) -> list[dict]:
    """A user turn, an assistant draft and the user's follow-up. With ``one_key_set`` every message carries
    :data:`_KEYED` and the draft a tool call; otherwise only a draft with ``thinking`` carries that key."""
    draft = {"role": "assistant", "content": f"draft {i}"}
    if one_key_set:
        return [_QUESTION | _KEYED, draft | {"thinking": thinking, "tool_calls": [_CALL]}, _FOLLOW_UP | _KEYED]
    return [_QUESTION, draft | ({"thinking": thinking} if thinking else {}), _FOLLOW_UP]


def _histories(first_keyed: int | None, num_rows: int, *, one_key_set: bool = False) -> list[list[dict]]:
    """The draft thinks from row ``first_keyed`` on, never where it is None."""
    keyed = num_rows if first_keyed is None else first_keyed
    return [_history(i, "t" if i >= keyed else None, one_key_set=one_key_set) for i in range(num_rows)]


_SHAPES = {
    "keys-uniform": lambda: _histories(None, 4),
    "keys-differ-from-row-2": lambda: _histories(2, 4),
    "keys-differ-past-the-first-write": lambda: _histories(_LATE_ROW, _ROWS_PAST_FIRST_WRITE),
    # One key set, a struct on load, its floats exact; ``thinking`` null in every row a worker writes first.
    "floats-thinking-null-until-row-2": lambda: _histories(2, 4, one_key_set=True),
    "floats-thinking-null-past-the-first-write": lambda: _histories(
        _LATE_ROW, _ROWS_PAST_FIRST_WRITE, one_key_set=True
    ),
}

_CASES = [
    ("keys-uniform", None),
    ("keys-uniform", 2),
    ("keys-differ-from-row-2", None),
    ("keys-differ-from-row-2", 2),
    ("keys-differ-past-the-first-write", None),
    ("floats-thinking-null-until-row-2", 2),
    ("floats-thinking-null-past-the-first-write", None),
]
_CASE_IDS = [f"{shape}-{'one-worker' if num_proc is None else 'two-workers'}" for shape, num_proc in _CASES]
# The shapes TRL's own maps fail on, for the trainers built from Python.
_DIRECT_CASES = [("keys-differ-from-row-2", 2), ("keys-differ-past-the-first-write", None)]
_DIRECT_CASE_IDS = ["keys-differ-from-row-2-two-workers", "keys-differ-past-the-first-write-one-worker"]


def _reply(content, *, keyed: bool = False) -> dict:
    return {"role": "assistant", "content": content} | (_KEYED if keyed else {})


def _ids(tokenizer, messages: list[dict]) -> list[int]:
    """The ids TRL's tokenize maps write for a conversation."""
    return tokenizer.apply_chat_template(messages, tokenize=True, return_dict=True, tools=None)["input_ids"]


def _canonical(*values) -> str:
    return json.dumps(values, sort_keys=True)


def _rows_file(tmp_path, rows: list[dict]) -> str:
    path = tmp_path / "rows.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return str(path)


def _json_split(tmp_path, rows: list[dict]) -> Dataset:
    """The rows as ``datasets``' JSON loader reads them, unstamped and file-backed."""
    return load_dataset("json", data_files=_rows_file(tmp_path, rows), split="train")


def _parquet_file(tmp_path, columns: dict[str, pa.Array]) -> str:
    """Lists as a pyarrow or polars writer stores them, which the loader keeps as it reads them."""
    path = tmp_path / "pairs.parquet"
    pq.write_table(pa.table(columns), path)
    return str(path)


def _config(config_class, tmp_path, num_proc: int | None, **fields):
    return config_class(
        output_dir=str(tmp_path / "out"),
        use_cpu=True,
        bf16=False,
        report_to=[],
        dataset_num_proc=num_proc,
        per_device_train_batch_size=2,
        **fields,
    )


def _reward_model(tokenizer):
    torch.manual_seed(0)
    config = Qwen3Config(
        **(TINY_QWEN3_CONFIG | {"num_hidden_layers": 1, "vocab_size": padded_vocab_size(tokenizer)}),
        num_labels=1,
        pad_token_id=tokenizer.pad_token_id,
    )
    return Qwen3ForSequenceClassification(config)


def _reward_trainer(tmp_path, tokenizer, rows: list[dict], num_proc: int | None):
    patches = [
        ("reject_multimodal_model_without_seq_cls_head", {}),
        ("load_model_and_tokenizer", {"return_value": (_reward_model(tokenizer), tokenizer)}),
        ("apply_max_length", {"side_effect": lambda training_config, args, model, tok: tok}),
        ("configure_adapter_training", {"return_value": None}),
        ("log_model_info", {}),
    ]
    return run_script_to_trainer(
        tmp_path,
        "scripts/training/reward/reward_model.py",
        QWEN3_0_6B,
        _rows_file(tmp_path, rows),
        num_proc,
        patches,
        "",
    ).trainer


def _tiny_causal(tokenizer):
    torch.manual_seed(0)
    return tiny_family_model(TINY_DENSE_FAMILY, tokenizer, overrides={"num_hidden_layers": 1})


def _kto_run(tmp_path, tokenizer, dataset: str, num_proc: int | None, loads: list | None = None):
    """The KTO script's run on ``dataset``; each model load appends to ``loads``."""
    models = SimpleNamespace(
        model=_tiny_causal(tokenizer),
        ref_model=_tiny_causal(tokenizer),
        processing_class=tokenizer,
        tokenizer=tokenizer,
        peft_config=None,
    )
    calls = [] if loads is None else loads

    def load(*args, **kwargs):
        calls.append(args)
        return models

    patches = [("load_preference_models", {"side_effect": load})]
    yaml = "per_device_train_batch_size: 2\n"
    return run_script_to_trainer(
        tmp_path, "scripts/training/preference/kto.py", QWEN3_0_6B, dataset, num_proc, patches, yaml
    )


def _direct_trainer(trainer_class, tmp_path, tokenizer, split, num_proc: int | None, **kwargs):
    """``trainer_class`` built from Python on ``split``, as a user of the trainer would."""
    config_class = {
        DistributedRewardTrainer: RewardConfig,
        DistributedKTOTrainer: KTOConfig,
        DistributedDPOTrainer: DPOConfig,
    }[trainer_class]
    preference = trainer_class is not DistributedRewardTrainer
    return trainer_class(
        model=_tiny_causal(tokenizer) if preference else _reward_model(tokenizer),
        args=_config(config_class, tmp_path, num_proc),
        train_dataset=split,
        processing_class=tokenizer,
        parallelism_config=ParallelismConfig(),
        **({"ref_model": _tiny_causal(tokenizer)} if preference else {}),
        **kwargs,
    )


def _assert_trl_preparation(run, tokenizer) -> None:
    """The trainer's rows equal TRL's own ``KTOTrainer``'s preparation of the rows as they loaded, in order and with
    the KL ids."""
    trl = KTOTrainer(
        model=_tiny_causal(tokenizer),
        ref_model=_tiny_causal(tokenizer),
        args=run.parsed_config,
        train_dataset=run.loaded["train"],
        processing_class=tokenizer,
    )
    for column in ("prompt_ids", "completion_ids", "KL_completion_ids", "label"):
        assert run.trainer.train_dataset[column][:] == trl.train_dataset[column][:], column


def _assert_unpaired(train, tokenizer, prompts: list[list[dict]], *, keyed: bool) -> None:
    """Each pair keeps its prompt, ``4`` desirable and ``5`` not, and its ids are those of its conversation."""
    expected = [
        _canonical(prompt, [_reply(content, keyed=keyed)], label)
        for prompt in prompts
        for content, label in (("4", True), ("5", False))
    ]
    assert sorted(map(_canonical, train["prompt"][:], train["completion"][:], train["label"][:])) == sorted(expected)
    tokenized = zip(
        train["prompt"][:], train["completion"][:], train["prompt_ids"][:], train["completion_ids"][:], strict=True
    )
    assert all(prompt_ids + completion_ids == _ids(tokenizer, p + c) for p, c, prompt_ids, completion_ids in tokenized)


def _prompted_pairs(histories: list[list[dict]]) -> list[dict]:
    return [{"prompt": history, "chosen": [_reply("4")], "rejected": [_reply("5")]} for history in histories]


def _assert_reward_ids(train, tokenizer, rows: list[dict]) -> None:
    assert train["chosen_ids"][:] == [_ids(tokenizer, row["prompt"] + row["chosen"]) for row in rows]
    assert train["rejected_ids"][:] == [_ids(tokenizer, row["prompt"] + row["rejected"]) for row in rows]


@pytest.mark.parametrize(("shape", "num_proc"), _CASES, ids=_CASE_IDS)
def test_reward_tokenizes_every_pair_as_it_loaded(tmp_path, tokenizer, shape, num_proc):
    rows = _prompted_pairs(_SHAPES[shape]())

    train = _reward_trainer(tmp_path, tokenizer, rows, num_proc).train_dataset

    _assert_reward_ids(train, tokenizer, rows)


@pytest.mark.parametrize(("shape", "num_proc"), _DIRECT_CASES, ids=_DIRECT_CASE_IDS)
def test_reward_built_from_python_tokenizes_every_pair_as_it_loaded(tmp_path, tokenizer, shape, num_proc):
    rows = _prompted_pairs(_SHAPES[shape]())
    split = _json_split(tmp_path, rows)

    trainer = _direct_trainer(DistributedRewardTrainer, tmp_path, tokenizer, split, num_proc)

    _assert_reward_ids(trainer.train_dataset, tokenizer, rows)


def test_reward_keeps_the_type_of_a_reply_json_text_would_change(tmp_path, tokenizer):
    """Every prompt message carries ``thinking``, which the replies lack, and each reply holds a tool call with floats.
    JSON text would change those floats, so the reply column keeps its struct and TRL's map types the column it writes
    from each worker's rows, which agree here."""
    prompt = [_QUESTION | {"thinking": None}, _reply("draft") | {"thinking": "t"}, _FOLLOW_UP | {"thinking": None}]
    called = _reply("") | {"tool_calls": [_CALL]}
    rows = [{"prompt": prompt, "chosen": [called], "rejected": [called]} for _ in range(4)]

    train = _reward_trainer(tmp_path, tokenizer, rows, num_proc=2).train_dataset

    assert train["chosen_ids"][:] == [_ids(tokenizer, row["prompt"] + row["chosen"]) for row in rows]


def test_reward_hands_a_tokenized_split_back_as_it_is():
    """TRL tokenizes no split already holding ``chosen_ids`` and ``rejected_ids``, so a retype would only copy it,
    whatever its prompt messages hold."""
    row = {"prompt": [_QUESTION | {"thinking": "t"}], "chosen": [_reply("4")], "rejected": [_reply("5")]}
    split = Dataset.from_list([row | {"chosen_ids": [1, 2], "rejected_ids": [1, 3]}] * 4)

    assert preferences.retype_reward_replies(split, "eval") is split


def _pairs(histories: list[list[dict]], *, keyed: bool) -> list[dict]:
    return [
        {"chosen": history + [_reply("4", keyed=keyed)], "rejected": history + [_reply("5", keyed=keyed)]}
        for history in histories
    ]


@pytest.mark.parametrize(("shape", "num_proc"), _CASES, ids=_CASE_IDS)
def test_kto_unpairs_every_pair_as_it_loaded(tmp_path, tokenizer, shape, num_proc):
    histories = _SHAPES[shape]()
    keyed = shape.startswith("floats")

    run = _kto_run(tmp_path, tokenizer, _rows_file(tmp_path, _pairs(histories, keyed=keyed)), num_proc)

    _assert_unpaired(run.trainer.train_dataset, tokenizer, histories, keyed=keyed)


@pytest.mark.parametrize(("shape", "num_proc"), _DIRECT_CASES, ids=_DIRECT_CASE_IDS)
def test_kto_built_from_python_unpairs_every_pair_as_it_loaded(tmp_path, tokenizer, shape, num_proc):
    histories = _SHAPES[shape]()
    split = _json_split(tmp_path, _pairs(histories, keyed=False))

    trainer = _direct_trainer(DistributedKTOTrainer, tmp_path, tokenizer, split, num_proc)

    _assert_unpaired(trainer.train_dataset, tokenizer, histories, keyed=False)


@_WORKERS
def test_kto_keeps_the_prompt_each_pair_stores(tmp_path, tokenizer, num_proc):
    """The prompt column's messages differ in keys from row 2 on, and the replies hold no turn of it."""
    histories = _histories(2, 4)

    run = _kto_run(tmp_path, tokenizer, _rows_file(tmp_path, _prompted_pairs(histories)), num_proc)

    _assert_unpaired(run.trainer.train_dataset, tokenizer, histories, keyed=False)


@_WORKERS
def test_kto_pairs_of_one_key_set_reach_the_trainer_as_trl_unpairs_them(tmp_path, tokenizer, num_proc):
    """Past the first writer batch, so TRL's order, each batch's desirable rows before its undesirable ones within each
    worker's shard, is what the KL completions pair."""
    rows = _pairs(_histories(None, _ROWS_PAST_FIRST_WRITE), keyed=False)

    _assert_trl_preparation(_kto_run(tmp_path, tokenizer, _rows_file(tmp_path, rows), num_proc), tokenizer)


def test_kto_unpairs_each_selection_of_one_file_apart(tmp_path, tokenizer):
    """Two selections of one file hold the same file paths and row count, which an unstamped map would key alike."""
    rows = [{"prompt": f"q {i}", "chosen": f"good {i}", "rejected": f"bad {i}"} for i in range(8)]
    saved = str(tmp_path / "pairs")
    Dataset.from_list(rows).save_to_disk(saved)
    split = Dataset.load_from_disk(saved)
    halves = [split.select(range(4)), split.select(range(4, 8))]

    trainers = [_direct_trainer(DistributedKTOTrainer, tmp_path, tokenizer, half, None) for half in halves]

    for half, trainer in zip(halves, trainers, strict=True):
        assert sorted(trainer.train_dataset["prompt"][:]) == sorted(half["prompt"][:] * 2)
        assert getattr(half, CACHE_KEY_ATTR, None) is None


def _turns(role: str, text: str, **extra) -> list[list[dict]]:
    return [[{"role": role, "content": f"{text} {i}", **extra}] for i in range(_PAIRS)]


_REPLY_TYPE_SHAPES = {
    "large-lists-whose-keys-differ": lambda tmp_path: _parquet_file(
        tmp_path,
        {
            "prompt": pa.array(_turns("user", "q"), type=pa.large_list(_LARGE_MESSAGE)),
            "chosen": pa.array(_turns("assistant", "good"), type=pa.large_list(_LARGE_MESSAGE)),
            "rejected": pa.array(
                _turns("assistant", "bad", thinking="t"), type=pa.large_list(_LARGE_THINKING_MESSAGE)
            ),
        },
    ),
    "large-list-beside-list-of-one-struct": lambda tmp_path: _parquet_file(
        tmp_path,
        {
            "prompt": pa.array(_turns("user", "q"), type=pa.list_(_MESSAGE)),
            "chosen": pa.array(_turns("assistant", "good"), type=pa.large_list(_MESSAGE)),
            "rejected": pa.array(_turns("assistant", "bad"), type=pa.list_(_MESSAGE)),
        },
    ),
    "text-content-beside-chunks": lambda tmp_path: _rows_file(
        tmp_path,
        [
            {
                "prompt": [{"role": "user", "content": f"q {i}"}],
                "chosen": [_reply(f"good {i}")],
                "rejected": [_reply([{"type": "text", "text": f"bad {i}"}])],
            }
            for i in range(_PAIRS)
        ],
    ),
    "string-beside-large-string": lambda tmp_path: _parquet_file(
        tmp_path,
        {
            "prompt": pa.array([f"q {i}" for i in range(_PAIRS)], type=_STRING),
            "chosen": pa.array([f" good {i}" for i in range(_PAIRS)], type=_STRING),
            "rejected": pa.array([f" bad {i}" for i in range(_PAIRS)], type=_LARGE_STRING),
        },
    ),
}


@_WORKERS
@pytest.mark.parametrize("shape", list(_REPLY_TYPE_SHAPES))
def test_kto_unpairs_replies_of_two_types_as_trl_does(tmp_path, tokenizer, shape, num_proc):
    """No one type holds both replies, and JSON text, or ``large_string`` for text, holds each exactly."""
    run = _kto_run(tmp_path, tokenizer, _REPLY_TYPE_SHAPES[shape](tmp_path), num_proc)

    _assert_trl_preparation(run, tokenizer)


def test_kto_unpairs_again_at_another_worker_count(tmp_path, monkeypatch):
    """TRL's order is per worker, so a split unpaired at one worker is not served from the cache at two."""
    rows = [{"prompt": f"q {i}", "chosen": f"good {i}", "rejected": f"bad {i}"} for i in range(_ROWS_PAST_FIRST_WRITE)]
    saved = str(tmp_path / "pairs")
    Dataset.from_list(rows).save_to_disk(saved)

    one_worker = preferences.unpair_preference_split(Dataset.load_from_disk(saved), "train", None)["completion"][:]
    two_workers = preferences.unpair_preference_split(Dataset.load_from_disk(saved), "train", 2)["completion"][:]
    _use_datasets_cache(monkeypatch, tmp_path / "fresh")
    fresh = preferences.unpair_preference_split(Dataset.load_from_disk(saved), "train", 2)["completion"][:]

    assert two_workers != one_worker
    assert two_workers == fresh


_UNPAIRABLE = {
    # One side's replies carry a tool call with floats and the other side's none: one completion column of both
    # differs in keys, and JSON text would change the floats.
    "float-field-beside-none": (
        lambda i: {"prompt": [_QUESTION], "chosen": [_reply("") | {"tool_calls": [_CALL]}], "rejected": [_reply("5")]},
        r"no type holds both replies exactly: chosen is List\(\{.*'tool_calls'.* and rejected is List\(",
    ),
    "float-field-in-rejected": (
        lambda i: {"prompt": [_QUESTION], "chosen": [_reply("4")], "rejected": [_reply("") | {"tool_calls": [_CALL]}]},
        r"no type holds both replies exactly: chosen is List\(.* and rejected is List\(\{.*'tool_calls'",
    ),
    "text-beside-messages": (
        lambda i: {"prompt": f"q {i}", "chosen": f" good {i}", "rejected": [_reply(f"bad {i}")]},
        r"no type holds both replies exactly: chosen is Value\('string'\) and rejected is List\(",
    ),
}


@pytest.mark.parametrize("shape", list(_UNPAIRABLE))
def test_kto_refuses_replies_no_type_holds_exactly_before_the_model_loads(tmp_path, tokenizer, shape):
    row, refusal = _UNPAIRABLE[shape]
    loads = []

    with pytest.raises(ValueError, match=refusal):
        _kto_run(tmp_path, tokenizer, _rows_file(tmp_path, [row(i) for i in range(4)]), None, loads)

    assert loads == []


def test_kto_refuses_pairs_that_share_no_leading_message(tmp_path, tokenizer):
    """Only the rejected reply thinks, so the rejected user turn reads ``thinking`` as None, and TRL's
    ``extract_prompt``, which compares whole messages, finds no turn the replies share."""
    rows = [{"chosen": [_QUESTION, _reply("4")], "rejected": [_QUESTION, _reply("5") | {"thinking": "t"}]}] * 4
    saved = str(tmp_path / "pairs")
    Dataset.from_list(rows).save_to_disk(saved)

    with pytest.raises(ValueError, match="shares no leading message"):
        _kto_run(tmp_path, tokenizer, saved, num_proc=None)


@pytest.mark.parametrize("form", ["pairs", "unpaired"])
def test_kto_refuses_a_media_part_the_text_path_would_train_without_its_media(tmp_path, tokenizer, form):
    """TRL's text path renders the part as placeholder tokens with nothing behind them."""
    if form == "pairs":
        rows = [{"chosen": [_VIDEO_TURN, _reply("4")], "rejected": [_VIDEO_TURN, _reply("5")]}] * 2
    else:
        rows = [
            {"prompt": [_VIDEO_TURN], "completion": [_reply(text)], "label": text == "4"} for text in ("4", "5")
        ] * 2

    with pytest.raises(ValueError, match=r"carries \['video'\] content parts"):
        _kto_run(tmp_path, tokenizer, _rows_file(tmp_path, rows), num_proc=None)


def _image_in_row_1(column: str, form: str) -> list[dict]:
    """Four rows of ``form`` whose ``column`` holds an image part in row 1 alone."""
    rows = []
    for i in range(4):
        turns = {
            "prompt": [_QUESTION],
            "chosen": [_reply("4")],
            "rejected": [_reply("5")],
            "completion": [_reply("4")],
        }
        turns[column] = [_IMAGE_TURN, *turns[column]] if i == 1 else turns[column]
        if form == "unpaired":
            rows.append({"prompt": turns["prompt"], "completion": turns["completion"], "label": True})
        elif form == "pairs-with-prompt":
            rows.append({key: turns[key] for key in ("prompt", "chosen", "rejected")})
        else:
            rows.append({"chosen": turns["prompt"] + turns["chosen"], "rejected": turns["prompt"] + turns["rejected"]})
    return rows


@pytest.mark.parametrize(
    ("form", "column"),
    [
        ("pairs-without-prompt", "chosen"),
        ("pairs-without-prompt", "rejected"),
        ("pairs-with-prompt", "prompt"),
        ("pairs-with-prompt", "chosen"),
        ("unpaired", "completion"),
    ],
)
def test_kto_refuses_an_image_part_in_any_row_of_a_text_run(tmp_path, tokenizer, form, column):
    """TRL's vision probe reads the first row's columns alone, so the part in row 1 would train as text."""
    rows = _image_in_row_1(column, form)
    loads = []

    with pytest.raises(ValueError, match=rf"KTO column '{column}' carries an image content part"):
        _kto_run(tmp_path, tokenizer, _rows_file(tmp_path, rows), None, loads)

    assert loads == []


def _assert_extracted(train, tokenizer, histories: list[list[dict]]) -> None:
    """Each pair's prompt is its history as it loaded, and its ids are those of its conversation."""
    assert list(map(_canonical, train["prompt"][:])) == list(map(_canonical, histories))
    for side, reply in (("chosen_ids", "4"), ("rejected_ids", "5")):
        whole = [prompt + ids for prompt, ids in zip(train["prompt_ids"][:], train[side][:], strict=True)]
        assert whole == [_ids(tokenizer, history + [_reply(reply)]) for history in histories], side


@pytest.mark.parametrize(("shape", "num_proc"), _DIRECT_CASES, ids=_DIRECT_CASE_IDS)
def test_dpo_built_from_python_extracts_every_prompt_as_it_loaded(tmp_path, tokenizer, shape, num_proc):
    """Message pairs with no prompt column, whose messages differ in keys between rows."""
    histories = _SHAPES[shape]()
    split = _json_split(tmp_path, _pairs(histories, keyed=False))

    train = _direct_trainer(DistributedDPOTrainer, tmp_path, tokenizer, split, num_proc).train_dataset

    _assert_extracted(train, tokenizer, histories)


def test_dpo_built_from_python_extracts_the_prompts_of_pairs_stored_as_large_lists(tmp_path, tokenizer):
    """Lists as polars writes them; ``thinking`` is null in every row the first of two workers maps, so a prompt column
    typed from those rows would not concatenate with the second worker's."""
    histories = [
        [
            _QUESTION | {"thinking": None},
            _reply(f"draft {i}") | {"thinking": "t" if i >= 2 else None},
            _FOLLOW_UP | {"thinking": None},
        ]
        for i in range(4)
    ]
    columns = {
        side: pa.array(
            [history + [_reply(text) | {"thinking": None}] for history in histories],
            type=pa.large_list(_LARGE_THINKING_MESSAGE),
        )
        for side, text in (("chosen", "4"), ("rejected", "5"))
    }
    split = load_dataset("parquet", data_files=_parquet_file(tmp_path, columns), split="train")

    train = _direct_trainer(DistributedDPOTrainer, tmp_path, tokenizer, split, 2).train_dataset

    _assert_extracted(train, tokenizer, histories)


_USER, _AGAIN = {"role": "user", "content": "Q"}, {"role": "user", "content": "again"}
_GOOD, _BAD = _reply("good"), _reply("bad")
# Pairs TRL's extract_prompt splits where the text path's normalize_preference_row splits otherwise or refuses.
_TRL_EXTRACT_SHAPES = {
    "chosen-a-prefix-of-rejected": {"chosen": [_USER, _GOOD], "rejected": [_USER, _GOOD, _AGAIN, _BAD]},
    "identical-replies": {"chosen": [_USER, _GOOD], "rejected": [_USER, _GOOD]},
    "history-turn-thinking-differs": {
        "chosen": [_USER | {"thinking": None}, _GOOD | {"thinking": "x"}, _AGAIN | {"thinking": None}, _GOOD],
        "rejected": [_USER | {"thinking": None}, _GOOD | {"thinking": "y"}, _AGAIN | {"thinking": None}, _BAD],
    },
    "last-turns-not-assistant": {"chosen": [_USER, _GOOD, _AGAIN], "rejected": [_USER, _BAD, _AGAIN]},
}


def _dpo_columns(trainer) -> list:
    return [trainer.train_dataset[column][:] for column in ("prompt", "prompt_ids", "chosen_ids", "rejected_ids")]


@pytest.mark.parametrize("shape", list(_TRL_EXTRACT_SHAPES))
def test_dpo_extracts_the_prompts_trl_extracts(tmp_path, tokenizer, shape):
    split = Dataset.from_list([_TRL_EXTRACT_SHAPES[shape]] * 4)
    trl = DPOTrainer(
        model=_tiny_causal(tokenizer),
        ref_model=_tiny_causal(tokenizer),
        args=_config(DPOConfig, tmp_path / "trl", None),
        train_dataset=split,
        processing_class=tokenizer,
    )

    halo = _direct_trainer(DistributedDPOTrainer, tmp_path, tokenizer, split, None)

    assert _dpo_columns(halo) == _dpo_columns(trl)


def test_dpo_refuses_pairs_that_share_no_leading_message(tmp_path, tokenizer):
    """TRL's own preparation fails on the empty prompt, naming no pair."""
    split = Dataset.from_list([{"chosen": [_USER, _GOOD], "rejected": [_AGAIN, _BAD]}] * 4)

    with pytest.raises(ValueError, match="shares no leading message"):
        _direct_trainer(DistributedDPOTrainer, tmp_path, tokenizer, split, None)


def _gloo_rows(case: str, rank: int) -> list[dict]:
    """Rank 0's shard and rank 1's of a pre-sharded corpus whose shards hold two forms."""
    thinking_prompt = [{"prompt": [_QUESTION | {"thinking": "t"}], "chosen": [_GOOD], "rejected": [_BAD]}] * 4
    if case == "one-rank-retypes":
        return thinking_prompt if rank == 0 else [{"prompt": [_QUESTION], "chosen": [_GOOD], "rejected": [_BAD]}] * 4
    if case == "prompt-column-on-rank-0-only":
        return thinking_prompt if rank == 0 else [{"chosen": [_QUESTION, _GOOD], "rejected": [_QUESTION, _BAD]}] * 4
    if case == "pairs-on-rank-0-only":
        if rank == 0:
            return [{"prompt": "q", "chosen": "good", "rejected": "bad"}] * 4
        return [{"prompt": "q", "completion": "good", "label": True}] * 4
    if case == "text-beside-messages":
        if rank == 0:
            return [{"prompt": "q", "chosen": " good", "rejected": " bad"}] * 4
        return [{"prompt": [_QUESTION], "chosen": [_GOOD], "rejected": [_BAD]}] * 4
    if case == "text-beside-unprompted-text":
        if rank == 0:
            return [{"prompt": "q", "chosen": " good", "rejected": " bad"}] * 4
        return [{"chosen": "q good", "rejected": "q bad"}] * 4
    if case == "unpairable-on-rank-0-only":
        if rank == 0:
            return [_UNPAIRABLE["float-field-beside-none"][0](i) for i in range(4)]
        return [{"prompt": [_QUESTION], "chosen": [_GOOD], "rejected": [_BAD]}] * 4
    if rank == 0:
        return [{"chosen": [_QUESTION, _GOOD], "rejected": [_QUESTION, _BAD]}] * 4
    return [{"prompt": [_QUESTION], "chosen": [_GOOD], "rejected": [_BAD]}] * 4


def _gloo_results(tmp_path) -> list[dict]:
    return [json.loads((tmp_path / f"result_{rank}.json").read_text()) for rank in range(2)]


def _map_worker(rank: int, tmp_dir: str, case: str) -> None:
    descs = []
    retype_columns = preferences.retype_columns

    def record(split, targets, desc):
        descs.append(desc)
        return retype_columns(split, targets, desc)

    # A spawned rank's own module state.
    preferences.retype_columns = record
    split = Dataset.from_list(_gloo_rows(case, rank))
    if case == "pairs-on-rank-0-only":
        mapped = preferences.unpair_preference_split(split, "train", None)
    elif case == "prompts-to-extract-on-rank-0-only":
        mapped = preferences.extract_preference_prompts(split, "train", None)
    else:
        mapped = preferences.retype_reward_replies(split, "train")
    result = {"chosen": str(mapped.features.get("chosen")), "rows": list(mapped), "descs": descs}
    (Path(tmp_dir) / f"result_{rank}.json").write_text(json.dumps(result))


def _run_map_ranks(tmp_path, case: str) -> list[dict]:
    run_gloo_ranks(
        _map_worker, 2, str(tmp_path), case, pg_timeout=_GLOO_TIMEOUT, env={"HF_DATASETS_CACHE": str(tmp_path)}
    )
    return _gloo_results(tmp_path)


@pytest.mark.parametrize("case", ["one-rank-retypes", "prompt-column-on-rank-0-only"])
def test_ranks_that_retype_apart_each_keep_their_pairs(tmp_path, case):
    """A rank with no reply column to retype rewrites its split unchanged, in step with the rank that retypes."""
    results = _run_map_ranks(tmp_path, case)

    assert results[0]["chosen"] == str(List(Json()))
    assert results[1]["chosen"] == str(Dataset.from_list(_gloo_rows(case, 1)).features["chosen"])
    for rank, result in enumerate(results):
        assert list(map(_canonical, result["rows"])) == list(map(_canonical, _gloo_rows(case, rank)))
    assert results[0]["descs"] == ["Typing ['chosen', 'rejected'] of the train pairs to hold their prompts"]
    assert results[1]["descs"] == [
        "Rewriting the train split unchanged, in step with the ranks with reply columns to retype"
    ]


_MAPPED_ON_RANK_0 = {
    "pairs-on-rank-0-only": (
        [{"prompt": "q", "completion": "good", "label": True}] * 4
        + [{"prompt": "q", "completion": "bad", "label": False}] * 4,
        "pairs to unpair",
    ),
    "prompts-to-extract-on-rank-0-only": (
        [{"prompt": [_QUESTION], "chosen": [_GOOD], "rejected": [_BAD]}] * 4,
        "prompts to extract",
    ),
}


@pytest.mark.parametrize("case", list(_MAPPED_ON_RANK_0))
def test_a_rank_with_nothing_to_unpair_or_extract_rewrites_its_shard_in_step(tmp_path, case):
    """Rank 0 holds KTO pairs beside rank 1's unpaired rows, or DPO pairs with no prompt column beside pairs that have
    one. The map is a collective, so rank 1 rewrites its rows unchanged rather than return alone."""
    mapped, work = _MAPPED_ON_RANK_0[case]

    results = _run_map_ranks(tmp_path, case)

    assert list(map(_canonical, results[0]["rows"])) == list(map(_canonical, mapped))
    assert list(map(_canonical, results[1]["rows"])) == list(map(_canonical, _gloo_rows(case, 1)))
    assert results[1]["descs"] == [f"Rewriting the train split unchanged, in step with the ranks with {work}"]


def _refusal_worker(rank: int, tmp_dir: str, case: str) -> None:
    """Writes the ``ValueError`` this rank raises preparing its shard of ``case``, or ``NO RAISE``."""
    split = Dataset.from_list(_gloo_rows(case, rank))
    try:
        if case == "unpairable-on-rank-0-only":
            preferences.unpair_preference_split(split, "train", None)
        else:
            tokenizer = load_cached_tokenizer(QWEN3_0_6B)
            # The data-parallel FSDP2 wrap of a two-rank run, on the CPU mesh gloo runs.
            with patch.object(fsdp, "build_dp_mesh", partial(mesh.build_dp_mesh, device_type="cpu")):
                DistributedDPOTrainer(
                    model=_tiny_causal(tokenizer),
                    ref_model=_tiny_causal(tokenizer),
                    args=_config(DPOConfig, Path(tmp_dir), None),
                    train_dataset=split,
                    processing_class=tokenizer,
                    parallelism_config=make_parallelism_config(world_size=2, gpus_per_node=2, rank=rank),
                    dataset_presharded=True,
                )
        outcome = "NO RAISE"
    except ValueError as error:
        outcome = str(error)
    (Path(tmp_dir) / f"result_{rank}.json").write_text(json.dumps(outcome))


def _run_refusal_ranks(tmp_path, case: str) -> list[str]:
    run_gloo_ranks(
        _refusal_worker, 2, str(tmp_path), case, pg_timeout=_GLOO_TIMEOUT, env={"HF_DATASETS_CACHE": str(tmp_path)}
    )
    return _gloo_results(tmp_path)


@pytest.mark.parametrize("case", ["text-beside-messages", "text-beside-unprompted-text"])
def test_dpo_shards_of_two_forms_across_ranks_raise_on_every_rank(tmp_path, case):
    """Rank 0's shard holds TRL's text form, and rank 1's message pairs or text with no prompt column. The DPO trainer
    tokenizes text in its own map, passes message pairs to TRL's preparation, whose collectives differ, and refuses
    text with no prompt, so a rank would wait or raise alone."""
    for rank, outcome in enumerate(_run_refusal_ranks(tmp_path, case)):
        assert "differ in form across ranks" in outcome and _ONE_FORMAT in outcome, f"rank {rank}: {outcome}"


def test_kto_replies_no_type_holds_on_one_rank_raise_on_every_rank(tmp_path):
    """Rank 0's pairs carry a float tool call on one side only, rank 1's plain pairs. Each shard is typed from its own
    rows, so only rank 0 finds no completion type, and a refusal raised there alone would leave rank 1 waiting in the
    unpairing map."""
    outcomes = _run_refusal_ranks(tmp_path, "unpairable-on-rank-0-only")

    assert outcomes[0] == outcomes[1], outcomes
    assert outcomes[0].startswith("Unpairing the train preference pairs for KTO failed on 1 of 2 rank(s) [0]")
    assert re.search(_UNPAIRABLE["float-field-beside-none"][1], outcomes[0]), outcomes[0]


_PAIR_FORM_PROBE = """
import json
from trl.data_utils import is_conversational
from halo.trainers.preference.dpo import _pair_form
reply = [{"role": "assistant", "content": "a"}]
row = {"prompt": "q", "chosen": reply, "rejected": reply}
print(json.dumps([is_conversational(row), _pair_form(row)]))
"""


def test_dpo_takes_a_string_prompt_beside_message_replies_for_one_form_under_any_hash_seed():
    """TRL's ``is_conversational`` reads whichever key a set of the row's keys yields first, which the hash seed
    orders, so two processes can take the row for two forms, and the ranks' form agreement would refuse a corpus every
    rank holds alike."""
    verdicts = []
    # A set of these keys yields a reply first under seed 0 and the prompt first under seed 3.
    for seed in ("0", "3"):
        probe = subprocess.run(
            [sys.executable, "-c", _PAIR_FORM_PROBE],
            capture_output=True,
            text=True,
            check=True,
            cwd=REPO_ROOT,
            env={**os.environ, "PYTHONHASHSEED": seed},
        )
        verdicts.append(json.loads(probe.stdout.strip().splitlines()[-1]))

    assert sorted(trl for trl, _ in verdicts) == [False, True], verdicts
    assert [form for _, form in verdicts] == ["message lists", "message lists"], verdicts


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
