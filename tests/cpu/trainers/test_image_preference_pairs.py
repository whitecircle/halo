#!/usr/bin/env python
"""Preference pairs in the shapes the text path normalizes, on image rows: the whole conversation under chosen and
rejected with no prompt column, a prompt the replies repeat, or a string prompt. The DPO trainer hands TRL's vision
collator each pair as a message-list prompt and continuation-only replies, so it batches as the same pair stored in
that shape, and leaves a split already in that shape as stored; SMPO's trainer shapes its pairs itself. The trainers
are built through their script's ``main()``, the model load and the training loop stubbed, or from Python."""

import datetime
import json
from pathlib import Path
from types import SimpleNamespace

import datasets
import numpy as np
import pytest
import torch
from accelerate import PartialState
from datasets import Dataset, Features, Json, LargeList, List
from datasets import Image as ImageFeature
from PIL import Image
from trl import DPOConfig

PartialState()

from halo.data.pipeline import preferences
from halo.distributed.parallelism_config import ParallelismConfig
from halo.trainers.preference.dpo import DistributedDPOTrainer
from tests.common.gloo import run_gloo_ranks
from tests.common.models import PINNED_REVISIONS, QWEN3_VL_2B
from tests.common.script_main import run_script_to_trainer
from tests.common.tiny_models import TINY_QWEN3_VL_FAMILY, tiny_family_model
from tests.common.tokenizers import load_cached_processor

_ROWS = 4
_IMAGE_SHAPES = ("image-no-prompt", "image-prompt-full-replies", "image-prompt")
# One struct for every row's messages, or ``List(Json)`` messages whose keys differ from row 2 on: a column a map writes
# from those takes each worker's own type unless the map pins it.
_CASES = [(typing, num_proc) for typing in ("one-struct", "keys-differ-from-row-2") for num_proc in (None, 2)]
_CASE_IDS = [f"{typing}-{'one-worker' if num_proc is None else 'two-workers'}" for typing, num_proc in _CASES]
_YAML = "per_device_train_batch_size: 2\nmax_length: 512\nuse_liger_kernel: false\n"
_GLOO_TIMEOUT = datetime.timedelta(seconds=20)
# Floats JSON text reads back off in the last digit (0.3 as 0.30000000000000004).
_CALL = {"type": "function", "function": {"name": "set", "arguments": {"t": 0.3, "lr": 5e-6}}}


@pytest.fixture(autouse=True)
def _isolated_datasets_cache(tmp_path, monkeypatch):
    """A fresh map cache per test: a hit would hide a map that raises. ``datasets`` read its own cache root at import,
    so the loaders' files follow only the attribute."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))
    monkeypatch.setattr(datasets.config, "HF_DATASETS_CACHE", tmp_path / "hf_datasets")


@pytest.fixture(scope="module")
def processor():
    return load_cached_processor(QWEN3_VL_2B, revision=PINNED_REVISIONS[QWEN3_VL_2B])


def _picture(i: int) -> Image.Image:
    return Image.fromarray(np.random.default_rng(i).integers(0, 256, (64, 64, 3), dtype=np.uint8))


def _row(i: int, shape: str, typing: str) -> dict:
    """Pair ``i`` in ``shape``: a question about a picture, ``The digit is i.`` chosen over ``The digit is i + 1.``.
    Under ``keys-differ-from-row-2`` the user turn of rows 2 on carries a ``name`` key."""
    question, good, bad = f"Which digit is shown in picture {i}?", f"The digit is {i}.", f"The digit is {i + 1}."
    image = shape.startswith("image")
    if image:
        user = {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}
        replies = [{"role": "assistant", "content": [{"type": "text", "text": text}]} for text in (good, bad)]
    else:
        user = {"role": "user", "content": question}
        replies = [{"role": "assistant", "content": text} for text in (good, bad)]
    if typing == "keys-differ-from-row-2" and i >= 2:
        user["name"] = "reader"
    if shape.endswith("no-prompt"):
        row = {"chosen": [user, replies[0]], "rejected": [user, replies[1]]}
    elif shape.endswith("full-replies"):
        row = {"prompt": [user], "chosen": [user, replies[0]], "rejected": [user, replies[1]]}
    else:
        row = {"prompt": [user], "chosen": [replies[0]], "rejected": [replies[1]]}
    return row | ({"images": [_picture(i)]} if image else {})


def _rows(shape: str, typing: str) -> list[dict]:
    return [_row(i, shape, typing) for i in range(_ROWS)]


def _text_form_rows(processor) -> list[dict]:
    """The image pairs in TRL's text form: the prompt rendered with its image placeholder, the replies plain text."""
    rows = _rows("image-prompt", "one-struct")
    for i, row in enumerate(rows):
        row["prompt"] = processor.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=True)
        row["chosen"], row["rejected"] = f"The digit is {i}.", f"The digit is {i + 1}."
    return rows


def _save(tmp_path, shape: str, rows: list[dict], typing: str) -> str:
    """``typing`` ``large-lists`` stores the message columns as ``LargeList`` of one struct."""
    if typing == "one-struct":
        split = Dataset.from_list(rows)
    elif typing == "large-lists":
        features = Dataset.from_list(rows).features
        for column in ("prompt", "chosen", "rejected"):
            if column in features:
                features[column] = LargeList(features[column].feature)
        split = Dataset.from_list(rows, features=features)
    else:
        features = Features({column: List(Json()) for column in rows[0] if column != "images"})
        if "images" in rows[0]:
            features["images"] = List(ImageFeature())
        split = Dataset.from_list(rows, features=features)
    path = str(tmp_path / f"data-{shape}")
    split.save_to_disk(path)
    return path


def _tiny_vlm(processor):
    torch.manual_seed(0)
    return tiny_family_model(TINY_QWEN3_VL_FAMILY, processor.tokenizer)


def _dpo_trainer(tmp_path, processor, shape: str, rows: list[dict], typing: str, num_proc: int | None):
    model = _tiny_vlm(processor)
    image = "images" in rows[0]
    (tmp_path / shape).mkdir()
    models = SimpleNamespace(
        model=model,
        ref_model=_tiny_vlm(processor),
        processing_class=processor if image else processor.tokenizer,
        tokenizer=processor.tokenizer,
        peft_config=None,
    )
    run = run_script_to_trainer(
        tmp_path / shape,
        "scripts/training/preference/dpo.py",
        QWEN3_VL_2B,
        _save(tmp_path, shape, rows, typing),
        num_proc,
        [("load_preference_models", {"return_value": models})],
        _YAML,
        checkpoint_config=model.config,
    )
    return run.trainer


def _direct_dpo_trainer(tmp_path, processor, train, eval_split, num_proc: int | None):
    """The DPO trainer built from Python, as a user of the trainer would."""
    return DistributedDPOTrainer(
        model=_tiny_vlm(processor),
        ref_model=_tiny_vlm(processor),
        args=DPOConfig(
            output_dir=str(tmp_path / "out"),
            use_cpu=True,
            bf16=False,
            report_to=[],
            dataset_num_proc=num_proc,
            per_device_train_batch_size=2,
            max_length=512,
        ),
        train_dataset=train,
        eval_dataset=eval_split,
        processing_class=processor,
        parallelism_config=ParallelismConfig(),
    )


def _loaded(tmp_path, shape: str, typing: str) -> Dataset:
    (tmp_path / shape).mkdir()
    return Dataset.load_from_disk(_save(tmp_path / shape, shape, _rows(shape, typing), typing))


def _smpo_trainer(tmp_path, processor, shape: str, typing: str, num_proc: int | None):
    model = _tiny_vlm(processor)
    (tmp_path / shape).mkdir()
    policy = SimpleNamespace(model=model, tokenizer=processor.tokenizer, processing_class=processor)
    patches = [
        ("load_policy_model", {"return_value": policy}),
        ("apply_max_length", {"side_effect": lambda training_config, args, model, tokenizer: tokenizer}),
        ("configure_adapter_training", {"return_value": None}),
        ("log_model_info", {}),
    ]
    run = run_script_to_trainer(
        tmp_path / shape,
        "scripts/training/preference/smpo.py",
        QWEN3_VL_2B,
        _save(tmp_path, shape, _rows(shape, typing), typing),
        num_proc,
        patches,
        _YAML,
        checkpoint_config=model.config,
    )
    return run.trainer


def _assert_same_batch(got: dict, want: dict) -> None:
    assert got.keys() == want.keys()
    for key, tensor in want.items():
        assert torch.equal(got[key], tensor), key


@pytest.mark.parametrize("shape", _IMAGE_SHAPES)
@pytest.mark.parametrize(("typing", "num_proc"), _CASES, ids=_CASE_IDS)
def test_dpo_batches_an_image_pair_as_its_prompt_and_continuations(tmp_path, processor, shape, typing, num_proc):
    """TRL's vision collator reads ``prompt`` and fills its image placeholders alone, so a repeated prompt turn left
    in a reply finds no image and a missing prompt column raises."""
    trainer = _dpo_trainer(tmp_path, processor, shape, _rows(shape, typing), typing, num_proc)

    collate = trainer.data_collator
    want = collate(_rows("image-prompt", typing))

    for split in (trainer.train_dataset, trainer.eval_dataset):
        _assert_same_batch(collate([split[i] for i in range(_ROWS)]), want)


@pytest.mark.parametrize("shape", _IMAGE_SHAPES)
@pytest.mark.parametrize(("typing", "num_proc"), _CASES, ids=_CASE_IDS)
def test_dpo_built_from_python_batches_an_image_pair_as_its_prompt_and_continuations(
    tmp_path, processor, shape, typing, num_proc
):
    """TRL prepares no vision split, so the trainer shapes its train and eval splits after TRL's constructor."""
    split = _loaded(tmp_path, shape, typing)

    trainer = _direct_dpo_trainer(tmp_path, processor, split, {"held-out": split}, num_proc)

    collate = trainer.data_collator
    want = collate(_rows("image-prompt", typing))
    for shaped in (trainer.train_dataset, trainer.eval_dataset["held-out"]):
        _assert_same_batch(collate([shaped[i] for i in range(_ROWS)]), want)


@pytest.mark.parametrize("shape", _IMAGE_SHAPES[:2])
@pytest.mark.parametrize("num_proc", (None, 2), ids=("one-worker", "two-workers"))
def test_dpo_batches_an_image_pair_stored_as_large_lists_as_its_prompt_and_continuations(
    tmp_path, processor, shape, num_proc
):
    split = _loaded(tmp_path, shape, "large-lists")

    trainer = _direct_dpo_trainer(tmp_path, processor, split, None, num_proc)

    collate = trainer.data_collator
    got = collate([trainer.train_dataset[i] for i in range(_ROWS)])
    _assert_same_batch(got, collate(_rows("image-prompt", "one-struct")))


def test_dpo_evaluates_a_passed_image_split_as_its_prompt_and_continuations(tmp_path, processor):
    """``evaluate(eval_dataset=...)`` shapes a passed split as the constructor shapes its own, alone or in a dict."""
    contract = _loaded(tmp_path, "image-prompt", "one-struct")
    trainer = _direct_dpo_trainer(tmp_path, processor, contract, None, None)
    want = trainer.evaluate(eval_dataset=contract)["eval_loss"]

    for shape in _IMAGE_SHAPES[:2]:
        split = _loaded(tmp_path, shape, "one-struct")
        assert trainer.evaluate(eval_dataset=split)["eval_loss"] == want, shape
        assert trainer.evaluate(eval_dataset={"held_out": split})["eval_held_out_loss"] == want, shape


@pytest.mark.parametrize("num_proc", (None, 2), ids=("one-worker", "two-workers"))
def test_dpo_batches_an_image_pair_with_a_string_prompt_as_its_prompt_and_continuations(tmp_path, processor, num_proc):
    """The string becomes the user turn TRL's collator puts the image placeholders in."""
    rows = _rows("image-prompt", "one-struct")
    for row in rows:
        row["prompt"] = row["prompt"][0]["content"][1]["text"]
    trainer = _dpo_trainer(tmp_path, processor, "image-string-prompt", rows, "one-struct", num_proc)

    collate = trainer.data_collator
    got = collate([trainer.train_dataset[i] for i in range(_ROWS)])

    _assert_same_batch(got, collate(_rows("image-prompt", "one-struct")))


@pytest.mark.parametrize("num_proc", (None, 2), ids=("one-worker", "two-workers"))
def test_dpo_batches_a_text_form_image_pair_as_stored(tmp_path, processor, num_proc):
    """TRL's vision collator also reads a pair as text, which has no turns to shape."""
    rows = _text_form_rows(processor)
    trainer = _dpo_trainer(tmp_path, processor, "image-text-form", rows, "one-struct", num_proc)

    collate = trainer.data_collator
    got = collate([trainer.train_dataset[i] for i in range(_ROWS)])
    want = collate(_text_form_rows(processor))

    _assert_same_batch(got, want)


@pytest.mark.parametrize(("typing", "num_proc"), _CASES, ids=_CASE_IDS)
def test_dpo_tokenizes_a_text_pair_without_prompt_as_its_prompt_and_continuations(
    tmp_path, processor, typing, num_proc
):
    """The text path on the same checkpoint, which normalizes the pairs in its own chat-template map."""
    trainer = _dpo_trainer(tmp_path, processor, "text-no-prompt", _rows("text-no-prompt", typing), typing, num_proc)
    contract = _dpo_trainer(tmp_path, processor, "text-prompt", _rows("text-prompt", typing), typing, num_proc)

    ids = [column for column in contract.train_dataset.column_names if column.endswith("_ids")]
    assert ids
    for column in ids:
        assert trainer.train_dataset[column][:] == contract.train_dataset[column][:], column


@pytest.mark.parametrize("shape", _IMAGE_SHAPES[:2])
@pytest.mark.parametrize(("typing", "num_proc"), _CASES, ids=_CASE_IDS)
def test_smpo_tokenizes_an_image_pair_as_its_prompt_and_continuations(tmp_path, processor, shape, typing, num_proc):
    """The SMPO trainer normalizes each pair in its own tokenize map, from the rows as they loaded."""
    trainer = _smpo_trainer(tmp_path, processor, shape, typing, num_proc)
    contract = _smpo_trainer(tmp_path, processor, "image-prompt", typing, num_proc)

    for column in ("prompt_text", "prompt_overlap", "chosen_input_ids", "rejected_input_ids"):
        assert trainer.train_dataset[column][:] == contract.train_dataset[column][:], column


def test_the_pair_map_reads_no_image(tmp_path, monkeypatch):
    """``datasets`` writes back a column the function read from the value it decoded, so a map reading the images
    would decode and encode every one of them again."""
    split = Dataset.load_from_disk(
        _save(tmp_path, "image-no-prompt", _rows("image-no-prompt", "one-struct"), "one-struct")
    )
    decoded = []
    decode = ImageFeature.decode_example

    def record(self, *args, **kwargs):
        decoded.append(self)
        return decode(self, *args, **kwargs)

    monkeypatch.setattr(ImageFeature, "decode_example", record)
    normalized = preferences.normalize_preference_split(split, "train", None)

    assert decoded == []
    assert normalized.data.column("images").equals(split.data.column("images"))
    assert normalized["prompt"][:] == [chosen[:1] for chosen in split["chosen"][:]]


def test_a_split_already_shaped_comes_back_as_it_is(tmp_path):
    """A map would write every image to a new file. The split passes the empty-reply filter first, as in the script."""
    split = Dataset.load_from_disk(_save(tmp_path, "image-prompt", _rows("image-prompt", "one-struct"), "one-struct"))
    kept = preferences.drop_empty_reply_pairs(split, "train", None)

    assert preferences.normalize_preference_split(kept, "train", None) is kept


def _rows_missing_a_prompt(shape: str) -> list[dict]:
    """Rows storing a prompt beside rows holding the whole conversation in their replies: under ``prompt-none``, row 1
    with a None prompt and a chosen reply that thinks; under ``prompt-empty``, rows 2 on with an empty prompt and a user
    turn carrying ``name``."""
    rows = _rows("image-prompt", "one-struct")
    if shape == "prompt-none":
        rows[1] = {**_row(1, "image-no-prompt", "one-struct"), "prompt": None}
        rows[1]["chosen"][-1]["thinking"] = "Count the strokes."
    else:
        rows[2:] = [{**_row(i, "image-no-prompt", "keys-differ-from-row-2"), "prompt": []} for i in (2, 3)]
    return rows


@pytest.mark.parametrize("num_proc", (None, 2), ids=("one-worker", "two-workers"))
@pytest.mark.parametrize("shape", ["prompt-none", "prompt-empty"])
def test_a_prompt_taken_from_the_replies_keeps_the_keys_its_column_lacks(tmp_path, shape, num_proc):
    """The prompt column's struct lacks a key ``chosen``'s messages carry, so the turns a row takes from them are
    written under a type that holds both."""
    split = Dataset.load_from_disk(_save(tmp_path, shape, _rows_missing_a_prompt(shape), "one-struct"))
    pairs = split.select_columns(["prompt", "chosen", "rejected"])

    shaped = preferences.normalize_preference_split(split, "train", num_proc)

    assert list(shaped.select_columns(pairs.column_names)) == [
        preferences.normalize_preference_row(dict(pair)) for pair in pairs
    ]


def _rows_with_null_prompts() -> list[dict]:
    """Every prompt None, and the turns chosen and rejected share holding a tool call with floats."""
    rows = []
    for i in range(_ROWS):
        row = _row(i, "image-no-prompt", "one-struct")
        call = {"role": "assistant", "content": [{"type": "text", "text": "Checking."}], "tool_calls": [_CALL]}
        again = {"role": "user", "content": [{"type": "text", "text": "And now?"}]}
        history = [row["chosen"][0], call, again]
        rows.append(
            row | {"prompt": None, "chosen": history + row["chosen"][1:], "rejected": history + row["rejected"][1:]}
        )
    return rows


@pytest.mark.parametrize("num_proc", (None, 2), ids=("one-worker", "two-workers"))
def test_a_prompt_column_of_nulls_takes_the_type_of_the_turns_it_takes(tmp_path, num_proc):
    """Each row takes chosen's leading turns as its prompt, at chosen's type: as JSON text, the type a column of
    nulls would otherwise resolve to, their floats would read back changed."""
    split = Dataset.load_from_disk(_save(tmp_path, "prompt-all-none", _rows_with_null_prompts(), "one-struct"))

    shaped = preferences.normalize_preference_split(split, "train", num_proc)

    assert shaped.features["prompt"] == split.features["chosen"]
    assert shaped["prompt"][:] == [chosen[:3] for chosen in split["chosen"][:]]


def _pairs_needing_no_shaping(case: str) -> list[dict]:
    if case == "shaped":
        return _rows("text-prompt", "one-struct")
    return [{"prompt": f"Q {i}", "chosen": f"A {i}", "rejected": f"B {i}"} for i in range(_ROWS)]


def _one_rank_to_shape_worker(rank: int, tmp_dir: str, case: str) -> None:
    # A presharded corpus: rank 0's shard holds pairs to shape, rank 1's pairs that need none.
    rows = _rows("text-no-prompt", "one-struct") if rank == 0 else _pairs_needing_no_shaping(case)
    split = Dataset.from_list(rows)
    shaped = preferences.normalize_preference_split(split, "train", None)
    result = {"mapped": shaped is not split, "rows": list(shaped.select_columns(["prompt", "chosen", "rejected"]))}
    (Path(tmp_dir) / f"result_{rank}.json").write_text(json.dumps(result))


@pytest.mark.parametrize("case", ["shaped", "text-form"])
def test_a_rank_with_no_pair_to_shape_maps_in_step_with_one_that_has(tmp_path, case):
    """The filter and the map are collectives, so a rank whose pairs need no shaping, already in the contract shape or
    in TRL's text form, which the vision collator also reads, maps them unchanged rather than return alone."""
    run_gloo_ranks(
        _one_rank_to_shape_worker,
        2,
        str(tmp_path),
        case,
        pg_timeout=_GLOO_TIMEOUT,
        env={"HF_DATASETS_CACHE": str(tmp_path / "hf_datasets")},
    )
    contract = [
        {key: row[key] for key in ("prompt", "chosen", "rejected")} for row in _rows("text-prompt", "one-struct")
    ]
    stored = [{key: row[key] for key in ("prompt", "chosen", "rejected")} for row in _pairs_needing_no_shaping(case)]

    for rank, rows in enumerate((contract, stored)):
        result = json.loads((tmp_path / f"result_{rank}.json").read_text())
        assert result == {"mapped": True, "rows": rows}, f"rank {rank}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
