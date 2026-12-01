"""The reference kit's classification, embedding and self-distillation data: the ids each script's own encoder gives a
row, the rows each builder leaves out, a byte-identical sha256 on every build, the raw rows each data-parallel rank
reads, and the refusals (a changed file, a source that runs out, a template that renders the date)."""

import json

import pytest
from datasets import Dataset, load_from_disk
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import GraniteConfig, PreTrainedTokenizerFast

import scripts.benchmarks.reference.canonical as canonical_module
from halo.data.collators.self_distill import encode_self_distill_row
from halo.data.preprocessed.prepare_dataset_tool import load_tokenizer
from halo.data.sources.sharded_dataset import ShardedDatasetLoader
from scripts.benchmarks.reference import data, labelled_data
from scripts.benchmarks.reference.canonical import (
    HALO_DIR,
    build_preprocessing_config,
    canonical_row,
    recorded_sha256,
)
from scripts.benchmarks.reference.rows import CANONICAL_FILE
from scripts.training.classification import tokenize_classification_row
from tests.cpu.benchmarks.test_reference_data import TEMPLATE

SPECIALS = ["<unk>", "<pad>", "<|im_start|>", "<|im_end|>"]
WORDS = [f"w{i}" for i in range(40)]
VOCAB = {word: index for index, word in enumerate(SPECIALS + ["user", "assistant", "[Hint]", *WORDS])}
ROW = {"id": "tiny", "model": {"id": "tiny", "revision": "m"}, "dataset": {"id": "tiny", "revision": "d"}}
SEQ = 96
CONFIGS = {
    "classification": {"text_field": "text", "pad_token": "<pad>"},
    "embedding": {"pad_token": "<pad>"},
    "self-distill": {
        "conversation_field": "messages",
        "assistant_message_template": "<|im_start|>assistant\n",
        "train_on_completions_only": True,
        "pad_token": "<pad>",
    },
}
WRITERS = {
    "classification": labelled_data.write_classification_length,
    "embedding": labelled_data.write_embedding_length,
    "self-distill": labelled_data.write_self_distill_length,
}


def _words(index: int, count: int) -> str:
    return " ".join(WORDS[(index + offset) % len(WORDS)] for offset in range(count))


def _source(method: str, count: int) -> Dataset:
    if method == "classification":
        return Dataset.from_dict(
            {"text": [_words(i, 3 + i % 5) for i in range(count)], "label": [i % 2 for i in range(count)]}
        )
    if method == "embedding":
        return Dataset.from_dict(
            {
                "question": [f"w{i % 40} {_words(i, 2)} {i}" for i in range(count)],
                "answer": [_words(i, 4) for i in range(count)],
            }
        )
    return Dataset.from_list(
        [
            {
                "messages": [
                    {"role": "user", "content": _words(i, 3)},
                    {"role": "assistant", "content": _words(i + 7, 34)},
                ],
                "answer": f"w{i % 40}",
            }
            for i in range(count)
        ]
    )


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny-model")
    backend = Tokenizer(models.WordLevel(VOCAB, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        pad_token="<pad>",
        eos_token="<|im_end|>",
        additional_special_tokens=["<|im_start|>"],
    )
    tokenizer.chat_template = TEMPLATE
    tokenizer.save_pretrained(path)
    GraniteConfig(
        vocab_size=len(VOCAB),
        hidden_size=8,
        intermediate_size=8,
        num_hidden_layers=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        eos_token_id=VOCAB["<|im_end|>"],
    ).save_pretrained(path)
    return path


@pytest.fixture
def hub(model_dir, monkeypatch):
    """Point the builders at the tiny model and at ``hub.source``, an in-memory source."""
    state = {}
    monkeypatch.setattr(canonical_module, "resolve_tokenizer_snapshot", lambda row: str(model_dir))
    monkeypatch.setattr(canonical_module, "load_source", lambda dataset: state["source"])
    monkeypatch.setattr(data, "load_source", lambda dataset: state["source"])
    return state


def _build(hub, method: str, directory, width: int, count: int, source_rows: int | None = None) -> str:
    hub["source"] = _source(method, source_rows or 3 * count)
    return WRITERS[method](ROW, CONFIGS[method], SEQ, directory, width, count)


def _canonical(directory) -> list[dict]:
    return [json.loads(line) for line in (directory / CANONICAL_FILE).read_text().splitlines()]


def _shard(directory, rank: int, width: int):
    halo = directory / HALO_DIR
    if width == 1:
        return load_from_disk(str(halo))["train"]
    return ShardedDatasetLoader(str(halo), rank, width).load()["train"]


@pytest.mark.parametrize("method", WRITERS)
def test_the_sha256_is_the_same_on_every_build_and_a_changed_file_is_refused(hub, tmp_path, method):
    digests = [_build(hub, method, tmp_path / f"out{build}", 2, 8) for build in range(2)]
    assert digests[0] == digests[1] == recorded_sha256(tmp_path / "out0" / CANONICAL_FILE)
    assert _build(hub, method, tmp_path / "out0", 2, 8) == digests[0]
    canonical = tmp_path / "out0" / CANONICAL_FILE
    canonical.write_bytes(canonical.read_bytes().replace(b'"row":1,', b'"row":7,', 1))
    with pytest.raises(ValueError, match="was changed or its build was cut short"):
        _build(hub, method, tmp_path / "out0", 2, 8)


def _expected(method: str, row: dict, model_dir) -> dict:
    """The canonical record of a raw row the script reads, from the script's own encoder."""
    tokenizer = load_tokenizer(build_preprocessing_config(CONFIGS[method], str(model_dir), SEQ))
    if method == "classification":
        ids = tokenize_classification_row(
            {"text": row["text"]},
            tokenizer=tokenizer,
            max_length=SEQ,
            label_to_id={},
            is_multi_label=False,
            text_field="text",
        )["input_ids"]
        return {"input_ids": ids, "labels": row["label"]}
    if method == "embedding":
        return {
            f"{column}_input_ids": tokenizer(row[column].strip(), truncation="longest_first", max_length=SEQ)[
                "input_ids"
            ]
            for column in ("answer", "question")
        }
    collator = labelled_data.build_self_distill_collator(CONFIGS[method], tokenizer, str(model_dir))
    return encode_self_distill_row(row, collator)


@pytest.mark.parametrize("width", [1, 2])
@pytest.mark.parametrize("method", WRITERS)
def test_each_rank_reads_the_raw_row_of_its_canonical_row(hub, model_dir, tmp_path, method, width):
    _build(hub, method, tmp_path, width, 4 * width)
    lines = _canonical(tmp_path)
    assert [line["row"] for line in lines] == list(range(4 * width))
    for rank in range(width):
        shard = _shard(tmp_path, rank, width)
        assert len(shard) == 4
        for batch in (1, 2):
            for micro_batch in range(4 // batch):
                for slot in range(batch):
                    canonical = dict(lines[canonical_row(micro_batch, slot, rank, batch, width)])
                    canonical.pop("row")
                    assert canonical == _expected(method, shard[micro_batch * batch + slot], model_dir)


def test_classification_alternates_the_classes_in_file_order_and_skips_unlabelled_rows(hub, tmp_path):
    hub["source"] = Dataset.from_dict({"text": [_words(i, 3) for i in range(8)], "label": [7, 7, 7, -1, 3, 7, -1, 3]})
    labelled_data.write_classification_length(ROW, CONFIGS["classification"], SEQ, tmp_path, 1, 4)
    assert [line["labels"] for line in _canonical(tmp_path)] == [0, 1, 0, 1]
    assert load_from_disk(str(tmp_path / HALO_DIR))["train"]["text"] == [_words(i, 3) for i in (4, 0, 7, 1)]
    with pytest.raises(ValueError, match="runs out after 4 usable rows"):
        labelled_data.write_classification_length(ROW, CONFIGS["classification"], SEQ, tmp_path / "five", 1, 5)
    hub["source"] = Dataset.from_dict({"text": [_words(i, 3) for i in range(4)], "label": [1, 1, -1, 1]})
    with pytest.raises(ValueError, match="refuses fewer than two"):
        labelled_data.write_classification_length(ROW, CONFIGS["classification"], SEQ, tmp_path / "one", 1, 2)


def test_embedding_skips_empty_and_repeated_texts(hub, tmp_path):
    questions = ["w1 w2", "  ", "w3", "w1 w2", "w5", "w6 w7"]
    answers = ["w8", "w9", "w10", "w11", "w8", "w6 w7"]
    hub["source"] = Dataset.from_dict({"question": questions, "answer": answers})
    with pytest.raises(ValueError, match="runs out after 2 usable rows"):
        labelled_data.write_embedding_length(ROW, CONFIGS["embedding"], SEQ, tmp_path, 1, 3)
    labelled_data.write_embedding_length(ROW, CONFIGS["embedding"], SEQ, tmp_path, 1, 2)
    assert load_from_disk(str(tmp_path / HALO_DIR))["train"]["question"] == ["w1 w2", "w3"]


def test_self_distill_skips_over_length_hintless_and_barely_trained_rows(hub, tmp_path):
    rows = [dict(row) for row in _source("self-distill", 5)]
    rows[0]["messages"][1]["content"] = _words(0, 90)
    rows[1]["answer"] = ""
    rows[2]["messages"][1]["content"] = _words(0, 4)
    hub["source"] = Dataset.from_list(rows)
    labelled_data.write_self_distill_length(ROW, CONFIGS["self-distill"], SEQ, tmp_path, 1, 2)
    assert load_from_disk(str(tmp_path / HALO_DIR))["train"]["answer"] == ["w3", "w4"]
    for line in _canonical(tmp_path):
        assert len(line["teacher_input_ids"]) > len(line["input_ids"])
        assert [t for t in line["teacher_labels"] if t != -100] == [t for t in line["labels"] if t != -100]


def test_a_chat_template_that_renders_the_date_is_refused(hub, tmp_path):
    dated = tmp_path / "dated.jinja"
    dated.write_text("{{ strftime_now('%Y-%m-%d') }}" + TEMPLATE)
    hub["source"] = _source("classification", 8)
    config = {**CONFIGS["classification"], "chat_template": str(dated)}
    with pytest.raises(ValueError, match="renders today's date"):
        labelled_data.write_classification_length(ROW, config, SEQ, tmp_path / "out", 1, 2)


@pytest.mark.parametrize("method", WRITERS)
def test_a_source_that_runs_out_is_refused(hub, tmp_path, method):
    with pytest.raises(ValueError, match="runs out after"):
        _build(hub, method, tmp_path, 2, 8, source_rows=7)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
