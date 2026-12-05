"""The reference kit's canonical data: rows of exactly seq tokens with assistant-only labels from Halo's own bake, a
byte-identical sha256 on every build, the shard each data-parallel rank reads, the dispatch of every other method to
its writer, and the refusals (a changed file, a source too small, an unpinned or unsupported row), which every chat
template a shipped row pins passes."""

import hashlib
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from datasets import Dataset, DatasetDict, load_from_disk
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import GraniteConfig, PreTrainedTokenizerFast

import scripts.benchmarks.reference.canonical as canonical_module
from halo.data.preprocessed.metadata import load_preprocessed_metadata, verify_preprocessed_dataset
from halo.data.preprocessed.prepare_dataset_tool import load_tokenizer
from halo.data.sources.sharded_dataset import ShardedDatasetLoader
from halo.model_loading.tokenizer_setup import load_chat_template
from scripts.benchmarks.reference import data, launching, preparation
from scripts.benchmarks.reference.canonical import (
    BUILD_FILE,
    HALO_DIR,
    MIN_TRAINED_LABELS,
    TEMPLATE_COLUMN_FIELDS,
    build_preprocessing_config,
    canonical_row,
    load_row_tokenizer,
    load_source,
    publish_length,
    recorded_sha256,
    reject_template_columns,
    required_rows,
    resolve_data_parallel_size,
)
from scripts.benchmarks.reference.rows import CANONICAL_FILE, REPO_ROOT, data_dir, load_rows, resolve_largest_batch

SPECIALS = ["<unk>", "<pad>", "<|im_start|>", "<|im_end|>"]
# User and assistant turns draw from disjoint words, so a label shows which turn its token came from.
USER_WORDS = [f"u{i}" for i in range(20)]
ASSISTANT_WORDS = [f"a{i}" for i in range(20)]
VOCAB = {word: index for index, word in enumerate(SPECIALS + ["user", "assistant", *USER_WORDS, *ASSISTANT_WORDS])}
TEMPLATE = "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
RUN_CONFIG = {
    "assistant_message_template": "<|im_start|>assistant\n",
    "train_on_completions_only": True,
    "pad_token": "<pad>",
}
SEQ = 32
IGNORE = -100
TINY_ROW = {
    "id": "tiny",
    "model": {"id": "org/model", "revision": "m"},
    "dataset": {"id": "org/data", "revision": "d"},
}
# The shipped rows whose config pins a chat template, which their data and launches render in place of the hub's.
PINNED_TEMPLATE_ROWS = [
    row for row in load_rows().values() if "chat_template" in yaml.safe_load((REPO_ROOT / row["config"]).read_text())
]


def save_tiny_model(path: Path, eos_token: str = "<|im_end|>") -> Path:
    """A tokenizer and model config the bake reads, with a ChatML template; no network. Granite's config loads the
    tokenizer as saved, where a Qwen2 or Llama one would rebuild it from a BPE vocabulary. The config ends a turn at
    ``<|im_end|>`` whatever the tokenizer's ``eos_token``."""
    backend = Tokenizer(models.WordLevel(VOCAB, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        pad_token="<pad>",
        eos_token=eos_token,
        additional_special_tokens=["<|im_start|>", "<|im_end|>"],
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


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    return save_tiny_model(tmp_path_factory.mktemp("tiny-model"))


def _source(conversations: int) -> Dataset:
    messages = [
        [
            {"role": "user", "content": " ".join(USER_WORDS[(i + j) % 20] for j in range(3 + i % 5))},
            {"role": "assistant", "content": " ".join(ASSISTANT_WORDS[(i + j) % 20] for j in range(2 + i % 4))},
        ]
        for i in range(conversations)
    ]
    return Dataset.from_dict({"messages": messages})


def _conversations(model_dir, tmp_path, conversations: int = 200) -> data.TokenizedConversations:
    config = build_preprocessing_config(RUN_CONFIG, str(model_dir), max_length=4 * SEQ)
    return data.TokenizedConversations(_source(conversations), load_tokenizer(config), config, tmp_path / "scratch")


def _stamp(conversations: data.TokenizedConversations):
    """The bake's features and metadata, as :func:`data.write_token_length` takes them."""
    return conversations.features, conversations.metadata


def test_rows_are_seq_tokens_of_whole_conversations_with_assistant_labels(model_dir, tmp_path):
    conversations = _conversations(model_dir, tmp_path)
    rows = data.join_conversations(conversations, SEQ, 6, min_trained=1)
    assert [row["row"] for row in rows] == list(range(6))
    first_ids, first_labels = next(iter(conversations))
    assert rows[0]["input_ids"][: len(first_ids)].tolist() == first_ids.tolist()
    assert rows[0]["labels"][: len(first_labels)].tolist() == first_labels.tolist()
    users = {VOCAB[word] for word in USER_WORDS} | {VOCAB["user"]}
    answers = {VOCAB[word] for word in ASSISTANT_WORDS}
    for row in rows:
        assert len(row["input_ids"]) == len(row["labels"]) == SEQ
        assert row["input_ids"][0] == VOCAB["<|im_start|>"], "a row starts at a conversation's first token"
        for token, label in zip(row["input_ids"].tolist(), row["labels"].tolist(), strict=True):
            assert label in (IGNORE, token)
            if token in users:
                assert label == IGNORE
            if token in answers:
                assert label == token
        assert any(label != IGNORE for label in row["labels"])


def test_a_row_with_too_few_trained_labels_is_left_out():
    def conversation(first_token: int, trained: int) -> tuple[np.ndarray, np.ndarray]:
        ids = np.arange(first_token, first_token + SEQ, dtype=np.int32)
        labels = np.full(SEQ, IGNORE, dtype=np.int32)
        labels[SEQ - trained :] = ids[SEQ - trained :]
        return ids, labels

    conversations = [conversation(0, 8), conversation(100, 0), conversation(200, 3), conversation(300, 4)]
    rows = data.join_conversations(conversations, SEQ, 2, min_trained=4)
    assert [row["row"] for row in rows] == [0, 1], "the kept rows are numbered without a gap"
    assert [int(row["input_ids"][0]) for row in rows] == [0, 300], "the rows with 0 and 3 trained labels are left out"
    with pytest.raises(ValueError, match="runs out after 2 rows"):
        data.join_conversations(conversations, SEQ, 3, min_trained=4)
    assert MIN_TRAINED_LABELS >= 1, "a row with no trained label has a NaN loss"


def test_the_sha256_is_the_same_on_every_build(model_dir, tmp_path):
    digests = []
    for build in range(2):
        conversations = _conversations(model_dir, tmp_path / f"build{build}")
        rows = data.join_conversations(conversations, SEQ, 8, min_trained=1)
        directory = tmp_path / f"out{build}"
        digests.append(data.write_token_length(TINY_ROW, directory, rows, 2, *_stamp(conversations)))
        canonical = directory / CANONICAL_FILE
        assert hashlib.sha256(canonical.read_bytes()).hexdigest() == digests[-1]
        assert recorded_sha256(canonical) == digests[-1]
    assert digests[0] == digests[1]
    assert json.loads((tmp_path / "out0" / BUILD_FILE).read_text())["sha256"] == digests[0]


@pytest.mark.parametrize("width", [2, 4])
def test_each_rank_reads_its_known_rows(model_dir, tmp_path, width):
    conversations = _conversations(model_dir, tmp_path)
    rows = data.join_conversations(conversations, SEQ, 4 * width, min_trained=1)
    halo = tmp_path / "out" / HALO_DIR
    data.write_token_length(TINY_ROW, tmp_path / "out", rows, width, *_stamp(conversations))
    metadata = load_preprocessed_metadata(str(halo))
    assert (metadata.num_shards, metadata.max_length, metadata.total_train_examples) == (width, SEQ, 4 * width)
    verify_preprocessed_dataset(metadata, required_max_length=SEQ, required_train_on_completions_only=True)
    for rank in range(width):
        shard = ShardedDatasetLoader(str(halo), rank, width).load()["train"]
        assert len(shard) == 4
        for batch in (1, 2):
            for micro_batch in range(4 // batch):
                for slot in range(batch):
                    expected = rows[canonical_row(micro_batch, slot, rank, batch, width)]
                    got = shard[micro_batch * batch + slot]
                    assert got["input_ids"] == expected["input_ids"].tolist()
                    assert got["labels"] == expected["labels"].tolist()
                    assert got["attention_mask"] == [1] * SEQ


def test_one_rank_reads_every_row_in_order(model_dir, tmp_path):
    conversations = _conversations(model_dir, tmp_path)
    rows = data.join_conversations(conversations, SEQ, 4, min_trained=1)
    data.write_token_length(TINY_ROW, tmp_path / "out", rows, 1, *_stamp(conversations))
    train = load_from_disk(str(tmp_path / "out" / HALO_DIR))
    assert isinstance(train, DatasetDict)
    assert train["train"]["input_ids"] == [row["input_ids"].tolist() for row in rows]
    assert load_preprocessed_metadata(str(tmp_path / "out" / HALO_DIR)).num_shards == 1


def test_a_changed_file_or_changed_inputs_are_refused(model_dir, tmp_path):
    conversations = _conversations(model_dir, tmp_path)
    rows = data.join_conversations(conversations, SEQ, 4, min_trained=1)
    directory = tmp_path / "out"
    data.write_token_length(TINY_ROW, directory, rows, 2, *_stamp(conversations))
    data.write_token_length(TINY_ROW, directory, rows, 2, *_stamp(conversations))
    changed = [{**row, "labels": np.full(SEQ, IGNORE)} if row["row"] == 0 else row for row in rows]
    with pytest.raises(ValueError, match="changed since it was built"):
        data.write_token_length(TINY_ROW, directory, changed, 2, *_stamp(conversations))
    canonical = directory / CANONICAL_FILE
    canonical.write_bytes(canonical.read_bytes().replace(b'"row":1', b'"row":9', 1))
    with pytest.raises(ValueError, match="was changed or its build was cut short"):
        data.write_token_length(TINY_ROW, directory, rows, 2, *_stamp(conversations))


def test_a_source_too_small_for_the_rows_is_refused(model_dir, tmp_path):
    conversations = _conversations(model_dir, tmp_path, conversations=10)
    with pytest.raises(ValueError, match="runs out after"):
        data.join_conversations(conversations, SEQ, 100, min_trained=1)


def test_the_data_parallel_width_divides_out_the_ranks_that_share_a_batch():
    assert resolve_data_parallel_size({}, 8) == 8
    assert resolve_data_parallel_size({"expert_parallel_size": 8}, 8) == 8
    assert resolve_data_parallel_size({"context_parallel_size": 2}, 8) == 4
    assert resolve_data_parallel_size({"tensor_parallel_size": 2, "expert_parallel_size": 8}, 8) == 4
    assert resolve_data_parallel_size({"expert_parallel_size": 4, "expert_tensor_parallel_size": 2}, 8) == 4
    assert resolve_data_parallel_size({"pipeline_parallel_size": 2}, 16) == 8
    with pytest.raises(ValueError, match="not a multiple"):
        resolve_data_parallel_size({"tensor_parallel_size": 3}, 8)


def test_the_rows_cover_the_largest_batch_the_search_can_reach():
    row = {
        "id": "tiny",
        "points": [{"seq": 4096, "batch": 1}, {"seq": 4096, "batch": "max"}, {"seq": 8192, "batch": 2}],
        "max_batch_probe": 6,
        "steps": 25,
    }
    reached = launching.search_max_batch(lambda batch: True, row["max_batch_probe"])
    assert resolve_largest_batch(row, 4096) == reached
    assert resolve_largest_batch(row, 8192) == 2
    assert required_rows(row, {"context_parallel_size": 2}, 4096, 4) == 25 * reached * 4
    assert required_rows(row, {"gradient_accumulation_steps": 2}, 8192, 8) == 25 * 2 * 2 * 8
    capped = {**row, "max_batch_tokens": 32768}
    assert resolve_largest_batch(capped, 4096) == 8
    assert resolve_largest_batch(capped, 8192) == 2
    started = {**row, "min_batch": 2}
    reached = launching.search_max_batch(lambda batch: True, row["max_batch_probe"], start=2)
    assert resolve_largest_batch(started, 4096) == reached == 64


def test_unpinned_and_unsupported_rows_are_refused(tmp_path):
    row = {
        "id": "tiny",
        "method": "sft",
        "model": {"id": "org/model", "revision": None},
        "dataset": {"id": "org/data", "split": "train", "revision": "abc"},
    }
    for method in data.METHODS:
        with pytest.raises(ValueError, match="does not pin the revision of its model"):
            data.build_row({**row, "method": method}, tmp_path)
    with pytest.raises(NotImplementedError, match="grpo-online row"):
        data.build_row({**row, "method": "grpo-online"}, tmp_path)


def test_every_ready_row_has_data_this_kit_builds_and_data_py_builds_no_other_method():
    # A preparation row's sample comes from `preparation.py fetch`, every other row's canonical rows from data.py.
    builders = {"preparation": preparation.MODES}
    rows = load_rows().values()
    unbuildable = [
        row["id"]
        for row in rows
        if row["status"] == "ready" and row["method"] not in builders.get(row["launcher"], data.METHODS)
    ]
    assert not unbuildable, f"rows marked ready whose data this kit cannot build: {unbuildable}"
    unused = sorted(set(data.METHODS) - {row["method"] for row in rows})
    assert not unused, f"data.py builds the data of methods no row trains: {unused}"


def test_every_dispatched_method_has_a_writer_with_the_length_signature():
    parameters = ["row", "run_config", "seq", "directory", "data_parallel_size", "count"]
    assert set(data.METHODS) == set(data.TOKEN_ROW_METHODS) | set(data.WRITER_MODULES)
    for method in data.WRITER_MODULES:
        writer = data.resolve_writer(method)
        signature = inspect.signature(writer)
        assert list(signature.parameters) == parameters, method


def test_build_row_hands_each_length_to_its_method_writer(tmp_path, monkeypatch):
    calls = []

    def write_kto_length(row, run_config, seq, directory, data_parallel_size, count):
        calls.append((run_config["loss_type"], seq, directory, data_parallel_size, count))
        return f"sha-{seq}"

    monkeypatch.setitem(data.WRITER_MODULES, "kto", SimpleNamespace(write_kto_length=write_kto_length))
    row = {
        **TINY_ROW,
        "method": "kto",
        "config": "scripts/benchmarks/reference/configs/qwen3.5-9b-kto-fsdp2.yaml",
        "nproc": 8,
        "steps": 25,
        "max_batch_probe": 6,
        "points": [{"seq": 4096, "batch": 2}, {"seq": 8192, "batch": 4}],
    }
    assert data.build_row(row, tmp_path) == {4096: "sha-4096", 8192: "sha-8192"}
    assert calls == [
        ("kto", 4096, data_dir(tmp_path, "tiny", 4096), 8, 25 * 2 * 8),
        ("kto", 8192, data_dir(tmp_path, "tiny", 8192), 8, 25 * 4 * 8),
    ]


def test_a_source_file_is_read_as_split_train_only(monkeypatch):
    read = []
    monkeypatch.setattr(canonical_module, "load_dataset", lambda *args, **kwargs: read.append(kwargs) or "rows")
    pinned = {"id": "org/data", "revision": "abc", "file": "data/train.parquet"}
    assert load_source({**pinned, "split": "train"}) == "rows"
    assert read[0]["data_files"] == "data/train.parquet" and read[0]["split"] == "train"
    with pytest.raises(ValueError, match="reads as split train"):
        load_source({**pinned, "split": "test"})


def test_a_config_with_template_columns_is_refused():
    reject_template_columns(TINY_ROW, {"tools_field": None})
    for field in TEMPLATE_COLUMN_FIELDS:
        with pytest.raises(NotImplementedError, match=field):
            reject_template_columns(TINY_ROW, {field: "column"})


def test_a_chat_template_that_renders_the_date_is_refused_unless_the_config_replaces_it(tmp_path, monkeypatch):
    path = save_tiny_model(tmp_path / "dated")
    tokenizer = PreTrainedTokenizerFast.from_pretrained(path)
    tokenizer.chat_template = "{{ strftime_now('%Y-%m-%d') }}" + TEMPLATE
    tokenizer.save_pretrained(path)
    monkeypatch.setattr(canonical_module, "resolve_tokenizer_snapshot", lambda row: str(path))
    with pytest.raises(ValueError, match="renders today's date"):
        load_row_tokenizer(TINY_ROW, RUN_CONFIG, SEQ)
    override = {**RUN_CONFIG, "chat_template": TEMPLATE, "force_chat_template": True}
    replaced, model_path = load_row_tokenizer(TINY_ROW, override, SEQ)
    assert replaced.chat_template == TEMPLATE and model_path == str(path)


@pytest.mark.parametrize("row", PINNED_TEMPLATE_ROWS, ids=[row["id"] for row in PINNED_TEMPLATE_ROWS])
def test_every_template_a_row_pins_passes_the_date_refusal(row, model_dir, monkeypatch):
    """The refusal reads the template's whole text, its comments included, so a pinned template that only names the
    hub's date helper in a comment would stop the row's data build."""
    config = yaml.safe_load((REPO_ROOT / row["config"]).read_text())
    pinned = {key: config[key] for key in ("chat_template", "force_chat_template") if key in config}
    monkeypatch.setattr(canonical_module, "resolve_tokenizer_snapshot", lambda row: str(model_dir))
    tokenizer, _ = load_row_tokenizer(row, pinned, SEQ)
    assert tokenizer.chat_template == load_chat_template(str(REPO_ROOT / pinned["chat_template"]))


def test_a_build_whose_canonical_file_has_no_record_is_refused(tmp_path):
    rows = [{"row": 0, "input_ids": [1, 2]}]
    publish_length(tmp_path / "out", rows, lambda out: out.mkdir(), {"row": "tiny"})
    (tmp_path / "out" / "canonical.jsonl.sha256").unlink()
    with pytest.raises(ValueError, match="build was cut short"):
        publish_length(tmp_path / "out", rows, lambda out: out.mkdir(), {"row": "tiny"})
    assert Path(tmp_path / "out" / CANONICAL_FILE).is_file()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
