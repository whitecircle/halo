#!/usr/bin/env python
"""A conversation column stored as JSON text (a ``Json`` leaf, or a string) has no type that says whether it holds image
parts, so the VLM verdict reads every row the split shows, in any order, and agrees with
``conversation_carries_images`` row by row. A struct-typed column is read only where its type leaves that open."""

import json
from types import SimpleNamespace

import datasets
import pytest
from datasets import Dataset, DatasetDict, Features, Json, LargeList, List, Value, concatenate_datasets

from halo.data import vlm_detection as vlm_detection_module
from halo.data.conversation import conversation_carries_images
from halo.data.preprocessed.preparation import shard_dataset
from halo.data.preprocessed.shard_index import SHARD_INDEX_FILE, write_stamped_sidecar
from halo.data.sources.loading import load_datasets
from halo.data.sources.sharded_dataset import ShardedDatasetLoader
from halo.data.vlm_detection import (
    dataset_declares_images_across_ranks,
    dataset_image_evidence,
    is_vlm_run_across_ranks,
)
from halo.runtime import consensus
from halo.runtime.consensus import RankConsensus

REPLY = {"role": "assistant", "content": [{"type": "text", "text": "Sunny."}]}
# Image and text parts differ in keys, so a JSONL of these rows loads each part as ``Json``.
TEXT_ROW = [{"role": "user", "content": [{"type": "text", "text": "Describe the weather."}]}, REPLY]
IMAGE_ROW = [
    {"role": "user", "content": [{"type": "image", "path": "/data/cat.png"}, {"type": "text", "text": "What?"}]},
    REPLY,
]
PARTS_JSON_COLUMN = List({"role": Value("string"), "content": List(Json())})
# A part's ``type`` mixing strings and other JSON values loads as ``Json``.
TYPE_JSON_COLUMN = List({"role": Value("string"), "content": List({"type": Json(), "text": Value("string")})})
# Messages that differ in keys load each message as ``Json``: the column is ``List(Json)``.
REASONING_REPLY = {"role": "assistant", "content": "Sunny.", "reasoning_content": "Looked outside."}
TEXT_MESSAGES_ROW = [{"role": "user", "content": "Describe the weather."}, REASONING_REPLY]
IMAGE_MESSAGES_ROW = [IMAGE_ROW[0], REASONING_REPLY]
# The same rows as a ``List(Json)`` column stores them.
TEXT_MESSAGES_JSON = [json.dumps(message) for message in TEXT_MESSAGES_ROW]
IMAGE_MESSAGES_JSON = [json.dumps(message) for message in IMAGE_MESSAGES_ROW]
TEXT_PARTS = [{"role": "user", "content": [{"type": "text", "text": "q"}]}]
# An image part with no source, which only the row's ``type`` declares.
PLACEHOLDER_PARTS = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "q"}]}]

# Stored conversation texts with each storage's verdict, (Json column, string column), written out so a predicate
# and a scan that both drift fail here too. A string column parses its text once with ``json``. A Json column decodes
# it with ``datasets``' codec, pandas' ujson, which drops an unpaired high-surrogate escape, and then parses a string it
# decodes to.
STORED_CONVERSATIONS = [
    ('[{"role":"user","content":[{"type":"image","path":"\\/a.png"}]}]', (True, True)),
    ('[{"role": "user", "content": [ {"typ\\u0065" : "\\u0069m\\u0061ge", "url": "u"} ]}]', (True, True)),
    ('[{"role":"user","content":[{"type":"i\\u006Dage"}]}]', (True, True)),
    ('[{"role":"user","content":[{"ty\\ud800pe":"image","url":"u"}]}]', (True, False)),
    ('[{"role":"user","content":[{"type":"image\\uDBFF"}]}]', (True, False)),
    ('[\n {"role": "user",\n  "content": [{"type":\n\t"image"}]}]', (True, True)),
    (' \r\n\t[{"role":"user","content":[{"type":"image","url":"u"}]}]', (True, True)),
    ('[{"role":"user","content":[{"type":"text","text":"{\\"type\\": \\"image\\"}"}]}]', (False, False)),
    ('[{"role":"user","type":"image","content":"look"}]', (False, False)),
    ('[{"role":"user","content":{"type":"image"}}]', (False, False)),
    ('[{"role":"assistant","content":"x","tool_calls":[{"type":"image"}]}]', (False, False)),
    ('[{"role":"user","content":[{"type":"Image","path":"/a.png"}]}]', (False, False)),
    ('[{"role":"user","content":[{"type":"image_url","image_url":"u"}]}]', (False, False)),
    ('[{"role":"user","content":[{"type":"\\u0069MAGE"}]}]', (False, False)),
    ('{"role":"user","content":[{"type":"image"}]}', (False, False)),
    (json.dumps('[{"role":"user","content":[{"type":"image"}]}]'), (True, False)),
    (json.dumps('\n\t [{"role":"user","content":[{"type":"image"}]}]'), (True, False)),
    (" " + json.dumps('[{"role":"user","content":[{"type":"image"}]}]'), (True, False)),
    (json.dumps('\ud800 [{"role":"user","content":[{"type":"image"}]}]'), (True, False)),
    ('"\\u005b{\\"role\\":\\"user\\",\\"content\\":[{\\"type\\":\\"image\\"}]}]"', (True, False)),
    (json.dumps('[{"role":"user","content":[{"type":"text","text":"q"}]}]'), (False, False)),
    (json.dumps('he said "type": "image"'), (False, False)),
]


@pytest.fixture(autouse=True)
def _isolated_datasets_cache(tmp_path, monkeypatch):
    """``datasets`` reads its cache path at import, so the env var alone leaves the JSON builder on the shared cache."""
    cache = tmp_path / "hf_datasets"
    monkeypatch.setenv("HF_DATASETS_CACHE", str(cache))
    monkeypatch.setattr(datasets.config, "HF_DATASETS_CACHE", str(cache))


def _fake_peer(monkeypatch, peer: bool) -> None:
    """A two-rank world whose peer's probe answers ``peer``."""
    monkeypatch.setattr(consensus, "rank_consensus", lambda local: RankConsensus(local and peer, local or peer))


def _jsonl(directory, name: str, conversations: list) -> str:
    path = directory / name
    path.write_text("".join(json.dumps({"conversation": conversation}) + "\n" for conversation in conversations))
    return str(path)


def _load(path):
    return load_datasets(path, None, None, conversation_field="conversation")


def _args():
    return SimpleNamespace(conversation_field="conversation", images_field=None)


def _split(values: list, feature=None) -> DatasetDict:
    features = None if feature is None else Features({"conversation": feature})
    return DatasetDict({"train": Dataset.from_dict({"conversation": values}, features=features)})


def _declares(dataset) -> bool:
    return dataset_declares_images_across_ranks(dataset, "conversation")


@pytest.mark.parametrize("text_first", [True, False], ids=["text_row_first", "image_row_first"])
def test_a_jsonl_holding_image_rows_is_a_vlm_run_in_either_row_order(tmp_path, text_first):
    rows = [TEXT_ROW] * 4 + [IMAGE_ROW] * 4 if text_first else [IMAGE_ROW] * 4 + [TEXT_ROW] * 4
    ds = _load(_jsonl(tmp_path, "rows.jsonl", rows))
    assert ds["train"].features["conversation"] == PARTS_JSON_COLUMN, "the premise: the parts load as Json"
    assert conversation_carries_images(ds["train"][0]["conversation"]) is not text_first

    assert _declares(ds)
    assert is_vlm_run_across_ranks(_args(), "a-vlm-checkpoint", ds, vlm_checkpoint=True)
    assert "'conversation'" in dataset_image_evidence(ds)


def test_a_jsonl_of_text_rows_alone_stays_a_text_run(tmp_path):
    ds = _load(_jsonl(tmp_path, "rows.jsonl", [TEXT_ROW, TEXT_MESSAGES_ROW] * 4))
    assert ds["train"].features["conversation"] == List(Json()), "the premise: the messages load as Json"

    assert not _declares(ds)
    assert not is_vlm_run_across_ranks(_args(), "a-vlm-checkpoint", ds, vlm_checkpoint=True)
    assert dataset_image_evidence(ds) is None


@pytest.mark.parametrize("text_first", [True, False], ids=["text_entry_first", "image_entry_first"])
def test_a_dataset_list_of_json_entries_is_a_vlm_run_in_either_entry_order(tmp_path, text_first):
    text = _jsonl(tmp_path, "text.jsonl", [TEXT_MESSAGES_ROW] * 4)
    images = _jsonl(tmp_path, "images.jsonl", [IMAGE_MESSAGES_ROW] * 4)
    ds = _load([text, images] if text_first else [images, text])
    assert ds["train"].features["conversation"] == List(Json()), "the premise: both entries load List(Json)"
    assert len(ds["train"]) == 8, "the premise: the concatenation kept both entries"
    assert conversation_carries_images(ds["train"][0]["conversation"]) is not text_first

    assert _declares(ds)
    assert is_vlm_run_across_ranks(_args(), "a-vlm-checkpoint", ds, vlm_checkpoint=True)


def test_only_the_rows_a_view_shows_count(tmp_path):
    """``filter``, ``select`` and ``shuffle`` keep the whole table behind an indices mapping."""
    train = _load(_jsonl(tmp_path, "rows.jsonl", [TEXT_ROW] * 4 + [IMAGE_ROW] * 4 + [TEXT_ROW] * 4))["train"]
    text_only = train.filter(lambda row: not conversation_carries_images(row["conversation"]))
    assert (len(text_only), text_only.data.num_rows) == (8, 12), "the premise: the image rows stay stored"

    assert not _declares(text_only)
    assert not _declares(train.select([0, 1, 10, 11]))
    assert not _declares(train.select(range(4)))
    assert not _declares(train.select([]))
    assert _declares(train.select([0, 1, 6, 11]))
    assert _declares(train.shuffle(seed=0))


def test_an_empty_json_split_declares_nothing():
    empty = _split([], List(Json()))
    assert not _declares(empty)
    assert dataset_image_evidence(empty) is None


@pytest.mark.parametrize(
    ("rows", "feature"),
    [([None], PARTS_JSON_COLUMN), ([[{"role": "assistant", "content": None}]], TYPE_JSON_COLUMN)],
    ids=["null_conversation", "null_content"],
)
def test_lists_of_only_null_entries_are_read_without_a_fault(rows, feature):
    """Flattening a list of only null entries over a struct holding a ``Json`` leaf asks Arrow for an empty array it
    has no builder for."""
    assert not _declares(_split(rows, feature))
    assert dataset_image_evidence(_split(rows, feature)) is None


def test_a_struct_column_reads_rows_only_where_its_type_leaves_the_answer_open(monkeypatch):
    """Arrow unions the parts struct over the split: a source field declares every row, and parts with no ``type``,
    source or image-typed field, or no parts, declare none. A sourceless ``type`` can still name an unfilled
    placeholder on any row."""
    scanned = []
    scan = vlm_detection_module._rows_carry_images
    monkeypatch.setattr(
        vlm_detection_module, "_rows_carry_images", lambda split, column: scanned.append(column) or scan(split, column)
    )
    sourced = [{"role": "user", "content": [{"type": "image", "image": "b64"}, {"type": "text", "text": "q"}]}]
    untyped_parts = [{"role": "user", "content": [{"text": "q"}]}]
    text_content = [{"role": "user", "content": "q"}]

    assert _declares(_split([TEXT_PARTS, sourced]))
    assert not _declares(_split([untyped_parts]))
    assert not _declares(_split([text_content]))
    assert scanned == [], f"a column whose type answers was scanned row by row: {scanned}"

    assert conversation_carries_images(PLACEHOLDER_PARTS), "the premise: the predicate counts a placeholder"
    for rows in ([PLACEHOLDER_PARTS, TEXT_PARTS], [TEXT_PARTS, TEXT_PARTS, PLACEHOLDER_PARTS]):
        assert _declares(_split(rows))
        assert "'conversation'" in dataset_image_evidence(_split(rows))
    assert not _declares(_split([TEXT_PARTS, TEXT_PARTS]))
    assert scanned == ["conversation"] * 5, "the spy missed a scan, so the check above proves nothing"


@pytest.mark.parametrize(("stored", "verdicts"), STORED_CONVERSATIONS)
def test_the_scan_agrees_with_the_predicate_on_every_stored_form(stored, verdicts):
    """Whitespace, ``\\u`` escapes, an unpaired surrogate escape, a ``"type": "image"`` written inside text or on a
    part-less dict, and a Json string holding a conversation's text: the stored text a prefilter reads differs from the
    value the predicate reads."""
    json_verdict, string_verdict = verdicts
    assert conversation_carries_images(Json().decode_example(stored)) is json_verdict
    assert conversation_carries_images(stored) is string_verdict

    for column, expected in ((_split([TEXT_PARTS, stored], Json()), json_verdict), (_split([stored]), string_verdict)):
        assert _declares(column) is expected, column["train"].features
        assert (dataset_image_evidence(column) is not None) is expected, column["train"].features


@pytest.mark.parametrize(
    "message_text",
    [
        '{"role":"user","content":[{"typ\\u0065":"image"}]}',
        '{"role":"user","content":[{"type\\ud800":"image"}]}',
        None,
    ],
    ids=["escaped_key", "unpaired_surrogate_key", "plain"],
)
def test_every_json_leaf_position_is_read(message_text):
    """Beside a whole conversation, a message, a message's content, a content part and a part's ``type`` can each be
    the ``Json`` leaf."""
    image_message = message_text or json.dumps(IMAGE_ROW[0])
    assert conversation_carries_images([Json().decode_example(image_message)]), "the premise: the codec's image part"
    image_content = json.dumps(json.loads(image_message)["content"])
    image_part = json.dumps(json.loads(image_message)["content"][0])
    text_part = json.dumps({"type": "text", "text": "q"})
    columns = {
        "messages": ([[json.dumps(TEXT_PARTS[0])], [image_message]], List(Json())),
        "content": (
            [[{"role": "user", "content": text_part}], [{"role": "user", "content": image_content}]],
            List({"role": Value("string"), "content": Json()}),
        ),
        "parts": (
            [[{"role": "user", "content": [text_part]}], [{"role": "user", "content": [image_part, text_part]}]],
            PARTS_JSON_COLUMN,
        ),
        "type": (
            [
                [{"role": "user", "content": [{"type": '"text"', "text": "q"}]}],
                [{"role": "user", "content": [{"type": ' "im\\u0061ge" ', "text": None}, {"type": "3", "text": "q"}]}],
            ],
            TYPE_JSON_COLUMN,
        ),
    }
    for name, (rows, feature) in columns.items():
        assert _declares(_split(rows, feature)), name
        assert not _declares(_split(rows[:1], feature)), name


@pytest.mark.parametrize(
    ("feature", "text_row", "image_row"),
    [
        (Value("string_view"), json.dumps(TEXT_ROW), json.dumps(IMAGE_ROW)),
        (Value("large_string"), json.dumps(TEXT_ROW), json.dumps(IMAGE_ROW)),
        (Json(), TEXT_ROW, IMAGE_ROW),
        (List(Json(), length=2), TEXT_MESSAGES_JSON, IMAGE_MESSAGES_JSON),
        (LargeList(Json()), TEXT_MESSAGES_JSON, IMAGE_MESSAGES_JSON),
        (
            LargeList(
                {
                    "role": Value("large_string"),
                    "content": LargeList({"type": Value("large_string"), "text": Value("large_string")}),
                }
            ),
            TEXT_PARTS,
            PLACEHOLDER_PARTS,
        ),
        (
            List(
                {
                    "role": Value("string_view"),
                    "content": LargeList({"type": Value("string_view"), "text": Value("string_view")}),
                }
            ),
            TEXT_PARTS,
            PLACEHOLDER_PARTS,
        ),
        (
            List(
                {
                    "role": Value("string_view"),
                    "content": List({"type": Value("string_view"), "text": Value("string_view")}),
                },
                length=1,
            ),
            TEXT_PARTS,
            PLACEHOLDER_PARTS,
        ),
    ],
    ids=[
        "string_view",
        "large_string",
        "json",
        "fixed_size_list_of_json",
        "large_list_of_json",
        "large_list_of_typed_parts",
        "typed_parts_of_string_views",
        "fixed_size_list_of_string_view_parts",
    ],
)
def test_every_string_and_list_storage_is_read_whole_and_through_a_view(feature, text_row, image_row):
    assert _declares(_split([text_row, image_row], feature))
    assert not _declares(_split([text_row, text_row], feature))

    stored = _split([text_row, image_row, text_row], feature)["train"]
    assert stored.select([2, 1])._indices is not None, "the premise: a select out of order keeps an indices mapping"
    assert _declares(stored.select([2, 1]))
    assert not _declares(stored.select([2, 0]))
    assert not _declares(stored.select([0, 2, 0])), "a view as long as its table, with the image row left out"


def test_null_text_and_columns_of_other_types_are_read_without_a_fault():
    nulls = Dataset.from_dict({"conversation": [None, json.dumps(IMAGE_ROW)], "system": ["Be brief.", None]})
    assert _declares(nulls)
    assert dataset_image_evidence(DatasetDict({"train": nulls.select([0])})) is None

    labelled = Dataset.from_dict({"prompt": ["q", "r"], "label": [True, False], "score": [1, 2]})
    assert dataset_image_evidence(DatasetDict({"train": labelled})) is None


def test_a_view_reads_its_rows_at_every_chunk_start_and_slice_offset():
    """A view's rows sit past the first stored chunk and inside sliced chunks, where a mask or an offset read from a
    chunk's first row picks other rows."""
    messages = Features({"conversation": List(Json())})
    # The image at stored row 13, the fourth row of the third chunk.
    text = [TEXT_MESSAGES_JSON] * 5
    chunks = (text, text, [*text[:3], IMAGE_MESSAGES_JSON, TEXT_MESSAGES_JSON])
    stored = concatenate_datasets([Dataset.from_dict({"conversation": rows}, features=messages) for rows in chunks])
    fixed_size = Dataset.from_dict(
        {"conversation": [TEXT_MESSAGES_JSON] * 3 + [IMAGE_MESSAGES_JSON]},
        features=Features({"conversation": List(Json(), length=2)}),
    )
    head = stored.select(range(2))
    indexed = {
        "select([0, 13])": (stored.select([0, 13]), True),
        "select([0, 3])": (stored.select([0, 3]), False),
        "select([13, 2])": (stored.select([13, 2]), True),
        "shuffle": (stored.shuffle(seed=0), True),
        "filter text rows": (stored.filter(lambda row: not conversation_carries_images(row["conversation"])), False),
        "filter index >= 10": (stored.filter(lambda _, index: index >= 10, with_indices=True), True),
        "concat of selects, image": (concatenate_datasets([stored.select([0, 1]), stored.select([13, 2])]), True),
        "concat of selects, text": (concatenate_datasets([stored.select([0, 1]), stored.select([2, 4])]), False),
    }
    sliced = {
        "select(range(2, 5))": (stored.select(range(2, 5)), False),
        "select(range(12, 14))": (stored.select(range(12, 14)), True),
        "select(range(7, 14))": (stored.select(range(7, 14)), True),
        "concat of slices, image": (concatenate_datasets([head, stored.select(range(13, 14))]), True),
        "concat of slices, text": (concatenate_datasets([head, stored.select(range(11, 13))]), False),
        "fixed-size select(range(1, 4))": (fixed_size.select(range(1, 4)), True),
        "fixed-size select(range(3))": (fixed_size.select(range(3)), False),
    }
    assert stored.data.column("conversation").num_chunks >= 3, "the premise: several stored chunks"
    assert all(view._indices is not None for view, _ in indexed.values()), "the premise: an indices mapping"
    assert all(view._indices is None for view, _ in sliced.values()), "the premise: a contiguous select slices"

    for name, (view, holds) in {**indexed, **sliced}.items():
        assert any(conversation_carries_images(row["conversation"]) for row in view) is holds, f"the premise: {name}"
        assert _declares(view) is holds, name


def _predicate_verdicts(monkeypatch) -> list[bool]:
    """The verdict of every call the scan makes to the predicate, in order."""
    decided = []
    predicate = vlm_detection_module.conversation_carries_images
    monkeypatch.setattr(
        vlm_detection_module,
        "conversation_carries_images",
        lambda cell: decided.append(predicate(cell)) or decided[-1],
    )
    return decided


def test_a_candidate_with_no_image_part_does_not_end_the_scan(monkeypatch):
    """A message-level ``"type": "image"`` makes a row a candidate the predicate then refuses, ahead of the image row
    in the same chunk."""
    decided = _predicate_verdicts(monkeypatch)
    decoy = [json.dumps({"role": "user", "type": "image", "content": "look"})]
    assert _declares(_split([decoy, TEXT_MESSAGES_JSON, IMAGE_MESSAGES_JSON], List(Json())))
    assert decided == [False, True], "the premise: the decoy row is decided first, then the image row"


@pytest.mark.parametrize("feature", [None, Json()], ids=["string", "json"])
def test_conversation_text_with_no_image_member_is_decided_by_the_kernels_alone(monkeypatch, feature):
    """Decoding every row that opens a list costs 20 to 50 times the kernels' pass."""
    decided = _predicate_verdicts(monkeypatch)
    rows = [json.dumps(TEXT_ROW)] * 3
    prose = ["plain prose", 'see [1] and {"type": "image"} here']
    assert not _declares(_split(rows, feature))
    assert not _declares(_split(prose, feature))
    assert decided == []
    assert _declares(_split([*rows, json.dumps(IMAGE_ROW)], feature))
    assert decided == [True]


def test_quoted_image_text_in_a_prose_or_json_column_is_not_an_image_part():
    quoted = 'Describe {"type": "image", "path": "/a.png"} in words.'
    prose = _split(["plain prose", quoted])
    parts = _split([[{"role": "user", "content": [json.dumps({"type": "text", "text": quoted})]}]], PARTS_JSON_COLUMN)

    assert not _declares(prose)
    assert not _declares(parts)
    assert dataset_image_evidence(prose) is None
    assert _declares(_split(["plain prose", json.dumps(IMAGE_ROW)])), "a string column of conversation JSON is read"


def _sharded_split(tmp_path, rows: list, split: str, dp_rank: int, dp_size: int, num_shards: int) -> Dataset:
    stored = Dataset.from_dict({"conversation": rows}, features=Features({"conversation": List(Json())}))
    root = tmp_path / "sharded"
    index = shard_dataset(stored, output_dir=str(root), split_name=split, num_shards=num_shards)
    write_stamped_sidecar(str(root / split / SHARD_INDEX_FILE), index)
    return ShardedDatasetLoader(str(root), dp_rank=dp_rank, dp_size=dp_size).load_split(split)


@pytest.mark.parametrize(
    ("dp_rank", "peer", "agreed"),
    [(0, False, True), (1, False, False), (1, True, True)],
    ids=["image_past_the_shards_first_row", "text_shard", "text_shard_image_peer"],
)
def test_each_rank_reads_its_own_shard_and_takes_the_agreed_verdict(tmp_path, monkeypatch, dp_rank, peer, agreed):
    text, image = TEXT_MESSAGES_JSON, IMAGE_MESSAGES_JSON
    # Four one-row shards over two ranks: each rank concatenates two.
    shard = _sharded_split(tmp_path, [text, image, text, text], "train", dp_rank=dp_rank, dp_size=2, num_shards=4)
    held = [conversation_carries_images(row["conversation"]) for row in shard]
    assert held == ([False, True] if dp_rank == 0 else [False, False]), "the premise: the rows each shard holds"

    _fake_peer(monkeypatch, peer)
    assert _declares(DatasetDict({"train": shard})) is agreed


def test_a_starved_rank_scans_its_empty_split_without_a_fault(tmp_path):
    starved = _sharded_split(tmp_path, [IMAGE_MESSAGES_JSON] * 4, "test", dp_rank=3, dp_size=4, num_shards=2)
    assert len(starved) == 0 and starved.features["conversation"] == List(Json()), "the premise: the shard's schema"
    assert not _declares(DatasetDict({"test": starved}))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
