#!/usr/bin/env python
"""The byte alignment of a student's and a teacher's tokenization of one training row, on real tokenizers: every group
spells the same text on both sides, the closer of an open last turn and the text a normalizing teacher reads included,
the vocabulary map pairs entries of the same bytes, the map drops a row over ``max_length`` on either side and keys its
cache on the teacher, and the collator pads the teacher's columns beside the student's batch."""

import copy
import re

import pytest
from datasets import Dataset
from tokenizers import Tokenizer, decoders, models, normalizers
from transformers import AddedToken, DataCollatorForLanguageModeling, PreTrainedTokenizerFast

from halo.data.chat_render import probe_tokenizer_specials, tokenize_rendered
from halo.data.collators.factory import select_data_collator
from halo.data.collators.teacher_tokens import TeacherTokensCollator
from halo.data.pipeline.map_cache_key import map_cache_file_name
from halo.data.pipeline.rejected_rows import is_valid_example
from halo.data.pipeline.text_rows import build_chat_row_processor
from halo.data.token_alignment import (
    ALIGNED_ROW_COLUMNS,
    align_byte_spans,
    build_vocabulary_map,
    reject_tokenizer_without_byte_offsets,
    resolve_unicode_form,
    supports_byte_offsets,
    token_byte_spans,
    tokenize_aligned_training_conversation,
)
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from tests.common.models import GEMMA4_26B_A4B, GLM4_FLASH, LFM2_24B_A2B, QWEN3_0_6B
from tests.common.tiny_models import byte_fallback_tokenizer
from tests.common.tokenizers import load_cached_tokenizer

CONVERSATION = [
    {"role": "user", "content": "Say héllo 🚀 to 世界, then add 2+2."},
    {"role": "assistant", "content": "Héllo 🚀 世界! 2+2 = 4.\n\nDone."},
]
# NFC composes "u" and a combining acute into one character, and splits the composition exclusion U+09DF in two.
UNNORMALIZED_CONVERSATION = [
    {"role": "user", "content": "Bu\u0301 says \u09df, then?"},
    {"role": "assistant", "content": "Bu\u0301 \u09df and \u09df again."},
]
GLM_TERMINATORS = ("<|endoftext|>", "<|user|>", "<|observation|>")


def _eos_ids(tokenizer, names=None) -> frozenset[int]:
    return frozenset(tokenizer.convert_tokens_to_ids(list(names)) if names else {tokenizer.eos_token_id})


def _aligned_row(student, teacher, eos_names=None) -> dict[str, list[int]]:
    return tokenize_aligned_training_conversation(
        student, teacher, CONVERSATION, {}, _eos_ids(student, eos_names), conversation_field="messages"
    )


def _groups(tokenizer, ids, group_ids) -> list[list[int]]:
    return [[i for i, g in zip(ids, group_ids, strict=True) if g == group] for group in range(max(group_ids) + 1)]


def _assert_groups_spell_the_same_text(student, teacher, row, *, metaspace_as_space=False):
    """``metaspace_as_space`` reads each ``▁`` as a space on both sides, as a Gemma decoder writes it."""
    student_groups = _groups(student, row["input_ids"], row["student_group_ids"])
    teacher_groups = _groups(teacher, row["teacher_input_ids"], row["teacher_group_ids"])
    assert len(student_groups) == len(teacher_groups) > 10
    # A group may close inside a character both sides split at one byte; such groups are compared joined.
    open_student, open_teacher = [], []
    for s, t in zip(student_groups, teacher_groups, strict=True):
        assert s and t
        open_student, open_teacher = open_student + s, open_teacher + t
        student_text, teacher_text = student.decode(open_student), teacher.decode(open_teacher)
        if metaspace_as_space:
            student_text, teacher_text = student_text.replace("▁", " "), teacher_text.replace("▁", " ")
        if "\ufffd" not in student_text + teacher_text:
            assert student_text.encode() == teacher_text.encode(), (student_text, teacher_text)
            open_student, open_teacher = [], []
    assert not open_student and not open_teacher
    ungrouped = [i for i, g in zip(row["teacher_input_ids"], row["teacher_group_ids"], strict=True) if g < 0]
    assert ungrouped == ([teacher.bos_token_id] if probe_tokenizer_specials(teacher).adds_leading_bos else [])


def _glm_and_qwen():
    return load_cached_tokenizer(GLM4_FLASH), load_cached_tokenizer(QWEN3_0_6B)


def test_a_closer_the_teacher_lacks_is_one_group_of_its_plain_text():
    """GLM leaves the last turn open and the row ends on the appended <|user|>; Qwen3 reads it as plain text."""
    glm, qwen = _glm_and_qwen()
    row = _aligned_row(glm, qwen, GLM_TERMINATORS)
    assert row["input_ids"][-1] == glm.convert_tokens_to_ids("<|user|>")
    _assert_groups_spell_the_same_text(glm, qwen, row)
    last = max(row["student_group_ids"])
    closer = [i for i, g in zip(row["teacher_input_ids"], row["teacher_group_ids"], strict=True) if g == last]
    assert len(closer) > 1 and qwen.decode(closer).endswith("<|user|>")


def test_a_closer_the_teacher_holds_as_a_special_token_is_a_one_token_group():
    glm, qwen = _glm_and_qwen()
    teacher = copy.deepcopy(qwen)
    teacher.add_special_tokens({"additional_special_tokens": ["<|user|>"]})
    row = _aligned_row(glm, teacher, GLM_TERMINATORS)
    _assert_groups_spell_the_same_text(glm, teacher, row)
    assert row["teacher_input_ids"][-1] == teacher.convert_tokens_to_ids("<|user|>")
    assert row["teacher_group_ids"].count(row["teacher_group_ids"][-1]) == 1
    assert row["student_group_ids"].count(row["student_group_ids"][-1]) == 1


def test_two_chatml_tokenizers_align_their_shared_markers_one_to_one():
    qwen, lfm2 = load_cached_tokenizer(QWEN3_0_6B), load_cached_tokenizer(LFM2_24B_A2B)
    row = _aligned_row(qwen, lfm2)
    _assert_groups_spell_the_same_text(qwen, lfm2, row)
    im_end = qwen.convert_tokens_to_ids("<|im_end|>")
    for position in [i for i, token in enumerate(row["input_ids"]) if token == im_end]:
        group = row["student_group_ids"][position]
        assert row["student_group_ids"].count(group) == 1
        assert [i for i, g in zip(row["teacher_input_ids"], row["teacher_group_ids"], strict=True) if g == group] == [
            lfm2.convert_tokens_to_ids("<|im_end|>")
        ]


def test_a_post_processor_bos_spans_the_rendered_bos_text_it_replaced():
    lfm2 = load_cached_tokenizer(LFM2_24B_A2B)
    assert probe_tokenizer_specials(lfm2).adds_leading_bos
    text = lfm2.apply_chat_template(CONVERSATION, tokenize=False)
    assert text.startswith(lfm2.bos_token)
    encoded = tokenize_rendered(lfm2, text, return_offsets_mapping=True)
    assert encoded["input_ids"][0] == lfm2.bos_token_id
    assert encoded["offset_mapping"][0] == (0, len(lfm2.bos_token))
    spans = token_byte_spans(lfm2, encoded["input_ids"], encoded["offset_mapping"], text)
    assert spans[0] == (0, len(lfm2.bos_token)) and spans[-1][1] == len(text.encode())


def test_a_teacher_that_normalizes_unicode_reads_the_text_the_student_trains_on():
    lfm2, qwen = load_cached_tokenizer(LFM2_24B_A2B), load_cached_tokenizer(QWEN3_0_6B)
    assert resolve_unicode_form(lfm2, qwen) == resolve_unicode_form(qwen, lfm2) == "NFC"
    row = tokenize_aligned_training_conversation(
        lfm2, qwen, UNNORMALIZED_CONVERSATION, {}, _eos_ids(lfm2), conversation_field="messages"
    )
    text = lfm2.decode(row["input_ids"])
    assert "u\u0301" not in text and "\u09df" not in text
    assert text.count("\u00fa") == 2 and text.count("\u09af\u09bc") == 3
    _assert_groups_spell_the_same_text(lfm2, qwen, row)


def test_tokenizers_that_normalize_to_different_forms_are_refused():
    lfm2, qwen = load_cached_tokenizer(LFM2_24B_A2B), load_cached_tokenizer(QWEN3_0_6B)
    assert resolve_unicode_form(lfm2, lfm2) is None
    nfd = copy.deepcopy(qwen)
    nfd.backend_tokenizer.normalizer = normalizers.NFD()
    with pytest.raises(ValueError, match=r"different forms \['NFC', 'NFD'\]"):
        resolve_unicode_form(qwen, nfd)


@pytest.mark.parametrize("form", ["NFKC", "NFKD"])
def test_a_compatibility_unicode_form_is_refused_on_either_side(form):
    """A compatibility form folds characters into others ('x²' into 'x2'), so the student would train on folded text."""
    lfm2, qwen = load_cached_tokenizer(LFM2_24B_A2B), load_cached_tokenizer(QWEN3_0_6B)
    folding = copy.deepcopy(qwen)
    folding.backend_tokenizer.normalizer = normalizers.Sequence([getattr(normalizers, form)()])
    for student, teacher, role in ((lfm2, folding, "teacher"), (folding, lfm2, "student")):
        with pytest.raises(
            ValueError, match=rf"The {role} tokenizer '{re.escape(QWEN3_0_6B)}' normalizes Unicode to {form}, a compat"
        ):
            resolve_unicode_form(student, teacher)


def test_a_normalizer_that_changes_bytes_beyond_a_unicode_form_is_refused():
    lfm2, qwen = load_cached_tokenizer(LFM2_24B_A2B), load_cached_tokenizer(QWEN3_0_6B)
    lowercase = copy.deepcopy(qwen)
    lowercase.backend_tokenizer.normalizer = normalizers.Sequence([normalizers.NFC(), normalizers.Lowercase()])
    assert resolve_unicode_form(lfm2, lowercase) == "NFC"
    text = "<|im_start|>Say"
    encoded = lowercase(text, return_offsets_mapping=True)
    assert lowercase.convert_ids_to_tokens(encoded["input_ids"]) == ["<|im_start|>", "say"]
    with pytest.raises(ValueError, match=r"Token 1 \('say'\) spells b'say' where the text holds b'Say'"):
        token_byte_spans(lowercase, encoded["input_ids"], encoded["offset_mapping"], text)
    with pytest.raises(ValueError, match="normalizer changes the text's bytes beyond a Unicode form"):
        _aligned_row(lfm2, lowercase)
    gemma = copy.deepcopy(load_cached_tokenizer(GEMMA4_26B_A4B))
    gemma.backend_tokenizer.normalizer = normalizers.Sequence(
        [gemma.backend_tokenizer.normalizer, normalizers.Lowercase()]
    )
    text = "Say ▁"
    encoded = gemma(text, return_offsets_mapping=True, add_special_tokens=False)
    with pytest.raises(ValueError, match=r"Token 0 \('say'\) spells b'say' where the text holds b'Say'"):
        token_byte_spans(gemma, encoded["input_ids"], encoded["offset_mapping"], text)


def test_a_tokenization_that_leaves_text_uncovered_is_refused():
    qwen = load_cached_tokenizer(QWEN3_0_6B)
    text = "one two three"
    encoded = qwen(text, return_offsets_mapping=True)
    trimmed = [(start + 1, end) if start else (start, end) for start, end in encoded["offset_mapping"]]
    with pytest.raises(ValueError, match="cover the text's bytes only up to byte 3 of 13"):
        token_byte_spans(qwen, encoded["input_ids"], trimmed, text)


def test_offsets_no_cut_makes_monotonic_are_refused():
    qwen = load_cached_tokenizer(QWEN3_0_6B)
    ids = qwen.convert_tokens_to_ids(["a", "b"])
    with pytest.raises(ValueError, match=r"Token 1 \('b'\) spans bytes \[0, 1\) behind the previous token's end at 1"):
        token_byte_spans(qwen, ids, [(0, 2), (0, 1)], "ab")


def test_groups_close_where_both_sides_end_on_one_byte_and_zero_width_tokens_join_none():
    student = [(0, 0), (0, 2), (2, 3), (3, 6), (6, 6)]
    teacher = [(0, 1), (1, 3), (3, 4), (4, 6)]
    assert align_byte_spans(student, teacher) == ([-1, 0, 0, 1, -1], [0, 0, 1, 1])


def test_the_vocabulary_map_pairs_entries_of_the_same_bytes_and_leaves_special_tokens_out():
    glm, qwen = _glm_and_qwen()
    student_ids, teacher_ids = build_vocabulary_map(qwen, glm)
    assert len(student_ids) == len(set(student_ids)) == len(set(teacher_ids)) > 50_000
    assert teacher_ids == sorted(teacher_ids)
    for student_id, teacher_id in list(zip(student_ids, teacher_ids, strict=True))[::997]:
        assert qwen.decode([student_id]).encode() == glm.decode([teacher_id]).encode()
    assert qwen.convert_tokens_to_ids("Ġthe") in student_ids
    assert qwen.convert_tokens_to_ids("<|endoftext|>") not in student_ids
    assert glm.convert_tokens_to_ids("<|endoftext|>") not in teacher_ids


def test_a_byte_fallback_student_aligns_with_a_byte_level_teacher():
    """Gemma 4 spells a space as ``▁`` and U+13000 and U+2A6D6, which its vocabulary lacks, as ``<0xXX>`` pieces."""
    gemma, qwen = load_cached_tokenizer(GEMMA4_26B_A4B), load_cached_tokenizer(QWEN3_0_6B)
    assert supports_byte_offsets(gemma) and not supports_byte_offsets(
        byte_fallback_tokenizer(decoders.Strip(" ", 1, 0))
    )
    conversation = [
        {"role": "user", "content": "Read \U00013000 and \U0002a6d6 aloud."},
        {"role": "assistant", "content": "\U00013000 \U0002a6d6: two signs, then 🚀."},
    ]
    row = tokenize_aligned_training_conversation(
        gemma, qwen, conversation, {}, _eos_ids(gemma), conversation_field="messages"
    )
    assert sum(piece.startswith("<0x") for piece in gemma.convert_ids_to_tokens(row["input_ids"])) == 16
    _assert_groups_spell_the_same_text(gemma, qwen, row)
    student_ids, teacher_ids = build_vocabulary_map(gemma, qwen)
    pairs = dict(zip(teacher_ids, student_ids, strict=True))
    assert pairs[qwen.convert_tokens_to_ids("Ġthe")] == gemma.convert_tokens_to_ids("▁the")
    assert gemma.convert_tokens_to_ids("<0xF0>") not in student_ids
    for teacher_id, student_id in list(pairs.items())[::997]:
        assert gemma.decode([student_id]).encode() == qwen.decode([teacher_id]).encode()


def test_an_added_token_the_decoder_rewrites_is_left_out_of_the_vocabulary_map():
    """Gemma 4's added ``▁zqxj`` matches the text ``▁zqxj`` but decodes as `` zqxj``, Qwen3's the same content decodes
    as itself; an added token the decoder keeps pairs as before."""
    gemma, qwen = load_cached_tokenizer(GEMMA4_26B_A4B), load_cached_tokenizer(QWEN3_0_6B)
    for tokenizer in (gemma, qwen):
        tokenizer.add_tokens([AddedToken("▁zqxj", normalized=False), AddedToken("<zqxj>", normalized=False)])
    assert gemma.decode(gemma.convert_tokens_to_ids(["▁zqxj"])) == " zqxj"
    assert qwen.decode(qwen.convert_tokens_to_ids(["▁zqxj"])) == "▁zqxj"
    student_ids, teacher_ids = build_vocabulary_map(gemma, qwen)
    pairs = dict(zip(teacher_ids, student_ids, strict=True))
    assert gemma.convert_tokens_to_ids("▁zqxj") not in student_ids
    assert qwen.convert_tokens_to_ids("▁zqxj") not in teacher_ids
    assert pairs[qwen.convert_tokens_to_ids("<zqxj>")] == gemma.convert_tokens_to_ids("<zqxj>")


def test_bytes_two_entries_of_one_vocabulary_spell_are_left_out_of_the_vocabulary_map():
    """The student's piece ``▁a`` and its added token `` a`` both spell `` a``, so neither names one entry to pair
    with the teacher's ``▁a``; ``a``, spelled once on each side, pairs."""

    def tokenizer(vocab: dict[str, int]) -> PreTrainedTokenizerFast:
        return PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.BPE(vocab=vocab, merges=[])))

    student = tokenizer({"a": 0, "▁a": 1})
    student.add_tokens([AddedToken(" a", normalized=False)])
    teacher = tokenizer({"▁a": 0, "a": 1})
    assert build_vocabulary_map(student, teacher) == ([0], [1])


def test_vocabularies_that_spell_no_entry_alike_are_refused():
    def one_entry(piece: str) -> PreTrainedTokenizerFast:
        return PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.BPE(vocab={piece: 0}, merges=[])))

    with pytest.raises(
        ValueError, match="spell no entry with the same bytes, so distill_loss: uld_hybrid has no matched entry"
    ):
        build_vocabulary_map(one_entry("a"), one_entry("b"))


@pytest.mark.parametrize("gemma_side", ["teacher", "student"])
def test_a_byte_fallback_token_spells_a_literal_metaspace_as_its_normalizer_writes_it(gemma_side):
    """Gemma 4's normalizer writes each space as ``▁``, so its one piece ``▁▁▁▁`` spells the text's ``"  ▁ "``."""
    gemma, qwen = load_cached_tokenizer(GEMMA4_26B_A4B), load_cached_tokenizer(QWEN3_0_6B)
    student, teacher = (qwen, gemma) if gemma_side == "teacher" else (gemma, qwen)
    conversation = [
        {"role": "user", "content": "Plot the trend."},
        {"role": "assistant", "content": "trend: ▁▂▃ up  ▁ flat"},
    ]
    row = tokenize_aligned_training_conversation(
        student, teacher, conversation, {}, _eos_ids(student), conversation_field="messages"
    )
    _assert_groups_spell_the_same_text(student, teacher, row, metaspace_as_space=True)
    columns = {"student": ("input_ids", "student_group_ids"), "teacher": ("teacher_input_ids", "teacher_group_ids")}
    gemma_ids, gemma_groups = (row[name] for name in columns[gemma_side])
    qwen_ids, qwen_groups = (row[name] for name in columns["student" if gemma_side == "teacher" else "teacher"])
    group = gemma_groups[gemma.convert_ids_to_tokens(gemma_ids).index("▁▁▁▁")]
    gemma_pieces = "".join(
        gemma.convert_ids_to_tokens([i for i, g in zip(gemma_ids, gemma_groups, strict=True) if g == group])
    )
    qwen_text = qwen.decode([i for i, g in zip(qwen_ids, qwen_groups, strict=True) if g == group])
    assert "  ▁ " in qwen_text and gemma_pieces == qwen_text.replace(" ", "▁")


def test_a_tokenizer_whose_decoder_strips_the_leading_space_is_refused():
    with pytest.raises(ValueError, match="teacher tokenizer 'org/byte-fallback' is not a fast ByteLevel BPE"):
        reject_tokenizer_without_byte_offsets(byte_fallback_tokenizer(decoders.Strip(" ", 1, 0)), "teacher")
    reject_tokenizer_without_byte_offsets(load_cached_tokenizer(QWEN3_0_6B), "teacher")


def _processor(student, teacher, max_length):
    return build_chat_row_processor(
        student, max_length, "messages", eos_token_ids=_eos_ids(student), teacher_tokenizer=teacher
    )


def test_a_row_over_max_length_on_the_teacher_side_alone_is_dropped():
    qwen, glm = load_cached_tokenizer(QWEN3_0_6B), load_cached_tokenizer(GLM4_FLASH)
    row = _processor(qwen, glm, 4096)({"messages": CONVERSATION})
    student_length, teacher_length = len(row["input_ids"]), len(row["teacher_input_ids"])
    assert student_length < teacher_length
    kept = _processor(qwen, glm, teacher_length)({"messages": CONVERSATION})
    assert is_valid_example(kept) and {k: list(v) for k, v in kept.items()} == {k: list(v) for k, v in row.items()}
    dropped = _processor(qwen, glm, teacher_length - 1)({"messages": CONVERSATION})
    assert not is_valid_example(dropped)
    assert set(ALIGNED_ROW_COLUMNS) <= set(dropped), "a rejected row must carry every column the map writes"


def test_the_map_stores_the_teacher_s_columns_at_the_width_of_input_ids():
    """A rejected row first, so the width cannot come from a kept row alone."""
    qwen, glm = load_cached_tokenizer(QWEN3_0_6B), load_cached_tokenizer(GLM4_FLASH)
    short = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello there."}]
    max_length = len(_processor(qwen, glm, 4096)({"messages": short})["teacher_input_ids"])
    mapped = Dataset.from_dict({"messages": [CONVERSATION, short]}).map(
        _processor(qwen, glm, max_length), remove_columns=["messages"]
    )
    assert [is_valid_example(row) for row in mapped] == [False, True]
    assert {mapped.features[name].feature.dtype for name in ("input_ids", *ALIGNED_ROW_COLUMNS)} == {"int32"}


def test_the_teacher_tokenizer_keys_the_map_cache():
    qwen, glm, lfm2 = (load_cached_tokenizer(name) for name in (QWEN3_0_6B, GLM4_FLASH, LFM2_24B_A2B))
    names = {
        map_cache_file_name("map", _processor(qwen, teacher, 512), Dataset.from_dict({"value": [0]}), "tokenize", {})
        for teacher in (None, glm, lfm2, copy.deepcopy(glm))
    }
    assert len(names) == 3, "the two GLM copies must share a key, and each other teacher must have its own"


def _collated(padding_side: str, pad_to_multiple_of: int | None, completions_only: bool):
    qwen, glm = load_cached_tokenizer(QWEN3_0_6B), load_cached_tokenizer(GLM4_FLASH)
    tokenizer = copy.deepcopy(qwen)
    tokenizer.padding_side = padding_side
    short = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello there."}]
    rows = [_processor(qwen, glm, 4096)({"messages": messages}) for messages in (CONVERSATION, short)]
    if completions_only:
        inner = select_data_collator(
            tokenizer,
            train_on_completions_only=True,
            assistant_message_template="<|im_start|>assistant\n",
            pad_to_multiple_of=pad_to_multiple_of,
        )
    else:
        inner = DataCollatorForLanguageModeling(tokenizer, mlm=False, pad_to_multiple_of=pad_to_multiple_of)
    return rows, TeacherTokensCollator(inner)(rows)


@pytest.mark.parametrize(
    ("padding_side", "multiple", "completions_only"),
    [("right", None, False), ("left", None, False), ("left", 64, False), ("right", 64, True)],
    ids=["right", "left", "left-multiple-64", "completions-only"],
)
def test_the_collator_places_each_side_s_group_ids_beside_its_tokens(padding_side, multiple, completions_only):
    rows, batch = _collated(padding_side, multiple, completions_only)
    supervised = (batch["labels"] != LABEL_IGNORE_INDEX).sum(-1)
    assert (supervised < batch["attention_mask"].sum(-1)).all() == completions_only
    for index, row in enumerate(rows):
        attended = batch["attention_mask"][index].bool()
        assert batch["input_ids"][index][attended].tolist() == row["input_ids"]
        assert batch["student_group_ids"][index][attended].tolist() == row["student_group_ids"].tolist()
        assert (batch["student_group_ids"][index][~attended] == -1).all()
        length = len(row["teacher_input_ids"])
        assert batch["teacher_input_ids"][index, :length].tolist() == row["teacher_input_ids"].tolist()
        assert batch["teacher_attention_mask"][index].tolist() == [1] * length + [0] * (
            batch["teacher_input_ids"].size(1) - length
        )
        assert batch["teacher_group_ids"][index, :length].tolist() == row["teacher_group_ids"].tolist()
        assert (batch["teacher_group_ids"][index, length:] == -1).all()


def test_the_collator_refuses_rows_mapped_without_the_teacher():
    qwen = load_cached_tokenizer(QWEN3_0_6B)
    collator = TeacherTokensCollator(DataCollatorForLanguageModeling(qwen, mlm=False))
    with pytest.raises(ValueError, match=r"lack \['teacher_input_ids', 'student_group_ids', 'teacher_group_ids'\]"):
        collator([{"input_ids": [1, 2], "attention_mask": [1, 1]}])


def test_the_collator_refuses_a_student_batch_it_cannot_place_the_group_ids_in():
    qwen, glm = load_cached_tokenizer(QWEN3_0_6B), load_cached_tokenizer(GLM4_FLASH)
    row = _processor(qwen, glm, 4096)({"messages": CONVERSATION})
    inner = DataCollatorForLanguageModeling(qwen, mlm=False)
    without_mask = TeacherTokensCollator(lambda rows: {k: v for k, v in inner(rows).items() if k != "attention_mask"})
    with pytest.raises(ValueError, match="returned no attention_mask"):
        without_mask([row])
    shortened = TeacherTokensCollator(lambda rows: inner([{**rows[0], "input_ids": rows[0]["input_ids"][:-1]}]))
    with pytest.raises(ValueError, match="carries \\d+ student group ids: the student's collator changed its tokens"):
        shortened([{k: v for k, v in row.items() if k != "attention_mask"}])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
