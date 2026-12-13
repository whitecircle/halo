"""Two tokenizations of one text aligned by UTF-8 bytes, for distilling a student from a teacher of another tokenizer:
each token's byte span, the groups of tokens whose spans close at the same byte on both sides, and the vocabulary
entries both tokenizers spell with the same bytes. The span rules follow TRL's GOLD
(``trl.experimental.utils``, TRL 1.17 and later), so Halo and GOLD align a pair the same way."""

import re
from collections.abc import Sequence
from typing import Any

from tokenizers.models import BPE
from transformers import PreTrainedTokenizerBase
from transformers.convert_slow_tokenizer import bytes_to_unicode

from halo.data.chat_render import tokenize_rendered, tokenize_training_conversation

# The columns a teacher-aligned row adds beside the student's: the teacher's ids for the text the student's ids spell,
# and each side's group index per token, -1 for a token in no group.
ALIGNED_ROW_COLUMNS = ("teacher_input_ids", "student_group_ids", "teacher_group_ids")
_BYTE_LEVEL_DECODER = {char: byte for byte, char in bytes_to_unicode().items()}
_BYTE_FALLBACK_SPACE = "▁"
_BYTE_FALLBACK_PIECE = re.compile(r"<0x([0-9A-Fa-f]{2})>")
_UNICODE_FORM = re.compile(r"\b(NFK?[CD])\(\)")


def _is_byte_level(backend) -> bool:
    """Whether ``backend``'s pieces spell bytes one character each (ByteLevel BPE: Llama 3, Qwen, LFM2)."""
    return "ByteLevel" in repr(backend.pre_tokenizer) or "ByteLevel" in repr(backend.decoder)


def supports_byte_offsets(tokenizer: PreTrainedTokenizerBase) -> bool:
    """Whether a byte span can be read off each token of ``tokenizer``: a fast ByteLevel BPE, or a byte-fallback BPE
    (Gemma) whose decoder keeps the leading space. A ``Strip`` decoder (Llama 2, Mistral v0.1) drops it, so its pieces
    would not spell the text."""
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        return False
    if _is_byte_level(backend):
        return True
    return (
        isinstance(backend.model, BPE) and bool(backend.model.byte_fallback) and "Strip" not in repr(backend.decoder)
    )


def reject_tokenizer_without_byte_offsets(tokenizer: PreTrainedTokenizerBase, role: str) -> None:
    """Refuse a ``role`` tokenizer whose tokens carry no byte span (:func:`supports_byte_offsets`). Reads the tokenizer
    files only, so every rank reaches the same verdict."""
    if not supports_byte_offsets(tokenizer):
        raise ValueError(
            f"The {role} tokenizer {getattr(tokenizer, 'name_or_path', type(tokenizer).__name__)!r} is not a fast "
            f"ByteLevel BPE or byte-fallback BPE tokenizer whose decoder keeps the leading space, so its tokens carry "
            f"no byte span to align the two models by. A slow tokenizer and a Strip decoder (Llama 2, Mistral v0.1) "
            f"are refused; use a teacher and student whose fast tokenizers are ByteLevel BPE, or byte-fallback BPE "
            f"(Gemma 4)."
        )


def resolve_unicode_form(tokenizer: PreTrainedTokenizerBase, teacher_tokenizer: PreTrainedTokenizerBase) -> str | None:
    """The Unicode normalization form (``NFC`` or ``NFD``) either tokenizer's normalizer applies, or ``None``. Such a
    tokenizer reads the normalized text, so its tokens spell bytes the raw text lacks wherever the form changes it
    (Qwen's NFC on a combining accent). Raises where either applies a compatibility form (``NFKC``, ``NFKD``) or the
    two apply different forms. Reads the tokenizer files only, so every rank reaches the same verdict."""
    forms = set()
    for role, role_tokenizer in (("student", tokenizer), ("teacher", teacher_tokenizer)):
        for form in _UNICODE_FORM.findall(repr(role_tokenizer.backend_tokenizer.normalizer)):
            if form.startswith("NFK"):
                raise ValueError(
                    f"The {role} tokenizer {getattr(role_tokenizer, 'name_or_path', type(role_tokenizer).__name__)!r} "
                    f"normalizes Unicode to {form}, a compatibility form that folds characters into others ('x²' "
                    f"into 'x2'), so the student would train on the folded render and a special token holding such a "
                    f"character would no longer match its text. Use a {role} whose tokenizer applies NFC, NFD or no "
                    f"Unicode form."
                )
            forms.add(form)
    if len(forms) > 1:
        raise ValueError(
            f"The student and teacher tokenizers normalize Unicode to different forms {sorted(forms)}, so no one text "
            f"reads the same bytes on both sides for a byte alignment. Use a teacher and student whose tokenizers "
            f"apply the same form, or none."
        )
    return next(iter(forms), None)


def _piece_bytes(piece: str, byte_level: bool) -> bytes | None:
    """The bytes a piece spells: a ByteLevel piece through the byte alphabet, ``None`` for a character outside it (an
    added token's own text); a byte-fallback piece as ``<0xXX>`` (one byte) or UTF-8 text with ``▁`` for a space."""
    if byte_level:
        decoded = [_BYTE_LEVEL_DECODER.get(char) for char in piece]
        return None if None in decoded else bytes(decoded)
    byte_piece = _BYTE_FALLBACK_PIECE.fullmatch(piece)
    if byte_piece:
        return bytes.fromhex(byte_piece[1])
    return piece.replace(_BYTE_FALLBACK_SPACE, " ").encode("utf-8")


def _spelled_bytes(piece: str, byte_level: bool, text_bytes: bytes, start: int) -> bytes | None:
    """The bytes ``piece`` spells from ``start`` (:func:`_piece_bytes`), its leading space dropped where the text has
    none there."""
    spelled = _piece_bytes(piece, byte_level)
    if spelled and spelled[:1] == b" " and text_bytes[start : start + 1] != b" ":
        return spelled[1:]
    return spelled


def _split_shared_spans(spans: list[tuple[int, int]], pieces: list[str], byte_level: bool) -> list[tuple[int, int]]:
    """A run of tokens reporting one span is one character split across them (a byte-fallback emoji, a ByteLevel CJK
    character): each takes its own bytes of it, where their lengths add up to the span."""
    split = list(spans)
    i = 0
    while i < len(spans):
        j = i + 1
        while j < len(spans) and spans[j] == spans[i]:
            j += 1
        start, end = spans[i]
        spelled = [_piece_bytes(piece, byte_level) for piece in pieces[i:j]]
        if j - i > 1 and None not in spelled and sum(map(len, spelled)) == end - start:
            for index, piece_bytes in enumerate(spelled, start=i):
                split[index] = (start, start + len(piece_bytes))
                start += len(piece_bytes)
        i = j
    return split


def _normalized_byte_spans(
    spans: list[tuple[int, int]], pieces: list[str], text_bytes: bytes, byte_level: bool
) -> list[tuple[int, int]]:
    """Monotonic byte spans: shared spans split, and a ByteLevel piece that overlaps its neighbour cut to its own
    bytes. Raises where no cut makes them monotonic."""
    spans = _split_shared_spans(spans, pieces, byte_level)
    normalized = []
    cursor = 0
    for index, (start, end) in enumerate(spans):
        if start == end:
            normalized.append((cursor, cursor))
            continue
        spelled = _spelled_bytes(pieces[index], byte_level, text_bytes, start) if byte_level else None
        piece_length = None if spelled is None else len(spelled)
        next_start = spans[index + 1][0] if index + 1 < len(spans) else None
        overlaps = start < cursor or (next_start is not None and next_start < end)
        if piece_length is not None and (overlaps or piece_length == end - start):
            candidate = max(start, cursor)
            if candidate + piece_length <= end:
                start, end = candidate, candidate + piece_length
        if start < cursor or end < start:
            raise ValueError(
                f"Token {index} ({pieces[index]!r}) spans bytes [{start}, {end}) behind the previous token's end at "
                f"{cursor}, so the tokenizer's offsets cannot be made monotonic for a byte alignment."
            )
        normalized.append((start, end))
        cursor = end
    return normalized


def token_byte_spans(
    tokenizer: PreTrainedTokenizerBase, input_ids: Sequence[int], char_spans: Sequence[Sequence[int]], text: str
) -> list[tuple[int, int]]:
    """Each token's ``[start, end)`` UTF-8 byte span in ``text`` from its character span, a zero-width token at
    ``(cursor, cursor)``. Raises unless the tokens of nonzero width cover ``text``'s bytes in order, with no gap and no
    overlap, and each spells the bytes of its span: a trimmed offset (``trim_offsets``) or a normalizer that moves
    characters would leave text in no group, and offsets map a normalizer's changed bytes (lowercase) back to the
    text, so only the spelling shows them. A byte-fallback piece may instead be its span with each space written as
    ``▁``, as the normalizer writes it, since a ``▁`` the text holds stays ``▁`` there."""
    char_to_byte = [0]
    for char in text:
        char_to_byte.append(char_to_byte[-1] + len(char.encode("utf-8")))
    text_bytes = text.encode("utf-8")
    name = getattr(tokenizer, "name_or_path", type(tokenizer).__name__)
    pieces = tokenizer.convert_ids_to_tokens(list(input_ids))
    byte_level = _is_byte_level(tokenizer.backend_tokenizer)
    spans = [(char_to_byte[start], char_to_byte[end]) for start, end in char_spans]
    spans = _normalized_byte_spans(spans, pieces, text_bytes, byte_level)
    covered = 0
    for start, end in spans:
        if end > start:
            if start != covered:
                break
            covered = end
    else:
        if covered == len(text_bytes):
            for index, (start, end) in enumerate(spans):
                held = text_bytes[start:end]
                spelled = _spelled_bytes(pieces[index], byte_level, text_bytes, start)
                piece = pieces[index].encode("utf-8")
                as_piece = held if byte_level else held.replace(b" ", _BYTE_FALLBACK_SPACE.encode("utf-8"))
                if end > start and held != spelled and piece not in (held, as_piece):
                    raise ValueError(
                        f"Token {index} ({pieces[index]!r}) spells {spelled!r} where the text holds {held!r}: the "
                        f"{name!r} normalizer changes the text's bytes beyond a Unicode form (lowercase, stripped "
                        f"accents), so its tokens would pair with other bytes. Use a tokenizer whose normalizer keeps "
                        f"the text's bytes or applies only NFC or NFD."
                    )
            return spans
    raise ValueError(
        f"The {name!r} tokens cover the text's bytes only up to byte {covered} of {len(text_bytes)} before a gap or an "
        f"overlap ({text_bytes[covered : covered + 24]!r} onward), so that text would sit in no aligned group. Its "
        f"offsets are trimmed or normalized away from the text; use a tokenizer whose offsets map one-to-one to the "
        f"text."
    )


def align_byte_spans(
    student_spans: Sequence[tuple[int, int]], teacher_spans: Sequence[tuple[int, int]]
) -> tuple[list[int], list[int]]:
    """``(student_group_ids, teacher_group_ids)``: a group closes wherever both sides have a token boundary at the same
    byte, numbered from 0 in text order; a zero-width token is in no group, ``-1``. Both sides must cover the same
    bytes (:func:`token_byte_spans`)."""
    student_groups = [-1] * len(student_spans)
    teacher_groups = [-1] * len(teacher_spans)
    student = [index for index, (start, end) in enumerate(student_spans) if end > start]
    teacher = [index for index, (start, end) in enumerate(teacher_spans) if end > start]
    s = t = group = 0
    while s < len(student) and t < len(teacher):
        student_groups[student[s]] = teacher_groups[teacher[t]] = group
        student_end, teacher_end = student_spans[student[s]][1], teacher_spans[teacher[t]][1]
        if student_end <= teacher_end:
            s += 1
        if teacher_end <= student_end:
            t += 1
        if student_end == teacher_end:
            group += 1
    if s < len(student) or t < len(teacher):
        raise ValueError("The two tokenizations cover different bytes, so their last tokens close no common group.")
    return student_groups, teacher_groups


def _vocabulary_bytes(tokenizer: PreTrainedTokenizerBase) -> dict[bytes, int]:
    """Each vocabulary entry's bytes, keyed to its id: a ByteLevel piece through the byte alphabet, a byte-fallback piece
    with ``▁`` for a space, an added token as its content. A special token, a ``<0xXX>`` byte piece, an added token
    whose content the decoder rewrites (it matches its content but decodes as other text) and bytes two entries spell
    are left out, so every key names one entry."""
    byte_level = _is_byte_level(tokenizer.backend_tokenizer)
    decoder = tokenizer.backend_tokenizer.decoder
    added = tokenizer.added_tokens_decoder
    spelled: dict[bytes, int] = {}
    repeated: set[bytes] = set()
    for piece, token_id in tokenizer.get_vocab().items():
        if token_id in added:
            content = added[token_id].content
            if added[token_id].special or (decoder is not None and decoder.decode([content]) != content):
                continue
            text = content.encode("utf-8")
        elif not byte_level and _BYTE_FALLBACK_PIECE.fullmatch(piece):
            continue
        else:
            text = _piece_bytes(piece, byte_level)
            if text is None:
                continue
        if text in spelled:
            repeated.add(text)
        spelled[text] = token_id
    return {text: token_id for text, token_id in spelled.items() if text not in repeated}


def build_vocabulary_map(
    tokenizer: PreTrainedTokenizerBase, teacher_tokenizer: PreTrainedTokenizerBase
) -> tuple[list[int], list[int]]:
    """``(student_ids, teacher_ids)``, the pairs of entries the two vocabularies spell with the same bytes, in teacher-id
    order. Raises where they share none, as a hybrid loss would then compare nothing entry by entry."""
    student = _vocabulary_bytes(tokenizer)
    teacher = _vocabulary_bytes(teacher_tokenizer)
    pairs = sorted((teacher_id, student[text]) for text, teacher_id in teacher.items() if text in student)
    if not pairs:
        raise ValueError(
            "The student and teacher vocabularies spell no entry with the same bytes, so distill_loss: uld_hybrid "
            "has no matched entry to compare. Use distill_loss: uld."
        )
    return [student_id for _, student_id in pairs], [teacher_id for teacher_id, _ in pairs]


def tokenize_aligned_training_conversation(
    tokenizer: PreTrainedTokenizerBase,
    teacher_tokenizer: PreTrainedTokenizerBase,
    conversation: list[dict[str, Any]],
    row: dict[str, Any],
    eos_token_ids: frozenset[int],
    **render_kwargs,
) -> dict[str, list[int]]:
    """The student's training row (:func:`~halo.data.chat_render.tokenize_training_conversation`) plus
    :data:`ALIGNED_ROW_COLUMNS`. The teacher tokenizes the text the student's ids spell, the closer of an open last turn
    included, so it reads the student's chat markup as plain text unless its own vocabulary holds the same marker. The
    render is first normalized to the form either tokenizer applies (:func:`resolve_unicode_form`)."""
    encoded, text = tokenize_training_conversation(
        tokenizer,
        conversation,
        row,
        eos_token_ids,
        return_offsets_mapping=True,
        unicode_form=resolve_unicode_form(tokenizer, teacher_tokenizer),
        **render_kwargs,
    )
    teacher = tokenize_rendered(teacher_tokenizer, text, truncation=False, padding=False, return_offsets_mapping=True)
    student_ids, teacher_ids = list(encoded["input_ids"]), list(teacher["input_ids"])
    student_groups, teacher_groups = align_byte_spans(
        token_byte_spans(tokenizer, student_ids, encoded["offset_mapping"], text),
        token_byte_spans(teacher_tokenizer, teacher_ids, teacher["offset_mapping"], text),
    )
    return {
        **{name: list(column) for name, column in encoded.items() if name != "offset_mapping"},
        "teacher_input_ids": teacher_ids,
        "student_group_ids": student_groups,
        "teacher_group_ids": teacher_groups,
    }
