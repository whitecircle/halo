#!/usr/bin/env python
"""The digest of a mapped image row changes with everything its collator reads: the tokens it renders to, the images'
files and the processor's settings. It holds still where the same content is stored another way."""

import pytest
from tokenizers.pre_tokenizers import WhitespaceSplit

from halo.data.vlm_render import apply_image_pixel_bounds
from halo.data.vlm_row_digest import IMAGE_ROWS_DIGEST, PROCESSOR_DIGEST, VLMRowDigests
from tests.common.tiny_image_rows import image_rows, png_bytes, sized_image_processor, stored
from tests.common.tiny_processors import tiny_audio_row, tiny_processor

QUESTION, ANSWER = "Describe the image .", "A square of noise ."
EOS = frozenset({1})


def _digests(processor) -> VLMRowDigests:
    return VLMRowDigests(processor, processor.tokenizer, EOS)


def _one_row(*images: dict, question: str = QUESTION):
    return image_rows((question, ANSWER, images))


def _row_digest(processor, rows) -> bytes:
    (digest,) = _digests(processor).row_digests(rows)
    return digest


def test_rows_of_other_images_image_orders_or_questions_get_other_digests():
    processor = sized_image_processor()
    first, second = stored(png_bytes(0)), stored(png_bytes(1))
    rows = [
        _one_row(first),
        _one_row(second),
        _one_row(first, second),
        _one_row(second, first),
        _one_row(first, question="Describe the noise ."),
    ]
    assert len({_row_digest(processor, row) for row in rows}) == len(rows)
    assert _row_digest(processor, rows[0]) == _row_digest(processor, _one_row(stored(png_bytes(0))))


def test_a_template_edit_of_one_prompt_token_changes_the_rows_and_not_the_processor():
    rows = _one_row(stored(png_bytes(0)))
    processor, edited = sized_image_processor(), sized_image_processor()
    edited.chat_template = "of " + edited.chat_template
    processor.chat_template = "the " + processor.chat_template
    scored, changed = _digests(processor).split_digests(rows), _digests(edited).split_digests(rows)
    assert scored[IMAGE_ROWS_DIGEST] != changed[IMAGE_ROWS_DIGEST]
    assert scored[PROCESSOR_DIGEST] == changed[PROCESSOR_DIGEST]


@pytest.mark.parametrize(
    ("column", "values"),
    [("tools_json", ['[{"name": "noise"}]', '[{"name": "square"}]']), ("reasoning_effort", ["noise", "square"])],
)
def test_rows_that_differ_only_in_a_template_column_get_other_digests(column, values):
    processor = sized_image_processor()
    processor.chat_template = (
        "{% if tools %}{{ tools[0]['name'] }} {% endif %}{{ reasoning_effort | default('') }} "
        + processor.chat_template
    )
    row = _one_row(stored(png_bytes(0)))
    rows = [row.map(lambda _, value=value: {column: value}, features=row.features) for value in values]
    assert _row_digest(processor, rows[0]) != _row_digest(processor, rows[1])


def test_a_tokenizer_of_the_same_vocabulary_that_splits_the_text_otherwise_changes_the_rows():
    rows = _one_row(stored(png_bytes(0)), question="Describe the image.")
    processor, other = sized_image_processor(), sized_image_processor()
    other.tokenizer.backend_tokenizer.pre_tokenizer = WhitespaceSplit()
    assert processor.tokenizer.get_vocab() == other.tokenizer.get_vocab(), "premise: one vocabulary"
    assert _row_digest(processor, rows) != _row_digest(other, rows)


def test_an_image_kept_as_a_path_counts_by_the_files_content(tmp_path):
    processor = sized_image_processor()
    path = tmp_path / "image.png"
    path.write_bytes(png_bytes(0))
    rows = _one_row({"bytes": None, "path": str(path)})
    assert rows.data.column("images").to_pylist() == [[{"bytes": None, "path": str(path)}]], "premise: only a path"
    digest = _row_digest(processor, rows)
    assert digest == _row_digest(processor, _one_row(stored(png_bytes(0))))
    path.write_bytes(png_bytes(1))
    assert _row_digest(processor, rows) != digest


def test_a_setting_of_the_image_processor_or_of_the_processor_itself_changes_the_processor_digest():
    rows = _one_row(stored(png_bytes(0)))
    processor, bounded = sized_image_processor(), sized_image_processor()
    apply_image_pixel_bounds(bounded, None, 128**2)
    scored, changed = _digests(processor).split_digests(rows), _digests(bounded).split_digests(rows)
    assert scored[PROCESSOR_DIGEST] != changed[PROCESSOR_DIGEST]
    assert scored[IMAGE_ROWS_DIGEST] == changed[IMAGE_ROWS_DIGEST]

    # Gemma 4 keeps its image token count on the processor, outside the image processor.
    unified, longer = tiny_processor("gemma4_unified"), tiny_processor("gemma4_unified")
    longer.image_seq_length += 1
    assert unified.image_processor.to_dict() == longer.image_processor.to_dict(), "premise: one image processor"
    empty = rows.select([])
    assert (
        _digests(unified).split_digests(empty)[PROCESSOR_DIGEST]
        != _digests(longer).split_digests(empty)[PROCESSOR_DIGEST]
    )


def test_a_token_the_processor_writes_around_an_image_changes_the_processor_digest():
    rows = _one_row(stored(png_bytes(0)))
    processor, other = sized_image_processor(), sized_image_processor()
    other.vision_start_token = "<|video_pad|>"
    assert processor.to_dict() == other.to_dict(), "premise: to_dict leaves the token out"
    scored, changed = _digests(processor).split_digests(rows), _digests(other).split_digests(rows)
    assert scored[PROCESSOR_DIGEST] != changed[PROCESSOR_DIGEST]
    assert scored[IMAGE_ROWS_DIGEST] == changed[IMAGE_ROWS_DIGEST]


def test_a_split_counts_its_rows_in_order():
    processor = sized_image_processor()
    rows = image_rows(*((QUESTION, ANSWER, (stored(png_bytes(seed)),)) for seed in range(3)))
    digests = _digests(processor)
    assert digests.split_digests(rows) == digests.split_digests(rows.select([0, 1, 2]))
    assert digests.split_digests(rows) != digests.split_digests(rows.select([1, 0, 2]))


@pytest.mark.parametrize("images", [(), (png_bytes(0),)], ids=["audio-alone", "beside-an-image"])
def test_a_row_with_audio_has_no_digest(images):
    rows = _one_row(*map(stored, images)).remove_columns("audios")
    rows = rows.add_column("audios", [tiny_audio_row()["audios"]])
    with pytest.raises(ValueError, match="carries audio clips"):
        _row_digest(sized_image_processor(), rows)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
