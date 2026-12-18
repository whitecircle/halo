#!/usr/bin/env python
"""The VLM row maps store each image as its source file, so the collator reads the source's own pixels: the image column
would save a decoded JPEG or WebP in that format again, at its encoder's lossy default. Pinned per input form through
the SFT map and the preference rows, with the cache key that keeps a recompressed copy from being served, the
orientation every form reads, a file whose metadata fails the column's read, turned where Pillow reads an orientation,
one whose pixels do not decode, a PIL image opened from a file and a TIFF handed over decoded."""

import base64
import io
import json
import struct
from types import SimpleNamespace

import fsspec
import numpy as np
import pytest
from datasets import Dataset, DatasetDict, Features, List, Value
from datasets import Image as ImageFeature
from PIL import ExifTags, Image, PngImagePlugin, TiffImagePlugin, TiffTags

from halo.configs.distillation import SelfDistillScriptArguments
from halo.data.pipeline.coordinated_map import _with_undecoded_images, coordinated_map
from halo.data.pipeline.preferences import (
    VLM_SMPO_FEATURES,
    render_vlm_preference_row,
    tokenize_vlm_preference_row,
    vlm_preference_features,
)
from halo.data.pipeline.vlm_rows import (
    build_vlm_history,
    build_vlm_row_processor,
    prepare_vlm_dataset,
    vlm_map_features,
)
from halo.data.vlm_render import encode_conversation_images, extract_conversation_images
from tests.common.exif_blocks import ORIENTATION_6, exif_block
from tests.common.vlm_fakes import FakeVLMProcessorBase
from tests.cpu.trainers.test_reward_vlm import _bare_trainer
from tests.cpu.trainers.test_smpo_vlm import StubProcessor, StubTokenizer, make_trainer

_QUESTION = {"type": "text", "text": "What is in the picture?"}
_ANSWER = {"role": "assistant", "content": "Shapes."}
# Every way a row hands the map an image: in a column the map pairs with placeholders, or in a content part.
_FORMS = (
    "image-column",
    "bytes-column",
    "struct-column",
    "path-column",
    "bytes-part",
    "image-part",
    "data-uri-part",
    "base64-part",
    "path-part",
    "path-key-part",
    "file-url-part",
)
# The forms that name a file, which the map reads in RGB.
_PATH_FORMS = ("path-column", "path-part", "path-key-part", "file-url-part")


def _photo() -> Image.Image:
    """Edges and noise, which a lossy re-save changes; wider than tall, so a rotation shows in the size."""
    y, x = np.mgrid[0:48, 0:64]
    noise = np.random.default_rng(0).integers(-25, 25, (48, 64, 3))
    return Image.fromarray(np.clip(np.stack([x * 4, y * 5, (x + y) * 2], axis=-1) + noise, 0, 255).astype("uint8"))


def _translucent_photo() -> Image.Image:
    """The photo over an alpha ramp, which a conversion to RGB drops."""
    alpha = np.tile(np.linspace(0, 255, 64, dtype="uint8"), (48, 1))
    return Image.fromarray(np.dstack([np.asarray(_photo()), alpha]))


def _palette_photo() -> Image.Image:
    return _photo().convert("P", palette=Image.Palette.ADAPTIVE, colors=16)


def _encoded(image: Image.Image, fmt: str, **options) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format=fmt, **options)
    return buffer.getvalue()


def _png_with_text(key: str, value: str) -> bytes:
    info = PngImagePlugin.PngInfo()
    info.add_text(key, value)
    return _encoded(_photo(), "PNG", pnginfo=info)


def _raw_profile(exif: bytes) -> str:
    """A PNG text chunk's raw EXIF profile: a name, the length and the block in hex, one field per line."""
    return f"\nexif\n{len(exif):8}\n{exif.hex()}\n"


def _jpeg_with_exif(*entries, exif_ifd=None) -> bytes:
    return _encoded(_photo(), "JPEG", quality=95, exif=exif_block(list(entries), exif_ifd))


# A PNG at a compression level other than the one the column re-saves at, so a re-save changes its bytes too.
SOURCES = {
    "jpeg": _encoded(_photo(), "JPEG", quality=95),
    "webp": _encoded(_photo(), "WEBP", quality=90),
    "png": _encoded(_photo(), "PNG", compress_level=1),
}
_XMP_ORIENTATION_6 = (
    b'<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
    b'<rdf:Description xmlns:tiff="http://ns.adobe.com/tiff/1.0/" tiff:Orientation="6"/></rdf:RDF></x:xmpmeta>'
)
# Each place the image column's read takes an orientation from: the EXIF block, XMP, and a PNG's raw EXIF profile.
ROTATED_SOURCES = {
    "exif": _jpeg_with_exif(ORIENTATION_6),
    "xmp": _encoded(_photo(), "JPEG", quality=95, xmp=_XMP_ORIENTATION_6),
    "png-raw-profile": _png_with_text("Raw profile type exif", _raw_profile(exif_block([ORIENTATION_6]))),
}
_UNPARSABLE_HEADERS = {"garbage": b"Exif\x00\x00\x01\x02not a TIFF header", "zeros": b"Exif\x00\x00" + bytes(16)}
_NEGATIVE_POINTER = struct.pack("<l", -4)
_RATIONAL_MAKE = (ExifTags.Base.Make, TiffTags.RATIONAL, 1, struct.pack("<LL", 1, 2))
# Files Pillow's open reads whose metadata fails the image column's read in reading the orientation, each with the error
# that read raises: a TIFF header that does not parse (in a JPEG naming its density, a PNG) or a raw EXIF profile that
# is not hex. Pillow reads no orientation from them.
UNREADABLE_ORIENTATIONS = {
    **{
        f"jpeg-{name}-header": (_encoded(_photo(), "JPEG", quality=95, dpi=(72, 72), exif=exif), SyntaxError)
        for name, exif in _UNPARSABLE_HEADERS.items()
    },
    **{
        f"png-{name}-header": (_encoded(_photo(), "PNG", exif=exif), SyntaxError)
        for name, exif in _UNPARSABLE_HEADERS.items()
    },
    "png-raw-profile-not-hex": (_png_with_text("Raw profile type exif", "\nexif\n       6\nZZZZ\n"), ValueError),
    "png-raw-profile-odd-length": (_png_with_text("Raw profile type exif", "\nexif\n       4\n4578696\n"), ValueError),
    "png-translucent-garbage-header": (
        _encoded(_translucent_photo(), "PNG", exif=_UNPARSABLE_HEADERS["garbage"]),
        SyntaxError,
    ),
    "png-palette-transparency-garbage-header": (
        _encoded(_palette_photo(), "PNG", transparency=3, exif=_UNPARSABLE_HEADERS["garbage"]),
        SyntaxError,
    ),
}
# Files from which the column's read takes orientation 6, turns the pixels and raises writing the block back.
UNWRITABLE_BLOCKS = {
    "jpeg-ascii-resolution": (
        _jpeg_with_exif(ORIENTATION_6, (ExifTags.Base.XResolution, TiffTags.ASCII, 3, b"72\0")),
        TypeError,
    ),
    "jpeg-rational-make": (_jpeg_with_exif(ORIENTATION_6, _RATIONAL_MAKE), AttributeError),
    "jpeg-double-make": (
        _jpeg_with_exif(ORIENTATION_6, (ExifTags.Base.Make, TiffTags.DOUBLE, 1, struct.pack("<d", 1.5))),
        AttributeError,
    ),
    "jpeg-overflowing-resolution-unit": (
        _jpeg_with_exif(ORIENTATION_6, (ExifTags.Base.ResolutionUnit, TiffTags.LONG, 1, struct.pack("<L", 70000))),
        struct.error,
    ),
    "jpeg-negative-exif-pointer": (
        _jpeg_with_exif(ORIENTATION_6, (ExifTags.IFD.Exif, TiffTags.SIGNED_LONG, 1, _NEGATIVE_POINTER)),
        ValueError,
    ),
    "jpeg-negative-gps-pointer": (
        _jpeg_with_exif(ORIENTATION_6, (ExifTags.IFD.GPSInfo, TiffTags.SIGNED_LONG, 1, _NEGATIVE_POINTER)),
        ValueError,
    ),
    "jpeg-negative-interop-pointer": (
        _jpeg_with_exif(ORIENTATION_6, exif_ifd=[(ExifTags.IFD.Interop, TiffTags.SIGNED_LONG, 1, _NEGATIVE_POINTER)]),
        ValueError,
    ),
    # A mode PNG cannot hold, so its pixels are stored as TIFF.
    "cmyk-jpeg-rational-make": (
        _encoded(_photo().convert("CMYK"), "JPEG", quality=95, exif=exif_block([ORIENTATION_6, _RATIONAL_MAKE])),
        AttributeError,
    ),
}
METADATA_FAILURES = {**UNREADABLE_ORIENTATIONS, **UNWRITABLE_BLOCKS}
# Files whose pixels do not decode.
UNDECODABLE_SOURCES = {"truncated-jpeg": SOURCES["jpeg"][:900], "not-an-image": b"not an image file " * 8}


@pytest.fixture(autouse=True)
def _isolated_datasets_cache(tmp_path, monkeypatch):
    """A fresh map cache per test: a hit would skip the map under test."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))


def _source_pixels(raw: bytes) -> Image.Image:
    """The source's pixels, as the image column reads a stored copy back."""
    return ImageFeature().decode_example({"bytes": raw, "path": None})


def _pixels(image: Image.Image) -> tuple:
    """With the palette and its transparency, which a processor's RGB conversion reads."""
    return image.mode, image.size, image.tobytes(), image.getpalette(), image.info.get("transparency")


def _bare_pixels(raw: bytes) -> Image.Image:
    """The file's pixels as Pillow decodes them, its EXIF block unread."""
    image = Image.open(io.BytesIO(raw))
    image.load()
    return image


def _read_past_metadata(source: str, rgb: bool = False) -> Image.Image:
    """A :data:`METADATA_FAILURES` file's pixels as the map reads them: turned upright where Pillow reads orientation 6,
    unturned where it reads none, and in RGB for a form naming a file."""
    image = _bare_pixels(METADATA_FAILURES[source][0])
    if source in UNWRITABLE_BLOCKS:
        image = image.transpose(Image.Transpose.ROTATE_270)
        assert image.size == (48, 64)
    return image.convert("RGB") if rgb else image


def _stored(dataset: Dataset, row: int = 0, column: str = "images") -> list[dict]:
    """A row's image column as written, undecoded."""
    return dataset.with_format("arrow")[row][column][0].as_py()


def _data_uri(raw: bytes) -> str:
    return "data:image/x;base64," + base64.b64encode(raw).decode()


def _turns(image_part: dict) -> str:
    return json.dumps([{"role": "user", "content": [image_part, _QUESTION]}, _ANSWER])


def _struct_turns(image: dict | bytes, image_feature) -> tuple[list[dict], Features]:
    """A conversation whose parts are an Arrow struct, its image key typed ``image_feature``."""
    part = {"type": Value("string"), "text": Value("string"), "image": image_feature}
    message = {"role": Value("string"), "content": List(part)}
    conversation = [
        {"role": "user", "content": [{"type": "image", "text": None, "image": image}, {**_QUESTION, "image": None}]},
        {"role": "assistant", "content": [{"type": "text", "text": "Shapes.", "image": None}]},
    ]
    return conversation, Features({"messages": List(message)})


def _rows(form: str, raw: bytes, path: str, rows: int = 2) -> tuple[Dataset, str | None]:
    """``rows`` copies of one row carrying the image in ``form``, and the ``images_field`` that form needs."""
    columns = {
        "image-column": ({"bytes": raw, "path": None}, ImageFeature()),
        "bytes-column": (raw, Value("binary")),
        "struct-column": ({"bytes": raw, "path": None}, {"bytes": Value("binary"), "path": Value("string")}),
        "path-column": (path, Value("string")),
    }
    if form in columns:
        value, feature = columns[form]
        data = {"messages": [_turns({"type": "image"})] * rows, "images": [[value]] * rows}
        return Dataset.from_dict(
            data, features=Features({"messages": Value("string"), "images": List(feature)})
        ), "images"
    if form in ("bytes-part", "image-part"):
        image, feature = (
            (raw, Value("binary")) if form == "bytes-part" else ({"bytes": raw, "path": None}, ImageFeature())
        )
        conversation, features = _struct_turns(image, feature)
        return Dataset.from_dict({"messages": [conversation] * rows}, features=features), None
    parts = {
        "data-uri-part": {"type": "image", "image": _data_uri(raw)},
        "base64-part": {"type": "image", "base64": base64.b64encode(raw).decode()},
        "path-part": {"type": "image", "image": path},
        "path-key-part": {"type": "image", "path": path},
        "file-url-part": {"type": "image", "url": f"file://{path}"},
    }
    return Dataset.from_dict({"messages": [_turns(parts[form])] * rows}), None


def _prepared(dataset: Dataset, images_field: str | None, num_proc: int = 1) -> Dataset:
    args = SelfDistillScriptArguments(
        conversation_field="messages", images_field=images_field, assistant_message_template="assistant"
    )
    processor = FakeVLMProcessorBase()
    return prepare_vlm_dataset(
        DatasetDict({"train": dataset}),
        args,
        processor,
        processor.tokenizer,
        4096,
        num_proc,
        eos_token_ids=frozenset(),
    )["train"]


@pytest.mark.parametrize("source", list(SOURCES))
@pytest.mark.parametrize("form", _FORMS)
def test_the_sft_map_stores_the_source_file_in_every_form(tmp_path, form, source):
    """A file path is read in RGB, which these sources already are, so its file is stored too."""
    raw = SOURCES[source]
    path = tmp_path / f"image.{source}"
    path.write_bytes(raw)
    mapped = _prepared(*_rows(form, raw, str(path)))

    for row in range(len(mapped)):
        assert _stored(mapped, row) == [{"bytes": raw, "path": None}], "the map did not store the source's own bytes"
        assert _pixels(mapped[row]["images"][0]) == _pixels(_source_pixels(raw))


@pytest.mark.parametrize("source", list(SOURCES))
@pytest.mark.parametrize("form", ["image-column", "data-uri-part"])
def test_map_workers_store_the_source_file_too(tmp_path, form, source):
    raw = SOURCES[source]
    mapped = _prepared(*_rows(form, raw, str(tmp_path / "unused"), rows=4), num_proc=2)

    assert [_stored(mapped, row) for row in range(4)] == [[{"bytes": raw, "path": None}]] * 4


def test_an_image_column_of_file_paths_keeps_its_paths(tmp_path):
    """The column reads such a value from its file, as the source dataset does."""
    path = tmp_path / "image.jpeg"
    path.write_bytes(SOURCES["jpeg"])
    data = {"messages": [_turns({"type": "image"})], "images": [[{"bytes": None, "path": str(path)}]]}
    dataset = Dataset.from_dict(data, features=Features({"messages": Value("string"), "images": List(ImageFeature())}))

    mapped = _prepared(dataset, "images")

    assert _stored(mapped) == [{"bytes": None, "path": str(path)}]
    assert _pixels(mapped[0]["images"][0]) == _pixels(_source_pixels(SOURCES["jpeg"]))


def test_an_image_column_naming_a_remote_file_stores_its_bytes(tmp_path):
    """The map fetches such a file once and stores it, so collation fetches nothing. fsspec's in-memory filesystem
    stands in for a remote one."""
    remote = fsspec.filesystem("memory")
    path = f"/{tmp_path.name}/image.jpeg"
    remote.pipe(path, SOURCES["jpeg"])
    data = {"messages": [_turns({"type": "image"})], "images": [[{"bytes": None, "path": f"memory://{path}"}]]}
    dataset = Dataset.from_dict(data, features=Features({"messages": Value("string"), "images": List(ImageFeature())}))
    try:
        mapped = _prepared(dataset, "images")
    finally:
        remote.rm(path)

    assert _stored(mapped) == [{"bytes": SOURCES["jpeg"], "path": None}]
    assert _pixels(mapped[0]["images"][0]) == _pixels(_source_pixels(SOURCES["jpeg"]))


def test_a_file_read_in_rgb_stores_the_converted_pixels_losslessly(tmp_path):
    """The conversion is the map's own change, so the converted pixels are stored, exactly."""
    rgba = Image.fromarray(np.dstack([np.asarray(_photo()), np.full((48, 64), 128, dtype="uint8")]))
    path = tmp_path / "image.png"
    path.write_bytes(_encoded(rgba, "PNG"))

    mapped = _prepared(*_rows("path-part", b"", str(path), rows=1))

    assert _pixels(mapped[0]["images"][0]) == _pixels(rgba.convert("RGB"))


def test_an_image_handed_over_decoded_is_stored_losslessly():
    """A map that reads its images decoded has only the pixels, which the column would re-save as the JPEG they came
    from: they are stored in a lossless format instead."""
    raw = SOURCES["jpeg"]
    dataset, _ = _rows("image-column", raw, "", rows=1)

    mapped = coordinated_map(
        DatasetDict({"train": dataset}),
        build_vlm_row_processor("messages", images_field="images"),
        num_proc=1,
        remove_columns=["messages"],
        features=vlm_map_features(),
    )["train"]

    stored = _stored(mapped)[0]["bytes"]
    assert Image.open(io.BytesIO(stored)).format == "PNG"
    assert _pixels(mapped[0]["images"][0]) == _pixels(_source_pixels(raw))


@pytest.mark.parametrize("source", list(ROTATED_SOURCES))
@pytest.mark.parametrize("form", _FORMS)
def test_an_image_with_an_orientation_reads_upright_in_every_form(tmp_path, form, source):
    """The column turns an image by its orientation when it reads a stored copy back, so an embedded image is decoded
    the same way: the offline bake's processor and the runtime collator see one picture."""
    raw = ROTATED_SOURCES[source]
    upright = _source_pixels(raw)
    assert upright.size == (48, 64), "the column did not apply the orientation"
    path = tmp_path / "rotated.img"
    path.write_bytes(raw)
    dataset, images_field = _rows(form, raw, str(path), rows=1)

    mapped = _prepared(dataset, images_field)
    row = dataset[0]
    conversation = json.loads(row["messages"]) if isinstance(row["messages"], str) else row["messages"]
    _history, images = build_vlm_history(conversation, row.get("images"))

    assert _pixels(mapped[0]["images"][0]) == _pixels(upright)
    assert _pixels(images[0].pixels) == _pixels(upright)


def _stored_and_read(tmp_path, form: str, raw: bytes) -> tuple[list[str], list[Image.Image], Image.Image]:
    """``raw`` in ``form`` through the SFT map: each row's stored format and pixels as collation reads them, and the
    pixels the map reads from the row, which the offline bake hands its processor."""
    path = tmp_path / "image.bin"
    path.write_bytes(raw)
    dataset, images_field = _rows(form, raw, str(path))
    mapped = _prepared(dataset, images_field)
    row = _with_undecoded_images(dataset)[0]
    conversation = json.loads(row["messages"]) if isinstance(row["messages"], str) else row["messages"]
    _history, images = build_vlm_history(conversation, row.get("images"))
    formats = [Image.open(io.BytesIO(_stored(mapped, index)[0]["bytes"])).format for index in range(len(mapped))]
    return formats, [mapped[index]["images"][0] for index in range(len(mapped))], images[0].pixels


@pytest.mark.parametrize("source", list(UNREADABLE_ORIENTATIONS))
@pytest.mark.parametrize("form", _FORMS)
def test_an_image_whose_orientation_cannot_be_read_is_stored_unturned(tmp_path, form, source):
    """The image column's read of such a file raises before it finds an orientation, at collation as in the map, so the
    map reads the pixels as stored and stores them losslessly; a form naming a file reads it in RGB."""
    raw, error = UNREADABLE_ORIENTATIONS[source]
    with pytest.raises(error):
        _source_pixels(raw)
    with pytest.raises(error):
        Image.open(io.BytesIO(raw)).getexif()
    expected = _read_past_metadata(source, rgb=form in _PATH_FORMS)

    formats, collated, read = _stored_and_read(tmp_path, form, raw)

    assert formats == ["PNG", "PNG"]
    assert [_pixels(image) for image in collated] == [_pixels(expected)] * 2
    assert _pixels(read) == _pixels(expected)


@pytest.mark.parametrize("source", list(UNWRITABLE_BLOCKS))
@pytest.mark.parametrize("form", _FORMS)
def test_an_image_whose_block_cannot_be_written_back_reads_upright_in_every_form(tmp_path, form, source):
    """The image column's read of such a file turns it and then raises writing the block back, at collation as in the
    map, so the map turns the pixels by the orientation itself and stores them losslessly, CMYK as TIFF; a form naming
    a file reads it in RGB."""
    raw, error = UNWRITABLE_BLOCKS[source]
    with pytest.raises(error):
        _source_pixels(raw)
    assert Image.open(io.BytesIO(raw)).getexif()[ExifTags.Base.Orientation] == 6
    expected = _read_past_metadata(source, rgb=form in _PATH_FORMS)

    formats, collated, read = _stored_and_read(tmp_path, form, raw)

    assert formats == ["TIFF" if expected.mode == "CMYK" else "PNG"] * 2
    assert [_pixels(image) for image in collated] == [_pixels(expected)] * 2
    assert _pixels(read) == _pixels(expected)


@pytest.mark.parametrize("orientation", range(2, 9))
def test_a_block_that_cannot_be_written_back_turns_as_the_column_turns_a_clean_one(orientation):
    """For each orientation the column's read turns by, the pixels read past such a block equal the column's read of
    the same picture whose block holds the orientation alone."""
    tag = (ExifTags.Base.Orientation, TiffTags.SHORT, 1, struct.pack("<H", orientation))
    clean, broken = _jpeg_with_exif(tag), _jpeg_with_exif(tag, _RATIONAL_MAKE)
    with pytest.raises(AttributeError):
        _source_pixels(broken)
    conversation = [{"role": "user", "content": [{"type": "image", "image": broken}, _QUESTION]}, _ANSWER]

    _history, images = extract_conversation_images(conversation)

    assert _pixels(images[0].pixels) == _pixels(_source_pixels(clean))


@pytest.mark.parametrize("source", list(UNDECODABLE_SOURCES))
@pytest.mark.parametrize("form", _FORMS)
def test_an_image_whose_pixels_do_not_decode_raises(tmp_path, form, source):
    raw = UNDECODABLE_SOURCES[source]
    path = tmp_path / "image.bin"
    path.write_bytes(raw)

    with pytest.raises(OSError):
        _prepared(*_rows(form, raw, str(path)))


@pytest.mark.parametrize("form", (*_PATH_FORMS, "image-column-reference"))
def test_a_missing_image_file_raises(tmp_path, form):
    path = str(tmp_path / "missing.jpeg")
    if form == "image-column-reference":
        data = {"messages": [_turns({"type": "image"})], "images": [[{"bytes": None, "path": path}]]}
        features = Features({"messages": Value("string"), "images": List(ImageFeature())})
        dataset, images_field = Dataset.from_dict(data, features=features), "images"
    else:
        dataset, images_field = _rows(form, b"", path, rows=1)

    with pytest.raises(FileNotFoundError):
        _prepared(dataset, images_field)


def test_a_palette_image_handed_over_decoded_keeps_its_transparency():
    """The column's own encode would save a palette image with no format as TIFF, which drops the transparency."""
    image = _palette_photo()
    image.info["transparency"] = 3
    conversation = [{"role": "user", "content": [{"type": "image", "image": image}, _QUESTION]}, _ANSWER]

    _history, images = extract_conversation_images(conversation)

    assert _pixels(_source_pixels(encode_conversation_images(images)[0]["bytes"])) == _pixels(image)


@pytest.mark.parametrize("state", ["loaded", "lazy", "file-closed"])
def test_a_pil_image_opened_from_a_file_is_stored_as_its_reference(tmp_path, state):
    """As the image column stores such an image, and read from that file, so one opened lazily whose file was closed
    since reads too."""
    path = tmp_path / "image.jpeg"
    path.write_bytes(SOURCES["jpeg"])
    image = Image.open(path)
    if state == "loaded":
        image.load()
    elif state == "file-closed":
        image.fp.close()
    conversation = [{"role": "user", "content": [{"type": "image", "image": image}, _QUESTION]}, _ANSWER]

    _history, images = extract_conversation_images(conversation)

    assert encode_conversation_images(images) == [{"bytes": None, "path": str(path)}]
    assert _pixels(images[0].pixels) == _pixels(_source_pixels(SOURCES["jpeg"]))


@pytest.mark.parametrize("value", [{"url": "image.jpeg"}, {"bytes": None, "path": None}])
def test_an_image_dict_naming_no_file_is_refused(value):
    conversation = [{"role": "user", "content": [{"type": "image", "image": value}, _QUESTION]}, _ANSWER]

    with pytest.raises(ValueError, match=r"sets neither \(its keys: \["):
        extract_conversation_images(conversation)


def test_a_column_decoded_in_a_mode_stays_decoded():
    """A mode converts on read, so the map is handed the converted pixels and stores them, not the source's."""
    raw = SOURCES["jpeg"]
    gray = ImageFeature(mode="L")
    data = {"messages": [_turns({"type": "image"})], "images": [[{"bytes": raw, "path": None}]]}
    dataset = Dataset.from_dict(data, features=Features({"messages": Value("string"), "images": List(gray)}))

    mapped = _prepared(dataset, "images")

    assert _pixels(mapped[0]["images"][0]) == _pixels(gray.decode_example({"bytes": raw, "path": None}))


def test_a_first_map_shard_without_images_keeps_the_image_column():
    """Two workers, the first given text rows alone: the pinned schema types its empty lists as images, so the second
    worker's images still store as their source files."""
    raw = SOURCES["jpeg"]
    text = json.dumps([{"role": "user", "content": "Just words."}, _ANSWER])
    data = {
        "messages": [text, text, _turns({"type": "image"}), _turns({"type": "image"})],
        "images": [[], [], [{"bytes": raw, "path": None}], [{"bytes": raw, "path": None}]],
    }
    dataset = Dataset.from_dict(data, features=Features({"messages": Value("string"), "images": List(ImageFeature())}))

    mapped = _prepared(dataset, "images", num_proc=2)

    assert mapped.features["images"] == List(ImageFeature())
    assert mapped[0]["images"] == [] and mapped[1]["images"] == []
    assert [_stored(mapped, row) for row in (2, 3)] == [[{"bytes": raw, "path": None}]] * 2


def _preference_rows(form: str, raw: bytes, path: str | None = None) -> Dataset:
    """Two pairs whose prompt carries the image in ``form``: filled from an image column, holding the file or, given
    ``path``, its reference, or as a data URI."""
    image_part = {"type": "image"} if form == "image-column" else {"type": "image", "image": _data_uri(raw)}
    rejected = [{"role": "assistant", "content": "Lines."}]
    row = {"prompt": [{"role": "user", "content": [image_part, _QUESTION]}], "chosen": [_ANSWER], "rejected": rejected}
    if form != "image-column":
        return Dataset.from_list([row] * 2)
    image = {"bytes": None, "path": path} if path else {"bytes": raw, "path": None}
    return Dataset.from_list([{**row, "images": [image]}] * 2).cast_column("images", List(ImageFeature()))


def _preference_map(kind: str, dataset: Dataset, **map_kwargs) -> Dataset:
    """The SMPO or reward trainer's map of the pairs, with its row function, pinned schema and arguments."""
    processor = StubProcessor(StubTokenizer())
    if kind == "smpo":
        row_fn, features = tokenize_vlm_preference_row, VLM_SMPO_FEATURES
        lengths = {"max_prompt_length": None, "max_completion_length": None, "truncation_mode": "keep_start"}
        fn_kwargs = {"processing_class": processor, **lengths}
    else:
        row_fn, features, fn_kwargs = (
            render_vlm_preference_row,
            vlm_preference_features(dataset),
            {"processing_class": processor},
        )
    return coordinated_map(
        dataset,
        row_fn,
        num_proc=1,
        remove_columns=dataset.column_names,
        features=features,
        fn_kwargs=fn_kwargs,
        **map_kwargs,
    )


def test_the_row_schemas_store_images_under_a_column_read_with_no_mode():
    """The map reads each image as an image column with no mode does; a mode on a row schema would hand the collator
    other pixels than the map read."""
    pairs = _preference_rows("image-column", SOURCES["jpeg"])

    for features in (vlm_map_features(), VLM_SMPO_FEATURES, vlm_preference_features(pairs)):
        assert features["images"].feature == ImageFeature()


@pytest.mark.parametrize("source", list(SOURCES))
@pytest.mark.parametrize("form", ["image-column", "data-uri-part"])
@pytest.mark.parametrize("kind", ["smpo", "reward"])
def test_the_preference_rows_store_the_source_file(kind, form, source):
    raw = SOURCES[source]

    mapped = _preference_map(kind, _preference_rows(form, raw), decode_images=False)

    for row in range(len(mapped)):
        assert _stored(mapped, row) == [{"bytes": raw, "path": None}]
        assert _pixels(mapped[row]["images"][0]) == _pixels(_source_pixels(raw))


@pytest.mark.parametrize("source", list(SOURCES))
@pytest.mark.parametrize("kind", ["smpo", "reward"])
def test_the_preference_rows_keep_the_pixels_of_images_read_decoded(kind, source):
    raw = SOURCES[source]

    mapped = _preference_map(kind, _preference_rows("image-column", raw))

    assert _pixels(mapped[0]["images"][0]) == _pixels(_source_pixels(raw))


@pytest.mark.parametrize("source", list(METADATA_FAILURES))
@pytest.mark.parametrize("form", ["image-column", "data-uri-part"])
@pytest.mark.parametrize("kind", ["smpo", "reward"])
def test_the_preference_rows_store_an_image_whose_metadata_fails_the_column_read(kind, form, source):
    raw, _error = METADATA_FAILURES[source]

    mapped = _preference_map(kind, _preference_rows(form, raw), decode_images=False)

    assert _pixels(mapped[0]["images"][0]) == _pixels(_read_past_metadata(source))


@pytest.mark.parametrize("kind", ["smpo", "reward"])
def test_the_preference_rows_keep_a_file_reference_read_decoded(tmp_path, kind):
    """A column read decoded hands the map a file's image with its filename, which is stored as that reference."""
    path = tmp_path / "image.jpeg"
    path.write_bytes(SOURCES["jpeg"])

    mapped = _preference_map(kind, _preference_rows("image-column", SOURCES["jpeg"], str(path)))

    assert _stored(mapped) == [{"bytes": None, "path": str(path)}]


def _tiff_with_xmp_orientation(mode: str) -> bytes:
    """The photo as a TIFF in ``mode``, CMYK or 16-bit grey, its orientation 6 in the XMP tag."""
    image = _photo().convert("CMYK") if mode == "CMYK" else _photo().convert("L").convert(mode)
    directory = TiffImagePlugin.ImageFileDirectory_v2()
    directory[TiffImagePlugin.XMP] = _XMP_ORIENTATION_6
    directory.tagtype[TiffImagePlugin.XMP] = TiffTags.BYTE
    return _encoded(image, "TIFF", tiffinfo=directory)


@pytest.mark.parametrize("mode", ["CMYK", "I;16"])
@pytest.mark.parametrize("route", ["part", "smpo", "reward"])
def test_a_tiff_handed_over_decoded_is_stored_without_its_orientation(mode, route):
    """Pillow's TIFF load turns the pixels by the file's XMP orientation, and its TIFF writer copies a TIFF file's XMP
    tag, so a stored file carrying that tag would be turned again at collation. Handed over in a conversation part, or
    by a preference map reading its image column decoded."""
    raw = _tiff_with_xmp_orientation(mode)
    upright = _source_pixels(raw)
    assert upright.size == (48, 64), "the column did not apply the orientation"
    if route == "part":
        part = {"type": "image", "image": Image.open(io.BytesIO(raw))}
        _history, images = extract_conversation_images([{"role": "user", "content": [part, _QUESTION]}, _ANSWER])
        stored = encode_conversation_images(images)[0]["bytes"]
        collated = _source_pixels(stored)
    else:
        mapped = _preference_map(route, _preference_rows("image-column", raw))
        stored, collated = _stored(mapped)[0]["bytes"], mapped[0]["images"][0]

    assert Image.open(io.BytesIO(stored)).format == "TIFF"
    assert _pixels(collated) == _pixels(upright)


@pytest.mark.parametrize("form", ["image-column", "data-uri-part"])
@pytest.mark.parametrize("kind", ["smpo", "reward"])
def test_the_preference_trainers_store_the_source_file(kind, form):
    raw = SOURCES["jpeg"]
    processor = StubProcessor(StubTokenizer())
    if kind == "smpo":
        trainer = make_trainer(dataset_num_proc=1)
        mapped = trainer._prepare_dataset(_preference_rows(form, raw), processor, trainer.args, "train")
    else:
        args = SimpleNamespace(dataset_num_proc=1, max_length=None)
        mapped = _bare_trainer(True, processor)._prepare_dataset(_preference_rows(form, raw), None, args, "train")

    for row in range(len(mapped)):
        assert _stored(mapped, row) == [{"bytes": raw, "path": None}]
        assert _pixels(mapped[row]["images"][0]) == _pixels(_source_pixels(raw))


def _vlm_map(dataset: Dataset, decode_images: bool) -> Dataset:
    return coordinated_map(
        DatasetDict({"train": dataset}),
        build_vlm_row_processor("messages", images_field="images"),
        num_proc=1,
        remove_columns=["messages"],
        features=vlm_map_features(),
        decode_images=decode_images,
    )["train"]


def test_reading_images_undecoded_takes_its_own_cache_file():
    """A cache file written while the map read its images decoded holds re-encoded copies, which a map reading them
    undecoded must not be served."""
    raw = SOURCES["jpeg"]
    dataset, _ = _rows("image-column", raw, "", rows=1)

    decoded, undecoded = _vlm_map(dataset, decode_images=True), _vlm_map(dataset, decode_images=False)

    assert decoded.cache_files != undecoded.cache_files
    assert _stored(undecoded) == [{"bytes": raw, "path": None}]


def _unchanged(row: dict) -> dict:
    return row


def test_reading_images_undecoded_needs_pinned_features():
    """Unpinned, the output would type each image column it passes on by the undecoded input, so every later reader
    would get ``{"bytes", "path"}`` dicts."""
    dataset, _ = _rows("image-column", SOURCES["jpeg"], "", rows=1)

    with pytest.raises(ValueError, match="decode_images=False"):
        coordinated_map(dataset, _unchanged, num_proc=1, decode_images=False)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
