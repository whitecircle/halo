"""EXIF blocks built byte by byte, for image files whose metadata Pillow reads but cannot write back: Pillow's own
writer refuses the mistyped tags and negative pointers they hold."""

import struct

from PIL import ExifTags, TiffTags

# Orientation 6, which the image column's read turns, writing the block back without the tag.
ORIENTATION_6 = (ExifTags.Base.Orientation, TiffTags.SHORT, 1, struct.pack("<H", 6))


def _ifd(entries: list[tuple[int, int, int, bytes]], offset: int) -> bytes:
    """An IFD at ``offset`` in the TIFF stream, each payload over four bytes stored after it."""
    data_offset = offset + 2 + 12 * len(entries) + 4
    head, data = struct.pack("<H", len(entries)), b""
    for tag, kind, count, payload in sorted(entries):
        if len(payload) <= 4:
            head += struct.pack("<HHL", tag, kind, count) + payload.ljust(4, b"\0")
        else:
            head += struct.pack("<HHLL", tag, kind, count, data_offset + len(data))
            data += payload + b"\0" * (len(payload) % 2)
    return head + struct.pack("<L", 0) + data


def exif_block(
    entries: list[tuple[int, int, int, bytes]], exif_ifd: list[tuple[int, int, int, bytes]] | None = None
) -> bytes:
    """``Exif\\0\\0`` and a little-endian TIFF stream whose first IFD holds ``entries``, each ``(tag, type, count,
    payload)``; given ``exif_ifd``, the first IFD also points at an Exif IFD holding those."""
    if exif_ifd is None:
        return b"Exif\0\0II*\0" + struct.pack("<L", 8) + _ifd(entries, 8)
    # The pointer's value does not change the first IFD's length, so a zero pointer measures it.
    first_length = len(_ifd([*entries, (ExifTags.IFD.Exif, TiffTags.LONG, 1, bytes(4))], 8))
    pointer = (ExifTags.IFD.Exif, TiffTags.LONG, 1, struct.pack("<L", 8 + first_length))
    return b"Exif\0\0II*\0" + struct.pack("<L", 8) + _ifd([*entries, pointer], 8) + _ifd(exif_ifd, 8 + first_length)
