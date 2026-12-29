"""The pixel size read off a picture's own header."""

from __future__ import annotations

import io
import struct

import pytest

from medialib.lib import imagesize

pytestmark = pytest.mark.pure


def _box(kind, payload):
    return struct.pack(">I", len(payload) + 8) + kind + payload


def _ispe(width, height):
    return _box(b"ispe", bytes(4) + struct.pack(">II", width, height))


def _jpeg(*segments):
    return b"\xff\xd8" + b"".join(
        b"\xff" + bytes([marker]) + struct.pack(">H", len(body) + 2) + body
        for marker, body in segments)


def _riff(kind, body):
    return b"RIFF" + bytes(4) + b"WEBP" + kind + struct.pack("<I", len(body)) + body


_SOF = b"\x08" + struct.pack(">HH", 300, 200) + b"\x03"
_AVIF_HEAD = _box(b"ftyp", b"avif" + bytes(20))

PICTURES = {
    "png": b"\x89PNG\r\n\x1a\n" + _box(b"IHDR", struct.pack(">II", 200, 300)),
    "jpeg": _jpeg((0xC0, _SOF)),
    # a profile longer than one read, and a Huffman table, whose marker lies
    # among the frames'
    "progressive jpeg": _jpeg((0xE2, bytes(60000)), (0xC4, bytes(9)),
                              (0xC2, _SOF)),
    "webp lossy": _riff(b"VP8 ", b"\x00\x00\x00\x9d\x01\x2a"
                        + struct.pack("<HH", 200, 300)),
    "webp lossless": _riff(b"VP8L", b"\x2f" + struct.pack(
        "<I", 199 | 299 << 14) + bytes(8)),
    "webp extended": _riff(b"VP8X", bytes(4) + (199).to_bytes(3, "little")
                           + (299).to_bytes(3, "little")),
    # the tile and the thumbnail of the picture beside the picture
    "avif": _AVIF_HEAD + _box(b"free", bytes(50)) + _box(
        b"meta", bytes(4) + _box(b"hdlr", bytes(24)) + _box(b"iprp", _box(
            b"ipco", _ispe(100, 100) + _box(b"pixi", bytes(8))
            + _ispe(200, 300) + _ispe(20, 30)))),
}


@pytest.mark.parametrize("name", PICTURES)
def test_the_size_is_width_then_height(name):
    assert imagesize.pixel_size(io.BytesIO(PICTURES[name])) == (200, 300)


@pytest.mark.parametrize("name", PICTURES)
def test_a_header_cut_short_is_no_size(name):
    # The shortest of them is 12 bytes, and needs them all.
    for length in (0, 5, 9, 11):
        cut = io.BytesIO(PICTURES[name][:length])
        assert imagesize.pixel_size(cut) is None, length


@pytest.mark.parametrize("payload", [
    PICTURES["webp extended"][:28], b"PAGE", b"<svg/>", b"II*\x00" + bytes(40),
    PICTURES["png"][:16] + bytes(16),
    _jpeg((0xDA, bytes(4)), (0xC0, _SOF)),
    _AVIF_HEAD + struct.pack(">I", 0) + b"meta",
])
def test_anything_else_is_no_size(payload):
    assert imagesize.pixel_size(io.BytesIO(payload)) is None
