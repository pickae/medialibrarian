"""The pixel size a picture's own header states, from its first bytes alone.

For a caller with thousands of pictures inside archives, where starting
ImageMagick once per picture and handing it the whole of each would cost more
than everything else it does. The formats comic pages come in are read here;
for any other, and for a header that does not parse, the answer is None and
ImageMagick is the one to ask.
"""

from __future__ import annotations

import struct
from typing import IO

# Boxes and JPEG segments longer than this are not a header worth reading on
# for: an embedded colour profile is the largest thing seen before the size.
_MOST_HEADER = 4 * 1024 * 1024

# The JPEG markers that state a frame's size: every SOF but DHT, JPG and DAC,
# which share the range.
_JPEG_FRAMES = frozenset(range(0xC0, 0xD0)) - {0xC4, 0xC8, 0xCC}


def pixel_size(stream: IO[bytes]) -> tuple[int, int] | None:
    """``(width, height)`` of the picture that starts here, or None."""
    size: tuple[int, int] | None
    try:
        head = stream.read(32)
        if head.startswith(b"\x89PNG\r\n\x1a\n") and head[12:16] == b"IHDR":
            size = struct.unpack(">II", head[16:24])
        elif head.startswith(b"\xff\xd8"):
            size = _jpeg(head[2:], stream)
        elif head[:4] == b"RIFF" and head[8:12] == b"WEBP":
            size = _webp(head)
        elif head[4:8] == b"ftyp":
            size = _avif(head, stream)
        else:
            return None
    except (struct.error, IndexError):
        return None
    return size if size and size[0] > 0 and size[1] > 0 else None


class _Reader:
    """The bytes already read, then the rest of the stream. Short of what was
    asked for is a struct.error, which is what a truncated header is."""

    def __init__(self, head: bytes, stream: IO[bytes]) -> None:
        self.head = head
        self.stream = stream

    def take(self, count: int) -> bytes:
        if count < 0 or count > _MOST_HEADER:
            raise struct.error("not a header")
        out, self.head = self.head[:count], self.head[count:]
        if len(out) < count:
            out += self.stream.read(count - len(out))
        if len(out) < count:
            raise struct.error("truncated")
        return out


def _jpeg(head: bytes, stream: IO[bytes]) -> tuple[int, int] | None:
    reader = _Reader(head, stream)
    while True:
        if reader.take(1) != b"\xff":
            return None
        marker = reader.take(1)[0]
        while marker == 0xFF:           # fill bytes before a marker
            marker = reader.take(1)[0]
        if marker == 0x01 or 0xD0 <= marker <= 0xD7:
            continue
        if marker in (0xD9, 0xDA):      # the picture itself, and no size yet
            return None
        segment = reader.take(struct.unpack(">H", reader.take(2))[0] - 2)
        if marker in _JPEG_FRAMES:
            height, width = struct.unpack(">HH", segment[1:5])
            return width, height


def _webp(head: bytes) -> tuple[int, int] | None:
    kind = head[12:16]
    if kind == b"VP8X" and len(head) >= 30:
        return (int.from_bytes(head[24:27], "little") + 1,
                int.from_bytes(head[27:30], "little") + 1)
    if kind == b"VP8L" and head[20] == 0x2F:
        bits = int.from_bytes(head[21:25], "little")
        return (bits & 0x3FFF) + 1, (bits >> 14 & 0x3FFF) + 1
    if kind == b"VP8 " and head[23:26] == b"\x9d\x01\x2a":
        width, height = struct.unpack("<HH", head[26:30])
        return width & 0x3FFF, height & 0x3FFF
    return None


def _avif(head: bytes, stream: IO[bytes]) -> tuple[int, int] | None:
    """The largest size any item of the file states: the others are its
    thumbnail, its alpha plane and the tiles it is put together from."""
    reader = _Reader(head, stream)
    while True:
        kind, length = _box(reader)
        if kind != b"meta":
            reader.take(length)
            continue
        found = [struct.unpack(">II", body[4:12])
                 for iprp in _inside(reader.take(length)[4:], b"iprp")
                 for ipco in _inside(iprp, b"ipco")
                 for body in _inside(ipco, b"ispe")]
        return max(found, key=lambda size: size[0] * size[1], default=None)


def _box(reader: _Reader) -> tuple[bytes, int]:
    length, kind = struct.unpack(">I4s", reader.take(8))
    if length == 1:
        return kind, struct.unpack(">Q", reader.take(8))[0] - 16
    return kind, length - 8


def _inside(payload: bytes, wanted: bytes):
    """The payload of every box of that kind directly inside this one."""
    at = 0
    while at + 8 <= len(payload):
        length, kind = struct.unpack(">I4s", payload[at:at + 8])
        if length < 8:
            return
        if kind == wanted:
            yield payload[at + 8:at + length]
        at += length
