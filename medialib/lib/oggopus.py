"""Reading and writing Opus packets in an Ogg file (RFC 3533, RFC 7845).

One Opus stream to a file, which is what ffmpeg writes. Nothing is decoded:
the packets come out and go in as they are.
"""

from __future__ import annotations

import random
import struct
import zlib
from collections.abc import Iterable, Iterator
from typing import BinaryIO

__all__ = ["NotOggOpus", "last_position", "packets", "write"]

# A page holds at most 255 segments of 255 bytes; about a second of packets
# to a page is what other writers do.
_MOST_SEGMENTS = 255
_PAGE_SAMPLES = 48000

_CONTINUED, _FIRST, _LAST = 1, 2, 4
# The position of a page on which no packet ends.
_NO_POSITION = (1 << 64) - 1

_HEADER = struct.Struct("<4sBBQIIIB")

_MIRRORED = bytes(int("{:08b}".format(byte)[::-1], 2) for byte in range(256))


class NotOggOpus(ValueError):
    """The file is not one Opus stream in Ogg, or is damaged."""


def _checksum(page: bytes) -> int:
    """Ogg's CRC: zlib's polynomial with the bits the other way round, and
    neither the start value nor the final inversion."""
    mirrored = zlib.crc32(page.translate(_MIRRORED), 0xFFFFFFFF) ^ 0xFFFFFFFF
    return int("{:032b}".format(mirrored)[::-1], 2)


def packets(handle: BinaryIO) -> Iterator[bytes]:
    """Every packet of the stream, its two header packets first."""
    serial = None
    pending = b""
    while head := handle.read(_HEADER.size):
        if len(head) < _HEADER.size or head[:4] != b"OggS":
            raise NotOggOpus("no Ogg page where one should start")
        _, _, flags, _, stream, _, _, count = _HEADER.unpack(head)
        sizes = handle.read(count)
        body = handle.read(sum(sizes))
        if len(sizes) < count or len(body) < sum(sizes):
            raise NotOggOpus("the last page is cut off")
        if serial is None:
            serial = stream
        if stream != serial:
            raise NotOggOpus("it holds more than one stream")
        if not flags & _CONTINUED:
            pending = b""
        start = end = 0
        for size in sizes:
            end += size
            if size < 255:
                yield pending + body[start:end]
                pending, start = b"", end
        pending += body[start:end]


def last_position(handle: BinaryIO) -> int:
    """The position the last page gives, which is where the sound ends: the
    last packet may hold more than that."""
    position = 0
    while len(head := handle.read(_HEADER.size)) == _HEADER.size:
        _, _, _, at, _, _, _, count = _HEADER.unpack(head)
        handle.seek(sum(handle.read(count)), 1)
        if at != _NO_POSITION:
            position = at
    return position


def _page(flags: int, position: int, serial: int, number: int,
          sizes: bytes, body: bytes) -> bytes:
    head = _HEADER.pack(b"OggS", 0, flags, position, serial, number, 0,
                        len(sizes)) + sizes
    crc = _checksum(head + body)
    return head[:22] + struct.pack("<I", crc) + head[26:] + body


def _laced(packet: bytes) -> bytes:
    return b"\xff" * (len(packet) // 255) + bytes([len(packet) % 255])


def write(handle: BinaryIO, head: bytes, tags: bytes,
          audio: Iterable[tuple[bytes, int]], end: int | None = None) -> None:
    """A stream of ``audio``, each packet with the samples it holds at 48 kHz,
    behind the header packets ``head`` and ``tags``. ``end`` is the position
    of its last sample, counted from the start of the first packet, where that
    lies before the last packet's own end."""
    serial = random.getrandbits(32)
    number = 0

    def put(flags: int, position: int, sizes: bytes, body: bytes) -> None:
        nonlocal number
        handle.write(_page(flags, position, serial, number, sizes, body))
        number += 1

    def put_whole(flags: int, sizes: bytes, body: bytes, position: int,
                  last: int = 0) -> None:
        """One packet on pages of its own, however many it takes."""
        while len(sizes) > _MOST_SEGMENTS:
            put(flags, _NO_POSITION, sizes[:_MOST_SEGMENTS],
                body[:255 * _MOST_SEGMENTS])
            sizes = sizes[_MOST_SEGMENTS:]
            body = body[255 * _MOST_SEGMENTS:]
            flags = _CONTINUED
        put(flags | last, position, sizes, body)

    put(_FIRST, 0, _laced(head), head)
    put_whole(0, _laced(tags), tags, 0)

    position = paged = 0
    sizes: list[bytes] = []
    bodies: list[bytes] = []
    segments = 0

    def flush(last: int = 0) -> None:
        nonlocal segments, paged
        at = position if end is None or not last else min(position, end)
        if segments:
            put_whole(0, b"".join(sizes), b"".join(bodies), at, last)
        elif last:
            put(last, at, b"", b"")
        sizes.clear()
        bodies.clear()
        segments, paged = 0, position

    for packet, samples in audio:
        laced = _laced(packet)
        if segments and (segments + len(laced) > _MOST_SEGMENTS
                         or position - paged >= _PAGE_SAMPLES):
            flush()
        sizes.append(laced)
        bodies.append(packet)
        segments += len(laced)
        position += samples
    flush(_LAST)
