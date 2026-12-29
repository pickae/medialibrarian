"""The packets of a Matroska file with one video track, read and written again without a
remux: everything the file says of its track stays as it is, byte for byte, and so does
the time of every packet.

ffmpeg writes such a file for a video encode. :func:`read` gives its packets, and
:func:`rewrite` writes the file again with each packet, and the track's private data,
replaced. The index and the seek table are left out, since every place in them has moved:
the copy is for a tool that reads it from start to end, as the mux does.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from typing import BinaryIO, NamedTuple

__all__ = ["Packet", "Unreadable", "read", "rewrite"]

_SEGMENT, _CLUSTER, _TRACKS, _TRACK = 0x18538067, 0x1F43B675, 0x1654AE6B, 0xAE
_PRIVATE, _GROUP, _BLOCK, _SIMPLE = 0x63A2, 0xA0, 0xA1, 0xA3
_TIME, _POSITION, _PREVIOUS = 0xE7, 0xA7, 0xAB
_INFO, _TICK = 0x1549A966, 0x2AD7B1
_INDEX, _SEEK, _VOID, _CHECKSUM = 0x1C53BB6B, 0x114D9B74, 0xEC, 0xBF

# A size that says the element runs to the end of what holds it.
_OPEN = b"\x01" + b"\xff" * 7


class Unreadable(ValueError):
    """The file is not laid out as this expects."""


class _Element(NamedTuple):
    kind: int
    content: int
    end: int


def _number(handle: BinaryIO, keep_mark: bool) -> tuple[int, int]:
    """A Matroska number and how many bytes it took: an id with its length mark, a
    size without, or -1 for a size that is not known."""
    first = handle.read(1)
    if not first or not first[0]:
        raise Unreadable("no element where one should be")
    length = 9 - first[0].bit_length()
    data = first + handle.read(length - 1)
    if len(data) != length:
        raise Unreadable("the file ends in an element")
    value = int.from_bytes(data, "big")
    if keep_mark:
        return value, length
    bits = 7 * length
    value &= (1 << bits) - 1
    return (-1 if value == (1 << bits) - 1 else value), length


def _elements(handle: BinaryIO, start: int, end: int) -> Iterator[_Element]:
    """The elements between two places. The handle can be moved between them."""
    at = start
    while at < end:
        handle.seek(at)
        kind, first = _number(handle, True)
        size, second = _number(handle, False)
        content = at + first + second
        if size < 0:
            if kind != _SEGMENT:
                raise Unreadable("an element of no known size")
            size = end - content
        if content + size > end:
            raise Unreadable("an element runs past the one that holds it")
        yield _Element(kind, content, content + size)
        at = content + size


def _segment(handle: BinaryIO) -> _Element:
    end = os.fstat(handle.fileno()).st_size
    for one in _elements(handle, 0, end):
        if one.kind == _SEGMENT:
            return one
    raise Unreadable("no segment in it")


def _content(handle: BinaryIO, one: _Element) -> bytes:
    handle.seek(one.content)
    return handle.read(one.end - one.content)


def _split(block: bytes) -> int:
    """Where the packet in a block starts, after its track, time and flags."""
    if not block[0] & 0x80:
        raise Unreadable("more tracks than one")
    if block[3] & 0x06:
        raise Unreadable("several packets in a block")
    return 4


class Packet(NamedTuple):
    """A packet, and the time it is shown at, in seconds."""

    time: float
    data: bytes


def _packet(block: bytes, clock: int, tick: float) -> Packet:
    at = _split(block)
    return Packet((clock + int.from_bytes(block[1:3], "big", signed=True)) * tick,
                  block[at:])


def read(path: str) -> Iterator[Packet]:
    """Every packet of ``path``, in the order they are stored."""
    with open(path, "rb") as handle:
        segment = _segment(handle)
        tick, clock = 0.001, 0
        for part in _elements(handle, segment.content, segment.end):
            if part.kind == _INFO:
                for one in _elements(handle, part.content, part.end):
                    if one.kind == _TICK:
                        tick = int.from_bytes(_content(handle, one), "big") / 1e9
            if part.kind != _CLUSTER:
                continue
            for one in _elements(handle, part.content, part.end):
                if one.kind == _TIME:
                    clock = int.from_bytes(_content(handle, one), "big")
                elif one.kind == _SIMPLE:
                    yield _packet(_content(handle, one), clock, tick)
                elif one.kind == _GROUP:
                    for inner in _elements(handle, one.content, one.end):
                        if inner.kind == _BLOCK:
                            yield _packet(_content(handle, inner), clock, tick)


def _element(kind: int, content: bytes) -> bytes:
    size = len(content)
    # Eight bytes are always enough, and one is the most common.
    length = next(count for count in range(1, 9) if size < (1 << 7 * count) - 1)
    return (kind.to_bytes((kind.bit_length() + 7) // 8, "big")
            + (size | 1 << 7 * length).to_bytes(length, "big") + content)


def _track(handle: BinaryIO, holder: _Element, private: Callable[[bytes], bytes]) -> bytes:
    """The content of the track list, or of the track in it, with its private data
    replaced. A checksum over what has changed is left out."""
    out = b""
    for one in _elements(handle, holder.content, holder.end):
        if one.kind == _CHECKSUM:
            continue
        if one.kind == _TRACK:
            out += _element(_TRACK, _track(handle, one, private))
        elif one.kind == _PRIVATE:
            out += _element(_PRIVATE, private(_content(handle, one)))
        else:
            out += _element(one.kind, _content(handle, one))
    return out


def _cluster(handle: BinaryIO, cluster: _Element, packet: Callable[[bytes], bytes]) -> bytes:
    def replaced(block: bytes) -> bytes:
        at = _split(block)
        return block[:at] + packet(block[at:])

    out = []
    for one in _elements(handle, cluster.content, cluster.end):
        if one.kind in (_POSITION, _PREVIOUS, _CHECKSUM):
            continue
        if one.kind == _SIMPLE:
            out.append(_element(_SIMPLE, replaced(_content(handle, one))))
        elif one.kind == _GROUP:
            out.append(_element(_GROUP, b"".join(
                _element(inner.kind, replaced(_content(handle, inner))
                         if inner.kind == _BLOCK else _content(handle, inner))
                for inner in _elements(handle, one.content, one.end))))
        else:
            out.append(_element(one.kind, _content(handle, one)))
    return b"".join(out)


def rewrite(path: str, dest: str, packet: Callable[[bytes], bytes],
            private: Callable[[bytes], bytes]) -> None:
    """``path`` written again as ``dest``, with ``packet`` of every packet in it, asked
    in the order they are stored, and ``private`` of the track's private data."""
    with open(path, "rb") as handle, open(dest, "wb") as out:
        segment = _segment(handle)
        handle.seek(0)
        head = b""
        for one in _elements(handle, 0, segment.end):
            if one.kind == _SEGMENT:
                break
            head += _element(one.kind, _content(handle, one))
        out.write(head + _SEGMENT.to_bytes(4, "big") + _OPEN)
        for one in _elements(handle, segment.content, segment.end):
            if one.kind in (_INDEX, _SEEK, _VOID, _CHECKSUM):
                continue
            if one.kind == _TRACKS:
                out.write(_element(_TRACKS, _track(handle, one, private)))
            elif one.kind == _CLUSTER:
                out.write(_element(_CLUSTER, _cluster(handle, one, packet)))
            else:
                out.write(_element(one.kind, _content(handle, one)))
