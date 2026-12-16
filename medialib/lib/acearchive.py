"""What an ACE archive holds, read from its own headers.

unace writes wherever a member's name points - through ``..`` and to absolute
paths alike - and its listing shortens a long name, which can hide exactly that.
So the names are read here instead, whole, and judged by
:mod:`medialib.lib.archives` before unace is started.

Everything unexpected is an :class:`AceError`: a header this reads differently
from unace would be a member nobody checked.
"""

from __future__ import annotations

import os
import struct
import zlib
from typing import BinaryIO

__all__ = ["AceError", "members"]

_MAGIC = b"**ACE**"
# The header flags this acts on. The first two say how wide the count of data
# bytes after the header is.
_DATA_32 = 0x0001
_DATA_64 = 0x0002
_SPLIT_ARCHIVE = 0x0800
_SPLIT_MEMBER = 0x1000 | 0x2000
_PROTECTED = 0x4000
# Header types: the archive's own, a member with 32- or 64-bit sizes, and the
# recovery records that hold no member.
_MAIN = 0
_FILE_32 = 1
_FILE_64 = 3
_RECOVERY = (2, 4, 5)
_FOLDER_ATTRIBUTE = 0x10


class AceError(ValueError):
    """The archive cannot be read, or not safely."""


def members(path: str) -> list[tuple[str, str]]:
    """Every member as ``(name, kind)``, kind ``file`` or ``dir``, with ``/``
    between folders. Raises :class:`AceError`, or OSError."""
    size = os.path.getsize(path)
    found = []
    with open(path, "rb") as handle:
        kind, flags, body = _header(handle)
        if kind != _MAIN or body[:len(_MAGIC)] != _MAGIC:
            raise AceError("not an ACE archive")
        if flags & _SPLIT_ARCHIVE:
            raise AceError("one volume of a split archive")
        while handle.tell() < size:
            kind, flags, body = _header(handle)
            try:
                if kind in (_FILE_32, _FILE_64):
                    found.append(_member(kind, flags, body))
                elif kind not in _RECOVERY:
                    raise AceError("a header of unknown type %d" % kind)
                data = 0
                if flags & _DATA_64:
                    data = struct.unpack_from("<Q", body)[0]
                elif flags & _DATA_32:
                    data = struct.unpack_from("<I", body)[0]
            except struct.error:
                raise AceError("a header is cut short") from None
            if handle.tell() + data > size:
                raise AceError("it is cut short")
            handle.seek(data, os.SEEK_CUR)
    return found


def _header(handle: BinaryIO) -> tuple[int, int, bytes]:
    """The next header as (type, flags, the rest of it)."""
    start = handle.read(4)
    if len(start) < 4:
        raise AceError("it is cut short")
    checksum, length = struct.unpack("<HH", start)
    block = handle.read(length)
    if length < 3 or len(block) < length:
        raise AceError("a header is cut short")
    # ACE keeps the CRC-32 without its final inversion, and half of it here.
    if (zlib.crc32(block) ^ 0xFFFFFFFF) & 0xFFFF != checksum:
        raise AceError("a header is damaged")
    kind, flags = struct.unpack_from("<BH", block)
    return kind, flags, block[3:]


def _member(kind: int, flags: int, body: bytes) -> tuple[str, str]:
    if not flags & (_DATA_64 if kind == _FILE_64 else _DATA_32):
        raise AceError("a member without a size")
    if flags & _PROTECTED:
        raise AceError("it is password-protected")
    if flags & _SPLIT_MEMBER:
        raise AceError("one volume of a split archive")
    sizes = 16 if kind == _FILE_64 else 8
    # Date, attributes, CRC, method, level, parameters, reserved, name length.
    fields = struct.unpack_from("<IIIBBHHH", body, sizes)
    attributes, length = fields[1], fields[-1]
    start = sizes + struct.calcsize("<IIIBBHHH")
    raw = body[start:start + length]
    if len(raw) < length:
        raise AceError("a header is cut short")
    if any(byte < 32 for byte in raw):
        raise AceError("a member's name holds control characters")
    name = raw.decode("utf-8", "replace").replace("\\", "/")
    return name, "dir" if attributes & _FOLDER_ATTRIBUTE else "file"
