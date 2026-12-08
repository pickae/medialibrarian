"""The files of a disc image's ISO 9660 file system, listed and read without
mounting it.

A DVD's image carries its files twice - in UDF, and in an ISO 9660 "bridge"
beside it, which is the simpler of the two to read - so a DVD-Audio's
``AUDIO_TS`` or a DVD-Video's ``VIDEO_TS`` can be told and copied out from
here. A Blu-ray's image is UDF alone: :func:`entries` finds no ISO 9660
file system on it, and answers None.

ISO 9660 keeps each file in one contiguous run of sectors (a file of 4 GiB or
more in several runs, one directory record each, which are joined here).
Nothing here runs a tool.
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass

__all__ = ["Entry", "entries", "copy_out"]

_SECTOR = 2048
_FIRST_DESCRIPTOR = 16
_LAST_DESCRIPTOR = 64

# A directory record's flags: a directory, and a file continued in the next
# record.
_DIRECTORY = 0x02
_MULTI_EXTENT = 0x80

# How deep the tree is read: a disc's own folders are one level down.
_MAX_DEPTH = 8


@dataclass
class Entry:
    """One file of the image: its path (``/``-separated, upper case as the
    image keeps it, without the ``;1`` version), and its runs of bytes as
    (offset in the image, length)."""

    path: str
    extents: list[tuple[int, int]]

    @property
    def size(self) -> int:
        return sum(length for _offset, length in self.extents)


def _records(handle, offset: int, length: int):
    """The directory records of the directory at ``offset``."""
    handle.seek(offset)
    data = handle.read(length)
    position = 0
    while position < len(data):
        size = data[position]
        if size == 0:
            # A record never crosses a sector: the rest of this one is
            # padding.
            position = (position // _SECTOR + 1) * _SECTOR
            continue
        record = data[position:position + size]
        position += size
        if len(record) < 34:
            break
        extent, data_length = struct.unpack_from("<I", record, 2)[0], \
            struct.unpack_from("<I", record, 10)[0]
        flags = record[25]
        name_length = record[32]
        name = record[33:33 + name_length]
        yield name, flags, extent * _SECTOR, data_length


def entries(path: str) -> list[Entry] | None:
    """Every file of the image at ``path``, or None when it holds no ISO 9660
    file system (or cannot be read)."""
    try:
        with open(path, "rb") as handle:
            root = None
            for number in range(_FIRST_DESCRIPTOR, _LAST_DESCRIPTOR):
                handle.seek(number * _SECTOR)
                descriptor = handle.read(_SECTOR)
                if len(descriptor) < _SECTOR or descriptor[1:6] != b"CD001":
                    return None
                if descriptor[0] == 1:
                    record = descriptor[156:190]
                    root = (struct.unpack_from("<I", record, 2)[0] * _SECTOR,
                            struct.unpack_from("<I", record, 10)[0])
                    break
                if descriptor[0] == 255:
                    return None
            if root is None:
                return None
            found: list[Entry] = []
            _walk(handle, root[0], root[1], "", found, 0, set())
            return found
    except OSError:
        return None


def _walk(handle, offset: int, length: int, prefix: str, found: list,
          depth: int, seen: set) -> None:
    if depth > _MAX_DEPTH or offset in seen:
        return
    seen.add(offset)
    pending: Entry | None = None
    for raw, flags, extent, size in list(_records(handle, offset, length)):
        if raw in (b"\x00", b"\x01"):
            continue
        name = raw.decode("latin-1").split(";", 1)[0].rstrip(".")
        path = prefix + name
        if flags & _DIRECTORY:
            _walk(handle, extent, size, path + "/", found, depth + 1, seen)
            continue
        if pending is not None and pending.path == path:
            pending.extents.append((extent, size))
        else:
            pending = Entry(path, [(extent, size)])
            found.append(pending)
        if not flags & _MULTI_EXTENT:
            pending = None


def copy_out(image: str, entry: Entry, target: str,
             chunk: int = 1 << 20) -> bool:
    """One file of the image copied out to ``target``; whether it was,
    whole."""
    try:
        with open(image, "rb") as source, open(target, "wb") as out:
            for offset, length in entry.extents:
                source.seek(offset)
                left = length
                while left > 0:
                    data = source.read(min(chunk, left))
                    if not data:
                        return False
                    out.write(data)
                    left -= len(data)
        return os.path.getsize(target) == entry.size
    except OSError:
        return False
