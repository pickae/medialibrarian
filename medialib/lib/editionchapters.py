"""The editions of a Matroska file: the cuts one file holds, each with chapters
of its own.

A file can hold its footage once and play it as several cuts. Each cut is an
*edition*, and an *ordered* edition is a list of ranges the player skips
between. Two figures the usual tools give are then wrong: the container's
length is that of all the footage, including pieces only another cut plays,
and ffprobe runs the chapters of every edition together into one list, leaving
out each one that does not start later than all before it.

So a file with more than one edition is read here, and spoken of by its
*default* edition: the one flagged so, else the first, which is what a player
starts with. A file with one edition or none is what the tools say it is.

The editions are read from the file itself rather than with mkvextract: the
question is asked of every file a command looks at, and all but a few answer
no. Following the header's index to the chapters takes a fraction of a
millisecond where starting mkvextract takes over twenty, and a command that has
no other use for mkvtoolnix can ask it too.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Sequence
from typing import BinaryIO, NamedTuple

__all__ = ["Chapter", "Edition", "default_edition", "editions",
           "running_time", "several"]

# The Matroska elements read, by id.
_EBML = 0x1A45DFA3
_SEGMENT = 0x18538067
_SEEK_HEAD = 0x114D9B74
_SEEK = 0x4DBB
_SEEK_ID = 0x53AB
_SEEK_POSITION = 0x53AC
_CLUSTER = 0x1F43B675
_CHAPTERS = 0x1043A770
_EDITION = 0x45B9
_EDITION_DEFAULT = 0x45DB
_EDITION_ORDERED = 0x45DD
_EDITION_DISPLAY = 0x4520
_EDITION_STRING = 0x4521
_ATOM = 0xB6
_ATOM_START = 0x91
_ATOM_END = 0x92
_ATOM_HIDDEN = 0x98
_ATOM_ENABLED = 0x4598
_ATOM_DISPLAY = 0x80
_ATOM_STRING = 0x85

# The largest index or chapter element read into memory. Real ones are a few
# kilobytes; a size past this is a damaged file.
_LARGEST = 16 * 1024 * 1024

# How many elements in front of the footage are stepped over looking for the
# index, and how many indexes are followed, before a file is taken for damaged.
_MOST_ELEMENTS = 1000
_MOST_INDEXES = 8

_NANOSECONDS = 1e9


class Chapter(NamedTuple):
    """One chapter, in seconds of the file's own time. ``end`` is ``start``
    where the file states none. A ``hidden`` chapter is played and not listed;
    one that is not ``enabled`` is neither."""

    start: float
    end: float
    name: str
    hidden: bool = False
    enabled: bool = True


class Edition(NamedTuple):
    """One cut: its name ("" for none) and its chapters in the order they are
    played."""

    name: str
    default: bool
    ordered: bool
    chapters: tuple[Chapter, ...]

    @property
    def seconds(self) -> float:
        """How long an ordered edition plays; 0 for one that is not ordered,
        which plays the file from end to end."""
        if not self.ordered:
            return 0.0
        return sum(max(0.0, chapter.end - chapter.start)
                   for chapter in self.chapters if chapter.enabled)

    def played_marks(self) -> tuple[tuple[float, str], ...]:
        """(start, name) of each chapter listed, where the viewer meets it:
        counted from the start of the cut rather than of the file."""
        if not self.ordered:
            return self.file_marks()
        marks = []
        at = 0.0
        for chapter in self.chapters:
            if not chapter.enabled:
                continue
            if not chapter.hidden:
                marks.append((at, chapter.name))
            at += max(0.0, chapter.end - chapter.start)
        return tuple(marks)

    def file_marks(self) -> tuple[tuple[float, str], ...]:
        """(start, name) of each chapter listed, in the file's own time and
        order: for a track taken out of the file, which holds all of it."""
        return tuple(sorted(
            ((chapter.start, chapter.name) for chapter in self.chapters
             if chapter.enabled and not chapter.hidden),
            key=lambda mark: mark[0]))


class _DamagedError(Exception):
    """The bytes are not the Matroska they were read as."""


def _number(raw: bytes, at: int, keep_marker: bool) -> tuple[int, int]:
    """The variable-length number at ``at`` and where it ends. An id keeps the
    bit that says its length; a size drops it, and is -1 when it is all ones,
    which means unknown."""
    if at >= len(raw) or not raw[at]:
        raise _DamagedError
    length = 9 - raw[at].bit_length()
    if at + length > len(raw):
        raise _DamagedError
    value = int.from_bytes(raw[at:at + length], "big")
    if not keep_marker:
        value &= (1 << (7 * length)) - 1
        if value == (1 << (7 * length)) - 1:
            value = -1
    return value, at + length


def _elements(raw: bytes) -> Iterator[tuple[int, bytes]]:
    """The (id, payload) of each element in ``raw``."""
    at = 0
    while at < len(raw):
        element, at = _number(raw, at, True)
        size, at = _number(raw, at, False)
        if size < 0 or at + size > len(raw):
            raise _DamagedError
        yield element, raw[at:at + size]
        at += size


def _header(handle: BinaryIO, at: int) -> tuple[int, int, int]:
    """(id, size, where the payload starts) of the element at ``at``."""
    handle.seek(at)
    raw = handle.read(12)
    element, used = _number(raw, 0, True)
    size, used = _number(raw, used, False)
    return element, size, at + used


def _payload(handle: BinaryIO, at: int, size: int) -> bytes:
    if not 0 <= size <= _LARGEST:
        raise _DamagedError
    handle.seek(at)
    raw = handle.read(size)
    if len(raw) != size:
        raise _DamagedError
    return raw


def _indexed(raw: bytes) -> tuple[list[int], list[int]]:
    """Where an index says the chapters and further indexes are, counted from
    the start of the segment's payload."""
    chapters: list[int] = []
    indexes: list[int] = []
    for element, entry in _elements(raw):
        if element != _SEEK:
            continue
        fields = dict(_elements(entry))
        target = int.from_bytes(fields.get(_SEEK_ID, b""), "big")
        position = int.from_bytes(fields.get(_SEEK_POSITION, b""), "big")
        if target == _CHAPTERS:
            chapters.append(position)
        elif target == _SEEK_HEAD:
            indexes.append(position)
    return chapters, indexes


def _chapters_payload(handle: BinaryIO) -> bytes:
    """The file's chapter element, b"" when it has none: taken from what comes
    before the footage, or from where the index there says it is."""
    element, size, at = _header(handle, 0)
    if element != _EBML or size < 0:
        return b""
    element, size, segment = _header(handle, at + size)
    if element != _SEGMENT:
        return b""
    whole = os.fstat(handle.fileno()).st_size
    end = whole if size < 0 else min(whole, segment + size)

    indexes: list[int] = []
    seen: set[int] = set()
    at = segment
    for _ in range(_MOST_ELEMENTS):
        if at >= end:
            break
        element, size, start = _header(handle, at)
        if element == _CHAPTERS:
            return _payload(handle, start, size)
        if element == _SEEK_HEAD:
            seen.add(at)
            chapters, more = _indexed(_payload(handle, start, size))
            if chapters:
                return _element_at(handle, segment + chapters[0], _CHAPTERS)
            indexes += more
        if element == _CLUSTER or size < 0:
            break
        at = start + size

    while indexes and len(seen) < _MOST_INDEXES:
        at = segment + indexes.pop(0)
        if at in seen:
            continue
        seen.add(at)
        chapters, more = _indexed(_element_at(handle, at, _SEEK_HEAD))
        if chapters:
            return _element_at(handle, segment + chapters[0], _CHAPTERS)
        indexes += more
    return b""


def _element_at(handle: BinaryIO, at: int, wanted: int) -> bytes:
    element, size, start = _header(handle, at)
    if element != wanted:
        raise _DamagedError
    return _payload(handle, start, size)


def _text(raw: bytes) -> str:
    return raw.split(b"\0", 1)[0].decode("utf-8", "replace")


def _first_string(display: bytes, wanted: int) -> str:
    return next((_text(value) for element, value in _elements(display)
                 if element == wanted), "")


def _chapter(raw: bytes) -> Chapter:
    start = end = 0
    name = ""
    hidden, enabled = False, True
    for element, value in _elements(raw):
        if element == _ATOM_START:
            start = int.from_bytes(value, "big")
        elif element == _ATOM_END:
            end = int.from_bytes(value, "big")
        elif element == _ATOM_HIDDEN:
            hidden = any(value)
        elif element == _ATOM_ENABLED:
            enabled = any(value)
        elif element == _ATOM_DISPLAY:
            name = name or _first_string(value, _ATOM_STRING)
    return Chapter(start / _NANOSECONDS, max(start, end) / _NANOSECONDS, name,
                   hidden, enabled)


def _edition(raw: bytes) -> Edition:
    name = ""
    default = ordered = False
    chapters = []
    for element, value in _elements(raw):
        if element == _EDITION_DEFAULT:
            default = any(value)
        elif element == _EDITION_ORDERED:
            ordered = any(value)
        elif element == _EDITION_DISPLAY:
            name = name or _first_string(value, _EDITION_STRING)
        elif element == _ATOM:
            chapters.append(_chapter(value))
    return Edition(name, default, ordered, tuple(chapters))


def editions(path: str) -> tuple[Edition, ...]:
    """The editions of the file at ``path``, in its own order. None for a file
    that is not Matroska, is damaged, or cannot be read."""
    try:
        with open(path, "rb") as handle:
            return tuple(_edition(value) for element, value
                         in _elements(_chapters_payload(handle))
                         if element == _EDITION)
    except (OSError, _DamagedError):
        return ()


def several(path: str) -> tuple[Edition, ...]:
    """The editions of a file that holds more than one, and nothing for every
    other file."""
    found = editions(path)
    return found if len(found) > 1 else ()


def default_edition(found: Sequence[Edition]) -> Edition:
    """The edition of ``found``, which is not empty, that a player starts
    with."""
    return next((edition for edition in found if edition.default), found[0])


def running_time(path: str, seconds: float) -> float:
    """How long the file at ``path`` plays, given the ``seconds`` its container
    states: the default edition's length where the file holds several."""
    found = several(path)
    return (default_edition(found).seconds or seconds) if found else seconds
