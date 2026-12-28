"""The editions of a Matroska file: the cuts one file holds, each with chapters
of its own.

A file can hold its footage once and play it as several cuts. Each cut is an
*edition*, and an *ordered* edition is a list of ranges the player skips
between. Two figures the usual tools give are then wrong: the container's
length is that of all the footage, including pieces only another cut plays,
and ffprobe runs the chapters of every edition together into one list, leaving
out each one that does not start later than all before it.

So a file that holds several cuts - more than one edition, an ordered one among
them - is read here, and spoken of by its *default* edition: the one flagged
so, else the first, which is what a player starts with. Every other file is what
the tools say it is, one with several editions of which none is ordered too:
each of those plays the file from end to end.

The editions are read from the file itself rather than with mkvextract: the
question is asked of every file a command looks at, and all but a few answer
no. Following the header's index to the chapters takes a fraction of a
millisecond where starting mkvextract takes over twenty, and a command that has
no other use for mkvtoolnix can ask it too. Chapters behind the footage that no
index names are missed that way, so a command about to write asks
:func:`holds_several`, which has mkvextract look as well.
"""

from __future__ import annotations

import itertools
import os
from collections.abc import Iterator, Sequence
from typing import BinaryIO, NamedTuple

from medialib.lib import toolcapture

__all__ = ["Chapter", "Edition", "default_edition", "editions",
           "holds_several", "running_time", "several"]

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
# index, and how many of its entries are followed, before a file is taken for
# damaged.
_MOST_ELEMENTS = 1000
_MOST_INDEXES = 8

# The seconds mkvextract is given to look for editions.
_LONGEST_LOOK = 120

_NANOSECONDS = 1e9

# How far apart, in seconds, two chapters may be and still follow each other.
_SAME_TIME = 0.001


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
    if at >= os.fstat(handle.fileno()).st_size:
        raise _DamagedError
    handle.seek(at)
    raw = handle.read(12)
    element, used = _number(raw, 0, True)
    size, used = _number(raw, used, False)
    return element, size, at + used


def _integer(raw: bytes) -> int:
    if len(raw) > 8:
        raise _DamagedError
    return int.from_bytes(raw, "big")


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
        if _SEEK_POSITION not in fields:
            continue
        target = _integer(fields.get(_SEEK_ID, b""))
        position = _integer(fields[_SEEK_POSITION])
        if target == _CHAPTERS:
            chapters.append(position)
        elif target == _SEEK_HEAD:
            indexes.append(position)
    return chapters, indexes


def _chapter_payloads(handle: BinaryIO) -> list[bytes]:
    """The file's chapter elements, in its own order: those before the
    footage, and those the index there names. An index entry that leads to
    anything else is passed over."""
    element, size, at = _header(handle, 0)
    if element != _EBML or size < 0:
        return []
    element, size, segment = _header(handle, at + size)
    if element != _SEGMENT:
        return []

    found: dict[int, bytes] = {}
    seen: set[int] = set()
    named: list[int] = []
    indexes: list[int] = []

    def read(at: int, element: int, size: int, start: int) -> None:
        seen.add(at)
        if element == _CHAPTERS:
            found[at] = _payload(handle, start, size)
        elif element == _SEEK_HEAD:
            chapters, more = _indexed(_payload(handle, start, size))
            named.extend(segment + position for position in chapters)
            indexes.extend(segment + position for position in more)

    at = segment
    for _ in range(_MOST_ELEMENTS):
        try:
            element, size, start = _header(handle, at)
            read(at, element, size, start)
        except _DamagedError:
            break
        if element == _CLUSTER or size < 0:
            break
        at = start + size

    for _ in range(_MOST_INDEXES):
        if not (named or indexes):
            break
        at = (named or indexes).pop(0)
        if at in seen:
            continue
        try:
            read(at, *_header(handle, at))
        except _DamagedError:
            continue
    return [found[at] for at in sorted(found)]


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
            start = _integer(value)
        elif element == _ATOM_END:
            end = _integer(value)
        elif element == _ATOM_HIDDEN:
            hidden = any(value)
        elif element == _ATOM_ENABLED:
            enabled = any(value)
        elif element == _ATOM_DISPLAY:
            # ffprobe has the last of a chapter's titles too.
            name = _first_string(value, _ATOM_STRING) or name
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
            return tuple(_edition(value)
                         for payload in _chapter_payloads(handle)
                         for element, value in _elements(payload)
                         if element == _EDITION)
    except (OSError, _DamagedError):
        return ()


def several(path: str) -> tuple[Edition, ...]:
    """The editions of a file that holds several cuts: more than one edition,
    an ordered one among them. Nothing for every other file."""
    found = editions(path)
    if len(found) > 1 and any(edition.ordered for edition in found):
        return found
    return ()


def joins(found: Sequence[Edition]) -> list[float]:
    """The times in the file that a player playing one of ``found`` jumps to, in order:
    where a chapter of an ordered cut does not start where the one before it ended."""
    return sorted({chapter.start for edition in found if edition.ordered
                   for before, chapter in itertools.pairwise(
                       (Chapter(0.0, 0.0, ""), *edition.chapters))
                   if abs(chapter.start - before.end) > _SAME_TIME})


def _is_matroska(path: str) -> bool:
    try:
        with open(path, "rb") as handle:
            return _header(handle, 0)[0] == _EBML
    except (OSError, _DamagedError):
        return False


def holds_several(path: str) -> bool:
    """:func:`several` for a command about to replace the file's chapters or
    the file: where that finds no cuts, mkvextract is asked too, which also
    finds chapters no index names. Without an answer from it the first one
    stands."""
    if several(path):
        return True
    if not _is_matroska(path):
        return False
    # The tags are counted rather than the XML parsed: a title goes into it as
    # the file has it, which can be bytes no XML may hold.
    said = toolcapture.stdout_of(["mkvextract", path, "chapters",
                                  "--output-charset", "UTF-8", "-"],
                                 errors="replace", timeout=_LONGEST_LOOK)
    return (said.count("<EditionEntry>") > 1
            and "<EditionFlagOrdered>1</EditionFlagOrdered>" in said)


def default_edition(found: Sequence[Edition]) -> Edition:
    """The edition of ``found``, which is not empty, that a player starts
    with."""
    return next((edition for edition in found if edition.default), found[0])


def running_time(path: str, seconds: float) -> float:
    """How long the file at ``path`` plays, given the ``seconds`` its container
    states: the default edition's length where the file holds several."""
    found = several(path)
    return (default_edition(found).seconds or seconds) if found else seconds
