"""A DVD-Audio title set's track table, read off its ``ATS_XX_0.IFO``: the
titles of the set, and each title's tracks with their lengths, so audio
decoded from the set's ``.AOB`` files can be cut at the disc's own track
marks.

The layout is the one the DVD-Audio reverse-engineering notes give
(dvd-audio.sourceforge.io/spec): big-endian; the ``DVDAUDIO-ATS`` header in
sector 0; the title table in sector 1 - its title count, then 8-byte entries
whose last four bytes are each title record's offset from the sector's start;
and in each title record its track count, its length, and 20-byte track
records, each with its number, first time stamp and length. Times are 90 kHz
ticks.

Those notes are not sure of one offset - whether the track records start 16
or 18 bytes into a title record - so both are tried, and a reading is taken
only where it holds together: the tracks numbered 1 to N, their lengths
adding up to the title's. A table that holds together nowhere is None, and
the caller keeps the audio whole. Nothing here runs a tool or reads a file.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

__all__ = ["PTS_PER_SECOND", "Track", "Title", "read_ats", "track_times"]

PTS_PER_SECOND = 90000

_SECTOR = 2048
_HEADER = b"DVDAUDIO-ATS"
_TRACK_RECORD = 20
_TRACK_STARTS = (16, 18)

# How far a title's tracks may add up from its own length: a frame or two of
# rounding per track.
_SLACK_TICKS_PER_TRACK = PTS_PER_SECOND // 10


@dataclass
class Track:
    """One track of a title: its number in the title, its first time stamp
    and its length, in 90 kHz ticks."""

    number: int
    first_pts: int
    pts_length: int

    @property
    def seconds(self) -> float:
        return self.pts_length / PTS_PER_SECOND


@dataclass
class Title:
    """One title of the set: its length in ticks, and its tracks."""

    pts_length: int
    tracks: list[Track] = field(default_factory=list)

    @property
    def seconds(self) -> float:
        return self.pts_length / PTS_PER_SECOND


def _u16(data: bytes, offset: int) -> int:
    return struct.unpack_from(">H", data, offset)[0]


def _u32(data: bytes, offset: int) -> int:
    return struct.unpack_from(">I", data, offset)[0]


def _title(data: bytes, start: int) -> Title | None:
    """The title record at ``start``, read where it holds together."""
    if start + 16 > len(data):
        return None
    count = data[start + 2]
    length = _u32(data, start + 4)
    if not count or not length:
        return None
    for first in _TRACK_STARTS:
        tracks = []
        for number in range(count):
            at = start + first + number * _TRACK_RECORD
            if at + _TRACK_RECORD > len(data):
                break
            tracks.append(Track(data[at + 4], _u32(data, at + 6),
                                _u32(data, at + 10)))
        if len(tracks) != count \
                or [track.number for track in tracks] \
                != list(range(1, count + 1)) \
                or any(track.pts_length <= 0 for track in tracks):
            continue
        total = sum(track.pts_length for track in tracks)
        if abs(total - length) <= _SLACK_TICKS_PER_TRACK * count:
            return Title(length, tracks)
    return None


def read_ats(data: bytes) -> list[Title] | None:
    """The titles of a title set's ``ATS_XX_0.IFO`` (its bytes), or None
    where it is not one, or its track table does not hold together."""
    if not data.startswith(_HEADER) or len(data) < 2 * _SECTOR:
        return None
    table = _SECTOR
    count = _u16(data, table)
    if not 0 < count <= 99:
        return None
    titles = []
    for number in range(count):
        entry = table + 8 + number * 8
        if entry + 8 > len(data):
            return None
        title = _title(data, table + _u32(data, entry + 4))
        if title is None:
            return None
        titles.append(title)
    return titles


def track_times(titles: list[Title]) -> list[tuple[float, float]]:
    """Where each track of the set starts, and how long it runs, in seconds
    from the start of the set's audio: the titles one after the other, as
    their audio objects hold them, and each title's tracks back to back."""
    times = []
    start = 0
    for title in titles:
        position = start
        for track in title.tracks:
            times.append((position / PTS_PER_SECOND,
                          track.pts_length / PTS_PER_SECOND))
            position += track.pts_length
        start += title.pts_length
    return times
