"""Raw CD images - a ``.bin`` or ``.img`` and the cue sheet that lays it out -
read: where each audio track's sectors are, and the cue sheet of those tracks
once they are one audio file of their own.

A raw image is every sector of the disc, 2352 bytes each, audio and data
alike, and the cue sheet says which track starts at which sector of which
file. Audio sectors are 16-bit stereo PCM at 44.1 kHz, little-endian in a
``BINARY`` file and big-endian in a ``MOTOROLA`` one. A data track - the
CD-ROM part of a mixed-mode disc, ahead of the music, or of an enhanced CD,
after it - is no audio, and is left out.

:func:`read_cue` reads the sheet, :func:`layout` works out the audio's byte
ranges and the times each track starts at in the joined audio, and
:func:`audio_cue` writes the sheet for that audio. Nothing here runs a tool
or writes a file.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

from medialib.lib import cuechapters

__all__ = [
    "SECTOR_BYTES",
    "FRAMES_PER_SECOND",
    "CueTrack",
    "CueSheet",
    "Segment",
    "Layout",
    "read_cue",
    "parse_cue",
    "image_files",
    "byte_order",
    "layout",
    "audio_cue",
    "cue_of_starts",
]

# A raw sector's size, audio or data; and a cue sheet's frames, which are
# sectors: 75 to the second.
SECTOR_BYTES = 2352
FRAMES_PER_SECOND = cuechapters.CUE_FRAMES_PER_SECOND

# The FILE types a raw image is given: little-endian, and big-endian.
_RAW_TYPES = {"BINARY": "little", "MOTOROLA": "big"}

_FILE = re.compile(r'^FILE\s+(?:"([^"]*)"|(\S+))\s+(\S+)\s*$', re.I)
_TRACK = re.compile(r"^TRACK\s+(\d+)\s+(\S+)\s*$", re.I)
_INDEX = re.compile(r"^INDEX\s+(\d+)\s+(\d+):(\d{1,2}):(\d{1,2})\s*$", re.I)


@dataclass
class CueTrack:
    """One track of a cue sheet: its number, its mode (``AUDIO``, or a data
    mode such as ``MODE1/2352``), the file it is in (an index into the
    sheet's files), its indexes in frames from that file's start, and the
    other lines it carries - title, performer, ISRC, flags."""

    number: int
    mode: str
    file: int
    indexes: dict[int, int] = field(default_factory=dict)
    lines: list[str] = field(default_factory=list)

    @property
    def audio(self) -> bool:
        return self.mode.upper() == "AUDIO"

    @property
    def start(self) -> int:
        """Where the track's sectors begin: its pregap's start where the
        image holds one (INDEX 00), else INDEX 01."""
        return min(self.indexes.values()) if self.indexes else 0


@dataclass
class CueSheet:
    """A cue sheet: the lines before its first file (the album's title,
    performer, catalogue number), its files as (name, type), and its
    tracks."""

    header: list[str] = field(default_factory=list)
    files: list[tuple[str, str]] = field(default_factory=list)
    tracks: list[CueTrack] = field(default_factory=list)


@dataclass(frozen=True)
class Segment:
    """A run of audio to take from one of the image's files: the file (an
    index into the sheet's files), and the sectors from ``start`` up to
    ``end``."""

    file: int
    start: int
    end: int

    @property
    def frames(self) -> int:
        return self.end - self.start


@dataclass
class Layout:
    """Where the audio of an image is: the segments, in order, that joined
    make the audio file; each audio track with its indexes moved to that
    file's clock; and how many data tracks were left out. ``refused`` says
    why the image cannot be read as audio, where it cannot."""

    segments: list[Segment] = field(default_factory=list)
    tracks: list[CueTrack] = field(default_factory=list)
    data_tracks: int = 0
    refused: str = ""

    @property
    def frames(self) -> int:
        return sum(segment.frames for segment in self.segments)

    @property
    def seconds(self) -> float:
        return self.frames / FRAMES_PER_SECOND


def read_cue(path: str) -> CueSheet:
    """The cue sheet at ``path``, read whichever encoding its ripper wrote it
    in; an empty sheet for one that cannot be read."""
    try:
        with open(path, "rb") as handle:
            raw = handle.read()
    except OSError:
        return CueSheet()
    return parse_cue(cuechapters.decode_cue(raw))


def parse_cue(text: str) -> CueSheet:
    """A cue sheet's text, read into a :class:`CueSheet`."""
    sheet = CueSheet()
    track: CueTrack | None = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        found = _FILE.match(line)
        if found:
            sheet.files.append((found.group(1) if found.group(1) is not None
                                else found.group(2), found.group(3).upper()))
            track = None
            continue
        found = _TRACK.match(line)
        if found and sheet.files:
            track = CueTrack(int(found.group(1)), found.group(2).upper(),
                             len(sheet.files) - 1)
            sheet.tracks.append(track)
            continue
        found = _INDEX.match(line)
        if found and track is not None:
            minutes, seconds, frames = (int(found.group(number))
                                        for number in (2, 3, 4))
            track.indexes[int(found.group(1))] = \
                (minutes * 60 + seconds) * FRAMES_PER_SECOND + frames
            continue
        if track is not None:
            track.lines.append(line)
        elif not sheet.files:
            sheet.header.append(line)
    return sheet


def image_files(sheet: CueSheet, folder: str) -> list[str] | None:
    """The image's files on disk, one per FILE of the sheet - found beside
    it in ``folder`` by name, the case set aside, as rippers' sheets name
    them with whatever path and case they had - or None when the sheet is no
    raw image's: a file of another type (``WAVE``, ``MP3``), or one that is
    not there."""
    if not sheet.files:
        return None
    try:
        present = {name.casefold(): name for name in os.listdir(folder)}
    except OSError:
        return None
    found = []
    for name, kind in sheet.files:
        if kind not in _RAW_TYPES:
            return None
        base = name.replace("\\", "/").rsplit("/", 1)[-1]
        actual = present.get(base.casefold())
        if actual is None or not os.path.isfile(os.path.join(folder, actual)):
            return None
        found.append(os.path.join(folder, actual))
    return found


def byte_order(sheet: CueSheet, file: int) -> str:
    """``little`` or ``big``: how a file of the image keeps its samples."""
    return _RAW_TYPES.get(sheet.files[file][1], "little")


def layout(sheet: CueSheet, sizes: list[int]) -> Layout:
    """Where the audio of a raw image is, its files ``sizes`` bytes long.

    A track runs from its start (:attr:`CueTrack.start`) to the next track's
    start in the same file, or to the file's end. The audio tracks' runs are
    joined in the sheet's order, and each audio track's indexes are moved to
    where it starts in the joined audio; a data track's run is left out."""
    result = Layout()
    if not sheet.tracks:
        result.refused = "the cue sheet lists no track"
        return result
    if len(sizes) != len(sheet.files):
        result.refused = "the cue sheet's files are not all there"
        return result
    out = 0
    for file_index, size in enumerate(sizes):
        in_file = [track for track in sheet.tracks if track.file == file_index]
        total = size // SECTOR_BYTES
        for position, track in enumerate(in_file):
            if 1 not in track.indexes:
                result.refused = "track %d has no INDEX 01" % track.number
                return result
            start = track.start
            end = in_file[position + 1].start if position + 1 < len(in_file) \
                else total
            if not 0 <= start < end <= total:
                result.refused = ("track %d does not fit the image: the cue "
                                  "sheet is another disc's" % track.number)
                return result
            if not track.audio and not track.mode.endswith("/2352"):
                # A data sector kept at 2048 or 2336 bytes: the sectors
                # are not all one size, and no frame can be found by its
                # number.
                result.refused = ("track %d keeps its data sectors as %s, "
                                  "not raw" % (track.number, track.mode))
                return result
            if not track.audio:
                result.data_tracks += 1
                continue
            result.segments.append(Segment(file_index, start, end))
            result.tracks.append(CueTrack(
                track.number, track.mode, 0,
                {number: out + frame - start
                 for number, frame in sorted(track.indexes.items())},
                list(track.lines)))
            out += end - start
    if not result.tracks:
        result.refused = "the disc holds no audio track: a data disc"
    return result


def _clock(frames: int) -> str:
    minutes, rest = divmod(frames, 60 * FRAMES_PER_SECOND)
    seconds, frame = divmod(rest, FRAMES_PER_SECOND)
    return "%02d:%02d:%02d" % (minutes, seconds, frame)


def audio_cue(sheet: CueSheet, found: Layout, audio_name: str) -> str:
    """The cue sheet of the joined audio, named ``audio_name``: the album's
    lines as they were, one ``WAVE`` file, and the audio tracks numbered
    from 1 with their own lines and their indexes on the audio's clock."""
    quoted = audio_name.replace('"', "'")
    lines = list(sheet.header) + ['FILE "%s" WAVE' % quoted]
    for number, track in enumerate(found.tracks, 1):
        lines.append("  TRACK %02d AUDIO" % number)
        lines += ["    " + line for line in track.lines]
        lines += ["    INDEX %02d %s" % (index, _clock(frame))
                  for index, frame in sorted(track.indexes.items())]
    return "\n".join(lines) + "\n"


def cue_of_starts(audio_name: str, starts: list[float],
                  titles: list[str] | None = None,
                  header: list[str] | None = None) -> str:
    """A cue sheet for one audio file named ``audio_name`` whose tracks start
    at ``starts`` seconds - a disc's chapters - each titled from ``titles``
    where it says something; ``header`` the album's lines."""
    quoted = audio_name.replace('"', "'")
    lines = list(header or []) + ['FILE "%s" WAVE' % quoted]
    for number, start in enumerate(starts, 1):
        lines.append("  TRACK %02d AUDIO" % number)
        title = (titles[number - 1] if titles and number <= len(titles)
                 else "").replace('"', "'").strip()
        if title:
            lines.append('    TITLE "%s"' % title)
        frame = int(round(max(start, 0) * FRAMES_PER_SECOND))
        lines.append("    INDEX 01 %s" % _clock(frame))
    return "\n".join(lines) + "\n"
