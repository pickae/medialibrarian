"""Is every part of a film there, and in its place?

A file can be as long as its source and still lack a stretch of its sound, or
hold it minutes ahead of the picture it belongs to, where a player that seeks
stays silent. Both show in the packets: when each one plays, and in which order
they lie in the file. ffprobe lists them without decoding anything.

:func:`read` finds what is wrong with one file, :func:`added` what is wrong with
a file that is not wrong with its source.
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from medialib.lib import formatting, mediaprobe

__all__ = ["Gap", "added", "measure", "read"]

# How far the sound may lie ahead of its picture, in seconds. A muxer that writes
# in step stays within a fraction of one.
LEAD = 2.0

# How long a track may have nothing before it is a gap. Sound comes end to end;
# a picture that stands still may be held for a second at a variable frame rate.
SILENT = {"audio": 1.0, "video": 2.0}

# How far a sound track may start after the picture or stop before it, and the
# picture stop before the last of the sound. Tracks seldom end together.
APART = 5.0

# How exactly a gap has to lie where the source has one to be the same gap.
SAME = 1.0


@dataclass(frozen=True)
class Gap:
    """One thing wrong with a file. ``track`` counts the tracks of its ``kind``
    from 0, and ``at`` the seconds from the picture's first frame."""

    what: str  # "missing", "ahead" or "empty"
    kind: str
    track: int = 0
    at: float = 0.0
    seconds: float = 0.0

    def __str__(self) -> str:
        name = "the picture" if self.kind == "video" \
            else "audio track %d" % (self.track + 1)
        if self.what == "empty":
            return name + " is empty"
        where = "%.1f s at %s" % (
            self.seconds, formatting.fmt_hms("%.3f" % max(0.0, self.at)))
        if self.what == "ahead":
            return "%s lies up to %s ahead of the picture" % (name, where)
        return "%s has nothing for %s" % (name, where)


def _tracks(path: str) -> dict[int, tuple[str, int]]:
    """The kind and number of the picture and of every sound track, by index."""
    found: dict[int, tuple[str, int]] = {}
    for stream in mediaprobe.document(path, "-show_streams").get("streams", []):
        kind = stream.get("codec_type")
        if kind not in SILENT or stream.get("disposition", {}).get("attached_pic"):
            continue
        number = sum(held == kind for held, _number in found.values())
        if kind == "audio" or not number:
            found[stream["index"]] = (kind, number)
    return found


class _Track:
    """What was seen of one track so far."""

    def __init__(self) -> None:
        self.first: float | None = None
        self.last = 0.0
        self.holes: list[tuple[float, float]] = []
        # How far it lay ahead of the picture at most, and where.
        self.lead = self.lead_at = 0.0


def measure(rows: Iterable[str], kinds: dict[int, tuple[str, int]]) -> list[Gap]:
    """The gaps that ffprobe's packet ``rows`` show, "index,pts,dts" in the order
    they lie in the file, for the tracks in ``kinds``."""
    seen = {index: _Track() for index in kinds}
    picture = next((index for index, (kind, _number) in kinds.items()
                    if kind == "video"), None)
    for row in rows:
        fields = row.strip().split(",")
        if len(fields) < 3 or not fields[0].isdigit() or int(fields[0]) not in seen:
            continue
        index = int(fields[0])
        stamp = fields[1] if fields[1] != "N/A" else fields[2]
        try:
            at = float(stamp)
        except ValueError:
            continue
        track = seen[index]
        if track.first is None:
            track.first = track.last = at
        elif at - track.last > SILENT[kinds[index][0]]:
            track.holes.append((track.last, at - track.last))
        # Frames are stored in the order they are decoded, not shown.
        track.last = max(track.last, at)
        if index == picture:
            for other in seen.values():
                if other is not track and other.first is not None \
                        and other.last - at > other.lead:
                    other.lead, other.lead_at = other.last - at, at
    return _gaps(seen, kinds, picture)


def _gaps(seen: dict[int, _Track], kinds: dict[int, tuple[str, int]],
          picture: int | None) -> list[Gap]:
    shown = seen[picture] if picture is not None else None
    start = shown.first if shown and shown.first is not None else 0.0
    end = max((track.last for track in seen.values() if track.first is not None),
              default=0.0)
    found = []
    for index, (kind, number) in kinds.items():
        track = seen[index]
        if track.first is None:
            found.append(Gap("empty", kind, number))
            continue
        holes = list(track.holes)
        if shown and shown.first is not None and track is not shown:
            if track.first - start > APART:
                holes.insert(0, (start, track.first - start))
            if shown.last - track.last > APART:
                holes.append((track.last, shown.last - track.last))
        elif end - track.last > APART:
            holes.append((track.last, end - track.last))
        found += [Gap("missing", kind, number, at - start, seconds)
                  for at, seconds in holes]
        if track.lead > LEAD:
            found.append(Gap("ahead", kind, number, track.lead_at - start, track.lead))
    return found


def read(path: str) -> list[Gap] | None:
    """The gaps in a film, None where it cannot be read. The whole file is read."""
    kinds = _tracks(path)
    if not kinds:
        return None
    argv = ["ffprobe", "-v", "quiet", "-show_entries",
            "packet=stream_index,pts_time,dts_time", "-of", "csv=p=0",
            os.path.abspath(path)]
    try:
        with subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, encoding="ascii",
                              errors="replace") as probe:
            assert probe.stdout is not None
            found = measure(probe.stdout, kinds)
    except OSError:
        return None
    return found if probe.returncode == 0 else None


def _held(gap: Gap, others: Sequence[Gap]) -> bool:
    """Whether one of ``others`` is as bad in the same place."""
    for one in others:
        if (one.what, one.kind, one.track) != (gap.what, gap.kind, gap.track):
            continue
        if gap.what != "missing" and one.seconds >= gap.seconds - SAME:
            return True
        if gap.what == "missing" and one.at - SAME <= gap.at \
                and gap.at + gap.seconds <= one.at + one.seconds + SAME:
            return True
    return False


def added(path: str, source: str) -> list[Gap]:
    """The gaps in ``path`` that ``source``, which it was made from with its sound
    tracks in the same order, does not have. The source is read only where there
    are any."""
    found = read(path)
    if not found:
        return []
    theirs = read(source) or []
    return [gap for gap in found if not _held(gap, theirs)]
