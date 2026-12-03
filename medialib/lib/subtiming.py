"""Where a moment of one copy of a film falls in another, read off their
subtitles: what carries the library's chapters across where the soundtracks
cannot be put in sync.

A subtitle in a language both copies have is read from each - the full one
beside the file, or, where the two share no language beside them, one inside
it - and its cue starts are compared at several points of the film: at each,
the difference most of the new copy's cues share with one of the old copy's
is that point's offset. The offsets lying on one line make a
:class:`plexcompare.Timing`, as the soundtracks' do. Two subtitles of one
language are seldom one file, so a point needs many cues agreeing and the
line is allowed more slack than the soundtracks': near enough for a chapter
start, which is all it is used for.

A copy running at another speed spreads the differences out; each speed two
film rates make is tried, the old copy's starts put to it first.
"""

from __future__ import annotations

import bisect
import os
from collections import Counter

from medialib.lib import (
    cuetimes,
    diskturn,
    languages,
    plexcompare,
    subtitlefiles,
    subtitletracks,
)

__all__ = ["timing_between", "offset_at", "fit"]

# The new copy's cues each point is measured on, in seconds after it.
_WINDOW = 600.0
# How far either side of a cue its match is looked for, beyond the length
# difference itself.
_REACH = 60.0
# The width differences are counted in, in seconds.
_BIN = 0.1
# A point's offset needs this many cues agreeing, and this share of its window.
_MIN_VOTES = 10
_MIN_SHARE = 0.25
# How far a point may stray from the line the others make.
TOLERANCE_MS = 300

# The speeds of one copy against the other that film rates make, 1 first.
_SPEEDS = (1.0,) + tuple(sorted(
    {rate / other for _name, rate in plexcompare._FILM_RATES
     for _other_name, other in plexcompare._FILM_RATES if rate != other}))


def offset_at(new_starts: list, old_starts: list, start: float,
              reach: float) -> int | None:
    """The offset, new minus old in milliseconds, most of the new copy's cues
    in the window from ``start`` share with one of the old copy's - None where
    too few of them agree. Both lists are sorted."""
    window = [cue for cue in new_starts if start <= cue < start + _WINDOW]
    if not window:
        return None
    differences = []
    for cue in window:
        low = bisect.bisect_left(old_starts, cue - reach)
        high = bisect.bisect_right(old_starts, cue + reach)
        differences += [cue - old for old in old_starts[low:high]]
    if not differences:
        return None
    votes = Counter(round(difference / _BIN) for difference in differences)
    best = max(votes, key=lambda key: votes[key - 1] + votes[key] + votes[key + 1])
    near = sorted(difference for difference in differences
                  if abs(difference - best * _BIN) <= _BIN * 1.5)
    if len(near) < max(_MIN_VOTES, _MIN_SHARE * len(window)):
        return None
    return round(near[len(near) // 2] * 1000)


def fit(new_starts: list, old_starts: list, new_seconds: float,
        old_seconds: float) -> plexcompare.Timing | None:
    """Where the old copy's moments fall in the new one, by these two lists
    of cue starts - None when no speed puts them on one line."""
    reach = abs(new_seconds - old_seconds) + _REACH
    new_starts = sorted(new_starts)
    for speed in _SPEEDS:
        old = sorted(start * speed for start in old_starts)
        at, found = [], []
        for point in plexcompare._POINTS:
            start = new_seconds * point - _WINDOW / 2
            at.append(start + _WINDOW / 2)
            found.append(offset_at(new_starts, old, max(0.0, start), reach))
        timing = plexcompare.Offset(tuple(at), tuple(found)).timing(TOLERANCE_MS)
        if timing is not None:
            return plexcompare.Timing(timing.start, timing.speed * speed)
    return None


def _srt_starts(path: str) -> list:
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            text = handle.read()
    except OSError:
        return []
    return [cuetimes.ms(*match.groups()[:4]) / 1000.0
            for match in cuetimes.CUE_TIMING.finditer(text)]


def _sidecars(movie: str) -> dict:
    """The full subtitles beside ``movie``, by language: ``<stem>.<xx>.srt``,
    not a forced, SDH or commentary one."""
    directory = os.path.dirname(os.path.abspath(movie))
    stem = os.path.splitext(os.path.basename(movie))[0]
    try:
        names = sorted(os.listdir(directory))
    except OSError:
        return {}
    found = {}
    for name in names:
        if not (name.startswith(stem + ".") and name.endswith(".srt")):
            continue
        tag = name[len(stem) + 1:-len(".srt")]
        language = languages.track_language(tag, "") if "." not in tag else ""
        if language and language not in found:
            found[language] = os.path.join(directory, name)
    return found


def _embedded(movie: str) -> dict:
    """The full subtitle streams inside ``movie``, the first of each language,
    as ffprobe describes them."""
    streams = subtitlefiles._probe(
        ["-select_streams", "s", "-show_entries",
         "stream=index,codec_name:stream_disposition=forced,comment,"
         "hearing_impaired:stream_tags"], movie).get("streams", [])
    found: dict = {}
    for stream in streams:
        tags = stream.get("tags") or {}
        language = languages.track_language(tags.get("language", ""), "")
        if (language and language not in found
                and subtitlefiles._stream_role(stream) == "full"):
            found[language] = stream
    return found


def _embedded_starts(movie: str, stream: dict) -> list:
    # Read through the whole film, so on the disk's turn.
    with diskturn.turn(movie):
        return [start for start, _end
                in subtitlefiles._reference_cues(movie, stream)]


def _order(shared: set) -> list:
    """The shared languages, English first: the one most often from one
    source on both."""
    return sorted(shared, key=lambda language: (language != "en", language))


def timing_between(new: plexcompare.Profile,
                   old: plexcompare.Profile) -> tuple:
    """``(Timing, "")`` from the two copies' subtitles, or ``(None, why)``."""
    new_beside, old_beside = _sidecars(new.path), _sidecars(old.path)
    tried = False
    for language in _order(set(new_beside) & set(old_beside)):
        tried = True
        timing = fit(_srt_starts(new_beside[language]),
                     _srt_starts(old_beside[language]), new.seconds, old.seconds)
        if timing is not None:
            return timing, ""
    new_inside, old_inside = _embedded(new.path), _embedded(old.path)
    sources = []
    for language in _order((set(new_beside) | set(new_inside))
                           & (set(old_beside) | set(old_inside))):
        if language in new_beside and language in old_beside:
            continue
        sources.append(language)
    for language in sources:
        tried = True
        mine = (_srt_starts(new_beside[language]) if language in new_beside
                else _embedded_starts(new.path, new_inside[language]))
        theirs = (_srt_starts(old_beside[language]) if language in old_beside
                  else _embedded_starts(old.path, old_inside[language]))
        if len(mine) < subtitletracks.MIN_REFERENCE_CUES \
                or len(theirs) < subtitletracks.MIN_REFERENCE_CUES:
            continue
        timing = fit(mine, theirs, new.seconds, old.seconds)
        if timing is not None:
            return timing, ""
    if not tried:
        return None, "nor do they share a subtitle language"
    return None, "nor do their subtitles line up"
