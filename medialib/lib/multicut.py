"""One Matroska file that plays several cuts of a film.

The longest cut is stored whole, and each cut is an *ordered edition*: a list of the
ranges the player shows one after the other. Scenes only another cut has are stored
behind the end of the longest one (:mod:`medialib.lib.ownscenes`).

  editions   :func:`played` says which frames a cut plays, :func:`atoms` turns them and
             the film's chapters into an edition's ranges. A range starts and ends half
             a frame before the frame it is about: the times in a file are rounded, and
             a range on the very time of a frame can lose that frame or show one more.
  sound      :func:`other_at_joins` finds the joins where a cut's own sound is not what
             the longest cut's sound gives there, such as music that runs on over a
             removed scene.
  checking   :func:`wrong` compares every frame of every edition of the finished file
             with the cut's own file, and the sound after every join.

The files it is made from are only read. The finished file says in a tag what it was
made from (:func:`made_from`), so that it is not made again while they are the same.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Sequence
from typing import NamedTuple
from xml.etree import ElementTree as ET

from medialib.lib import cutmap, editionchapters, mediaprobe
from medialib.lib.chapterdb import _stamp

__all__ = ["TAG", "Atom", "Play", "atoms", "begins", "chapters_xml", "edition_names", "identity",
           "made_from", "other_at_joins", "played", "ranges", "tags_xml", "wrong"]

TAG = "MEDIALIB_MULTICUT"

# How close to the start of a range a chapter has to begin to be the one it starts
# with, in seconds.
_AT_START = 0.05

# How far the sound may move at a join, in hundredths of a second.
_IN_STEP = 4

# The sound beside a join is compared in windows this long, this many on each side,
# and this far away from the join itself, in hundredths of a second.
_WINDOW = 200
_WINDOWS = 2
_BESIDE = 15

# How far apart the sounds of two copies are looked for, in hundredths of a second, and
# how alike they have to be there.
_REACH = 60
_FOUND = 0.8

# A window whose loudness hardly moves says nothing by how it moves, and is compared
# by how loud it is, on the log scale loudness is measured on.
_STEADY = 0.1
_LOUDER = 0.5


class Atom(NamedTuple):
    """One range of an edition, in seconds. A ``hidden`` one is played and is no
    chapter of its own: it goes on with the chapter before a join."""

    start: float
    end: float
    name: str
    hidden: bool = False


class Play(NamedTuple):
    """One cut: its ``name``, the ``frames`` of the file it plays, as (first, end) with
    ``end`` past the last, and its ``atoms``."""

    name: str
    frames: tuple[tuple[int, int], ...]
    atoms: tuple[Atom, ...]


# --- the editions -------------------------------------------------------------------


def played(found: cutmap.CutMap, places: Sequence[tuple[int, int]] = ()
           ) -> tuple[tuple[int, int], ...]:
    """The frames of the file the other cut plays, those that follow each other in both
    as one range. ``places`` are the frames in the file of each scene only it has."""
    parts = [(shared.other.first, shared.backbone.first, shared.backbone.end)
             for shared in found.shared]
    parts += [(span.first, *place) for span, place in
              zip(found.only_other, places, strict=False)]
    ranges: list[tuple[int, int]] = []
    for _at, first, end in sorted(parts):
        if ranges and ranges[-1][1] == first:
            ranges[-1] = (ranges[-1][0], end)
        else:
            ranges.append((first, end))
    return tuple(ranges)


def begins(path: str) -> float:
    """When the first track of a file starts, in seconds: what the times of a
    :class:`cutmap.Film` count from, where chapters count from 0."""
    found = mediaprobe.document(path, "-show_entries", "format=start_time")
    try:
        return max(0.0, float((found.get("format") or {}).get("start_time") or 0))
    except ValueError:
        return 0.0


def edge(times, frame: int) -> float:
    """The moment between ``frame`` and the one before it; 0 for the first, and past
    the last where the film ends."""
    if frame <= 0:
        return 0.0
    if frame >= len(times):
        return float(times[-1]) + cutmap._middle_step(times)
    return (float(times[frame - 1]) + float(times[frame])) / 2


def ranges(times, frames: Sequence[tuple[int, int]]) -> list[tuple[float, float]]:
    """From when to when the ``frames`` of a file are played. No range reaches past the
    time its last frame is shown for, where something else is stored after it."""
    step = cutmap._middle_step(times)
    return [(max(edge(times, first), float(times[first]) - step) if first else 0.0,
             min(edge(times, end), float(times[end - 1]) + step))
            for first, end in frames]


def atoms(ranges: Sequence[tuple[float, float]], marks: Sequence[tuple[float, str]],
          film_ends: float = float("inf")) -> tuple[Atom, ...]:
    """The ranges of an edition, in seconds, divided at the chapters ``marks``. A
    chapter that begins in a scene the cut has not begins where the film goes on, and
    one that a join interrupts goes on hidden. A range behind ``film_ends`` is a scene
    of the cut's own: the chapter before it goes on in it."""
    done: list[Atom] = []
    listed: set[int] = set()
    for start, end in ranges:
        running = max((at for at, mark in enumerate(marks)
                       if mark[0] <= start + _AT_START
                       and (start < film_ends or mark[0] >= film_ends)), default=-1)
        begins = [(start, running)] + [
            (mark[0], at) for at, mark in enumerate(marks)
            if at > running and start + _AT_START < mark[0] < end - _AT_START]
        for (begin, at), (stop, _after) in zip(
                begins, [*begins[1:], (end, -1)], strict=True):
            name = marks[at][1] if at >= 0 else done[-1].name if done else ""
            done.append(Atom(begin, stop, name, at < 0 or at in listed))
            listed.add(at)
    return tuple(done)


def edition_names(names: Sequence[str]) -> list[str]:
    """What the editions are called, by the editions the files' names give, the
    longest cut first. A cut without a name is called by its length."""
    done: list[str] = []
    for number, name in enumerate(names):
        name = name or ("Longer cut" if not number else "Shorter cut")
        same = sum(one == name or one.startswith(name + " (") for one in done)
        done.append("%s (%d)" % (name, same + 1) if same else name)
    return done


def _uid(plays: Sequence[Play], number: int) -> int:
    said = repr((number, plays[number].name, plays[number].frames)).encode()
    return int.from_bytes(hashlib.sha256(said).digest()[:7], "big") | 1


def _written(root: ET.Element) -> str:
    return ('<?xml version="1.0" encoding="UTF-8"?>\n'
            + ET.tostring(root, encoding="unicode") + "\n")


def chapters_xml(plays: Sequence[Play]) -> str:
    """The editions as a Matroska chapter file, the first of them the default."""
    chapters = ET.Element("Chapters")
    for number, play in enumerate(plays):
        edition = ET.SubElement(chapters, "EditionEntry")
        ET.SubElement(edition, "EditionUID").text = str(_uid(plays, number))
        ET.SubElement(edition, "EditionFlagDefault").text = str(int(not number))
        ET.SubElement(edition, "EditionFlagOrdered").text = "1"
        shown = ET.SubElement(edition, "EditionDisplay")
        ET.SubElement(shown, "EditionString").text = play.name
        for one in play.atoms:
            atom = ET.SubElement(edition, "ChapterAtom")
            ET.SubElement(atom, "ChapterTimeStart").text = _stamp(one.start)
            ET.SubElement(atom, "ChapterTimeEnd").text = _stamp(one.end)
            ET.SubElement(atom, "ChapterFlagHidden").text = str(int(one.hidden))
            if one.name:
                display = ET.SubElement(atom, "ChapterDisplay")
                ET.SubElement(display, "ChapterString").text = one.name
                ET.SubElement(display, "ChapterLanguage").text = "und"
    return _written(chapters)


# --- what the file was made from ------------------------------------------------------


def identity(path: str) -> list:
    """What tells whether a file is still the one it was: its name, size and time of
    change."""
    about = os.stat(path)
    return [os.path.basename(path), about.st_size, about.st_mtime_ns]


def tags_xml(plays: Sequence[Play], files: Sequence[str], title: str,
             added: Sequence[str] = ()) -> str:
    """The tags as a Matroska tag file: each edition's title, the film's own ``title``,
    and what the file was made from: all the ``files`` of the film that were looked at,
    and what each cut plays. ``added`` says of each scene behind the film why it was
    encoded, "" for a copied one."""
    tags = ET.Element("Tags")
    for number, play in enumerate(plays):
        tag = ET.SubElement(tags, "Tag")
        targets = ET.SubElement(tag, "Targets")
        ET.SubElement(targets, "TargetTypeValue").text = "50"
        ET.SubElement(targets, "EditionUID").text = str(_uid(plays, number))
        _simple(tag, "TITLE", play.name)
    # Behind the editions': some programs take the title they read last for the film's.
    tag = ET.SubElement(tags, "Tag")
    ET.SubElement(tag, "Targets")
    _simple(tag, "TITLE", title)
    _simple(tag, TAG, json.dumps({
        "files": sorted(identity(path) for path in files),
        "cuts": [{"name": play.name, "frames": play.frames} for play in plays],
        **({"added": [why or "copied" for why in added]} if added else {})}))
    return _written(tags)


def _simple(tag: ET.Element, name: str, value: str) -> None:
    simple = ET.SubElement(tag, "Simple")
    ET.SubElement(simple, "Name").text = name
    ET.SubElement(simple, "String").text = value


def made_from(path: str) -> list | None:
    """The identities of the files the multi-cut file at ``path`` was made from; None
    for a file this did not make."""
    said = mediaprobe.document(path, "-show_entries", "format_tags").get("format") or {}
    try:
        return json.loads((said.get("tags") or {})[TAG])["files"]
    except (KeyError, TypeError, ValueError):
        return None


# --- the sound at the joins -------------------------------------------------------------


def _correlation(one, other) -> float:
    return cutmap._alike(one, other)


def _same_sound(one, other, least: float, louder: float) -> bool:
    """Whether two windows of loudness are of one sound. ``louder`` is how much louder
    the first film is as a whole."""
    if min(float(one.std()), float(other.std())) < _STEADY:
        return abs(float(one.mean()) - float(other.mean()) - louder) < _LOUDER
    return _correlation(one, other) >= least


def _hop(seconds: float) -> int:
    return round(seconds * cutmap.SOUND_RATE)


def _windows(shared: cutmap.Shared, from_end: bool) -> list[tuple[int, int]]:
    """Where to listen beside a join, in the longest cut and in the other: the last
    windows of a stretch, or its first ones."""
    theirs, ours = shared.other, shared.backbone
    length = _hop(theirs.seconds)
    offsets = [_BESIDE + number * _WINDOW for number in range(_WINDOWS)
               if _BESIDE + (number + 1) * _WINDOW <= length]
    if from_end:
        return [(_hop(ours.stop) - at - _WINDOW, _hop(theirs.stop) - at - _WINDOW)
                for at in offsets]
    return [(_hop(ours.start) + at, _hop(theirs.start) + at) for at in offsets]


def _apart(one, other, shared: cutmap.Shared) -> int | None:
    """How many hundredths of a second later the sound of a stretch comes in the
    ``other`` cut than in the longest, next to the picture. None where neither says."""
    length = _hop(shared.other.seconds)
    window = 3 * _WINDOW
    found = []
    for at in range(_BESIDE, length - window, max(window, length // 12)):
        start, there = _hop(shared.backbone.start) + at, _hop(shared.other.start) + at
        heard = one[start:start + window]
        if there < _REACH or len(heard) < window or heard.std() < _STEADY \
                or there + window + _REACH > len(other):
            continue
        scores = [_correlation(heard, other[there + lag:there + lag + window])
                  for lag in range(-_REACH, _REACH + 1)]
        best = max(scores)
        if best >= _FOUND:
            found.append(scores.index(best) - _REACH)
    return sorted(found)[len(found) // 2] if found else None


def other_at_joins(found: cutmap.CutMap, longest: cutmap.Film, other: cutmap.Film
                   ) -> list[float] | None:
    """The joins, by where they are in the ``other`` cut in seconds, at which its sound
    is not what the longest cut's sound gives there: another sound, or the same at
    another moment. Two copies of a film may have their sound a little apart all the way
    through, which is no matter of the joins. None where the two sounds are too
    different everywhere to say, as two languages are."""
    import numpy as np

    one, two = longest.loudness, other.loudness
    if one is None or two is None:
        return None
    measured = [_apart(one, two, shared) for shared in found.shared]
    known = sorted(by for by in measured if by is not None)
    if not known:
        return None
    middle = known[len(known) // 2]
    lags = [middle if by is None else by for by in measured]

    def cut(at: int, there: int, lag: int):
        return one[at:at + _WINDOW], two[max(0, there + lag):there + lag + _WINDOW]

    usual, apart = [], []
    for shared, lag in zip(found.shared, lags, strict=True):
        length = _hop(shared.other.seconds)
        for at in range(_WINDOW * 5, length - _WINDOW * 5, _WINDOW * 2):
            mine, theirs = cut(_hop(shared.backbone.start) + at,
                               _hop(shared.other.start) + at, lag)
            if len(mine) == len(theirs) == _WINDOW:
                apart.append(float(mine.mean() - theirs.mean()))
                if min(mine.std(), theirs.std()) >= _STEADY:
                    usual.append(_correlation(mine, theirs))
    if len(usual) < 10 or np.median(usual) < cutmap.ALIKE:
        return None
    least = min(cutmap.ALIKE, float(np.percentile(usual, 0.5)))
    louder = float(np.median(apart))
    differs = []
    for at, (before, after) in enumerate(zip(found.shared, found.shared[1:], strict=False)):
        if before.backbone.end == after.backbone.first:
            continue
        windows = [(*place, lags[at]) for place in _windows(before, True)] \
            + [(*place, lags[at + 1]) for place in _windows(after, False)]
        pairs = [cut(*window) for window in windows]
        if abs(lags[at + 1] - middle) > _IN_STEP or not all(
                _same_sound(mine, theirs, least, louder) for mine, theirs in pairs
                if len(mine) == len(theirs) == _WINDOW):
            differs.append(after.other.start)
    return differs


# --- the check ----------------------------------------------------------------------------


def _clock(seconds: float) -> str:
    return _stamp(seconds)[:12]


def _shown(edition: editionchapters.Edition, times):
    """The frames an edition plays, by their numbers in the file, in order."""
    import numpy as np

    return np.concatenate([np.arange(0)] + [
        np.arange(*np.searchsorted(times, (one.start, one.end)))
        for one in edition.chapters if one.enabled]).astype(int)


def _picture_wrong(made: cutmap.Film, shown, own: cutmap.Film,
                   found: cutmap.CutMap | None,
                   exempt: Sequence[tuple[int, int]] = ()) -> str:
    """Whether the frames ``shown`` of the finished file are the frames of a cut's own
    file, one for one. ``exempt`` gives the stretches of the finished file that were
    encoded anew, which :func:`ownscenes.encoded_wrong` compares."""
    import numpy as np

    if len(shown) != len(own.times):
        return "it plays %d frames, not %d" % (len(shown), len(own.times))

    def within_a_shot(first: int, end: int) -> bool:
        return False

    if found is None:
        # The picture was copied: the same frames, not alike ones.
        apart = np.concatenate([
            np.abs(made.frames[shown[at:at + 8192]].astype(np.int16)
                   - own.frames[at:at + 8192]).mean(1)
            for at in range(0, len(shown), 8192)])
        unlike = apart > 4
    else:
        places = [cutmap.Found(one.other.start - one.backbone.start,
                               ((one.backbone.start, one.backbone.stop),))
                  for one in found.shared]
        places.sort(key=lambda place: -place.held)
        mine, theirs = cutmap._in_one_shape(made, own, places)
        numbers = np.arange(len(shown))
        alike = cutmap._likeness(mine, theirs, numbers, shown)
        # What one of two masters washes out is no other scene, as in the map.
        unlike = cutmap._unlike(mine, theirs, numbers, alike, shown)

        def within_a_shot(first: int, end: int) -> bool:
            """Whether no cut parts frames ``first`` to ``end`` from those around them
            in either: a fade the two masters grade apart, not another scene."""
            return end - first <= cutmap.LONGEST_DIP and all(
                0 < at < len(shown)
                and 1 - float(mine.unit[shown[at]] @ mine.unit[shown[at - 1]]) <= cutmap.SHOT
                and float(theirs.change[at]) <= cutmap.SHOT for at in (first, end))
    if exempt:
        held = np.zeros(len(shown), bool)
        for start, stop in exempt:
            held |= (shown >= start) & (shown < stop)
        unlike &= ~held
    # A flash or a damaged frame is no other scene.
    edges = np.flatnonzero(np.diff(np.concatenate([[0], unlike.astype(np.int8), [0]])))
    for first, end in edges.reshape(-1, 2):
        if end - first >= cutmap.SWAPPED and not within_a_shot(int(first), int(end)):
            return "%d frames at %s are not the cut's own" % (
                end - first, _clock(float(own.times[first])))
    return ""


def _sound_wrong(made: cutmap.Film, longest: cutmap.Film, found: cutmap.CutMap,
                 later: float = 0.0, own: cutmap.Film | None = None,
                 scenes: Sequence[cutmap.Shared] = ()) -> str:
    """Whether the sound after a join is not at its place, which is where the longest
    cut's file has it. That file starts ``later`` than the finished one, in seconds.
    The sound of the cut's ``own`` ``scenes``, by where they are in the finished file
    and in the cut, is held against the cut's."""
    if made.loudness is None or longest.loudness is None:
        return ""
    for one in found.shared:
        by = _apart(longest.loudness, made.loudness, one._replace(other=one.backbone))
        if by is not None and abs(by - _hop(later)) > _IN_STEP:
            return "its sound is %d ms off after %s" % (
                (by - _hop(later)) * 10, _clock(one.other.start))
    if own is None or own.loudness is None:
        return ""
    lags = sorted(by for one in found.shared
                  if (by := _apart(longest.loudness, own.loudness, one)) is not None)
    usual = lags[len(lags) // 2] if lags else 0
    for one in scenes:
        by = _apart(made.loudness, own.loudness, one)
        if by is not None and abs(by - usual) > _IN_STEP:
            return "its sound is %d ms off in its own scene at %s" % (
                (by - usual) * 10, _clock(one.other.start))
    return ""


def _scenes_in(found: cutmap.CutMap, frames: Sequence[tuple[int, int]], times,
               ) -> list[cutmap.Shared]:
    """The scenes only the other cut has, by where the file has them, when its edition
    plays ``frames`` and they are shown at ``times``."""
    done, played_so_far = [], 0
    starts: dict[int, int] = {}
    for first, end in frames:
        starts[played_so_far] = first
        played_so_far += end - first
    for span in found.only_other:
        if (there := starts.get(span.first)) is not None:
            at = float(times[there])
            done.append(cutmap.Shared(
                cutmap.Span(there, there + span.frames, at, at + span.seconds), span))
    return done


def wrong(path: str, made: cutmap.Film, plays: Sequence[Play],
          longest: cutmap.Film, others: Sequence[tuple[cutmap.CutMap, cutmap.Film]],
          which: Sequence[int] = (),
          encoded: Sequence[Sequence[tuple[int, int]]] = ()) -> list[str]:
    """What is wrong with the finished file at ``path``, read as ``made``. Each of its
    editions is played as the file itself says and compared with the cut's own file:
    the ``longest`` for the first, and the ``others`` for those after it. ``which``
    are the numbers of the editions compared, where that is not all. ``encoded`` gives,
    per compared edition, the stretches of scenes it had to encode anew."""
    editions = editionchapters.editions(path)
    if [one.name for one in editions] != [play.name for play in plays] \
            or not all(one.ordered for one in editions) \
            or [one.default for one in editions] != [not at for at in range(len(plays))]:
        return ["its editions are not those of the cuts"]
    said = []
    starts = begins(path)
    times = made.times + starts
    later = begins(longest.path) - starts
    own: list[tuple[cutmap.CutMap | None, cutmap.Film]] = [(None, longest), *others]
    compared = [editions[at] for at in which] if which else editions
    frames = [plays[at].frames for at in which] if which else [
        play.frames for play in plays]
    for number, (edition, played_frames, (found, film)) in enumerate(
            zip(compared, frames, own, strict=True)):
        shown = _shown(edition, times)
        why = _picture_wrong(made, shown, film, found,
                             encoded[number] if number < len(encoded) else ())
        frame = cutmap._middle_step(film.times)
        length = float(film.times[-1] - film.times[0]) + frame
        if edition.chapters[0].start == 0:
            length += float(times[0])
        if not why and abs(edition.seconds - length) > 2 * frame + 0.001 * len(plays):
            why = "it plays %s, not %s" % (_clock(edition.seconds), _clock(length))
        if not why and found is not None:
            why = _sound_wrong(made, longest, found, later, film,
                               _scenes_in(found, played_frames, made.times))
        if why:
            said.append("%s: %s" % (edition.name, why))
    return said
