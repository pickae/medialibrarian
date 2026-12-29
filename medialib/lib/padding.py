"""Filling a film's sound where the cut it comes from lacks a scene.

A track of another cut (:mod:`medialib.lib.acrosscuts`) has no sound for the scenes
only the receiving film has. :func:`layout` lays the film's whole length out in
stretches, each from the track or, in such a scene, from the film's own default sound,
and :mod:`medialib.lib.audiostitch` makes one track of them.

A track made so is marked, in its name and in a tag that outlives a new name
(:func:`medialib.lib.audiotracks.is_padded`), because it ranks below every complete
one: it is never the source for another film or the filling of another track, and a
complete track in its place replaces it.
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Sequence
from typing import NamedTuple
from xml.sax.saxutils import escape

from medialib.lib import acrosscuts, audiostitch, audiotracks, toolcapture

__all__ = ["LEAST", "Added", "Stretch", "build", "continued", "covers", "layout",
           "mark", "padded_name", "pieces", "said"]

# How much of the receiving film a track must have its own sound for.
LEAST = 0.7

# A gap this short, in seconds, is not a scene but a frame more at a join: the sound
# beside it goes on through it.
_SMALL = 0.05
# How much later a track may start, or earlier end, than its film and still be one
# that goes from start to end, in seconds.
_WHOLE = 1.0


class Stretch(NamedTuple):
    """``start`` to ``stop`` of the track, or of the film's default sound where
    ``filled``, and ``at`` where that is in the film. In seconds."""

    start: float
    stop: float
    at: float
    filled: bool = False

    @property
    def seconds(self) -> float:
        return self.stop - self.start


def covers(across: acrosscuts.Across, seconds: float) -> float:
    """How much of a film ``seconds`` long the other cut has, from 0 to 1."""
    return max(0.0, 1 - across.missing_seconds / seconds) if seconds else 0.0


def _through(passages: Sequence[acrosscuts.Passage], seconds: float,
             fill: bool) -> list[Stretch]:
    """The film from 0 to ``seconds`` without a gap."""
    done: list[Stretch] = []
    here = 0.0
    for passage in passages:
        gap, start, at = passage.at - here, passage.start, passage.at
        if gap > _SMALL and fill:
            done.append(Stretch(here, at, here, True))
        elif gap > 0 and done:
            done[-1] = done[-1]._replace(stop=done[-1].stop + gap)
        elif gap > 0:
            back = min(gap, start)
            start, at = start - back, at - back
        done.append(Stretch(start, passage.stop, at))
        here = at + passage.stop - start
    if fill and seconds - here > _SMALL:
        done.append(Stretch(here, seconds, here, True))
    return done


def layout(passages: Sequence[acrosscuts.Passage], seconds: float, first: float,
           last: float, fill: bool = True) -> list[Stretch]:
    """The stretches a track in the time of the film is made of, in order and without
    a gap. The track has sound from ``first`` to ``last`` of its own cut: where that
    is not all of it, as with a commentary that ends before the film, the film's sound
    is not put before or behind it either. Without ``fill`` only the track's own
    stretches, for one that has a sound for every scene."""
    done = _through(passages, seconds, fill)
    own = [at for at, one in enumerate(done) if not one.filled
           and one.stop > first and one.start < last]
    if not own:
        return []
    if first - done[own[0]].start > _WHOLE or any(
            not one.filled for one in done[:own[0]]):
        done, own = done[own[0]:], [at - own[0] for at in own]
    if done[own[-1]].stop - last > _WHOLE or any(
            not one.filled for one in done[own[-1] + 1:]):
        done = done[:own[-1] + 1]
    head, tail = own[0], own[-1]
    late = max(0.0, first - done[head].start)
    done[head] = done[head]._replace(start=done[head].start + late,
                                     at=done[head].at + late)
    early = max(0.0, done[tail].stop - last)
    done[tail] = done[tail]._replace(stop=done[tail].stop - early)
    # The film's sound reaches as far as the track's does not.
    if head:
        done[head - 1] = done[head - 1]._replace(stop=done[head - 1].stop + late)
    if tail + 1 < len(done):
        after = done[tail + 1]
        done[tail + 1] = after._replace(start=after.start - early, at=after.at - early)
    return done


def pieces(stretches: Sequence[Stretch], track: audiostitch.Piece,
           filling: audiostitch.Piece | None, begins: float = 0.0
           ) -> tuple[list[audiostitch.Piece], float]:
    """The pieces the finished track is joined from, and where in the film it starts.
    ``track`` and ``filling`` are the two sounds whole; ``begins`` is how much later
    than ``track`` the clock of the stretches runs, for one that was converted."""
    done, starts = [], stretches[0].at
    for number, one in enumerate(stretches):
        if not one.filled:
            done.append(track._replace(start=one.start - begins, end=one.stop - begins))
            continue
        if filling is None:
            raise audiostitch.NotJoined("there is no sound to fill it with")
        start, stop = one.start, one.stop
        if number == 0:
            start = max(start, filling.start)
            starts = start
        if number == len(stretches) - 1:
            stop = min(stop, filling.end)
        if start < filling.start - _SMALL or stop > filling.end + _SMALL:
            raise audiostitch.NotJoined(
                "the film's own sound does not reach from %.1f to %.1f s" % (start, stop))
        if stop > start:
            done.append(filling._replace(start=start, end=stop, loose=True))
        elif number == 0:
            starts = stretches[1].at
    return done, starts


def build(across: acrosscuts.Across, whole: audiostitch.Piece, track: audiostitch.Piece,
          begins: float, filling: audiostitch.Piece | None, language: str,
          dest: str) -> float:
    """Write to ``dest`` the sound ``track`` of another cut in the time of the film,
    filled from ``filling``, whose ``language`` that is, where there is one; and where
    in the film it starts. ``whole`` is the track in its own file, and ``begins`` as
    :func:`pieces` takes it. NotJoined where it cannot be made or is not right."""
    stretches = layout(across.passages, across.seconds, whole.start, whole.end,
                       filling is not None)
    if not stretches:
        raise audiostitch.NotJoined("it has nothing in the film's scenes")
    parts, starts = pieces(stretches, track, filling, begins)
    made = audiostitch.plan(parts)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    audiostitch.build(made, dest, os.path.dirname(dest))
    wrong = audiostitch.verify(made, dest)
    if wrong:
        raise audiostitch.NotJoined("; ".join(wrong))
    if filling is not None:
        mark(dest, said(stretches, language))
    return starts


class Added(NamedTuple):
    """A scene behind the end of a film: the ``sound`` of the cut it is from, whole, where
    the scene is in that from ``start`` to ``stop``, and ``at`` where in the film's file.
    In seconds."""

    sound: audiostitch.Piece
    start: float
    stop: float
    at: float


def continued(track: audiostitch.Piece, default: audiostitch.Piece, film_ends: float,
              scenes: Sequence[Added]) -> list[audiostitch.Piece]:
    """The pieces of a film's ``track`` that goes on through the ``scenes`` behind the
    film. Where the track ends well before ``film_ends``, the film's ``default`` sound
    goes on for it. What lies between two scenes is in no cut, and is filled with what
    is heard before the later one."""
    done = [track._replace(end=min(track.end, film_ends))]
    here = done[0].end
    if film_ends - here > _WHOLE and default.end > here:
        done.append(default._replace(start=here, end=min(default.end, film_ends),
                                     loose=True))
        here = done[-1].end
    for one in scenes:
        gap = one.at - here
        start = one.start - gap
        if start < one.sound.start:
            lacks = min(one.sound.start - start, default.seconds)
            if lacks > _SMALL:
                done.append(default._replace(end=default.start + lacks, loose=True))
            start = one.sound.start
        stop = min(one.stop, one.sound.end)
        if stop > start:
            done.append(one.sound._replace(start=start, end=stop, loose=True))
        here = one.at + stop - one.start
    return done


# --- the mark -----------------------------------------------------------------------


def padded_name(name: str, edition: str) -> str:
    """What a filled track is called, after the cut it comes from. The language of
    the filling is not said: a track's language is read from the words of its name."""
    return ("%s (%s, padded)" % (name, acrosscuts.cut_name(edition))).strip()


def _clock(seconds: float) -> str:
    whole = round(seconds * 1000)
    return "%d:%02d:%02d.%03d" % (whole // 3600000, whole // 60000 % 60,
                                  whole // 1000 % 60, whole % 1000)


def said(stretches: Sequence[Stretch], language: str) -> str:
    """The tag's text: the language of the filling and where it is, in the time of
    the film."""
    return "%s %s" % (language, ", ".join(
        "%s-%s" % (_clock(one.at), _clock(one.at + one.seconds))
        for one in stretches if one.filled))


def mark(path: str, text: str) -> None:
    """Write the tag into the one audio track of a Matroska file. NotJoined where it
    cannot be."""
    written = path + ".tags.xml"
    with open(written, "w", encoding="utf-8") as out:
        out.write('<?xml version="1.0" encoding="UTF-8"?>\n<Tags><Tag><Targets/><Simple>'
                  "<Name>%s</Name><String>%s</String></Simple></Tag></Tags>\n"
                  % (audiotracks.PADDED_TAG, escape(text)))
    done = toolcapture.watched(
        ["mkvpropedit", "-q", path, "--tags", "track:a1:" + written], announce=False,
        skipped="the track was not carried", stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL)
    if done.returncode > 1:
        raise audiostitch.NotJoined("it could not be marked as filled")
