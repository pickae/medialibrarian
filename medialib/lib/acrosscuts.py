"""What one cut of a film has, moved to where it belongs in another cut.

The map of two cuts (:mod:`medialib.lib.cutmap`) says which stretches they share.
From it, :func:`across` makes the passages: from where to where in the one cut, and
where that begins in the other. A sound track of the first is cut into the passages
and joined again, a cue or a chapter is moved with the passage it lies in, and what
lies in a scene the other cut has not is left out.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import NamedTuple

from medialib.lib import chapterdb, cuetimes, speakersubtitles
from medialib.lib.cutmap import CutMap, Span

__all__ = ["Across", "Passage", "across", "chapters", "cut_name", "moved_transcript",
           "plain_name", "to_new"]

# What the receiving cut may have on its own and still be covered, in seconds: a
# frame or two at a join that is one longer.
COVERED = 0.1

# The shortest a cue may become at the edge of a passage, in milliseconds.
SHORTEST_CUE = 300


class Passage(NamedTuple):
    """``start`` to ``stop`` of the one cut, which is at ``at`` in the other."""

    start: float
    stop: float
    at: float


class Across(NamedTuple):
    """How the library's cut goes into the film's: the ``passages`` in order, and
    the ``missing`` stretches of the film the library's cut has nothing for."""

    passages: tuple[Passage, ...]
    missing: tuple[Span, ...]

    @property
    def seconds(self) -> float:
        """How long the film is."""
        return max([one.at + one.stop - one.start for one in self.passages]
                   + [span.stop for span in self.missing], default=0.0)

    @property
    def missing_seconds(self) -> float:
        return sum(span.seconds for span in self.missing)

    @property
    def covered(self) -> bool:
        """Whether a track only has to be cut: it has a sound for every scene."""
        return self.missing_seconds <= COVERED


def across(found: CutMap, source: str) -> Across:
    """How the cut at ``source``, one of the two of the map, goes into the other."""
    from_backbone = found.backbone == source
    passages: list[Passage] = []
    for shared in found.shared:
        ours, theirs = (shared.backbone, shared.other) if from_backbone \
            else (shared.other, shared.backbone)
        last = passages[-1] if passages else None
        if last and abs(last.stop - ours.start) < 0.001 \
                and abs(last.at + last.stop - last.start - theirs.start) < 0.002:
            passages[-1] = last._replace(stop=ours.stop)
        else:
            passages.append(Passage(ours.start, ours.stop, theirs.start))
    return Across(tuple(passages),
                  found.only_other if from_backbone else found.only_backbone)


def to_new(passages: Sequence[Passage], seconds: float) -> float | None:
    """Where a moment is in the other cut, None in a scene it has not."""
    for passage in passages:
        if passage.start <= seconds < passage.stop:
            return passage.at + seconds - passage.start
    return None


def chapters(existing: chapterdb.Existing, passages: Sequence[Passage],
             seconds: float) -> chapterdb.ChapterSet:
    """The chapters in the time of the other cut, which is ``seconds`` long. One that
    starts in a scene that is not there starts where the film goes on, and is left
    out where another begins before it does."""
    done: list[tuple[float, str]] = []
    ends = [*existing.starts[1:], float("inf")]
    for start, end, name in zip(existing.starts, ends, existing.names, strict=True):
        moved = to_new(passages, start)
        if moved is None:
            after = next((passage for passage in passages if passage.start > start), None)
            if after is None or after.start >= end:
                continue
            moved = after.at
        moved = round(moved, 3) if done else 0.0
        if done and (moved <= done[-1][0] or (seconds and moved >= seconds)):
            continue
        done.append((moved, name))
    return chapterdb.ChapterSet("", "", "the library's copy", "", 0, seconds, tuple(done))


# --- transcripts ------------------------------------------------------------------


def _moved_cue(passages: Sequence[Passage], start: int, end: int
               ) -> tuple[int, int] | None:
    """A cue's times in the other cut: of the passage most of it lies in, no longer
    than that is."""
    best, chosen = 0.0, None
    for passage in passages:
        first, last = max(start / 1000, passage.start), min(end / 1000, passage.stop)
        if last - first > best:
            best = last - first
            chosen = (round((passage.at + first - passage.start) * 1000),
                      round((passage.at + last - passage.start) * 1000))
    if chosen is None or best * 1000 < min(SHORTEST_CUE, end - start):
        return None
    return chosen


_DIALOGUE = re.compile(r"^(\s*Dialogue\s*:[^,]*,)([^,]*),([^,]*)(,.*)$", re.DOTALL)


def moved_transcript(text: str, passages: Sequence[Passage], form: str) -> str:
    """The transcript ``text``, "srt" or "ass" by ``form``, in the time of the other
    cut, without what is said in scenes that has not."""
    if form != "ass":
        kept = [(times, words) for start, end, words in speakersubtitles.cues(text)
                if (times := _moved_cue(passages, start, end))]
        return "".join("%d\n%s --> %s\n%s\n\n" % (
            number, cuetimes.srt_stamp(times[0]), cuetimes.srt_stamp(times[1]), words)
            for number, (times, words) in enumerate(kept, start=1))
    lines = []
    for line in text.splitlines(keepends=True):
        event = _DIALOGUE.match(line)
        if event:
            start, end = (speakersubtitles.ass_ms(event[at].strip()) for at in (2, 3))
            if start is not None and end is not None:
                times = _moved_cue(passages, start, end)
                if times is None:
                    continue
                line = "%s%s,%s%s" % (event[1], speakersubtitles.ass_stamp(times[0]),
                                      speakersubtitles.ass_stamp(times[1]), event[4])
        lines.append(line)
    return "".join(lines)


# --- what a carried track is called -------------------------------------------------

_MARK = re.compile(r"\s*\([^()]*\bcut(?:, padded)?\)$", re.IGNORECASE)


def cut_name(edition: str) -> str:
    """The cut a file holds, in words, by its ``edition``."""
    if not edition:
        return "other cut"
    return edition if re.search(r"\bcut$", edition, re.IGNORECASE) else edition + " Cut"


def plain_name(name: str) -> str:
    """A track's name without the cut it was carried from."""
    return _MARK.sub("", name)
