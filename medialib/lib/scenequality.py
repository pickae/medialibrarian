"""How much better or worse than the rest of its film a stretch comes out at one
quality level, and the level that evens it out without making the film larger.

A stretch is judged by fast encodes of a few moments of it, scored against the source
(:mod:`medialib.lib.encodescore`). What counts is only how it compares with the same of
moments spread over the whole film, so a fast preset shows it as well as a slow one.

A change of quality is in steps of the encoder's CRF: below 0 is better and larger.
Evening out alone makes a film larger, as a hard stretch gains more bits than an easy one
gives back. So the whole film moves up by the step that keeps its size
(:func:`film_step`), and an account of the sizes to expect corrects that as the
stretches are settled in film order (:class:`Film`).
"""

from __future__ import annotations

import math
import os
import statistics
import tempfile
from collections.abc import Sequence
from typing import NamedTuple

from medialib.lib import encodescore, safety

__all__ = ["BETTER", "HARDER", "SECONDS", "Film", "Look", "Scorer", "change_for",
           "film_step", "halving"]

# How many steps make up for one dB, and the most a stretch gets to either side.
STEPS_PER_DB = 4
BETTER = -3
WORSE = 5

# How much larger than at one level the moments that speak for the film may come out.
AIM = 1.02

# The film is expected to come out larger than this: its later stretches go up by
# a step, and by at most this many.
OVER = 1.03
MOST_EXTRA = 2

# The second level the film's moments are encoded at, to see how its size follows.
HARDER = 5

# How long a moment is that a stretch is judged by.
SECONDS = 2.0

# Where the size hardly follows the level, or goes the wrong way.
_NEVER_HALVES = 100.0


class Look(NamedTuple):
    """What came of one moment: how close to the source it is, in dB, and its bits a
    second."""

    score: float
    rate: float


def change_for(score: float, usual: float) -> int:
    """The change for a stretch that scores ``score`` where the film has ``usual``."""
    return min(WORSE, max(BETTER, round(STEPS_PER_DB * (score - usual))))


def halving(pairs: Sequence[tuple[float, float]]) -> float:
    """How many steps halve the size, from the sizes of moments at one level and at the
    one :data:`HARDER` above it."""
    before, after = (sum(side) for side in zip(*pairs, strict=True))
    if not 0 < after < before:
        return _NEVER_HALVES
    return min(_NEVER_HALVES, HARDER / math.log2(before / after))


def _share(change: float, halves: float) -> float:
    """The size after ``change`` steps, as a share of the size before."""
    return 2 ** (-change / halves)


def film_step(changes: Sequence[int], rates: Sequence[float], halves: float) -> int:
    """The smallest step up for the whole film that keeps moments of ``rates`` with
    their own ``changes`` as small as they were, up to :data:`AIM`."""
    grown = sum(rate * _share(change, halves)
                for change, rate in zip(changes, rates, strict=True)) / sum(rates)
    return max(0, math.ceil(round(halves * math.log2(grown / AIM), 6)))


class Film:
    """What the stretches of one film are held against, and the account of its size.

    ``looks`` are moments spread over it, each at the film's level and at the one
    :data:`HARDER` above."""

    def __init__(self, looks: Sequence[tuple[Look, Look]]) -> None:
        self.usual = statistics.median(plain.score for plain, _ in looks)
        self.halves = halving([(plain.rate, harder.rate) for plain, harder in looks])
        self.step = film_step([change_for(plain.score, self.usual)
                               for plain, _ in looks],
                              [plain.rate for plain, _ in looks], self.halves)
        self.extra = 0
        self._flat = self._expected = 0.0

    @property
    def growth(self) -> float:
        """The size expected of the stretches settled so far, against one level."""
        return self._expected / self._flat if self._flat else 1.0

    def settle(self, looks: Sequence[Look], seconds: float) -> int:
        """The change for the film's next stretch, of ``seconds``. Without ``looks``
        it is treated as the film's middle."""
        if not looks:
            return self.step + self.extra
        change = (change_for(statistics.median(look.score for look in looks), self.usual)
                  + self.step + self.extra)
        size = seconds * statistics.fmean(look.rate for look in looks)
        self._flat += size
        self._expected += size * _share(change, self.halves)
        if self.growth > OVER:
            self.extra = min(MOST_EXTRA, self.extra + 1)
        elif self.growth <= 1:
            self.extra = max(0, self.extra - 1)
        return change


class Scorer:
    """Moments of ``source`` encoded and scored.

    ``args`` gives ffmpeg's output arguments, filters left out, for a change of quality.
    ``filters`` is what the encode does to the picture. ``folder`` takes the encodes,
    each removed once it is scored. ``film`` is what its stretches are held against,
    once that is known."""

    film: Film | None = None

    def __init__(self, source: str, frames_a_second: float, args, filters: str,
                 folder: str, ffmpeg: str = "ffmpeg") -> None:
        self.source, self.args, self.filters = source, args, filters
        self.frames = max(1, round(SECONDS * frames_a_second))
        self.seconds = self.frames / frames_a_second
        self.folder, self.ffmpeg = folder, ffmpeg

    def look(self, at: float, grain: int = 0, change: int = 0) -> Look | None:
        """The moment from ``at``. With a ``grain`` level both sides are denoised
        first, so that the grain which is taken out and synthesised again does not
        count as a loss. None where it cannot be told."""
        stretch = encodescore.Stretch(max(0.0, at), self.frames)
        filters = ",".join(filter(None, (
            "hqdn3d=%g" % (grain / _LEVELS_A_STRENGTH) if grain else "",
            self.filters)))
        descriptor, path = tempfile.mkstemp(".obu", dir=self.folder)
        os.close(descriptor)
        try:
            made = encodescore.encode(
                self.source, stretch,
                self.args(change) + (" -vf " + filters if filters else ""), path,
                self.ffmpeg)
            scores = encodescore.score(self.source, stretch, path, before=filters,
                                       ffmpeg=self.ffmpeg) if made else []
        finally:
            safety.remove_quietly(path)
        if made is None or not scores:
            return None
        return Look(statistics.median(scores), made.bits / self.seconds)


# How many grain levels one step of the denoiser's strength stands for: at that it takes
# out about what the encoder does at the level.
_LEVELS_A_STRENGTH = 6
