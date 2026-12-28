"""What an encoder's quality level buys: size and score at several levels, and
two such curves held against each other.

Sizes are compared the way the codec literature does (BD-rate): the mean of the
log size ratio at equal score, over the score range both curves share.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

__all__ = ["Point", "bd_rate", "curves", "interpolate", "level_for_score"]


@dataclass(frozen=True)
class Point:
    """One setting's mean over the crops: its quality number, the bits per
    pixel it wrote, and the score its pictures got."""

    quality: float
    bpp: float
    score: float


def interpolate(xs, ys, x: float) -> float:
    """Piecewise linear through (xs, ys), xs ascending, carried on past either
    end along the nearest step."""
    if len(xs) < 2:
        return ys[0]
    i = 0
    while i < len(xs) - 2 and x > xs[i + 1]:
        i += 1
    x0, x1, y0, y1 = xs[i], xs[i + 1], ys[i], ys[i + 1]
    if x1 == x0:
        return y0
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


def curves(rows) -> dict:
    """``(road, setting) -> [Point]``, ordered by quality, from the scored
    encodes: each row ``(road, setting, quality, bits, pixels, score)``. The
    bits are summed over the crops before dividing, so a large crop weighs
    what it costs; the score is the plain mean."""
    sums: dict = defaultdict(lambda: [0, 0, 0.0, 0])
    for road, setting, quality, bits, pixels, score in rows:
        total = sums[(road, setting, quality)]
        total[0] += bits
        total[1] += pixels
        total[2] += score
        total[3] += 1
    found: dict = defaultdict(list)
    for (road, setting, quality), (bits, pixels, score, n) in sums.items():
        if pixels:
            found[(road, setting)].append(Point(quality, bits / pixels,
                                                score / n))
    return {key: sorted(points, key=lambda p: p.quality)
            for key, points in found.items()}


def _by_score(points):
    ordered = sorted(points, key=lambda p: p.score)
    return [p.score for p in ordered], [math.log(p.bpp) for p in ordered]


def bd_rate(test, reference, steps: int = 200) -> float | None:
    """How much larger <test>'s files are than <reference>'s at equal score,
    as a fraction (0.05 is 5 % larger), over the scores both reach - or None
    when they share no range to compare over."""
    test_scores, test_sizes = _by_score(test)
    ref_scores, ref_sizes = _by_score(reference)
    low = max(test_scores[0], ref_scores[0])
    high = min(test_scores[-1], ref_scores[-1])
    if high <= low:
        return None
    total = 0.0
    for k in range(steps + 1):
        score = low + (high - low) * k / steps
        total += (interpolate(test_scores, test_sizes, score)
                  - interpolate(ref_scores, ref_sizes, score))
    return math.exp(total / (steps + 1)) - 1


def level_for_score(points, score: float) -> float:
    ordered = sorted(points, key=lambda p: p.score)
    return interpolate([p.score for p in ordered],
                        [p.quality for p in ordered], score)
