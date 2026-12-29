"""What is published about a film's cuts, held against what was measured.

A disc database lists how long each cut runs, which names a file of that length. A
page about a film's cuts says how many scenes differ and how long they are together,
which can agree with the measured map of two files or not.

Nothing published ever sets where a scene starts: its timecodes are not exact to the
frame, and may describe another release.
"""

from __future__ import annotations

from collections.abc import Iterable

from medialib.lib.dvdcompare import ListedCut

__all__ = ["name_by_length", "in_words", "agreement"]

# How far a file's length may be from a listed one, in seconds: lists give whole
# seconds, and leave out or count a logo.
SAME_LENGTH = 3.0

# A published length is a round figure. It disagrees where it is off by more than a
# minute and by more than this share of the larger of the two.
OFF_SECONDS = 60.0
OFF_SHARE = 0.25


def name_by_length(seconds: float, listed: Iterable[ListedCut]) -> str:
    """What the listed cut of this length is called; "" where none is, or where two of
    different names are."""
    names: dict[str, str] = {}
    for cut in listed:
        if cut.name and abs(cut.seconds - seconds) <= SAME_LENGTH:
            names.setdefault(cut.name.casefold(), cut.name)
    return next(iter(names.values())) if len(names) == 1 else ""


def in_words(seconds: float) -> str:
    whole = round(seconds)
    return "%d min %02d s" % divmod(whole, 60) if whole >= 60 else "%d s" % whole


def agreement(measured: tuple[int, float], published: tuple[int, float]
              ) -> tuple[str, bool]:
    """How the measured differences compare with the published ones, each as scenes and
    seconds, and whether they clearly contradict each other. Only the length decides:
    what one source counts as a scene is two to another."""
    scenes, seconds = published
    if seconds <= 0:
        return "", False
    off = abs(measured[1] - seconds)
    contradicts = off > OFF_SECONDS and off > OFF_SHARE * max(measured[1], seconds)
    counted = ["%d scene%s, " % (number, "" if number == 1 else "s") if number else ""
               for number in (measured[0], scenes)]
    return "measured: %s%s; documented: %sabout %s; %s" % (
        counted[0], in_words(measured[1]), counted[1], in_words(seconds),
        "DOES NOT AGREE" if contradicts else "agrees"), contradicts
