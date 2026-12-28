"""Which scanned sheets show two facing pages, and where to cut them.

One sheet alone does not tell: a landscape page set in two columns with a wide
gap looks the same. So :func:`measured` says what one sheet looks like, and
:func:`cuts` decides for all of a document. Facing pages are wider than high,
with a band without print near the middle. That they are two pages takes one of

- the fold, a thin dark line in that band, in the same place on several sheets;
- printed page numbers that follow one another on both sides (:func:`numbered`);
- somebody who has looked at them.

Once it is known of the document, its sheets with little or nothing on one side
are cut too, where the others are. What stays unsure is not cut: two pages on
one sheet can still be read, half a table cannot.
"""

from __future__ import annotations

import math
import re
import statistics
import subprocess
from collections.abc import Callable, Collection, Mapping, Sequence
from typing import NamedTuple

from medialib.lib import imagemagick, toolcapture

__all__ = ["Sheet", "cuts", "follow", "looks_wide", "measured", "numbered",
           "sheet"]

# How wide a sheet of two pages is against its height.
_NARROWEST, _WIDEST = 1.1, 2.0

# A sheet is measured as this many columns by this many rows of how much ink
# there is, each from 0 to 255.
_COLUMNS, _ROWS = 240, 30
# The ink from which there is print in a cell.
_PRINT = 8
# The rows that may have print in the band between the pages, as a share: a
# watermark or a heading can run across both.
_CROSSED = 0.2
# The widest a fold is, in columns.
_FOLD = 4
# Where the band has to come to, as shares of the width.
_MIDDLE = (0.4, 0.6)
# How wide the band is at least where both pages have print. Of 50 scanned
# sheets the narrowest had 0.06; columns are 0.02 to 0.04 apart.
_BAND = 0.05
# How many of the rows have print on a side that has some.
_PRINTED = 0.2
# How far apart folds of the same document are, as a share of the width.
_SAME_FOLD = 0.03
# How far the shape of a sheet may be from the usual one.
_SAME_SHAPE = 0.12
# The fewest sheets that say something about a document.
_SEVERAL = 3
# The most sheets of a document that are looked at closely.
_ASKED_ABOUT = 8

# The scale at which specks are gone and letters are not, from 300 dpi.
_LOOKED_AT = "25%"
_INK = ("-negate", "-lat", "25x25+12%")


class Sheet(NamedTuple):
    """What a sheet that stands upright looks like, places as shares of its
    width: how wide it is against its height, the band without print near its
    middle, the dark line in it if there is one, and how much of what is left
    and right of it is printed."""

    shape: float
    band: tuple[float, float]
    fold: float | None
    left: float
    right: float

    @property
    def printed_twice(self) -> bool:
        """Whether both sides have print, with room between them."""
        return self.band[1] - self.band[0] >= _BAND \
            and min(self.left, self.right) >= _PRINTED


    def turned_over(self) -> Sheet:
        """The same sheet, had it been looked at the other way up."""
        start, end = self.band
        return Sheet(self.shape, (1 - end, 1 - start),
                     None if self.fold is None else 1 - self.fold,
                     self.right, self.left)


def looks_wide(shape: float) -> bool:
    """Whether a sheet of this width against its height can be two pages."""
    return _NARROWEST <= shape <= _WIDEST


def measured(path: str, facing: int, shape: float) -> Sheet | None:
    """The sheet in the picture ``path``, drawn at 300 dpi, once it is turned
    ``facing`` degrees clockwise; None where it has no band to be cut in."""
    done = toolcapture.watched(
        imagemagick.convert_argv(
            [path, *(["-rotate", str(facing)] if facing else []),
             "-resize", _LOOKED_AT, *_INK, "-filter", "box", "-resize",
             "%dx%d!" % (_COLUMNS, _ROWS), "-depth", "8", "gray:-"]),
        announce=False, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)
    return sheet(done.stdout or b"", shape) if done.returncode == 0 else None


def sheet(ink: bytes, shape: float) -> Sheet | None:
    """:func:`measured` from the ink of each cell, row by row."""
    if len(ink) != _COLUMNS * _ROWS or not looks_wide(shape):
        return None
    printed = [sum(cell > _PRINT for cell in ink[column::_COLUMNS]) / _ROWS
               for column in range(_COLUMNS)]
    found = _band(printed)
    if found is None:
        return None
    start, end, fold = found
    return Sheet(shape, (start / _COLUMNS, end / _COLUMNS),
                 None if fold is None else fold / _COLUMNS,
                 _mean(printed[:start]), _mean(printed[end:]))


def _mean(shares: Sequence[float]) -> float:
    return sum(shares) / len(shares) if shares else 0.0


def _band(printed: Sequence[float]) -> tuple[int, int, float | None] | None:
    """The run of columns without print that takes up most of the middle, over
    at most one thin line, and the middle of that line."""
    runs: list[tuple[int, int]] = []
    start = 0
    for column in range(len(printed) + 1):
        if column == len(printed) or printed[column] > _CROSSED:
            if column > start:
                runs.append((start, column))
            start = column + 1
    found: list[tuple[int, int, float | None]] = [
        (first, last, None) for first, last in runs]
    found += [(first, last, (line + after) / 2)
              for (first, line), (after, last) in
              zip(runs, runs[1:], strict=False) if after - line <= _FOLD]
    low, high = (share * len(printed) for share in _MIDDLE)
    found = [one for one in found if one[1] > low and one[0] < high]
    # Beside a page of few words there is a wider one, off the middle.
    return max(found, key=lambda one: (min(one[1], high) - max(one[0], low),
                                       one[1] - one[0]), default=None)


def cuts(sheets: Mapping[int, Sheet],
         *proofs: Callable[[Sequence[int]], Collection[int]]) -> dict[int, float]:
    """Where to cut which of a document's ``sheets``, by page number.

    Each of ``proofs`` is given sheets that could be two pages, no more than
    it takes to tell, and says of which it knows that they are; it is asked only
    where the folds, and those before it, do not settle it."""
    likely = [number for number, one in sheets.items() if one.printed_twice]
    if not likely:
        return {}
    shape = statistics.median(sheets[number].shape for number in likely)
    alike = {number: one for number, one in sheets.items()
             if abs(one.shape - shape) <= _SAME_SHAPE * shape}
    likely = [number for number in likely if number in alike]
    folds = [one.fold for one in alike.values()
             if one.fold is not None and _MIDDLE[0] <= one.fold <= _MIDDLE[1]]
    usual = statistics.median(folds or [
        sum(alike[number].band) / 2 for number in likely])
    folded = sum(abs(fold - usual) <= _SAME_FOLD for fold in folds)
    known: set[int] = set()
    if len(likely) >= _SEVERAL and folded >= max(_SEVERAL, len(alike) / 4):
        known = set(alike)
    some = likely[::math.ceil(len(likely) / _ASKED_ABOUT)]
    for proof in proofs:
        if known:
            break
        known = set(proof(some)) & set(some)
        if len(known) >= max(_SEVERAL, len(some) / 2):
            known = set(alike)
    return {number: _cut(alike[number], usual, len(known) > 1)
            for number in sorted(known)}


def _cut(one: Sheet, usual: float, others: bool) -> float:
    """Where a sheet is cut: at its fold, or else where the others are, as far
    as the band goes."""
    if one.fold is not None and (
            abs(one.fold - usual) <= _SAME_FOLD or not others):
        return one.fold
    if not others:
        return sum(one.band) / 2
    return min(max(usual, one.band[0]), one.band[1])


# The parts of a sheet that page numbers are printed in, by where they start.
_EDGES = {"north": "100%x14%+0+0", "south": "100%x14%+0+0"}


def numbered(path: str, facing: int, middle: float) -> bool:
    """Whether the sheet in the picture ``path``, once turned ``facing`` degrees
    clockwise, has page numbers that follow one another left and right of
    ``middle``, at its head or its foot."""
    for edge, part in _EDGES.items():
        cut = toolcapture.watched(
            imagemagick.convert_argv(
                [path, *(["-rotate", str(facing)] if facing else []),
                 "-gravity", edge, "-crop", part, "+repage", "png:-"]),
            announce=False, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)
        if cut.returncode != 0 or not cut.stdout:
            continue
        read = toolcapture.watched(
            ["tesseract", "stdin", "stdout", "--dpi", "300", "--psm", "11", "tsv"],
            announce=False, input=cut.stdout, stdout=subprocess.PIPE)
        if read.returncode == 0 and follow(
                (read.stdout or b"").decode("utf-8", "replace"), middle):
            return True
    return False


def follow(table: str, middle: float) -> bool:
    """:func:`numbered` from tesseract's table of the words it found."""
    wide = 0
    sides: tuple[list[tuple[int, int, int]], ...] = ([], [])
    for line in table.splitlines()[1:]:
        cells = line.split("\t")
        if len(cells) != 12:
            continue
        left, top, width, height = map(int, cells[6:10])
        if cells[0] == "1":
            wide = width
        told = re.fullmatch(r"\W*(\d{1,3})\W*", cells[11])
        if told and wide:
            sides[left + width / 2 > middle * wide].append(
                (int(told[1]), top, height))
    # In a table, more than one number stands at the same height.
    return any(right - number == 1 and abs(there - top) <= 2 * max(tall, high)
               and all(sum(abs(other[1] - at) <= max(tall, high)
                           for other in side) == 1
                       for side, at in zip(sides, (top, there), strict=True))
               for number, top, tall in sides[0]
               for right, there, high in sides[1])
