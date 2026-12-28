"""The paper around the print of a scanned document hidden, so that its pages
show the same, tight area.

Only the page's visible part changes (``/CropBox``): no pixel does, the file
gets no smaller, and what is hidden is still in it.

What a page must show is measured on the picture it is read from: its ink,
without dark edges of the sheet, and every word that was read. Ink at an edge
that plain paper sets apart from the rest is left out where it holds no word
and is what a scan has there: a punch hole or a copier's edge. Anything
else stays, as it could be a note by hand.

Pages of one kind, upright or landscape, then get one size, which nearly all of
them fit in. Each is shown where most pages have their print, or moved from
there by as little as its own print needs, as the left and the right pages of a
book differ. One that needs more than that size gets more, and is named.
"""

from __future__ import annotations

import contextlib
import os
import statistics
import subprocess
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from typing import NamedTuple

from medialib.lib import (
    imagemagick,
    inkareas,
    pagedirt,
    pageframe,
    pageink,
    pdfobjects,
)

__all__ = ["Area", "Crop", "Look", "Word", "areas", "content"]

# The paper left around the print, in millimetres.
_MARGIN = 5.0
# How far a dark edge may reach into a page, as a share of its side.
_EDGE = 0.08
# What differs from the paper by this much is ink, and so is what differs from the
# paper around it by less: in a notebook on yellowed paper, faint pencil lay
# outside the crop on three of sixteen pages without the second.
_FUZZ = "18%"
_FAINT = "25x25+8%"
# Smaller areas are specks, in cells of the mask (see pageink.ink_mask).
_SPECK = 24
# A punch hole: its least and its largest side in millimetres, and the share of
# the box around it that is dark, 0.79 for a circle. A letter by hand is smaller
# or has more paper in it.
_HOLE = 3.5, 9.0
_HOLE_FILLED = 0.7
# How much longer than the middle one of its kind a page's print may be to count
# for the size they all get.
_LONGER = 1.1
# A word of so many letters or digits is one, whatever is under it.
_LETTERS = 3
# The fewest pages of a kind that can leave one out of the size.
_FEW = 5
_POINTS = 72.0
_INCH = 25.4

# Left, top, right and bottom, from the top left of the page as it is shown.
Area = tuple[float, float, float, float]


class Word(NamedTuple):
    """A word that was read, and where."""

    text: str
    box: Area


class Look(NamedTuple):
    """The picture of a page: its size in pixels, how many of them make an
    inch, and its ink, None where that could not be told."""

    width: int
    height: int
    dpi: float
    ink: pageink.Mask | None


def _with_faint(path: str, dest: str) -> None:
    """The picture with what is darker than its surroundings made black."""
    subprocess.run(imagemagick.convert_argv(
        [path, "(", "-clone", "0", "-negate", "-lat", _FAINT, "-negate", ")",
         "-compose", "Darken", "-composite", "-depth", "8", dest]),
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)


def content(look: Look, words: Iterable[Word]) -> Area | None:
    """The part of the page that has to be seen, in pixels: None for one with
    nothing on it, and all of it where the ink is not known."""
    if look.ink is None:
        return 0, 0, look.width, look.height
    ink = inkareas.without_dark_edges(look.ink, _EDGE)
    cells = ink.bounds()
    read = [word.box for word in words if _is_there(look, ink, word)]
    box = None if cells is None else _without_marks(look, ink, read, cells)
    boxes: list[Area] = [*read, *([box] if box else [])]
    if not boxes:
        return None
    return (max(0, min(one[0] for one in boxes)),
            max(0, min(one[1] for one in boxes)),
            min(look.width, max(one[2] for one in boxes)),
            min(look.height, max(one[3] for one in boxes)))


def _is_there(look: Look, ink: pageink.Mask, word: Word) -> bool:
    """Whether a word is on the page: an engine reads a letter or two into dust and
    a dark edge, where no ink is left once those are gone, and into a hole."""
    if sum(map(str.isalnum, word.text)) >= _LETTERS:
        return True
    # Looked at with what is around it, as the word can lie on part of a hole.
    more = _HOLE[1] / _INCH * look.dpi
    left, top, right, bottom = word.box
    under = [part for part in inkareas.parts(ink, ink.to_cells((
                 int(max(0, left - more)), int(max(0, top - more)),
                 int(right + more), int(bottom + more))))
             if _overlap(ink.to_page(part.box), word.box)]
    return not all(_is_hole(look, ink, part) for part in under)


def _overlap(one: Area, other: Area) -> bool:
    return (one[0] < other[2] and other[0] < one[2]
            and one[1] < other[3] and other[1] < one[3])


def _is_hole(look: Look, ink: pageink.Mask, part: inkareas.Area) -> bool:
    """Whether a mark is as large, as round and as dark as a punch hole."""
    least, most = (side / _INCH * look.dpi for side in _HOLE)
    x0, y0, x1, y1 = ink.to_page(part.box)
    return (least <= min(x1 - x0, y1 - y0) and max(x1 - x0, y1 - y0) <= most
            and part.filled >= _HOLE_FILLED)


def _without_marks(look: Look, ink: pageink.Mask, words: Sequence[Area],
                   cells: pageink.Box) -> pageink.Box | None:
    """The part of the page in ``cells``, without what a scan has at its edges."""
    # In whole cells, as a box that went by way of pixels can be one too large,
    # and a band has to begin at its edge.
    whole = replace(ink, page_width=ink.width, page_height=ink.height)
    while True:
        bands = [band for band in pageframe.bands(whole, cells, 0, pageframe.SIDES)
                 if _of_the_scan(look, ink, band.region, words)]
        if not bands:
            break
        # What is cut off a side can have been the lowest ink as well.
        cells = _tight(ink, pageframe.cut(cells, bands[0]))
    # The last thing left has no paper beyond it to be set apart by.
    return None if _of_the_scan(look, ink, cells, words) else ink.to_page(cells)


def _tight(ink: pageink.Mask, cells: pageink.Box) -> pageink.Box:
    """``cells`` brought in to the ink in them, of which there is some."""
    left, top, right, bottom = cells
    rows = [y for y in range(top, bottom) if ink.row(y, left, right)]
    columns = [x for x in range(left, right) if ink.column(x, top, bottom)]
    return columns[0], rows[0], columns[-1] + 1, rows[-1] + 1


def _of_the_scan(look: Look, ink: pageink.Mask, cells: pageink.Box,
                 words: Sequence[Area]) -> bool:
    """Whether a part of the page holds no word, and nothing but marks that touch the edge
    of the page or look like a punch hole."""
    place = ink.to_page(cells)
    if any(_overlap(word, place) for word in words):
        return False
    for part in inkareas.parts(ink, cells):
        x0, y0, x1, y1 = ink.to_page(part.box)
        touches = x0 <= 0 or y0 <= 0 or x1 >= look.width or y1 >= look.height
        if not (touches or _is_hole(look, ink, part)):
            return False
    return True


def areas(needed: Mapping[int, Area | None], sizes: Mapping[int, tuple[float, float]],
          margin: float) -> tuple[dict[int, Area], list[int]]:
    """What each page shows, given what it ``needed`` and its size, all in one
    unit; and the pages that show more than the others of their kind."""
    shown: dict[int, Area] = {}
    larger = []
    for landscape in (False, True):
        kind = [number for number, (width, height) in sizes.items()
                if (width > height) == landscape]
        print_ = {number: box for number in kind
                  if (box := needed.get(number)) is not None}
        if not print_:
            shown.update((number, (0, 0, *sizes[number])) for number in kind)
            continue
        wide = _usual([box[2] - box[0] for box in print_.values()]) + 2 * margin
        high = _usual([box[3] - box[1] for box in print_.values()]) + 2 * margin
        left = statistics.median(box[0] for box in print_.values()) - margin
        top = statistics.median(box[1] for box in print_.values()) - margin
        for number in kind:
            box = print_.get(number)
            across = _span(left, wide, box and (box[0], box[2]), margin,
                           sizes[number][0])
            down = _span(top, high, box and (box[1], box[3]), margin,
                         sizes[number][1])
            shown[number] = across[0], down[0], across[1], down[1]
            if across[1] - across[0] > wide + 1e-6 or down[1] - down[0] > high + 1e-6:
                larger.append(number)
    return shown, sorted(larger)


def _usual(lengths: Sequence[float]) -> float:
    """The length that nearly all of ``lengths`` fit in."""
    ranked = sorted(lengths)
    if len(ranked) < _FEW:
        return ranked[-1]
    most = _LONGER * statistics.median(ranked)
    return max(length for length in ranked if length <= most)


def _span(start: float, length: float, print_: tuple[float, float] | None,
          margin: float, whole: float) -> tuple[float, float]:
    """A stretch of ``length`` from ``start``, moved, and made longer if need
    be, until ``print_`` and its margin are in it; within ``whole``."""
    if print_ is not None:
        first, last = max(0, print_[0] - margin), min(whole, print_[1] + margin)
        length = max(length, last - first)
        start = min(max(start, last - length), first)
    length = min(length, whole)
    start = min(max(0, start), whole - length)
    return start, start + length


class Crop:
    """The crop of one document: :meth:`look` at the pages' pictures while they
    are read, then :meth:`put` it on the pages."""

    def __init__(self) -> None:
        self._looks: dict[int, Look] = {}
        self.cropped = 0
        # By number: the pages that show more than the rest, those with nothing
        # on them, and those left as they were for what lies over them.
        self.larger: list[int] = []
        self.empty: list[int] = []
        self.left: list[int] = []

    def look(self, number: int, path: str, dpi: float) -> None:
        """Measure the page's picture, a PGM file that stands upright."""
        if number in self._looks:
            return
        with open(path, "rb") as handle:
            sizes = handle.read(64).split()[1:3]
        width, height = (int(size) for size in sizes)
        paper = pagedirt.paper(path)
        ink = None
        if paper:
            faint = path + ".faint.pgm"
            try:
                _with_faint(path, faint)
                ink = pageink.ink_mask(faint, "gray(%d)" % paper, _FUZZ, width,
                                       height, _SPECK)
            finally:
                with contextlib.suppress(OSError):
                    os.remove(faint)
        self._looks[number] = Look(width, height, dpi, ink)

    def put(self, document: pdfobjects.Document,
            words: Mapping[int, Iterable[Word]]) -> None:
        """Crop the pages looked at. ``words`` are those read on them, placed
        in pixels of the picture."""
        needed: dict[int, Area | None] = {}
        sizes = {}
        for number, look in self._looks.items():
            box = content(look, words.get(number, ()))
            scale = _POINTS / look.dpi
            needed[number] = box and (box[0] * scale, box[1] * scale,
                                      box[2] * scale, box[3] * scale)
            sizes[number] = document.pages[number - 1].shown
        shown, larger = areas(needed, sizes, _MARGIN / _INCH * _POINTS)
        self.empty = sorted(number for number, box in needed.items() if box is None)
        for number, (left, top, right, bottom) in shown.items():
            high = sizes[number][1]
            place = document.pages[number - 1].placed(
                left, high - bottom, right, high - top)
            if not document.lies_within(number, place):
                self.left.append(number)
                continue
            document.crop(number, place)
            self.cropped += 1
        self.larger = [number for number in larger if number not in self.left]

    def __str__(self) -> str:
        if not self.cropped:
            return ""
        said = ["%d page(s) cropped" % self.cropped]
        for what, numbers in (("larger than the rest", self.larger),
                              ("empty", self.empty),
                              ("not cropped, for what lies over it", self.left)):
            if numbers:
                said.append("%s: page%s %s" % (what, "s" if len(numbers) > 1 else "",
                                               _listed(numbers)))
        return ", ".join(said)


def _listed(numbers: Sequence[int]) -> str:
    """The numbers, with only the first ones of many."""
    named = ", ".join(map(str, numbers[:8]))
    return named + (" and %d more" % (len(numbers) - 8) if len(numbers) > 8 else "")
