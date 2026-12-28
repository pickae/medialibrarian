"""Which marks on a scanned page are dirt: dust, specks and crumbs, told from
print by their size and by what lies around them.

:func:`on_page` says which marks of a page to paint over. :func:`marks` lists
the connected dark marks, :func:`dirt` picks among them. All lengths are pixels
at 300 dpi, scaled to the page's resolution.

On a scan in greys, faint print and pencil break up into dark specks that are
all that is left of longer strokes. So the marks are listed twice, dark ones and
everything a little darker than the paper: a speck is only what is small in both
lists, and print is what is long in the second.

Size alone does not tell a speck from a full stop, so there are two rules:

- a tiny mark goes wherever it lies. Beside print it goes only on a dusty page,
  one whose bare paper has so many specks that some have to be there; on any
  other page those are the dots of thin letters and crumbs of broken ones;
- a larger one, up to the size of a letter, goes only away from print, and only
  where a page has several. A lone one can be a point in a chart.

Faint print looks like dust, so what is arranged as only print is stays in
both: a row of small marks (a faint line of text, dotted leaders), a dense
patch (a stamp, the dots of a photo), a flat piece (part of a minus or of a
fraction's bar), dots at one distance (an ellipsis) and a round dot between the
letters of a line.
"""

from __future__ import annotations

import re
import subprocess
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator
from itertools import islice
from typing import NamedTuple

from medialib.lib import imagecodecs, imagemagick, toolcapture

__all__ = ["DARKEST_PAPER", "WORTH_IT", "Mark", "dirt", "marks", "on_page",
           "paper"]

# Fewer larger marks away from print than this, and all of them stay.
WORTH_IT = 5
# On paper darker than this, of 255, print does not stand out enough to tell.
DARKEST_PAPER = 110
# What is darker than this share of the paper is a mark, and what is darker than
# this one belongs to it.
_DARK = 0.7
_FAINT = 0.9

# The resolution the lengths below are for.
_DPI = 300
# From this long in one direction a mark is print.
_LETTER = 17
# Marks of less area than this are tiny. All of 32 full stops and commas of
# clean print were larger; at 20, five were not.
_TINY = 12
# How far from print a larger mark has to lie, and a tiny one on a page that is
# not dusty.
_AWAY = 50
_BESIDE = 14
# How near the edge of the sheet a mark counts as touching it, in pixels.
_EDGE = 6
# The outer share of the sheet, where dense marks are the scanner's edge.
_RIM = 0.05
# A patch is dense with so many marks in this distance of one another.
_CROWD = 12
_CROWDED = 60
# The width of the squares that marks are looked up by.
_CELL = 64


class Mark(NamedTuple):
    """A connected dark mark: its box, right and bottom exclusive, and how many
    pixels it has."""

    left: int
    top: int
    right: int
    bottom: int
    area: int

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.bottom - self.top

    @property
    def extent(self) -> int:
        return max(self.width, self.height)

    def holds(self, other: Mark, by: int = 0) -> bool:
        """Whether ``other`` lies within the box, or ``by`` pixels around it."""
        return (self.left - by <= other.left and other.right <= self.right + by
                and self.top - by <= other.top
                and other.bottom <= self.bottom + by)

    def apart(self, other: Mark) -> tuple[int, int]:
        """How far the two boxes lie apart, across and down."""
        return (max(0, self.left - other.right, other.left - self.right),
                max(0, self.top - other.bottom, other.top - self.bottom))


Near = Callable[[Mark, float], Iterator[Mark]]


def paper(path: str) -> int:
    """How bright the paper of the page in ``path`` is, from 0 to 255: the
    commonest light grey of its middle. 0 where it cannot be read."""
    told = _told([imagecodecs.coder_prefixed(path) + "[0]", "-colorspace", "Gray",
                  "-gravity", "center", "-crop", "60%x60%+0+0", "+repage",
                  "-scale", "25%", "-depth", "8", "-format", "%c",
                  "histogram:info:"])
    count: Counter[int] = Counter()
    for pixels, grey in re.findall(r"^\s*(\d+): \(\s*(\d+)", told, re.M):
        count[int(grey)] += int(pixels)
    if not count:
        return 0
    return max(range(256), key=lambda grey: sum(
        count[near] for near in range(grey - 4, grey + 5)) if grey >= 90 else 0)


def marks(path: str, bright: int, share: float = _DARK) -> list[Mark]:
    """Every connected mark of the page in ``path`` that is darker than
    ``share`` of paper as ``bright`` as :func:`paper` says. None where there are
    more than ImageMagick can count, as on a page full of screened photos."""
    told = _told([imagecodecs.coder_prefixed(path) + "[0]", "-colorspace", "Gray",
                  "-threshold", "%.1f%%" % (100 * share * bright / 255),
                  "-define", "connected-components:verbose=true",
                  "-connected-components", "8", "null:"])
    return [Mark(left, top, left + width, top + height, area)
            for width, height, left, top, area in (
                map(int, found) for found in re.findall(
                    r"^\s*\d+: (\d+)x(\d+)\+(\d+)\+(\d+) \S+ (\d+)\S* \S*\(0",
                    told, re.M))]


def on_page(path: str, width: int, height: int, dpi: float = _DPI) -> list[Mark]:
    """The dirt on the page in ``path``, ``width`` by ``height`` pixels at
    ``dpi``. None on a sheet too dark to tell print on."""
    bright = paper(path)
    if bright < DARKEST_PAPER:
        return []
    found = faint = marks(path, bright)
    if found and _told([imagecodecs.coder_prefixed(path) + "[0]", "-format", "%k",
                        "info:"]).strip() not in ("1", "2"):
        faint = marks(path, bright, _FAINT)
    return sorted(dirt(found, faint, width, height, dpi)) if faint else []


def _told(args: list[str]) -> str:
    done = toolcapture.watched(imagemagick.convert_argv(args), announce=False,
                               stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)
    return done.stdout.decode("utf-8", "replace") if done.returncode == 0 else ""


def dirt(dark: Iterable[Mark], faint: Iterable[Mark], width: int, height: int,
         dpi: float = _DPI) -> set[Mark]:
    """Those of the ``dark`` marks on a page of ``width`` by ``height`` pixels
    that are to be painted over, each with the blur around it. ``faint`` are the
    marks as they are with all that is a little darker than the paper; the same
    ones on a page in black and white."""
    scale = dpi / _DPI
    letter, tiny = _LETTER * scale, _TINY * scale * scale
    dark, faint = list(dark), list(faint)
    specks = {mark for mark in faint if mark.extent < letter}
    near_speck = _nearby(specks)
    # Each with all that belongs to it: a dark dot can be the core of a piece of
    # a pencil's stroke, and is judged by the size of that.
    found = list({speck for mark in dark if mark.extent < letter
                  for speck in ([mark] if mark in specks else near_speck(mark, 0))
                  if speck.holds(mark)})
    found += [mark for mark in faint if mark.extent >= letter]
    # The dark strokes too: with all that is faint, writing can be one with the
    # lines it stands on and the edge of the sheet.
    print_near = _nearby({mark for mark in (*found, *dark)
                          if mark.extent >= letter
                          and not _touches(mark, width, height)})

    def away(mark: Mark) -> bool:
        reach = _AWAY * scale
        return not any(across * across + down * down <= reach * reach
                       for across, down in map(mark.apart, print_near(mark, reach)))

    gone = {mark for mark in found if mark.extent < letter
            and (mark.area < tiny or away(mark))}
    gone -= {mark for mark in gone
             if mark.width >= max(5 * scale, 3 * mark.height)}
    gone -= _evenly_spaced(found, scale)
    gone -= {mark for mark in gone if mark.area >= 2 * tiny
             and _in_a_line(mark, print_near, scale)}
    for row in _rows(found, scale):
        gone -= {mark for mark in gone if row.holds(mark, 4)}
    gone = _scattered(gone, width, height, scale)

    solid = [mark for mark in found if mark.extent >= letter / 2
             and mark not in gone and not _touches(mark, width, height)]
    solid_near = _nearby(solid)
    reach = _BESIDE * scale
    beside = {mark for mark in gone if mark.area < tiny
              and any(max(mark.apart(other)) <= reach
                      for other in solid_near(mark, reach))}
    if beside and not _dusty(gone, len(beside), solid, found, width, height, scale):
        gone -= beside
    larger = {mark for mark in gone if mark.area >= tiny}
    return gone if len(larger) >= WORTH_IT else gone - larger


def _nearby(some: Iterable[Mark]) -> Near:
    """What finds those of ``some`` that may lie within a distance of a mark."""
    cells: defaultdict[tuple[int, int], list[Mark]] = defaultdict(list)
    for mark in some:
        for x in range(mark.left // _CELL, mark.right // _CELL + 1):
            for y in range(mark.top // _CELL, mark.bottom // _CELL + 1):
                cells[x, y].append(mark)

    def near(mark: Mark, reach: float) -> Iterator[Mark]:
        by = int(reach)
        seen = {mark}
        for x in range((mark.left - by) // _CELL, (mark.right + by) // _CELL + 1):
            for y in range((mark.top - by) // _CELL, (mark.bottom + by) // _CELL + 1):
                for other in cells.get((x, y), ()):
                    if other not in seen:
                        seen.add(other)
                        yield other
    return near


def _touches(mark: Mark, width: int, height: int) -> bool:
    return (min(mark.left, mark.top) <= _EDGE or mark.right >= width - _EDGE
            or mark.bottom >= height - _EDGE)


def _rows(found: Iterable[Mark], scale: float) -> list[Mark]:
    """The boxes of small or broken print: many small marks in one line."""
    parts = [mark for mark in found if mark.area >= 3
             and mark.width <= 200 * scale and mark.height <= 60 * scale]
    near, seen, rows = _nearby(parts), set[Mark](), []
    for start in parts:
        if start in seen:
            continue
        seen.add(start)
        row, todo = [], [start]
        while todo:
            mark = todo.pop()
            row.append(mark)
            for other in near(mark, 14 * scale):
                across, down = mark.apart(other)
                if other not in seen and across <= 14 * scale and down <= 5 * scale:
                    seen.add(other)
                    todo.append(other)
        box = Mark(min(mark.left for mark in row), min(mark.top for mark in row),
                   max(mark.right for mark in row),
                   max(mark.bottom for mark in row), 0)
        small = sum(mark.extent < _LETTER * scale for mark in row)
        if (len(row) >= 8 and 2 * small >= len(row) and box.width >= 4 * box.height
                and 8 * scale <= box.height <= 70 * scale):
            rows.append(box)
    return rows


def _evenly_spaced(found: Iterable[Mark], scale: float) -> set[Mark]:
    """Three or more marks alike, in one line, at one distance."""
    dots = [mark for mark in found if mark.extent < _LETTER * scale
            and mark.area >= 6 * scale * scale]
    near, spared = _nearby(dots), set[Mark]()

    def like(one: Mark, other: Mark) -> bool:
        return max(one.area, other.area) <= 1.8 * min(one.area, other.area)

    for mark in dots:
        for second in near(mark, 60 * scale):
            step = second.left - mark.left
            if (step < 8 * scale or not like(mark, second)
                    or abs(second.top - mark.top) > 4 * scale
                    or abs(second.bottom - mark.bottom) > 4 * scale):
                continue
            third = next((other for other in near(second, 60 * scale)
                          if abs(other.left - second.left - step) <= 5 * scale
                          and abs(other.top - mark.top) <= 5 * scale
                          and like(mark, other)), None)
            if third:
                spared |= {mark, second, third}
    return spared


def _in_a_line(mark: Mark, print_near: Near, scale: float) -> bool:
    """Whether it is a round dot with letters of one line on both sides."""
    if mark.extent > 1.5 * min(mark.width, mark.height) \
            or mark.area < 0.6 * mark.width * mark.height:
        return False
    line = [other for other in print_near(mark, 120 * scale)
            if other.height <= 60 * scale and mark.apart(other)[0] <= 120 * scale
            and other.top - 4 * scale <= mark.top
            and mark.bottom <= other.bottom + 4 * scale]
    return any(other.right <= mark.left for other in line) \
        and any(other.left >= mark.right for other in line)


def _scattered(gone: set[Mark], width: int, height: int, scale: float) -> set[Mark]:
    """Those of ``gone`` that do not lie dense, as faint print and shading do."""
    near, reach = _nearby(gone), _CROWDED * scale

    def crowded(mark: Mark) -> bool:
        x, y = mark.left + mark.right, mark.top + mark.bottom
        close = (True for other in near(mark, reach)
                 if (other.left + other.right - x) ** 2
                 + (other.top + other.bottom - y) ** 2 <= (2 * reach) ** 2)
        return sum(islice(close, _CROWD)) == _CROWD

    def at_the_rim(mark: Mark) -> bool:
        return (mark.left < _RIM * width or mark.top < _RIM * height
                or mark.right > width * (1 - _RIM)
                or mark.bottom > height * (1 - _RIM))
    return {mark for mark in gone if at_the_rim(mark) or not crowded(mark)}


def _dusty(gone: Iterable[Mark], beside: int, solid: Iterable[Mark],
           found: Iterable[Mark], width: int, height: int, scale: float) -> bool:
    """Whether at least half of the ``beside`` specks next to print are what
    the dust on the bare paper would put there."""
    cell = max(1, int(_CELL * scale))
    taken = {(x, y) for mark in found if mark.extent >= _LETTER * scale
             for x in range(mark.left // cell - 1, mark.right // cell + 2)
             for y in range(mark.top // cell - 1, mark.bottom // cell + 2)}

    def bare(x: int, y: int) -> bool:
        return ((x, y) not in taken
                and _RIM * width < x * cell < (1 - _RIM) * width
                and _RIM * height < y * cell < (1 - _RIM) * height)

    paper_left = cell * cell * sum(bare(x, y) for x in range(width // cell)
                                   for y in range(height // cell))
    dust = sum(bare(mark.left // cell, mark.top // cell) for mark in gone)
    around = sum(2 * _BESIDE * scale * (mark.width + mark.height) for mark in solid)
    return paper_left > 0 and 2 * dust * around >= beside * paper_left
