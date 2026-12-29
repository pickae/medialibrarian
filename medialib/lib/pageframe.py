"""The frame a set of pages shares, the pages that are off it, and the boxes
that would bring them in line.

Pages made alike come out of a trim alike: the box of the majority, as a share
of the page, is what a page of that set looks like. :func:`survey` finds it
per orientation (upright and landscape pages are not alike), and :func:`outliers`
names the pages whose box is off it by more than the set's own spread.

For one page there are two boxes: :func:`around` its content, and the usual
frame laid over the content (:func:`framed`), which gives a page holding one
small picture the size of the others. Which of them a page gets is for the
caller to say. :func:`bands` finds the ink at an edge that plain paper sets
apart from the rest - a hair or a scanner's edge, or a page number - and
:func:`cut` takes such a band off a box.
"""

from __future__ import annotations

import statistics
from collections.abc import Sequence
from dataclasses import dataclass

from medialib.lib.pageink import Box, Mask

__all__ = ["BAND_DEPTH", "BAND_GAP_CELLS", "MIN_GROUP", "MIN_TOLERANCE",
           "SAME_SIZE", "SIDES", "Band", "Frame", "Page", "area", "around", "bands",
           "change", "cut", "framed", "outliers", "recropped", "survey"]

SIDES = ("left", "top", "right", "bottom")

# The fewest pages of one orientation a set needs before it has a usual frame
# to be measured against: below it every page is as likely to be the odd one.
MIN_GROUP = 5

# How far, as a share of the page's edge, a box may differ from the usual
# frame before the page stands out - at least this much, and at least half the
# spread of the set's middle half, so that in a set whose pages vary anyway
# not every page does.
MIN_TOLERANCE = 0.01

# A crop whose area differs from another's by at most this share is the same size: a
# few pixels on a side.
SAME_SIZE = 0.003

# Ink at an edge is a band when it is at most this share of the page's edge
# deep, and the plain paper after it at least BAND_GAP_CELLS.
BAND_DEPTH = 0.06
BAND_GAP_CELLS = 3


@dataclass(frozen=True)
class Page:
    """One page: its size, the box it is to be cropped to (the whole page when
    it is kept whole), the trim's own box, and the colour of its paper - ""
    when it has none, its margin being part of the picture. ``plain`` is whether the
    trim read what it takes off as paper."""

    name: str
    width: int
    height: int
    box: Box
    trim: Box | None = None
    paper: str = ""
    plain: bool = False

    @property
    def whole(self) -> bool:
        """Whether it is kept whole."""
        return self.box == (0, 0, self.width, self.height)

    @property
    def landscape(self) -> bool:
        return self.width > self.height

    def share(self, box: Box) -> tuple[float, float]:
        """<box>'s width and height as shares of the page's."""
        return ((box[2] - box[0]) / self.width, (box[3] - box[1]) / self.height)


@dataclass(frozen=True)
class Frame:
    """The box most pages of one orientation have: its width and height as
    shares of the page, and how far a page may be off each before it stands
    out."""

    width: float
    height: float
    tolerance_w: float
    tolerance_h: float
    pages: int

    def size(self, page: Page) -> tuple[int, int]:
        """The frame's width and height in <page>'s pixels."""
        return round(self.width * page.width), round(self.height * page.height)


@dataclass(frozen=True)
class Band:
    """Ink at one <side> of a box, set apart from the rest by plain paper:
    <region> is the band on the page, and <edge> where that side of the box
    goes should it be cut off."""

    side: str
    region: Box
    edge: int


def _quartiles(values: list[float]) -> tuple[float, float, float]:
    if len(values) < 4:
        middle = statistics.median(values)
        return middle, middle, middle
    q1, q2, q3 = statistics.quantiles(values, n=4)
    return q1, q2, q3


def survey(pages: list[Page]) -> dict[bool, Frame]:
    """The usual frame of each orientation (landscape True or False) that has
    at least :data:`MIN_GROUP` pages."""
    found: dict[bool, Frame] = {}
    for landscape in (False, True):
        group = [page for page in pages if page.landscape == landscape]
        if len(group) < MIN_GROUP:
            continue
        widths = [page.share(page.box)[0] for page in group]
        heights = [page.share(page.box)[1] for page in group]
        w1, w2, w3 = _quartiles(widths)
        h1, h2, h3 = _quartiles(heights)
        found[landscape] = Frame(
            w2, h2, max(MIN_TOLERANCE, (w3 - w1) / 2),
            max(MIN_TOLERANCE, (h3 - h1) / 2), len(group))
    return found


def outliers(pages: list[Page], frames: dict[bool, Frame]
             ) -> list[tuple[Page, Frame, str]]:
    """The pages whose box stands out from their orientation's usual frame,
    each with that frame and what stands out, in order. A page with no paper
    (:attr:`Page.paper`) is never one."""
    found = []
    for page in pages:
        frame = frames.get(page.landscape)
        if frame is None or not page.paper:
            continue
        width, height = page.share(page.box)
        off = []
        if abs(width - frame.width) > frame.tolerance_w:
            off.append("%s (%.0f%% of the page's width against %.0f%%)"
                       % ("wider" if width > frame.width else "narrower",
                          100 * width, 100 * frame.width))
        if abs(height - frame.height) > frame.tolerance_h:
            off.append("%s (%.0f%% of its height against %.0f%%)"
                       % ("taller" if height > frame.height else "shorter",
                          100 * height, 100 * frame.height))
        if off:
            found.append((page, frame, " and ".join(off)))
    return found


def area(box: Box) -> int:
    return (box[2] - box[0]) * (box[3] - box[1])


def change(before: Box, after: Box) -> str:
    """Whether a page is "tighter" or "looser" in <after> than in <before>, by its
    area, or the "same"."""
    share = area(after) / area(before)
    if abs(share - 1) <= SAME_SIZE:
        return "same"
    return "looser" if share > 1 else "tighter"


def _size(box: Box) -> str:
    return "%dx%d" % (box[2] - box[0], box[3] - box[1])


def _place(box: Box) -> str:
    return "%s+%d+%d" % (_size(box), box[0], box[1])


def recropped(page: Page, box: Box, why: str) -> str:
    """A page's new crop to <box> in words: its sizes, the reason and every box it
    had."""
    return "%s -> %s: %s - %s; the trim found %s and kept %s, the crop is %s" % (
        _size(page.box), _size(box), change(page.box, box), why,
        _place(page.trim) if page.trim else "no box",
        "the whole page" if page.whole else _place(page.box), _place(box))


def around(content: Box, margin: int, page: Page) -> Box:
    """<content> with <margin> pixels on every side, as far as <page> goes."""
    return (max(0, content[0] - margin), max(0, content[1] - margin),
            min(page.width, content[2] + margin),
            min(page.height, content[3] + margin))


def framed(content: Box, margin: int, frame: Frame, page: Page) -> Box:
    """<frame> centred on <content> and kept on <page>, widened in a direction
    where <content> and its <margin> run past it."""
    width, height = frame.size(page)
    width = min(page.width, max(width, content[2] - content[0] + 2 * margin))
    height = min(page.height, max(height, content[3] - content[1] + 2 * margin))
    left = (content[0] + content[2] - width) // 2
    top = (content[1] + content[3] - height) // 2
    left = min(max(0, left), page.width - width)
    top = min(max(0, top), page.height - height)
    return left, top, left + width, top + height


def bands(mask: Mask, box: Box, margin: int, sides: Sequence[str]
          ) -> list[Band]:
    """The bands of ink at those of <sides> of <box> that have one, in the
    order asked. Cutting one off leaves <margin> pixels of paper."""
    cells = mask.to_cells(box)
    found = (_band(mask, cells, side, margin) for side in sides)
    return [band for band in found if band is not None]


def _band(mask: Mask, cells: tuple[int, int, int, int], side: str,
          margin: int) -> Band | None:
    """The band of ink at <side> of <cells> that plain paper sets apart from
    the rest, if there is one shallow enough (see :data:`BAND_DEPTH`)."""
    left, top, right, bottom = cells
    across = side in ("left", "right")
    if across:
        lines = range(left, right) if side == "left" else range(right - 1, left - 1, -1)
        ink = lambda at: mask.column(at, top, bottom)  # noqa: E731
        limit = BAND_DEPTH * mask.width
    else:
        lines = range(top, bottom) if side == "top" else range(bottom - 1, top - 1, -1)
        ink = lambda at: mask.row(at, left, right)  # noqa: E731
        limit = BAND_DEPTH * mask.height
    order = list(lines)
    at = 0
    while at < len(order) and ink(order[at]):
        at += 1
    band = at
    while at < len(order) and not ink(order[at]):
        at += 1
    if band == 0 or at - band < BAND_GAP_CELLS or at >= len(order) or band > limit:
        return None
    resumes = order[at]
    if side == "left":
        region_cells, edge_cells = (left, top, left + band, bottom), resumes
    elif side == "right":
        region_cells, edge_cells = (right - band, top, right, bottom), resumes + 1
    elif side == "top":
        region_cells, edge_cells = (left, top, right, top + band), resumes
    else:
        region_cells, edge_cells = (left, bottom - band, right, bottom), resumes + 1
    region = mask.to_page(region_cells)
    if across:
        edge = mask.to_page((edge_cells, 0, edge_cells, 1))[0]
    else:
        edge = mask.to_page((0, edge_cells, 1, edge_cells))[1]
    outwards = -margin if side in ("left", "top") else margin
    return Band(side, region, edge + outwards)


def cut(box: Box, band: Band) -> Box:
    """<box> with <band>'s side moved in to its edge (never outwards)."""
    left, top, right, bottom = box
    if band.side == "left":
        left = max(left, band.edge)
    elif band.side == "top":
        top = max(top, band.edge)
    elif band.side == "right":
        right = min(right, band.edge)
    else:
        bottom = min(bottom, band.edge)
    return left, top, right, bottom
