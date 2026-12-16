"""Which of a comic book's pages are cropped out of line with the rest of the
book, and what crop would bring each of them in line - the geometry under
:mod:`medialib.lib.aicomiccrop`, which asks a vision model where the geometry
alone cannot tell.

convert-images' -c trim (:func:`medialib.cli.convert_images.trim_verdict`)
decides one page at a time. ImageMagick's ``-trim`` stops at the first pixel
that differs from the margin by more than the fuzz, so a single dust speck in
the margin holds that side of the box out at the speck - the page comes out
with a wide margin on that side and a narrow one on the other. And the verdict
is all or nothing: a trim that took more than MAX_TRIM_PERCENT in either
direction, or less than MIN_TRIM_PERCENT, keeps the whole page, so a page
whose art runs off one edge keeps the plain margins on the other three, and a
page holding one small picture keeps all its paper.

A book is a run of pages scanned alike, so most of them come out of the trim
alike: the output box of the majority, as a share of the page, is what a page
of that book looks like. :func:`survey` finds it per orientation (single pages
and spreads are not alike), and :func:`outliers` names the pages whose output
box is off it by more than the book's own spread - which are the only ones
looked at again.

For those, :func:`ink_mask` measures the content on a quarter-size copy with
the small specks taken out: ink pixels that touch, after a one-cell dilation,
fewer than :data:`SPECK_CELLS` others are dropped, which removes dust and
leaves a page number, a signature or a line of small print, whose strokes the
dilation joins. :func:`plan` turns that into a crop: the content plus the
trim's own margin, or, for content smaller than the book's usual frame with
room to spare (:data:`FRAME_SHARE`), that frame around it - so a page holding one small
picture is cropped like its neighbours rather than enlarged to fill the
screen. Smaller in one direction is enough: a tall, narrow picture gets the
frame's width and keeps its own height. Where the crop still stands out, a band
of ink at an edge that is
separated from the rest by plain paper (a hair, a scanner's edge - or a page
number) is offered as a :class:`Strip` for the model to judge.
"""

from __future__ import annotations

import statistics
import subprocess
from dataclasses import dataclass, field

from medialib.lib import imagecodecs, imagemagick

__all__ = ["SIDES", "MIN_GROUP", "MIN_TOLERANCE", "MASK_SCALE", "SPECK_CELLS",
           "Page", "Majority", "Mask", "Strip", "Plan", "measure",
           "survey", "outliers", "ink_mask", "speck_free", "parse_pgm", "plan",
           "cut",
           "restored"]

# A box is (left, top, right, bottom) in pixels, right and bottom exclusive.
Box = tuple[int, int, int, int]

SIDES = ("left", "top", "right", "bottom")

# The fewest pages of one orientation a book needs before it has a majority to
# be measured against: below it every page is as likely to be the odd one.
MIN_GROUP = 5

# How far, as a share of the page's edge, an output box may differ from the
# majority's before it is looked at again - at least this much, and at least
# half the spread of the book's middle half, so a book whose pages vary
# anyway is not re-checked page by page.
MIN_TOLERANCE = 0.01

# The mask is measured at 1/MASK_SCALE of the page's size. Each of its cells
# is a MASK_SCALE x MASK_SCALE block of the page holding any ink at all.
MASK_SCALE = 4

# A component of the dilated mask smaller than this many cells is a speck. A
# single-cell speck dilates to 9 cells, a 2x2 one to 16; the digit of a page
# number is several dozen.
SPECK_CELLS = 24

# Content is framed only when it is less than this share of the book's frame
# in a direction. A page a little smaller than the frame keeps its own tight
# crop: the frame of a book with many specked pages is itself a little wide,
# and widening a well-trimmed page to it would only add paper.
FRAME_SHARE = 0.85

# A band at an edge is offered as a strip when it is at most this share of
# the page's edge deep, and the plain paper after it at least STRIP_GAP_CELLS.
STRIP_DEPTH = 0.06
STRIP_GAP_CELLS = 3

# The four corners, their colour and lightness, as convert_images reads them.
_CORNERS = ("0,0", "w-1,0", "0,h-1", "w-1,h-1")
_CORNER_FORMAT = "".join(
    "%%[pixel:p{%s}] %%[fx:100*p{%s}.lightness]\n" % (at, at)
    for at in _CORNERS)


@dataclass(frozen=True)
class Page:
    """One page as the trim left it: its size, the box convert-images would
    encode (the whole page when it keeps it whole), the trim's own box, and
    the colour of its paper - the lightest corner, "" when no corner is light
    enough to be paper, which keeps the page out of the review."""

    name: str
    width: int
    height: int
    output: Box
    trim: Box | None = None
    paper: str = ""

    @property
    def landscape(self) -> bool:
        return self.width > self.height

    @property
    def border(self) -> int:
        """The margin the trim gives back: 1% of the shorter edge."""
        return min(self.width // 100, self.height // 100)

    def share(self, box: Box) -> tuple[float, float]:
        """<box>'s width and height as shares of the page's."""
        return ((box[2] - box[0]) / self.width, (box[3] - box[1]) / self.height)


@dataclass(frozen=True)
class Majority:
    """What most pages of one orientation come out as: the output box's
    width and height as shares of the page, and how far a page may be off
    each before it stands out."""

    width: float
    height: float
    tolerance_w: float
    tolerance_h: float
    pages: int


@dataclass(frozen=True)
class Mask:
    """The speck-free ink of a page at 1/scale size: ``data`` holds one byte
    per cell, row by row, non-zero where there is ink."""

    width: int
    height: int
    data: bytes
    page_width: int
    page_height: int

    def row(self, y: int, x0: int, x1: int) -> int:
        start = y * self.width
        segment = self.data[start + x0:start + x1]
        return len(segment) - segment.count(0)

    def column(self, x: int, y0: int, y1: int) -> int:
        segment = self.data[y0 * self.width + x:y1 * self.width:self.width]
        return len(segment) - segment.count(0)

    def bounds(self) -> tuple[int, int, int, int] | None:
        """The cells holding ink, as (left, top, right, bottom), or None."""
        rows = [y for y in range(self.height) if self.row(y, 0, self.width)]
        if not rows:
            return None
        top, bottom = rows[0], rows[-1] + 1
        columns = [x for x in range(self.width)
                   if self.column(x, top, bottom)]
        return columns[0], top, columns[-1] + 1, bottom

    def to_page(self, cells: tuple[int, int, int, int]) -> Box:
        """A box of cells as the page's pixels it covers, clamped to it."""
        sx = self.page_width / self.width
        sy = self.page_height / self.height
        left, top, right, bottom = cells
        return (max(0, int(left * sx)), max(0, int(top * sy)),
                min(self.page_width, int(-(-right * sx // 1))),
                min(self.page_height, int(-(-bottom * sy // 1))))

    def to_cells(self, box: Box) -> tuple[int, int, int, int]:
        sx = self.width / self.page_width
        sy = self.height / self.page_height
        return (int(box[0] * sx), int(box[1] * sy),
                min(self.width, int(-(-box[2] * sx // 1))),
                min(self.height, int(-(-box[3] * sy // 1))))


@dataclass(frozen=True)
class Strip:
    """A band of ink at one <side> of the crop, set apart from the content
    by plain paper: <region> is the band on the page, and <edge> where that
    side of the crop goes should it be cut off."""

    side: str
    region: Box
    edge: int


@dataclass
class Plan:
    """What a page's crop becomes: <box>, and the strips that could still
    come off it. <framed> when the box is the book's usual frame around
    content smaller than it."""

    page: Page
    content: Box
    box: Box
    framed: bool = False
    strips: list[Strip] = field(default_factory=list)


def measure(path: str, fuzz: str
            ) -> tuple[int, int, Box | None, list[tuple[str, float]]] | None:
    """One decode of the page at <path>: its width and height, ``-trim``'s
    box at <fuzz> (None for an empty one), and its four corners'
    ``(colour, lightness)``. None when it cannot be read."""
    answer = subprocess.run(
        imagemagick.convert_argv(
            [imagecodecs.coder_prefixed(path) + "[0]", "-fuzz", fuzz,
             "-format", "%w %h %@\n", "-write", "info:",
             "-colorspace", "sRGB", "-format", _CORNER_FORMAT, "info:"]),
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=False)
    if answer.returncode != 0:
        return None
    lines = answer.stdout.decode("utf-8", "replace").strip().split("\n")
    if len(lines) != 1 + len(_CORNERS):
        return None
    words = lines[0].split()
    try:
        width, height = int(words[0]), int(words[1])
    except (IndexError, ValueError):
        return None
    box = _parse_geometry(words[2]) if len(words) > 2 else None
    corners = []
    for line in lines[1:]:
        colour, _, lightness = line.rpartition(" ")
        try:
            value = float(lightness)
        except ValueError:
            return None
        if value != value:      # nan
            return None
        corners.append((colour, value))
    return width, height, box, corners


def _parse_geometry(text: str) -> Box | None:
    size, _, offsets = text.strip().partition("+")
    try:
        width, height = (int(part) for part in size.split("x"))
        left, top = (int(part) for part in offsets.split("+"))
    except ValueError:
        return None
    if not width or not height:
        return None
    return left, top, left + width, top + height


def _quartiles(values: list[float]) -> tuple[float, float, float]:
    if len(values) < 4:
        middle = statistics.median(values)
        return middle, middle, middle
    q1, q2, q3 = statistics.quantiles(values, n=4)
    return q1, q2, q3


def survey(pages: list[Page]) -> dict[bool, Majority]:
    """The majority of each orientation (landscape True or False) that has
    at least :data:`MIN_GROUP` pages."""
    found: dict[bool, Majority] = {}
    for landscape in (False, True):
        group = [page for page in pages if page.landscape == landscape]
        if len(group) < MIN_GROUP:
            continue
        widths = [page.share(page.output)[0] for page in group]
        heights = [page.share(page.output)[1] for page in group]
        w1, w2, w3 = _quartiles(widths)
        h1, h2, h3 = _quartiles(heights)
        found[landscape] = Majority(
            w2, h2, max(MIN_TOLERANCE, (w3 - w1) / 2),
            max(MIN_TOLERANCE, (h3 - h1) / 2), len(group))
    return found


def outliers(pages: list[Page], majorities: dict[bool, Majority]
             ) -> list[tuple[Page, Majority, str]]:
    """The pages whose output box stands out from their orientation's
    majority, each with that majority and what stands out, in order. A page
    with no paper (:attr:`Page.paper`) is never one: its margin is part of
    the picture."""
    found = []
    for page in pages:
        majority = majorities.get(page.landscape)
        if majority is None or not page.paper:
            continue
        width, height = page.share(page.output)
        off = []
        if abs(width - majority.width) > majority.tolerance_w:
            off.append("%s (%.0f%% of the page's width against %.0f%%)"
                       % ("wider" if width > majority.width else "narrower",
                          100 * width, 100 * majority.width))
        if abs(height - majority.height) > majority.tolerance_h:
            off.append("%s (%.0f%% of its height against %.0f%%)"
                       % ("taller" if height > majority.height else "shorter",
                          100 * height, 100 * majority.height))
        if off:
            found.append((page, majority, " and ".join(off)))
    return found


def parse_pgm(blob: bytes) -> tuple[int, int, bytes] | None:
    """A binary 8-bit PGM's width, height and pixels, or None."""
    if not blob.startswith(b"P5"):
        return None
    fields: list[bytes] = []
    at = 2
    while len(fields) < 3:
        while at < len(blob) and blob[at:at + 1].isspace():
            at += 1
        if blob[at:at + 1] == b"#":
            while at < len(blob) and blob[at:at + 1] != b"\n":
                at += 1
            continue
        start = at
        while at < len(blob) and not blob[at:at + 1].isspace():
            at += 1
        if start == at:
            return None
        fields.append(blob[start:at])
    try:
        width, height, top = (int(value) for value in fields)
    except ValueError:
        return None
    data = blob[at + 1:at + 1 + width * height]
    if top > 255 or len(data) != width * height:
        return None
    return width, height, data


def ink_mask(path: str, paper: str, fuzz: str, width: int, height: int
             ) -> Mask | None:
    """The page's ink against <paper> at <fuzz>, at 1/:data:`MASK_SCALE`
    size, specks taken out (see the module). None when it cannot be read."""
    answer = subprocess.run(
        imagemagick.convert_argv(
            [imagecodecs.coder_prefixed(path) + "[0]", "-alpha", "off",
             "-colorspace", "sRGB", "-fuzz", fuzz, "-transparent", paper,
             "-alpha", "extract", "-scale", "%g%%" % (100 / MASK_SCALE),
             "-threshold", "0", "-morphology", "Dilate", "Square:1",
             "-define", "connected-components:area-threshold=%d" % SPECK_CELLS,
             "-define", "connected-components:mean-color=true",
             "-connected-components", "8", "-depth", "8", "pgm:-"]),
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=False)
    if answer.returncode != 0:
        return None
    parsed = parse_pgm(answer.stdout)
    if parsed is None:
        return None
    return Mask(parsed[0], parsed[1], parsed[2], width, height)


def speck_free(path: str, paper: str, fuzz: str, width: int, height: int,
               box: Box) -> Box | None:
    """<box>, the plain trim's box of the page at <path>, with the specks
    left out: brought in to the ink :func:`ink_mask` keeps - to within a cell
    of the content on the sides a speck held out, the exact box on the
    others. None when only specks were left - the page is blank.
    <box> itself when the mask cannot be made.

    The CPU's counterpart to av1gpu's ``--trim-specks``: a speck is told by a
    different rule there, a dense neighbourhood rather than a connected group,
    and on 4,009 scanned pages the two agreed to within 16 pixels on 98 %."""
    mask = ink_mask(path, paper, fuzz, width, height)
    if mask is None:
        return box
    cells = mask.bounds()
    if cells is None:
        return None
    # The mask's ink was dilated by one cell: its bounds are a cell out from
    # the ink's on every side.
    content = mask.to_page((cells[0] + 1, cells[1] + 1, cells[2] - 1,
                            cells[3] - 1))
    kept = (max(box[0], content[0]), max(box[1], content[1]),
            min(box[2], content[2]), min(box[3], content[3]))
    if kept[0] >= kept[2] or kept[1] >= kept[3]:
        return None
    return kept


def _clamp(box: Box, page: Page) -> Box:
    return (max(0, box[0]), max(0, box[1]),
            min(page.width, box[2]), min(page.height, box[3]))


def _framed(page: Page, content: Box, majority: Majority) -> Box | None:
    """The book's usual frame centred on <content> and kept on the page, when
    <content> is less than :data:`FRAME_SHARE` of it in at least one
    direction - widened in the other to the content where that runs past
    it; otherwise None."""
    frame_w = round(majority.width * page.width)
    frame_h = round(majority.height * page.height)
    content_w = content[2] - content[0] + 2 * page.border
    content_h = content[3] - content[1] + 2 * page.border
    if content_w >= FRAME_SHARE * frame_w and content_h >= FRAME_SHARE * frame_h:
        return None
    # Smaller in one direction is enough: the other keeps the content's own
    # extent where that runs past the frame.
    frame_w = min(page.width, max(frame_w, content_w))
    frame_h = min(page.height, max(frame_h, content_h))
    left = (content[0] + content[2] - frame_w) // 2
    top = (content[1] + content[3] - frame_h) // 2
    left = min(max(0, left), page.width - frame_w)
    top = min(max(0, top), page.height - frame_h)
    return left, top, left + frame_w, top + frame_h


def _strip(mask: Mask, cells: tuple[int, int, int, int], side: str,
           page: Page) -> Strip | None:
    """The band of ink at <side> of <cells> that plain paper sets apart from
    the rest, if there is one shallow enough (see :data:`STRIP_DEPTH`)."""
    left, top, right, bottom = cells
    across = side in ("left", "right")
    if across:
        lines = range(left, right) if side == "left" else range(right - 1, left - 1, -1)
        ink = lambda at: mask.column(at, top, bottom)  # noqa: E731
        limit = STRIP_DEPTH * mask.width
    else:
        lines = range(top, bottom) if side == "top" else range(bottom - 1, top - 1, -1)
        ink = lambda at: mask.row(at, left, right)  # noqa: E731
        limit = STRIP_DEPTH * mask.height
    order = list(lines)
    at = 0
    while at < len(order) and ink(order[at]):
        at += 1
    band = at
    while at < len(order) and not ink(order[at]):
        at += 1
    if band == 0 or at - band < STRIP_GAP_CELLS or at >= len(order) or band > limit:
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
    margin = page.border if side in ("left", "top") else -page.border
    return Strip(side, region, edge - margin)


def plan(page: Page, majority: Majority, mask: Mask) -> Plan | None:
    """The crop that brings <page> in line with <majority>, from its
    speck-free <mask>: see the module. None when the mask holds no ink."""
    cells = mask.bounds()
    if cells is None:
        return None
    content = mask.to_page(cells)
    if page.trim is not None:
        content = (max(content[0], page.trim[0]), max(content[1], page.trim[1]),
                   min(content[2], page.trim[2]), min(content[3], page.trim[3]))
        if content[0] >= content[2] or content[1] >= content[3]:
            return None
    framed = _framed(page, content, majority)
    if framed is not None:
        return Plan(page, content, framed, framed=True)
    margin = page.border
    box = _clamp((content[0] - margin, content[1] - margin,
                  content[2] + margin, content[3] + margin), page)
    result = Plan(page, content, box)
    width, height = page.share(box)
    sides = []
    if width - majority.width > majority.tolerance_w:
        sides += ["left", "right"]
    if height - majority.height > majority.tolerance_h:
        sides += ["top", "bottom"]
    content_cells = mask.to_cells(content)
    for side in sides:
        strip = _strip(mask, content_cells, side, page)
        if strip is not None:
            result.strips.append(strip)
    return result


def cut(box: Box, strip: Strip) -> Box:
    """<box> with <strip>'s side moved in to its edge (never outwards)."""
    left, top, right, bottom = box
    if strip.side == "left":
        left = max(left, strip.edge)
    elif strip.side == "top":
        top = max(top, strip.edge)
    elif strip.side == "right":
        right = min(right, strip.edge)
    else:
        bottom = min(bottom, strip.edge)
    return left, top, right, bottom


def restored(box: Box, original: Box, sides) -> Box:
    """<box> with each of <sides> put back at least as far out as it is in
    <original>: what the review's "content was lost there" undoes."""
    left, top, right, bottom = box
    if "left" in sides:
        left = min(left, original[0])
    if "top" in sides:
        top = min(top, original[1])
    if "right" in sides:
        right = max(right, original[2])
    if "bottom" in sides:
        bottom = max(bottom, original[3])
    return left, top, right, bottom
