"""Where a page has ink: the colour of its paper, and the box and the mask of
what is on it, without the specks.

ImageMagick's ``-trim`` stops at the first pixel that differs from the margin
by more than the fuzz, so a single dust speck in the margin holds that side of
the box out at the speck. :func:`ink_mask` therefore measures the ink on a
quarter-size copy and leaves out every connected area smaller than a limit the
caller sets. The mask is dilated by one cell before the areas are counted,
which joins the strokes of a page number, a signature or a line of small
print, so that they are kept where dust is dropped.
:func:`box_without_specks` brings a trim's box in to that ink.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass

from medialib.lib import imagecodecs, imagemagick

__all__ = ["MASK_SCALE", "Box", "Mask", "box_without_specks",
           "has_coloured_area", "ink_mask", "measure", "parse_pgm"]

# A box is (left, top, right, bottom) in pixels, right and bottom exclusive.
Box = tuple[int, int, int, int]

# The mask is measured at 1/MASK_SCALE of the page's size. Each of its cells
# is a MASK_SCALE x MASK_SCALE block of the page holding any ink at all.
MASK_SCALE = 4

# The four corners, and the format that prints the colour and lightness of each.
_CORNERS = ("0,0", "w-1,0", "0,h-1", "w-1,h-1")
_CORNER_FORMAT = "".join(
    "%%[pixel:p{%s}] %%[fx:100*p{%s}.lightness]\n" % (at, at)
    for at in _CORNERS)


@dataclass(frozen=True)
class Mask:
    """The ink of a page as cells, each a block of its pixels: ``data`` holds
    one byte per cell, row by row, non-zero where there is ink."""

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


def ink_mask(path: str, paper: str, fuzz: str, width: int, height: int,
             least: int) -> Mask | None:
    """The ink of the <width> x <height> page at <path>: what differs from the
    colour <paper> by more than <fuzz>, at 1/:data:`MASK_SCALE` size and
    dilated by one cell. A connected area of fewer than <least> cells, counted
    after the dilation, is left out as a speck: one cell of ink is 9 there, a
    2x2 block 16. None when the page cannot be read."""
    answer = subprocess.run(
        imagemagick.convert_argv(
            [imagecodecs.coder_prefixed(path) + "[0]", "-alpha", "off",
             "-colorspace", "sRGB", "-fuzz", fuzz, "-transparent", paper,
             "-alpha", "extract", "-scale", "%g%%" % (100 / MASK_SCALE),
             "-threshold", "0", "-morphology", "Dilate", "Square:1",
             "-define", "connected-components:area-threshold=%d" % least,
             "-define", "connected-components:mean-color=true",
             "-connected-components", "8", "-depth", "8", "pgm:-"]),
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=False)
    if answer.returncode != 0:
        return None
    parsed = parse_pgm(answer.stdout)
    if parsed is None:
        return None
    return Mask(parsed[0], parsed[1], parsed[2], width, height)


def has_coloured_area(path: str, chroma: int, least: int,
                      size: tuple[int, int] | None = None) -> bool | None:
    """Whether the page at <path> has a connected area of at least <least>
    cells whose chroma, max(R, G, B) - min(R, G, B), is above <chroma> of 255.
    A cell has its pixels' mean colour, in which scanner noise and the fringes
    of black print mostly cancel out. With the page's <size>, as stored, a
    JPEG is decoded at a quarter of it, which takes a fraction of the time.
    None when the page cannot be read."""
    hint: list[str] = []
    scale = "%g%%" % (100 / MASK_SCALE)
    if size is not None:
        # Rounded down, or libjpeg takes the next larger size it can decode to.
        cells = "x".join(str(max(1, side // MASK_SCALE)) for side in size)
        hint, scale = ["-define", "jpeg:size=" + cells], cells + "!"
    answer = subprocess.run(
        imagemagick.convert_argv(
            [*hint, imagecodecs.coder_prefixed(path) + "[0]", "-alpha", "off",
             "-colorspace", "sRGB", "-scale", scale,
             "-colorspace", "HCL", "-channel", "G", "-separate", "+channel",
             "-threshold", "%.4f%%" % (100.0 * chroma / 255.0),
             "-define", "connected-components:area-threshold=%d" % least,
             "-define", "connected-components:mean-color=true",
             "-connected-components", "8", "-format", "%[fx:maxima]",
             "info:"]),
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=False)
    if answer.returncode != 0:
        return None
    try:
        return float(answer.stdout) > 0.5
    except ValueError:
        return None


def box_without_specks(path: str, paper: str, fuzz: str, width: int,
                       height: int, box: Box, least: int) -> Box | None:
    """<box>, the plain trim's box of the page at <path>, with the specks
    left out: brought in to the ink :func:`ink_mask` keeps at <least> - to
    within a cell of the content on the sides a speck held out, the exact box
    on the others. None when only specks were left - the page is blank.
    <box> itself when the mask cannot be made."""
    mask = ink_mask(path, paper, fuzz, width, height, least)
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
