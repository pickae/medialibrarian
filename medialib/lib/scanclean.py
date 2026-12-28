"""The specks of a scanned page covered with the colour of its paper.

:func:`specks` finds the dirt on a page's picture
(:mod:`medialib.lib.pagedirt`) and has tesseract guard the words. The page is
read as it is and once more cleaned:

- what lies on a word that is read worse without it stays;
- so does all of it where the page as a whole is read worse. Tesseract can see
  other columns and lines after a change of a few pixels.

This only guards words that tesseract can read; formulas, stamps and writing are
left to the rules.

:func:`cover` draws a small patch over each on the page. The scan's picture is
not touched, so it keeps every pixel and is not coded again.
"""

from __future__ import annotations

import statistics
from collections import defaultdict
from collections.abc import Iterable, Sequence
from typing import NamedTuple

from medialib.lib import pagedirt, pdfobjects, pdfocr
from medialib.lib.pagedirt import Mark

__all__ = ["Colours", "cover", "specks", "worse"]

# How sure tesseract has to be of a word for it to be guarded, and by how much
# less sure it may be of it on the cleaned page, in percent.
_SURE = 75
_LESS_SURE = 15
# The share of the words it was sure of that has to be left on a cleaned page.
_KEPT = 0.99
# How far around a speck its patch goes, in pixels: a scan in greys has a blur
# around it.
_AROUND = 1
# How many cells around a speck's the paper's colour is taken from.
_CELLS = 2
# How far apart red, green and blue may be, of 255, to pass for a grey, so that
# a PDF without colour gets none.
_GREY = 4


class Colours(NamedTuple):
    """A page in few pixels: red, green and blue of each."""

    width: int
    height: int
    pixels: bytes

    def around(self, x: float, y: float) -> tuple[float, ...]:
        """The usual colour around a place, given as shares of the page: red,
        green and blue or one grey, from 0 to 1."""
        column = min(self.width - 1, int(x * self.width))
        row = min(self.height - 1, int(y * self.height))
        near = [self.pixels[3 * (down * self.width + across):][:3]
                for down in range(max(0, row - _CELLS),
                                  min(self.height, row + _CELLS + 1))
                for across in range(max(0, column - _CELLS),
                                    min(self.width, column + _CELLS + 1))]
        usual = [int(statistics.median_high(shades))
                 for shades in zip(*near, strict=True)]
        if max(usual) - min(usual) <= _GREY:
            usual = usual[1:2]
        return tuple(round(shade / 255, 3) for shade in usual)


def specks(path: str, languages: str) -> list[Mark]:
    """The dirt to cover on the upright page in ``path``, a PGM file drawn at
    :data:`pdfocr.DPI`, which is lost. ``languages`` are tesseract's names for
    those the text may be in."""
    picture = pdfocr.read_picture(path)
    dirt = pagedirt.on_page(path, picture.width, picture.height, pdfocr.DPI)
    if not dirt:
        return []
    try:
        before = pdfocr.words_on(path, languages)
        _paint(path, picture, dirt)
        after = pdfocr.words_on(path, languages)
    except ValueError:
        return []
    if len(_sure(after)) < _KEPT * len(_sure(before)):
        return []
    back = {mark for word in worse(before, after) for mark in _on(word, dirt)}
    return [mark for mark in dirt if mark not in back]


def worse(before: Iterable[pdfocr.Found],
          after: Sequence[pdfocr.Found]) -> list[pdfocr.Found]:
    """The words tesseract was sure of ``before`` and reads worse ``after``:
    with fewer letters and figures, much less sure, or not at all."""
    def there(word: pdfocr.Found) -> list[pdfocr.Found]:
        return [other for other in after if min(other.box.right, word.box.right)
                - max(other.box.left, word.box.left) > min(
                    other.box.width, word.box.width) / 2
                and min(other.box.bottom, word.box.bottom)
                - max(other.box.top, word.box.top) > min(
                    other.box.height, word.box.height) / 2]
    spoiled = []
    for word in _sure(before):
        now = there(word)
        if _letters("".join(other.text for other in now)) < _letters(word.text) \
                or max(other.confidence for other in now) \
                < word.confidence - _LESS_SURE:
            spoiled.append(word)
    return spoiled


def _letters(text: str) -> int:
    """How many letters and figures it has."""
    return sum(map(str.isalnum, text))


def _sure(words: Iterable[pdfocr.Found]) -> list[pdfocr.Found]:
    return [word for word in words
            if word.confidence >= _SURE and _letters(word.text)]


def _on(word: pdfocr.Found, dirt: Iterable[Mark]) -> list[Mark]:
    box = word.box
    return [mark for mark in dirt if mark.left < box.right
            and mark.right > box.left and mark.top < box.bottom
            and mark.bottom > box.top]


def _paint(path: str, picture: pdfocr.Greys, dirt: Iterable[Mark]) -> None:
    pixels = bytearray(picture.pixels)
    paper = bytes([max(pagedirt.paper(path), 1)])
    for mark in dirt:
        left = max(0, mark.left - _AROUND)
        wide = min(picture.width, mark.right + _AROUND) - left
        for row in range(max(0, mark.top - _AROUND),
                         min(picture.height, mark.bottom + _AROUND)):
            at = row * picture.width + left
            pixels[at:at + wide] = paper * wide
    with open(path, "wb") as handle:
        handle.write(b"P5\n%d %d\n255\n" % picture[:2] + pixels)


def cover(document: pdfobjects.Document, number: int, dirt: Iterable[Mark],
          turned: int, colours: Colours) -> None:
    """Draw a patch over each of the marks on the page ``number``, from 1, which
    were found on it once it was turned ``turned`` degrees further clockwise.
    ``colours`` are those of the page before that."""
    page = document.pages[number - 1]
    left, bottom, right, top = page.crop
    wide, high = right - left, top - bottom
    if page.turned % 180:
        wide, high = high, wide
    looked_at = page._replace(turned=(page.turned + turned) % 360)
    across, up = (high, wide) if turned % 180 else (wide, high)
    scale = 72 / pdfocr.DPI
    patches: defaultdict[tuple[float, ...], list[bytes]] = defaultdict(list)
    for mark in dirt:
        x0, x1 = (scale * at for at in (mark.left - _AROUND, mark.right + _AROUND))
        y0, y1 = (up - scale * at
                  for at in (mark.bottom + _AROUND, mark.top - _AROUND))
        place = (x0 + x1) / 2 / across, 1 - (y0 + y1) / 2 / up
        a, b, c, d = looked_at.placed(x0, y0, x1, y1)
        patches[colours.around(*_unturned(*place, turned))].append(
            b"%.2f %.2f %.2f %.2f re" % (a, b, c - a, d - b))
    drawn = [b"%s %s %s f" % (
        b" ".join(b"%.3f" % shade for shade in colour),
        b"rg" if len(colour) == 3 else b"g", b" ".join(boxes))
        for colour, boxes in sorted(patches.items())]
    if drawn:
        document.enclose(page, b"q\n", b"\nQ\nq %s Q\n" % b"\n".join(drawn))


def _unturned(x: float, y: float, turned: int) -> tuple[float, float]:
    """Where a place on a page that was turned clockwise lay before, both as
    shares of its width and height from the top left."""
    return {90: (y, 1 - x), 180: (1 - x, 1 - y), 270: (1 - y, x)}.get(
        turned % 360, (x, y))
