"""Poppler listing parsers shared by the PDF inspectors.

``pdfinfo -f ... -l ...`` reports each page's dimensions in points, and
``pdfimages -list`` reports each embedded image's pixel dimensions and drawn
resolution. Both :mod:`medialib.lib.paperpdf` and :mod:`medialib.lib.comicpdf`
read those listings to tell full-page scans from text or layouts.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import NamedTuple

__all__ = [
    "ImageRow",
    "dpi_at_height",
    "image_coverage_by_page",
    "parse_page_sizes",
    "parse_pdfimages_list",
]

_PAGE_SIZE = re.compile(r"^Page\s+(\d+)\s+size:\s+([\d.]+)\s+x\s+([\d.]+)", re.M)


class ImageRow(NamedTuple):
    """One image entry from ``pdfimages -list``."""

    page: int
    kind: str
    width: int
    height: int
    x_ppi: float
    y_ppi: float

    @property
    def drawn_area_pts(self) -> float:
        """The area this image is drawn over on its page, in square points,
        or 0.0 where its resolution is unknown."""
        if self.x_ppi <= 0 or self.y_ppi <= 0:
            return 0.0
        return (self.width / self.x_ppi * 72) * (self.height / self.y_ppi * 72)


def dpi_at_height(pixels: float, points: float) -> float:
    """The resolution at which a page ``points`` high is ``pixels`` high."""
    return pixels * 72 / points


def parse_page_sizes(pdfinfo_out: str) -> dict[int, tuple[float, float]]:
    """``{page: (width_pts, height_pts)}`` from ``pdfinfo -f ... -l ...``."""
    sizes: dict[int, tuple[float, float]] = {}
    for number, wide, high in _PAGE_SIZE.findall(pdfinfo_out):
        try:
            sizes[int(number)] = (float(wide), float(high))
        except ValueError:
            continue
    return sizes


def parse_pdfimages_list(out: str) -> list[ImageRow]:
    """The image rows of ``pdfimages -list``, skipping headers and ``smask``
    rows (the alpha channel of the image above it).

    Poppler older than 0.25 omits ``x-ppi`` and ``y-ppi`` (12 columns instead
    of 14+); those rows are returned with ``0.0`` for both resolutions.
    """
    rows: list[ImageRow] = []
    for line in out.splitlines():
        cells = line.split()
        # page num type width height color comp bpc enc interp object ID [x-ppi y-ppi ...]
        if (len(cells) < 12 or not cells[0].isdigit()
                or not cells[1].isdigit() or cells[2] == "smask"):
            continue
        try:
            page = int(cells[0])
            width = int(cells[3])
            height = int(cells[4])
        except ValueError:
            continue
        x_ppi = y_ppi = 0.0
        if len(cells) >= 14:
            try:
                x_ppi = float(cells[12])
                y_ppi = float(cells[13])
            except ValueError:
                x_ppi = y_ppi = 0.0
        rows.append(ImageRow(page, cells[2], width, height, x_ppi, y_ppi))
    return rows


def image_coverage_by_page(rows: Iterable[ImageRow]) -> dict[int, float]:
    """Sum of :attr:`ImageRow.drawn_area_pts` per page."""
    coverage: dict[int, float] = {}
    for row in rows:
        area = row.drawn_area_pts
        if area > 0:
            coverage[row.page] = coverage.get(row.page, 0.0) + area
    return coverage
