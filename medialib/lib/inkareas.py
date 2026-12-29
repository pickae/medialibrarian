"""The areas of ink on a page that hang together, and the mask of a page
without the ones that are the dark border of its scan.
"""

from __future__ import annotations

from dataclasses import replace
from typing import NamedTuple

from medialib.lib.pageink import Box, Mask

__all__ = ["Area", "parts", "without_dark_edges"]


class Area(NamedTuple):
    """Ink that hangs together: the ``box`` of cells around it, and the share
    of that box it fills."""

    box: Box
    filled: float


def parts(mask: Mask, within: Box) -> list[Area]:
    """The connected areas of ink in the cells ``within``."""
    left, top, right, bottom = within
    ink = {(x, y) for y in range(top, bottom)
           for x in range(left, right) if mask.data[y * mask.width + x]}
    found = []
    while ink:
        area = _connected([ink.pop()], ink)
        columns = [x for x, _y in area]
        rows = [y for _x, y in area]
        box = min(columns), min(rows), max(columns) + 1, max(rows) + 1
        found.append(Area(box, len(area) / (
            (box[2] - box[0]) * (box[3] - box[1]))))
    return found


def _connected(start: list[tuple[int, int]],
               ink: set[tuple[int, int]]) -> list[tuple[int, int]]:
    """``start`` and the cells of ``ink`` connected to it, which leave it."""
    area = list(start)
    for x, y in area:
        for near in ((x + dx, y + dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1)):
            if near in ink:
                ink.remove(near)
                area.append(near)
    return area


def without_dark_edges(mask: Mask, deepest: float) -> Mask:
    """``mask`` without the ink that reaches in from an edge of the page, down
    to ``deepest``, a share of that side: the dark border of a scan. A page
    whose picture runs to its edge is not for this."""
    wide, high = mask.width, mask.height
    across, down = int(deepest * wide), int(deepest * high)
    data = bytearray(mask.data)
    for (x0, y0, x1, y1), rim in (
            ((0, 0, across, high), lambda x, _y: x == 0),
            ((wide - across, 0, wide, high), lambda x, _y: x == wide - 1),
            ((0, 0, wide, down), lambda _x, y: y == 0),
            ((0, high - down, wide, high), lambda _x, y: y == high - 1)):
        ink = {(x, y) for y in range(y0, y1)
               for x in range(x0, x1) if mask.data[y * wide + x]}
        start = [cell for cell in ink if rim(*cell)]
        ink.difference_update(start)
        for x, y in _connected(start, ink):
            data[y * wide + x] = 0
    return replace(mask, data=bytes(data))
