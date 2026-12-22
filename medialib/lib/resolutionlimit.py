"""What ``-m`` limits images and scans to: a height, a width or a resolution.

``2960h`` is a height in pixels, as is a bare ``2960``; ``2000w`` is a width,
``300dpi`` a resolution, and ``none`` no limit. Each only ever scales down.
:func:`asked` takes the option where it was given and else the command's
setting, whichever of these either names.

A resolution needs the size of the sheet an image shows. A PDF's page has one;
an image file may name its own resolution (:func:`believed_dpi`), and where it
does not, its longer side is taken for an A4 sheet's.
"""

from __future__ import annotations

import re
from typing import NamedTuple

from medialib.lib import runlog, settings

__all__ = ["A4", "NONE", "PATTERN", "WANTED", "Limit", "asked", "believed_dpi",
           "parse"]

PATTERN = re.compile(r"none|([1-9][0-9]*)(h|w|dpi)?", re.IGNORECASE)
WANTED = "a height (2960h), a width (2000w), a resolution (300dpi) or none"

# The longer side of a sheet, in inches: what is believed, and what is taken
# where the image says nothing that is.
_SHEETS = (3.0, 50.0)
A4 = 11.69
# What programs write for want of a better: a screen's.
_SCREENS = (72, 96)
_PER_INCH = {"PixelsPerInch": 1.0, "PixelsPerCentimeter": 2.54}
# How far over a resolution an image may be and still count as having it: a
# 300 dpi scan measures 300.2 against its page, and coding it again for that
# would cost quality and gain nothing.
_NEAR = 1.02


class Limit(NamedTuple):
    """A height or a width in pixels or a resolution, the others 0; all 0 for
    none."""

    height: int = 0
    width: int = 0
    dpi: int = 0

    def __bool__(self) -> bool:
        return any(self)

    def __str__(self) -> str:
        return next(("%d%s" % (value, unit) for value, unit in
                     zip(self, ("h", "w", "dpi"), strict=True) if value), "none")

    def dpi_on(self, wide: float, high: float) -> float:
        """The finest resolution a page of ``wide`` by ``high`` points may
        have under a limit that is not none."""
        if self.dpi:
            return float(self.dpi)
        return self.width * 72 / wide if self.width else self.height * 72 / high

    def share(self, dpi: float, wide: float, high: float) -> float:
        """How much of its size a picture of ``dpi`` keeps on such a page, 1
        where it is within the limit."""
        if not self:
            return 1.0
        cap = self.dpi_on(wide, high)
        return 1.0 if dpi <= cap * (_NEAR if self.dpi else 1) else cap / dpi


NONE = Limit()


def parse(value: str) -> Limit:
    """The limit ``value`` names; none too for what is no limit."""
    named = PATTERN.fullmatch(value)
    if named is None or not named[1]:
        return NONE
    number, unit = int(named[1]), (named[2] or "h").lower()
    return Limit(**{{"h": "height", "w": "width", "dpi": "dpi"}[unit]: number})


def asked(option: str, setting: str) -> Limit:
    """The limit the option names, else the ``setting``. A setting that names
    none is said, and the shipped one stands in for it."""
    value = option or settings.value(setting)
    if value and not PATTERN.fullmatch(value):
        shipped = settings.shipped().get(setting, "")
        runlog.warn("the %s setting has to be %s, and is %r - %s is used instead"
                    % (setting, WANTED, value, shipped or "no limit"))
        value = shipped
    return parse(value)


def believed_dpi(width: int, height: int, across: str, down: str,
                 unit: str) -> float:
    """The resolution an image is believed to have, from its size and what
    ImageMagick tells of its resolution (``%x``, ``%y`` and ``%U``)."""
    longer = max(width, height)
    try:
        dpi = max(float(re.sub(r"[^\d.]", "", side) or 0)
                  for side in (across, down))
    except ValueError:
        dpi = 0.0
    dpi *= _PER_INCH.get(unit, 0.0)
    if not dpi or round(dpi) in _SCREENS \
            or not _SHEETS[0] <= longer / dpi <= _SHEETS[1]:
        return longer / A4
    return dpi
