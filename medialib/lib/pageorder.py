"""The reading order of a comic's pages, from their names.

Natural order, as comic readers show an archive: digit runs compare as numbers,
letters without regard to case, and a space or punctuation sorts before any
letter. Version sort (``versionsort``) differs on the last two, and on comics
that misplaces pages: a cover "Title 001.jpg" lands after "TitleScan-0001.jpg",
and a scanner's "XXX_tag.jpg" before "page 01.jpg".
"""

import os
import re

__all__ = ["page_key"]

# ASCII digits only: ``\d`` would also take digits that are not plain numbers.
_DIGIT_RUN = re.compile(r"([0-9]+)")


def _natural(text: str) -> tuple:
    """``text`` as alternating stretches of text and number. A number is its
    length and digits with the leading zeros gone, which orders by value at
    any length."""
    parts: list = []
    for index, part in enumerate(_DIGIT_RUN.split(text)):
        if index % 2:
            digits = part.lstrip("0")
            parts.append((len(digits), digits))
        else:
            parts.append(part.casefold())
    return tuple(parts)


def page_key(path: str) -> tuple:
    """The sort key of one page, a name or a "/"-separated path: folder by
    folder, then the name without its extension, so "p1.jpg" precedes
    "p1a.jpg". The path itself settles a tie."""
    stem = os.path.splitext(path)[0]
    return tuple(_natural(part) for part in stem.split("/")), path
