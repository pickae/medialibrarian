"""The reading order of a comic's pages, from their names.

Natural order, as comic readers show an archive: digit runs compare as numbers,
letters without regard to case, and a space or punctuation sorts before any
letter. Version sort (``versionsort``) differs on the last two, and on comics
that misplaces pages: a cover "Title 001.jpg" lands after "TitleScan-0001.jpg",
and a scanner's "XXX_tag.jpg" before "page 01.jpg".

A page named as the front cover ("cover.jpg") is the exception: it comes first
in its folder, where its name alone would put it after every numbered page.
"""

import os
import re

__all__ = ["archive_key", "is_cover_name", "page_key"]

# ASCII digits only: ``\d`` would also take digits that are not plain numbers.
_DIGIT_RUN = re.compile(r"([0-9]+)")

# The whole name, so that "back cover" and "cover gallery" stay where they are.
_COVER_NAME = re.compile(r"(front[ _-]*)?cover|cover[ _-]*front",
                         re.IGNORECASE)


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


def is_cover_name(path: str) -> bool:
    """Whether a page's name says it is the book's front cover."""
    stem = os.path.splitext(path.rpartition("/")[2])[0]
    return _COVER_NAME.fullmatch(stem) is not None


def archive_key(path: str) -> tuple:
    """The sort key a comic reader gives a page, a name or a "/"-separated
    path: folder by folder, then the name without its extension, so "p1.jpg"
    precedes "p1a.jpg". The path itself settles a tie."""
    stem = os.path.splitext(path)[0]
    return tuple(_natural(part) for part in stem.split("/")), path


def page_key(path: str) -> tuple:
    """The sort key of one page in reading order: :func:`archive_key`, with a
    named front cover ahead of everything else in its folder."""
    parts, _path = archive_key(path)
    # An empty stretch of text sorts before any name.
    if is_cover_name(path):
        parts = (*parts[:-1], (), parts[-1])
    return parts, path
