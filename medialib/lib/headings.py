"""What a numbered heading looks like, and the level of its kind.

A book numbers its headings in a few ways and keeps to them: "Part II",
"Chapter 4", "4 Mud", "4.2 The Estuary". :func:`numbered` tells them apart in
print, and :func:`agreed` gives all headings of one kind one level, whatever
each was taken for where it was read.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Hashable, Iterable
from typing import NamedTuple, TypeVar

__all__ = ["CHAPTER", "KEYWORD", "KEYWORDS", "NUMBER", "PART", "SECTION",
           "Numbered", "agreed", "numbered", "style"]

# What a heading calls itself, in the languages books are read in.
KEYWORDS = {
    "part": "part|partie|teil|deel|parte", "chapter":
    "chapter|chapitre|kapitel|hoofdstuk|cap[ií]tulo|capitolo|rozdział|kapitola",
    "section": "section|abschnitt|sectie|sección|sezione|§"}
PART, CHAPTER, SECTION = range(3)
KEYWORD = re.compile(r"^(?:(%s)|(%s)|(%s))\s*(?=[\dIVXLCA-Z])" % tuple(
    KEYWORDS.values()), re.I)
NUMBER = re.compile(r"^((?:\d+|[IVXLC]+|[A-Z])(?:\.\d+)*)"
                    r"((?:\s*[.):]|\s*[.]?\s*[-–—]+)?)(?:\s|~|\\[ ,;:]|\\q?quad)*")
# A bare number at the start of a printed line, before a title that begins with
# a capital: a letter or a Roman one stands alone only before more of it.
_BARE = re.compile(r"((?:\d{1,2}|[A-Z](?=\.\d)|[IVX]{1,5})(?:\.\d{1,2}){0,3})\.?\s+"
                   r"(?=[^\W\d_a-z])")

_Kind = TypeVar("_Kind", bound=Hashable)


class Numbered(NamedTuple):
    """The number of a heading: what it calls itself (:data:`PART`,
    :data:`CHAPTER`, :data:`SECTION`), if it does, the parts of its number, and
    the title that is left."""

    named: int | None
    parts: tuple[str, ...]
    title: str

    @property
    def kind(self) -> tuple[int | None, int, str]:
        return self.named, len(self.parts), style(self.parts[-1])


def style(part: str) -> str:
    """How a number is written: in digits, Roman or as a letter. C, D and the
    like are letters, I, V and X Roman, where they stand alone."""
    if part.isdigit():
        return "arabic"
    if len(part) > 1 or part in "IVX":
        return "Roman"
    return "Alph"


def numbered(line: str) -> Numbered | None:
    """The number a printed line begins with as a heading does, or None: what
    follows it is a title, with a capital, or nothing after "Chapter 4"."""
    if named := KEYWORD.match(line):
        number = NUMBER.match(line[named.end():])
        left = line[named.end() + number.end():].strip() if number else ""
        if number and not (left and left[0].islower()) and (
                len(number[1]) < 5 or "." in number[1]) and (
                not left or number[0] != number[1]):
            return Numbered(next(at for at, group in enumerate(named.groups())
                                 if group), tuple(number[1].split(".")), left)
        return None
    bare = _BARE.match(line)
    return Numbered(None, tuple(bare[1].split(".")), line[bare.end():]) \
        if bare else None


def agreed(told: Iterable[tuple[_Kind, int]]) -> dict[_Kind, int]:
    """The level most headings of each kind were given, the higher of two given
    as often: ``told`` is the kind and the level of each."""
    votes: dict[_Kind, Counter[int]] = {}
    for kind, level in told:
        votes.setdefault(kind, Counter())[level] += 1
    return {kind: min((-count, level) for level, count in counted.items())[1]
            for kind, counted in votes.items()}
