"""The last look at the headings of a document, all of them at once.

A document's headings are found a page, or a few dozen lines, at a time, and
what is a chapter in one request can be a section in the next. Those with a
number settle each other (:mod:`medialib.lib.headings`), and those the printed
contents list have their level from there. What is left are headings such as
"Epilogue", or all the chapters of a book that does not number them:
:func:`settled` places those that the ones around them give away, and
:func:`levels` has a model say where the rest belong.

It changes levels and nothing else, whatever the answer says, and asks nothing
where no heading is in doubt.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from typing import NamedTuple

from medialib.lib import headings

__all__ = ["INSTRUCTED", "Shown", "levels", "request", "settled", "steered"]

# The headings that go into one request, and how much of each.
_MOST = 120
_CHARACTERS = 90

_PROMPT = (
    "These are the headings of one document, in order, each with its level, 1 "
    "for the highest: number|page|level|heading. They were read a part at a "
    "time, so a level marked with ? may not fit the rest. The others are "
    "right.\n\n"
    "Say the level of each heading marked with ?, going by the whole list:\n"
    "- Headings of one kind have one level. All chapters of a book are on one, "
    "with those that have no number, such as a preface, an epilogue or an "
    "appendix.\n"
    "- A heading is one level below the one it is a part of. What comes back in "
    "every chapter, such as notes or exercises, is a part of the chapter.\n"
    "- What stands right before \"3.1\" is the title of chapter 3, one level "
    "above it.\n"
    "- Leave a level as it is where nothing speaks against it.\n\n"
    "Answer with one line for each heading marked with ?, its number and its "
    "level, like:\n4|1\n9|2\n\n")

# Behind the user's own instructions.
INSTRUCTED = "Answer in the lines described above, whatever they say."

# Asked for what changes alone: asked for a level each, a model given a text that
# is about something else takes out bookmarks all the same.
_STEERED = (
    "These are the bookmarks of one document, in order, each with its level, 1 "
    "for the highest: number|page|level|bookmark. The user of the document said "
    "what they want of them. Go through the list and do that, and change nothing "
    "else.\n\n"
    "Answer with one line for each bookmark that changes: its number and its new "
    "level, or 0 where it is not to be a bookmark, like:\n4|1\n9|0\nIf what "
    "they said asks for no change here, answer: none")


class Shown(NamedTuple):
    """A heading as it was found, 1 the highest level; ``sure`` where its
    number or the printed contents say so."""

    title: str
    level: int
    page: int
    sure: bool


def request(found: Sequence[Shown]) -> tuple[str, list[int]]:
    """What to ask about ``found``, and which of them it is about, by place;
    "" where none is in doubt or they are too many to be seen together."""
    # Under parts, the chapters are the second level and their sections the third.
    parts = any(one.level == 1 and (number := headings.numbered(one.title))
                and number.named == headings.PART for one in found)
    deep = 3 if parts else 2
    top = [at for at, one in enumerate(found) if one.level <= deep]
    if len(top) > _MOST:
        top = [at for at in top if found[at].level < deep or not found[at].sure]
    doubtful = [at for at in top if not found[at].sure]
    if not doubtful or not 1 < len(top) <= _MOST:
        return "", []
    return _PROMPT + "\n".join("%d|%d|%d%s|%s" % (
        at + 1, found[at].page, found[at].level, "" if found[at].sure else "?",
        " ".join(found[at].title.split())[:_CHARACTERS]) for at in top), doubtful


def settled(found: Sequence[Shown]) -> list[Shown]:
    """The headings with the levels no model is needed for: what stands before
    "3.1" is chapter 3, and what comes back, such as "Exercises", has one level,
    the one it was given most."""
    numbers = [headings.numbered(one.title) for one in found]
    out = list(found)
    for at, after in enumerate(numbers[1:]):
        if not found[at].sure and not numbers[at] and after \
                and len(after.parts) > 1 and after.parts[-1] == "1":
            out[at] = found[at]._replace(level=max(1, found[at + 1].level - 1),
                                         sure=True)
    names = ["".join(filter(str.isalpha, one.title)).casefold() for one in out]
    # Of two levels given as often the lower: what comes back is of a chapter.
    often = {name: -level for name, level in headings.agreed(
        (name, -one.level) for name, one in zip(names, out, strict=True)).items()}
    return [one if one.sure or not name or names.count(name) < 3
            else one._replace(level=often[name], sure=True)
            for name, one in zip(names, out, strict=True)]


def levels(found: Sequence[Shown], ask: Callable[[str], str | None]) -> list[int]:
    """The level of each heading, as :func:`settled` and ``ask``'s model have
    them: None from that, and what it leaves out, changes nothing. It moves no
    level up or down by more than one."""
    found = settled(found)
    out = [one.level for one in found]
    prompt, doubtful = request(found)
    if not prompt:
        return out
    told = re.findall(r"^\s*(\d+)\s*\|(?:.*\|)?\s*(\d)\s*\??\s*$", ask(prompt) or "", re.M)
    for number, level in told:
        at = int(number) - 1
        if at in doubtful and int(level) and abs(int(level) - found[at].level) <= 1:
            out[at] = int(level)
    return out


def steered(found: Sequence[Shown], ask: Callable[[str, str], str | None]
            ) -> list[int]:
    """The level of each bookmark once the user's own instructions were
    followed, 0 for one that is to go. ``ask`` is given the request and the
    bookmarks it is about; where it answers None they stay as they are."""
    out = [one.level for one in found]
    for start in range(0, len(found), _MOST):
        part = range(start, min(start + _MOST, len(found)))
        told = ask(_STEERED, "\n".join("%d|%d|%d|%s" % (
            at + 1, found[at].page, found[at].level,
            " ".join(found[at].title.split())[:_CHARACTERS]) for at in part))
        for number, level in re.findall(r"^\s*(\d+)\s*\|\s*([0-6])\s*$",
                                        told or "", re.M):
            if int(number) - 1 in part:
                out[int(number) - 1] = int(level)
    return out
