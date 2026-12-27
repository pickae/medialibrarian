"""The last look at a chapter list, as a whole.

Where a chapter starts and what it is called is worked out from a small part of
the work at a time: a few minutes of a recording, one page of a book. So the
list is read once more as a whole before it is settled. That is also when it is
decided which of two starts too close together stays, since a rule on distance
alone takes the first episode for part of the introduction before it.

The model is given starts it can only name by the ids made for them here, so
no answer can move a chapter or invent one (:func:`look`). Without an answer
:func:`apart` decides alone.
"""

from __future__ import annotations

import difflib
import re
from collections.abc import Callable, Sequence
from typing import NamedTuple

__all__ = ["RULES", "Start", "alike", "apart", "close", "listing", "look",
           "matched", "same", "unnumbered"]

# What holds for the list of any kind of work.
RULES = (
    "- Look at the list as a whole. Its entries should be of one kind: the "
    "episodes, issues or stories of a collection, or the chapters of a single "
    "work.\n"
    "- An introduction, foreword or prologue of its own is an entry of its own "
    "where the shortest length allows it, and never takes the place of the first "
    "episode.\n"
    "- Two starts close together are one entry only when they announce the same "
    "thing.\n")


# How many letters a title needs to be told inside a longer one.
_TELLING = 4

# The page number a line of a table of contents ends in, with the dots or the
# line that lead to it. What closes the title - "?", "!", ")" - is not of it.
_PAGE = r"(?<=[^\W_]|[?!)\]}\"'»”’])[\s.,:;|·…_–—-]+\d+$"

# How much of two titles is the same where one was misread, of 1.
_NEARLY = 0.85


class Start(NamedTuple):
    """Where a chapter may start: a place counted in whatever the work is
    measured in, and what it would be called."""

    place: int
    title: str
    # What else is known of it, for the model.
    note: str = ""
    # How short the chapter it starts may be, where that is not what holds for
    # the list: such a start opens a part, and one too close before it gives way.
    least: int | None = None


def same(one: str, other: str) -> bool:
    """Whether two titles are one, case and spaces aside."""
    return " ".join(one.casefold().split()) == " ".join(other.casefold().split())


def _letters(title: str) -> str:
    """The letters and figures of ``title``, without the number before it."""
    told = re.sub(r"^\W*\d+\W+(?=.*[^\W\d])", "", title.casefold())
    return re.sub(r"[\W_]+", "", told)


def alike(one: str, other: str) -> bool:
    """Whether two titles can name the same thing: they are the same, however
    they are numbered, spaced and set, or one holds all of the other, as with
    a series' name before it. One without a title is like any."""
    short, long = sorted((_letters(one), _letters(other)), key=len)
    return short == long or not short or (len(short) >= _TELLING and short in long)


def _misread(line: str, title: str) -> bool:
    """Whether ``line`` of a table of contents and ``title`` are one but for a
    letter or two read wrongly. Their figures have to be the same: those tell
    a chapter from the next."""
    told, read = _letters(re.sub(_PAGE, "", line)), _letters(title)
    return (min(len(told), len(read)) >= 2 * _TELLING
            and re.findall(r"\d+", told) == re.findall(r"\d+", read)
            and difflib.SequenceMatcher(None, told, read, False).ratio() >= _NEARLY)


def matched(lines: Sequence[str], titles: Sequence[str]) -> dict[int, int]:
    """Which of ``titles``, in the order they come in the work, each of the
    ``lines`` of its printed table of contents stands for, by index. A title
    that was misread is looked for between those of the lines around it. A line
    whose title was not found is left out."""
    found: dict[int, int] = {}
    after = 0
    for number, line in enumerate(lines):
        told = _letters(line)
        options = [index for index in range(after, len(titles))
                   if told and _letters(titles[index]) and alike(line, titles[index])]
        if options:
            exact = [at for at in options if _letters(titles[at]) == told]
            found[number] = (exact or options)[0]
            after = found[number] + 1
    for number in sorted(set(range(len(lines))) - found.keys()):
        first = max((found[n] + 1 for n in found if n < number), default=0)
        until = min((found[n] for n in found if n > number), default=len(titles))
        near = [index for index in range(first, until)
                if _misread(lines[number], titles[index])]
        if near:
            found[number] = near[0]
    return dict(sorted(found.items()))


def unnumbered(lines: Sequence[str]) -> list[str]:
    """The ``lines`` of a printed table of contents without the numbers most of
    them begin with and the page numbers all of them end in. Numbers that alone
    tell the lines apart stay."""
    titles = list(lines)
    for number, needed in ((r"^\W*\d+\W+(?=.*[^\W\d])", len(titles) // 2 + 1),
                           (_PAGE, len(titles))):
        cut = [re.sub(number, "", title) for title in titles]
        if sum(map(str.__ne__, cut, titles)) >= needed and len(set(cut)) == len(cut):
            titles = cut
    return titles


def _short(start: Start, until: int, least: int) -> bool:
    """Whether a chapter from ``start`` to ``until`` is shorter than allowed."""
    return until - start.place < (least if start.least is None else start.least)


def _gives_way(start: Start, after: Start) -> bool:
    """Whether of two starts too close together it is the first that goes."""
    return start.least is None and after.least is not None


def close(starts: Sequence[Start], end: int, least: int) -> set[int]:
    """Which of ``starts``, in order, cannot all stay, by index: those too
    close to the one before or after, and a last one too near the ``end``. One
    that opens a part is not among them for what it follows."""
    found = set()
    for index in range(1, len(starts)):
        before, start = starts[index - 1], starts[index]
        if _short(before, start.place, least):
            found |= {index - 1} if _gives_way(before, start) else {index - 1, index}
    if len(starts) > 1 and end - starts[-1].place < least:
        found.add(len(starts) - 1)
    return found


def _runs(starts: Sequence[Start], crowded: set[int],
          least: int) -> list[list[int]]:
    """The ``crowded`` starts that are too close to each other, together."""
    runs: list[list[int]] = []
    for index in sorted(crowded):
        if runs and runs[-1][-1] == index - 1 \
                and _short(starts[index - 1], starts[index].place, least):
            runs[-1].append(index)
        else:
            runs.append([index])
    return runs


def apart(starts: Sequence[Start], end: int, least: int) -> list[Start]:
    """``starts``, in order, without those that would leave a chapter shorter
    than ``least``: the later of two too close together, unless it opens a
    part, and a last one too near the ``end``. Only a short beginning gives way
    to what follows it - the first episode, rather than the introduction before
    it - which then starts where the beginning did."""
    kept: list[Start] = []
    opened = False
    for start in starts:
        if len(kept) > 1 and _short(kept[-1], start.place, least) \
                and _gives_way(kept[-1], start):
            kept[-1] = start
        elif not kept or not _short(kept[-1], start.place, least):
            kept.append(start)
        elif len(kept) == 1 and not opened and not same(kept[0].title, start.title):
            kept[0] = start._replace(place=kept[0].place)
            opened = True
    while len(kept) > 1 and end - kept[-1].place < least:
        kept.pop()
    return kept


def listing(starts: Sequence[Start], end: int, least: int,
            place: Callable[[int], str], length: Callable[[int], str]) -> str:
    """The list as the model is shown it, one start a line: its id, its place,
    how long it runs to the next one, its title and its note. ``place`` and
    ``length`` put those two in words."""
    crowded = close(starts, end, least)
    lines = []
    for index, start in enumerate(starts):
        until = starts[index + 1].place if index + 1 < len(starts) else end
        lines.append("[C%d %s, runs %s%s] %s%s" % (
            index + 1, place(start.place), length(until - start.place),
            ", TOO CLOSE" if index in crowded else "", start.title,
            " (%s)" % start.note if start.note else ""))
    return "\n".join(lines)


def look(starts: Sequence[Start], end: int, least: int,
         ask: Callable[[str], list | None], *,
         place: Callable[[int], str], length: Callable[[int], str],
         clean: Callable[[object], str], intro: str, rules: str = "",
         asked: str = "", log: Callable[[str], None] = lambda line: None,
         ) -> list[Start]:
    """``starts``, in order, as a model settles them, none of them leaving a
    chapter shorter than ``least``.

    ``ask`` sends a request and answers with the entries it got, None for no
    answer. ``intro`` says what the work is and what its starts are, ``rules``
    what holds for this kind of work beside :data:`RULES`, and ``asked`` is the
    paragraph of the user's own instructions. ``clean`` makes a title of what
    the model gave, "" where it is none.

    Only a start marked as too close can be left out, and never every one of a
    run of them. A start that is on its own stays though the answer forgets it,
    and so does its title. Unless there are instructions of the user's, what opens
    a part keeps its title too, which is given to no other.
    """
    crowded = close(starts, end, least)
    answer = ask(
        "%s\n\nEach line below is one possible start: its id, where it is, how "
        "long it runs until the next one, and its title.\n\n"
        "Settle the list:\n%s%s%s\n%s"
        'Answer with JSON only: {"chapters": [{"id": "<id>", "title": '
        '"<title>"}, ...]}, one entry for every start that stays, in order.\n\n'
        "Starts:\n%s\n"
        % (intro, RULES,
           "- No entry may run shorter than %s. Of starts marked TOO CLOSE that "
           "crowd each other, keep the one that names what the next stretch is "
           "about, and leave the others out. Where a short introduction is "
           "followed by the first episode, keep the episode: it then starts "
           "where the introduction does.\n" % length(least) if crowded else "",
           rules, "\n" + asked if asked else "\n",
           listing(starts, end, least, place, length)))
    if answer is None:
        return apart(starts, end, least)
    openings = tuple(start.title.split(":")[0] for start in starts
                     if start.least is not None)
    titles: dict[int, str] = {}
    for entry in answer:
        if not isinstance(entry, dict):
            continue
        match = re.fullmatch(r"\s*C?(\d+)\s*", str(entry.get("id")), re.IGNORECASE)
        index = int(match.group(1)) - 1 if match else -1
        title = clean(entry.get("title"))
        if title and 0 <= index < len(starts):
            if not asked and (starts[index].least is not None
                              or title.startswith(openings)):
                title = starts[index].title
            titles.setdefault(index, title)
    if not titles:
        return apart(starts, end, least)

    kept = [index for index in range(len(starts)) if index not in crowded]
    for run in _runs(starts, crowded, least):
        # A run the answer names none of is left to the rule.
        kept += [index for index in run if index in titles] or run
    kept.sort()
    for index in sorted(crowded.difference(kept)):
        log("    review: %s: %r left out"
            % (place(starts[index].place), starts[index].title))
    settled, changed = [], 0
    for index in kept:
        start = starts[index]
        title = titles.get(index, start.title)
        if title != start.title:
            log("    review: %s: %r -> %r" % (place(start.place), start.title, title))
            changed += 1
        settled.append(start._replace(title=title))
    log("    review: %d of %d title(s) changed" % (changed, len(settled)))
    # The list begins where it did, whichever start opens it now.
    settled[0] = settled[0]._replace(place=starts[0].place)
    return apart(settled, end, least)
