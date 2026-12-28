"""What the text of a scanned document is made of, and the parts of a PDF that
show it: bookmarks, clickable contents and addresses, the printed page numbers,
and the tags a screen reader goes by.

:func:`study` works it out from the pages as they were read
(:mod:`medialib.lib.pdftextlayer`):

- the running heads and printed page numbers, from what stands at the pages'
  edges and goes on from page to page;
- the headings: the model's choice of the lines that could be one, where a
  model can be asked, or else the numbered ones, the usual ones ("Abstract",
  "References") and those in much larger print;
- a printed table of contents: the page each of its entries names, and how
  deep it lies;
- the bookmarks: the printed contents, and the headings they leave out;
- the captions, by how they begin.

:func:`apply` writes it into the PDF. What the PDF has already - bookmarks,
page numbers, tags - is kept as it is.
"""

from __future__ import annotations

import bisect
import difflib
import math
import re
import statistics
import sys
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import NamedTuple

from medialib.lib import headinglook, headings, pdfobjects, titlematch
from medialib.lib.pdftextlayer import Box, Line, Page, Tagged

__all__ = ["Bookmark", "Candidate", "Entry", "Heading", "Picture", "Structure", "alike", "apply",
           "contents", "study"]

# A line and where it stands: the page's number and its place on the page.
Place = tuple[int, int]


class Candidate(NamedTuple):
    """A line that could be a heading: its height against the usual line's."""

    place: Place
    height: float
    text: str


class Heading(NamedTuple):
    """A heading, over one line or more, 1 the highest level."""

    places: tuple[Place, ...]
    level: int
    text: str


class Entry(NamedTuple):
    """A line of the table of contents, the page of the PDF it names, and its
    level, 1 the highest. ``at`` is the line its title stands on there, -1
    where that was not found."""

    place: Place
    title: str
    target: int
    level: int = 1
    at: int = -1


class Bookmark(NamedTuple):
    """A bookmark, 1 the highest level, and the line it leads to, -1 for the
    whole page."""

    level: int
    text: str
    page: int
    at: int


class Picture(NamedTuple):
    """A picture on a page, and what is to be seen in it."""

    page: int
    box: Box
    description: str


@dataclass
class Structure:
    headings: list[Heading] = field(default_factory=list)
    contents: list[Entry] = field(default_factory=list)
    bookmarks: list[Bookmark] = field(default_factory=list)
    captions: set[Place] = field(default_factory=set)
    # Running heads, running feet and page numbers.
    edges: set[Place] = field(default_factory=set)
    # The printed page number of each page of the PDF.
    labels: dict[int, str] = field(default_factory=dict)
    pictures: list[Picture] = field(default_factory=list)


# The part of a page's height, at its top and its bottom, that running heads
# and page numbers stand in.
_EDGE = 0.1
# The pages a line must come back on to be a running head, and the page
# numbers that must agree to be believed.
_REPEATED = 3
_AGREEING = 2

# A line's height against the usual one's: the least of one worth asking about,
# and the least of one taken for a heading unasked.
_TALLER = 1.2
_MUCH_TALLER = 1.5
_HEADING_WORDS = 18

_USUAL = re.compile(
    r"(?:abstract|introduction|background|methods?|materials and methods|results|"
    r"results and discussion|discussion|conclusions?|references|bibliography|"
    r"acknowledge?ments?|appendix(?: [a-z])?|preface|foreword|contents|index|"
    r"zusammenfassung|einleitung|einführung|methoden?|ergebnisse|diskussion|"
    r"schluss|fazit|literatur(?:verzeichnis)?|danksagung|anhang|vorwort|inhalt|"
    r"résumé|méthodes?|résultats|références|bibliographie|remerciements|annexe|"
    r"samenvatting|inleiding|resultaten|discussie|conclusies?|literatuur|"
    r"dankwoord|bijlage|voorwoord|inhoud)\.?", re.I)
_CONTENTS = re.compile(
    r"(?:(?:table of )?contents|inhalt(?:sverzeichnis)?|inhoud(?:sopgave)?|"
    r"table des mati[èe]res|sommaire|[ií]ndice|sommario)\.?", re.I)
_CAPTION = re.compile(
    r"(?:fig(?:ure|uur)?|abb(?:ildung)?|afb(?:eelding)?|tab(?:le|elle|el|leau)?|"
    r"plate|tafel|schema|chart)\b\.?\s*(?:\d|[IVX]+\b)", re.I)

_ROMAN = re.compile(titlematch.ROMAN)
_PAGE_NUMBER = re.compile(
    r"[\s\-–—|.]*(?:(?:page|seite|pagina|blz|p|s)\b[\s.:]*)?(\d{1,4}|[ivxlc]{1,7})"
    r"[\s\-–—|.]*", re.I)
_PAGE_WORD = re.compile(r"(?:page|seite|pagina|blz)\.?", re.I)
# What a chapter's number is where it stands apart from the title.
_CHAPTERS = r"(?:\d{1,2}(?:\.\d{1,2}){0,3}|[A-Z](?:\.\d{1,2}){1,3}|[IVX]{1,5})\.?"
# A page, or the first and the last of several.
_PAGES = r"(\d{1,4}|[ivxlc]{1,7})(?:\s?[-–—]\s?\d{1,4})?\.?"
# An entry whose page number was read as no number, and the dots that lead to it.
_LED = re.compile(r"(.*?[^\W\d_]{2}.*?)\s*(?:[.…·_]{4,}|(?:\s[.·]){3,}|…{2,})[\s.…·_]*\S{0,6}")
# A page number that was read twice.
_TWICE = re.compile(r"\s+[.…·][\s.…·]*\d{1,4}\s*$")
_LEAD = re.compile(r"\s*(?:[.…·]\s*){3,}.*$")
_LEADERS = " .…·_•-"
# How much of a title in the contents and of its heading is the same, of 1.
_ALIKE = 0.85
# How far apart lines that begin alike do, against the height of one.
_NEAR = 0.8
_ENTRY = re.compile(r"(.*?[^\W\d_]{2}.*?)[\s.…·_•-]*\s" + _PAGES, re.I)

_ADDRESS = re.compile(
    r"(?P<web>https?://[^\s<>\"]+|www\.[^\s<>\"]+\.[a-z]{2,}[^\s<>\"]*)"
    r"|(?P<doi>\b10\.\d{4,9}/[^\s<>\"]+)"
    r"|(?P<mail>[\w.+-]+@[\w-]+(?:\.[\w-]+)+)", re.I)


def _said(line: Line) -> str:
    return " ".join(word.text for word in line.words)


def _letters_of(text: str) -> str:
    return re.sub(r"[\W\d_]+", "", text)


def _letters(text: str) -> str:
    return _letters_of(text).casefold()


def study(pages: Mapping[int, Page], count: int,
          choose: Callable[[Sequence[Candidate]], Mapping[int, int] | None]
          | None = None,
          look: Callable[[Sequence[headinglook.Shown]], Sequence[int]]
          | None = None,
          steer: Callable[[Sequence[headinglook.Shown]], Sequence[int]]
          | None = None) -> Structure:
    """The structure of a document of ``count`` pages, of which ``pages``
    were read.

    ``choose`` is asked which of the lines that could be headings are: the
    level of each, by its place in what it is given, or None where it cannot
    say. ``look`` is shown the headings that were chosen once more, all
    together, and says the level of each. ``steer`` is shown the finished
    bookmarks and says the level of each, 0 for one that is to go; the headings
    themselves stay, for those who have the document read to them."""
    found = Structure()
    _find_edges(pages, count, found)
    for number, page in pages.items():
        for at, line in enumerate(page.lines):
            if (number, at) not in found.edges and _CAPTION.match(_said(line)):
                found.captions.add((number, at))
    told = _find_headings(pages, found, choose)
    _find_contents(pages, found)
    if found.contents:
        _drop_the_doubtful(pages, found, told)
        _level_by_contents(found)
    if told and look:
        _look_over(found, look)
    _find_bookmarks(found)
    if steer and found.bookmarks:
        levels = steer([headinglook.Shown(mark.text, mark.level, mark.page, True)
                        for mark in found.bookmarks])
        found.bookmarks = [mark._replace(level=level) for mark, level
                           in zip(found.bookmarks, levels, strict=True) if level]
    return found


def contents(pages: Mapping[int, Page], count: int) -> list[Entry]:
    """The printed table of contents of a document of ``count`` pages, of
    which ``pages`` were read."""
    return study(pages, count).contents


# --- page numbers and running heads

def _value(number: str) -> tuple[str, int] | None:
    """A page number's style, "D" for figures and "r" for roman ones, and what
    it counts to."""
    if number.isdecimal():
        return "D", int(number)
    small = number.lower()
    if not small or not _ROMAN.fullmatch(small):
        return None
    return "r", titlematch.roman_value(small)


def _roman(value: int) -> str:
    out = ""
    for worth, letters in ((1000, "m"), (900, "cm"), (500, "d"), (400, "cd"),
                           (100, "c"), (90, "xc"), (50, "l"), (40, "xl"),
                           (10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")):
        out += letters * (value // worth)
        value %= worth
    return out


def _find_edges(pages: Mapping[int, Page], count: int, found: Structure) -> None:
    heads: dict[str, list[Place]] = {}
    numbers: dict[int, list[tuple[Place | None, tuple[str, int]]]] = {}
    for number, page in pages.items():
        for at, line in enumerate(page.lines):
            if _EDGE * page.height < (line.box.top + line.box.bottom) / 2 \
                    < (1 - _EDGE) * page.height:
                continue
            text = _said(line)
            whole = _PAGE_NUMBER.fullmatch(text)
            if whole and (value := _value(whole[1])):
                numbers.setdefault(number, []).append(((number, at), value))
                continue
            if _PAGE_WORD.fullmatch(text):
                found.edges.add((number, at))
                continue
            # A number at either end of a running head may be the page's.
            for end in (text.split()[:1], text.split()[-1:]):
                if end and end[0].isdecimal() and len(end[0]) < 5:
                    numbers.setdefault(number, []).append((None, ("D", int(end[0]))))
            heads.setdefault(_letters(text), []).append((number, at))
    # A running head comes back, or names the section whose heading is on the
    # page or near it.
    inside = {_letters(_said(line)) for number, page in pages.items()
              for at, line in enumerate(page.lines)
              if (number, at) not in {place for some in heads.values()
                                      for place in some}}
    for text, places in heads.items():
        if text and (len({page for page, _at in places}) >= _REPEATED
                     or text in inside):
            found.edges.update(places)

    # A number on a line of its own is a page's sooner than one in a running
    # head, which may be the section's.
    alone = Counter((value[0], value[1] - number)
                    for number, seen in numbers.items() for place, value in seen
                    if place)
    if alone and max(alone.values()) >= _AGREEING:
        numbers = {number: own for number, seen in numbers.items()
                   if (own := [one for one in seen if one[0]])}

    # Pages are counted on from one to the next, so a number is the page's
    # where others are as far ahead of theirs.
    ahead = Counter((style, value - number) for number, seen in numbers.items()
                    for style, value in {value for _place, value in seen})
    runs: dict[int, tuple[str, int]] = {}
    for number, seen in numbers.items():
        best = max(seen, key=lambda one: (
            ahead[one[1][0], one[1][1] - number], one[0] is not None))
        key = best[1][0], best[1][1] - number
        if ahead[key] >= _AGREEING:
            runs[number] = key
            found.edges.update(place for place, value in seen
                               if place and value == best[1])
    if not runs:
        return
    # A page without its number goes on from the one before it, and those
    # ahead of the first count back from it.
    known = sorted(runs)
    for number in range(1, count + 1):
        before = [page for page in known if page <= number]
        style, offset = runs[before[-1] if before else known[0]]
        counted = number + offset
        if counted > 0:
            found.labels[number] = str(counted) if style == "D" \
                else _roman(counted)


# --- headings

def _find_headings(pages: Mapping[int, Page], found: Structure,
                   choose: Callable | None) -> bool:
    """Fill in the headings, and say whether ``choose`` chose them."""
    heights = [line.box.height for page in pages.values() for line in page.lines
               if len(_said(line)) > 20]
    usual = statistics.median(heights or [
        line.box.height for page in pages.values() for line in page.lines] or [1])
    asked: list[Candidate] = []
    for number, page in pages.items():
        for at, line in enumerate(page.lines):
            text = _said(line)
            if (number, at) in found.edges or (number, at) in found.captions \
                    or sum(map(str.isalpha, text)) < 3 \
                    or len(line.words) > _HEADING_WORDS:
                continue
            height = line.box.height / usual
            if height >= _TALLER or headings.numbered(text) or _USUAL.fullmatch(text):
                asked.append(Candidate((number, at), height, text))
    if not asked:
        return False
    levels = choose(asked) if choose else None
    told = levels is not None
    if levels is None:
        levels = {at: level for at, one in enumerate(asked)
                  if (level := _level(one))}
    chosen: list[Heading] = []
    for at, level in sorted(levels.items()):
        one = asked[at]
        number, place = one.place
        box = pages[number].lines[place].box
        if chosen:
            # Two lines of a heading that runs on.
            last = chosen[-1]
            sheet, above = last.places[-1]
            over = pages[sheet].lines[above].box
            if sheet == number and place == above + 1 and last.level == level \
                    and 0 <= box.top - over.top <= 2.2 * over.height \
                    and 0.75 < box.height / over.height < 1.33 \
                    and not headings.numbered(one.text):
                chosen[-1] = Heading((*last.places, one.place), level,
                                     _joined(last.text, one.text))
                continue
        chosen.append(Heading((one.place,), level, one.text))
    if not told:
        # One that begins small begins inside a sentence.
        chosen = [one for one in chosen if not _letters_of(one.text)[:1].islower()]
    found.headings = _without_gaps(_of_a_kind(chosen))
    return told


def _of_a_kind(chosen: Sequence[Heading]) -> list[Heading]:
    """The headings with one level for all that are numbered alike, however
    each was taken: "4.2" lies one below "4"."""
    numbers = [headings.numbered(one.text) for one in chosen]
    levels = headings.agreed((number.kind, one.level) for number, one
                             in zip(numbers, chosen, strict=True) if number)
    out = [one if not number else one._replace(level=_level_of(number, levels))
           for number, one in zip(numbers, chosen, strict=True)]
    for index, after in enumerate(numbers[1:]):
        # What stands before "4.1" is a chapter.
        if not numbers[index] and after and len(after.parts) > 1 \
                and after.parts[-1] == "1":
            out[index] = out[index]._replace(level=max(1, out[index + 1].level - 1))
    return out


def _level_of(number: headings.Numbered,
              levels: Mapping[tuple[int | None, int, str], int]) -> int:
    """The level of a heading by its number: that of its kind in ``levels``,
    or as far below a kind with fewer parts as it has more; 0 for neither."""
    named, parts, _style = number.kind
    if parts > 1:
        first = headings.style(number.parts[0])
        for kind in ((None, 1, first), (headings.CHAPTER, 1, first)):
            if kind in levels:
                return min(6, levels[kind] + parts - 1)
    return levels.get((named, parts, _style), 0)


def _without_gaps(chosen: Iterable[Heading]) -> list[Heading]:
    """The headings with no level skipped on the way down, which readers rely
    on."""
    out: list[Heading] = []
    for heading in chosen:
        deep = out[-1].level if out else 0
        out.append(heading._replace(level=min(heading.level, deep + 1)))
    return out


def _joined(first: str, second: str) -> str:
    if re.search(r"[^\W\d_]-$", first) and second[:1].islower():
        return first[:-1] + second
    return first + " " + second


def _level(line: Candidate) -> int:
    """The level of a line taken for a heading without asking, else 0."""
    number = headings.numbered(line.text)
    if number and not line.text.rstrip().endswith((".", ",", ";", "-")):
        depth = len(number.parts)
        # "3 Methods" and "Section 3.1", and not the text of a numbered list or
        # a sentence about that section.
        if depth > 1 and number.named is None or len(line.text.split()) <= 8:
            return depth
    if _USUAL.fullmatch(line.text):
        return 1
    # A formula is tall as well.
    return 1 if line.height >= _MUCH_TALLER and _worded(line.text) else 0


def _worded(text: str) -> bool:
    """Whether a line is made of words sooner than of symbols."""
    return not re.search(r"[=<>∑∏∫∈√≤≥⩽⩾]|[^\W\d_]\d|\d[^\W\d_]", text) \
        and sum(map(str.isalpha, text)) >= 0.75 * len("".join(text.split()))


# --- a printed table of contents

def _find_contents(pages: Mapping[int, Page], found: Structure) -> None:
    by_label = {label: number for number, label in reversed(found.labels.items())}
    lists: list[tuple[int, list[Entry]]] = []
    for number, page in pages.items():
        entries, lines = [], _entry_lines(page)
        for at, text in lines.items():
            match = _ENTRY.fullmatch(text)
            if not match or (number, at) in found.edges \
                    or _CONTENTS.fullmatch(match[1].strip(_LEADERS)):
                continue
            title, label = _title(match[1]), match[2].lower()
            target = by_label.get(label) or _headed(title, found.headings)
            if title:
                entries.append(Entry((number, at), title,
                                     target if target not in (0, number) else -1))
        # A list of results ends in numbers too, but they do not go up.
        going = [entry.target for entry in entries if entry.target > 0]
        if len(going) >= 3 and len(going) >= len(entries) / 2 and sum(
                one <= after for one, after in zip(going, going[1:], strict=False)
                ) >= 0.8 * (len(going) - 1):
            whole = _with_the_unnumbered(number, lines, entries, found)
            lists.append((sum(
                _line_of(entry.title, pages[entry.target], ()) >= 0
                for entry in whole if entry.target in pages), whole))
    said = {number for number, page in pages.items()
            if any(_CONTENTS.fullmatch(_said(line)) for line in page.lines)}
    listed = _the_contents(lists, said)
    if not listed:
        return
    # What stands above the list is its heading; the rest is of the list.
    first: dict[int, int] = {}
    for entry in listed:
        first.setdefault(*entry.place)
    found.headings = [heading for heading in found.headings
                      if heading.places[-1][1] < first.get(heading.places[-1][0],
                                                           sys.maxsize)]
    listed = _found_again(listed, pages, found)
    levels = _depths(listed, pages)
    found.contents = [entry._replace(level=level) for entry, level
                      in zip(listed, levels, strict=True) if entry.target]


def _the_contents(lists: Sequence[tuple[int, list[Entry]]],
                  said: Collection[int]) -> list[Entry]:
    """The entries of the pages of contents, out of ``lists`` by page, each with
    how many of its titles stand on the page they name. A page of formulas or
    results may count up as well, so only the run of pages with the most is
    taken, and others where half of the titles do. ``said`` are the pages with
    "Contents" on them, which are believed without."""
    runs: list[list[tuple[int, list[Entry]]]] = []
    for one in lists:
        if runs and one[1][0].place[0] - runs[-1][-1][1][0].place[0] <= 2:
            runs[-1].append(one)
        else:
            runs.append([one])

    def borne_out(run: Sequence[tuple[int, list[Entry]]], part: float) -> bool:
        return sum(there for there, _some in run) >= part * sum(
            len(some) for _there, some in run)

    best = max(runs, key=lambda run: sum(there for there, _some in run), default=[])
    return [entry for run in runs
            if borne_out(run, 0.25 if run is best else 0.5) or any(
                some[0].place[0] in said for _there, some in run)
            for _there, some in run for entry in some]


def _title(text: str) -> str:
    """The title of an entry, without the dots that lead to its page and what
    was read in them."""
    return _LEAD.sub("", _TWICE.sub("", text)).strip(_LEADERS)


def _with_the_unnumbered(number: int, lines: Mapping[int, str], entries: Sequence[Entry],
                         found: Structure) -> list[Entry]:
    """The entries of a page of contents, and its lines without a page number
    that can be read, where dots lead to one (-1 for its page) or a heading has
    their words (0). A title over two lines is put together."""
    out = {entry.place: entry for entry in entries}
    over = dict(zip([*lines][1:], lines, strict=False))
    whole_from: set[int] = set()
    for entry in entries:
        at = entry.place[1]
        place = number, over.get(at, -1)
        above = lines.get(place[1], "").strip(_LEADERS)
        if not above or _LEAD.search(lines[place[1]]) or place in out or place in found.edges \
                or headings.numbered(entry.title):
            continue
        whole, begun = _joined(above, entry.title), headings.numbered(above)
        if begun and begun.named != headings.PART \
                or _headed(whole, found.headings) == entry.target != 0:
            del out[entry.place]
            out[place] = entry._replace(place=place, title=whole)
            whole_from.add(at)
    elsewhere = [heading for heading in found.headings
                 if heading.places[0][0] != number]
    for at, text in lines.items():
        place = number, at
        if place in out or place in found.edges or at in whole_from \
                or _CONTENTS.fullmatch(text):
            continue
        led = _LED.fullmatch(text)
        title = _title(led[1] if led else text)
        if len(_letters(title)) >= 3 and (led or _headed(title, elsewhere)):
            out[place] = Entry(place, title, -1 if led else 0)
    return [entry for _place, entry in sorted(out.items())]


def _found_again(listed: Sequence[Entry], pages: Mapping[int, Page],
                 found: Structure) -> list[Entry]:
    """The entries with the line each title stands on: on the page they name,
    or, where that is not to be read or cannot be, between the entries before
    and after."""
    said: dict[str, list[Place]] = {}
    # A title is not looked for in the second line of another.
    apart = found.edges | {place for heading in found.headings
                           for place in heading.places[1:]}
    contents = {entry.place[0] for entry in listed}
    for number, page in pages.items():
        for at, line in enumerate(page.lines):
            if number not in contents and (number, at) not in apart:
                said.setdefault(_titled(_said(line)), []).append((number, at))
    out = [entry._replace(at=_line_of(entry.title, pages[entry.target], {
               at for number, at in apart if number == entry.target}))
           if entry.target in pages else entry for entry in listed]
    # One found out of order was found wrongly.
    there = _going_up([entry.target if entry.at >= 0 else 0 for entry in out])
    out = [entry if index in there else entry._replace(at=-1)
           for index, entry in enumerate(out)]
    last = max(pages, default=0)
    for index, entry in enumerate(out):
        if entry.at >= 0:
            continue
        first = next((one.target for one in reversed(out[:index])
                      if one.at >= 0), entry.place[0] + 1)
        until = next((one.target for one in out[index + 1:] if one.at >= 0), last)
        near = [heading for heading in found.headings
                if first <= heading.places[0][0] <= until]
        places = [place for place in said.get(_titled(entry.title), ())
                  if first <= place[0] <= until and not _other_number(
                      entry.title, _said(pages[place[0]].lines[place[1]]))]
        if number := _headed(entry.title, near):
            place = next(heading.places[0] for heading in near
                         if heading.places[0][0] == number
                         and _headed(entry.title, [heading]))
            out[index] = entry._replace(target=place[0], at=place[1])
        elif len(places) == 1:
            out[index] = entry._replace(target=places[0][0], at=places[0][1])
        elif entry.target and not first <= entry.target <= until:
            # Somewhere between the two, which is nearer than nowhere.
            out[index] = entry._replace(
                target=(first + until) // 2 if first <= until else 0)
    return out


def _going_up(numbers: Sequence[int]) -> set[int]:
    """The places of the longest run through ``numbers`` that never goes down,
    leaving out each 0."""
    ends: list[int] = []
    runs: list[list[int]] = []
    for at, number in enumerate(numbers):
        if number:
            place = bisect.bisect_right(ends, number)
            run = [*(runs[place - 1] if place else ()), at]
            ends[place:place + 1], runs[place:place + 1] = [number], [run]
    return set(runs[-1]) if runs else set()


def _other_number(one: str, other: str) -> bool:
    numbers = headings.numbered(one), headings.numbered(other)
    return bool(numbers[0] and numbers[1] and numbers[0].parts != numbers[1].parts)


def _titled(text: str) -> str:
    """The letters of a heading's title, without its number, or of what it
    calls itself, with the number."""
    number = headings.numbered(text)
    if number and number.title:
        return _letters(number.title)
    return re.sub(r"[\W_]+", "", text).casefold()


def _likeness(one: str, other: str) -> float:
    matcher = difflib.SequenceMatcher(None, one, other, autojunk=False)
    return matcher.ratio() if matcher.real_quick_ratio() >= _ALIKE else 0.0


def alike(one: str, other: str) -> bool:
    """Whether two lines are one title, but for letters misread, and for its
    number where only one of them has it."""
    return not _other_number(one, other) \
        and _likeness(_titled(one), _titled(other)) >= _ALIKE


def _line_of(title: str, page: Page, without: Collection[int]) -> int:
    """The line of ``page`` that ``title`` begins on, over up to three lines and
    in print of any size, or -1."""
    wanted, best, found = _titled(title), _ALIKE, -1
    texts = ["" if at in without else _said(line)
             for at, line in enumerate(page.lines)]
    for at, text in enumerate(texts):
        if _other_number(title, text):
            continue
        for more in range(1, 4):
            alike = _likeness(wanted, _titled(" ".join(texts[at:at + more]))) \
                if text else 0.0
            if alike > best or alike == best and found < 0:
                best, found = alike, at
    return found


def _depths(entries: Sequence[Entry], pages: Mapping[int, Page]) -> list[int]:
    """The level of each entry: by its number, or how far in it begins."""
    numbers = [headings.numbered(entry.title) for entry in entries]
    # "I Shores" is a part where the chapters in it are numbered in digits.
    digits = any(one and one.kind == (None, 1, "arabic") for one in numbers)
    ranks: list[int | None] = []
    for number in numbers:
        if number is None:
            ranks.append(None)
        elif number.named == headings.PART or digits and number.kind == (
                None, 1, "Roman"):
            ranks.append(0)
        else:
            ranks.append(len(number.parts) + (
                number.named == headings.SECTION and len(number.parts) == 1))
    lefts = [_begins(pages[entry.place[0]], entry.place[1]) for entry in entries]
    near = _NEAR * statistics.median(
        pages[page].lines[at].box.height for page, at
        in (entry.place for entry in entries))
    said = Counter(_letters(entry.title) for entry in entries)
    for index in range(len(numbers) - 1):
        # What stands before "4.1" is chapter 4, whose own number was not read,
        # unless every chapter ends in it.
        after = numbers[index + 1]
        if ranks[index] is None and after and len(after.parts) > 1 \
                and after.parts[-1] == "1" \
                and said[_letters(entries[index].title)] == 1:
            ranks[index] = len(after.parts) - 1
    told = ranks if any(rank is not None for rank in ranks) else []
    if not told:
        margins: dict[int, float] = {}
        for entry, left in zip(entries, lefts, strict=True):
            page = entry.place[0]
            margins[page] = min(left, margins.get(page, left))
        steps = [left - margins[entry.place[0]]
                 for entry, left in zip(entries, lefts, strict=True)]
        rows = sorted(steps)
        starts = [rows[0], *(after for one, after in zip(rows, rows[1:], strict=False)
                             if after - one > near)]
        # Lines set in the middle begin anywhere.
        ranks = [sum(start <= step for start in starts) if len(starts) <= 3 else 1
                 for step in steps]
    else:
        for index, rank in enumerate(told):
            if rank is None:
                ranks[index] = _beside(index, entries, lefts, told, near)
    order = sorted({rank for rank in ranks if rank is not None})
    levels: list[int] = []
    for rank in ranks:
        assert rank is not None
        levels.append(min(order.index(rank), levels[-1] if levels else 0) + 1)
    return levels


def _begins(page: Page, at: int) -> float:
    """How far in a line of the contents begins, with a number before it."""
    box = page.lines[at].box
    middle = (box.top + box.bottom) / 2
    return min([box.left, *(
        line.box.left for line in page.lines
        if line.box.right <= box.left and line.box.top <= middle <= line.box.bottom
        and re.fullmatch(_CHAPTERS, _said(line), re.I))])


def _beside(index: int, entries: Sequence[Entry], lefts: Sequence[float],
            ranks: Sequence[int | None], near: float) -> int:
    """How deep an entry without a number lies among those with one."""
    page, left = entries[index].place[0], lefts[index]
    around = [at for at, rank in enumerate(ranks) if rank is not None]
    here = [at for at in around if entries[at].place[0] == page] or around
    begun: dict[int, float] = {}
    for rank in sorted({rank for rank in ranks if rank is not None}):
        if some := [lefts[at] for at in here if ranks[at] == rank]:
            begun[rank] = statistics.median(some)
    level = [rank for rank, begins in begun.items() if abs(left - begins) <= near]
    if level:
        return level[0]
    outer = [rank for rank, begins in begun.items() if begins < left]
    if not outer:
        return min(begun)
    # A foreword, or an index, set in line with the chapters' titles.
    title = entries[index].title
    if index < around[0] or index > around[-1] or _USUAL.fullmatch(title) \
            and sum(_letters(entry.title) == _letters(title)
                    for entry in entries) == 1:
        return min((rank for rank in outer if rank), default=outer[0])
    return outer[-1] + 1


# --- the bookmarks

def _drop_the_doubtful(pages: Mapping[int, Page], found: Structure,
                       told: bool) -> None:
    """Drop the headings that the printed contents leave out and that cannot
    be one: a second "4.2", which is an exercise or a running head. Of those no
    model chose (``told``), keep only what says that it is a heading: one of
    the usual ones, a number of a kind the contents do not go down to, or a
    title at the top of a page, in the print of a chapter's."""
    listed = {(entry.target, entry.at) for entry in found.contents if entry.at >= 0}
    numbers = [number for entry in found.contents
               if (number := headings.numbered(entry.title))]
    taken = {(number.named, number.parts) for number in numbers
             if number.named is not None or len(number.parts) > 1}
    kinds = {number.kind for number in numbers}
    before = min(entry.place[0] for entry in found.contents)
    sizes: dict[int, list[float]] = {}
    for entry in found.contents:
        if entry.at >= 0 and entry.level <= 2:
            sizes.setdefault(entry.level, []).append(
                pages[entry.target].lines[entry.at].box.height)
    least = 0.9 * min((statistics.median(some) for some in sizes.values()),
                      default=math.inf)

    def stays(heading: Heading) -> bool:
        if listed.intersection(heading.places):
            return True
        number = headings.numbered(heading.text)
        if number and (number.named, number.parts) in taken:
            return False
        if told or _USUAL.fullmatch(heading.text):
            return True
        page, at = heading.places[0]
        if number and (number.named is not None or len(number.parts) > 1):
            return number.kind not in kinds
        lines = pages[page].lines
        return page > before and _worded(heading.text) \
            and lines[at].box.height >= least and not any(
                line.box.bottom <= lines[at].box.top and (page, one) not in found.edges
                for one, line in enumerate(lines))

    found.headings = [heading for heading in found.headings if stays(heading)]


def _put_together(chosen: Sequence[Heading],
                  listed: Mapping[Place, Entry]) -> list[Heading]:
    """The headings, with "Chapter 4" and the title under it made one where the
    contents have them as one."""
    out: list[Heading] = []
    for heading in chosen:
        if out:
            entry = listed.get(out[-1].places[0])
            (page, last), (own, at) = out[-1].places[-1], heading.places[0]
            if entry and page == own and at - last <= 2 \
                    and heading.places[0] not in listed \
                    and _letters(entry.title).endswith(_letters(heading.text)):
                out[-1] = out[-1]._replace(
                    places=out[-1].places + heading.places)
                continue
        out.append(heading)
    return out


def _listed(found: Structure) -> dict[Place, Entry]:
    """The entries of the contents by the first line of the heading each has,
    or by the line its title stands on."""
    lines = {(entry.target, entry.at): entry for entry in found.contents
             if entry.at >= 0}
    first = {place: heading.places[0] for heading in found.headings
             for place in heading.places}
    return {first.get(place, place): entry for place, entry in lines.items()}


def _level_by_contents(found: Structure) -> None:
    """Give the headings the levels of the printed contents, and add those
    whose title was not taken for one."""
    listed = _listed(found)
    found.headings = _put_together(found.headings, listed)
    kinds = headings.agreed(
        (number.kind, entry.level) for entry in found.contents
        if (number := headings.numbered(entry.title)))
    pairs = headings.agreed((heading.level, listed[heading.places[0]].level)
                            for heading in found.headings
                            if heading.places[0] in listed)
    # What every chapter ends in is of the chapter.
    often = Counter(_letters(heading.text) for heading in found.headings)
    chapters = [level for (named, parts, _style), level in kinds.items()
                if parts == 1 and named != headings.PART]

    def level(heading: Heading) -> int:
        if entry := listed.get(heading.places[0]):
            return entry.level
        number = headings.numbered(heading.text)
        if number and (deep := _level_of(number, kinds)):
            return deep
        if chapters and not number and often[_letters(heading.text)] > 1:
            return max(chapters) + 1
        if not pairs:
            return heading.level
        like = min(pairs, key=lambda one: (abs(one - heading.level), one))
        return max(1, min(6, pairs[like] + heading.level - like))

    held = {heading.places[0] for heading in found.headings}
    own = [heading._replace(level=level(heading)) for heading in found.headings]
    # A title in print of the usual size is a heading all the same.
    own += [Heading((place,), entry.level, entry.title)
            for place, entry in listed.items() if place not in held]
    found.headings = _without_gaps(sorted(own))


def _look_over(found: Structure,
               look: Callable[[Sequence[headinglook.Shown]], Sequence[int]]) -> None:
    listed = _listed(found)
    told = look([headinglook.Shown(
        heading.text, heading.level, heading.places[0][0],
        heading.places[0] in listed or headings.numbered(heading.text) is not None)
        for heading in found.headings])
    found.headings = _without_gaps(
        heading._replace(level=level) for heading, level
        in zip(found.headings, told, strict=True))


def _find_bookmarks(found: Structure) -> None:
    """The headings, by the words of the printed contents where these have
    them, and the entries whose title was not found on its page."""
    listed = _listed(found)
    marks = [((*heading.places[0], 0), Bookmark(
                 heading.level, listed[heading.places[0]].title
                 if heading.places[0] in listed else heading.text,
                 *heading.places[0]))
             for heading in found.headings]
    last = 0, -1
    for index, entry in enumerate(found.contents, 1):
        if entry.at < 0:
            # After the one before it, where that is on the same page.
            at = last[1] if last[0] == entry.target else -1
            marks.append(((entry.target, at, index), Bookmark(
                entry.level, entry.title, entry.target, -1)))
        else:
            last = entry.target, entry.at
    found.bookmarks = [mark for _order, mark in sorted(marks)]


def _entry_lines(page: Page) -> dict[int, str]:
    """The page's lines, by their place on it, with the numbers that stand
    apart put back: the page's at the end of its title, the chapter's before
    it."""
    texts = {at: _said(line) for at, line in enumerate(page.lines)}
    for at, line in enumerate(page.lines):
        text = texts[at]
        ends, begins = (re.fullmatch(pattern, text, re.I)
                        for pattern in (_PAGES, _CHAPTERS))
        if not ends and not begins:
            continue
        middle = (line.box.top + line.box.bottom) / 2
        beside = [one for one, other in enumerate(page.lines)
                  if one in texts and one != at
                  and other.box.top <= middle <= other.box.bottom]
        before = [one for one in beside
                  if page.lines[one].box.right <= line.box.left]
        after = [one for one in beside
                 if page.lines[one].box.left >= line.box.right]
        if ends and before:
            title = max(before, key=lambda one: page.lines[one].box.right)
            texts[title] += " " + texts.pop(at)
        elif begins and after and not before:
            title = min(after, key=lambda one: page.lines[one].box.left)
            texts[title] = texts.pop(at) + " " + texts[title]
    return texts


def _headed(title: str, chosen: Sequence[Heading]) -> int:
    """The page whose heading ``title`` is, or 0."""
    best, page, wanted = _ALIKE, 0, _titled(title)
    for heading in chosen:
        if _other_number(title, heading.text):
            continue
        alike = _likeness(wanted, _titled(heading.text))
        if alike > best or alike == best and not page:
            best, page = alike, heading.places[0][0]
    return page


# --- into the PDF

def apply(document: pdfobjects.Document, pages: Mapping[int, Page],
          found: Structure, *, language: str = "", title: str = "",
          bookmarks: bool = True, links: bool = True, labels: bool = True,
          tags: bool = True) -> dict[int, Tagged]:
    """Write the parts asked for into ``document``: what its text layer has
    to be tagged with, for :func:`medialib.lib.pdftextlayer.lay`.

    ``language`` is the text's, as a tag like ``de``; ``title`` takes the
    place of the one the PDF states, which a scanner made up. Tags are given only
    where the whole document was read and none of it is tagged: half of a
    structure hides the other half from a screen reader."""
    told: dict = {}
    catalogue = document.catalogue()
    if language and not catalogue.get("/Lang"):
        told["/Lang"] = pdfobjects.text(language)
    if title:
        document.tell({"/Title": pdfobjects.text(title)})
        told["/ViewerPreferences"] = {
            **(document.resolved(catalogue.get("/ViewerPreferences")) or {}),
            "/DisplayDocTitle": True}
    if bookmarks and not catalogue.get("/Outlines"):
        told.update(_outline(document, pages, found))
    if labels and found.labels and not catalogue.get("/PageLabels"):
        told["/PageLabels"] = {"/Nums": _label_ranges(found.labels)}
    added = _links(document, pages, found) if links else {}
    tagged: dict[int, Tagged] = {}
    if tags and not catalogue.get("/StructTreeRoot") \
            and len(pages) == len(document.pages):
        tree, tagged = _tree(document, pages, found, added)
        told |= {"/StructTreeRoot": tree, "/MarkInfo": {"/Marked": True}}
    if told:
        document.update(document.root, told)
    return tagged


def _label_ranges(labels: Mapping[int, str]) -> list:
    ranges: list = []
    last: tuple[str, int] | None = None
    for number, label in sorted(labels.items()):
        value = _value(label)
        assert value is not None
        if last is None or (value[0], value[1] - 1) != last:
            if not ranges and number > 1:
                ranges += [0, {}]
            ranges += [number - 1, {"/S": "/" + value[0], "/St": value[1]}]
        last = value
    return ranges


def _points(page: Page, box: Box) -> tuple[float, float, float, float]:
    scale = 72 / page.dpi
    return (box.left * scale, (page.height - box.bottom) * scale,
            box.right * scale, (page.height - box.top) * scale)


def _destination(document: pdfobjects.Document, pages: Mapping[int, Page],
                 number: int, box: Box | None) -> list:
    """The place a bookmark leads to: the line at ``box``, where the page
    stands as it was drawn, or else the whole page."""
    sheet = document.pages[number - 1]
    if box is None or number not in pages or sheet.turned:
        return [sheet.ref, "/Fit"]
    rectangle = sheet.placed(*_points(pages[number], box))
    return [sheet.ref, "/XYZ", None, round(rectangle[3] + 6, 2), None]


def _outline(document: pdfobjects.Document, pages: Mapping[int, Page],
             found: Structure) -> dict:
    marks = [(mark.level, mark.text, _destination(
                 document, pages, mark.page,
                 pages[mark.page].lines[mark.at].box if mark.at >= 0 else None))
             for mark in found.bookmarks]
    if not marks:
        return {}
    root = document.add()
    nodes: dict[str, dict] = {root: {"/Type": "/Outlines"}}
    children: dict[str, list[str]] = {root: []}
    above = [(0, root)]
    for level, text, destination in marks:
        while above[-1][0] >= level:
            above.pop()
        parent, ref = above[-1][1], document.add()
        nodes[ref] = {"/Title": pdfobjects.text(text), "/Parent": parent,
                      "/Dest": destination}
        children[parent].append(ref)
        children[ref] = []
        above.append((level, ref))

    def below(ref: str) -> int:
        return sum(1 + below(child) for child in children[ref])

    for ref, kids in children.items():
        for before, after in zip(kids, kids[1:], strict=False):
            nodes[before]["/Next"], nodes[after]["/Prev"] = after, before
        if kids:
            nodes[ref] |= {"/First": kids[0], "/Last": kids[-1],
                           "/Count": below(ref)}
        document.put(ref, nodes[ref])
    return {"/Outlines": root, "/PageMode": "/UseOutlines"}


def _links(document: pdfobjects.Document, pages: Mapping[int, Page],
           found: Structure) -> dict[Place, list[str]]:
    """Put links over the addresses and the lines of the contents: each line's
    annotations."""
    wanted: dict[Place, list[tuple[Box, dict, str]]] = {}
    for entry in found.contents:
        number, at = entry.place
        wanted.setdefault(entry.place, []).append((
            pages[number].lines[at].box,
            {"/S": "/GoTo", "/D": [document.pages[entry.target - 1].ref, "/Fit"]},
            entry.title))
    for number, page in pages.items():
        for at, line in enumerate(page.lines):
            for word in line.words:
                if address := _address(word.text):
                    wanted.setdefault((number, at), []).append((
                        word.box, {"/S": "/URI", "/URI": pdfobjects.text(address)},
                        address))
    added: dict[Place, list[str]] = {}
    for (number, at), links in wanted.items():
        for box, action, said in links:
            added.setdefault((number, at), []).append(document.add({
                "/Type": "/Annot", "/Subtype": "/Link", "/F": 4,
                "/Rect": document.pages[number - 1].placed(
                    *_points(pages[number], box)),
                "/Border": [0, 0, 0], "/A": action,
                "/Contents": pdfobjects.text(said)}))
    for number in sorted({number for number, _at in added}):
        sheet = document.pages[number - 1]
        held = document.resolved(document.page_values(sheet).get("/Annots")) or []
        document.update(sheet.ref, {"/Annots": [*held, *(
            ref for (page, _at), refs in sorted(added.items())
            if page == number for ref in refs)]})
    return added


def _address(word: str) -> str:
    """The address a printed word holds, or ""."""
    match = _ADDRESS.search(word)
    if not match:
        return ""
    found = match[0].rstrip(".,;:!?'\"”’»")
    while found.endswith((")", "]")) and found.count("(") + found.count("[") \
            < found.count(")") + found.count("]"):
        found = found[:-1].rstrip(".,;:")
    if not found.isascii():
        return ""
    if match["mail"]:
        return "mailto:" + found
    if match["doi"]:
        return "https://doi.org/" + found
    return found if found.lower().startswith("http") else "https://" + found


def _paragraphs(page: Page, roles: Mapping[int, str]) -> list[list[int]]:
    """The places of the page's lines in groups that are one paragraph each,
    or one heading's or caption's lines."""
    groups: list[list[int]] = []
    for at, line in enumerate(page.lines):
        if at not in roles:
            continue
        if groups and groups[-1][-1] == at - 1 and roles[at - 1] == roles[at]:
            box, over = line.box, page.lines[at - 1].box
            first = page.lines[groups[-1][0]].box
            high = over.height
            if box.left < over.right and over.left < box.right \
                    and -0.5 * high <= box.top - over.bottom <= 0.8 * high \
                    and 0.6 < box.height / high < 1.6 \
                    and box.left - over.left < high \
                    and over.right > first.right - 3 * high:
                groups[-1].append(at)
                continue
        groups.append([at])
    return groups


def _tree(document: pdfobjects.Document, pages: Mapping[int, Page],
          found: Structure, links: Mapping[Place, Sequence[str]]
          ) -> tuple[str, dict[int, Tagged]]:
    """The structure: its root's reference, and each page's tags."""
    root, whole = document.add(), document.add()
    kids: list[str] = []
    parents: list = []
    tagged: dict[int, Tagged] = {}
    headed = {place: "H%d" % min(6, heading.level)
              for heading in found.headings for place in heading.places}
    later: list[tuple[str, str]] = []

    def element(tag: str, inside: str, content: list, page: str,
                **more) -> str:
        ref = document.add()
        document.put(ref, {"/Type": "/StructElem", "/S": "/" + tag,
                           "/P": inside, "/Pg": page, "/K": content,
                           **{"/" + name: value for name, value in more.items()}})
        return ref

    for number, page in sorted(pages.items()):
        sheet = document.pages[number - 1]
        roles = {at: headed.get((number, at)) or (
                     "Caption" if (number, at) in found.captions else "P")
                 for at, line in enumerate(page.lines)
                 if line.words and (number, at) not in found.edges}
        pictures: dict[int, list[Picture]] = {}
        for picture in found.pictures:
            if picture.page == number:
                pictures.setdefault(_before(page, picture.box, roles),
                                    []).append(picture)
        marks: dict[int, tuple[str, int]] = {}
        others: list[tuple[str, int]] = []
        owners: list[str] = []

        def show(some: Sequence[Picture], sheet=sheet, page=page, owners=owners,
                 others=others) -> None:
            for picture in some:
                others.append(("Figure", len(owners)))
                ref = element(
                    "Figure", whole, [len(owners)], sheet.ref,
                    Alt=pdfobjects.text(picture.description),
                    A={"/O": "/Layout", "/BBox": sheet.placed(
                        *_points(page, picture.box))})
                owners.append(ref)
                kids.append(ref)

        for group in _paragraphs(page, roles):
            for at in group:
                show(pictures.pop(at, ()))
            ref = document.add()
            content: list = []
            for at in group:
                marks[at] = roles[at], len(owners)
                content.append(len(owners))
                owners.append(ref)
                for link in links.get((number, at), ()):
                    held = element("Link", ref, [
                        {"/Type": "/OBJR", "/Obj": link, "/Pg": sheet.ref}],
                        sheet.ref)
                    content.append(held)
                    later.append((link, held))
            document.put(ref, {"/Type": "/StructElem", "/S": "/" + roles[group[0]],
                               "/P": whole, "/Pg": sheet.ref, "/K": content})
            kids.append(ref)
        for some in pictures.values():
            show(some)
        tagged[number] = Tagged(marks, others)
        document.update(sheet.ref, {"/StructParents": len(parents) // 2,
                                    "/Tabs": "/S"})
        parents += [len(parents) // 2, document.add(owners)]
    for link, held in later:
        document.update(link, {"/StructParent": len(parents) // 2})
        parents += [len(parents) // 2, held]
    document.put(whole, {"/Type": "/StructElem", "/S": "/Document", "/P": root,
                         "/K": kids})
    document.put(root, {"/Type": "/StructTreeRoot", "/K": [whole],
                        "/ParentTree": document.add({"/Nums": parents}),
                        "/ParentTreeNextKey": len(parents) // 2})
    return root, tagged


def _before(page: Page, box: Box, roles: Mapping[int, str]) -> int:
    """The line a picture is told of before: the first under it, its caption
    often; -1 where there is none."""
    under = [at for at in roles
             if page.lines[at].box.top >= box.bottom - page.lines[at].box.height
             and page.lines[at].box.left < box.right
             and page.lines[at].box.right > box.left]
    return min(under, key=lambda at: page.lines[at].box.top) if under else -1
