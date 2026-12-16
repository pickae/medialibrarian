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
- a printed table of contents, and the page each of its entries names;
- the captions, by how they begin.

:func:`apply` writes it into the PDF. What the PDF has already - bookmarks,
page numbers, tags - is kept as it is.
"""

from __future__ import annotations

import difflib
import re
import statistics
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import NamedTuple

from medialib.lib import pdfobjects
from medialib.lib.pdftextlayer import Box, Line, Page, Tagged

__all__ = ["Candidate", "Entry", "Heading", "Picture", "Structure", "apply",
           "study"]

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
    """A line of the table of contents, and the page of the PDF it names."""

    place: Place
    title: str
    target: int


class Picture(NamedTuple):
    """A picture on a page, and what is to be seen in it."""

    page: int
    box: Box
    description: str


@dataclass
class Structure:
    headings: list[Heading] = field(default_factory=list)
    contents: list[Entry] = field(default_factory=list)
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

_NUMBERED = re.compile(r"((?:\d{1,2}|[A-Z](?=\.\d)|[IVX]{1,5})(?:\.\d{1,2}){0,3})(\.?)\s+"
                       r"[^\W\d_a-z]")
_USUAL = re.compile(
    r"(?:abstract|introduction|background|methods?|materials and methods|results|"
    r"results and discussion|discussion|conclusions?|references|bibliography|"
    r"acknowledge?ments?|appendix(?: [a-z])?|preface|foreword|contents|index|"
    r"zusammenfassung|einleitung|einführung|methoden?|ergebnisse|diskussion|"
    r"schluss|fazit|literatur(?:verzeichnis)?|danksagung|anhang|vorwort|inhalt|"
    r"résumé|méthodes?|résultats|références|bibliographie|remerciements|annexe|"
    r"samenvatting|inleiding|resultaten|discussie|conclusies?|literatuur|"
    r"dankwoord|bijlage|voorwoord|inhoud)\.?", re.I)
_CAPTION = re.compile(
    r"(?:fig(?:ure|uur)?|abb(?:ildung)?|afb(?:eelding)?|tab(?:le|elle|el|leau)?|"
    r"plate|tafel|schema|chart)\b\.?\s*(?:\d|[IVX]+\b)", re.I)

_ROMAN = re.compile(r"m{0,3}(?:cm|cd|d?c{0,3})(?:xc|xl|l?x{0,3})(?:ix|iv|v?i{0,3})")
_PAGE_NUMBER = re.compile(
    r"[\s\-–—|.]*(?:(?:page|seite|pagina|blz|p|s)\b[\s.:]*)?(\d{1,4}|[ivxlc]{1,7})"
    r"[\s\-–—|.]*", re.I)
_PAGE_WORD = re.compile(r"(?:page|seite|pagina|blz)\.?", re.I)
# A page, or the first and the last of several.
_PAGES = r"(\d{1,4}|[ivxlc]{1,7})(?:\s?[-–—]\s?\d{1,4})?\.?"
_ENTRY = re.compile(r"(.*?[^\W\d_]{2}.*?)[\s.…·_•-]*\s" + _PAGES, re.I)

_ADDRESS = re.compile(
    r"(?P<web>https?://[^\s<>\"]+|www\.[^\s<>\"]+\.[a-z]{2,}[^\s<>\"]*)"
    r"|(?P<doi>\b10\.\d{4,9}/[^\s<>\"]+)"
    r"|(?P<mail>[\w.+-]+@[\w-]+(?:\.[\w-]+)+)", re.I)


def _said(line: Line) -> str:
    return " ".join(word.text for word in line.words)


def _letters(text: str) -> str:
    return re.sub(r"[\W\d_]+", "", text).casefold()


def study(pages: Mapping[int, Page], count: int,
          choose: Callable[[Sequence[Candidate]], Mapping[int, int] | None]
          | None = None) -> Structure:
    """The structure of a document of ``count`` pages, of which ``pages``
    were read.

    ``choose`` is asked which of the lines that could be headings are: the
    level of each, by its place in what it is given, or None where it cannot
    say."""
    found = Structure()
    _find_edges(pages, count, found)
    for number, page in pages.items():
        for at, line in enumerate(page.lines):
            if (number, at) not in found.edges and _CAPTION.match(_said(line)):
                found.captions.add((number, at))
    _find_headings(pages, found, choose)
    _find_contents(pages, found)
    return found


# --- page numbers and running heads

def _value(number: str) -> tuple[str, int] | None:
    """A page number's style, "D" for figures and "r" for roman ones, and what
    it counts to."""
    if number.isdecimal():
        return "D", int(number)
    small = number.lower()
    if not small or not _ROMAN.fullmatch(small):
        return None
    worth = [dict(i=1, v=5, x=10, l=50, c=100, d=500, m=1000)[c] for c in small]
    return "r", sum(-one if one < after else one
                    for one, after in zip(worth, [*worth[1:], 0], strict=True))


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
                   choose: Callable | None) -> None:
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
            if height >= _TALLER or _NUMBERED.match(text) or _USUAL.fullmatch(text):
                asked.append(Candidate((number, at), height, text))
    if not asked:
        return
    levels = choose(asked) if choose else None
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
                    and not _NUMBERED.match(one.text):
                chosen[-1] = Heading((*last.places, one.place), level,
                                     _joined(last.text, one.text))
                continue
        chosen.append(Heading((one.place,), level, one.text))
    # A level is never skipped on the way down: readers rely on it.
    deep = 0
    for heading in chosen:
        deep = min(heading.level, deep + 1)
        found.headings.append(heading._replace(level=deep))


def _joined(first: str, second: str) -> str:
    if re.search(r"[^\W\d_]-$", first) and second[:1].islower():
        return first[:-1] + second
    return first + " " + second


def _level(line: Candidate) -> int:
    """The level of a line taken for a heading without asking, else 0."""
    numbered = _NUMBERED.match(line.text)
    if numbered and not line.text.rstrip().endswith((".", ",", ";", "-")):
        depth = numbered[1].count(".") + 1
        # "3 Methods" and "3. Methods", and not the text of a numbered list.
        if depth > 1 or len(line.text.split()) <= 8:
            return depth
    if _USUAL.fullmatch(line.text):
        return 1
    return 1 if line.height >= _MUCH_TALLER else 0


# --- a printed table of contents

def _find_contents(pages: Mapping[int, Page], found: Structure) -> None:
    by_label = {label: number for number, label in reversed(found.labels.items())}
    for number, page in pages.items():
        entries = []
        for at, text in _entry_lines(page):
            match = _ENTRY.fullmatch(text)
            if not match or (number, at) in found.edges:
                continue
            title, label = match[1].strip(" .…·_•-"), match[2].lower()
            target = by_label.get(label) or _headed(title, found.headings)
            if target and target != number:
                entries.append(Entry((number, at), title, target))
        # A list of results ends in numbers too, but they do not go up.
        if len(entries) >= 3 and sum(
                one.target <= after.target for one, after
                in zip(entries, entries[1:], strict=False)) \
                >= 0.8 * (len(entries) - 1):
            found.contents += entries
    listed = {entry.place for entry in found.contents}
    if listed:
        found.headings = [heading for heading in found.headings
                          if not listed.intersection(heading.places)]


def _entry_lines(page: Page) -> Iterable[tuple[int, str]]:
    """The page's lines, with a page number that stands apart from its title
    put back at the end of it."""
    texts = [_said(line) for line in page.lines]
    for at, line in enumerate(page.lines):
        if not re.fullmatch(_PAGES, texts[at], re.I):
            continue
        middle = (line.box.top + line.box.bottom) / 2
        before = [one for one, other in enumerate(page.lines)
                  if other.box.right <= line.box.left
                  and other.box.top <= middle <= other.box.bottom]
        if before:
            title = max(before, key=lambda one: page.lines[one].box.right)
            texts[title] += " " + texts[at]
    return enumerate(texts)


def _headed(title: str, headings: Sequence[Heading]) -> int:
    """The page whose heading ``title`` is, or 0."""
    best, page = 0.0, 0
    for heading in headings:
        alike = difflib.SequenceMatcher(None, title.casefold(),
                                        heading.text.casefold(),
                                        autojunk=False).ratio()
        if alike > best:
            best, page = alike, heading.places[0][0]
    return page if best >= 0.85 else 0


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
    """The bookmarks: the printed contents where there are, as they are the
    document's own, with the headings' places, or else the headings."""
    marks: list[tuple[int, str, list]] = []
    if found.contents:
        for entry in found.contents:
            there = [heading for heading in found.headings
                     if heading.places[0][0] == entry.target]
            box = pages[entry.target].lines[there[0].places[0][1]].box \
                if there and _headed(entry.title, there) else None
            marks.append((1, entry.title,
                          _destination(document, pages, entry.target, box)))
    else:
        for heading in found.headings:
            number, at = heading.places[0]
            marks.append((heading.level, heading.text, _destination(
                document, pages, number, pages[number].lines[at].box)))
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
