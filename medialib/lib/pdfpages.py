"""The pages of a PDF: drawing them, taking some out, and making two of one.

A page is pointed at from elsewhere in the file: by bookmarks, links, named
places and, in a tagged PDF, the tree of what it says. Taking it out takes
those along, so nothing is left that leads nowhere. Where it becomes two, they
lead to the one that has the place they led to.
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Collection, Mapping, Sequence
from typing import Any, NamedTuple

from medialib.lib import (
    pageorder,
    pdfarchive,
    pdfobjects,
    pdfprobe,
    safety,
    toolcapture,
)

__all__ = ["Cut", "can_split", "count", "draw", "keep", "mend", "split"]


class Cut(NamedTuple):
    """Where a page is cut in two from top to bottom: at which share of its
    width, once it is turned ``turned`` degrees clockwise to stand upright."""

    at: float
    turned: int = 0


def count(path: str) -> int:
    """How many pages the PDF has; 0 where it cannot be opened."""
    done = toolcapture.watched(
        ["pdfinfo", "-f", "1", "-l", "999999", "--", path],
        announce=False, ok=(0, 1), stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE)
    if done.returncode != 0:
        return 0
    return len(pdfprobe.parse_page_sizes(done.stdout.decode("utf-8", "replace")))


def draw(path: str, folder: str, side: int) -> list[str]:
    """Each page as a reader shows it, a JPEG of at most ``side`` pixels a side
    in ``folder``, in page order. What cannot be drawn is missing."""
    done = toolcapture.watched(
        ["pdftoppm", "-jpeg", "-cropbox", "-scale-to", str(side), path,
         os.path.join(folder, "page")],
        announce=False, ok=(0,), stdin=subprocess.DEVNULL)
    if done.returncode != 0:
        return []
    return [os.path.join(folder, name)
            for name in sorted(os.listdir(folder), key=pageorder.page_key)
            if name.lower().endswith(".jpg")]


def keep(src: str, dest: str, kept: Sequence[int]) -> list[str]:
    """Write ``src`` to ``dest`` with only the pages ``kept``, numbered from 1,
    and everything about them as it was. Returns which forms of PDF, such as
    ``PDF/A-2b``, it no longer says it keeps to, as veraPDF did not find that it
    does. Raises :class:`pdfobjects.PdfError`, with nothing at ``dest``, where
    that cannot be done."""
    document = pdfobjects.Document(src)
    wanted = set(kept)
    if not wanted <= set(range(1, len(document.pages) + 1)) or not wanted:
        raise pdfobjects.PdfError("it does not have those pages")
    mend(document, {page.ref for number, page in enumerate(document.pages, 1)
                    if number not in wanted})
    document.write(dest, keep=sorted(wanted))
    try:
        if count(dest) != len(wanted):
            raise pdfobjects.PdfError("a page went missing on the way")
        trimmed = pdfobjects.Document(dest)
        untrue = [form for form in pdfarchive.claims(trimmed)
                  if not pdfarchive.keeps_to(dest, form)]
        if untrue:
            pdfarchive.withdraw(trimmed, untrue)
            trimmed.write(dest)
    except pdfobjects.PdfError:
        safety.remove_quietly(dest)
        raise
    return [pdfarchive.named(form) for form in untrue]


def mend(document: pdfobjects.Document, gone: Collection[str]) -> None:
    """Take out of ``document`` what points at the pages ``gone``, given by
    their references: the pages themselves are left to be taken out. A bookmark
    over others that stay leads to the first of them instead."""
    if gone:
        _Mending(document, gone).all()


def can_split(document: pdfobjects.Document, number: int) -> bool:
    """Whether the page ``number``, from 1, can become two: what is laid over
    it, its tags and its place in an order of reading would belong to both."""
    held = document.page_values(document.pages[number - 1])
    return not any(document.resolved(held.get(name)) not in (None, [])
                   for name in ("/Annots", "/StructParents", "/B"))


def split(document: pdfobjects.Document, cuts: Mapping[int, Cut]) -> None:
    """Make two pages of each of ``cuts``, by its number from 1, with what
    points at it leading to the right one. In a document that is read from right
    to left, the right one comes first. Both are labelled as the page was."""
    before = [page.ref for page in document.pages]
    told = document.resolved(
        document.catalogue().get("/ViewerPreferences")) or {}
    right_first = document.resolved(told.get("/Direction")) == "/R2L"
    halves = {}
    for number in sorted(cuts, reverse=True):
        first, second = document.split(number, *cuts[number], right_first)
        halves[first.ref] = (first, second)
    if halves:
        _Mending(document, (), halves, before).all()


class _Mending:
    def __init__(self, document: pdfobjects.Document, gone: Collection[str],
                 halves: Mapping[str, tuple[pdfobjects.Page, pdfobjects.Page]]
                 | None = None, before: Sequence[str] = ()) -> None:
        self.document = document
        self.of = document.resolved
        self.gone = gone
        # What each page that was cut became, by the reference it had.
        self.halves = halves or {}
        # The pages as those that point at them by number count them.
        self.pages = list(before) or [page.ref for page in document.pages]
        self.places: dict[str, str] = {}
        self.links: set[str] = set()
        self.elements: set[str] = set()

    def all(self) -> None:
        catalogue = self.document.catalogue()
        changed: dict[str, Any] = {}
        self._name_places(catalogue)
        # In this order: links take their tags along, and those what a bookmark
        # says of them.
        self._mend_links()
        self._mend_tags(catalogue, changed)
        self._mend_bookmarks(catalogue, changed)
        self._drop_places(catalogue, changed)
        opening = catalogue.get("/OpenAction")
        if opening is not None:
            aimed = self._aimed(
                {"/A" if isinstance(self.of(opening), dict) else "/Dest": opening})
            if aimed is None:
                changed["/OpenAction"] = None
            else:
                changed["/OpenAction"] = next(iter(aimed.values()))
                if changed["/OpenAction"] == opening:
                    del changed["/OpenAction"]
        self._drop_threads(catalogue, changed)
        self._label_halves(catalogue, changed)
        if changed:
            whole = {**catalogue, **changed}
            self.document.put(self.document.root, {
                name: held for name, held in whole.items() if held is not None})

    # What a bookmark or a link leads to.

    def _name_places(self, catalogue: dict) -> None:
        """The page each named place is on."""
        names = self.of(catalogue.get("/Names")) or {}
        held = [*self._entries(names.get("/Dests"), "/Names"),
                *(self.of(catalogue.get("/Dests")) or {}).items()]
        for name, place in held:
            place = self.of(place)
            if isinstance(place, dict):
                place = self.of(place.get("/D"))
            page = self._page_of(place)
            if page:
                self.places[name] = page

    def _page_of(self, place: Any) -> str:
        """The page a destination is on, as far as it can be told."""
        place = self.of(place)
        if isinstance(place, str):
            return self.places.get(place, "")
        if not isinstance(place, list) or not place:
            return ""
        page = place[0]
        # A number is meant for other files, and is found in links within one.
        if isinstance(page, int) and not isinstance(page, bool):
            return self.pages[page] if 0 <= page < len(self.pages) else ""
        return page if isinstance(page, str) else ""

    def _aimed(self, holder: dict) -> dict | None:
        """``holder``, a bookmark or link, with its ``/Dest`` or ``/A`` leading
        where it did; None where that page is gone."""
        action = self.of(holder.get("/A"))
        inside = isinstance(action, dict) and action.get("/S") == "/GoTo"
        if holder.get("/Dest") is None and not inside:
            return holder
        place = holder.get("/Dest")
        if place is None and isinstance(action, dict):
            place = action.get("/D")
        page = self._page_of(place)
        if page in self.gone:
            return None
        place = self.of(place)
        if isinstance(place, list) and page:
            page = self._half(page, place)
        if isinstance(place, list) and page and place[0] != page:
            # The numbers of the pages behind a dropped or cut one change.
            place = [page, *place[1:]]
            if holder.get("/Dest") is not None:
                return {**holder, "/Dest": place}
            return {**holder, "/A": {**(action or {}), "/D": place}}
        return holder

    def _half(self, page: str, place: list) -> str:
        """The page with the ``place``, where ``page`` was cut in two."""
        if page not in self.halves:
            return page
        first, second = self.halves[page]
        kind = self.of(place[1]) if len(place) > 1 else ""
        across, up = {"/XYZ": (2, 3), "/FitR": (2, 5), "/FitV": (2, 0),
                      "/FitBV": (2, 0), "/FitH": (0, 2), "/FitBH": (0, 2),
                      }.get(kind, (0, 0))
        for at, low in ((across, 0), (up, 1)):
            told = self.of(place[at]) if 0 < at < len(place) else None
            if first.crop[low] == second.crop[low] or \
                    not isinstance(told, (int, float)):
                continue
            further = max((first, second), key=lambda one: one.crop[low])
            nearer = second if further is first else first
            # What starts on the cut itself goes on to the right of it, or
            # below it.
            past = told > further.crop[low] or (
                low == 0 and told == further.crop[low])
            return (further if past else nearer).ref
        return first.ref

    def _moved(self, place: Any) -> Any:
        """A named place, on the page that has it now."""
        held = self.of(place)
        inside = isinstance(held, dict)
        aim = self.of(held.get("/D")) if inside else held
        page = self._page_of(aim)
        if page not in self.halves or not isinstance(aim, list):
            return place
        aim = [self._half(page, aim), *aim[1:]]
        return {**held, "/D": aim} if inside else aim

    def _drop_places(self, catalogue: dict, changed: dict[str, Any]) -> None:
        def stays(place: Any) -> bool:
            place = self.of(place)
            return self._page_of(place.get("/D") if isinstance(place, dict)
                                 else place) not in self.gone

        names = self.of(catalogue.get("/Names")) or {}
        held = self._entries(names.get("/Dests"), "/Names")
        kept = [(name, self._moved(place)) for name, place in held if stays(place)]
        if kept != held:
            changed["/Names"] = {**names, "/Dests": _tree("/Names", kept)}
        old = self.of(catalogue.get("/Dests")) or {}
        left = {name: self._moved(place) for name, place in old.items()
                if stays(place)}
        if left != old:
            changed["/Dests"] = left

    def _entries(self, tree: Any, name: str) -> list[tuple[Any, Any]]:
        """The keys and values of a name tree (``/Names``) or a number tree
        (``/Nums``), in order."""
        found, waiting, seen = [], [tree], set()
        while waiting:
            node = waiting.pop()
            if isinstance(node, str):
                if node in seen:
                    continue
                seen.add(node)
            node = self.of(node)
            if not isinstance(node, dict):
                continue
            pairs = self.of(node.get(name)) or []
            found += list(zip(pairs[::2], pairs[1::2], strict=False))
            waiting += reversed(self.of(node.get("/Kids")) or [])
        return found

    def _mend_links(self) -> None:
        for page in self.document.pages:
            if page.ref in self.gone:
                continue
            notes = self.of(self.document.page_values(page).get("/Annots")) or []
            kept = []
            for note in notes:
                held = self.of(note)
                aimed = self._aimed(held) if isinstance(held, dict) \
                    and held.get("/Subtype") == "/Link" else held
                if aimed is None:
                    if isinstance(note, str):
                        self.links.add(note)
                    continue
                if aimed is not held and isinstance(note, str):
                    self.document.put(note, aimed)
                kept.append(note if isinstance(note, str) else aimed)
            if kept != notes:
                self.document.update(page.ref, {"/Annots": kept})

    # The bookmarks.

    def _mend_bookmarks(self, catalogue: dict, changed: dict[str, Any]) -> None:
        root = catalogue.get("/Outlines")
        held = self.of(root)
        if not isinstance(held, dict) or held.get("/First") is None:
            return
        if not isinstance(root, str):
            # Those in it have to be able to refer to it.
            root = changed["/Outlines"] = self.document.add(held)
        kept = self._bookmarks_in(held, set())
        self._put_bookmarks(root, held, kept, always_open=True)

    def _bookmarks_in(self, above: dict, seen: set[str]) -> list[tuple[str, dict]]:
        """The bookmarks under ``above`` that stay, with what each holds."""
        kept = []
        ref = above.get("/First")
        while isinstance(ref, str) and ref not in seen:
            seen.add(ref)
            held = self.of(ref)
            if not isinstance(held, dict):
                break
            following = held.get("/Next")
            aimed = self._aimed(held)
            under = self._bookmarks_in(held, seen)
            if held.get("/First") is not None and not under and (
                    aimed is None or not _leads(held)):
                # A heading over nothing any more.
                aimed = None
            elif aimed is None and under:
                aimed = {name: value for name, value in held.items()
                         if name not in ("/A", "/Dest", "/SE")}
                first = next((one for _ref, one in under if _leads(one)), {})
                aimed.update({name: first[name] for name in ("/A", "/Dest")
                              if first.get(name) is not None})
            if aimed is not None:
                if aimed.get("/SE") in self.elements:
                    aimed = {name: value for name, value in aimed.items()
                             if name != "/SE"}
                kept.append((ref, self._put_bookmarks(ref, aimed, under)))
            ref = following
        return kept

    def _put_bookmarks(self, ref: str, held: dict, under: list[tuple[str, dict]],
                       always_open: bool = False) -> dict:
        """``held``, the bookmark at ``ref`` or the root of them, over those
        ``under`` it."""
        shown = sum(1 + max(0, one.get("/Count") or 0) for _ref, one in under)
        now = {name: value for name, value in held.items()
               if name not in ("/First", "/Last", "/Count")}
        if under:
            opened = always_open or (self.of(held.get("/Count")) or 0) > 0
            now.update({"/First": under[0][0], "/Last": under[-1][0],
                        "/Count": shown if opened else -shown})
        if now != self.of(ref):
            self.document.put(ref, now)
        for at, (one, value) in enumerate(under):
            linked = {name: entry for name, entry in value.items()
                      if name not in ("/Prev", "/Next")}
            linked["/Parent"] = ref
            if at:
                linked["/Prev"] = under[at - 1][0]
            if at + 1 < len(under):
                linked["/Next"] = under[at + 1][0]
            if linked != self.of(one):
                self.document.put(one, linked)
        return now

    # The tags.

    def _mend_tags(self, catalogue: dict, changed: dict[str, Any]) -> None:
        ref = catalogue.get("/StructTreeRoot")
        root = self.of(ref)
        if not isinstance(root, dict):
            return
        now = dict(self._element(root, set(), root=True) or root)
        for name, pairs in (("/ParentTree", "/Nums"), ("/IDTree", "/Names")):
            held = self._entries(root.get(name), pairs)
            kept = []
            for key, value in held:
                whole = self.of(value)
                if isinstance(whole, list):
                    left = [None if one in self.elements else one
                            for one in whole if not isinstance(one, dict)]
                    if len(left) == len(whole) and left != whole:
                        if not any(left):
                            continue
                        value = left
                elif value in self.elements:
                    continue
                kept.append((key, value))
            if kept != held:
                now[name] = _tree(pairs, kept)
        if now != root and isinstance(ref, str):
            self.document.put(ref, now)
        elif now != root:
            changed["/StructTreeRoot"] = now

    def _element(self, held: dict, seen: set[str],
                 root: bool = False) -> dict | None:
        """``held``, an element of the tree, without what was on the pages gone:
        itself where that is nothing, None where it is everything."""
        kids = self.of(held.get("/K"))
        single = not isinstance(kids, list)
        kids = ([] if kids is None else [held.get("/K")]) if single else kids
        here = held.get("/Pg")
        if not kids and not root:
            return None if here in self.gone else held
        left = []
        for kid in kids:
            whole = self.of(kid)
            if not isinstance(whole, dict):
                if here not in self.gone:
                    left.append(kid)
                continue
            if whole.get("/Type") in ("/MCR", "/OBJR"):
                if whole.get("/Pg", here) not in self.gone \
                        and whole.get("/Obj") not in self.links:
                    left.append(kid)
                continue
            if isinstance(kid, str):
                if kid in seen:
                    left.append(kid)
                    continue
                seen.add(kid)
            now = self._element(whole, seen)
            if now is None:
                if isinstance(kid, str):
                    self.elements.add(kid)
            elif isinstance(kid, str):
                if now is not whole:
                    self.document.put(kid, now)
                left.append(kid)
            else:
                left.append(now)
        if not left and not root:
            return None
        if left == kids and here not in self.gone:
            return held
        now = {name: value for name, value in held.items()
               if name != "/Pg" or value not in self.gone}
        now["/K"] = left[0] if single and left else left
        return now

    def _label_halves(self, catalogue: dict, changed: dict[str, Any]) -> None:
        """The labels readers show in place of page numbers: both pages of a
        sheet get the one the sheet had, so that every other page keeps its
        own."""
        labels = self._entries(catalogue.get("/PageLabels"), "/Nums")
        if not labels or not self.halves:
            return
        starts = {at: dict(self.of(style) or {}) for at, style in labels
                  if isinstance(at, int)}
        made: list[tuple[int, dict]] = []
        style: dict[str, Any] = {}
        since = new = 0
        broken = False
        for old, ref in enumerate(self.pages):
            if old in starts:
                style, since, broken = starts[old], old, True
            now = {**style, "/St": (self.of(style.get("/St")) or 1) + old - since}
            if broken:
                made.append((new, now))
            broken = ref in self.halves
            if broken:
                made.append((new + 1, now))
            new += 1 + broken
        changed["/PageLabels"] = _tree("/Nums", made)

    def _drop_threads(self, catalogue: dict, changed: dict[str, Any]) -> None:
        """Without the order in which to read a text set in columns over several
        pages, where one of them is gone."""
        if not self.of(catalogue.get("/Threads")):
            return
        on = {page.ref: self.document.page_values(page)
              for page in self.document.pages}
        if not any(on[ref].get("/B") for ref in self.gone if ref in on):
            return
        changed["/Threads"] = None
        for ref, held in on.items():
            if ref not in self.gone and held.get("/B") is not None:
                self.document.update(ref, {"/B": []})


def _leads(bookmark: dict) -> bool:
    """Whether a bookmark does anything when it is chosen."""
    return bookmark.get("/Dest") is not None or bookmark.get("/A") is not None


def _tree(name: str, pairs: list[tuple[Any, Any]]) -> dict:
    """A name or number tree of ``pairs``, which are in order."""
    return {name: [one for pair in pairs for one in pair]}
