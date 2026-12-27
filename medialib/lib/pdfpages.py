"""The pages of a PDF: drawing them, and taking some out.

A page is pointed at from elsewhere in the file: by bookmarks, links, named
places and, in a tagged PDF, the tree of what it says. Taking it out takes
those along, so nothing is left that leads nowhere.
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Collection, Sequence
from typing import Any

from medialib.lib import (
    pageorder,
    pdfarchive,
    pdfobjects,
    pdfprobe,
    safety,
    toolcapture,
)

__all__ = ["count", "draw", "keep", "mend"]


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


class _Mending:
    def __init__(self, document: pdfobjects.Document,
                 gone: Collection[str]) -> None:
        self.document = document
        self.of = document.resolved
        self.gone = gone
        self.pages = [page.ref for page in document.pages]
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
        if isinstance(place, list) and page and place[0] != page:
            # The numbers of the pages behind a dropped one change.
            place = [page, *place[1:]]
            if holder.get("/Dest") is not None:
                return {**holder, "/Dest": place}
            return {**holder, "/A": {**(action or {}), "/D": place}}
        return holder

    def _drop_places(self, catalogue: dict, changed: dict[str, Any]) -> None:
        def stays(place: Any) -> bool:
            place = self.of(place)
            return self._page_of(place.get("/D") if isinstance(place, dict)
                                 else place) not in self.gone

        names = self.of(catalogue.get("/Names")) or {}
        held = self._entries(names.get("/Dests"), "/Names")
        kept = [pair for pair in held if stays(pair[1])]
        if len(kept) < len(held):
            changed["/Names"] = {**names, "/Dests": _tree("/Names", kept)}
        old = self.of(catalogue.get("/Dests")) or {}
        left = {name: place for name, place in old.items() if stays(place)}
        if len(left) < len(old):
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
