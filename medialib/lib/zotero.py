"""A Zotero library: what is in it, and the two ways of changing it.

A library is read and written through a :class:`Store`, of which there are two:

* :mod:`medialib.lib.zoteroapi` talks to a running Zotero over its local API.
  Reading works from Zotero 7 on; writing needs Zotero 10, which asks its user
  once whether to allow it.
* :mod:`medialib.lib.zoterosql` opens ``zotero.sqlite`` while Zotero is closed.
  That is not a way Zotero supports, so it opens only the database version it
  was written against, and copies the database before its first change.

:func:`connect` picks: a running Zotero is asked, and the database is opened
where none is running. A running Zotero too old to be written to cannot be
gone around - it holds its database - so the run is told to close it.

Nothing is ever deleted: what is replaced or merged goes to Zotero's trash.
"""

from __future__ import annotations

import configparser
import os
import re
import secrets
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Protocol

from medialib.lib import papers, settings
from medialib.lib.papers import Creator, Paper

__all__ = ["DATA_DIR_VARIABLE", "REPLACES", "URL_VARIABLE", "Attachment",
           "Collection", "Item", "Library", "Store", "ZoteroError", "connect",
           "data_dir", "item_fields", "new_key"]

URL_VARIABLE = "zoteroUrl"
DATA_DIR_VARIABLE = "zoteroDataDir"

# The relation Zotero gives the item that is left of a merge. A word
# processor's citation of the item that went finds the one that stayed by it.
REPLACES = "dc:replaces"

# The characters of a Zotero key: no 0, 1 or O.
_KEY_LETTERS = "23456789ABCDEFGHIJKLMNPQRSTUVWXYZ"


class ZoteroError(Exception):
    """The library cannot be read or changed, and why."""


@dataclass(frozen=True)
class Collection:
    """A folder in a Zotero library. ``parent`` is "" for one at the top."""
    key: str
    name: str
    parent: str = ""


@dataclass
class Attachment:
    """A stored file. ``parent`` is "" for one that stands on its own."""
    key: str
    parent: str = ""
    filename: str = ""
    content_type: str = ""
    md5: str = ""
    annotated: bool = False
    version: int = 0
    collections: list[str] = field(default_factory=list)

    @property
    def is_pdf(self) -> bool:
        return (self.content_type == "application/pdf"
                or self.filename.lower().endswith(".pdf"))


@dataclass
class Item:
    """An item with a record of its own."""
    key: str
    item_type: str
    fields: dict[str, str] = field(default_factory=dict)
    creators: list[Creator] = field(default_factory=list)
    attachments: list[Attachment] = field(default_factory=list)
    # The keys of its notes, which move with it when it is merged.
    notes: list[str] = field(default_factory=list)
    collections: list[str] = field(default_factory=list)
    tags: list[tuple[str, int]] = field(default_factory=list)
    relations: dict[str, list[str]] = field(default_factory=dict)
    version: int = 0
    added: str = ""
    # Whether ``creators`` are all it has. They are its authors, or where it
    # has none its editors; a list that holds both is not to be replaced by
    # what a catalogue calls the authors.
    only_authors: bool = True

    def credit(self, credited: Iterable[tuple[Creator, str]]) -> None:
        """Take in who is credited with it, each with what for."""
        listed = list(credited)
        authors = [one for one, kind in listed if kind == "author"]
        self.creators = authors or [one for one, _kind in listed]
        self.only_authors = len(authors) == len(listed)

    @property
    def title(self) -> str:
        return self.fields.get("title", "")

    @property
    def date(self) -> str:
        return self.fields.get("date", "")

    @property
    def doi(self) -> str:
        """The DOI, unless it is arXiv's for the preprint."""
        doi = papers.normal_doi(self.fields.get("DOI", "")) or (
            papers.normal_doi(self._extra("DOI")))
        return "" if papers.normal_arxiv(doi) and "arxiv" in doi else doi

    @property
    def arxiv(self) -> str:
        for text in (self.fields.get("archiveID", ""), self._extra("arXiv"),
                     self.fields.get("DOI", "")):
            if text and ("arxiv" in text.lower() or text == self._extra(
                    "arXiv")):
                found = papers.normal_arxiv(text)
                if found:
                    return found
        match = re.search(r"arxiv\.org/(?:abs|pdf)/(\S+)",
                          self.fields.get("url", ""))
        return papers.normal_arxiv(match.group(1)) if match else ""

    def _extra(self, name: str) -> str:
        match = re.search(r"^%s:\s*(.+)$" % re.escape(name),
                          self.fields.get("extra", ""), re.M | re.IGNORECASE)
        return match.group(1).strip() if match else ""

    def paper(self) -> Paper:
        return Paper(title=self.title, creators=list(self.creators),
                     date=self.date, item_type=self.item_type, doi=self.doi,
                     arxiv=self.arxiv,
                     abstract=self.fields.get("abstractNote", ""))

    @property
    def pdfs(self) -> list[Attachment]:
        return [one for one in self.attachments if one.is_pdf]


class Library:
    """The items of a library, found by what a paper is known by."""

    def __init__(self, items: Iterable[Item],
                 loose: Iterable[Attachment] = (),
                 collections: Iterable[Collection] = ()) -> None:
        self.items = list(items)
        # Files that stand in the library without an item over them.
        self.loose = list(loose)
        self.collections = list(collections)
        self._doi: dict[str, Item] = {}
        self._arxiv: dict[str, Item] = {}
        self._title: dict[str, list[Item]] = {}
        for item in self.items:
            self.index(item)

    def collection_paths(self) -> dict[str, str]:
        """Each collection's full path from the top of the library, keyed by
        its Zotero key."""
        by_key = {one.key: one for one in self.collections}
        paths: dict[str, str] = {}
        for key in by_key:
            parts: list[str] = []
            seen: set[str] = set()
            current = key
            while current and current in by_key and current not in seen:
                seen.add(current)
                folder = by_key[current]
                parts.append(folder.name)
                current = folder.parent
            paths[key] = " / ".join(reversed(parts))
        return paths

    def collection_path(self, key: str) -> str:
        """One collection's full path, or "" if it is not in the library."""
        return self.collection_paths().get(key, "")

    def index(self, item: Item) -> None:
        if item.doi:
            self._doi.setdefault(item.doi, item)
        if item.arxiv:
            self._arxiv.setdefault(item.arxiv, item)
        for title in {papers.folded(item.title),
                      papers.folded(item.title.split(": ", 1)[0])}:
            if title:
                self._title.setdefault(title, []).append(item)

    def find(self, paper: Paper) -> Item | None:
        """The item of this paper: by its identifiers, else by its title and
        first author. Two published DOIs that differ are two papers, whatever
        their titles say."""
        doi = papers.normal_doi(paper.doi)
        if doi and doi in self._doi:
            return self._doi[doi]
        if paper.published_doi and paper.published_doi in self._doi:
            return self._doi[paper.published_doi]
        if paper.arxiv and paper.arxiv in self._arxiv:
            return self._arxiv[paper.arxiv]
        published = "" if "arxiv" in doi else doi
        for title in (papers.folded(paper.title),
                      papers.folded(paper.title.split(": ", 1)[0])):
            for item in self._title.get(title, ()):
                if (papers.same_title(item.title, paper.title)
                        and _one_year(item, paper)
                        and item.creators and paper.creators
                        and papers.same_authors(item.creators, paper.creators)
                        and not (published and item.doi
                                 and not paper.preprint
                                 and item.item_type != "preprint")
                        and not (paper.arxiv and item.arxiv)):
                    return item
        return None


def _one_year(item: Item, paper: Paper) -> bool:
    """Whether the years speak against two papers being one where only their
    subtitles differ. A preprint is of another year than its publication."""
    years = papers.year_of(item.date), papers.year_of(paper.date)
    return (papers.folded(item.title) == papers.folded(paper.title)
            or not all(years) or years[0] == years[1]
            or item.item_type == "preprint" or paper.preprint)


class Store(Protocol):
    """A way to a library. A change is made, and on disk, when the call
    returns; one that fails raises :class:`ZoteroError` and changes nothing."""

    name: str

    def load(self) -> Library: ...

    def path_of(self, attachment: Attachment) -> str:
        """Where a stored file is on disk."""

    def writable(self) -> str:
        """"" where the library can be changed, else why not."""

    def create(self, item_type: str, fields: dict[str, str],
               creators: list[Creator], collection: str = "",
               collections: Iterable[str] = ()) -> Item:
        """A new item, in the collection named ``collection`` - made where
        there is none - and in those with the keys ``collections``."""

    def update(self, item: Item, fields: dict[str, str],
               creators: list[Creator] | None = None,
               item_type: str = "") -> None:
        """Change the fields given, "" emptying one; a new type drops the
        fields it does not have."""

    def file(self, item: Item, collections: Iterable[str]) -> None:
        """Add ``item`` to the collections with the keys ``collections``,
        leaving any collections it is already in."""

    def tag(self, item: Item, tags: Iterable[tuple[str, int]]) -> None:
        """Add ``tags`` as ``(name, type)`` pairs to ``item``, leaving any
        tags it already has."""

    def attach(self, item: Item, source: str, filename: str) -> Attachment: ...

    def rename(self, attachment: Attachment, filename: str) -> None: ...

    def adopt(self, item: Item, attachment: Attachment) -> None:
        """Put a file that stands on its own under an item."""

    def trash(self, thing: Item | Attachment) -> None: ...

    def merge(self, survivor: Item, twin: Item) -> None:
        """Move what ``twin`` has to ``survivor``, and ``twin`` to the
        trash."""

    def close(self) -> None: ...


def new_key() -> str:
    return "".join(secrets.choice(_KEY_LETTERS) for _ in range(8))


def item_fields(paper: Paper) -> dict[str, str]:
    """A paper's record as the fields of a Zotero item of its type."""
    found = dict(paper.fields)
    found["title"] = paper.title
    found["date"] = papers.iso_date(paper.date) or paper.date
    found["abstractNote"] = paper.abstract
    found["url"] = paper.url
    found["language"] = paper.language
    if ": " in paper.title:
        found["shortTitle"] = paper.title.split(": ", 1)[0]
    if paper.doi:
        # Only some types have the field; the others keep it where Zotero's
        # own translators do.
        if paper.item_type in ("journalArticle", "conferencePaper", "preprint",
                               "dataset"):
            found["DOI"] = paper.doi
        else:
            found["extra"] = "\n".join(
                line for line in (found.get("extra", ""),
                                  "DOI: " + paper.doi) if line)
    if paper.arxiv and "arxiv" not in found.get("extra", "").lower():
        found["extra"] = "\n".join(
            line for line in ("arXiv:" + paper.arxiv,
                              found.get("extra", "")) if line)
    return {name: value for name, value in found.items() if value}


# --- finding the library --------------------------------------------------------

def _profile_dirs() -> list[str]:
    home = os.path.expanduser("~")
    bases = [
        os.path.join(home, ".zotero", "zotero"),
        os.path.join(home, "Library", "Application Support", "Zotero"),
    ]
    appdata = os.environ.get("APPDATA")
    if appdata:
        bases.append(os.path.join(appdata, "Zotero", "Zotero"))
    for base in bases:
        listing = configparser.ConfigParser()
        try:
            listing.read(os.path.join(base, "profiles.ini"), encoding="utf-8")
        except configparser.Error:
            continue
        found = []
        for section in listing.sections():
            path = listing.get(section, "Path", fallback="")
            if path:
                relative = listing.get(section, "IsRelative", fallback="1")
                resolved = (path if relative == "0" or os.path.isabs(path)
                            else os.path.join(base, path))
                found.append((listing.get(section, "Default", fallback="0")
                              != "1", resolved))
        if found:
            return [path for _not_default, path in sorted(found)]
    return []


def data_dir() -> str:
    """Zotero's data folder: the setting's, else the one its profile names,
    else ``~/Zotero``. "" where none holds a database."""
    named = settings.value(DATA_DIR_VARIABLE).strip()
    if named:
        candidates = [os.path.expanduser(named)]
    else:
        candidates = []
        for profile in _profile_dirs():
            try:
                with open(os.path.join(profile, "prefs.js"),
                          encoding="utf-8") as handle:
                    match = re.search(r'"extensions\.zotero\.dataDir",\s*'
                                      r'"((?:[^"\\]|\\.)*)"', handle.read())
            except OSError:
                continue
            if match:
                candidates.append(re.sub(r"\\(.)", r"\1", match.group(1)))
        candidates.append(os.path.join(os.path.expanduser("~"), "Zotero"))
    for path in candidates:
        if os.path.isfile(os.path.join(path, "zotero.sqlite")):
            return path
    return ""


def connect(log: Callable[[str], None], writing: bool) -> Store:
    """The way to the user's library, or :class:`ZoteroError` saying what is in
    it. ``writing`` is whether the run means to change anything."""
    from medialib.lib import zoteroapi, zoterosql
    directory = data_dir()
    running = zoteroapi.running()
    if running is not None:
        api = zoteroapi.Api(running, directory, log)
        if writing:
            why = api.writable()
            if why:
                raise ZoteroError(why)
        return api
    if not directory:
        raise ZoteroError(
            "no Zotero is running at %s, and no zotero.sqlite was found: start "
            "Zotero, or name its data folder in the %s setting"
            % (settings.value(URL_VARIABLE), DATA_DIR_VARIABLE))
    return zoterosql.Database(directory, log)
