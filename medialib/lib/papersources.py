"""The catalogues a paper is looked up in: arXiv, Crossref, DataCite, OpenAlex
and Semantic Scholar.

An identifier goes to the one catalogue that issued it. A title can go to any
of the searchable ones, and goes first to whichever could be asked soonest
(:meth:`webqueue.Pacer.ready_in`): with several papers looked up side by side,
one catalogue's gap is spent asking another. Each site's pace is its row in
``medialib/config/sitepaces.tsv``, and no site is ever sent a second request
while the first is open, which is what arXiv and Crossref ask of a caller.

arXiv takes many identifiers in one request, so a run that knows its
identifiers ahead hands them over together (:meth:`Sources.warm`).

Answers are kept on disk for :data:`KEEP_DAYS`, so a second run over the same
papers asks nothing. A catalogue that says it is asked too often is waited for
once, as long as it says, and then left alone for the rest of the run.

What is sent is an identifier, or a title and the first author's name. Never
the file, and never its text.
"""

from __future__ import annotations

import hashlib
import html
import http.client
import json
import os
import re
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable
from typing import NamedTuple
from xml.etree import ElementTree

from medialib.lib import papers, safety, settings, webqueue
from medialib.lib.papers import Creator, Paper

__all__ = ["CONTACT_VARIABLE", "KEEP_DAYS", "Kept", "OPENALEX_KEY_VARIABLE",
           "SCHOLAR_KEY_VARIABLE", "SWITCH_VARIABLE", "Answer", "Sources",
           "enabled", "parse_arxiv", "parse_crossref", "parse_datacite",
           "parse_epmc", "parse_openalex", "parse_scholar"]

SWITCH_VARIABLE = "paperLookup"
CONTACT_VARIABLE = "paperContactEmail"
OPENALEX_KEY_VARIABLE = "openAlexApiKey"
SCHOLAR_KEY_VARIABLE = "semanticScholarApiKey"

KEEP_DAYS = 30

# The most identifiers one arXiv request carries.
_ARXIV_BATCH = 50

# The longest a catalogue's own "come back in" is waited out.
_LONGEST_WAIT = 60.0

# What a catalogue that failed without saying for how long is given.
_SHORT_WAIT = 5.0

_ARXIV = "https://export.arxiv.org/api/query"
_CROSSREF = "https://api.crossref.org/works"
_DATACITE = "https://api.datacite.org/dois"
_EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
_OPENALEX = "https://api.openalex.org/works"
_SCHOLAR = "https://api.semanticscholar.org/graph/v1/paper"
_UNPAYWALL = "https://api.unpaywall.org/v2"

_AGENT = "medialibrarian/0 (a personal paper library; paced and cached"


def enabled() -> bool:
    """Whether a run asks the catalogues at all: unless off."""
    return settings.switched_on(SWITCH_VARIABLE)


class Answer(NamedTuple):
    """One request's outcome. ``status`` is 0 where there was no answer."""
    status: int
    body: str = ""
    retry_after: float = 0.0


def _retry_after(headers: object) -> float:
    if headers is None or not hasattr(headers, "get"):
        return 0.0
    value = str(headers.get("Retry-After") or "").strip()
    return float(value) if value.isdigit() else 0.0


def _http_get(url: str, headers: dict[str, str]) -> Answer:
    """One GET using stdlib urllib with a 60s timeout."""
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            body = response.read().decode("utf-8", "replace")
            return Answer(response.status, body,
                          _retry_after(response.headers))
    except urllib.error.HTTPError as err:
        try:
            body = err.read().decode("utf-8", "replace")
        except (OSError, http.client.HTTPException):
            body = ""
        return Answer(err.code, body, _retry_after(err.headers))
    except (urllib.error.URLError, OSError, http.client.HTTPException):
        return Answer(0)


def _http_download(url: str, headers: dict[str, str], dest: str) -> Answer:
    """One GET streamed in 64KB chunks to ``dest`` with a 120s timeout."""
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            with open(dest, "wb") as out:
                while True:
                    chunk = response.read(65536)
                    if not chunk:
                        break
                    out.write(chunk)
            return Answer(response.status, "",
                          _retry_after(response.headers))
    except urllib.error.HTTPError as err:
        return Answer(err.code, "", _retry_after(err.headers))
    except (urllib.error.URLError, OSError, http.client.HTTPException):
        return Answer(0)


class Kept:
    """Answers kept on disk for :data:`KEEP_DAYS`, by what was asked."""

    def __init__(self, where: str) -> None:
        self.where = where

    def _path(self, question: str) -> str:
        return os.path.join(self.where, hashlib.sha1(
            question.encode("utf-8"), usedforsecurity=False).hexdigest()
            + ".txt")

    def get(self, question: str) -> str | None:
        path = self._path(question)
        try:
            if time.time() - os.path.getmtime(path) < KEEP_DAYS * 86400:
                with open(path, encoding="utf-8") as handle:
                    return handle.read()
        except OSError:
            pass
        return None

    def put(self, question: str, answer: str) -> None:
        """Keep an answer, whole or not at all: another run may be reading."""
        try:
            os.makedirs(self.where, exist_ok=True)
            handle, staged = tempfile.mkstemp(dir=self.where)
            with os.fdopen(handle, "w", encoding="utf-8") as out:
                out.write(answer)
            os.replace(staged, self._path(question))
        except OSError:
            pass


class Sources:
    """The catalogues, asked politely and remembered under ``where``."""

    def __init__(self, where: str, log: Callable[[str], None],
                 fetch: Callable[[str, dict[str, str]], Answer] | None = None,
                 pacer: webqueue.Pacer | None = None,
                 fetch_file: Callable[[str, dict[str, str], str],
                                      Answer] | None = None) -> None:
        self.kept = Kept(where)
        self.log = log
        self.fetch = fetch or _http_get
        self.fetch_file = fetch_file or _http_download
        self.pacer = pacer or webqueue.Pacer()
        self.contact = settings.value(CONTACT_VARIABLE).strip()
        self.openalex_key = settings.value(OPENALEX_KEY_VARIABLE).strip()
        self.scholar_key = settings.value(SCHOLAR_KEY_VARIABLE).strip()
        self._down: set[str] = set()
        self._open: dict[str, threading.Lock] = {}
        self._lock = threading.Lock()
        self._warm: dict[str, Paper] = {}

    # --- by identifier

    def warm(self, identifiers: Iterable[str]) -> None:
        """Ask arXiv for many papers at once, ahead of :meth:`arxiv`."""
        wanted = sorted({one for one in identifiers if one}
                        - set(self._warm))
        for start in range(0, len(wanted), _ARXIV_BATCH):
            if safety.abort_requested():
                return
            batch = wanted[start:start + _ARXIV_BATCH]
            body = self._get(_ARXIV, {"id_list": ",".join(batch),
                                      "max_results": str(len(batch))})
            for paper in parse_arxiv(body):
                self._warm[paper.arxiv] = paper

    def arxiv(self, identifier: str) -> Paper | None:
        if identifier not in self._warm:
            self.warm([identifier])
        return self._warm.get(identifier)

    def doi(self, doi: str) -> Paper | None:
        """The record of a DOI: Crossref's, or DataCite's for one of theirs."""
        path = urllib.parse.quote(doi, safe="")
        found = parse_crossref(_json(self._get(_CROSSREF + "/" + path, {}))
                               .get("message"))
        if found is None:
            found = parse_datacite(_json(self._get(_DATACITE + "/" + path, {}))
                                   .get("data"))
        return found

    def pmid(self, pmid: str) -> Paper | None:
        """The record of a PubMed ID from Europe PMC, enriched by DOI where
        available."""
        clean = re.sub(r"^pmid:\s*", "", (pmid or "").strip(),
                       flags=re.IGNORECASE)
        if not clean.isdigit():
            return None
        body = self._get(_EPMC, {
            "query": "EXT_ID:%s AND SRC:MED" % clean,
            "format": "json",
            "resultType": "core",
        })
        results = ((_json(body).get("resultList") or {}).get("result") or [])
        for entry in results:
            paper = parse_epmc(entry)
            if paper is not None:
                return self._whole(paper) if paper.doi else paper
        return None

    # --- by title

    def search(self, title: str, creators: list[Creator],
               fits: Callable[[Paper], bool]) -> Paper | None:
        """The record of ``title`` in the first catalogue that has one that
        ``fits``, the catalogues asked in the order they are free. Of several
        that fit, the one titled most like it: a project's papers share their
        authors and most of their words."""
        author = (creators[0].last or creators[0].first) if creators else ""
        left = [(_CROSSREF, self._crossref_search),
                (_OPENALEX, self._openalex_search),
                (_ARXIV, self._arxiv_search)]
        if self.scholar_key:
            left.append((_SCHOLAR, self._scholar_search))
        while left:
            left.sort(key=lambda one: self.pacer.ready_in(one[0]))
            _site, ask = left.pop(0)
            fitting = [paper for paper in ask(title, author) if fits(paper)]
            if fitting:
                return self._whole(max(fitting, key=lambda paper: papers.likeness(
                    paper.title, title)))
        return None

    def _whole(self, paper: Paper) -> Paper:
        """A search's hit as the catalogue that issued its identifier has it,
        which is the fuller record."""
        if paper.source in ("Crossref", "arXiv"):
            return paper
        full = None
        if paper.arxiv and (not paper.doi or "arxiv" in paper.doi.lower()):
            full = self.arxiv(paper.arxiv)
        elif paper.doi:
            full = self.doi(paper.doi)
        if full is None:
            return paper
        full.abstract = full.abstract or paper.abstract
        full.arxiv = full.arxiv or paper.arxiv
        full.tags = full.tags or paper.tags
        return full

    def _crossref_search(self, title: str, author: str) -> list[Paper]:
        query = {"query.bibliographic": title, "rows": "5"}
        if author:
            query["query.author"] = author
        listed = _json(self._get(_CROSSREF, query)).get("message") or {}
        return [paper for paper in map(parse_crossref,
                                       listed.get("items") or []) if paper]

    def _openalex_search(self, title: str, _author: str) -> list[Paper]:
        # A comma or a pipe in a filter's value is the filter's own syntax.
        words = " ".join(re.findall(r"[^\W_]+", title))
        listed = _json(self._get(_OPENALEX, {
            "filter": "title.search:" + words, "per-page": "5"}))
        return [paper for paper in map(parse_openalex,
                                       listed.get("results") or []) if paper]

    def _arxiv_search(self, title: str, _author: str) -> list[Paper]:
        words = " ".join(re.findall(r"[^\W_]+", title))
        return parse_arxiv(self._get(_ARXIV, {
            "search_query": 'ti:"%s"' % words, "max_results": "5"}))

    def _scholar_search(self, title: str, _author: str) -> list[Paper]:
        listed = _json(self._get(_SCHOLAR + "/search/match", {
            "query": title,
            "fields": "title,authors,year,publicationDate,externalIds,"
                      "venue,abstract"}))
        return [paper for paper in map(parse_scholar,
                                       listed.get("data") or []) if paper]

    def published(self, preprint: Paper) -> Paper | None:
        """The published version of a preprint: the one its own record names,
        else a Crossref record of the same title and first author that is no
        preprint itself."""
        if preprint.published_doi:
            found = self.doi(preprint.published_doi)
            if found is not None and not found.preprint:
                return found
        author = (preprint.creators[0].last if preprint.creators else "")
        for found in self._crossref_search(preprint.title, author):
            if (not found.preprint and found.item_type in (
                    "journalArticle", "conferencePaper", "bookSection")
                    and papers.folded(found.title)
                    == papers.folded(preprint.title)
                    and preprint.creators and found.creators
                    and papers.same_authors(preprint.creators,
                                            found.creators)):
                return found
        return None

    def openalex(self, query: dict[str, str]) -> dict:
        """One OpenAlex works query, paced and cached."""
        return _json(self._get(_OPENALEX, query))

    def unpaywall_pdf_urls(self, doi: str) -> tuple[str, ...]:
        """Open-access PDF URLs for ``doi`` from Unpaywall, requiring a
        configured contact email."""
        clean = (doi or "").strip()
        if not clean or not self.contact:
            return ()
        path = urllib.parse.quote(clean, safe="")
        data = _json(self._get(_UNPAYWALL + "/" + path,
                               {"email": self.contact}))
        urls: list[str] = []

        def add(value: object) -> None:
            text = str(value or "").strip()
            if text.startswith(("https://", "http://")) and text not in urls:
                urls.append(text)

        best = data.get("best_oa_location")
        if isinstance(best, dict):
            add(best.get("url_for_pdf"))
        for loc in data.get("oa_locations") or ():
            if isinstance(loc, dict):
                add(loc.get("url_for_pdf"))
        return tuple(urls)

    def oa_pdf_urls(self, paper: Paper) -> tuple[str, ...]:
        """Candidate open-access PDF URLs for ``paper``, most reliable first."""
        urls: list[str] = []

        def add(value: object) -> None:
            text = str(value or "").strip()
            if text.startswith(("https://", "http://")) and text not in urls:
                urls.append(text)

        if paper.arxiv:
            add("https://arxiv.org/pdf/%s.pdf" % paper.arxiv)
        doi = paper.doi or (
            "10.48550/arXiv." + paper.arxiv if paper.arxiv else "")
        if doi:
            data = self.openalex({
                "filter": "doi:" + doi.lower(),
                "per-page": "1",
                "select": "best_oa_location,locations",
            })
            results = data.get("results") or ()
            if results and isinstance(results[0], dict):
                work = results[0]
                best = work.get("best_oa_location")
                if isinstance(best, dict):
                    add(best.get("pdf_url"))
                for loc in work.get("locations") or ():
                    if isinstance(loc, dict):
                        add(loc.get("pdf_url"))
        if paper.doi and self.contact:
            for url in self.unpaywall_pdf_urls(paper.doi):
                add(url)
        return tuple(urls)

    def download_pdf(self, url: str, dest: str) -> bool:
        """Download a PDF at ``url`` to ``dest``, paced and verified to start
        with the PDF header."""
        if not url.startswith(("https://", "http://")):
            return False
        host = webqueue.host_of(url)
        with self._lock:
            turn = self._open.setdefault(host, threading.Lock())
        headers = {"User-Agent": _AGENT + (
            "; mailto:%s)" % self.contact if self.contact else ")")}
        folder = os.path.dirname(dest) or "."
        os.makedirs(folder, exist_ok=True)
        handle, staged = tempfile.mkstemp(dir=folder, suffix=".part")
        os.close(handle)
        try:
            with turn:
                if (host in self._down or safety.abort_requested()
                        or self.pacer.ready_in(url) > _LONGEST_WAIT):
                    return False
                self.pacer.wait(url)
                answer = self.fetch_file(url, headers, staged)
            if answer.status == 429:
                webqueue.complained(url, answer.retry_after, why="HTTP 429")
                return False
            if answer.status != 200:
                return False
            webqueue.answered(url)
            with open(staged, "rb") as check:
                if check.read(5) != b"%PDF-":
                    return False
            os.replace(staged, dest)
            return True
        except OSError:
            return False
        finally:
            try:
                if os.path.exists(staged):
                    os.remove(staged)
            except OSError:
                pass

    # --- the one way out

    def _get(self, url: str, query: dict[str, str]) -> str:
        """The body of one request, from disk where it is fresh, or ""."""
        address = url + ("?" + urllib.parse.urlencode(query) if query else "")
        known = self.kept.get(address)
        if known is not None:
            return known
        host = webqueue.host_of(url)
        with self._lock:
            turn = self._open.setdefault(host, threading.Lock())
        with turn:
            if host in self._down or safety.abort_requested():
                return ""
            answer = self._ask(url, address, host)
        # "No such paper" is an answer and is kept like one.
        if answer.status not in (200, 404):
            return ""
        body = answer.body if answer.status == 200 else ""
        self.kept.put(address, body)
        return body

    def _ask(self, url: str, address: str, host: str) -> Answer:
        headers = {"User-Agent": _AGENT + (
            "; mailto:%s)" % self.contact if self.contact else ")")}
        if url.startswith(_SCHOLAR) and self.scholar_key:
            headers["x-api-key"] = self.scholar_key
        if url.startswith(_OPENALEX) and self.openalex_key:
            address += ("&" if "?" in address else "?") + (
                urllib.parse.urlencode({"api_key": self.openalex_key}))
        answer = Answer(0)
        for _attempt in range(2):
            # Another run may have been told to stay away for longer.
            if self.pacer.ready_in(url) > _LONGEST_WAIT:
                answer = Answer(429)
                break
            try:
                self.pacer.wait(url)
            except webqueue.SiteResting:
                answer = Answer(429)
                break
            answer = self.fetch(address, headers)
            if answer.status not in (0, 429, 500, 502, 503, 504):
                webqueue.answered(url)
                return answer
            if answer.status == 429:
                webqueue.complained(url, answer.retry_after or _SHORT_WAIT,
                                    why="HTTP 429")
            else:
                webqueue.rest(url, answer.retry_after or _SHORT_WAIT)
        self._down.add(host)
        self.log("%s %s: it is not asked again this run" % (
            host, "asks for fewer requests" if answer.status == 429
            else "does not answer"))
        return answer


# --- reading the answers --------------------------------------------------------

def _json(body: str) -> dict:
    try:
        data = json.loads(body) if body else {}
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def _plain(text: object) -> str:
    """A catalogue's text without its markup: JATS tags, entities, and the
    line breaks of whoever typed it."""
    bare = re.sub(r"</?[a-zA-Z][^<>]*>", " ", str(text or ""))
    return " ".join(html.unescape(html.unescape(bare)).split())


def _split_name(name: str) -> Creator:
    """A name written in one piece: the last word is the family name, with the
    particles in front of it."""
    if "," in name:
        last, _, first = name.partition(",")
        return Creator(first.strip(), last.strip())
    words = name.split()
    if len(words) < 2:
        return Creator("", name.strip())
    at = len(words) - 1
    while at > 1 and words[at - 1].lower() in (
            "van", "von", "de", "der", "den", "di", "da", "del", "la", "le",
            "du", "ten", "ter", "dos", "bin", "al"):
        at -= 1
    return Creator(" ".join(words[:at]), " ".join(words[at:]))


_ATOM = "{http://www.w3.org/2005/Atom}"
_ARXIV_NS = "{http://arxiv.org/schemas/atom}"


def parse_arxiv(body: str) -> list[Paper]:
    """The papers of an arXiv answer. The date is the newest version's."""
    try:
        root = ElementTree.fromstring(body) if body else None
    except ElementTree.ParseError:
        return []
    found = []
    for entry in root.iter(_ATOM + "entry") if root is not None else ():
        def text(tag: str, entry=entry) -> str:
            return " ".join((entry.findtext(tag) or "").split())
        address = text(_ATOM + "id")
        match = re.search(r"/abs/(.+?)(?:v(\d+))?$", address)
        if not match:
            continue
        identifier = match.group(1)
        primary = entry.find(_ARXIV_NS + "primary_category")
        category = primary.get("term", "") if primary is not None else ""
        found.append(Paper(
            title=text(_ATOM + "title"),
            creators=[_split_name(" ".join(name.split())) for name in (
                node.findtext(_ATOM + "name") or ""
                for node in entry.iter(_ATOM + "author")) if name.strip()],
            date=text(_ATOM + "updated")[:10], item_type="preprint",
            doi="10.48550/arXiv." + identifier, arxiv=identifier,
            abstract=text(_ATOM + "summary"),
            url="http://arxiv.org/abs/" + identifier,
            fields={"repository": "arXiv", "archiveID": "arXiv:" + identifier,
                    "libraryCatalog": "arXiv.org",
                    "extra": "arXiv:%s%s" % (identifier, " [%s]" % category
                                             if category else "")},
            published_doi=papers.normal_doi(text(_ARXIV_NS + "doi")),
            version=int(match.group(2) or 0), source="arXiv"))
    return found


_CROSSREF_TYPES = {
    "journal-article": "journalArticle", "proceedings-article":
    "conferencePaper", "book-chapter": "bookSection", "book-section":
    "bookSection", "book-part": "bookSection", "posted-content": "preprint",
    "book": "book", "monograph": "book", "edited-book": "book",
    "reference-book": "book", "proceedings": "book", "report": "report",
    "report-component": "report", "dissertation": "thesis"}


def _first_of_january(date: str) -> str:
    """A date without the day catalogues write where they know the year."""
    return date[:4] if date.endswith("-01-01") else date


def _in_small_letters(creator: Creator) -> Creator:
    """A name an old record has in capitals. A group's, which has no first
    name, may be an abbreviation and is left."""
    first, last = creator
    if not first or len(last) < 4 or not last.isupper():
        return creator
    return Creator(first.title() if len(first) > 3 and first.isupper()
                   else first, last.title())


def parse_crossref(work: object) -> Paper | None:
    if not isinstance(work, dict) or not work.get("title"):
        return None
    kind = _CROSSREF_TYPES.get(work.get("type", ""), "document")
    title = _plain(work["title"][0])
    subtitle = _plain((work.get("subtitle") or [""])[0])
    if subtitle and papers.folded(subtitle) not in papers.folded(title):
        title += ": " + subtitle
    creators = [_in_small_letters(Creator(_plain(one.get("given")), _plain(
        one.get("family") or one.get("name"))))
        for one in work.get("author") or [] if isinstance(one, dict)
        and (one.get("family") or one.get("name"))]
    date = ""
    for name in ("published-print", "issued", "published-online"):
        parts = ((work.get(name) or {}).get("date-parts") or [[]])[0]
        if parts and parts[0]:
            date = _first_of_january(
                papers.iso_date("-".join(str(part) for part in parts)))
            break
    doi = str(work.get("DOI") or "").lower()
    venue = _plain((work.get("container-title") or [""])[0])
    if not date and kind == "conferencePaper":
        # Old proceedings often have no date of their own.
        year = re.search(r"\b(?:19|20)\d\d\b", venue)
        date = year.group() if year else ""
    fields = {"libraryCatalog": "DOI.org (Crossref)",
              "pages": _plain(work.get("page")),
              "volume": _plain(work.get("volume")),
              "issue": _plain(work.get("issue")),
              "ISSN": ", ".join(work.get("ISSN") or []),
              "ISBN": " ".join(work.get("ISBN") or []),
              "place": _plain(work.get("publisher-location"))}
    publisher = _plain(work.get("publisher"))
    if kind == "journalArticle":
        fields["publicationTitle"] = venue
        fields["journalAbbreviation"] = _plain(
            (work.get("short-container-title") or [""])[0])
    elif kind == "conferencePaper":
        fields.update(proceedingsTitle=venue, publisher=publisher,
                      conferenceName=_plain((work.get("event") or {})
                                            .get("name")))
    elif kind == "bookSection":
        fields.update(bookTitle=venue, publisher=publisher)
    elif kind == "preprint":
        fields["repository"] = _plain(
            ((work.get("institution") or [{}])[0]).get("name")) or publisher
    elif kind == "report":
        fields["institution"] = publisher
    elif kind == "thesis":
        fields["university"] = publisher
    else:
        fields["publisher"] = publisher
    relation = (work.get("relation") or {}).get("is-preprint-of") or []
    tags: list[str] = []
    for one in work.get("subject") or ():
        label = _plain(one)
        if label and label not in tags:
            tags.append(label)
            if len(tags) >= 5:
                break
    return Paper(
        title=title, creators=creators, date=date, item_type=kind, doi=doi,
        abstract=re.sub(r"^(abstract|summary)[.:]?\s+(?=\S)", "",
                        _plain(work.get("abstract")), flags=re.IGNORECASE),
        url="https://doi.org/" + doi, language=str(work.get("language") or ""),
        fields={name: value for name, value in fields.items() if value},
        published_doi=next((papers.normal_doi(one.get("id", ""))
                            for one in relation if isinstance(one, dict)), ""),
        retracted=any(one.get("type") in ("retraction", "withdrawal")
                      for one in work.get("updated-by") or []
                      if isinstance(one, dict)),
        source="Crossref", tags=tags)


_DATACITE_TYPES = {"preprint": "preprint", "journalarticle": "journalArticle",
                   "conferencepaper": "conferencePaper", "report": "report",
                   "dissertation": "thesis", "book": "book",
                   "bookchapter": "bookSection", "text": "document"}


def parse_datacite(data: object) -> Paper | None:
    work = data.get("attributes") if isinstance(data, dict) else None
    if not isinstance(work, dict) or not work.get("titles"):
        return None
    doi = str(work.get("doi") or "").lower()
    kind = _DATACITE_TYPES.get(str((work.get("types") or {}).get(
        "resourceTypeGeneral") or "").lower(), "document")
    publisher = work.get("publisher")
    if isinstance(publisher, dict):
        publisher = publisher.get("name")
    dates = {one.get("dateType"): str(one.get("date") or "")
             for one in work.get("dates") or [] if isinstance(one, dict)}
    creators = [Creator(_plain(one.get("givenName")), _plain(
        one.get("familyName"))) if one.get("familyName")
        else _split_name(_plain(one.get("name")))
        if one.get("nameType") != "Organizational"
        else Creator("", _plain(one.get("name")))
        for one in work.get("creators") or [] if isinstance(one, dict)]
    fields = {"libraryCatalog": "DOI.org (Datacite)"}
    fields[{"preprint": "repository", "report": "institution", "thesis":
            "university", "journalArticle": "publicationTitle"}.get(
                kind, "publisher")] = _plain(publisher)
    return Paper(
        title=_plain(work["titles"][0].get("title")), creators=creators,
        date=papers.iso_date(dates.get("Issued", ""))
        or papers.iso_date(str(work.get("publicationYear") or "")),
        item_type=kind, doi=doi, arxiv=papers.normal_arxiv(doi)
        if "arxiv" in doi else "",
        abstract=next((_plain(one.get("description"))
                       for one in work.get("descriptions") or []
                       if one.get("descriptionType") == "Abstract"), ""),
        url=str(work.get("url") or "https://doi.org/" + doi),
        language=str(work.get("language") or ""), fields=fields,
        source="DataCite")


_OPENALEX_TYPES = {"article": "journalArticle", "conference-paper":
                   "conferencePaper", "preprint": "preprint", "book": "book",
                   "book-chapter": "bookSection", "dissertation": "thesis",
                   "report": "report"}


def _uninverted(index: object) -> str:
    """OpenAlex gives an abstract as the places each word stands at."""
    if not isinstance(index, dict):
        return ""
    placed = sorted((place, word) for word, places in index.items()
                    for place in places)
    return " ".join(word for _place, word in placed)


def parse_openalex(work: object) -> Paper | None:
    if not isinstance(work, dict) or not work.get("title"):
        return None
    ids = work.get("ids") or {}
    doi = papers.normal_doi(str(work.get("doi") or ""))
    arxiv = papers.normal_arxiv(str(ids.get("arxiv") or "")) or (
        papers.normal_arxiv(doi) if "arxiv" in doi else "")
    kind = _OPENALEX_TYPES.get(str(work.get("type")), "document")
    if "arxiv" in doi:
        # The DOI is the preprint's whatever the work has become since.
        kind, doi = "preprint", "10.48550/arXiv." + arxiv
    place = work.get("primary_location") or {}
    venue = _plain((place.get("source") or {}).get("display_name"))
    fields = {"libraryCatalog": "OpenAlex"}
    name = {"journalArticle": "publicationTitle", "conferencePaper":
            "proceedingsTitle", "bookSection": "bookTitle",
            "preprint": "repository"}.get(kind)
    # Where a copy is kept is not where the paper came out.
    if name and venue and (kind == "preprint" or (
            place.get("source") or {}).get("type") != "repository"):
        fields[name] = venue
    tags: list[str] = []
    for one in work.get("topics") or work.get("concepts") or ():
        if not isinstance(one, dict):
            continue
        label = _plain(one.get("display_name"))
        if label and label not in tags:
            tags.append(label)
            if len(tags) >= 5:
                break
    return Paper(
        title=_plain(work["title"]),
        creators=[_split_name(_plain((one.get("author") or {})
                                     .get("display_name")))
                  for one in work.get("authorships") or []],
        date=_first_of_january(papers.iso_date(str(
            work.get("publication_date") or ""))),
        item_type=kind, doi=doi, arxiv=arxiv,
        abstract=_plain(_uninverted(work.get("abstract_inverted_index"))),
        url=str(place.get("landing_page_url") or ""),
        language=str(work.get("language") or ""), fields=fields,
        retracted=bool(work.get("is_retracted")), source="OpenAlex",
        tags=tags)


def parse_epmc(work: object) -> Paper | None:
    """One paper record from Europe PMC's search API."""
    if not isinstance(work, dict) or not work.get("title"):
        return None
    author_list = work.get("authorList")
    raw_authors = (author_list.get("author")
                   if isinstance(author_list, dict) else None) or []
    creators: list[Creator] = []
    for one in raw_authors:
        if not isinstance(one, dict):
            continue
        if one.get("lastName"):
            creators.append(_in_small_letters(Creator(
                _plain(one.get("firstName")), _plain(one.get("lastName")))))
        elif one.get("collectiveName"):
            creators.append(Creator("", _plain(one.get("collectiveName"))))
        elif one.get("fullName"):
            creators.append(_split_name(_plain(one.get("fullName"))))
    pub_type = str(work.get("pubType") or "").lower()
    if "preprint" in pub_type:
        kind = "preprint"
    elif "book" in pub_type:
        kind = "book"
    elif "thesis" in pub_type or "dissertation" in pub_type:
        kind = "thesis"
    elif "conference" in pub_type or "proceeding" in pub_type:
        kind = "conferencePaper"
    elif "report" in pub_type:
        kind = "report"
    else:
        kind = "journalArticle"
    doi = papers.normal_doi(str(work.get("doi") or ""))
    date = _first_of_january(papers.iso_date(str(
        work.get("firstPublicationDate") or work.get("pubYear") or "")))
    pmid = str(work.get("pmid") or "").strip()
    pmcid = str(work.get("pmcid") or "").strip()
    extra_parts = []
    if pmid:
        extra_parts.append("PMID: " + pmid)
    if pmcid:
        extra_parts.append("PMCID: " + pmcid)
    venue = _plain(work.get("journalTitle"))
    fields: dict[str, str] = {
        "libraryCatalog": "Europe PMC",
        "pages": _plain(work.get("pageInfo")),
        "volume": _plain(work.get("journalVolume")),
        "issue": _plain(work.get("issue")),
        "extra": "\n".join(extra_parts),
    }
    if venue:
        venue_key = {"preprint": "repository",
                     "conferencePaper": "proceedingsTitle"}.get(
            kind, "publicationTitle")
        fields[venue_key] = venue
    url = ("https://doi.org/" + doi if doi
           else ("https://europepmc.org/article/MED/" + pmid if pmid else ""))
    return Paper(
        title=_plain(work["title"]), creators=creators, date=date,
        item_type=kind, doi=doi,
        abstract=_plain(work.get("abstractText")), url=url,
        fields={name: value for name, value in fields.items() if value},
        source="Europe PMC")


def parse_scholar(work: object) -> Paper | None:
    if not isinstance(work, dict) or not work.get("title"):
        return None
    ids = work.get("externalIds") or {}
    arxiv = papers.normal_arxiv(str(ids.get("ArXiv") or ""))
    doi = papers.normal_doi(str(ids.get("DOI") or ""))
    fields = {"libraryCatalog": "Semantic Scholar"}
    venue = _plain(work.get("venue"))
    if venue and not arxiv:
        fields["publicationTitle"] = venue
    return Paper(
        title=_plain(work["title"]),
        creators=[_split_name(_plain(one.get("name")))
                  for one in work.get("authors") or []],
        date=papers.iso_date(str(work.get("publicationDate")
                                 or work.get("year") or "")),
        item_type="preprint" if arxiv and (not doi or "arxiv" in doi)
        else "journalArticle", doi=doi, arxiv=arxiv,
        abstract=_plain(work.get("abstract")), fields=fields,
        source="Semantic Scholar")
