"""Citation-graph discovery for ``ingest-papers``: find the papers most
connected to a Zotero library (or one of its collections) as prerequisites
(cited by many of its papers) or follow-ups (citing many of its papers), and
download their open-access PDFs.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from medialib.lib import papers, papersources, safety
from medialib.lib.papers import Paper
from medialib.lib.zotero import Item, Library

__all__ = ["Candidate", "discover", "download", "pdf_urls_of", "seed_items"]

# Fields needed from OpenAlex for graph edges, paper matching and OA PDFs.
_SELECT = (
    "id,doi,ids,title,publication_date,type,authorships,primary_location,"
    "best_oa_location,locations,referenced_works,cited_by_count,is_retracted"
)

_DOI_BATCH = 40
_ID_BATCH = 40
_CITES_BATCH = 20
_TITLE_SEARCH_CAP = 40


@dataclass(frozen=True)
class Candidate:
    """One paper outside the library that connects to its citation graph."""
    work_id: str
    paper: Paper
    cited_by_seeds: int = 0
    cites_seeds: int = 0
    cited_by_count: int = 0
    pdf_urls: tuple[str, ...] = ()

    @property
    def connections(self) -> int:
        return self.cited_by_seeds + self.cites_seeds

    def reason(self) -> str:
        parts = []
        if self.cited_by_seeds:
            parts.append("cited by %d" % self.cited_by_seeds)
        if self.cites_seeds:
            parts.append("cites %d" % self.cites_seeds)
        return ", ".join(parts)


def _short_id(value: object) -> str:
    text = str(value or "").strip()
    if "/" in text:
        text = text.rsplit("/", 1)[-1]
    return text if re.fullmatch(r"W\d+", text) else ""


def seed_items(library: Library,
               collection: str = "") -> tuple[list[Item], str]:
    """The items whose citation graph is searched: those in ``collection`` (and
    its subcollections) where that collection exists in ``library``, else the
    whole library."""
    wanted = collection.strip()
    if wanted and library.collections:
        folded = wanted.casefold()
        paths = library.collection_paths()
        roots = {key for key, path in paths.items()
                 if path.casefold() == folded}
        if not roots:
            roots = {one.key for one in library.collections
                     if one.name.casefold() == folded}
        if roots:
            keys = set(roots)
            grew = True
            while grew:
                grew = False
                for one in library.collections:
                    if one.parent in keys and one.key not in keys:
                        keys.add(one.key)
                        grew = True
            items = [item for item in library.items
                     if any(key in keys for key in item.collections)]
            label = '"%s"' % wanted
            return items, label
    return list(library.items), "the library"


def pdf_urls_of(work: dict, paper: Paper) -> tuple[str, ...]:
    """Candidate open-access PDF addresses for ``work``, most reliable first."""
    urls: list[str] = []

    def add(url: object) -> None:
        text = str(url or "").strip()
        if text.startswith(("https://", "http://")) and text not in urls:
            urls.append(text)

    if paper.arxiv:
        add("https://arxiv.org/pdf/%s.pdf" % paper.arxiv)
    best = work.get("best_oa_location")
    if isinstance(best, dict):
        add(best.get("pdf_url"))
    for loc in work.get("locations") or ():
        if isinstance(loc, dict):
            add(loc.get("pdf_url"))
    return tuple(urls)


def _resolve_seeds(seeds: Sequence[Item], sources: papersources.Sources
                   ) -> list[dict]:
    """OpenAlex work records for ``seeds``, by batched DOI/arXiv first, then
    by title for items with no identifier."""
    dois: list[str] = []
    seen_dois: set[str] = set()
    by_title: list[Item] = []
    for item in seeds:
        doi = item.doi or ("10.48550/arXiv." + item.arxiv if item.arxiv else "")
        if doi:
            low = doi.lower()
            if low not in seen_dois:
                seen_dois.add(low)
                dois.append(low)
        elif item.title:
            by_title.append(item)

    found: dict[str, dict] = {}
    for start in range(0, len(dois), _DOI_BATCH):
        if safety.abort_requested():
            break
        batch = dois[start:start + _DOI_BATCH]
        data = sources.openalex({
            "filter": "doi:" + "|".join(batch),
            "per-page": "50",
            "select": _SELECT,
        })
        for work in data.get("results") or ():
            wid = _short_id(work.get("id"))
            if wid:
                found[wid] = work

    for item in by_title[:_TITLE_SEARCH_CAP]:
        if safety.abort_requested():
            break
        words = " ".join(re.findall(r"[^\W_]+", item.title))
        if not words:
            continue
        data = sources.openalex({
            "filter": "title.search:" + words,
            "per-page": "3",
            "select": _SELECT,
        })
        for work in data.get("results") or ():
            paper = papersources.parse_openalex(work)
            if paper is None or not papers.same_title(paper.title, item.title):
                continue
            if (item.creators and paper.creators
                    and not papers.same_authors(item.creators, paper.creators)):
                continue
            wid = _short_id(work.get("id"))
            if wid:
                found[wid] = work
            break
    return list(found.values())


def discover(library: Library, sources: papersources.Sources, limit: int, *,
             collection: str = "",
             log: Callable[[str], None] = lambda _s: None) -> list[Candidate]:
    """Papers outside ``library`` ranked by how many direct citation links they
    share with ``collection`` (or the whole library): both prerequisites cited
    by the seeds and follow-ups citing them."""
    if limit <= 0:
        return []
    seeds, scope = seed_items(library, collection)
    if not seeds:
        log("No items in %s to build a citation graph from." % scope)
        return []
    log("Building citation graph from %d item(s) in %s" % (len(seeds), scope))

    resolved = _resolve_seeds(seeds, sources)
    seed_ids = {_short_id(work.get("id")) for work in resolved}
    seed_ids.discard("")
    if not seed_ids:
        log("None of the items in %s were found in OpenAlex." % scope)
        return []
    log("Resolved %d of %d seed item(s) in OpenAlex" % (
        len(seed_ids), len(seeds)))

    cited_by_seeds: dict[str, int] = {}
    for work in resolved:
        refs = {_short_id(ref) for ref in work.get("referenced_works") or ()}
        refs.discard("")
        for wid in refs - seed_ids:
            cited_by_seeds[wid] = cited_by_seeds.get(wid, 0) + 1

    cites_seeds: dict[str, int] = {}
    works: dict[str, dict] = {}
    ordered_seeds = sorted(seed_ids)
    for start in range(0, len(ordered_seeds), _CITES_BATCH):
        if safety.abort_requested():
            break
        batch = ordered_seeds[start:start + _CITES_BATCH]
        data = sources.openalex({
            "filter": "cites:" + "|".join(batch),
            "sort": "cited_by_count:desc",
            "per-page": "100",
            "select": _SELECT,
        })
        for work in data.get("results") or ():
            wid = _short_id(work.get("id"))
            if not wid or wid in seed_ids:
                continue
            refs = {_short_id(ref) for ref in work.get("referenced_works") or ()}
            overlap = len(refs & seed_ids)
            cites_seeds[wid] = max(cites_seeds.get(wid, 0), max(overlap, 1))
            works[wid] = work

    all_ids = (set(cited_by_seeds) | set(cites_seeds)) - seed_ids
    ranked_ids = sorted(
        all_ids,
        key=lambda wid: (
            -(cited_by_seeds.get(wid, 0) + cites_seeds.get(wid, 0)),
            -int((works.get(wid) or {}).get("cited_by_count") or 0),
            wid,
        ),
    )

    # Hydrate enough top prerequisite works to survive filtering out items
    # already in Zotero or without open-access PDFs.
    hydrate_cap = max(limit * 6, 50)
    to_fetch = [wid for wid in ranked_ids if wid not in works][:hydrate_cap]
    for start in range(0, len(to_fetch), _ID_BATCH):
        if safety.abort_requested():
            break
        batch = to_fetch[start:start + _ID_BATCH]
        data = sources.openalex({
            "filter": "openalex:" + "|".join(batch),
            "per-page": "50",
            "select": _SELECT,
        })
        for work in data.get("results") or ():
            wid = _short_id(work.get("id"))
            if wid:
                works[wid] = work

    candidates: list[Candidate] = []
    for wid in ranked_ids:
        hydrated = works.get(wid)
        if hydrated is None:
            continue
        paper = papersources.parse_openalex(hydrated)
        if paper is None or paper.retracted or library.find(paper) is not None:
            continue
        candidates.append(Candidate(
            work_id=wid,
            paper=paper,
            cited_by_seeds=cited_by_seeds.get(wid, 0),
            cites_seeds=cites_seeds.get(wid, 0),
            cited_by_count=int(hydrated.get("cited_by_count") or 0),
            pdf_urls=pdf_urls_of(hydrated, paper),
        ))
    candidates.sort(key=lambda c: (-c.connections, -c.cited_by_count, c.work_id))
    return candidates


def _unique_dest(folder: str, candidate: Candidate) -> str:
    name = papers.file_name(
        candidate.paper.title, candidate.paper.creators, candidate.paper.date)
    if not name:
        name = candidate.work_id + ".pdf"
    dest = os.path.join(folder, name)
    if not os.path.exists(dest):
        return dest
    stem, ext = os.path.splitext(name)
    return os.path.join(folder, "%s (%s)%s" % (stem, candidate.work_id, ext))


def download(candidates: Sequence[Candidate], folder: str,
             sources: papersources.Sources, limit: int, *,
             writing: bool,
             log: Callable[[str], None] = lambda _s: None
             ) -> list[tuple[Candidate, str]]:
    """Download up to ``limit`` open-access PDFs from ``candidates`` into
    ``folder`` (or only report them when ``writing`` is False)."""
    picked: list[tuple[Candidate, str]] = []
    for candidate in candidates:
        if len(picked) >= limit or safety.abort_requested():
            break
        urls = candidate.pdf_urls
        if not urls and not candidate.paper.doi:
            continue
        dest = _unique_dest(folder, candidate)
        name = os.path.basename(dest)
        if not writing:
            if not urls and candidate.paper.doi:
                urls = sources.unpaywall_pdf_urls(candidate.paper.doi)
            if not urls:
                continue
            log("  would download: %s (%s)" % (name, candidate.reason()))
            picked.append((candidate, dest))
            continue
        tried: set[str] = set()
        got = False
        for url in urls:
            if safety.abort_requested():
                break
            tried.add(url)
            if sources.download_pdf(url, dest):
                log("  downloaded: %s (%s)" % (name, candidate.reason()))
                picked.append((candidate, dest))
                got = True
                break
        if not got and not safety.abort_requested() and candidate.paper.doi:
            for url in sources.unpaywall_pdf_urls(candidate.paper.doi):
                if url in tried:
                    continue
                if safety.abort_requested():
                    break
                tried.add(url)
                if sources.download_pdf(url, dest):
                    log("  downloaded: %s (%s)" % (name, candidate.reason()))
                    picked.append((candidate, dest))
                    break
    return picked
