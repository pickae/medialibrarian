"""What a paper's PDF says about itself: its identifiers, its title, which
revision it is, and whether its pages are digital or scanned.

Read with poppler, from the first pages only. An identifier is a CANDIDATE:
the first page of a paper may print the DOI of the issue, or of something it
cites, so whoever looks one up holds the answer against the page
(:func:`papers.on_page`).

Whether a file looks like a paper at all (:attr:`Facts.paperlike`) is asked
before anything about it goes online. A folder of downloads holds invoices
and letters too, and their first line is nobody's business but the user's.
"""

from __future__ import annotations

import hashlib
import os
import re
import statistics
import subprocess
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import NamedTuple
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree

from medialib.lib import papers, pdfprobe, toolcapture
from medialib.lib.papers import Edition, Kind

__all__ = ["OPENING_PAGES", "Facts", "Line", "cited_places", "link_to", "md5_of",
           "ocr", "pictures", "read"]

# How many pages are read for clues: a cover sheet a repository put in front,
# the title page, and the one after it.
OPENING_PAGES = 3

# How many pages are looked at to tell a scan from a digital file.
_SAMPLED_PAGES = 6

# A page with fewer letters than this has no text worth the name.
_LETTERS_A_PAGE = 100

# The stamp arXiv prints up the side of the first page.
_STAMP = re.compile(
    r"arXiv:\s*(?P<id>\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Z]{2})?/\d{7})"
    r"v(?P<version>\d+)(?:\s*\[[\w.-]+\])?"
    r"(?:\s+(?P<date>\d{1,2}\s+[A-Z][a-z]{2}\s+\d{4}))?")

_PAPER_WORDS = re.compile(
    r"\b(abstract|introduction|references|bibliography|keywords|"
    r"acknowledge?ments|theorem|lemma|proceedings|journal|university|"
    r"universit[éà]|universiteit|universität|department of|r[ée]sum[ée]|"
    r"zusammenfassung|doi|arxiv|issn|preprint|technical report|et al)\b",
    re.IGNORECASE)

# A CV names universities and journals as a paper does, and is the one document
# of that kind whose first line is a person.
_NOT_A_PAPER = re.compile(r"\bcurriculum\s+vit(?:ae|æ)\b|\bcv\b", re.IGNORECASE)

# How much of a text is its heading.
_HEADING = 300

# How far two lines of one print may differ: OCR measures the letters of a
# line, which are taller where it has capitals.
_SAME_PRINT = 0.15

# The share of the longer words that have to be words, below which a text is
# what a font without a character map comes out as: such PDFs stay under a
# twentieth, and the most broken readable one reaches a third.
_LEGIBLE = 0.2

# What a program writes where a title should be.
_NO_TITLE = re.compile(r"^(microsoft word|untitled|title|paper|main|layout|"
                       r"slide|presentation|arxiv)\b|\.(docx?|dvi|tex|pdf|indd|rtf|"
                       r"ps|qxd)\s*$", re.IGNORECASE)


# Where the links of any reference list go: they say nothing of where the paper
# itself is from.
_CATALOGUES = ("doi.org", "arxiv.org", "handle.net", "ams.org", "zbmath.org",
               "jstor.org", "numdam.org", "nih.gov", "semanticscholar.org",
               "google.com", "wikipedia.org", "orcid.org", "creativecommons.org")

# The places a paper links to most, and the links of each, that are told on.
_PLACES = 2
_LINKS_A_PLACE = 4

# A title with fewer letters is part of too many addresses.
_TITLE_LETTERS = 15


class Line(NamedTuple):
    """One printed line: how far down the page, how large, and what it says."""
    top: float
    size: float
    text: str


@dataclass
class Facts:
    """What one PDF says. ``text`` is its opening pages', and empty where they
    have none that can be read. ``stated`` and ``author`` are the title and the
    author its metadata names, where those pages carry them too, and ``links``
    the web addresses it can be clicked through to. ``address`` is not the
    PDF's to say: the web page the user, or another PDF, gives for it."""
    path: str
    pages: int = 0
    text: str = ""
    kind: Kind = Kind.UNKNOWN
    titles: list[str] = field(default_factory=list)
    dois: list[str] = field(default_factory=list)
    arxiv: str = ""
    edition: Edition = Edition()
    paperlike: bool = False
    stated: str = ""
    author: str = ""
    links: list[str] = field(default_factory=list)
    address: str = ""


def _run(argv: list[str]) -> str:
    """A poppler tool's output, or "" where it failed: a PDF it cannot read is
    one that says nothing."""
    try:
        done = subprocess.run(argv, stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, timeout=120)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return done.stdout.decode("utf-8", "replace") if done.returncode == 0 else ""


def _watched(argv: list[str]) -> str:
    """Run a tool with failures recorded in the error log, and return its
    stdout (or "" on failure)."""
    try:
        done = toolcapture.watched(argv, announce=False,
                                   stdin=subprocess.DEVNULL,
                                   stdout=subprocess.PIPE, timeout=120)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    if done.returncode != 0 or not done.stdout:
        return ""
    return done.stdout.decode("utf-8", "replace")


def md5_of(path: str) -> str:
    """The MD5 of a file, which is what Zotero knows a stored file by."""
    digest = hashlib.md5(usedforsecurity=False)
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path: str, run: Callable[[list[str]], str] = _run) -> Facts:
    """Everything one PDF says about itself."""
    facts = Facts(path)
    info = _fields(run(["pdfinfo", "--", path]))
    if not info:
        return facts
    facts.pages = int(info.get("Pages", "0") or 0)
    facts.text = run(["pdftotext", "-q", "-enc", "UTF-8", "-l",
                      str(OPENING_PAGES), "--", path, "-"])
    facts.kind = _kind(path, facts.pages, run)
    facts.links = _links(run(["pdfinfo", "-url", "--", path]))
    if not _legible(facts.text):
        facts.text = ""
        understand(facts, metadata=run(["pdfinfo", "-meta", "--", path]))
        return facts
    layout = run(["pdftotext", "-q", "-enc", "UTF-8", "-l", "1",
                  "-bbox-layout", "--", path, "-"])
    metadata = run(["pdfinfo", "-meta", "--", path])
    understand(facts, info, _printed_lines(layout), metadata)
    return facts


def _legible(text: str) -> bool:
    words = [word for word in (word.strip(".,;:()[]'\"’“”?!-–")
                               for word in text.split()) if len(word) >= 3]
    real = sum(1 for word in words
               if all(part.isalpha() for part in re.split("[-’']", word))
               and (word[1:].islower() or word.lower() == word.upper()))
    # A page of capitals, or of a few words, is not judged.
    return len(words) < 20 or real >= _LEGIBLE * len(words)


def understand(facts: Facts, info: dict[str, str] | None = None,
               lines: list[Line] | None = None, metadata: str = "") -> None:
    """Fill in what :attr:`Facts.text` - poppler's, or OCR's - gives away."""
    info = info or {}
    opening = facts.text
    stamp = _STAMP.search(opening)
    if stamp:
        facts.arxiv = stamp.group("id")
        facts.edition = Edition(int(stamp.group("version")), False,
                                papers.iso_date(stamp.group("date") or ""))
    else:
        named = re.match(r"^(?:arxiv[_ -]?)?(\d{4}\.\d{4,5})(?:v(\d+))?(?!\d)",
                         os.path.basename(facts.path), re.IGNORECASE)
        if named:
            facts.arxiv = named.group(1)
            facts.edition = Edition(int(named.group(2) or 0))

    # Before the reference list, whose DOIs are other papers'.
    before = re.split(r"\n\s*(?:\d+\.?\s*)?(?:references|bibliography)\s*\n",
                      opening, maxsplit=1, flags=re.IGNORECASE)[0]
    found = [papers.normal_doi(text) for text in
             [metadata, info.get("Subject", ""), info.get("doi", ""),
              *re.findall(r"10\.\d{4,9}/\S+", before)]]
    for doi in found:
        if doi and doi not in facts.dois:
            arxiv = papers.normal_arxiv(doi) if "arxiv" in doi else ""
            if arxiv:
                facts.arxiv = facts.arxiv or arxiv
            else:
                facts.dois.append(doi)
    if not stamp and facts.dois:
        facts.edition = facts.edition._replace(
            published=not facts.edition.version)

    facts.paperlike = bool(facts.arxiv or facts.dois) or (
        len({word.lower() for word in _PAPER_WORDS.findall(opening)}) >= 2
        and not _NOT_A_PAPER.search(opening[:_HEADING]))
    facts.stated = _stated(info.get("Title", ""), opening)
    author = " ".join(info.get("Author", "").split())
    if len(papers.folded(author)) >= 4 and (
            papers.folded(author) in papers.folded(opening)):
        facts.author = author
    facts.titles = _titles(facts.stated, lines or [], opening)


def _fields(text: str) -> dict[str, str]:
    found: dict[str, str] = {}
    for line in text.splitlines():
        name, colon, value = line.partition(":")
        if colon:
            found.setdefault(name.strip(), value.strip())
    return found


def _links(table: str) -> list[str]:
    """The web addresses in ``pdfinfo -url``'s table of page, type and URL."""
    rows = [row.split(None, 2) for row in table.splitlines()]
    return list(dict.fromkeys(
        row[2].strip() for row in rows
        if len(row) == 3 and row[2].startswith(("https://", "http://"))
        and _well_formed(row[2])))


def _well_formed(link: str) -> bool:
    try:
        return bool(urlsplit(link).hostname)
    except ValueError:
        return False


def link_to(titles: Iterable[str], links: Iterable[str]) -> str:
    """The one of ``links`` with one of ``titles`` written out in its path, or
    "". Of several, the one with the least besides: a sequel's address holds
    the first part's title too."""
    paths = {link: papers.folded(unquote(urlsplit(link).path))
             for link in links}
    for title in map(papers.folded, titles):
        found = [link for link, path in paths.items() if title in path]
        if found and len(title) >= _TITLE_LETTERS:
            return min(found, key=lambda link: (len(paths[link]), link))
    return ""


def cited_places(links: Iterable[str]) -> list[str]:
    """Some of ``links`` to the places a paper points to again and again - a
    site and the first two folders on it - the catalogues aside. Papers put out
    together cite each other, so its own page is likely near."""
    places: dict[tuple[str, ...], list[str]] = {}
    for link in links:
        parts = urlsplit(link)
        site = (parts.hostname or "").removeprefix("www.")
        if not any(site == name or site.endswith("." + name)
                   for name in _CATALOGUES):
            places.setdefault((site, *parts.path.split("/")[1:3]),
                              []).append(link)
    often = sorted((place for place in places.values() if len(place) > 1),
                   key=len, reverse=True)
    return [link for place in often[:_PLACES]
            for link in place[:_LINKS_A_PLACE]]


def _stated(title: str, opening: str) -> str:
    """The title a file's metadata states, where the page carries it too."""
    title = " ".join(title.split())
    if (len(title) >= 8 and " " in title and not _NO_TITLE.search(title)
            and papers.folded(title) in papers.folded(opening)):
        return title
    return ""


def _titles(stated: str, lines: list[Line], opening: str) -> list[str]:
    """What the paper's title may be, likeliest first: the ``stated`` one, the
    largest print at the top of the first page, the next largest - a section's
    name or a masthead can be larger still - and the lines the page starts
    with."""
    found = [stated] if stated else []
    found += _largest_print(lines)[:2]
    found.append(_first_lines(opening))
    # A formula, or what OCR makes of a smudge, is not worth a search.
    return list(dict.fromkeys(title for title in found if len(re.findall(
        r"\b[^\W\d_]{3,}\b", title)) >= 2))


def _first_lines(opening: str) -> str:
    """The lines a page starts with, up to its abstract: the title, and
    likely its authors behind it."""
    head = re.split(r"\babstract\b", opening, maxsplit=1,
                    flags=re.IGNORECASE)[0]
    lines = [" ".join(line.split()) for line in head.splitlines()]
    lines = [line for line in lines if len(re.findall(
        r"[^\W\d_]{2,}", line)) >= 2 and not _STAMP.search(line)]
    return " ".join(lines[:3])[:300]


def _printed_lines(layout: str) -> list[Line]:
    """The lines in the upper part of a page, off poppler's
    ``-bbox-layout``."""
    try:
        root = ElementTree.fromstring(re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]",
                                             "", layout))
    except ElementTree.ParseError:
        return []
    page = next((node for node in root.iter() if node.tag.endswith("page")),
                None)
    if page is None:
        return []
    height = float(page.get("height") or 0)
    lines = []
    for line in page.iter():
        if not line.tag.endswith("line"):
            continue
        box = [float(line.get(edge) or 0)
               for edge in ("xMin", "yMin", "xMax", "yMax")]
        words = [word for word in line if word.tag.endswith("word")]
        text = " ".join((word.text or "").strip() for word in words).strip()
        # arXiv's stamp runs up the margin: taller than it is wide.
        if not re.search(r"[^\W\d_]{2}", text) or _STAMP.search(text) or (
                box[3] - box[1] > box[2] - box[0]) or box[1] > height * 0.6:
            continue
        lines.append(Line(box[1], statistics.median_low(
            float(word.get("yMax") or 0) - float(word.get("yMin") or 0)
            for word in words), text))
    return lines


def _largest_print(lines: list[Line]) -> list[str]:
    """The runs of lines long enough for a title, the largest print first."""
    lines = sorted(lines)
    found: list[str] = []
    sizes: list[float] = []
    for size in sorted({line.size for line in lines}, reverse=True):
        if any(size >= done * (1 - _SAME_PRINT) for done in sizes):
            continue
        run: list[str] = []
        for line in lines:
            if abs(line.size - size) <= size * _SAME_PRINT:
                run.append(line.text)
            elif run:
                break
        title = re.sub(r"(\w)- (?=[a-z])", r"\1", " ".join(run))
        if len(title.split()) >= 3 and len(title) >= 12:
            found.append(title[:300])
            sizes.append(size)
    return found


def _kind(path: str, pages: int, run: Callable[[list[str]], str]) -> Kind:
    """Digital, a scan with a text layer, or a bare scan - by what most of the
    sampled pages are. The first page is left out where there are others: it is
    often a digital cover sheet a repository put on a scan."""
    if not pages:
        return Kind.UNKNOWN
    first = 2 if pages > 1 else 1
    last = min(pages, first + _SAMPLED_PAGES - 1)
    reach = ["-f", str(first), "-l", str(last)]
    text = run(["pdftotext", "-q", "-enc", "UTF-8", *reach, "--", path, "-"])
    sheets = text.split("\f")[:last - first + 1]
    page_sizes = pdfprobe.parse_page_sizes(
        run(["pdfinfo", *reach, "--", path]))
    sizes = {number: wide * high for number, (wide, high) in page_sizes.items()}
    pictured = pdfprobe.image_coverage_by_page(
        pdfprobe.parse_pdfimages_list(
            run(["pdfimages", "-list", *reach, "--", path])))

    scanned = written = 0
    for number in range(first, last + 1):
        area = sizes.get(number, 0.0)
        # Summed, because some scanners store a page as a stack of strips.
        if area and pictured.get(number, 0.0) >= area * 0.8:
            scanned += 1
    for sheet in sheets:
        if sum(c.isalpha() for c in sheet) >= _LETTERS_A_PAGE:
            written += 1
    count = last - first + 1
    if scanned * 2 > count:
        return Kind.SCAN_OCR if written * 2 > count else Kind.SCAN
    return Kind.DIGITAL if written else Kind.SCAN


def pictures(path: str, scratch: str, pages: int = 2, long_edge: int = 1600,
             run: Callable[[list[str]], str] = _watched) -> list[str]:
    """A PDF's first pages as JPEGs in ``scratch``, for a model to look at."""
    run(["pdftoppm", "-scale-to", str(long_edge), "-l", str(pages), "-jpeg",
         "--", path, os.path.join(scratch, "look")])
    return [os.path.join(scratch, name) for name in sorted(os.listdir(scratch))
            if name.startswith("look") and name.endswith(".jpg")]


def ocr(path: str, scratch: str, pages: int = 2, languages: str = "eng",
        run: Callable[[list[str]], str] = _watched) -> tuple[str, list[Line]]:
    """The text of a PDF's first pages read off their pictures with tesseract,
    and the lines in the upper part of the first."""
    stem = os.path.join(scratch, "page")
    run(["pdftoppm", "-r", "250", "-gray", "-l", str(pages), "-png", "--",
         path, stem])
    texts: list[str] = []
    printed: list[Line] = []
    for name in sorted(os.listdir(scratch)):
        if name.startswith("page") and name.endswith(".png"):
            picture = os.path.join(scratch, name)
            lines, height = _recognised(run([
                "tesseract", picture, "stdout", "-l", languages, "tsv"]))
            os.remove(picture)
            if not texts:
                printed = [line for line in lines if line.top <= height * 0.6
                           and re.search(r"[^\W\d_]{2}", line.text)]
            texts.append("\n".join(line.text for line in lines))
    text = "\n".join(texts)
    return (text, printed) if _legible(text) else ("", [])


def _recognised(table: str) -> tuple[list[Line], float]:
    """The lines of tesseract's ``tsv`` output in reading order, and the
    page's height."""
    words: dict[tuple[str, ...], list[tuple[int, int, str]]] = {}
    height = 0.0
    for row in table.splitlines()[1:]:
        # level page block par line word left top width height conf text
        cells = row.split("\t")
        if len(cells) < 12:
            continue
        if cells[0] == "1":
            height = float(cells[9])
        elif cells[0] == "5" and cells[11].strip():
            words.setdefault(tuple(cells[1:5]), []).append(
                (int(cells[7]), int(cells[9]), cells[11].strip()))
    return [Line(min(top for top, _size, _text in line),
                 statistics.median_low(size for _top, size, _text in line),
                 " ".join(text for _top, _size, text in line))
            for line in words.values()], height
