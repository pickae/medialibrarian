"""A scholarly paper as a library holds it: its record, the way its date and
its PDF's name are written, and which of two PDFs of it is the one to keep.

Nothing here asks the web or touches a file; it is the rules the rest of
``ingest-papers`` agrees on.

**Dates** are ISO, as precise as they are known: ``2016``, ``2016-07``,
``2016-07-21``. A date that can be read two ways (``03/04/2015``) is left
alone rather than guessed at.

**Names** follow the pattern of the :data:`NAME_VARIABLE` setting
(:func:`file_name`), as it ships ``Authors - Title (Year).pdf``. What Android's
shared storage refuses in a name is a space instead.

**The better PDF** (:func:`better`) is the newer revision; between PDFs of the
same revision, or where the revisions cannot be told, it is the one born
digital, then the scan somebody ran OCR over, then the bare scan.
"""

from __future__ import annotations

import calendar
import difflib
import enum
import re
import unicodedata
from dataclasses import dataclass, field
from typing import NamedTuple

from medialib.lib import mobilenames, settings

__all__ = ["LENGTH_VARIABLE", "NAME_VARIABLE", "Creator", "Kind", "Edition", "Paper", "better",
           "file_name", "folded", "guessed", "iso_date", "likeness",
           "normal_arxiv", "normal_doi", "normal_pmid", "on_page",
           "pattern_problem", "printed_date", "printed_dates", "same_authors",
           "same_title", "too_late", "year_of"]

NAME_VARIABLE = "paperFileName"
LENGTH_VARIABLE = "paperTitleLength"

# Leave room under the filesystem byte limit for the extension and the number
# a second file of the same name gets.
_NAME_BYTES = mobilenames.MAX_NAME_BYTES - 15

_MONTHS = {
    month: number for number, names in enumerate((
        "january jan janvier januar januari jänner", "february feb février fevrier "
        "februar februari febr", "march mar mars märz maerz maart mrt",
        "april apr avril", "may mai mei", "june jun juin juni",
        "july jul juillet juli", "august aug août aout augustus",
        "september sep sept septembre", "october oct octobre oktober okt",
        "november nov novembre", "december dec décembre decembre dezember "
        "dez"), start=1) for month in names.split()}

# Superscript two and three and the ligatures fold under NFKD; these do not.
_LETTERS = str.maketrans({"ø": "o", "ł": "l", "đ": "d", "ß": "ss", "æ": "ae",
                          "œ": "oe", "ı": "i"})


class Creator(NamedTuple):
    """One author. An institution has only a ``last`` name."""
    first: str
    last: str


class Kind(enum.IntEnum):
    """What a PDF's pages are, the better the higher."""
    UNKNOWN = 0
    SCAN = 1
    SCAN_OCR = 2
    DIGITAL = 3

    def __str__(self) -> str:
        return {0: "unreadable", 1: "scan without text", 2: "scan with OCR",
                3: "digital"}[int(self)]


class Edition(NamedTuple):
    """Which revision of a paper a PDF is, as far as the PDF says.

    ``version`` is arXiv's number, 0 where it is not an arXiv copy;
    ``published`` whether the PDF is the publisher's; ``date`` is when this
    revision is from, ISO or ""."""
    version: int = 0
    published: bool = False
    date: str = ""


@dataclass
class Paper:
    """What is known about a paper, as one source or several say it.

    ``fields`` are the ones a Zotero item of ``item_type`` takes beyond those
    with a name of their own here."""
    title: str = ""
    creators: list[Creator] = field(default_factory=list)
    date: str = ""
    item_type: str = "journalArticle"
    doi: str = ""
    arxiv: str = ""
    abstract: str = ""
    url: str = ""
    language: str = ""
    fields: dict[str, str] = field(default_factory=dict)
    # The DOI of the published version, where this record is a preprint's and
    # its source knows of one.
    published_doi: str = ""
    # arXiv's newest version number, where the source is arXiv.
    version: int = 0
    retracted: bool = False
    source: str = ""
    tags: list[str] = field(default_factory=list)

    @property
    def preprint(self) -> bool:
        return self.item_type == "preprint"


# --- identifiers ----------------------------------------------------------------

_DOI = re.compile(r"10\.\d{4,9}/[^\s\"<>{}|\\^`]+", re.IGNORECASE)
_ARXIV_DOI = re.compile(r"^10\.48550/arxiv\.(.+)$", re.IGNORECASE)
_ARXIV = re.compile(
    r"(?<![\d.])(?P<id>\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Z]{2})?/\d{7})"
    r"(?:v(?P<version>\d+))?(?![\d.]*\d)")
_PMID = re.compile(
    r"(?:\b(?:pmid|pubmed(?:\s+id)?)\s*[:#]?\s*"
    r"|pubmed\.ncbi\.nlm\.nih\.gov/"
    r"|ncbi\.nlm\.nih\.gov/pubmed/)"
    r"(?P<id>[1-9]\d{0,9})(?!\d)",
    re.IGNORECASE,
)


def normal_doi(text: str) -> str:
    """The DOI in ``text`` in lower case, without a resolver in front or
    sentence punctuation behind, or ""."""
    match = _DOI.search(text or "")
    if not match:
        return ""
    doi = match.group(0).rstrip(".,;:'’”")
    while doi.endswith(")") and doi.count("(") < doi.count(")"):
        doi = doi[:-1].rstrip(".,;:")
    return doi.lower()


def normal_arxiv(text: str) -> str:
    """The arXiv identifier in ``text`` without its version, or "". An arXiv
    DOI is one too."""
    text = (text or "").strip()
    doi = _ARXIV_DOI.match(normal_doi(text))
    match = _ARXIV.search(doi.group(1) if doi else text)
    return match.group("id") if match else ""


def normal_pmid(text: str) -> str:
    """The numeric PubMed identifier in ``text`` when labeled or in a PubMed
    URL, or ""."""
    match = _PMID.search(text or "")
    return match.group("id") if match else ""


# --- dates ----------------------------------------------------------------------

def _valid(year: int, month: int = 0, day: int = 0) -> str:
    if not 1500 <= year <= 2200:
        return ""
    if not month:
        return "%04d" % year
    if not 1 <= month <= 12:
        return ""
    if not day:
        return "%04d-%02d" % (year, month)
    if not 1 <= day <= calendar.monthrange(year, month)[1]:
        return ""
    return "%04d-%02d-%02d" % (year, month, day)


def iso_date(text: str) -> str:
    """``text`` as an ISO date of the precision it has, or "" where it is no
    date or could be more than one."""
    text = " ".join((text or "").split()).strip(" .,")
    match = re.fullmatch(r"(\d{4})(?:[-/.](\d{1,2})(?:[-/.](\d{1,2}))?)?"
                         r"(?:[T ]\d{1,2}:\d{2}.*)?", text)
    if match:
        year, month, day = (int(part or 0) for part in match.groups())
        return _valid(year, month, day)
    match = re.fullmatch(r"(\d{1,2})[-/.](\d{4})", text)
    if match:
        return _valid(int(match.group(2)), int(match.group(1)))
    match = re.fullmatch(r"(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})", text)
    if match:
        one, two, year = (int(part) for part in match.groups())
        # Day first or month first: only a number past twelve settles it.
        if one > 12 or one == two:
            return _valid(year, two, one)
        if two > 12:
            return _valid(year, one, two)
        return ""
    words = re.findall(r"[^\W\d_]+|\d+", re.sub(r"(?<=\d)(st|nd|rd|th)\b", "",
                                               text.casefold()))
    months = [_MONTHS[word] for word in words if word in _MONTHS]
    years = [int(word) for word in words if re.fullmatch(r"\d{4}", word)]
    days = [int(word) for word in words if re.fullmatch(r"\d{1,2}", word)]
    known = len(months) + len(years) + len(days)
    if len(months) == 1 and len(years) == 1 and len(days) <= 1 \
            and known == len(words):
        return _valid(years[0], months[0], days[0] if days else 0)
    return ""


def year_of(date: str) -> str:
    """The year of a date, ISO or not, or ""."""
    match = re.search(r"(?<!\d)(1[5-9]\d\d|2[01]\d\d)(?!\d)", date or "")
    return match.group(1) if match else ""


# Datelines as printing sets them, in every language the months table knows:
# "December 30, 2026", "Dec. 30, 2026", "July 5th, 2016", "25 August 2026",
# "30. Dezember 2026", or ISO numerals.
_MONTH_WORDS = "|".join(sorted(_MONTHS, key=len, reverse=True))
_PRINTED_DATE = re.compile(
    r"\b(?:" + _MONTH_WORDS + r")\.?\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4}\b"
    r"|\b\d{1,2}(?:st|nd|rd|th|\.)?\s+(?:" + _MONTH_WORDS + r")\.?,?\s+\d{4}\b"
    r"|\b\d{4}-\d{1,2}-\d{1,2}\b", re.IGNORECASE)


def printed_dates(text: str) -> list[str]:
    """Every full day ``text`` prints - prose datelines or ISO ones - as ISO
    in order of appearance. Impossible days (February 30) are skipped."""
    found: list[str] = []
    for match in _PRINTED_DATE.finditer(text or ""):
        iso = iso_date(match.group(0).strip(" ,"))
        if len(iso) == 10:
            found.append(iso)
    return found


def printed_date(text: str) -> str:
    """The first full day ``text`` prints - a prose dateline or an ISO one -
    as ISO, or "" where it prints no day. A month alone does not count: this
    holds a paper to the day its own pages give. Where several days print,
    the first wins, which on opening pages is the paper's own; an impossible
    day (February 30) is passed over for the next."""
    dates = printed_dates(text)
    return dates[0] if dates else ""


# --- the name of the file -------------------------------------------------------

# The markup Zotero takes in a title: <i>, <sub> and their like.
_MARKUP = re.compile(r"</?[a-zA-Z][^<>]{0,60}>")
_REFUSED = re.compile(r'[\\/:*?"<>|\x00-\x1f\x7f]')


def _storable(text: str) -> str:
    return " ".join(_REFUSED.sub(" ", text).split()).strip(" .")


def _authors(creators: list[Creator]) -> str:
    names = [creator.last or creator.first for creator in creators]
    names = [name for name in names if name]
    if len(names) > 2:
        return names[0] + " et al."
    return " and ".join(names)


def _cut(title: str, length: int) -> str:
    if len(title) <= length:
        return title
    cut = title[:length - 1]
    if not title[length - 1].isspace() and " " in cut:
        cut = cut.rsplit(" ", 1)[0]
    return cut.rstrip(" ,;-–") + "…"


_FIELD = re.compile(r"\{([^{}]*)\}")
_PART = re.compile(r"\[([^\[\]]*)\]")
_FIELDS = ("authors", "author", "title", "fulltitle", "year", "date")
_TITLES = ("title", "fulltitle")


def pattern_problem(pattern: str) -> str:
    """What is wrong with a pattern for names, or ""."""
    for name in _FIELD.findall(pattern):
        if name not in _FIELDS:
            return "{%s} is none of %s" % (name, ", ".join(
                "{%s}" % known for known in _FIELDS))
    bare = _FIELD.sub("", pattern)
    if "{" in bare or "}" in bare:
        return "a { or } without its other half"
    if re.search(r"[\[\]]", _PART.sub("", pattern)):
        return "a [ or ] without its other half, or one inside another"
    refused = _REFUSED.search(bare)
    if refused:
        return "no file name can hold %r" % refused.group()
    if not any("{%s}" % name in pattern for name in _TITLES):
        return "it has no {title}"
    return ""


def _filled(pattern: str, values: dict[str, str]) -> str:
    """``pattern`` with its fields filled in; a part in square brackets is
    left out where a field in it is not known."""
    def fill(text: str) -> str:
        return _FIELD.sub(lambda match: values[match.group(1)], text)

    # Taken apart before it is filled: a title may hold brackets of its own.
    return "".join(
        fill(piece) if at % 2 == 0 or all(
            values[name] for name in _FIELD.findall(piece)) else ""
        for at, piece in enumerate(_PART.split(pattern)))


def file_name(title: str, creators: list[Creator], date: str,
              extension: str = ".pdf") -> str:
    """What the PDF of a paper is called, or "" for one without a title."""
    plain = re.sub(r"\\[a-zA-Z]+|[${}]", "", _MARKUP.sub("", title))
    head = re.split(r"\s*:\s+|(?<=[?!])\s+", plain, maxsplit=1)[0]
    full = _storable(plain)
    if not full:
        return ""
    authors = _authors(creators)
    values = {
        # The final dot of "et al." is the rule's own and not a trailing one.
        "authors": _storable(authors) + (
            "." if authors.endswith(" et al.") else ""),
        "author": _storable(_authors(creators[:1])),
        "year": year_of(date), "date": iso_date(date) or year_of(date)}
    pattern = settings.value(NAME_VARIABLE)
    length = int(settings.number(LENGTH_VARIABLE, 10))
    while True:
        name = " ".join(_filled(pattern, {
            **values, "title": _cut(_storable(head) or full, length),
            "fulltitle": _cut(full, length)}).split()).strip(" .")
        over = len(name.encode("utf-8")) > _NAME_BYTES
        if not over or length <= 10:
            return name + extension
        length = min(length, len(full)) - 5


# --- is it the same paper -------------------------------------------------------

def folded(text: str) -> str:
    r"""``text`` as its letters and digits alone, without case, accents or
    ligatures: what two spellings of one title have in common whatever broke
    their lines."""
    # "$S^2 \\times S^2$" is printed "S2 × S2".
    text = re.sub(r"\\[a-zA-Z]+", "", _MARKUP.sub("", text or ""))
    # Again after: "ℚ" has no small letter, and only then is a "Q".
    decomposed = unicodedata.normalize("NFKD", text.casefold()).casefold()
    return "".join(c for c in decomposed.translate(_LETTERS) if c.isalnum())


# A subtitle that makes another paper of it rather than naming it in full.
_SEQUEL = re.compile(
    r"[:.?] (?:an? |the |some |on )?(?:further|additional|new|more|recent|"
    r"extended|extensions?|part|reply|repl(?:y|ies)|response|rejoinder|"
    r"comments?|commentary|discussion|correction|corrigendum|erratum|errata|"
    r"addendum|supplement(?:ary)?|follow-?up|ii|iii|iv)\b", re.IGNORECASE)


def same_title(one: str, other: str) -> bool:
    """Whether two titles are one: alike letter for letter bar a slip or two,
    or one of them the other without its subtitle."""
    left, right = folded(one), folded(other)
    if not left or not right:
        return False
    if left == right:
        return True
    if bool(_SEQUEL.search(one)) != bool(_SEQUEL.search(other)):
        return False
    heads = [folded(title.split(": ", 1)[0]) for title in (one, other)]
    if (heads[0] == right or heads[1] == left) and min(
            len(left), len(right)) >= 12:
        return True
    # A part number or a year is one character of a long title and another
    # paper altogether.
    if re.findall(r"\d+", one) != re.findall(r"\d+", other):
        return False
    return min(len(left), len(right)) >= 15 and difflib.SequenceMatcher(
        None, left, right, autojunk=False).ratio() >= 0.94


def same_authors(one: list[Creator], other: list[Creator]) -> bool:
    """Whether two author lists can be one paper's: the first author of either
    is among the other's. A list that is missing contradicts nothing."""
    left = [folded(creator.last or creator.first) for creator in one]
    right = [folded(creator.last or creator.first) for creator in other]
    if not left or not right:
        return True
    return left[0] in right or right[0] in left


def on_page(paper: Paper, text: str) -> bool:
    """Whether the opening pages ``text`` are those of ``paper``: its title is
    there, and the name of one of its first authors.

    This is what stands between a PDF and somebody else's record: a DOI in the
    text may be one the paper cites, and a search always finds something."""
    page = folded(text)
    title = folded(paper.title)
    if not page or len(title) < 6:
        return False
    if title not in page:
        head = folded(paper.title.split(": ", 1)[0])
        if not (len(head) >= 20 and head in page) and not (
                _nearly_in(title, page) or _out_of_order(paper.title, text)):
            return False
    names = [folded(creator.last or creator.first)
             for creator in paper.creators[:3]]
    # A name of two letters is in every page's letters somewhere.
    words = {folded(word) for word in re.findall(r"[^\W\d_]+", text)}
    return any(name in words or (len(name) > 4 and name in page)
               for name in names if name)


def _words(text: str) -> list[str]:
    """The words of ``text``, folded - the LaTeX and markup in it aside."""
    return [word for word in map(folded, re.split(r"[\W_]+", text)) if word]


def _out_of_order(title: str, text: str) -> bool:
    """Whether every word of a title of five or more is among the first of the
    page: the lines of a title set in columns or boxes come off a PDF in an
    order of their own."""
    words = set(_words(title))
    return len(words) >= 5 and words <= set(_words(text[:2000])[:100])


def guessed(title: str, guess: str) -> bool:
    """Whether ``guess``, the largest print of a page, is this title: the same,
    or all of its words with a line of authors or a masthead run into them."""
    if same_title(title, guess):
        return True
    words, others = set(_words(title)), set(_words(guess))
    return len(words) >= 4 and words <= others and (
        len(words) * 5 >= len(others))


# How many years after the newest one a page mentions its paper may come out.
_REPRINT_YEARS = 5


def likeness(title: str, other: str) -> float:
    """How alike two titles are, 1 being the same."""
    return difflib.SequenceMatcher(None, folded(title), folded(other),
                                   autojunk=False).ratio()


def too_late(paper: Paper, page: str) -> bool:
    """Whether a record is years younger than anything its supposed page
    speaks of: a reprint of the paper, under the same title and author."""
    years = [int(year) for year in re.findall(
        r"(?<![\d.])(?:1[89]|20)\d\d(?![\d.]*\d)", page)]
    year = year_of(paper.date)
    return bool(years and year) and int(year) > max(years) + _REPRINT_YEARS


def _nearly_in(title: str, page: str) -> bool:
    """A title a letter or two off, as OCR and odd fonts leave it."""
    if len(title) < 20:
        return False
    opening = page[:6000]
    match = difflib.SequenceMatcher(None, opening, title, autojunk=False)
    block = match.find_longest_match(0, len(opening), 0, len(title))
    if block.size < 8:
        return False
    start = max(0, block.a - block.b)
    window = opening[start:start + len(title)]
    return difflib.SequenceMatcher(None, window, title,
                                   autojunk=False).ratio() >= 0.9


# --- which PDF to keep ----------------------------------------------------------

def _newer(new: Edition, old: Edition) -> int:
    """1 where ``new`` is the later revision, -1 where ``old`` is, 0 where they
    are the same or nothing says."""
    if new.version and old.version:
        return (new.version > old.version) - (new.version < old.version)
    if new.published != old.published and (new.version or old.version):
        # A preprint revised after the paper came out is the later text; the
        # dates say so only where neither holds the other ("2016", "2016-07").
        if new.date and old.date and not (new.date.startswith(old.date)
                                          or old.date.startswith(new.date)):
            return 1 if new.date > old.date else -1
        return 1 if new.published else -1
    return 0


def better(new: Edition, new_kind: Kind, old: Edition,
           old_kind: Kind) -> tuple[bool, str]:
    """Whether the new PDF is the one to keep, and why or why not."""
    if new_kind == Kind.UNKNOWN:
        return False, "the new file cannot be read"
    order = _newer(new, old)
    if order:
        return order > 0, ("a newer revision" if order > 0
                           else "an older revision")
    if new_kind == old_kind:
        return False, "no better than the PDF already there"
    if new_kind > old_kind:
        return True, "%s instead of %s" % (new_kind, old_kind)
    return False, "%s, and the PDF already there is %s" % (new_kind, old_kind)
