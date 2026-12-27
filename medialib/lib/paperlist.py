"""Reading paper reference lists (``.bib``, ``.ris``, ``.txt``) and the
unmatched-PDF override table for ``ingest-papers``.

Pure stdlib: no external BibTeX or RIS dependencies.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Mapping
from typing import NamedTuple

from medialib.lib import papers

__all__ = ["Entry", "is_list_file", "override_key", "read_list",
           "read_overrides", "write_unmatched"]

_LIST_EXTENSIONS = (".bib", ".ris", ".txt")
_PMID = re.compile(r"\bPMID\s*:\s*(\d+)\b", re.IGNORECASE)
_PMID_DIGITS = re.compile(r"(?:^|\bPMID\s*:\s*)(\d+)\b", re.IGNORECASE)
_RIS_LINE = re.compile(r"^([A-Z0-9]{2})  - ?(.*)$")
_BIB_ENTRY = re.compile(r"@([a-zA-Z][a-zA-Z0-9_-]*)\s*([{(])")
_ADDRESS = re.compile(r"https?://\S+$", re.IGNORECASE)
_BIB_SKIP = frozenset(("comment", "preamble", "string"))


class Entry(NamedTuple):
    """One paper reference parsed from a list file or override TSV. ``url`` is
    the web page given for it, where that holds no identifier."""
    doi: str = ""
    arxiv: str = ""
    pmid: str = ""
    title: str = ""
    raw: str = ""
    url: str = ""


def is_list_file(path: str) -> bool:
    """Whether ``path`` has a paper-list extension (``.bib``, ``.ris``,
    ``.txt``)."""
    return os.path.splitext(path)[1].lower() in _LIST_EXTENSIONS


def _clean_bib_value(value: str) -> str:
    text = value.strip()
    while len(text) >= 2 and (
            (text[0] == "{" and text[-1] == "}")
            or (text[0] == '"' and text[-1] == '"')):
        # Only strip matching outer braces when they wrap the whole value.
        if text[0] == "{":
            depth = 0
            wraps = True
            for idx, ch in enumerate(text):
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0 and idx != len(text) - 1:
                        wraps = False
                        break
            if not wraps:
                break
        text = text[1:-1].strip()
    return " ".join(text.split())


def _split_bib_body(text: str, start: int, opener: str) -> tuple[str, int]:
    """Read a balanced BibTeX entry body starting just after ``opener``."""
    closer = "}" if opener == "{" else ")"
    depth = 1
    in_quotes = False
    pos = start
    end = len(text)
    while pos < end and depth > 0:
        ch = text[pos]
        if ch == "\\" and pos + 1 < end:
            pos += 2
            continue
        if ch == '"' and depth == 1:
            in_quotes = not in_quotes
        elif not in_quotes:
            if ch == opener:
                depth += 1
            elif ch == closer:
                depth -= 1
        pos += 1
    return text[start:pos - 1 if depth == 0 else pos], pos


def _parse_bib_fields(body: str) -> dict[str, str]:
    """Extract ``name = value`` pairs from the body of one BibTeX entry."""
    # Skip the citation key up to the first comma.
    comma = body.find(",")
    if comma < 0:
        return {}
    pos = comma + 1
    end = len(body)
    fields: dict[str, str] = {}
    while pos < end:
        while pos < end and body[pos] in " \t\r\n,":
            pos += 1
        if pos >= end:
            break
        key_start = pos
        while pos < end and (body[pos].isalnum() or body[pos] in "_-:"):
            pos += 1
        key = body[key_start:pos].strip().lower()
        while pos < end and body[pos] in " \t\r\n":
            pos += 1
        if not key or pos >= end or body[pos] != "=":
            while pos < end and body[pos] != ",":
                pos += 1
            continue
        pos += 1
        while pos < end and body[pos] in " \t\r\n":
            pos += 1
        if pos >= end:
            break
        val_start = pos
        if body[pos] == "{":
            depth = 1
            pos += 1
            while pos < end and depth > 0:
                if body[pos] == "\\" and pos + 1 < end:
                    pos += 2
                    continue
                if body[pos] == "{":
                    depth += 1
                elif body[pos] == "}":
                    depth -= 1
                pos += 1
        elif body[pos] == '"':
            pos += 1
            depth = 0
            while pos < end:
                if body[pos] == "\\" and pos + 1 < end:
                    pos += 2
                    continue
                if body[pos] == "{":
                    depth += 1
                elif body[pos] == "}" and depth > 0:
                    depth -= 1
                elif body[pos] == '"' and depth == 0:
                    pos += 1
                    break
                pos += 1
        else:
            while pos < end and body[pos] not in ",\r\n":
                pos += 1
        fields[key] = _clean_bib_value(body[val_start:pos])
    return fields


def _read_bib(text: str) -> list[Entry]:
    entries: list[Entry] = []
    pos = 0
    while True:
        match = _BIB_ENTRY.search(text, pos)
        if not match:
            break
        kind = match.group(1).lower()
        body, pos = _split_bib_body(text, match.end(), match.group(2))
        if kind in _BIB_SKIP:
            continue
        fields = _parse_bib_fields(body)
        if not fields:
            continue
        doi = papers.normal_doi(fields.get("doi", ""))
        arxiv = (papers.normal_arxiv(fields.get("eprint", ""))
                 or papers.normal_arxiv(fields.get("arxiv", "")))
        url = fields.get("url", "")
        if not arxiv and "arxiv.org" in url.lower():
            arxiv = papers.normal_arxiv(url)
        if not doi and "doi.org" in url.lower():
            doi = papers.normal_doi(url)
        pmid_match = _PMID_DIGITS.search(fields.get("pmid", ""))
        pmid = pmid_match.group(1) if pmid_match else ""
        title = fields.get("title", "")
        cite_key = body.split(",", 1)[0].strip()
        if any((doi, arxiv, pmid, title)):
            entries.append(Entry(
                doi=doi, arxiv=arxiv, pmid=pmid, title=title,
                raw=cite_key or title or doi or arxiv or pmid))
    return entries


def _read_ris(text: str) -> list[Entry]:
    entries: list[Entry] = []
    record: dict[str, list[str]] = {}
    last_tag = ""

    def flush() -> None:
        if not record:
            return
        doi = ""
        for val in record.get("DO", ()):
            doi = papers.normal_doi(val)
            if doi:
                break
        arxiv = ""
        for tag in ("UR", "L1"):
            for val in record.get(tag, ()):
                if not arxiv and "arxiv.org" in val.lower():
                    arxiv = papers.normal_arxiv(val)
                if not doi and "doi.org" in val.lower():
                    doi = papers.normal_doi(val)
        pmid = ""
        for tag in ("AN", "ID"):
            for val in record.get(tag, ()):
                match = _PMID.search(val)
                if match:
                    pmid = match.group(1)
                    break
            if pmid:
                break
        title = ""
        for tag in ("TI", "T1"):
            if record.get(tag):
                title = " ".join(record[tag][0].split())
                if title:
                    break
        if any((doi, arxiv, pmid, title)):
            entries.append(Entry(
                doi=doi, arxiv=arxiv, pmid=pmid, title=title,
                raw=title or doi or arxiv or pmid))
        record.clear()

    for line in text.splitlines():
        match = _RIS_LINE.match(line)
        if match:
            tag, value = match.group(1), match.group(2).strip()
            if tag == "TY":
                flush()
                record[tag] = [value]
                last_tag = tag
            elif tag == "ER":
                flush()
                last_tag = ""
            else:
                record.setdefault(tag, []).append(value)
                last_tag = tag
        elif last_tag and line.strip() and record.get(last_tag):
            record[last_tag][-1] = (
                record[last_tag][-1] + " " + line.strip()).strip()
    flush()
    return entries


def _entry_from_line(line: str) -> Entry:
    url = line if _ADDRESS.match(line) else ""
    doi = papers.normal_doi(line)
    # Digits in any other site's address are no arXiv number.
    arxiv = (papers.normal_arxiv(line)
             if not url or "arxiv.org" in url.lower() else "")
    pmid_match = _PMID.search(line)
    pmid = pmid_match.group(1) if pmid_match else ""
    if doi or arxiv or pmid:
        url = ""
    title = "" if (doi or arxiv or pmid or url) else line
    return Entry(doi=doi, arxiv=arxiv, pmid=pmid, title=title, raw=line,
                 url=url)


def _read_txt(text: str) -> list[Entry]:
    entries: list[Entry] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        entries.append(_entry_from_line(line))
    return entries


def read_list(path: str) -> list[Entry]:
    """Read paper references from a ``.bib``, ``.ris`` or ``.txt`` file."""
    with open(path, encoding="utf-8", errors="replace") as handle:
        text = handle.read()
    ext = os.path.splitext(path)[1].lower()
    if ext == ".bib":
        return _read_bib(text)
    if ext == ".ris":
        return _read_ris(text)
    return _read_txt(text)


def override_key(given: Mapping[str, Entry], relpath: str) -> str | None:
    """The path ``given`` has for the PDF at ``relpath``: its own, or its bare
    file name."""
    return next((key for key in (relpath, relpath.replace("\\", "/"),
                                 os.path.basename(relpath)) if key in given),
                None)


def write_unmatched(path: str, rows: Iterable[tuple[str, str, str]],
                    given: Mapping[str, Entry] | None = None) -> None:
    """Write a UTF-8 TSV of unmatched PDFs - path, the web address found for it
    or "", reason - for the user to fill in the middle column with a DOI, arXiv
    ID, PMID or web address. What they filled in before, ``given``, stays: the
    run after a preview needs it too."""
    given = given or {}
    fresh: list[tuple[str, str, str]] = []
    reasons: dict[str, str] = {}
    for relpath, address, reason in rows:
        key = override_key(given, relpath)
        if key is None:
            fresh.append((relpath, address, reason))
        else:
            reasons[key] = reason

    def clean(cell: str) -> str:
        return " ".join(cell.replace("\t", " ").splitlines())

    with open(path, "w", encoding="utf-8", newline="\n") as out:
        out.write("# path\tidentifier\treason\n")
        for key, entry in given.items():
            out.write("%s\t%s\t%s\n" % (clean(key), clean(entry.raw),
                                        clean(reasons.get(key, ""))))
        for row in fresh:
            out.write("%s\t%s\t%s\n" % tuple(map(clean, row)))


def read_overrides(path: str) -> dict[str, Entry]:
    """Read a filled-in unmatched-PDF TSV, returning ``{relpath: Entry}`` for
    every row whose second column is non-empty."""
    overrides: dict[str, Entry] = {}
    with open(path, encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            stripped = raw_line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            parts = raw_line.rstrip("\r\n").split("\t")
            if len(parts) < 2:
                continue
            relpath = parts[0].strip()
            ident = parts[1].strip()
            if not relpath or not ident:
                continue
            overrides[relpath] = _entry_from_line(ident)
    return overrides
