"""The rows of an earlier census that still hold, for ``content-census -u``.

A file is taken as unchanged when its full path and its size in bytes are the
ones its row was written with. Its date is not looked at: a tagger, a sync or a
restore moves the dates of a whole library without changing what a census
records. What this cannot see is a file rewritten in place to exactly the size
it had.

A row with a gap in it is not reused, whatever its file says: the gap may be a
tool that was missing then and is here now, or a verdict nobody asked for then.
"""

from __future__ import annotations

import csv
import os

from medialib.lib import census, contentcensus
from medialib.lib.runlog import log

ADEQUACY_COLUMNS = ("bitrateAdequacy", "sizeAdequacy")

# An earlier row by its path: the report it was in, and its fields. None for a
# path two reports claim - one of them is a leftover, and nothing says which.
Rows = dict[str, "tuple[str, list[str]] | None"]


def earlier_rows(reports: dict[str, str], separator: str) -> Rows:
    """Every row of those reports, given as ``{content type: report path}``.

    A report that is not there is no rows, and one that cannot be read as what
    this census writes is said and then the same.
    """
    rows: Rows = {}
    for content, report in reports.items():
        if not os.path.isfile(report):
            continue
        try:
            found = _read(content, report, separator)
        except (OSError, UnicodeError, csv.Error) as error:
            log('WARNING: "%s" could not be read, so its files are read again: '
                "%s" % (report, error))
            continue
        if found is None:
            log('WARNING: "%s" does not have the columns this census writes, '
                "so its files are read again" % report)
            continue
        for fields in found:
            path = fields[0]
            rows[path] = None if path in rows else (content, fields)
    return rows


def _read(content: str, report: str, separator: str) -> list[list[str]] | None:
    names = census.COLUMNS[content]
    with open(report, newline="", errors="surrogateescape") as handle:
        # A .tsv has no quoting, so a quote in one is part of the name it is in.
        reader = csv.reader(
            handle, delimiter=separator,
            quoting=(csv.QUOTE_NONE if separator == census.TAB
                     else csv.QUOTE_MINIMAL))
        if tuple(next(reader, ())) != names:
            return None
        return [fields for fields in reader if len(fields) == len(names)]


def reusable_row(path: str, rows: Rows, separator: str,
                 adequacy_wanted: bool) -> tuple[str, str] | None:
    """``(content type, row)`` for a file whose earlier row still holds, or None
    for one that has to be read."""
    earlier = rows.get(path)
    if earlier is None:
        return None
    content, fields = earlier
    if fields[1] != census.file_size(path) or not _same_type(path, content):
        return None

    row = list(fields)
    for index, name in enumerate(census.COLUMNS[content]):
        if name in ADEQUACY_COLUMNS and not adequacy_wanted:
            row[index] = ""
        elif not row[index] and not _always_empty(path, content, name):
            return None
    return content, census.join(row, separator)


def _same_type(path: str, content: str) -> bool:
    """Would this file still land in that report? A PDF's answer costs a look at
    its pages, and is the one thing taken from the earlier census instead."""
    if contentcensus.may_be_comic_pdf(path):
        return content in ("books", "comics")
    return contentcensus.census_classify(path)[0] == content


def _always_empty(path: str, content: str, column: str) -> bool:
    """A page count is only ever known of a PDF, so its absence from another
    book is no gap - and reading that book again is the dearest row there is."""
    return (content == "books" and column == "pages"
            and not contentcensus.may_be_comic_pdf(path))
