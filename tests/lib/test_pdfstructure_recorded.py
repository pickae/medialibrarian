"""The outline of a long book from its printed contents.

`tests/data/pdfOutline/printedContents.jsonl` holds two contents pages of a real
book and the first lines of every page they point to: the place of each word is
the real one, the words are placeholders of the same length, capitals and
punctuation. Only words a heading is known by ("Part", "References") and the
commonest short ones are left as they were. The answer beside it is one bookmark
a line: its depth, its page and its text."""

from __future__ import annotations

import json

import pytest

from medialib.lib import pdfstructure
from medialib.lib.pdftextlayer import Box, Line, Page, Word
from tests import blackbox

pytestmark = pytest.mark.pure

_FIXTURES = blackbox.DATA / "pdfOutline"
_PAGES_IN_THE_BOOK = 811
_DPI = 216
# Up to here are the contents themselves, whose own bookmarks are not the claim.
_LAST_CONTENTS_PAGE = 13


def _line(left, top, right, bottom, words):
    return Line(Box(left, top, right, bottom),
                [Word(text, Box(start, top, end, bottom)) for text, start, end in words])


def _pages():
    with open(_FIXTURES / "printedContents.jsonl", encoding="utf-8") as handle:
        read = [json.loads(line) for line in handle]
    return {page["page"]: Page(page["width"], page["height"], _DPI,
                               [_line(*line) for line in page["lines"]])
            for page in read}


def test_the_bookmarks_are_those_of_the_printed_contents():
    found = pdfstructure.study(_pages(), _PAGES_IN_THE_BOOK)
    outline = "".join("%s%d  %s\n" % ("    " * (mark.level - 1), mark.page, mark.text)
                      for mark in found.bookmarks if mark.page > _LAST_CONTENTS_PAGE)
    assert outline == (_FIXTURES / "printedContents.outline").read_text(encoding="utf-8")
