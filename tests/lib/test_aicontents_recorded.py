"""A collection's chapter list, divided into its works: the list under
`tests/data/chapterTitles` is shaped like that of a real audiobook collection -
credits, readers, prefaces, books within a novel, chapters with names and
without - and shortened, its titles invented. In the answer a blank line stands
between two works."""

from __future__ import annotations

import pytest

from medialib.lib import aicontents, chapters
from tests import blackbox

pytestmark = pytest.mark.pure

_FIXTURES = blackbox.DATA / "chapterTitles"


def test_a_collection_is_divided_where_its_works_begin():
    rows = (_FIXTURES / "collection.chapters").read_text(encoding="utf-8").splitlines()
    titles = [title for _start, title in chapters._row_chapters(rows)]
    recorded = (_FIXTURES / "collection.works").read_text(encoding="utf-8")
    assert ["\n".join(titles[at] for at in work)
            for work in aicontents.works(titles)] == recorded.rstrip("\n").split("\n\n")
