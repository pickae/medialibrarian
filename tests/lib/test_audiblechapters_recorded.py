"""Chapter names for a numbered recording from the list its seller publishes.

`tests/data/chapterTitles/published.json` is a real answer for a book of a
hundred chapters in parts, with the seller's own intro and outro around it; the
titles are placeholders."""

from __future__ import annotations

import pytest

from medialib.lib import audiblechapters
from tests import blackbox

pytestmark = pytest.mark.pure


@pytest.fixture
def book():
    return audiblechapters.parsed(
        (blackbox.DATA / "chapterTitles" / "published.json").read_text(encoding="utf-8"))


def _ripped(book):
    """Where the chapters start in a copy without the intro and the outro, and
    how long it plays."""
    starts = [max(0, start - book.intro) for start, _title in book.chapters]
    return starts, book.length - book.intro - book.outro


def test_the_intro_and_the_outro_are_read(book):
    assert (len(book.chapters), book.intro, book.outro) == (100, 3970, 4945)


def test_a_copy_without_intro_and_outro_takes_every_name(book):
    starts, length = _ripped(book)
    assert audiblechapters.lined_up(starts, length, book) \
        == [title for _start, title in book.chapters]


def test_a_recording_of_another_length_takes_none(book):
    starts, length = _ripped(book)
    assert audiblechapters.lined_up(starts, length + 60_000, book) is None
