"""Tests for medialib.lib.pageorder."""

import random

import pytest

from medialib.lib.pageorder import archive_key, is_cover_name, page_key

pytestmark = pytest.mark.pure


@pytest.mark.parametrize("pages", [
    ["p1.jpg", "p2.jpg", "p10.jpg"],
    ["Salt 001.jpg", "SaltScan-0001.jpg"],
    ["Coast 001.jpg", "Coast 002.jpg", "Coaste 003.jpg"],
    ["page 01.jpg", "page 02.jpg", "XXX_tag.jpg"],
    ["p_000.jpg", "p_000a.jpg", "p_001.jpg"],
    ["54 copy.jpg", "54a.jpg", "55.jpg"],
    ["1/p9.jpg", "2/p1.jpg", "10/p1.jpg"],
    ["a/p1.jpg", "a b/p1.jpg"],
    ["01.jpg", "1.jpg", "\u00b3.jpg"],
    ["cover.jpeg", "00001.jpeg", "00002.jpeg"],
    ["Front Cover.jpg", "!note.jpg", "a.jpg", "back cover.jpg"],
    ["b/cover.jpeg", "b/images/00001.jpeg"],
    ["1/cover.jpg", "1/p1.jpg", "2/cover.jpg", "2/p1.jpg"],
])
def test_the_reading_order(pages):
    shuffled = list(pages)
    random.Random(1).shuffle(shuffled)
    assert sorted(shuffled, key=page_key) == pages


def test_a_reader_shows_a_named_cover_where_its_name_sorts():
    pages = ["cover.jpg", "001.jpg"]
    assert sorted(pages, key=archive_key) == ["001.jpg", "cover.jpg"]


@pytest.mark.parametrize("name, expected", [
    ("cover.avif", True),
    ("/a/b/COVER.jpg", True),
    ("front_cover.jpg", True),
    ("cover-front.jpg", True),
    ("back cover.jpg", False),
    ("cover gallery.jpg", False),
    ("cover (1).jpg", False),
    ("discover.jpg", False),
    ("cover/001.jpg", False),
])
def test_only_a_name_that_is_the_cover_counts(name, expected):
    assert is_cover_name(name) is expected
