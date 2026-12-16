"""Tests for medialib.lib.pageorder."""

import random

import pytest

from medialib.lib.pageorder import page_key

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
])
def test_the_reading_order(pages):
    shuffled = list(pages)
    random.Random(1).shuffle(shuffled)
    assert sorted(shuffled, key=page_key) == pages
