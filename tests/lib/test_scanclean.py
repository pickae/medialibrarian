"""Tests for medialib.lib.scanclean - specks covered, and the words guarded.

What is pinned: what lies on a word that is read worse without it stays, all of
it does where the page is read worse, and a patch goes where the speck lies
however the page is turned, in the colour of the paper there.
"""

from __future__ import annotations

import re
from typing import NamedTuple

import pytest

from medialib.lib import pagedirt, pdfobjects, pdfocr, scanclean
from medialib.lib.pagedirt import Mark
from medialib.lib.pdfocr import Found, Greys
from medialib.lib.pdftextlayer import Box, Word

ON_WORD, AWAY = Mark(120, 110, 123, 113, 9), Mark(500, 700, 503, 703, 9)


def _word(text, left=100, sure=95.0, top=100):
    box = Box(left, top, left + 20 * len(text), top + 30)
    return Found(box, [Word(text, box)], sure)


@pytest.mark.pure
@pytest.mark.parametrize("after,spoiled", [
    ([_word("harbour")], False),
    ([_word("harbour", sure=82)], False),
    ([_word("harbour", sure=70)], True),
    ([_word("harbou")], True),
    ([_word("har"), _word("bour", left=160)], False),
    ([], True),
    ([_word("harbour", top=300)], True)],
    ids=["the same", "a little less sure", "much less sure", "a letter less",
         "in two", "gone", "elsewhere"])
def test_a_word_read_worse(after, spoiled):
    assert bool(scanclean.worse([_word("harbour")], after)) is spoiled


@pytest.mark.pure
@pytest.mark.parametrize("word", [_word("harbour", sure=60), _word("...")])
def test_a_word_that_was_not_sure_is_no_loss(word):
    assert scanclean.worse([word], []) == []


@pytest.mark.fs
class TestSpecks:
    others = [_word("word%d" % at, top=200 + 40 * at) for at in range(10)]

    def _specks(self, tmp_path, monkeypatch, before, after):
        path = str(tmp_path / "page.pgm")
        with open(path, "wb") as handle:
            handle.write(b"P5\n800 900\n255\n" + b"\0" * 720000)
        readings = [before, after]

        def read(_path, languages):
            assert languages == "eng"
            if len(readings) == 1:
                painted: Greys = pdfocr.read_picture(path)
                assert painted.pixels[111 * 800 + 121] == 250
            return readings.pop(0)
        monkeypatch.setattr(pagedirt, "on_page",
                            lambda *_args: [ON_WORD, AWAY])
        monkeypatch.setattr(pagedirt, "paper", lambda _path: 250)
        monkeypatch.setattr(pdfocr, "words_on", read)
        return scanclean.specks(path, "eng")

    def test_they_go_where_the_words_are_read_as_well(self, tmp_path, monkeypatch):
        read = [_word("harbour"), *self.others]
        assert self._specks(tmp_path, monkeypatch, read, read) == [ON_WORD, AWAY]

    def test_one_on_a_word_read_worse_stays(self, tmp_path, monkeypatch):
        words = [*self.others * 10]
        assert self._specks(
            tmp_path, monkeypatch, [_word("harbour"), *words],
            [_word("harbou"), *words]) == [AWAY]

    def test_all_stay_where_the_page_is_read_worse(self, tmp_path, monkeypatch):
        assert self._specks(tmp_path, monkeypatch, self.others,
                            self.others[1:]) == []


class _Shown(NamedTuple):
    """Stands in for a PDF of one page, and keeps what is drawn over it."""

    pages: list[pdfobjects.Page]
    drawn: list[bytes]

    def enclose(self, _page, before, after):
        self.drawn.append(before + b"|" + after)


@pytest.mark.pure
@pytest.mark.parametrize("own", [0, 90, 180, 270])
@pytest.mark.parametrize("turned", [0, 90, 180, 270])
def test_the_patch_lies_where_the_speck_does(own, turned):
    """The speck is near the top left of the upright page, on yellow paper."""
    crop = (10.0, 20.0, 310.0, 620.0)
    page = pdfobjects.Page("3 0 R", crop, own)
    wide, high = (600, 300) if own % 180 else (300, 600)
    # The page as it was before it was turned: yellow where the speck lies.
    corner = {0: (0, 0), 90: (0, 1), 180: (1, 1), 270: (1, 0)}[turned]
    colours = b"".join(
        bytes((240, 220, 160)) if (x * 2 // (wide // 10), y * 2 // (high // 10))
        == corner else bytes((250, 250, 250))
        for y in range(high // 10) for x in range(wide // 10))
    document = _Shown([page], [])
    scanclean.cover(document, 1, [Mark(151, 201, 159, 209, 60)], turned,
                    scanclean.Colours(wide // 10, high // 10, colours))
    drawn, = document.drawn
    colour, box = re.fullmatch(
        rb"q\n\|\nQ\nq (.*) rg (.*) re f Q\n", drawn).groups()
    assert colour == b"0.941 0.863 0.627"
    left, bottom, across, up = map(float, box.split())
    looked_at = page._replace(turned=(own + turned) % 360)
    top = 300 if looked_at.turned % 180 else 600
    assert (across, up) == (pytest.approx(2.4, abs=0.02),) * 2
    assert [left, bottom] == pytest.approx(
        looked_at.placed(36, top - 50.4, 38.4, top - 48)[:2], abs=0.02)


@pytest.mark.pure
def test_paper_without_colour_gets_a_grey():
    colours = scanclean.Colours(10, 10, bytes((230, 231, 232)) * 100)
    assert colours.around(0.99, 0.0) == (0.906,)
