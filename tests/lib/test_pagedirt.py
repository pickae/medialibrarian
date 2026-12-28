"""Tests for medialib.lib.pagedirt - which marks on a scanned page are dirt.

What is pinned: specks go, tiny ones anywhere and larger ones only away from
print and only where a page has several; what is arranged as print is stays,
and so does what is left of a stroke too faint to be dark all along.
"""

from __future__ import annotations

import random
import shutil
import subprocess

import pytest

from medialib.lib import imagemagick, pagedirt
from medialib.lib.pagedirt import Mark

WIDTH, HEIGHT = 2480, 3508


def _mark(left, top, width, height=0, area=0):
    height = height or width
    return Mark(left, top, left + width, top + height, area or width * height)


def _text(top=1000, left=400, letters=40):
    return [_mark(left + 30 * at, top, 20, 30, 300) for at in range(letters)]


def _dirt(*found, faint=None, dpi=300):
    return pagedirt.dirt(found, found if faint is None else faint,
                         WIDTH, HEIGHT, dpi)


LONE = [_mark(400 + 300 * at, 2000 + 170 * (at % 3), 6) for at in range(5)]


@pytest.mark.pure
class TestDirt:
    def test_a_tiny_speck_on_bare_paper_goes(self):
        speck = _mark(1200, 2500, 3)
        assert _dirt(*_text(), speck) == {speck}

    def test_larger_ones_go_where_there_are_several(self):
        assert _dirt(*_text(), *LONE) == set(LONE)
        assert _dirt(*_text(), *LONE[1:]) == set()

    def test_larger_ones_near_print_stay(self):
        beside = _mark(1610, 1010, 6)
        assert _dirt(*_text(), beside, *LONE) == set(LONE)

    def test_the_dot_of_a_thin_letter_stays_on_a_clean_page(self):
        dot = _mark(405, 990, 3)
        assert _dirt(*_text(), dot) == set()

    def test_specks_beside_print_go_on_a_dusty_page(self):
        some = random.Random(3)
        dust = [_mark(some.randrange(200, WIDTH - 200),
                      some.randrange(1200, HEIGHT - 200), 2) for _ in range(900)]
        beside = _mark(405, 990, 3)
        gone = _dirt(*_text(), *dust, beside)
        assert beside in gone
        assert len(gone) > 800

    @pytest.mark.parametrize("kept", [
        [_mark(400 + 12 * at, 2800 + at % 2, 3, 9, 20) for at in range(20)],
        [_mark(400 + 9 * (at % 6), 2800 + 9 * (at // 6), 3) for at in range(30)],
        [_mark(1200, 2500, 12, 2)],
        [_mark(1200 + 20 * at, 2500, 5) for at in range(3)],
    ], ids=["a faint line", "a stamp", "part of a minus", "an ellipsis"])
    def test_what_is_arranged_as_print_is_stays(self, kept):
        assert _dirt(*_text(), *LONE, *kept) == set(LONE)

    def test_a_dot_between_the_words_of_a_heading_stays(self):
        words = [*_text(letters=3), *_text(left=640, letters=5)]
        dot = _mark(560, 1012, 7)
        assert _dirt(*words, dot, *LONE) == set(LONE)

    def test_what_is_left_of_a_faint_stroke_stays(self):
        piece, speck = _mark(1200, 2500, 3), _mark(1500, 2500, 3)
        stroke, blur = _mark(1180, 2480, 60, 40), _mark(1499, 2499, 5, area=11)
        assert _dirt(piece, speck, faint=[*_text(), stroke, blur]) == {blur}

    def test_a_dark_dot_is_as_large_as_the_piece_it_is_in(self):
        """Pencil breaks up into pieces, each with darker dots in it."""
        dots = [_mark(405 + 90 * at, 985, 2) for at in range(6)]
        pieces = [_mark(400 + 90 * at, 980, 14, 12, 90) for at in range(6)]
        some = random.Random(3)
        dust = [_mark(some.randrange(200, WIDTH - 200),
                      some.randrange(1200, HEIGHT - 200), 2) for _ in range(900)]
        gone = _dirt(*dots, *dust, faint=[*_text(), *pieces, *dust])
        assert len(gone) > 800 and not gone & {*dots, *pieces}

    def test_faint_print_counts_as_print(self):
        dot = _mark(1610, 1010, 6)
        assert _dirt(dot, *LONE, faint=[*_text(), dot, *LONE]) == set(LONE)

    def test_so_does_writing_on_lines_that_reach_the_edge(self):
        dot = _mark(1610, 1010, 6)
        lines = _mark(0, 900, WIDTH, 800)
        assert _dirt(*_text(), dot, *LONE, faint=[lines, dot, *LONE]) == set(LONE)

    def test_the_lengths_follow_the_resolution(self):
        speck = _mark(1200, 2500, 5)
        assert _dirt(*_text(), speck, dpi=300) == set()
        assert _dirt(*_text(), speck, dpi=600) == {speck}


@pytest.mark.media
@pytest.mark.skipif(not (shutil.which("convert") or shutil.which("magick")),
                    reason="ImageMagick is not installed")
class TestOnPage:
    def _page(self, tmp_path, paper, ink):
        path = str(tmp_path / "page.pgm")
        draw = " ".join("rectangle %d,300 %d,330" % (at, at + 19)
                        for at in range(200, 900, 30))
        subprocess.run(imagemagick.convert_argv(
            ["-size", "1200x1600", "xc:gray(%d)" % paper, "-fill",
             "gray(%d)" % ink, "-draw", draw + " rectangle 600,1000 602,1002",
             "-depth", "8", path]), check=True)
        return path

    @pytest.mark.parametrize("paper", [160, 180, 210, 255])
    def test_the_same_goes_on_any_paper(self, tmp_path, paper):
        path = self._page(tmp_path, paper, 20)
        assert abs(pagedirt.paper(path) - paper) <= 4
        assert pagedirt.on_page(path, 1200, 1600) == [
            Mark(600, 1000, 603, 1003, 9)]

    def test_a_dark_sheet_is_left_alone(self, tmp_path):
        path = self._page(tmp_path, 95, 5)
        assert pagedirt.on_page(path, 1200, 1600) == []
