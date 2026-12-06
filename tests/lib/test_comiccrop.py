"""Tests for medialib.lib.comiccrop: which pages of a book stand out, and the
crop that brings each in line - all on hand-made masks, no ImageMagick."""

from __future__ import annotations

import pytest

from medialib.lib import comiccrop
from medialib.lib.comiccrop import Majority, Mask, Page

pytestmark = pytest.mark.pure

W, H = 1000, 1400


def _page(output, name="p.jpg", trim=None, paper="white", size=(W, H)):
    return Page(name, size[0], size[1], output, trim, paper)


def _mask(boxes, width=W // 4, height=H // 4, page=(W, H)):
    """A quarter-size mask with ink in each of <boxes> (in cells)."""
    data = bytearray(width * height)
    for left, top, right, bottom in boxes:
        for y in range(top, bottom):
            data[y * width + left:y * width + right] = b"\xff" * (right - left)
    return Mask(width, height, bytes(data), page[0], page[1])


_MAJORITY = Majority(0.90, 0.92, 0.01, 0.01, 40)


class TestSurvey:
    def test_the_majority_is_the_median_share_of_each_orientation(self):
        pages = [_page((50, 56, 950, 1344), "%d.jpg" % at) for at in range(9)]
        pages.append(_page((0, 0, W, H), "odd.jpg"))
        found = comiccrop.survey(pages)
        assert set(found) == {False}
        assert found[False].width == pytest.approx(0.90)
        assert found[False].height == pytest.approx(0.92)
        assert found[False].tolerance_w == comiccrop.MIN_TOLERANCE

    def test_too_few_pages_of_an_orientation_have_no_majority(self):
        pages = [_page((0, 0, 2000, 1400), "s%d.jpg" % at, size=(2000, 1400))
                 for at in range(comiccrop.MIN_GROUP - 1)]
        assert comiccrop.survey(pages) == {}

    def test_the_book_s_own_spread_widens_the_tolerance(self):
        widths = [800, 820, 840, 860, 880, 900, 920, 940]
        pages = [_page((0, 0, w, H), "%d.jpg" % w) for w in widths]
        found = comiccrop.survey(pages)[False]
        assert found.tolerance_w > comiccrop.MIN_TOLERANCE


class TestOutliers:
    def test_only_the_pages_off_the_majority_stand_out(self):
        usual = _page((50, 56, 950, 1344))
        speck = _page((50, 56, 990, 1344), "speck.jpg")
        found = comiccrop.outliers([usual, speck], {False: _MAJORITY})
        assert [page.name for page, _m, _why in found] == ["speck.jpg"]
        assert "wider" in found[0][2]

    def test_a_page_without_paper_is_never_one(self):
        dark = _page((0, 0, W, H), "dark.jpg", paper="")
        assert comiccrop.outliers([dark], {False: _MAJORITY}) == []


class TestPlan:
    def test_specks_aside_the_crop_is_the_ink_plus_the_margin(self):
        # Ink from cells 12..238 across and 14..336 down: 48..952, 56..1344.
        page = _page((50, 56, 990, 1344))
        plan = comiccrop.plan(page, _MAJORITY, _mask([(12, 14, 238, 336)]))
        assert plan is not None and not plan.framed
        assert plan.content == (48, 56, 952, 1344)
        assert plan.box == (38, 46, 962, 1354)
        assert plan.strips == []

    def test_content_smaller_than_the_frame_gets_the_frame(self):
        # A small picture in the middle: the book's 900x1288 frame around it.
        page = _page((0, 0, W, H))
        plan = comiccrop.plan(page, _MAJORITY, _mask([(100, 150, 150, 200)]))
        assert plan is not None and plan.framed
        left, top, right, bottom = plan.box
        assert (right - left, bottom - top) == (900, 1288)
        assert left <= plan.content[0] and plan.content[2] <= right

    def test_smaller_in_one_direction_is_enough_to_be_framed(self):
        # Narrow but full height: the frame's width, the content's height.
        page = _page((0, 0, W, H))
        plan = comiccrop.plan(page, _MAJORITY, _mask([(100, 2, 150, 348)]))
        assert plan is not None and plan.framed
        assert plan.box[2] - plan.box[0] == 900
        assert plan.box[1] <= plan.content[1] and plan.box[3] >= plan.content[3]

    def test_a_band_set_apart_at_a_wide_edge_is_offered(self):
        # A hair at the top (rows 1-2), plain paper, then the content.
        page = _page((0, 0, W, H))
        mask = _mask([(20, 1, 230, 3), (12, 14, 238, 340)])
        plan = comiccrop.plan(page, Majority(0.90, 0.90, 0.01, 0.01, 40), mask)
        assert plan is not None
        sides = {strip.side: strip for strip in plan.strips}
        assert set(sides) == {"top"}
        assert sides["top"].edge == 56 - page.border
        assert comiccrop.cut(plan.box, sides["top"])[1] == 46

    def test_an_empty_mask_has_no_plan(self):
        assert comiccrop.plan(_page((0, 0, W, H)), _MAJORITY, _mask([])) is None


class TestBoxes:
    def test_restored_only_widens(self):
        assert comiccrop.restored((10, 10, 90, 90), (0, 20, 100, 80),
                                  {"left", "top", "right"}) == (0, 10, 100, 90)

    def test_a_pgm_is_read(self):
        blob = b"P5\n# made\n3 2\n255\n" + bytes([0, 1, 2, 3, 4, 5])
        assert comiccrop.parse_pgm(blob) == (3, 2, bytes([0, 1, 2, 3, 4, 5]))
        assert comiccrop.parse_pgm(b"P6\n1 1\n255\n\0\0\0") is None
        assert comiccrop.parse_pgm(b"P5\n3 2\n255\n\0") is None
