"""Tests for medialib.lib.pageframe: which pages of a set stand out, the two
boxes for one of them, and the bands at its edges - all on hand-made masks."""

from __future__ import annotations

import pytest

from medialib.lib import pageframe
from medialib.lib.pageframe import Frame, Page
from medialib.lib.pageink import Mask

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


_FRAME = Frame(0.90, 0.92, 0.01, 0.01, 40)


class TestSurvey:
    def test_the_frame_is_the_median_share_of_each_orientation(self):
        pages = [_page((50, 56, 950, 1344), "%d.jpg" % at) for at in range(9)]
        pages.append(_page((0, 0, W, H), "odd.jpg"))
        found = pageframe.survey(pages)
        assert set(found) == {False}
        assert found[False].width == pytest.approx(0.90)
        assert found[False].height == pytest.approx(0.92)
        assert found[False].tolerance_w == pageframe.MIN_TOLERANCE

    def test_too_few_pages_of_an_orientation_have_no_frame(self):
        pages = [_page((0, 0, 2000, 1400), "s%d.jpg" % at, size=(2000, 1400))
                 for at in range(pageframe.MIN_GROUP - 1)]
        assert pageframe.survey(pages) == {}

    def test_the_set_s_own_spread_widens_the_tolerance(self):
        widths = [800, 820, 840, 860, 880, 900, 920, 940]
        pages = [_page((0, 0, w, H), "%d.jpg" % w) for w in widths]
        found = pageframe.survey(pages)[False]
        assert found.tolerance_w > pageframe.MIN_TOLERANCE


class TestOutliers:
    def test_only_the_pages_off_the_frame_stand_out(self):
        usual = _page((50, 56, 950, 1344))
        speck = _page((50, 56, 990, 1344), "speck.jpg")
        found = pageframe.outliers([usual, speck], {False: _FRAME})
        assert [page.name for page, _m, _why in found] == ["speck.jpg"]
        assert "wider" in found[0][2]

    def test_a_page_without_paper_is_never_one(self):
        dark = _page((0, 0, W, H), "dark.jpg", paper="")
        assert pageframe.outliers([dark], {False: _FRAME}) == []


class TestTheTwoBoxes:
    def test_around_is_the_content_and_its_margin_as_far_as_the_page_goes(self):
        page = _page((0, 0, W, H))
        assert pageframe.around((48, 56, 952, 1344), 10, page) == (
            38, 46, 962, 1354)
        assert pageframe.around((4, 56, 996, 1395), 10, page) == (
            0, 46, 1000, 1400)

    @pytest.mark.parametrize("content, expected", [
        # Centred on the content.
        ((400, 600, 600, 800), (50, 56, 950, 1344)),
        # Moved back onto the page.
        ((20, 30, 220, 230), (0, 0, 900, 1288)),
        ((790, 1200, 990, 1390), (100, 112, 1000, 1400)),
        # Widened to content that runs past it, and to the page at most.
        ((400, 8, 600, 1392), (50, 0, 950, 1400)),
        ((400, 30, 601, 1361), (50, 20, 950, 1371)),
    ])
    def test_framed_lays_the_frame_over_the_content(self, content, expected):
        assert pageframe.framed(content, 10, _FRAME,
                                _page((0, 0, W, H))) == expected


class TestBands:
    # Two cells of ink at each side of a block, four cells of paper between.
    _MASK = _mask([(20, 30, 230, 320), (14, 100, 16, 120), (234, 100, 236, 120),
                   (100, 24, 120, 26), (100, 324, 120, 326)])
    _BOX = (56, 96, 944, 1304)

    def test_each_side_s_band_and_where_the_box_goes_without_it(self):
        found = pageframe.bands(self._MASK, self._BOX, 10, pageframe.SIDES)
        assert [(band.side, band.region, band.edge) for band in found] == [
            ("left", (56, 96, 64, 1304), 70),
            ("top", (56, 96, 944, 104), 110),
            ("right", (936, 96, 944, 1304), 930),
            ("bottom", (56, 1296, 944, 1304), 1290)]
        box = self._BOX
        for band in found:
            box = pageframe.cut(box, band)
        assert box == (70, 110, 930, 1290)

    def test_only_the_sides_asked_for_in_that_order(self):
        found = pageframe.bands(self._MASK, self._BOX, 10, ("right", "top"))
        assert [band.side for band in found] == ["right", "top"]

    @pytest.mark.parametrize("boxes", [
        [(20, 30, 230, 320)],                           # nothing apart
        [(20, 30, 230, 320), (16, 30, 18, 320)],        # too little paper
        [(40, 30, 230, 320), (10, 30, 26, 320)],        # too deep
    ])
    def test_what_is_no_band(self, boxes):
        left = min(box[0] for box in boxes)
        assert pageframe.bands(_mask(boxes), (4 * left, 120, 920, 1280), 10,
                               ("left",)) == []

    def test_cutting_a_band_never_widens_the_box(self):
        band = pageframe.Band("left", (0, 0, 8, H), 30)
        assert pageframe.cut((50, 0, W, H), band) == (50, 0, W, H)
