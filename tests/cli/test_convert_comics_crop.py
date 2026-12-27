"""Tests for the crop convert-comics proposes for a page that stands out from
its book: which pages get the book's frame, and which bands are offered - all
on hand-made masks."""

from __future__ import annotations

import pytest

from medialib.cli import convert_comics as cc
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


class TestCropPlan:
    def test_specks_aside_the_crop_is_the_ink_plus_the_margin(self):
        # Ink from cells 12..238 across and 14..336 down: 48..952, 56..1344.
        page = _page((50, 56, 990, 1344))
        plan = cc.crop_plan(page, _FRAME, _mask([(12, 14, 238, 336)]))
        assert plan is not None and not plan.framed
        assert plan.content == (48, 56, 952, 1344)
        assert plan.box == (38, 46, 962, 1354)
        assert plan.bands == []

    def test_content_smaller_than_the_frame_gets_the_frame(self):
        # A small picture in the middle: the book's 900x1288 frame around it.
        page = _page((0, 0, W, H))
        plan = cc.crop_plan(page, _FRAME, _mask([(100, 150, 150, 200)]))
        assert plan is not None and plan.framed
        left, top, right, bottom = plan.box
        assert (right - left, bottom - top) == (900, 1288)
        assert left <= plan.content[0] and plan.content[2] <= right

    def test_smaller_in_one_direction_is_enough_to_be_framed(self):
        # Narrow but full height: the frame's width, the content's height.
        page = _page((0, 0, W, H))
        plan = cc.crop_plan(page, _FRAME, _mask([(100, 2, 150, 348)]))
        assert plan is not None and plan.framed
        assert plan.box[2] - plan.box[0] == 900
        assert plan.box[1] <= plan.content[1] and plan.box[3] >= plan.content[3]

    @pytest.mark.parametrize("cells, framed", [(182, True), (188, False)])
    def test_the_frame_is_for_content_below_the_share_of_it(self, cells,
                                                            framed):
        # The frame is 900 wide, and 85 % of it 765: with the margin the
        # content is 748 or 772 wide.
        left = (W // 4 - cells) // 2
        plan = cc.crop_plan(_page((0, 0, W, H)), _FRAME,
                            _mask([(left, 14, left + cells, 336)]))
        assert plan is not None and plan.framed is framed

    def test_a_band_set_apart_at_a_wide_edge_is_offered(self):
        # A hair at the top (rows 1-2), plain paper, then the content.
        page = _page((0, 0, W, H))
        mask = _mask([(20, 1, 230, 3), (12, 14, 238, 340)])
        plan = cc.crop_plan(page, Frame(0.90, 0.90, 0.01, 0.01, 40), mask)
        assert plan is not None
        sides = {band.side: band for band in plan.bands}
        assert set(sides) == {"top"}
        assert sides["top"].edge == 56 - 10
        assert pageframe.cut(plan.box, sides["top"])[1] == 46

    def test_an_empty_mask_has_no_plan(self):
        assert cc.crop_plan(_page((0, 0, W, H)), _FRAME, _mask([])) is None

    def test_ink_outside_the_trim_s_box_is_no_content(self):
        mask = _mask([(12, 14, 238, 336)])
        plan = cc.crop_plan(_page((0, 0, W, H), trim=(51, 58, 949, 1341)),
                            _FRAME, mask)
        assert plan is not None
        assert plan.content == (51, 58, 949, 1341)
        assert plan.box == (41, 48, 959, 1351)
        assert cc.crop_plan(_page((0, 0, W, H), trim=(960, 0, W, H)), _FRAME,
                            mask) is None

    def test_the_bands_are_offered_left_and_right_before_top_and_bottom(self):
        mask = _mask([(20, 30, 230, 320), (2, 100, 4, 120), (246, 100, 248, 120),
                      (100, 2, 120, 4), (100, 346, 120, 348)])
        plan = cc.crop_plan(_page((0, 0, W, H)), _FRAME, mask)
        assert plan is not None and not plan.framed
        assert [(band.side, band.edge) for band in plan.bands] == [
            ("left", 70), ("right", 930), ("top", 110), ("bottom", 1290)]
