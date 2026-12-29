"""Which pages convert-comics crops again after the trim: those it left whole, by
their ink or to the book's frame, and never looser; and which bands at an edge the
model is shown."""

from __future__ import annotations

import pytest

from medialib.cli import convert_comics as cc
from medialib.cli.convert_images import trim_verdict
from medialib.lib import pageframe
from medialib.lib.pageframe import Frame, Page
from medialib.lib.pageink import Mask

pytestmark = pytest.mark.pure

W, H = 1000, 1400


def _page(output, name="p.jpg", trim=None, paper="white", size=(W, H), plain=True):
    return Page(name, size[0], size[1], output, trim, paper, plain)


def _mask(boxes, width=W // 4, height=H // 4, page=(W, H)):
    """A quarter-size mask with ink in each of <boxes> (in cells)."""
    data = bytearray(width * height)
    for left, top, right, bottom in boxes:
        for y in range(top, bottom):
            data[y * width + left:y * width + right] = b"\xff" * (right - left)
    return Mask(width, height, bytes(data), page[0], page[1])


_FRAME = Frame(0.90, 0.92, 0.01, 0.01, 40)


WHOLE = (0, 0, W, H)


class TestInkCrop:
    def test_a_page_left_whole_is_cropped_to_its_ink_and_the_margin(self):
        # The trim took nothing at the top and bottom, so it left the page whole.
        box, how = cc.ink_crop(_page(WHOLE, trim=(48, 4, 952, 1396)), _FRAME)
        assert box == (38, 0, 962, H) and how.startswith("cropped")

    def test_a_page_the_trim_cut_keeps_that_crop(self):
        page = _page((200, 300, 700, 900), trim=(210, 310, 690, 890))
        assert cc.ink_crop(page, _FRAME) == (page.box, "")

    def test_a_small_picture_gets_the_frame(self):
        box, how = cc.ink_crop(_page(WHOLE, trim=(400, 600, 600, 800)), _FRAME)
        assert (box[2] - box[0], box[3] - box[1]) == (900, 1288)
        assert box[0] <= 400 and box[2] >= 600 and how.startswith("framed")

    def test_smaller_in_one_direction_is_enough_to_be_framed(self):
        box, how = cc.ink_crop(_page(WHOLE, trim=(400, 8, 600, 1392)), _FRAME)
        assert box[2] - box[0] == 900 and how.startswith("framed")
        assert box[1] <= 8 and box[3] >= 1392

    @pytest.mark.parametrize("wide,framed", [(728, True), (760, False)])
    def test_the_frame_is_for_content_below_the_share_of_it(self, wide, framed):
        # The frame is 900 wide, and 85 % of it 765: with the margin the content is
        # 748 or 780 wide.
        left = (W - wide) // 2
        _box, how = cc.ink_crop(_page(WHOLE, trim=(left, 56, left + wide, 1344)), _FRAME)
        assert how.startswith("framed") is framed

    @pytest.mark.parametrize("page", [
        _page(WHOLE, trim=(12, 0, 992, H)), _page(WHOLE), _page(
            WHOLE, trim=(200, 300, 700, 900), plain=False)],
        ids=["less than a hundredth", "no box", "a dark margin"])
    def test_a_page_that_stays_whole(self, page):
        assert cc.ink_crop(page, _FRAME) == (WHOLE, "")

    @pytest.mark.parametrize("usual", [0.90, 0.94, 0.96, 0.98, 1.0])
    def test_no_page_the_trim_cut_comes_out_looser(self, usual):
        """Every size the trim accepts, in a book of each usual size."""
        frame = Frame(usual, usual, 0.01, 0.01, 40)
        for wide in range(W // 5, W, 40):
            for high in range(H // 5, H, 56):
                left, top = (W - wide) // 2, (H - high) // 2
                trim = left, top, left + wide, top + high
                verdict, _colour, border, _light = trim_verdict(
                    W, H, (wide, high), lambda: ("white", 100.0))
                if verdict == "blank":
                    continue
                kept = (pageframe.around(trim, border, _page(WHOLE))
                        if verdict == "trimmed" else WHOLE)
                box, _how = cc.ink_crop(_page(kept, trim=trim), frame)
                assert pageframe.area(box) <= pageframe.area(kept)
                assert verdict != "trimmed" or box == kept
                assert box[0] <= left and box[1] <= top


class TestCropPlan:
    def test_a_band_set_apart_at_a_wide_edge_is_offered(self):
        # A hair at the top (rows 1-2), plain paper, then the content.
        page = _page(WHOLE)
        mask = _mask([(20, 1, 230, 3), (12, 14, 238, 340)])
        plan = cc.crop_plan(page, Frame(0.90, 0.90, 0.01, 0.01, 40), mask)
        assert plan is not None and plan.box == WHOLE and plan.how == ""
        sides = {band.side: band for band in plan.bands}
        assert set(sides) == {"top"}
        assert sides["top"].edge == 56 - 10
        assert pageframe.cut(plan.box, sides["top"])[1] == 46

    def test_an_empty_mask_has_no_plan(self):
        assert cc.crop_plan(_page(WHOLE), _FRAME, _mask([])) is None

    def test_ink_outside_the_trim_s_box_is_no_content(self):
        assert cc.crop_plan(_page(WHOLE, trim=(960, 0, W, H)), _FRAME,
                            _mask([(12, 14, 238, 336)])) is None

    def test_the_bands_are_offered_left_and_right_before_top_and_bottom(self):
        mask = _mask([(20, 30, 230, 320), (2, 100, 4, 120), (246, 100, 248, 120),
                      (100, 2, 120, 4), (100, 346, 120, 348)])
        plan = cc.crop_plan(_page(WHOLE), _FRAME, mask)
        assert plan is not None
        assert [(band.side, band.edge) for band in plan.bands] == [
            ("left", 70), ("right", 930), ("top", 110), ("bottom", 1290)]
