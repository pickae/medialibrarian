"""Which pages convert-comics crops again after the trim: those it left whole, by
their ink or to the book's frame, and never looser."""

from __future__ import annotations

import json
import os
import pathlib

import pytest

from medialib.cli import convert_comics as cc
from medialib.cli.convert_images import trim_verdict
from medialib.lib import pageframe
from medialib.lib.pageframe import Frame, Page

pytestmark = pytest.mark.pure

W, H = 1000, 1400


def _page(output, name="p.jpg", trim=None, size=(W, H), plain=True):
    return Page(name, size[0], size[1], output, trim, plain)


_FRAME = Frame(0.90, 0.92)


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
        frame = Frame(usual, usual)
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


class TestOneBook:
    def test_a_page_left_whole_is_cropped_by_its_ink(
            self, tmp_path, monkeypatch):
        book = tmp_path / "book"
        book.mkdir()
        for number in range(6):
            (book / ("p%d.jpg" % number)).write_bytes(b"x")
        usual = Page("", W, H, (40, 60, 960, 1340), (50, 70, 950, 1330), True)
        monkeypatch.setattr(cc, "_crop_page", lambda path, root, fuzz: (path, Page(
            os.path.basename(path), W, H, *(
                ((0, 0, W, H), (48, 4, 952, 1396)) if path.endswith("p3.jpg")
                else (usual.box, usual.trim)), True)))
        state = cc.Run(counters=cc.Counters(str(tmp_path)), keep_pages=False, fuzz=10)
        crops = state._settle_crops(str(book), "book.cbz")
        assert json.loads(pathlib.Path(crops).read_text()) == {
            "p3.jpg": [924, 1400, 38, 0]}
        assert state.counters.read("pagesRecropped") == 1

    def test_with_a_card_the_pages_it_reads_are_measured_there(self, tmp_path,
                                                               monkeypatch):
        """The card's --identify measures the JPEG, PNG and WebP pages, specks
        left out; only the others are decoded on the CPU."""
        book = tmp_path / "book"
        book.mkdir()
        for name in ("a.jpg", "b.png", "c.tif"):
            (book / name).write_bytes(b"x")
        asked = {}

        def identify(encoder, paths, extra=()):
            asked["paths"], asked["extra"] = sorted(paths), list(extra)
            return {path: {"width": W, "height": H, "trim": {
                "verdict": "cut", "box": "900x1300+50+100",
                "keep": "920x1320+40+90", "corners": [
                    {"rgb": [255, 255, 255], "lightness": 100}] * 4}}
                for path in paths if path.endswith(".jpg")}

        monkeypatch.setattr(cc.av1gpu, "identify", identify)
        on_cpu = []
        monkeypatch.setattr(cc, "_crop_page", lambda path, root, fuzz: (
            on_cpu.append(path) or (path, Page(
                path.rpartition("/")[2], W, H, (0, 0, W, H), None))))
        state = cc.Run(counters=cc.Counters(str(tmp_path)), keep_pages=False,
                       fuzz=10, card="av1gpu")
        pages = dict(state._measure_crops(str(book)))
        assert asked["paths"] == [str(book / "a.jpg"), str(book / "b.png")]
        assert "--trim-specks" in asked["extra"]
        assert sorted(on_cpu) == [str(book / "b.png"), str(book / "c.tif")]
        assert pages[str(book / "a.jpg")] == Page("a.jpg", W, H, (40, 90, 960, 1410),
                            (50, 100, 950, 1400), True)

    @pytest.mark.parametrize("mode, measured", [
        ("auto", True), ("off", False), ("always", False)])
    def test_the_card_s_call_measures_the_colour_too(
            self, tmp_path, monkeypatch, mode, measured):
        """Under -g auto, in the one call; which pages are greyscale is left
        for convert-images."""
        book = tmp_path / "book"
        book.mkdir()
        for name in ("Cover.jpg", "page.jpg", "odd.png"):
            (book / name).write_bytes(b"x")
        chroma = {"Cover.jpg": {"chroma_p99": 90}, "page.jpg": {"chroma_p99": 2,
                                                         "chroma_max": 9},
                  "odd.png": {}}
        asked = []
        monkeypatch.setattr(cc.av1gpu, "supports_identify_chroma",
                            lambda _encoder: True)
        monkeypatch.setattr(
            cc.av1gpu, "identify", lambda _encoder, paths, extra=(): (
                asked.extend(extra) or {path: chroma[os.path.basename(path)]
                                        for path in paths
                                        if "--identify-chroma" in extra}))
        monkeypatch.setattr(cc, "_crop_page", lambda *_a: None)
        state = cc.Run(fuzz=10, card="av1gpu", grayscale=mode)
        state._measure_crops(str(book))
        assert ("--identify-chroma" in asked) is measured
        gray = pathlib.Path(cc._gray_file(str(book)))
        assert gray.exists() is measured
        if measured:
            assert json.loads(gray.read_text()) == {
                "cover.jpg": [False, "chroma 90"],
                "page.jpg": [True, "chroma 2"]}

    def test_a_page_the_card_found_blank_is_left_out(self):
        assert cc._card_page("/b/x.jpg", "/b", {
            "width": W, "height": H, "trim": {"verdict": "blank"}}) is None

    @pytest.mark.parametrize("pages,keep", [(4, False), (9, True)])
    def test_a_short_book_and_a_kept_one_are_not_measured(self, tmp_path,
                                                          monkeypatch, pages, keep):
        monkeypatch.setattr(cc.pageframe, "MIN_GROUP", 5)
        for number in range(pages):
            (tmp_path / ("p%d.jpg" % number)).write_bytes(b"")
        monkeypatch.setattr(cc, "_crop_page", lambda *_a: pytest.fail("measured"))
        state = cc.Run(keep_pages=keep)
        assert state._settle_crops(str(tmp_path), "book.cbz") == ""
