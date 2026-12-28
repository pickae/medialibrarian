"""Tests for medialib.lib.aicomiccrop - the vision model's look at the crop
of the pages that stand out from their book - and its use in convert-comics.

The model is a stand-in that answers from a script; the ink mask and the
pictures are stood in for, so nothing here runs ImageMagick. What is pinned:
- marks in a strip are cut off, content in one is kept;
- a side the review finds content cut off on goes back where it was;
- an answer that cannot be read keeps the trim's crop;
- a book with nothing out of line asks no model;
- convert-comics hands convert-images the crops that changed.
"""

from __future__ import annotations

import contextlib
import json
import os
import pathlib

import pytest

from medialib.cli import convert_comics as cc
from medialib.lib import aicomiccrop, llmclient, modelmeter, pageink
from medialib.lib.pageframe import Frame, Page
from medialib.lib.pageink import Mask

pytestmark = pytest.mark.pure

W, H = 1000, 1400
_FRAME = Frame(0.90, 0.90, 0.01, 0.01, 40)


def _mask(boxes, width=W // 4, height=H // 4):
    data = bytearray(width * height)
    for left, top, right, bottom in boxes:
        for y in range(top, bottom):
            data[y * width + left:y * width + right] = b"\xff" * (right - left)
    return Mask(width, height, bytes(data), W, H)


class _Model:
    """A stand-in vision model answering each request with the next of
    ``answers`` (an exception is raised)."""

    name = model = "vision-stub"
    jobs = 1

    def lanes(self):
        return self.jobs

    def __init__(self, answers):
        self.answers = list(answers)
        self.asked: list[tuple[str, list[str]]] = []

    @contextlib.contextmanager
    def serving(self, log):
        yield self

    def sees_images(self):
        return True

    def ask(self, system, prompt, tally=None, images=(), **_options):
        self.asked.append((prompt, list(images)))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


@pytest.fixture
def pictures(monkeypatch):
    """Rendering stood in for: each picture is its destination's name."""
    monkeypatch.setattr(aicomiccrop, "render_strip",
                        lambda path, region, dest: dest)


def _review(page, model):
    """One page off its frame, reviewed by <model>."""
    return aicomiccrop._review_page(
        "p.jpg", page, _FRAME, "taller", "10%",
        aicomiccrop._Asker(model, modelmeter.Tally(), modelmeter.Spans()),
        plan=cc.crop_plan, least=cc.SPECK_CELLS)


def _hair_page(monkeypatch):
    """A page held out at the top by a hair set apart from its content."""
    page = Page("p.jpg", W, H, (0, 0, W, H), None, "white")
    mask = _mask([(20, 1, 230, 3), (12, 14, 238, 340)])
    monkeypatch.setattr(pageink, "ink_mask", lambda *_a: mask)
    return page


class TestAnswers:
    @pytest.mark.parametrize("answer,expected", [
        ('{"verdict": "marks", "why": "a hair"}', True),
        ('```json\n{"verdict": "content"}\n```', False),
        ('{"verdict": "maybe"}', None),
        ("no idea", None),
    ])
    def test_a_strip_answer(self, answer, expected):
        assert aicomiccrop.parse_strip(answer) is expected

    def test_a_review_answer(self):
        assert aicomiccrop.parse_review(
            '{"lost": ["Bottom", "middle"], "why": "page number"}') == (
                {"bottom"}, "page number")
        assert aicomiccrop.parse_review('[{"lost": [], "why": ""}]') == (
            set(), "")
        assert aicomiccrop.parse_review('{"why": "?"}') is None


class TestOnePage:
    def test_marks_are_cut_and_the_crop_reviewed(self, monkeypatch, pictures):
        page = _hair_page(monkeypatch)
        model = _Model(['{"verdict": "marks"}', '{"lost": []}'])
        outcome = _review(page, model)
        assert outcome.box is not None
        assert outcome.box[1] == 56 - 10
        assert "cut the marks at the top edge" in outcome.note
        # The review was shown the strips the crop cuts off, one per side.
        prompt, shown = model.asked[1]
        assert "Image 1 is the strip cut off the top edge" in prompt
        assert len(shown) == 1

    @pytest.mark.parametrize("before, after, change", [
        ((50, 50, 950, 1350), (60, 60, 940, 1340), "tighter"),
        ((60, 60, 940, 1340), (50, 50, 950, 1350), "looser"),
        ((50, 50, 950, 1350), (51, 50, 951, 1350), "same"),
        ((50, 50, 950, 1350), (50, 50, 950, 1351), "same"),
        ((50, 50, 950, 1350), None, "same"),
    ])
    def test_what_became_of_the_size(self, before, after, change):
        page = Page("p.jpg", W, H, before, None, "white")
        assert aicomiccrop.Outcome(page, after, "").change == change

    def test_a_recropped_page_says_every_box_and_why(self, monkeypatch,
                                                     pictures):
        mask = _mask([(20, 1, 230, 3), (12, 14, 238, 340)])
        monkeypatch.setattr(pageink, "ink_mask", lambda *_a: mask)
        page = Page("p.jpg", W, H, (0, 0, 990, 1390), (10, 4, 980, 1380),
                    "white")
        outcome = _review(page, _Model(['{"verdict": "marks"}',
                                        '{"lost": []}']))
        assert outcome.note == (
            "990x1390 -> 990x1344: tighter - cut the marks at the top edge "
            "(taller); the trim found 970x1376+10+4 and kept 990x1390+0+0, the "
            "crop is 990x1344+0+46")

    def test_a_page_the_trim_kept_whole_says_so(self, monkeypatch, pictures):
        page = _hair_page(monkeypatch)
        outcome = _review(page, _Model(['{"verdict": "marks"}',
                                        '{"lost": []}']))
        assert "; the trim found no box and kept the whole page, the crop is" \
            in outcome.note

    def test_a_side_found_holding_content_goes_back(self, monkeypatch,
                                                    pictures):
        page = _hair_page(monkeypatch)
        model = _Model(['{"verdict": "marks"}',
                        '{"lost": ["top"], "why": "a title"}'])
        outcome = _review(page, model)
        assert outcome.box is not None
        # Back to where the ink put it: above the hair, here the page edge.
        assert outcome.box[1] == 0
        assert "a title" in outcome.note

    def test_a_page_the_trim_left_whole_is_reviewed_with_its_ink_s_crop(
            self, monkeypatch, pictures):
        # The ink starts at a hair 48 pixels down. The side its band moved goes back
        # to the ink, the one the ink moved back to the trim's.
        page = Page("p.jpg", W, H, (0, 0, W, H), (48, 48, 952, 1380), "white", True)
        mask = _mask([(20, 12, 230, 14), (12, 24, 238, 345)])
        monkeypatch.setattr(pageink, "ink_mask", lambda *_a: mask)
        model = _Model(['{"verdict": "marks"}',
                        '{"lost": ["top", "left"], "why": "a title"}'])
        outcome = _review(page, model)
        assert "cropped to its ink without specks; cut the marks at the top edge" \
            in outcome.note
        assert outcome.box == (0, 38, 962, 1390)

    def test_content_in_a_strip_is_kept(self, monkeypatch, pictures):
        page = _hair_page(monkeypatch)
        model = _Model(['{"verdict": "content"}'])
        assert _review(page, model).box is None
        assert model.answers == []

    def test_an_unreadable_review_keeps_the_trim(self, monkeypatch, pictures):
        page = _hair_page(monkeypatch)
        model = _Model(['{"verdict": "marks"}', "sorry"])
        outcome = _review(page, model)
        assert outcome.box is None


class TestRestored:
    def test_it_only_widens(self):
        assert aicomiccrop.restored((10, 10, 90, 90), (0, 20, 100, 80),
                                    {"left", "top", "right"}) == (0, 10, 100, 90)


class TestABook:
    def _pages(self, odd=True):
        pages = [("%d.jpg" % at, Page("%d.jpg" % at, W, H,
                                      (50, 70, 950, 1330), None, "white"))
                 for at in range(9)]
        if odd:
            pages.append(("odd.jpg", Page("odd.jpg", W, H, (0, 0, W, H),
                                          None, "white")))
        return pages

    def _review_book(self, pages, model, review=None):
        return aicomiccrop.review_book(pages, plan=cc.crop_plan,
                                       least=cc.SPECK_CELLS, fuzz="10%",
                                       models=[model], review=review)

    def test_nothing_out_of_line_asks_no_model(self):
        model = _Model([])
        found = self._review_book(self._pages(odd=False), model)
        assert found == aicomiccrop.Review()
        assert model.asked == []

    def test_only_the_odd_page_is_reviewed(self):
        seen = []

        def review(path, page, frame, reason, fuzz, asker):
            seen.append(page.name)
            return aicomiccrop.Outcome(page, (40, 60, 960, 1340), "framed")

        found = self._review_book(self._pages(), _Model([]), review)
        assert seen == ["odd.jpg"]
        assert found == aicomiccrop.Review(
            {"odd.jpg": (40, 60, 960, 1340)}, ["odd.jpg"])

    def test_a_page_whose_crop_stands_was_looked_at_too(self):
        def review(path, page, frame, reason, fuzz, asker):
            return aicomiccrop.Outcome(page, None, "the trim's crop stands")

        assert self._review_book(self._pages(), _Model([]), review) == (
            aicomiccrop.Review(looked_at=["odd.jpg"]))

    def test_a_failing_model_keeps_every_crop(self):
        def review(path, page, frame, reason, fuzz, asker):
            raise llmclient.LlmError("down")

        assert self._review_book(self._pages(), _Model([]), review).boxes == {}


class TestConvertComics:
    @pytest.fixture(autouse=True)
    def any_book(self, monkeypatch):
        """A book of one page has a frame too."""
        monkeypatch.setattr(cc.pageframe, "MIN_GROUP", 1)

    def test_without_a_model_a_page_left_whole_is_cropped_by_its_ink(
            self, tmp_path, monkeypatch):
        book = tmp_path / "book"
        book.mkdir()
        for number in range(6):
            (book / ("p%d.jpg" % number)).write_bytes(b"x")
        usual = Page("", W, H, (40, 60, 960, 1340), (50, 70, 950, 1330), "white", True)
        monkeypatch.setattr(cc, "_crop_page", lambda path, root, fuzz: (path, Page(
            os.path.basename(path), W, H, *(
                ((0, 0, W, H), (48, 4, 952, 1396)) if path.endswith("p3.jpg")
                else (usual.box, usual.trim)), "white", True)))
        monkeypatch.setattr(aicomiccrop, "review_book",
                            lambda *_a, **_k: pytest.fail("asked a model"))
        state = cc.Run(counters=cc.Counters(str(tmp_path)), crop_review=False,
                       keep_pages=False, fuzz=10)
        crops = state._review_crops(str(book), "book.cbz")
        assert json.loads(pathlib.Path(crops).read_text()) == {
            "p3.jpg": [924, 1400, 38, 0]}
        assert [state.counters.read(name) for name in (
            "cropsLookedAt", "cropsTighter", "cropsLooser")] == [1, 1, 0]

    def test_the_changed_crops_are_handed_to_convert_images(self, tmp_path,
                                                            monkeypatch):
        book = tmp_path / "book"
        book.mkdir()
        (book / "Page.JPG").write_bytes(b"\xff\xd8\xff")
        monkeypatch.setattr(cc, "_crop_page", lambda path, root, fuzz: (
            path, Page("Page.JPG", W, H, (0, 0, W, H), None, "white")))
        monkeypatch.setattr(aicomiccrop, "review_book",
                            lambda pages, **_k: aicomiccrop.Review(
                                {"Page.JPG": (10, 20, 910, 1320)},
                                ["Page.JPG", "other.jpg"]))
        bumped = {}
        said = []
        counters = type("C", (), {"bump": lambda self, name, n=1:
                                  bumped.__setitem__(name, n),
                                  "progress": lambda self, step, line:
                                  said.append((step, line))})()
        state = cc.Run(crop_review=True, keep_pages=False, fuzz=10,
                       crop_meter="", counters=counters)
        crops = state._review_crops(str(book), "book.cbz")
        assert said == [(cc.REVIEWED, "Crops reviewed: book.cbz "
                                      "(1 page(s) recropped)")]
        assert json.loads(pathlib.Path(crops).read_text()) == {
            "page.jpg": [900, 1300, 10, 20]}
        assert bumped == {"pagesRecropped": 1, "cropsLookedAt": 2,
                          "cropsTighter": 1, "cropsLooser": 0}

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
                path.rpartition("/")[2], W, H, (0, 0, W, H), None, "white"))))
        reviewed = {}
        monkeypatch.setattr(aicomiccrop, "review_book",
                            lambda pages, **_k: reviewed.setdefault(
                                "pages", dict(pages))
                            and aicomiccrop.Review())
        state = cc.Run(counters=cc.Counters(str(tmp_path)), crop_review=True,
                       keep_pages=False, fuzz=10,
                       crop_meter="", card="av1gpu")
        assert state._review_crops(str(book), "book.cbz") == ""
        assert asked["paths"] == [str(book / "a.jpg"), str(book / "b.png")]
        assert "--trim-specks" in asked["extra"]
        assert sorted(on_cpu) == [str(book / "b.png"), str(book / "c.tif")]
        page = reviewed["pages"][str(book / "a.jpg")]
        assert page == Page("a.jpg", W, H, (40, 90, 960, 1410),
                            (50, 100, 950, 1400), "srgb(255,255,255)", True)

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

    def test_under_the_lane_the_review_takes_the_model_s_turn(self, tmp_path,
                                                              monkeypatch):
        """With the lane's card, the review waits for the model's turn, and
        the pages are measured on the CPU while the model has the card."""
        book = tmp_path / "book"
        book.mkdir()
        (book / "a.jpg").write_bytes(b"x")
        events = []

        class Lane:
            @contextlib.contextmanager
            def model_turn(self):
                events.append("model in")
                yield
                events.append("model out")

            @contextlib.contextmanager
            def card_turn(self):
                yield False

        monkeypatch.setattr(cc.av1gpu, "identify",
                            lambda *_a: pytest.fail("measured on the card"))
        monkeypatch.setattr(cc, "_crop_page", lambda path, root, fuzz: (
            events.append("cpu") or (path, Page(
                "a.jpg", W, H, (0, 0, W, H), None, "white"))))
        monkeypatch.setattr(aicomiccrop, "review_book",
                            lambda pages, **_k: events.append("review")
                            or aicomiccrop.Review())
        state = cc.Run(counters=cc.Counters(str(tmp_path)), crop_review=True,
                       keep_pages=False, fuzz=10,
                       crop_meter="", card="av1gpu", lane=Lane())
        assert state._review_crops(str(book), "book.cbz") == ""
        assert events == ["cpu", "model in", "review", "model out"]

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
        state = cc.Run(crop_review=False, keep_pages=keep)
        assert state._review_crops(str(tmp_path), "book.cbz") == ""
