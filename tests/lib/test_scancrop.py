"""Tests for medialib.lib.scancrop: what of a page has to be seen, the area the
pages of a document share, and the crop of a real file."""

from __future__ import annotations

import dataclasses
import re
import shutil
import subprocess

import pytest

from medialib.lib import (
    imagemagick,
    pageink,
    pdfobjects,
    pdfocr,
    scancrop,
    tooldeps,
)
from tests import pdfs

# A mask of 100 by 150 cells for a page of 400 by 600 pixels at 50 dpi: a cell is
# 2 mm.
_WIDE, _HIGH = 100, 150
_PRINT = (30, 40, 70, 110)


def _look(*inked: tuple[int, int, int, int]) -> scancrop.Look:
    data = bytearray(_WIDE * _HIGH)
    for left, top, right, bottom in inked:
        for y in range(top, bottom):
            data[y * _WIDE + left:y * _WIDE + right] = b"\1" * (right - left)
    return scancrop.Look(400, 600, 50, pageink.Mask(
        _WIDE, _HIGH, bytes(data), 400, 600))


def _word(text: str, *cells: int) -> scancrop.Word:
    left, top, right, bottom = (4 * edge for edge in cells)
    return scancrop.Word(text, (left, top, right, bottom))


def _pixels(*cells: int) -> tuple[int, ...]:
    return tuple(4 * edge for edge in cells)


@pytest.mark.pure
class TestContent:
    def test_the_print_is(self):
        assert scancrop.content(_look(_PRINT), []) == _pixels(*_PRINT)

    @pytest.mark.parametrize("mark", [
        (0, 0, 5, _HIGH), (0, 0, _WIDE, 4),     # a black edge
        (10, 60, 13, 63), (10, 130, 13, 133)],
        ids=["side", "top", "punch hole", "lower than the print"])
    def test_what_a_scan_has_at_its_edges_is_not(self, mark):
        assert scancrop.content(_look(_PRINT, mark), []) == _pixels(*_PRINT)

    def test_a_hole_is_found_whatever_size_the_page_has(self):
        look = _look(_PRINT, (10, 60, 13, 63))
        ink = dataclasses.replace(look.ink, page_width=399, page_height=599)
        assert scancrop.content(look._replace(width=399, height=599, ink=ink), []
                                ) == ink.to_page(_PRINT)

    @pytest.mark.parametrize("mark", [
        (10, 60, 14, 61),       # a stroke by hand
        (10, 60, 11, 61),       # a dot, smaller than a hole
        (10, 60, 25, 90)],      # deeper than a band
        ids=["stroke", "dot", "drawing"])
    def test_what_could_be_a_note_is(self, mark):
        assert scancrop.content(_look(_PRINT, mark), []) == _pixels(10, *_PRINT[1:])

    def test_a_page_number_is_and_a_letter_read_into_a_hole_is_not(self):
        hole, seven = (10, 60, 13, 63), ((48, 130, 51, 131), (50, 131, 51, 134))
        assert scancrop.content(_look(_PRINT, *seven), [_word("7", 48, 130, 51, 134)]
                                ) == _pixels(30, 40, 70, 134)
        assert scancrop.content(_look(_PRINT, hole), [_word("e", 11, 61, 13, 62)]
                                ) == _pixels(*_PRINT)

    def test_a_letter_read_into_a_black_edge_is_not(self):
        look = _look(_PRINT, (0, 0, 5, _HIGH))
        assert scancrop.content(look, [_word("|l", 0, 60, 4, 64)]
                                ) == _pixels(*_PRINT)
        assert scancrop.content(look, [_word("tides", 0, 60, 4, 64)]
                                ) == _pixels(0, *_PRINT[1:])

    def test_an_empty_page_has_none(self):
        assert scancrop.content(_look(), []) is None
        assert scancrop.content(_look((0, 0, 5, _HIGH), (10, 60, 13, 63)), []) is None

    def test_all_of_a_page_that_could_not_be_measured_is(self):
        assert scancrop.content(scancrop.Look(400, 600, 50, None), []) == (
            0, 0, 400, 600)


@pytest.mark.pure
class TestAreas:
    _SIZE = 400.0, 600.0

    def _areas(self, *needed, sizes=None):
        return scancrop.areas(
            dict(enumerate(needed, 1)),
            sizes or dict.fromkeys(range(1, len(needed) + 1), self._SIZE), 10)

    def test_pages_get_one_size_where_the_print_is(self):
        left, right = (50, 60, 300, 500), (90, 60, 340, 500)
        shown, larger = self._areas(left, right, left, right, (50, 60, 300, 200))
        assert larger == [] and {
            (box[2] - box[0], box[3] - box[1]) for box in shown.values()} == {
                (270, 460)}
        assert shown[1] == (40, 50, 310, 510) and shown[2] == (80, 50, 350, 510)
        # A short page begins where the others do.
        assert shown[5] == shown[1]

    def test_a_page_that_needs_more_gets_it_alone(self):
        usual = (50, 60, 300, 500)
        shown, larger = self._areas(*[usual] * 5, (5, 60, 395, 500))
        assert larger == [6] and shown[6] == (0, 50, 400, 510)
        assert shown[1] == (40, 50, 310, 510)

    def test_an_empty_page_is_like_the_others(self):
        shown, _larger = self._areas((50, 60, 300, 500), None)
        assert shown[2] == shown[1]
        assert self._areas(None)[0] == {1: (0, 0, *self._SIZE)}

    def test_landscape_pages_are_a_kind_of_their_own(self):
        shown, larger = self._areas(
            (50, 60, 300, 500), (60, 50, 500, 300),
            sizes={1: self._SIZE, 2: self._SIZE[::-1]})
        assert larger == [] and shown == {
            1: (40, 50, 310, 510), 2: (50, 40, 510, 310)}


_LINES = b" 0 -17 Td ".join(b"(%s) Tj" % line for line in (
    b"The mud settles slowly where the water stands",
    b"still for long, and every tide that turns takes",
    b"some of it along the coast to other quiet bays") * 8)


@pytest.mark.media
@pytest.mark.skipif(bool(pdfocr.missing_tools()) or not shutil.which("tesseract")
                    or not tooldeps.tool_present(imagemagick.CONVERT_SPEC),
                    reason="needs tesseract, qpdf, poppler and ImageMagick")
class TestWithTheRealTools:
    # A black edge and two punch holes, on a page of 1275 by 1650 pixels.
    _DIRT = ("-fill", "black", "-draw", "rectangle 0,0 30,1650 circle 70,500 70,518 "
             "circle 70,1100 70,1118")

    def _scan(self, folder, name: str, across: int, turned: int, *more: str) -> str:
        printed, page = str(folder / (name + "-printed.pdf")), str(folder / name)
        pdfs.printed(printed, b"BT /F 12 Tf %d 700 Td %s ET" % (across, _LINES))
        subprocess.run(["pdftoppm", "-r", "150", "-gray", "-singlefile", printed,
                        page], check=True)
        subprocess.run(imagemagick.convert_argv(
            [page + ".pgm", *more, "-rotate", str(turned), "-depth", "8",
             page + ".pgm"]), check=True)
        picture = pdfocr.read_picture(page + ".pgm")
        pdfs.scanned(page + ".pdf", picture.pixels, picture.width,
                     picture.height, 150)
        return page + ".pdf"

    def _pictures(self, path: str) -> list[bytes | None]:
        document = pdfobjects.Document(path)
        return sorted(document.stored(ref, raw=True) or b""
                      for ref, entries in document.streams()
                      if entries.get("/Subtype") == "/Image")

    def test_a_document_is_cropped_with_every_word_in_view(self, tmp_path):
        pages = [self._scan(tmp_path, "a", 120, 0, *self._DIRT),
                 self._scan(tmp_path, "b", 150, 90),
                 self._scan(tmp_path, "c", 130, 180),
                 self._scan(tmp_path, "d", 140, 270)]
        src = str(tmp_path / "scan.pdf")
        subprocess.run(["qpdf", "--empty", "--pages", *pages, "--", src], check=True)
        made = {}
        for name, crop in (("plain", None), ("cropped", scancrop.Crop())):
            made[name] = str(tmp_path / (name + ".pdf"))
            assert pdfocr.add_text_layer(
                src, made[name], pictures="keep", crop=crop,
                environ={"pdfOcrEngines": "tesseract"}) == "tesseract"
            said = str(crop)
        assert said == "4 page(s) cropped"
        assert self._pictures(made["cropped"]) == self._pictures(made["plain"])
        shown = [page.shown for page in pdfobjects.Document(made["cropped"]).pages]
        assert all(size == pytest.approx(shown[0], abs=0.1) for size in shown)
        assert shown[0][0] < 340 and shown[0][1] < 460     # of 612 by 792
        told = subprocess.run(["pdftotext", "-bbox", "-cropbox", made["cropped"], "-"],
                              capture_output=True, text=True, check=True).stdout
        words = [tuple(map(float, found)) for found in re.findall(
            r'<word xMin="(\S+)" yMin="(\S+)" xMax="(\S+)" yMax="(\S+)"', told)]
        assert len(words) > 4 * 24 * 7
        assert all(left > 0 and top > 0 and right < shown[0][0] + 1
                   and bottom < shown[0][1] + 1 for left, top, right, bottom in words)

    def test_a_page_with_a_note_outside_the_area_is_left(self, tmp_path):
        path = self._scan(tmp_path, "a", 120, 0)
        document = pdfobjects.Document(path)
        note = document.add({"/Type": "/Annot", "/Subtype": "/Text",
                             "/Rect": [20, 20, 40, 40]})
        document.update(document.pages[0].ref, {"/Annots": [note]})
        noted, dest = str(tmp_path / "noted.pdf"), str(tmp_path / "out.pdf")
        document.write(noted)
        crop = scancrop.Crop()
        assert pdfocr.add_text_layer(noted, dest, crop=crop,
                                     environ={"pdfOcrEngines": "tesseract"})
        assert crop.left == [1] and str(crop) == ""
        assert pdfobjects.Document(dest).pages[0].shown == pytest.approx((612, 792))
