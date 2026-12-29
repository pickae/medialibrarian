"""Scanned pages put straight before they are read - medialib.lib.scanprep."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from typing import NamedTuple

import pytest

from medialib.lib import (
    imagemagick,
    pagedirt,
    pdfobjects,
    pdfocr,
    resolutionlimit,
    runcontext,
    scanprep,
    scansheets,
    tooldeps,
)
from tests import pdfs


def _parts(*degrees: float, ink: tuple[float, ...] = ()) -> list[scanprep.Part]:
    return [scanprep.Part(*one) for one in
            zip(degrees, ink or [0.1] * len(degrees), strict=True)]


@pytest.mark.pure
class TestLean:
    """The angles of a page's middle and of its six parts."""

    @pytest.mark.parametrize("measured", [
        _parts(1.2, 1.2, 1.3, 0.4, 1.1, 1.2, 1.1),
        _parts(-2.7, -2.6, -2.1, -2.7, -2.2, -2.8, -2.5),
        # Curved paper: every part leans, some less.
        _parts(-2.8, -3.0, -1.1, -3.6, -0.7, -3.5, -1.6),
        # A letter of a few lines: the empty parts say nothing.
        _parts(0.5, 0.4, 0.5, 0.0, 7.0, -6.2, 7.0,
               ink=(0.02, 0.05, 0.05, 0.0, 0.0, 0.0, 0.0))])
    def test_a_page_whose_lines_all_lean_is_turned(self, measured):
        assert scanprep.lean(measured) == measured[0].degrees

    @pytest.mark.parametrize("measured", [
        [],
        _parts(*[0.2] * 7),
        _parts(*[10.5] * 7),
        _parts(7.0, *[0.0] * 6, ink=(0.0,) * 7)],
        ids=["not measured", "straight", "on purpose", "empty"])
    def test_without_anything_crooked_it_stays(self, measured):
        assert scanprep.lean(measured) is None

    @pytest.mark.parametrize("measured", [
        _parts(1.6, 0.1, 0.0, 0.1, 1.8, 0.4, 0.1),
        _parts(0.8, -0.1, 0.9, 0.0, 0.9, 0.0, 0.7),
        _parts(0.4, 1.5, -1.6, 1.4, -1.5, 1.5, -1.6)],
        ids=["a crooked stamp", "one of two facing pages",
             "facing pages that lean apart"])
    def test_where_the_parts_would_not_be_straighter_it_stays(self, measured):
        assert scanprep.lean(measured) is None


@pytest.mark.pure
@pytest.mark.parametrize("said,steps", [
    ("", ("clean", "split", "straighten")), ("none", ()), ("Straighten", ("straighten",)),
    ("other, split", ("split",))])
def test_the_setting_names_the_steps(monkeypatch, said, steps):
    monkeypatch.setenv("documentScanPrep", said)
    assert scanprep.steps_wanted() == steps


@pytest.mark.pure
def test_a_librarys_papers_keep_their_page_numbers(monkeypatch):
    monkeypatch.delenv("paperScanPrep", raising=False)
    assert scanprep.steps_wanted(scanprep.PAPER_STEPS_VARIABLE) == ("straighten",)


@pytest.mark.pure
class TestRighted:
    SHEET = scansheets.Sheet(1.4, (0.4, 0.5), 0.45, 0.6, 0.3)

    def _looks(self, *facing, sheet=SHEET):
        return {number: scanprep._Look(one, 1.0, sheet)
                for number, one in enumerate(facing, 1)}

    def test_one_sheet_upside_down_stands_as_the_others_do(self):
        looks = scanprep._righted(self._looks(0, 0, 180, 0, None))
        assert looks[3].facing == 0
        assert looks[3].sheet == self.SHEET.turned_over()
        assert looks[5].facing is None

    @pytest.mark.parametrize("facing", [
        (180,), (0, 180, 0, 180), (0, 90, 0, 0), (None,)],
        ids=["alone", "every other", "on its side", "not told"])
    def test_else_it_stays(self, facing):
        assert scanprep._righted(self._looks(*facing)) == self._looks(*facing)

    def test_a_single_page_can_be_upside_down(self):
        looks = self._looks(0, 0, 0, 0, 180, sheet=None)
        assert scanprep._righted(looks) == looks


class _Upright(NamedTuple):
    number: int
    crop: tuple[float, ...] = (0, 0, 612, 792)
    turned: int = 0


class _Paper:
    """A PDF whose pages lean as told; ``turns`` is what was last written."""

    def __init__(self, leaning: dict[int, float], notes: tuple[int, ...] = ()):
        self.leaning, self.notes = leaning, notes
        self.turns: dict[int, float] = {}
        self.written = 0
        # A page that measures no better however it is turned.
        self.stubborn: set[int] = set()

    def document(self, _path):
        paper = self

        class Document:
            pages = [_Upright(number) for number in sorted(paper.leaning)]

            def __init__(self):
                self.turns: dict[int, float] = {}

            def page_values(self, page):
                return {"/Annots": ["7 0 R"] if page.number in paper.notes
                        else []}

            def resolved(self, value):
                return value

            def straighten(self, number, degrees, ground):
                assert ground == (0.5,)
                self.turns[number] = degrees

            def write(self, dest):
                paper.turns = self.turns
                paper.written += 1
                with open(dest, "wb") as handle:
                    handle.write(b"%PDF straight")
        return Document()

    def measured(self, path, _facing):
        number = int(re.findall(r"\d+", os.path.basename(path))[0])
        left = self.leaning[number]
        if number not in self.stubborn:
            left -= self.turns.get(number, 0)
        # ImageMagick sees no further.
        return _parts(*[max(-7.0, min(7.0, left))] * 7)


@pytest.mark.fs
class TestPrepare:
    @pytest.fixture(autouse=True)
    def tools(self, tmp_path, monkeypatch):
        self.src = tmp_path / "in.pdf"
        self.src.write_bytes(b"%PDF scan")
        self.scratch = tmp_path / "scratch"
        self.scratch.mkdir()
        self.facing: dict[int, int | None] = {}

        def draw(_src, number, stem, turned):
            assert turned == 0
            with open(stem + ".pgm", "wb"):
                return stem + ".pgm", 0
        monkeypatch.setattr(pdfocr, "draw_upright", draw)
        monkeypatch.setattr(pdfocr, "facing", lambda path: self.facing.get(
            int(re.findall(r"\d+", os.path.basename(path))[0]), 0))
        monkeypatch.setattr(tooldeps, "tool_present", lambda _tool: True)
        monkeypatch.setattr(scanprep, "_edge", lambda *_args: (0.5,))
        self.patch = monkeypatch

    def _run(self, paper, steps=("straighten",)):
        self.paper = paper
        self.patch.setattr(pdfocr, "pages_to_read",
                           lambda _path: sorted(paper.leaning))
        self.patch.setattr(pdfobjects, "Document", paper.document)
        self.patch.setattr(scanprep, "_measured", paper.measured)
        self.logs: list[str] = []
        made = scanprep.prepare(str(self.src), str(self.scratch), steps,
                                log=self.logs.append)
        assert self.src.read_bytes() == b"%PDF scan"
        return made

    def test_crooked_pages_are_turned_and_counted(self):
        made = self._run(_Paper({1: 0.0, 2: 1.5, 3: -2.0}))
        assert made.path == str(self.scratch / "prepared" / "in.pdf")
        assert made.report.straightened == {2: 1.5, 3: -2.0} == self.paper.turns
        assert str(made.report) == "2 page(s) straightened"
        assert os.listdir(self.scratch / "prepared") == ["in.pdf"]

    def test_where_none_is_crooked_the_source_is_given_back(self):
        made = self._run(_Paper({1: 0.0, 2: 0.2}))
        assert made.path == str(self.src) and str(made.report) == ""
        assert self.paper.written == 0

    def test_how_the_pages_face_is_told_on(self):
        self.facing = {1: 90, 2: None}
        made = self._run(_Paper({1: 1.0, 2: 3.0}))
        assert made.report.turned == {1: 90, 2: 0}
        # Without print to tell which way up it is, a page stays.
        assert made.report.straightened == {1: 1.0}

    def test_one_that_leans_far_is_turned_in_steps(self):
        made = self._run(_Paper({1: 8.5}))
        assert made.report.straightened == {1: 8.5} == self.paper.turns

    def test_one_that_leans_too_far_is_not_turned_past_the_most(self):
        made = self._run(_Paper({1: 10.5}))
        assert made.report.straightened == {1: 7.0} == self.paper.turns

    def test_a_turn_that_does_not_help_is_taken_back(self):
        paper = _Paper({1: 2.0, 2: 3.0})
        paper.stubborn = {2}
        made = self._run(paper)
        assert made.report.straightened == {1: 2.0} == paper.turns

    def test_where_no_turn_helps_the_source_is_given_back(self):
        paper = _Paper({1: 2.0})
        paper.stubborn = {1}
        made = self._run(paper)
        assert made.path == str(self.src) and made.report.straightened == {}

    def test_a_page_with_notes_on_it_is_left(self):
        assert self._run(_Paper({1: 2.0, 2: 2.0}, notes=(1,))
                         ).report.straightened == {2: 2.0}

    def test_a_signed_pdf_is_left(self):
        self.src.write_bytes(b"%PDF scan")
        self.patch.setattr(pdfocr, "is_signed", lambda _path: True)
        assert self._run(_Paper({1: 2.0})).path == str(self.src)

    def test_so_is_everything_where_the_step_is_not_asked_for(self):
        assert self._run(_Paper({1: 2.0}), steps=()).path == str(self.src)

    def test_a_pdf_that_cannot_be_changed_goes_on_as_it_is(self):
        paper = _Paper({1: 2.0})

        def broken(_path):
            raise pdfobjects.PdfError("no use")
        paper.document = broken
        assert self._run(paper).path == str(self.src)
        assert "no use" in self.logs[0]

    def test_an_interrupted_run_stops_looking(self):
        self.patch.setattr(runcontext, "interrupted", lambda: True)
        assert self._run(_Paper({1: 2.0})).path == str(self.src)


_LINES = (b"The mud settles slowly where the water stands", b"still for long, "
          b"and every tide that turns takes", b"some of it along the coast to "
          b"other quiet bays")


def _text(lines: int = 36) -> bytes:
    return b"BT /F 12 Tf 90 700 Td " + b" 0 -17 Td ".join(
        b"(" + _LINES[at % 3] + b") Tj" for at in range(lines)) + b" ET"


def _scan(folder, name: str, content: bytes, lean: float = 0.0,
          turned: int = 0, *more: str) -> str:
    """A scan of a page with ``content``, leaning ``lean`` degrees clockwise."""
    printed, page = str(folder / (name + "-printed.pdf")), str(folder / name)
    pdfs.printed(printed, content)
    subprocess.run(["pdftoppm", "-r", "150", "-gray", "-singlefile", printed,
                    page], check=True)
    size = subprocess.run(imagemagick.identify_argv(
        ["-format", "%wx%h", page + ".pgm"]), capture_output=True, text=True,
        check=True).stdout
    subprocess.run(imagemagick.convert_argv(
        [page + ".pgm", *more, "-background", "white", "-rotate", str(lean),
         "-gravity", "center", "-extent", size, "-rotate", str(turned),
         "-depth", "8", page + ".pgm"]), check=True)
    picture = pdfocr.read_picture(page + ".pgm")
    pdfs.scanned(page + ".pdf", picture.pixels, picture.width, picture.height,
                 150)
    return page + ".pdf"


# Seven specks on the lower, empty half of a page of 1275 by 1650 pixels.
_SPECKS = ("-fill", "black", "-draw", " ".join(
    "rectangle %d,%d %d,%d" % (at, at % 170 + 1090, at + 2, at % 170 + 1092)
    for at in range(220, 1060, 130)))


def _picture(path: str) -> bytes:
    document = pdfobjects.Document(path)
    ref, = (ref for ref, entries in document.streams()
            if entries.get("/Subtype") == "/Image")
    return document.stored(ref, raw=True) or b""


@pytest.mark.media
@pytest.mark.skipif(bool(pdfocr.missing_tools()) or not shutil.which("tesseract")
                    or not tooldeps.tool_present(imagemagick.CONVERT_SPEC),
                    reason="needs tesseract, qpdf, poppler and ImageMagick")
class TestWithTheRealTools:
    @pytest.fixture(autouse=True)
    def scratch(self, tmp_path):
        self.scratch = tmp_path / "scratch"
        self.scratch.mkdir()

    def _prepared(self, src):
        return scanprep.prepare(src, str(self.scratch), scanprep.STEPS)

    @pytest.mark.parametrize("leaning,facing", [
        (0.5, 0), (-1, 0), (2, 0), (-3, 0), (5, 0), (-8, 0), (2, 90), (-2, 180),
        (3, 270)])
    def test_a_crooked_page_is_straight_after(self, tmp_path, leaning, facing):
        src = _scan(tmp_path, "page", _text(), leaning, facing)
        made = self._prepared(src)
        assert made.report.straightened == {
            1: pytest.approx(-leaning, abs=0.3)}
        assert made.report.turned == {1: -facing % 360}
        assert _picture(made.path) == _picture(src)

    @pytest.mark.parametrize("content,more", [
        (_text(), ()),
        (_text(), ("-fill", "black", "-draw", "polygon 0,0 60,0 5,1650 0,1650")),
        # A drawing and a nearly empty sheet: nothing to go by.
        (b" ".join(b"100 %d m 500 %d l S" % (at, at + 30)
                   for at in range(200, 700, 40)), ()),
        (b"100 600 3 3 re f 420 300 2 2 re f", ())],
        ids=["straight", "black edge", "drawing", "empty"])
    def test_what_is_not_crooked_stays(self, tmp_path, content, more):
        src = _scan(tmp_path, "page", content, 0, 0, *more)
        assert self._prepared(src).path == src

    @pytest.mark.parametrize("ink,paper,ground", [
        ("black", "gray(110)", [0.431]), ("black", "white", [1.0]),
        ("black", "rgb(200,180,140)", [0.784, 0.706, 0.549])])
    def test_the_corners_that_come_free_are_as_the_edge(
            self, tmp_path, ink, paper, ground):
        """On dark paper, white ones keep tesseract from finding any text."""
        _scan(tmp_path, "page", _text())
        page = str(tmp_path / "coloured.ppm")
        subprocess.run(imagemagick.convert_argv(
            [str(tmp_path / "page.pgm"), "-colorspace", "sRGB", "-type",
             "TrueColor", "+level-colors", "%s,%s" % (ink, paper),
             "-virtual-pixel", "edge", "-distort", "SRT", "3", "-depth", "8",
             page]), check=True)
        with open(page, "rb") as handle:
            width, height, pixels = re.match(
                rb"P6\s+(\d+)\s+(\d+)\s+255\s(.*)", handle.read(), re.S).groups()
        src = str(tmp_path / "coloured.pdf")
        pdfs.scanned(src, pixels, int(width), int(height), 150,
                     kind=b"/ColorSpace /DeviceRGB")
        made = self._prepared(src)
        assert made.report.straightened
        document = pdfobjects.Document(made.path)
        first = document.page_values(document.pages[0])["/Contents"][0]
        told = (document.stored(first) or b"").split()
        at = told.index(b"rg" if len(ground) == 3 else b"g")
        assert list(map(float, told[1:at])) == pytest.approx(ground, abs=0.01)
        dest = str(tmp_path / "out.pdf")
        assert pdfocr.add_text_layer(
            made.path, dest, turned=made.report.turned,
            slanted=made.report.straightened, extras=(), pictures="keep",
            environ={"pdfOcrEngines": "tesseract"}) == "tesseract"
        said = subprocess.run(["pdftotext", dest, "-"], capture_output=True,
                              text=True, check=True).stdout
        assert said.count("settles slowly") == 12

    def _sheet(self, tmp_path, facing=0, left=b"", right=b""):
        """Facing pages that lean apart, with page numbers only if given."""
        for name, leaning, more in (("left", 1.5, left), ("right", -2, right)):
            _scan(tmp_path, name, _text() + more, leaning)
        both = str(tmp_path / "both.pgm")
        subprocess.run(imagemagick.convert_argv(
            [str(tmp_path / "left.pgm"), str(tmp_path / "right.pgm"),
             "+append", "-rotate", str(facing), both]), check=True)
        picture = pdfocr.read_picture(both)
        src = str(tmp_path / "both.pdf")
        pdfs.scanned(src, picture.pixels, picture.width, picture.height, 150)
        return src

    def test_a_sheet_that_nothing_settles_stays(self, tmp_path):
        src = self._sheet(tmp_path)
        assert self._prepared(src).path == src

    def test_one_that_was_looked_at_is_split(self, tmp_path):
        asked = []

        def judge(paths, folder):
            asked.extend(pdfocr.read_picture(path)[:2] for path in paths)
            assert os.path.isdir(folder)
            return [True]
        made = scanprep.prepare(self._sheet(tmp_path, 90), str(self.scratch),
                                ("split",), judge=judge)
        assert made.report.split == (1,) and made.report.straightened == {}
        (wide, high), = asked
        assert wide > high

    @pytest.mark.parametrize("facing", [0, 90, 180, 270])
    def test_with_page_numbers_it_becomes_two_straight_pages(
            self, tmp_path, facing):
        number = b" BT /F 12 Tf 300 40 Td (%d) Tj ET"
        src = self._sheet(tmp_path, facing, number % 14, number % 15)
        made = self._prepared(src)
        assert str(made.report) == \
            "1 sheet(s) split into 2 pages, 2 page(s) straightened"
        assert made.report.straightened == {1: pytest.approx(-1.5, abs=0.3),
                                            2: pytest.approx(2, abs=0.3)}
        assert _picture(made.path) == _picture(src)
        dest = str(tmp_path / "out.pdf")
        assert pdfocr.add_text_layer(
            made.path, dest, turned=made.report.turned,
            slanted=made.report.straightened, extras=(), pictures="keep",
            limit=resolutionlimit.Limit(dpi=100),
            environ={"pdfOcrEngines": "tesseract"}) == "tesseract"
        for page, printed in ((1, "14"), (2, "15")):
            said = subprocess.run(
                ["pdftotext", "-f", str(page), "-l", str(page), dest, "-"],
                capture_output=True, text=True, check=True).stdout
            assert said.count("settles slowly") == 12
            assert printed in said.split()
        # The one picture both show is scaled once, and to what it is drawn at.
        told = subprocess.run(["pdfimages", "-list", dest], check=True,
                              capture_output=True, text=True).stdout
        rows = [line.split() for line in told.splitlines()[2:]]
        assert [row[12:14] for row in rows] == [["100", "100"]] * len(rows)
        assert len({row[10] for row in rows}) == 1

    @pytest.mark.parametrize("turned", [0, 90, 180, 270])
    @pytest.mark.parametrize("lean", [0, 3])
    def test_specks_are_covered_and_the_picture_stays(self, tmp_path, turned, lean):
        src = _scan(tmp_path, "page", _text(18), lean, turned, *_SPECKS)
        made = self._prepared(src)
        assert (made.report.specks, made.report.cleaned) == (7, 1)
        assert str(made.report).startswith("7 speck(s) removed from 1 page(s)")
        assert _picture(made.path) == _picture(src)
        drawn, _ = pdfocr.draw_upright(made.path, 1, str(tmp_path / "after"),
                                       -turned % 360)
        picture = pdfocr.read_picture(drawn)
        below = picture.pixels[picture.width * (picture.height * 6 // 10):
                               picture.width * (picture.height * 9 // 10)]
        assert min(below) > 200
        assert not pagedirt.on_page(drawn, picture.width, picture.height)

    def test_the_text_lies_on_the_straightened_print(self, tmp_path):
        """And the picture under it is still scaled to the right resolution."""
        made = self._prepared(_scan(tmp_path, "page", _text(), 4, 90))
        dest = str(tmp_path / "out.pdf")
        assert pdfocr.add_text_layer(
            made.path, dest, turned=made.report.turned,
            slanted=made.report.straightened, extras=(),
            pictures="keep", limit=resolutionlimit.Limit(dpi=100),
            environ={"pdfOcrEngines": "tesseract"}) == "tesseract"
        words = re.findall(
            r'<word xMin="([\d.]+)" yMin="([\d.]+)".*?>(\w+)</word>',
            subprocess.run(["pdftotext", "-bbox", dest, "-"], check=True,
                           capture_output=True, text=True).stdout)
        tops = [float(top) for _left, top, word in words if word in
                ("The", "slowly", "water", "stands")][:4]
        assert len(tops) == 4 and max(tops) - min(tops) < 3
        told = subprocess.run(["pdfimages", "-list", dest], check=True,
                              capture_output=True, text=True).stdout
        assert told.splitlines()[2].split()[12:14] == ["100", "100"]


@pytest.mark.pure
def test_the_report_goes_by_the_pages_there_are():
    report = scanprep.Report({1: 1.5, 3: -2.0, 5: 0.5}, {2: 90, 5: 180}, (2, 3))
    assert report.sheets(6) == [1, 2, 2, 3, 3, 4]
    assert scanprep.Report().sheets(3) == [1, 2, 3]
    left = report.without((2, 3))
    assert left.straightened == {1: 1.5, 3: 0.5} and left.turned == {3: 180}
    assert report.without(()) == report


@pytest.mark.pure
def test_the_crop_is_asked_for_by_name(monkeypatch):
    monkeypatch.delenv("documentScanPrep", raising=False)
    assert not scanprep.crop_wanted()
    monkeypatch.setenv("documentScanPrep", "clean, Crop")
    assert scanprep.crop_wanted() and scanprep.steps_wanted() == ("clean",)
