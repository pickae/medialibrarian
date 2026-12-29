"""A text layer for scanned PDFs - medialib.lib.pdfocr."""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import struct
import subprocess
import zlib

import pytest

from medialib.lib import (
    headinglook,
    llmclient,
    llmroster,
    ocrengines,
    pdfobjects,
    pdfocr,
    runcontext,
)
from medialib.lib.pdftextlayer import Box, Line, Word
from tests import pdfs


def _words(*texts: str, width: int = 90) -> list[Word]:
    return [Word(text, Box(100 * at, 10, 100 * at + width, 40))
            for at, text in enumerate(texts)]


def _found(*texts: str, sure: float = 95.0, box: Box | None = None) -> pdfocr.Found:
    return pdfocr.Found(box or Box(0, 10, 100 * max(1, len(texts)), 40),
                         _words(*texts), sure)


def _tsv(*lines: tuple[tuple[int, int, int, int], list[str]]) -> str:
    rows = ["level\tpage\tblock\tpar\tline\tword\tleft\ttop\twidth\theight\tconf\ttext",
            "1\t1\t0\t0\t0\t0\t0\t0\t800\t1000\t-1\t"]
    for at, ((left, top, wide, high), words) in enumerate(lines, 1):
        place = "\t".join(map(str, (left, top, wide, high)))
        rows.append("4\t1\t1\t1\t%d\t0\t%s\t-1\t" % (at, place))
        rows += ["5\t1\t1\t1\t%d\t%d\t%d\t%d\t%d\t%d\t90.0\t%s" % (
                     at, n, left + 50 * n, top, 40, high, word)
                 for n, word in enumerate(words)]
    return "\n".join(rows)


@pytest.mark.pure
class TestLinesFound:
    def test_lines_with_their_words_and_the_page_s_size(self):
        width, height, lines, shown = pdfocr._lines_found(_tsv(
            ((10, 20, 200, 30), ["Slow", "tides"]), ((10, 60, 200, 30), ["turn"])))
        assert (width, height) == (800, 1000)
        assert [line.text for line in lines] == ["Slow tides", "turn"]
        assert lines[0].box == Box(10, 20, 210, 50) and lines[0].confidence == 90
        assert shown == []

    def test_a_wordless_place_is_kept_only_where_it_could_be_a_line(self):
        kept = ((10, 400, 300, 34), [])
        *_size, lines, shown = pdfocr._lines_found(_tsv(
            ((10, 20, 200, 30), ["Slow"]), kept,
            ((10, 500, 300, 300), []),      # a photo
            ((10, 450, 300, 4), []),        # a rule
            ((0, 10, 400, 60), [])))        # the band behind the first line
        assert [line.box.top for line in lines] == [20, 400]
        assert shown == [Box(10, 500, 310, 800)]

    def test_a_line_over_two_columns_is_parted(self):
        line = pdfocr.Found(Box(0, 0, 900, 30), [
            Word("mud", Box(0, 0, 90, 30)), Word("|", Box(150, 0, 155, 30)),
            Word("sand", Box(400, 0, 500, 30)), Word("12", Box(850, 0, 900, 30))], 90)
        assert [pdfocr._said(part) for part in pdfocr._apart(line)] == [
            "mud", "sand 12"]


@pytest.mark.pure
class TestSettled:
    def test_the_model_s_text_stands(self):
        assert pdfocr._settled("Größe", _found("GroBe")) == "Größe"

    @pytest.mark.parametrize("answer,sure,text", [
        ("<none>", 95, "tides"), ("<none>", 30, ""), (None, 30, "tides")])
    def test_where_it_gives_none_a_real_word_of_tesseract_s_stays(
            self, answer, sure, text):
        assert pdfocr._settled(answer, _found("tides", sure=sure)) == text

    def test_a_speck_is_no_word(self):
        assert pdfocr._settled("", _found(">")) == ""

    def test_another_line_s_text_gives_way_to_what_tesseract_is_sure_of(self):
        line = _found("the", "slow", "turning")
        assert pdfocr._settled("3 January, Monday", line) == "the slow turning"

    def test_so_does_a_description_too_long_for_the_line(self):
        line = _found(box=Box(0, 0, 60, 30))
        assert pdfocr._settled("The image shows a coat of arms with a lion",
                               line) == ""


@pytest.mark.pure
def test_text_is_tidied_for_searching():
    assert pdfocr._tidy(" eﬃcient  co­op <none> Café") == \
        "efficient coop Café"


@pytest.mark.pure
def test_numbered_answers_whatever_else_is_said():
    assert pdfocr._numbered("Here they are:\n1|one\n 3 | a|b\n3|again") == {
        1: "one", 3: " a|b"}


@pytest.mark.pure
class TestPlaced:
    def test_as_many_words_take_tesseract_s_places(self):
        placed = pdfocr._placed("Slow tides", _found("SIow", "tldes"))
        assert [word.box.left for word in placed] == [0, 100]

    def test_a_word_split_in_two_shares_its_place(self):
        placed = pdfocr._placed("the slow tides turn", _found("the", "slowtides", "turn"))
        assert [word.text for word in placed] == ["the", "slow", "tides", "turn"]
        assert placed[0].box.left == 0 and placed[3].box.left == 200
        assert 100 <= placed[1].box.left < placed[2].box.left < 190

    def test_a_missed_word_goes_in_the_gap(self):
        line = pdfocr.Found(Box(0, 10, 300, 40), [
            Word("the", Box(0, 10, 90, 40)), Word("turn", Box(200, 10, 290, 40))], 90)
        placed = pdfocr._placed("the tides turn", line)
        assert 90 <= placed[1].box.left < placed[1].box.right <= 200

    def test_without_tesseract_s_words_they_spread_over_the_line(self):
        placed = pdfocr._placed("ab cd", _found(box=Box(0, 0, 100, 30)))
        assert [(w.box.left, w.box.right) for w in placed] == [(0, 40), (60, 100)]


@pytest.mark.pure
def test_columns_are_read_one_after_the_other():
    def line(text, left, top, right):
        box = Box(left, top, right, top + 20)
        return Line(box, [Word(text, box)])
    lines = [line("title", 0, 0, 500), *(
        line(name + str(at), left, 100 + 30 * at, left + 200)
        for at in range(3) for name, left in (("a", 0), ("b", 300)))]
    assert [found.words[0].text for found in pdfocr._in_reading_order(lines)] == [
        "title", "a0", "a1", "a2", "b0", "b1", "b2"]


@pytest.mark.pure
def test_lines_joined_over_the_gutter_are_parted_there():
    def line(top, *words):
        made = [Word(text, Box(left, top, left + 80, top + 20))
                for left, text in words]
        return Line(Box(made[0].box.left, top, made[-1].box.right, top + 20), made)
    lines = [line(0, (0, "a"), (90, "a"), (200, "b"), (290, "b")),
             line(30, (0, "a"), (90, "a")), line(31, (200, "b"), (290, "b")),
             line(60, (0, "a"), (90, "a")), line(61, (200, "b"), (290, "b"))]
    assert [pdfocr._said(found) for found in pdfocr._in_reading_order(lines)] == [
        "a a"] * 3 + ["b b"] * 3


def _inked(*spans: tuple[int, int], width: int = 100) -> pdfocr.Greys:
    """A line's picture with strokes from and to these places."""
    paper = b"\xf0" * width
    row = bytearray(paper)
    for start, stop in spans:
        row[start:stop] = b"\x10" * (stop - start)
    return pdfocr.Greys(width, 20, paper * 8 + bytes(row) * 4 + paper * 8)


@pytest.mark.pure
class TestPaddle:
    def test_an_answer_without_what_it_is_unsure_of(self):
        lines = pdfocr._paddle_lines({
            "rec_texts": ["slow tides", "smudge"], "rec_scores": [0.9, 0.2],
            "rec_boxes": [[0, 0, 100, 20], [0, 50, 100, 70]]},
            _inked((5, 40), (55, 95)))
        assert [[word.text for word in line.words] for line in lines] == [
            ["slow", "tides"]]

    def test_words_stand_between_the_widest_gaps(self):
        # The narrow gap is one between letters.
        words = pdfocr._between_gaps(["slow", "tides"], Box(0, 0, 100, 20),
                                     _inked((5, 20), (23, 40), (55, 95)))
        assert [(word.box.left, word.box.right) for word in words] == [
            (5, 40), (55, 95)]

    def test_too_few_gaps_tell_nothing(self):
        assert pdfocr._between_gaps(["slow", "tides"], Box(0, 0, 100, 20),
                                    _inked((5, 95))) == []

    def test_wide_signs_in_latin_print(self):
        assert pdfocr._tidy("mud：sand（2）") == "mud: sand(2)"
        assert pdfocr._tidy("日：月") == "日：月"


@pytest.mark.pure
class TestPictures:
    _PICTURE = pdfocr.Greys(40, 30, bytes(range(40)) * 30)

    def test_turned_upright(self):
        picture = pdfocr.Greys(3, 2, bytes([1, 2, 3, 4, 5, 6]))
        assert pdfocr.turned_picture(picture, 90) == (2, 3, bytes([4, 1, 5, 2, 6, 3]))
        assert pdfocr.turned_picture(picture, 180) == (3, 2, bytes([6, 5, 4, 3, 2, 1]))
        assert pdfocr.turned_picture(picture, 270) == (2, 3, bytes([3, 6, 2, 5, 1, 4]))

    def test_a_low_line_is_given_paper_to_stand_on(self):
        cut = pdfocr._cut(self._PICTURE, Box(10, 10, 20, 20))
        assert (cut.width, cut.height) == (22, pdfocr._LEAST_HEIGHT)
        assert len(cut.pixels) == cut.width * cut.height

    @pytest.mark.fs
    def test_a_png_holds_the_same_greys(self, tmp_path):
        path = tmp_path / "a.png"
        pdfocr.write_png(str(path), self._PICTURE)
        data = path.read_bytes()
        assert struct.unpack(">LL", data[16:24]) == (40, 30)
        at = data.index(b"IDAT")
        size, = struct.unpack(">L", data[at - 4:at])
        rows = zlib.decompress(data[at + 4:at + 4 + size])
        assert rows[1:41] == bytes(range(40)) and len(rows) == 41 * 30


@pytest.mark.pure
class TestPagesToRead:
    def _told(self, monkeypatch, sheets, pictured=(), fonts=""):
        listing = "".join(
            "%d 0 image 2550 3300 gray 1 8 jpeg no 4 0 300 300 12 1.0\n" % page
            for page in pictured)
        sizes = "".join("Page %d size: 612 x 792 pts\n" % (at + 1)
                        for at in range(len(sheets)))
        monkeypatch.setattr(pdfocr, "_told", lambda argv: {
            "pdftotext": "".join(sheet + "\f" for sheet in sheets),
            "pdfinfo": sizes, "pdfimages": listing,
            "pdffonts": fonts}[argv[0]])

    def test_pages_without_text_and_stamped_scans(self, monkeypatch):
        text = "words " * 50
        self._told(monkeypatch, [text, "", "Downloaded", "Plate 3", text],
                   pictured=(2, 3, 5))
        assert pdfocr.pages_to_read("x.pdf") == [2, 3]

    def test_not_a_scan_of_few_words_that_has_its_layer(self, monkeypatch):
        self._told(monkeypatch, ["Part One"], pictured=(1,),
                   fonts="GlyphLess  CID TrueType  Identity-H  yes no yes")
        assert pdfocr.pages_to_read("x.pdf") == []

    def test_none_of_a_digital_pdf(self, monkeypatch):
        self._told(monkeypatch, ["words " * 50])
        assert pdfocr.pages_to_read("x.pdf") == []


@pytest.mark.pure
class TestLanguages:
    @pytest.fixture(autouse=True)
    def _have(self, monkeypatch):
        monkeypatch.setattr(ocrengines, "_tesseract_languages",
                            {"deu", "eng", "fra", "osd"})

    def test_all_there_are_english_first(self):
        assert pdfocr.languages_told({}) == "eng+deu+fra"

    def test_the_setting_s_that_there_is_data_for(self):
        assert pdfocr.languages_told({"pdfOcrLanguages": "fra, nld"}) == "fra"


class _Model(llmclient.Llm):
    """A vision model that answers from a list, and keeps what it was asked."""

    def __init__(self, *answers):
        super().__init__(api="openai", url="http://127.0.0.1:1/v1", model="m")
        object.__setattr__(self, "answers", list(answers))
        object.__setattr__(self, "asked", [])

    def ask(self, system, prompt, tally=None, images=(), **kwargs):
        self.asked.append(len(images))
        answer = self.answers.pop(0)
        if answer is None:
            raise llmclient.LlmError("no answer")
        return answer


@pytest.mark.pure
@pytest.mark.parametrize("answer,line,doubtful", [
    (None, _found("tides"), True),
    ("slow tides", _found("slow", "tides"), False),
    ("<none>", _found("tides", sure=20), True),
    ("<none>", _found(), False),
    ("another line", _found("turning"), True),
    ("another line", _found("turning", sure=20), False)])
def test_what_is_asked_again_alone(answer, line, doubtful):
    assert pdfocr._doubtful(answer, line) == doubtful


@pytest.mark.fs
class TestAddTextLayer:
    """Each engine is tried, and one that fails gives way to the next."""

    @pytest.fixture()
    def scan(self, tmp_path, monkeypatch):
        (tmp_path / "in.pdf").write_bytes(b"%PDF-1.4 scan")
        self.src, self.dest = str(tmp_path / "in.pdf"), tmp_path / "out.pdf"
        self.logs: list[str] = []
        self.embedded: list[dict] = []
        self.order = [("vision", ""), ("paddle", ""), ("tesseract", ""),
                      ("paddle", "cpu")]
        self.read: dict[str, object] = {}
        monkeypatch.setattr(pdfocr, "pages_to_read", lambda _path: [1, 2])
        monkeypatch.setattr(pdfocr.tooldeps, "tool_present", lambda _tool: True)
        monkeypatch.setattr(ocrengines, "order",
                            lambda *_args: tuple(self.order))
        monkeypatch.setattr(ocrengines, "_tesseract_languages", {"eng"})

        def write(_scan, dest, pages, *_args):
            self.embedded.append(pages)
            with open(dest, "wb") as handle:
                handle.write(b"%PDF")
        monkeypatch.setattr(pdfocr, "_write", write)

        def read(_scan, engine, device):
            outcome = self.read.get(ocrengines.said(engine, device), {})
            if isinstance(outcome, Exception):
                raise outcome
            return outcome
        monkeypatch.setattr(pdfocr._Scan, "read", read)
        return self

    def _run(self):
        return pdfocr.add_text_layer(self.src, str(self.dest),
                                     log=self.logs.append, environ={})

    def test_the_first_that_reads_it_is_named(self, scan):
        scan.read = {"vision": {1: "page"}, "tesseract": {1: "other"}}
        assert self._run() == "vision"
        assert scan.embedded == [{1: "page"}] and scan.logs == []

    def test_a_failure_and_nothing_found_go_on_down(self, scan):
        scan.read = {"vision": pdfocr.GaveUpError("no server"), "paddle": {},
                     "tesseract": pdfocr.GaveUpError("broken"),
                     "paddle (CPU)": {2: "page"}}
        assert self._run() == "paddle (CPU)"
        assert scan.logs == [
            "  vision OCR could not read in.pdf: no server",
            "  paddle OCR found no text in in.pdf",
            "  tesseract OCR could not read in.pdf: broken"]

    def test_none_reading_it_writes_nothing(self, scan):
        assert self._run() == ""
        assert not scan.dest.exists()

    def test_an_interrupted_run_tries_no_other(self, scan):
        scan.read = {"vision": llmclient.RunInterruptedError("stop"),
                     "tesseract": {1: "page"}}
        assert self._run() == ""

    def test_an_engine_not_installed_is_passed_over(self, scan, monkeypatch):
        monkeypatch.setattr(pdfocr.tooldeps, "tool_present",
                            lambda tool: tool != "tesseract")
        scan.read = {"vision": {1: "page"}, "paddle": {1: "page"}}
        assert self._run() == "paddle"

    def test_a_signed_pdf_is_left_alone(self, scan):
        with open(self.src, "ab") as handle:
            handle.write(b"/Sig /ByteRange [0 1 2 3]")
        scan.read = {"vision": {1: "page"}}
        assert self._run() == ""
        assert "signed" in scan.logs[0]


@pytest.mark.fs
class TestEngines:
    """What each engine makes of a page."""

    @pytest.fixture()
    def scan(self, tmp_path, monkeypatch):
        self.calls: list[list[str]] = []
        self.paddle_status = 0
        self.lines = [((10, 20, 200, 30), ["slow", "tides"])]
        self.osd = b""

        def watched(argv, **kwargs):
            self.calls.append(argv)
            out = b""
            if argv[0] == "pdftoppm":
                with open(argv[-1] + ".pgm", "wb") as handle:
                    handle.write(b"P5\n800 1000\n255\n" + b"\xff" * 800000)
            elif argv[0] == "tesseract":
                out = self.osd if "--psm" in argv else _tsv(*self.lines).encode()
            elif argv[0] == "paddleocr":
                self.paddle_env = kwargs["env"]
                folder = argv[argv.index("--save_path") + 1]
                os.makedirs(folder)
                for name in os.listdir(argv[argv.index("-i") + 1]):
                    with open(os.path.join(folder, name[:-4] + "_res.json"),
                              "w", encoding="utf-8") as handle:
                        json.dump({"rec_texts": ["slow tides"], "rec_scores": [0.9],
                                   "rec_boxes": [[10, 20, 210, 50]]}, handle)
                return subprocess.CompletedProcess(argv, self.paddle_status, b"")
            return subprocess.CompletedProcess(argv, 0, out)
        monkeypatch.setattr(pdfocr.toolcapture, "watched", watched)
        monkeypatch.setattr(ocrengines, "_tesseract_languages", {"eng", "osd"})
        self.it = pdfocr._Scan("in.pdf", str(tmp_path), [1, 2], "eng", print, {})
        yield self.it
        self.it.close()

    def _models(self, monkeypatch, *models):
        monkeypatch.setattr(llmroster, "optional", lambda *_a: (list(models), ""))
        monkeypatch.setattr(_Model, "serving", lambda model, *_a, **_k:
                            contextlib.nullcontext(model))
        monkeypatch.setattr(_Model, "sees_images", lambda _model: True)

    @staticmethod
    def _text(pages):
        return {number: [" ".join(word.text for word in line.words)
                         for line in page.lines] for number, page in pages.items()}

    def test_a_page_upside_down_is_read_upright(self, scan):
        self.osd = b"Rotate: 180\nOrientation confidence: 9.20\n"
        scan.read("tesseract", "")
        assert scan.turned == {1: 180, 2: 180}

    def test_not_one_tesseract_only_guesses_at(self, scan):
        self.osd = b"Rotate: 180\nOrientation confidence: 0.90\n"
        scan.read("tesseract", "")
        assert scan.turned == {1: 0, 2: 0}

    def test_tesseract(self, scan):
        assert self._text(scan.read("tesseract", "")) == {
            1: ["slow tides"], 2: ["slow tides"]}

    def test_paddle_on_the_cpu_has_the_gpu_hidden(self, scan):
        assert self._text(scan.read("paddle", "cpu")) == {
            1: ["slow tides"], 2: ["slow tides"]}
        assert self.paddle_env["CUDA_VISIBLE_DEVICES"] == ""

    def test_paddle_failing_gives_up(self, scan):
        self.paddle_status = 1
        with pytest.raises(pdfocr.GaveUpError):
            scan.read("paddle", "cpu")

    def test_the_model_reads_the_lines_tesseract_found(self, scan, monkeypatch):
        self._models(monkeypatch, _Model("Slow Tides", "Slow Tides"))
        assert self._text(scan.read("vision", "")) == {
            1: ["Slow Tides"], 2: ["Slow Tides"]}

    def test_a_request_holds_lines_of_several_pages(self, scan, monkeypatch):
        self.lines = [((10, 20 + 40 * at, 200, 30), ["slow", "tides"])
                      for at in range(3)]
        model = _Model(*["\n".join("%d|Slow Tides" % at for at in range(1, 7))] * 2)
        monkeypatch.setattr(llmroster, "batch_size", lambda *_a: 6)
        self._models(monkeypatch, model)
        assert self._text(scan.read("vision", "")) == {
            1: ["Slow Tides"] * 3, 2: ["Slow Tides"] * 3}
        assert model.asked == [6]

    def test_so_are_those_of_an_answer_without_numbers(self, scan, monkeypatch):
        monkeypatch.setattr(llmroster, "batch_size", lambda *_a: 2)
        self._models(monkeypatch, _Model("Here they are", "Slow Tides",
                                         "Slow Tides"))
        assert self._text(scan.read("vision", "")) == {
            1: ["Slow Tides"], 2: ["Slow Tides"]}

    def test_a_line_left_out_is_asked_alone(self, scan, monkeypatch):
        monkeypatch.setattr(llmroster, "batch_size", lambda *_a: 2)
        model = _Model("1|Slow Tides", "Slow Tides")
        self._models(monkeypatch, model)
        assert self._text(scan.read("vision", "")) == {
            1: ["Slow Tides"], 2: ["Slow Tides"]}
        assert model.asked == [2, 1]

    def test_a_model_that_answers_nothing_gives_way_to_the_next(
            self, scan, monkeypatch):
        self._models(monkeypatch, _Model(None, None),
                     _Model("Slow Tides", "Slow Tides"))
        assert self._text(scan.read("vision", "")) == {
            1: ["Slow Tides"], 2: ["Slow Tides"]}

    def test_tesseract_after_the_model_reads_nothing_again(
            self, scan, monkeypatch):
        self._models(monkeypatch, _Model(None, None))
        scan.numbers = [1]
        with pytest.raises(pdfocr.GaveUpError):
            scan.read("vision", "")
        before = len(self.calls)
        assert self._text(scan.read("tesseract", "")) == {1: ["slow tides"]}
        assert len(self.calls) == before


@pytest.mark.media
@pytest.mark.skipif(bool(pdfocr.missing_tools()) or not shutil.which("tesseract"),
                    reason="needs tesseract, qpdf and poppler")
def test_a_scan_can_be_searched(tmp_path, monkeypatch):
    """With the real tools: print a line, scan it, read it back."""
    pdfs.printed(str(tmp_path / "printed.pdf"), b"BT /F 24 Tf 72 700 Td "
                 b"(1 The slow turning of the tides) Tj "
                 b"/F 12 Tf 0 -40 Td " + b"(The mud settles slowly where "
                 b"the water stands still for long.) Tj 0 -18 Td " * 12 +
                 b"(See www.example.org/tides) Tj ET")
    subprocess.run(["pdftoppm", "-r", "200", "-gray", "-singlefile",
                    str(tmp_path / "printed.pdf"), str(tmp_path / "page")],
                   check=True)
    picture = pdfocr.read_picture(str(tmp_path / "page.pgm"))
    scan, dest = str(tmp_path / "scan.pdf"), str(tmp_path / "out.pdf")
    # Upside down, as out of a feeder.
    pdfs.scanned(scan, picture.pixels[::-1], picture.width, picture.height, 200)
    assert pdfocr.pages_to_read(scan) == [1]
    assert pdfocr.add_text_layer(
        scan, dest, title="On Tides",
        environ={"pdfOcrEngines": "tesseract"}) == "tesseract"
    said = subprocess.run(["pdftotext", dest, "-"], capture_output=True,
                          text=True, check=True).stdout
    assert "The slow turning of the tides" in said
    assert pdfocr.pages_to_read(dest) == []
    told = subprocess.run(["pdfinfo", dest], capture_output=True, text=True,
                          check=True).stdout
    assert re.search(r"Tagged:\s+yes", told) and "On Tides" in told
    document = pdfobjects.Document(dest)
    assert document.catalogue()["/Outlines"]
    annotation = document.resolved(
        document.page_values(document.pages[0])["/Annots"])[0]
    assert document.resolved(annotation)["/A"]["/URI"] == \
        "u:https://www.example.org/tides"


@pytest.mark.pure
@pytest.mark.parametrize("size,requests", [(60, 1), (1, 3)])
def test_headings_seen_in_one_request_are_not_looked_at_again(
        monkeypatch, size, requests):
    asked = []

    def ask(_model, _system, prompt, *_args, **_kwargs):
        asked.append(prompt)
        return "2|1" if "level|heading" in prompt else "1|1\n2|2"
    monkeypatch.setattr(_Model, "ask", ask)
    monkeypatch.setattr(_Model, "serving", lambda model, *_a, **_k:
                        contextlib.nullcontext(model))
    monkeypatch.setattr(pdfocr.llmroster, "batch_size", lambda *_args: size)
    told = pdfocr._Headings([_Model()])
    told.choose([pdfocr.pdfstructure.Candidate((page, 0), 2.0, "Mud")
                 for page in (1, 2)])
    look = told.look([headinglook.Shown("1 Mud", 1, 1, True),
                      headinglook.Shown("Sand", 2, 2, False)])
    assert len(asked) == requests and look == ([1, 1] if requests > 1 else [1, 2])


@pytest.mark.pure
def test_the_user_s_instructions_are_for_the_finished_bookmarks(monkeypatch):
    asked = []

    def ask(_model, _system, prompt, *_args, **_kwargs):
        asked.append(prompt)
        return "1|0" if "|bookmark" in prompt else "1|1\n2|2"
    monkeypatch.setattr(_Model, "ask", ask)
    monkeypatch.setattr(_Model, "serving", lambda model, *_a, **_k:
                        contextlib.nullcontext(model))
    monkeypatch.setattr(_Model, "at_effort", lambda model, effort:
                        asked.append(effort) or model)
    runcontext.settle(runcontext.INSTRUCTIONS_VARIABLE, "100% {chapters}")
    told = pdfocr._Headings([_Model()])
    told.choose([pdfocr.pdfstructure.Candidate((page, 0), 2.0, "Mud")
                 for page in (1, 2)])
    assert told.steer([headinglook.Shown("1 Mud", 1, 1, True)]) == [0]
    headings, effort, bookmarks = asked
    assert "100% {chapters}" not in headings and "100% {chapters}" in bookmarks
    assert effort == "medium" and bookmarks.endswith("\n\n1|1|1|1 Mud")
