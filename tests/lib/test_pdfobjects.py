"""A PDF changed through qpdf - medialib.lib.pdfobjects."""

from __future__ import annotations

import base64
import math
import os
import subprocess
import tempfile

import pytest

from medialib.lib import pdfobjects, tooldeps
from tests import pdfs


@pytest.mark.stubbed
@pytest.mark.skipif(not tooldeps.tool_present("qpdf"), reason="needs qpdf")
class TestConfined:
    """A qpdf its system keeps out of the folders the PDF and the result are
    in, as Ubuntu's keeps it off the RAM disk."""

    @pytest.fixture(autouse=True)
    def closed(self, tmp_path, monkeypatch):
        self.shut, self.open = tmp_path / "shut", tmp_path / "open"
        self.shut.mkdir()
        self.open.mkdir()
        monkeypatch.setattr(tempfile, "tempdir", str(self.open))
        monkeypatch.setattr(pdfobjects, "_closed", set())
        monkeypatch.setattr(pdfobjects, "_device", lambda path: int(
            str(path).startswith(str(self.shut))))
        real = subprocess.run
        self.refused = 0

        def run(argv, **kwargs):
            if argv[0] == "qpdf" and any(str(self.shut) in word for word in argv):
                self.refused += 1
                return subprocess.CompletedProcess(argv, 2, b"", b"denied")
            return real(argv, **kwargs)

        monkeypatch.setattr(subprocess, "run", run)

    def test_it_is_run_where_it_may(self):
        source, dest = str(self.shut / "in.pdf"), str(self.shut / "out.pdf")
        pdfs.printed(source, b"BT /F 12 Tf 72 700 Td (Mud) Tj ET")
        document = pdfobjects.Document(source)
        document.turn(1, 90)
        document.write(dest)
        assert pdfobjects.Document(dest).pages[0].turned == 90
        # Found out once, and not tried there again.
        assert self.refused == 1
        assert sorted(os.listdir(self.shut)) == ["in.pdf", "out.pdf"]

    def test_what_is_no_pdf_is_none_anywhere(self):
        (self.shut / "in.pdf").write_bytes(b"nothing")
        with pytest.raises(pdfobjects.PdfError):
            pdfobjects.Document(str(self.shut / "in.pdf"))
        assert pdfobjects._closed == set()


@pytest.mark.media
@pytest.mark.skipif(not tooldeps.tool_present("qpdf"), reason="needs qpdf")
def test_changes_to_objects_packed_together_are_all_written(tmp_path):
    plain, packed, made = (str(tmp_path / name) for name in (
        "plain.pdf", "packed.pdf", "made.pdf"))
    pdfs.printed(plain, *[b"BT ET"] * 400)
    subprocess.run(["qpdf", "--object-streams=generate", plain, packed],
                   check=True)
    document = pdfobjects.Document(packed)
    for page in document.pages[::3]:
        document.update(page.ref, {"/Rotate": 90})
    document.write(made)
    assert [page.turned for page in pdfobjects.Document(made).pages] == [
        90 if at % 3 == 0 else 0 for at in range(400)]


@pytest.mark.stubbed
@pytest.mark.skipif(not tooldeps.tool_present("qpdf"), reason="needs qpdf")
class TestStraighten:
    """What a page shows, turned about the middle of its visible part."""

    def _document(self, tmp_path, more=b""):
        path = str(tmp_path / "in.pdf")
        pdfs.printed(path, b"BT /F 12 Tf 72 700 Td (Mud) Tj ET", more=more)
        return pdfobjects.Document(path)

    def _matrix(self, document):
        contents = document.page_values(document.pages[0])["/Contents"]
        first = document._objects[contents[0]]["stream"]["data"]
        told = base64.b64decode(first).split()
        assert told[0] == b"q" and told[-1] == b"cm"
        return [float(number) for number in told[1:-1]]

    @pytest.mark.parametrize("more,middle", [
        (b"", (306, 396)),
        (b"/MediaBox [100 -50 500 550]", (300, 250)),
        (b"/CropBox [0 0 200 300] /Rotate 90", (100, 150))])
    def test_the_middle_of_what_is_seen_stays(self, tmp_path, more, middle):
        document = self._document(tmp_path, more)
        document.straighten(1, 3)
        a, b, c, d, e, f = self._matrix(document)
        x, y = middle
        assert (a * x + c * y + e, b * x + d * y + f) == pytest.approx(
            middle, abs=1e-3)
        # Clockwise: a place right of the middle goes down.
        assert b * (x + 100) + d * y + f == pytest.approx(
            y - 100 * math.sin(math.radians(3)), abs=1e-3)

    def test_what_the_page_draws_is_carried_over(self, tmp_path):
        document = self._document(tmp_path)
        before = document.page_values(document.pages[0])["/Contents"]
        document.straighten(1, 2)
        document.straighten(1, 1)
        dest = str(tmp_path / "out.pdf")
        document.write(dest)
        held = document.page_values(document.pages[0])["/Contents"]
        assert held[2] == before and len(held) == 5
        assert len(pdfobjects.Document(dest).page_values(
            pdfobjects.Document(dest).pages[0])["/Contents"]) == 5

    @pytest.mark.parametrize("ground,said", [
        ((0.5,), b"0.500 g"), ((1, 0.9, 0.8), b"1.000 0.900 0.800 rg")])
    def test_the_corners_that_come_free_show_the_ground(self, tmp_path, ground,
                                                        said):
        document = self._document(tmp_path, b"/CropBox [10 20 210 320]")
        document.straighten(1, 2, ground)
        first = document.page_values(document.pages[0])["/Contents"][0]
        assert base64.b64decode(
            document._objects[first]["stream"]["data"]).startswith(
                b"q " + said + b" 10.0000 20.0000 200.0000 300.0000 re f Q\nq ")
