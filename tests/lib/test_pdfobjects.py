"""A PDF changed through qpdf - medialib.lib.pdfobjects."""

from __future__ import annotations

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
