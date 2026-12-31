"""Tests for medialib.lib.djvu: DjVu decode (ddjvu) and encode (pdf2djvu)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from medialib.lib import (
    booktext,
    comicpdf,
    djvu,
    enums,
    llmclient,
    resolutionlimit,
    runcontext,
    thumbnails,
    toolcapture,
)

pytestmark = pytest.mark.fs


class TestIsDjvu:
    @pytest.mark.parametrize("name,expected", [
        ("book.djvu", True),
        ("BOOK.DJVU", True),
        ("scan.djv", True),
        ("scan.DJV", True),
        ("report.pdf", False),
        ("page.jpg", False),
        ("djvu", False),
    ])
    def test_recognises_djvu_extensions(self, name, expected):
        assert djvu.is_djvu(name) is expected


class TestToPdf:
    def test_decodes_with_ddjvu(self, tmp_path, monkeypatch):
        src = tmp_path / "book.djvu"
        dest = tmp_path / "book.pdf"
        src.write_bytes(b"AT&TFORM")
        seen = []

        def fake_watched(argv, **_kwargs):
            seen.append(argv)
            Path(argv[3]).write_bytes(b"%PDF-1.4\n")
            return subprocess.CompletedProcess(argv, 0, b"", b"")

        monkeypatch.setattr(toolcapture, "watched", fake_watched)
        djvu.to_pdf(str(src), str(dest))
        assert seen == [["ddjvu", "-format=pdf",
                         os.path.abspath(str(src)),
                         os.path.abspath(str(dest))]]
        assert dest.read_bytes() == b"%PDF-1.4\n"

    def test_raises_on_nonzero_exit_or_empty_output(self, tmp_path, monkeypatch):
        src = tmp_path / "broken.djvu"
        dest = tmp_path / "broken.pdf"
        src.write_bytes(b"bad")

        monkeypatch.setattr(
            toolcapture, "watched",
            lambda argv, **_k: subprocess.CompletedProcess(argv, 1, b"", b"err"))
        with pytest.raises(djvu.DjvuError, match="broken.djvu"):
            djvu.to_pdf(str(src), str(dest))

        def empty_file(argv, **_k):
            Path(argv[3]).write_bytes(b"")
            return subprocess.CompletedProcess(argv, 0, b"", b"")

        monkeypatch.setattr(toolcapture, "watched", empty_file)
        with pytest.raises(djvu.DjvuError, match="broken.djvu"):
            djvu.to_pdf(str(src), str(dest))

    def test_honours_run_interruption(self, tmp_path, monkeypatch):
        monkeypatch.setattr(runcontext, "interrupted", lambda: True)
        with pytest.raises(llmclient.RunInterruptedError):
            djvu.to_pdf(str(tmp_path / "a.djvu"), str(tmp_path / "a.pdf"))


class TestFromPdf:
    def test_encodes_with_pdf2djvu_and_options(self, tmp_path, monkeypatch):
        src = tmp_path / "book.pdf"
        dest = tmp_path / "book.djvu"
        src.write_bytes(b"%PDF-1.4\n")
        seen = []

        def fake_watched(argv, **_kwargs):
            seen.append(argv)
            out = argv[argv.index("-o") + 1]
            Path(out).write_bytes(b"AT&TFORM")
            return subprocess.CompletedProcess(argv, 0, b"", b"")

        monkeypatch.setattr(toolcapture, "watched", fake_watched)
        djvu.from_pdf(str(src), str(dest),
                      limit=resolutionlimit.Limit(dpi=200), jobs=4)
        assert seen == [["pdf2djvu", "-q", "-o", os.path.abspath(str(dest)),
                         "-d", "200", "-j", "4", os.path.abspath(str(src))]]
        assert dest.read_bytes() == b"AT&TFORM"

    def test_clamps_dpi_and_omits_jobs_when_one(self, tmp_path, monkeypatch):
        src = tmp_path / "book.pdf"
        dest = tmp_path / "book.djvu"
        src.write_bytes(b"%PDF-1.4\n")
        seen = []

        def fake_watched(argv, **_kwargs):
            seen.append(argv)
            Path(argv[argv.index("-o") + 1]).write_bytes(b"AT&TFORM")
            return subprocess.CompletedProcess(argv, 0, b"", b"")

        monkeypatch.setattr(toolcapture, "watched", fake_watched)
        djvu.from_pdf(str(src), str(dest),
                      limit=resolutionlimit.Limit(dpi=50), jobs=1)
        assert seen[-1] == ["pdf2djvu", "-q", "-o", os.path.abspath(str(dest)),
                            "-d", "72", os.path.abspath(str(src))]
        djvu.from_pdf(str(src), str(dest),
                      limit=resolutionlimit.Limit(dpi=9000), jobs=1)
        assert seen[-1] == ["pdf2djvu", "-q", "-o", os.path.abspath(str(dest)),
                            "-d", "6000", os.path.abspath(str(src))]
        djvu.from_pdf(str(src), str(dest),
                      limit=resolutionlimit.Limit(height=2000), jobs=1)
        assert seen[-1] == ["pdf2djvu", "-q", "-o", os.path.abspath(str(dest)),
                            os.path.abspath(str(src))]

    def test_raises_on_failure(self, tmp_path, monkeypatch):
        src = tmp_path / "book.pdf"
        dest = tmp_path / "book.djvu"
        src.write_bytes(b"%PDF-1.4\n")
        monkeypatch.setattr(
            toolcapture, "watched",
            lambda argv, **_k: subprocess.CompletedProcess(argv, 1, b"", b""))
        with pytest.raises(djvu.DjvuError, match="book.pdf"):
            djvu.from_pdf(str(src), str(dest), jobs=1)

    def test_honours_run_interruption(self, tmp_path, monkeypatch):
        monkeypatch.setattr(runcontext, "interrupted", lambda: True)
        with pytest.raises(llmclient.RunInterruptedError):
            djvu.from_pdf(str(tmp_path / "a.pdf"), str(tmp_path / "a.djvu"))


class TestCentralizedEnumsAndHelpers:
    def test_extensions_come_from_enums(self):
        assert djvu.EXTENSIONS is enums.DJVU_EXTENSIONS
        assert "djvuExtensions" in enums.LISTS
        assert set(enums.DJVU_EXTENSIONS) <= set(enums.COMIC_DOCUMENT_EXTENSIONS)
        assert set(enums.DJVU_EXTENSIONS) <= set(enums.BOOK_INPUT_EXTENSIONS)
        assert set(enums.DJVU_EXTENSIONS) <= set(enums.NARRATABLE_BOOK_EXTENSIONS)
        assert enums.file_kind("scan.djvu") == "document"
        assert enums.file_kind("scan.djv") == "document"

    def test_to_pdf_single_page_passes_page_flag(self, tmp_path, monkeypatch):
        src = tmp_path / "booklet.djvu"
        dest = tmp_path / "page1.pdf"
        src.write_bytes(b"AT&TFORM")
        seen = []

        def fake_watched(argv, **_kwargs):
            seen.append(argv)
            Path(argv[-1]).write_bytes(b"%PDF-1.4\n")
            return subprocess.CompletedProcess(argv, 0, b"", b"")

        monkeypatch.setattr(toolcapture, "watched", fake_watched)
        djvu.to_pdf(str(src), str(dest), page=1)
        assert seen == [["ddjvu", "-format=pdf", "-page=1",
                         os.path.abspath(str(src)),
                         os.path.abspath(str(dest))]]

    def test_as_pdf_passes_through_pdf_and_cleans_up_djvu_temp(
            self, tmp_path, monkeypatch):
        pdf = tmp_path / "plain.pdf"
        pdf.write_bytes(b"%PDF-1.4\n")
        with djvu.as_pdf(str(pdf)) as yielded:
            assert yielded == str(pdf)

        src = tmp_path / "scan.djvu"
        src.write_bytes(b"AT&TFORM")

        def fake_to_pdf(s, d, *, page=None):
            assert s == str(src) and page == 1
            Path(d).write_bytes(b"%PDF-1.4\n")

        monkeypatch.setattr(djvu, "to_pdf", fake_to_pdf)
        with djvu.as_pdf(str(src), page=1) as decoded:
            assert decoded.endswith(".pdf")
            assert os.path.isfile(decoded)
        assert not os.path.exists(decoded)

    def test_can_decode_checks_ddjvu_on_path(self, monkeypatch):
        monkeypatch.setattr(
            "shutil.which",
            lambda name: "/usr/bin/ddjvu" if name == "ddjvu" else None)
        assert djvu.can_decode() is True
        monkeypatch.setattr("shutil.which", lambda _name: None)
        assert djvu.can_decode() is False


class TestPdfConsumersAcceptDjvu:
    def test_convert_comics_discovers_and_vets_djvu(self, tmp_path, monkeypatch):
        from medialib.cli import convert_comics_archive

        book = tmp_path / "issue.djvu"
        book.write_bytes(b"AT&TFORM")
        found = convert_comics_archive.discover_comic_inputs([str(tmp_path)])
        assert found.pdfs == [str(book)]
        assert comicpdf.document_info(str(book)) == {}

        def fake_to_pdf(_src, dest, *, page=None):
            Path(dest).write_bytes(b"%PDF-1.4\n")

        monkeypatch.setattr(djvu, "to_pdf", fake_to_pdf)
        monkeypatch.setattr(comicpdf, "_stats_line",
                            lambda path, _max_res: ("10 10 300", 0))
        assert comicpdf.comic_pdf_verdict(str(book)) == (True, 10, 10, 300)

        monkeypatch.setattr(djvu, "to_pdf",
                            lambda *_a, **_k: (_ for _ in ()).throw(djvu.DjvuError("bad")))
        assert comicpdf.comic_pdf_verdict(str(book)) == (False, 0, 0, 0)
        assert comicpdf.render_comic_pdf_pages(str(book), str(tmp_path / "out")) == 1

    def test_thumbnails_extracts_cover_from_djvu_booklet(self, tmp_path, monkeypatch):
        booklet = tmp_path / "album_booklet.djvu"
        booklet.write_bytes(b"AT&TFORM")
        cover_base = str(tmp_path / "cover")
        calls = []

        def fake_to_pdf(src, dest, *, page=None):
            assert src == str(booklet) and page == 1
            Path(dest).write_bytes(b"%PDF-1.4\n")

        class _Proc:
            returncode = 0

        def fake_run(argv, may_fail=False):
            calls.append(list(argv))
            Path(cover_base + ".jpg").write_bytes(b"\xff\xd8\xff")
            return _Proc()

        monkeypatch.setattr("shutil.which", lambda name: f"/usr/bin/{name}")
        monkeypatch.setattr(djvu, "to_pdf", fake_to_pdf)
        rc = thumbnails.extract_thumbnail(
            str(tmp_path), cover_base, 150, False, run=fake_run)
        assert rc == 0
        assert calls and calls[0][0] == "pdftoppm"
        assert calls[0][1].endswith(".pdf")
        assert Path(cover_base + ".jpg").is_file()

    def test_thumbnails_falls_back_when_ddjvu_missing(self, tmp_path, monkeypatch):
        (tmp_path / "album_booklet.djvu").write_bytes(b"AT&TFORM")
        (tmp_path / "01.mp3").write_bytes(b"")
        cover_base = str(tmp_path / "cover")
        calls = []

        class _Proc:
            returncode = 0

        def fake_run(argv, may_fail=False):
            calls.append(list(argv))
            return _Proc()

        monkeypatch.setattr(
            "shutil.which",
            lambda name: "/usr/bin/pdftoppm" if name == "pdftoppm" else None)
        rc = thumbnails.extract_thumbnail(
            str(tmp_path), cover_base, 150, False, run=fake_run)
        assert rc == 0
        assert calls and calls[0][0] == "ffmpeg"

    def test_booktext_routes_djvu_to_djvutxt_or_ebook_convert(self, monkeypatch):
        seen = []

        def fake_converter(argv):
            seen.append(list(argv))
            return 0

        monkeypatch.setattr(booktext, "_converter", fake_converter)
        monkeypatch.setattr(
            "shutil.which",
            lambda name: "/usr/bin/djvutxt" if name == "djvutxt" else None)
        assert booktext.book_to_text("/lib/a.djvu", "/out/a.txt") == 0
        assert seen[-1] == ["djvutxt", "/lib/a.djvu", "/out/a.txt"]

        monkeypatch.setattr("shutil.which", lambda _name: None)
        assert booktext.book_to_text("/lib/a.djv", "/out/a.txt") == 0
        assert seen[-1] == ["ebook-convert", "/lib/a.djv", "/out/a.txt"]
