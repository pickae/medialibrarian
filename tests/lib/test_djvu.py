"""Tests for medialib.lib.djvu: DjVu decode (ddjvu) and encode (pdf2djvu)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from medialib.lib import djvu, llmclient, resolutionlimit, runcontext, toolcapture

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
