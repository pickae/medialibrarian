"""The pixels of all the pages of an archive, added up."""

from __future__ import annotations

import shutil
import struct
import subprocess
import tarfile
import zipfile

import pytest

from medialib.lib import comicpixels

pytestmark = pytest.mark.fs

EXTENSIONS = ["png", "jpg", "tif"]


def _png(width, height):
    return (b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR"
            + struct.pack(">II", width, height) + bytes(9))


@pytest.fixture
def book(tmp_path):
    folder = tmp_path / "book"
    (folder / "ch 1").mkdir(parents=True)
    (folder / "ch 1" / "01.png").write_bytes(_png(100, 200))
    (folder / "02.PNG").write_bytes(_png(300, 100))
    (folder / "ComicInfo.xml").write_text("<ComicInfo/>")
    return folder


def _pack(book, comic, compression=zipfile.ZIP_STORED):
    files = sorted(path for path in book.rglob("*") if path.is_file())
    if comic.suffix == ".cbt":
        with tarfile.open(comic, "w") as archive:
            for path in files:
                archive.add(path, path.relative_to(book))
    else:
        with zipfile.ZipFile(comic, "w", compression) as archive:
            for path in files:
                archive.write(path, path.relative_to(book))
    return str(comic)


def _pixels(comic, container, pages=2, scratch=""):
    return comicpixels.archive_pixels(comic, container, EXTENSIONS, pages,
                                      str(scratch))


@pytest.mark.parametrize("compression", [zipfile.ZIP_STORED,
                                         zipfile.ZIP_DEFLATED])
def test_a_zip_is_added_up_page_by_page(tmp_path, book, compression):
    comic = _pack(book, tmp_path / "c.cbz", compression)
    assert _pixels(comic, "zip") == "50000"


def test_a_tar_is_too(tmp_path, book):
    assert _pixels(_pack(book, tmp_path / "c.cbt"), "tar") == "50000"


@pytest.mark.skipif(not shutil.which("7z"), reason="needs 7z")
def test_a_seven_zip_is_unpacked_and_leaves_nothing_behind(tmp_path, book):
    comic = tmp_path / "c.7z"
    subprocess.run(["7z", "a", "-bd", str(comic), "."], cwd=book, check=True,
                   stdout=subprocess.DEVNULL)
    comic = comic.rename(tmp_path / "c.cb7")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    assert _pixels(str(comic), "7z", scratch=scratch) == "50000"
    assert list(scratch.iterdir()) == []


def test_a_total_that_would_leave_a_page_out_is_no_total(tmp_path, book):
    comic = _pack(book, tmp_path / "c.cbz")
    assert _pixels(comic, "zip", pages=3) == ""
    (book / "03.png").write_text("no picture")
    comic = _pack(book, tmp_path / "d.cbz")
    assert _pixels(comic, "zip", pages=3) == ""


def test_a_file_that_is_no_archive_has_no_total(tmp_path):
    comic = tmp_path / "c.cbz"
    comic.write_text("xx")
    for container in ("zip", "tar", "7z", "rar", "ace"):
        assert _pixels(str(comic), container) == ""


def test_a_format_not_read_here_is_imagemagicks(tmp_path, book, monkeypatch):
    (book / "03.tif").write_bytes(b"II*\x00 the whole page")
    comic = _pack(book, tmp_path / "c.cbz")

    def identify(argv, input, **_options):
        assert input == b"II*\x00 the whole page"
        return subprocess.CompletedProcess(argv, 0, b"10 20\n10 20\n")
    monkeypatch.setattr(comicpixels.subprocess, "run", identify)
    assert _pixels(comic, "zip", pages=3) == "50200"
