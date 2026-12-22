"""The pictures of scanned PDFs in less space - medialib.lib.pdfpictures."""

from __future__ import annotations

import os
import random
import shutil
import subprocess

import pytest

from medialib.lib import pdfobjects, pdfpictures, resolutionlimit
from tests import pdfs

_needs = pytest.mark.skipif(
    not all(map(shutil.which, ("qpdf", "pdfimages", "pdftoppm", "jbig2"))),
    reason="needs qpdf, jbig2 and poppler")


def _print(width: int, height: int, paper: int = 250) -> list[bytearray]:
    """Rows of grey that look like print: dark strokes on uneven paper."""
    told = random.Random(4)
    rows = [bytearray(told.randrange(paper - 25, paper) for _ in range(width))
            for _ in range(height)]
    for top in range(40, height - 40, 40):
        for left in range(40, width - 40, 12):
            if told.random() < 0.8:
                for row in rows[top:top + 18]:
                    row[left:left + 4] = b"\x20" * 4
    return rows


@pytest.mark.media
@_needs
class TestShrink:
    def test_black_and_white_keeps_every_pixel(self, tmp_path):
        rows = _print(1203, 1400)
        bits = b"".join(int("".join("01"[grey > 128] for grey in row).ljust(
            1208, "1"), 2).to_bytes(151, "big") for row in rows)
        src, dest = str(tmp_path / "in.pdf"), str(tmp_path / "out.pdf")
        pdfs.scanned(src, bits, 1203, 1400, 150, bits=1)
        # Zipped it is packed well already, so it is only asked of the pixels.
        document = pdfobjects.Document(src)
        ref = next(ref for ref, entries in document.streams()
                   if entries.get("/Subtype") == "/Image")
        entries = {**document.resolved(ref), "/Length": 10 ** 6}
        document._objects[ref]["stream"]["dict"] = entries
        assert pdfpictures.shrink_pictures(document, "lossless", str(tmp_path))
        document.write(dest)
        for path, stem in ((src, "a"), (dest, "b")):
            subprocess.run(["pdfimages", path, str(tmp_path / stem)], check=True)
        assert pdfpictures._bits(str(tmp_path / "a-000.pbm")) == \
            pdfpictures._bits(str(tmp_path / "b-000.pbm"))
        listing = subprocess.run(["pdfimages", "-list", dest], check=True,
                                 capture_output=True, text=True).stdout
        assert "jbig2" in listing

    @pytest.mark.skipif(not (shutil.which("convert") or shutil.which("magick")),
                        reason="needs ImageMagick")
    @pytest.mark.parametrize("paper", [250, 190])
    def test_a_grey_page_is_split_into_print_and_paper(self, tmp_path, paper):
        src, dest = str(tmp_path / "in.pdf"), str(tmp_path / "out.pdf")
        pdfs.scanned(src, b"".join(_print(1200, 1400, paper)), 1200, 1400, 150)
        assert pdfpictures.shrink(src, dest, "layers")
        assert os.path.getsize(dest) < os.path.getsize(src) / 4
        shown = []
        for path in (src, dest):
            shown.append(subprocess.run(
                ["pdftoppm", "-r", "150", "-gray", path], check=True,
                capture_output=True).stdout[-1200 * 1400:])
        unlike = sum((one > 128) != (other > 128)
                     for one, other in zip(*shown, strict=True))
        assert unlike < 0.01 * len(shown[0])

    @pytest.mark.skipif(not shutil.which("opj_compress"),
                        reason="needs opj_compress")
    def test_greys_are_coded_again_and_look_the_same(self, tmp_path):
        src, dest = str(tmp_path / "in.pdf"), str(tmp_path / "out.pdf")
        pdfs.scanned(src, b"".join(_print(1200, 1400)), 1200, 1400, 150)
        assert pdfpictures.shrink(src, dest, "jpeg2000")
        assert os.path.getsize(dest) < os.path.getsize(src) * 0.7
        shown = [subprocess.run(
            ["pdftoppm", "-r", "150", "-gray", path], check=True,
            capture_output=True).stdout[-1200 * 1400:] for path in (src, dest)]
        off = sum(abs(one - other) for one, other in zip(*shown, strict=True))
        assert off < 6 * len(shown[0])

    def test_a_dark_photo_is_not_taken_for_print(self, tmp_path):
        if not (shutil.which("convert") or shutil.which("magick")):
            pytest.skip("needs ImageMagick")
        rows = _print(1200, 1400)
        for at in range(400, 1000):
            # Soft bands between mid grey and dark, as a photo has.
            rows[at][200:1000] = bytes(
                110 + 70 * (left // 40 % 2) for left in range(800))
        pixels = tmp_path / "in.pgm"
        pixels.write_bytes(b"P5\n1200 1400\n255\n" + b"".join(rows))
        form, (_ground, _ink, _stencil) = pdfpictures._split(
            {"/Width": 1200, "/Height": 1400, "/ColorSpace": "/DeviceGray"},
            str(pixels), str(tmp_path))
        assert form
        mask = pdfpictures._bits(str(tmp_path / "mask.pbm"))[-150 * 1400:]
        inside = b"".join(mask[at * 150 + 40:at * 150 + 110]
                          for at in range(500, 900))
        assert not any(inside)

    @pytest.mark.parametrize("kind", [
        b"/ColorSpace /DeviceGray", b"/ColorSpace [/DeviceGray]",
        b"/ImageMask true"])
    def test_a_page_in_black_and_white_is_shown_the_same(self, tmp_path, kind):
        src, dest = str(tmp_path / "in.pdf"), str(tmp_path / "out.pdf")
        rows = _print(1200, 1400)
        bits = b"".join(int("".join("01"[grey > 128] for grey in row), 2)
                        .to_bytes(150, "big") for row in rows)
        pdfs.scanned(src, bits, 1200, 1400, 150, bits=1, kind=kind, packed=False)
        assert pdfpictures.shrink(src, dest)
        assert "jbig2" in subprocess.run(
            ["pdfimages", "-list", dest], check=True, capture_output=True,
            text=True).stdout
        shown = [subprocess.run(["pdftoppm", "-r", "150", "-gray", path],
                                check=True, capture_output=True).stdout
                 for path in (src, dest)]
        assert shown[0] == shown[1] and min(shown[0][20:]) == 0

    @pytest.mark.skipif(not shutil.which("opj_compress"),
                        reason="needs opj_compress")
    def test_blank_paper_stays_as_light_as_it_is(self, tmp_path):
        src, dest = str(tmp_path / "in.pdf"), str(tmp_path / "out.pdf")
        told = random.Random(4)
        pixels = bytearray(told.choice((252, 253, 254)) for _ in range(1200 * 1400))
        for at in range(600, 620):
            pixels[at * 1200 + 500:at * 1200 + 540] = b"\x20" * 40
        pdfs.scanned(src, bytes(pixels), 1200, 1400, 150)
        assert pdfpictures.shrink(src, dest, "jpeg2000")
        shown = subprocess.run(["pdftoppm", "-r", "150", "-gray", dest],
                               check=True, capture_output=True).stdout
        corner = [grey for at in range(200) for grey in
                  shown[-1200 * 1400:][at * 1200:at * 1200 + 200]]
        assert abs(sum(corner) / len(corner) - 253) < 2

    def test_nothing_to_gain_writes_nothing(self, tmp_path):
        src, dest = str(tmp_path / "in.pdf"), tmp_path / "out.pdf"
        pdfs.printed(src, b"BT /F 24 Tf 72 700 Td (Tides) Tj ET")
        assert not pdfpictures.shrink(src, str(dest))
        assert not dest.exists()


@pytest.mark.pure
def _pictures(path: str) -> list[tuple[int, int, str]]:
    """The width, height and coding of each picture in a PDF."""
    listing = subprocess.run(["pdfimages", "-list", path], check=True,
                             capture_output=True, text=True).stdout
    return [(int(row[3]), int(row[4]), row[8])
            for row in map(str.split, listing.splitlines()[2:])]


@pytest.mark.media
@_needs
@pytest.mark.skipif(not (shutil.which("convert") or shutil.which("magick")),
                    reason="needs ImageMagick")
class TestMaxHeight:
    @pytest.fixture
    def grey(self, tmp_path):
        src = str(tmp_path / "in.pdf")
        pdfs.scanned(src, b"".join(_print(1203, 1601)), 1203, 1601, 150)
        return src

    @pytest.mark.parametrize("way", ["keep", "lossless", "jpeg2000", "layers"])
    def test_a_page_is_scaled_down_to_the_limit(self, tmp_path, grey, way):
        dest = str(tmp_path / "out.pdf")
        assert pdfpictures.shrink(grey, dest, way, limit=resolutionlimit.Limit(1400))
        assert max(high for _wide, high, _kind in _pictures(dest)) == 1400
        shown = [subprocess.run(
            ["pdftoppm", "-r", "36", "-gray", path], check=True,
            capture_output=True).stdout for path in (grey, dest)]
        assert len(shown[0]) == len(shown[1])
        assert sum(abs(one - other) for one, other in
                   zip(*shown, strict=True)) < 8 * len(shown[0])

    def test_a_width_is_a_limit_too(self, tmp_path, grey):
        dest = str(tmp_path / "out.pdf")
        assert pdfpictures.shrink(grey, dest, "keep",
                                  limit=resolutionlimit.Limit(width=401))
        wide, high, _kind = _pictures(dest)[0]
        assert wide == 401 and abs(high - 1601 / 3) < 1

    def test_a_resolution_is_a_limit_too(self, tmp_path, grey):
        dest = str(tmp_path / "out.pdf")
        assert pdfpictures.shrink(grey, dest, "keep",
                                  limit=resolutionlimit.Limit(dpi=75))
        wide, high, _kind = _pictures(dest)[0]
        assert abs(wide - 601.5) <= 0.5 and abs(high - 800.5) <= 0.5

    @pytest.mark.parametrize("limit", [
        resolutionlimit.Limit(1601), resolutionlimit.Limit(5000),
        resolutionlimit.Limit(dpi=149),
        resolutionlimit.Limit(width=1203), resolutionlimit.Limit(dpi=600)])
    def test_nothing_is_scaled_up(self, tmp_path, grey, limit):
        dest = tmp_path / "out.pdf"
        assert not pdfpictures.shrink(grey, str(dest), "keep", limit=limit)
        assert not dest.exists()

    def test_a_turned_page_is_as_high_as_it_is_shown(self, tmp_path, grey):
        document = pdfobjects.Document(grey)
        document.turn(1, 90)
        pdfpictures.shrink_pictures(document, "keep", str(tmp_path),
                                    resolutionlimit.Limit(602))
        dest = str(tmp_path / "out.pdf")
        document.write(dest)
        wide, high, _kind = _pictures(dest)[0]
        assert (wide, high) == (602, 801)

    @pytest.mark.parametrize("kind", [
        b"/ColorSpace /DeviceGray", b"/ImageMask true",
        b"/ColorSpace [/Indexed /DeviceRGB 1 <000000FFFFFF>]"])
    @pytest.mark.parametrize("jbig2", [True, False])
    def test_black_and_white_stays_so(self, tmp_path, monkeypatch, kind, jbig2):
        if not jbig2:
            there = pdfpictures.tooldeps.tool_present
            monkeypatch.setattr(pdfpictures.tooldeps, "tool_present",
                                lambda tool: tool != "jbig2" and there(tool))
        # Black but for a white band at the top.
        src, dest = str(tmp_path / "in.pdf"), str(tmp_path / "out.pdf")
        bits = b"\xff" * 151 * 400 + b"\0" * 151 * 1000
        pdfs.scanned(src, bits, 1203, 1400, 150, bits=1, kind=kind)
        assert pdfpictures.shrink(src, dest, "keep", limit=resolutionlimit.Limit(700))
        wide, high, _coding = _pictures(dest)[0]
        assert (wide, high) == (602, 700)
        shown = [subprocess.run(
            ["pdftoppm", "-r", "36", "-gray", path], check=True,
            capture_output=True).stdout[-289 * 336:] for path in (src, dest)]
        unlike = sum(abs(one - other) > 60
                     for one, other in zip(*shown, strict=True))
        assert unlike <= 2 * 289
        assert shown[1][289 * 20 + 100] > 200 and shown[1][289 * 300 + 100] < 50

    def test_a_jpeg_stays_one_in_colour(self, tmp_path):
        from medialib.lib import imagemagick
        photo = tmp_path / "in.jpg"
        subprocess.run(imagemagick.convert_argv(
            ["-size", "900x1200", "gradient:red-blue", str(photo)]), check=True)
        src, dest = str(tmp_path / "in.pdf"), str(tmp_path / "out.pdf")
        pdfs.scanned(src, photo.read_bytes(), 900, 1200, 150, packed=False,
                     kind=b"/ColorSpace /DeviceRGB /Filter /DCTDecode")
        assert pdfpictures.shrink(src, dest, "keep", limit=resolutionlimit.Limit(800))
        assert _pictures(dest) == [(600, 800, "jpeg")]
        assert os.path.getsize(dest) < os.path.getsize(src)


def test_the_size_a_jpeg_states():
    data = (b"\xff\xd8\xff\xe0\0\4\0\0\xff\xc0\0\x11\x08"
            b"\x00\x1e\x00\x28\x03" + b"\0" * 12)
    assert pdfpictures.jpeg_size(data) == (40, 30, 3)


@pytest.mark.fs
def test_the_bits_that_fill_a_row_up_do_not_count(tmp_path):
    for name, last in (("a", b"\x80"), ("b", b"\xff")):
        (tmp_path / name).write_bytes(b"P4\n9 1\n\xaa" + last)
    assert pdfpictures._bits(str(tmp_path / "a")) == \
        pdfpictures._bits(str(tmp_path / "b"))
