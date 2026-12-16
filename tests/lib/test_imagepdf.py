"""Page images bound into a PDF - medialib.lib.imagepdf."""

from __future__ import annotations

import re
import subprocess
import zlib

import pytest

from medialib.lib import imagemagick, imagepdf, pdfpictures, tooldeps

_FRAME = ["JPEG", "1654", "2339", "200", "200", "PixelsPerInch", "", "sRGB"]


@pytest.mark.pure
class TestResolution:
    @pytest.mark.parametrize("dpi,unit,believed", [
        ("200", "PixelsPerInch", 200), ("80", "PixelsPerCentimeter", 203.2),
        # what programs write for want of a better, no unit, and a page of
        # more than four feet
        ("72", "PixelsPerInch", 2339 / 11.69), ("200", "Undefined", 2339 / 11.69),
        ("30", "PixelsPerInch", 2339 / 11.69), ("", "PixelsPerInch", 2339 / 11.69)])
    def test_believed_where_a_sheet_could_have_it(self, dpi, unit, believed):
        frame = [*_FRAME[:3], dpi, dpi, unit, "", "sRGB"]
        assert imagepdf._dpi(frame) == pytest.approx(believed)


@pytest.mark.fs
def test_a_bitmap_is_turned_to_the_black_a_pdf_has(tmp_path):
    (tmp_path / "a.pnm").write_bytes(b"P4\n8 2\n\xff\x00")
    sheet = imagepdf._unpacked(str(tmp_path / "a.pnm"), 100)
    assert zlib.decompress(sheet.data) == b"\x00\xff"
    assert b"/BitsPerComponent 1" in sheet.entries


def _magick(*argv):
    subprocess.run(imagemagick.convert_argv(list(map(str, argv))), check=True)


@pytest.mark.media
@pytest.mark.skipif(not tooldeps.tool_present(imagemagick.CONVERT_SPEC)
                    or not tooldeps.tool_present("pdfimages"),
                    reason="needs ImageMagick and poppler")
class TestWrite:
    def _listed(self, path):
        told = subprocess.run(["pdfimages", "-list", path], capture_output=True,
                              text=True, check=True).stdout
        return [line.split() for line in told.splitlines()[2:]]

    def test_each_image_is_a_page_and_a_jpeg_stays_as_it_is(self, tmp_path):
        _magick("-size", "400x600", "gradient:red-blue", tmp_path / "1.jpg")
        _magick("-size", "300x200", "gradient:", tmp_path / "2.png")
        _magick("-size", "300x200", "xc:white", "-size", "300x200", "xc:black",
                "-monochrome", tmp_path / "3.tif")
        dest = str(tmp_path / "out.pdf")
        assert imagepdf.write([str(tmp_path / name) for name in
                               ("1.jpg", "2.png", "3.tif")],
                              dest, str(tmp_path)) == 4
        assert (tmp_path / "1.jpg").read_bytes() in (tmp_path / "out.pdf").read_bytes()
        rows = self._listed(dest)
        assert [row[3:5] for row in rows] == [
            ["400", "600"], ["300", "200"], ["300", "200"], ["300", "200"]]

    def test_a_page_on_its_side_is_stood_up(self, tmp_path):
        _magick("-size", "400x600", "gradient:", tmp_path / "flat.jpg")
        data = (tmp_path / "flat.jpg").read_bytes()
        # The camera's mark: an Exif block of one entry, orientation 6.
        exif = (b"Exif\x00\x00MM\x00\x2a\x00\x00\x00\x08\x00\x01\x01\x12\x00\x03"
                b"\x00\x00\x00\x01\x00\x06\x00\x00\x00\x00\x00\x00")
        (tmp_path / "side.jpg").write_bytes(
            data[:2] + b"\xff\xe1" + (len(exif) + 2).to_bytes(2, "big") + exif
            + data[2:])
        dest = str(tmp_path / "out.pdf")
        imagepdf.write([str(tmp_path / "side.jpg")], dest, str(tmp_path))
        assert self._listed(dest)[0][3:5] == ["600", "400"]
        told = subprocess.run(["pdfinfo", dest], capture_output=True, text=True,
                              check=True).stdout
        wide, high = re.search(r"Page size:\s+([\d.]+) x ([\d.]+)", told).groups()
        assert float(wide) > float(high)

    def test_what_is_no_picture_is_said(self, tmp_path):
        (tmp_path / "1.jpg").write_bytes(b"nothing of the kind")
        with pytest.raises(imagepdf.ImageError, match=r"1\.jpg"):
            imagepdf.write([str(tmp_path / "1.jpg")], str(tmp_path / "o.pdf"),
                           str(tmp_path))


@pytest.mark.pure
def test_a_damaged_jpeg_has_no_size():
    with pytest.raises(ValueError):
        pdfpictures.jpeg_size(b"\xff\xd8\xff")
