"""Tests for medialib.lib.pageink: the mask of a page's ink and the box brought
in to it."""

from __future__ import annotations

import subprocess

import pytest

from medialib.lib import imagemagick, pageink


@pytest.mark.pure
class TestMask:
    def test_a_pgm_is_read(self):
        blob = b"P5\n# made\n3 2\n255\n" + bytes([0, 1, 2, 3, 4, 5])
        assert pageink.parse_pgm(blob) == (3, 2, bytes([0, 1, 2, 3, 4, 5]))
        assert pageink.parse_pgm(b"P6\n1 1\n255\n\0\0\0") is None
        assert pageink.parse_pgm(b"P5\n3 2\n255\n\0") is None

    def test_cells_and_pixels_of_a_page_that_is_no_multiple_of_a_cell(self):
        mask = pageink.Mask(3, 2, bytes([0, 1, 0, 0, 1, 1]), 10, 7)
        assert mask.bounds() == (1, 0, 3, 2)
        assert mask.to_page((1, 0, 3, 2)) == (3, 0, 10, 7)
        assert mask.to_cells((3, 0, 10, 7)) == (0, 0, 3, 2)


@pytest.mark.media
class TestInk:
    """A block of ink with a 2x2 speck and a small mark above it, 16 and 36
    cells of the dilated mask."""

    @pytest.fixture
    def page(self, tmp_path):
        path = tmp_path / "page.png"
        subprocess.run(imagemagick.convert_argv(
            ["-size", "1000x1400", "xc:white", "-fill", "black",
             "-draw", "rectangle 100,160 899,1239",
             "-draw", "rectangle 20,20 27,27",
             "-draw", "rectangle 500,80 515,95", str(path)]), check=True)
        return str(path)

    @pytest.mark.parametrize("least, bounds, box", [
        (1, (4, 4, 226, 311), (20, 20, 900, 1240)),
        (24, (24, 19, 226, 311), (100, 80, 900, 1240)),
        (60, (24, 39, 226, 311), (100, 160, 900, 1240)),
    ])
    def test_areas_below_the_limit_are_left_out(self, page, least, bounds, box):
        mask = pageink.ink_mask(page, "white", "10%", 1000, 1400, least)
        assert mask is not None and mask.bounds() == bounds
        assert pageink.box_without_specks(
            page, "white", "10%", 1000, 1400, (20, 20, 900, 1240),
            least) == box

    def test_a_page_is_measured_in_one_look(self, page):
        found = pageink.measure(page, "10%")
        assert found is not None
        width, height, box, corners = found
        assert (width, height, box) == (1000, 1400, (20, 20, 900, 1240))
        assert [lightness for _colour, lightness in corners] == [100] * 4

    def test_a_file_that_is_no_picture_has_no_ink_and_no_measure(self, tmp_path):
        path = tmp_path / "page.png"
        path.write_bytes(b"no picture")
        assert pageink.measure(str(path), "10%") is None
        assert pageink.ink_mask(str(path), "white", "10%", 10, 10, 24) is None
