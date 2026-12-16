"""Poppler listing parsers - medialib.lib.pdfprobe."""

from __future__ import annotations

import pytest

from medialib.lib import pdfprobe
from medialib.lib.pdfprobe import ImageRow

pytestmark = pytest.mark.pure

_HEADER = (
    "page   num  type   width height  color comp bpc  enc    "
    "interp  object ID x-ppi y-ppi size ratio\n"
    "-------------------------------------------------------"
    "---------------------------------------\n"
)


class TestParsePageSizes:
    def test_reads_each_pages_dimensions(self):
        out = (
            "Title: Example\n"
            "Pages: 3\n"
            "Page    1 size: 612 x 792 pts (letter)\n"
            "Page    2 size: 595.28 x 841.89 pts (A4)\n"
            "Page    3 size: 1275 x 1650 pts\n"
        )
        assert pdfprobe.parse_page_sizes(out) == {
            1: (612.0, 792.0),
            2: (595.28, 841.89),
            3: (1275.0, 1650.0),
        }

    def test_empty_or_unparseable_output(self):
        assert pdfprobe.parse_page_sizes("") == {}
        assert pdfprobe.parse_page_sizes("Pages: 2\nPage 1 size: . x 100 pts\n") == {}


class TestImageRow:
    def test_drawn_area_in_square_points(self):
        # 2550 x 3300 at 300 ppi == 612 x 792 pts
        row = ImageRow(1, "image", 2550, 3300, 300.0, 300.0)
        assert row.drawn_area_pts == pytest.approx(612.0 * 792.0)

    @pytest.mark.parametrize("x_ppi,y_ppi", [(0.0, 300.0), (300.0, 0.0), (-1.0, 100.0)])
    def test_unknown_resolution_has_zero_drawn_area(self, x_ppi, y_ppi):
        assert ImageRow(1, "image", 2550, 3300, x_ppi, y_ppi).drawn_area_pts == 0.0


class TestParsePdfimagesList:
    def test_skips_headers_and_smasks(self):
        out = _HEADER + (
            "   1     0 image    2550  3300  rgb   3   8  /DCT false 4  0   300   300   12  1.0\n"
            "   1     1 smask    2550  3300  gray  1   8  /DCT false 5  0   300   300    4  1.0\n"
            "   2     0 stencil  1200  1600  gray  1   1  ccitt no   6  0   200   200    8  1.0\n"
        )
        assert pdfprobe.parse_pdfimages_list(out) == [
            ImageRow(1, "image", 2550, 3300, 300.0, 300.0),
            ImageRow(2, "stencil", 1200, 1600, 200.0, 200.0),
        ]

    def test_handles_old_poppler_twelve_column_rows(self):
        out = _HEADER + (
            "   1     0 image    2550  3300  rgb   3   8  /DCT false 4  0\n"
        )
        assert pdfprobe.parse_pdfimages_list(out) == [
            ImageRow(1, "image", 2550, 3300, 0.0, 0.0),
        ]

    def test_handles_non_numeric_ppi(self):
        out = _HEADER + (
            "   1     0 image    2550  3300  rgb   3   8  /DCT false 4  0   -   -   12  1.0\n"
        )
        assert pdfprobe.parse_pdfimages_list(out) == [
            ImageRow(1, "image", 2550, 3300, 0.0, 0.0),
        ]


def test_image_coverage_by_page_sums_strips_and_ignores_zero_area():
    rows = [
        ImageRow(1, "image", 100, 100, 72.0, 72.0),
        ImageRow(1, "image", 100, 200, 72.0, 72.0),
        ImageRow(2, "image", 500, 500, 0.0, 0.0),
        ImageRow(3, "stencil", 72, 144, 72.0, 72.0),
    ]
    assert pdfprobe.image_coverage_by_page(rows) == {
        1: pytest.approx(100.0 * 100.0 + 100.0 * 200.0),
        3: pytest.approx(72.0 * 144.0),
    }
