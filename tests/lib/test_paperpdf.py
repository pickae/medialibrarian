"""What a paper's PDF says about itself - medialib.lib.paperpdf, with poppler's
answers stood in for."""

from __future__ import annotations

import pytest

from medialib.lib import paperpdf
from medialib.lib.papers import Kind

pytestmark = pytest.mark.pure

TEXT = ("The Slow Turning of Tides\nIlse Voss\nAbstract\nWe study tides at "
        "length, and the university where they are studied, in a paper long "
        "enough to hold a hundred letters on every page it has.\n")


def _layout(*lines):
    """poppler's -bbox-layout of one page: (top, print size, text)."""
    body = "".join(
        '<line xMin="50" yMin="%s" xMax="400" yMax="%s">%s</line>' % (
            top, top + size, "".join(
                '<word xMin="0" yMin="%s" xMax="9" yMax="%s">%s</word>'
                % (top, top + size, word) for word in text.split()))
        for top, size, text in lines)
    return '<doc><page width="600" height="800">%s</page></doc>' % body


def _poppler(text=TEXT, info="Pages: 4\n", images="", layout="", pages=4,
             links=""):
    def run(argv):
        if argv[0] == "pdfimages":
            return "page num type\n" + images
        if argv[0] == "pdftotext":
            if "-bbox-layout" in argv:
                return layout
            return "\f".join([text] * pages)
        if "-meta" in argv:
            return ""
        if "-url" in argv:
            return "Page  Type          URL\n" + links
        if "-f" in argv:
            return "".join("Page %4d size: 600 x 800 pts\n" % number
                           for number in range(1, pages + 1))
        return info
    return run


def _picture(page, share=1.0):
    return ("%d 0 image %d %d gray 1 8 jpeg no 1 0 100 100 9K 9%%\n"
            % (page, 600 / 72 * 100, 800 / 72 * 100 * share))


class TestTheKindOfPages:
    def kind(self, **said):
        return paperpdf.read("x.pdf", _poppler(**said)).kind

    def test_text_without_page_pictures_is_digital(self):
        assert self.kind() == Kind.DIGITAL

    def test_a_figure_does_not_make_a_scan(self):
        assert self.kind(images="".join(_picture(n, 0.4) for n in (2, 3, 4))
                         ) == Kind.DIGITAL

    def test_page_pictures_with_text_are_a_scan_with_ocr(self):
        assert self.kind(images="".join(_picture(n) for n in (2, 3, 4))
                         ) == Kind.SCAN_OCR

    def test_page_pictures_without_text_are_a_bare_scan(self):
        assert self.kind(text="", images="".join(
            _picture(n) for n in (2, 3, 4))) == Kind.SCAN

    def test_a_page_stored_in_strips_is_one_picture(self):
        strips = "".join(_picture(n, 0.25) * 4 for n in (2, 3, 4))
        assert self.kind(images=strips) == Kind.SCAN_OCR

    def test_a_digital_cover_sheet_does_not_hide_a_scan(self):
        # pages 2 to 4 are pictures, and page 1, which is not, is not asked
        assert self.kind(text="", images="".join(
            _picture(n) for n in (2, 3, 4))) == Kind.SCAN

    def test_what_poppler_cannot_read_is_unknown(self):
        assert paperpdf.read("x.pdf", lambda _argv: "").kind == Kind.UNKNOWN


def test_a_font_without_a_character_map_is_no_text():
    garbled = '0RGHUQ 0RUDO# $QVFRPEH "!#$% &\'()*+ ,-./0 ' * 20
    facts = paperpdf.read("x.pdf", _poppler(garbled))
    assert (facts.text, facts.kind) == ("", Kind.DIGITAL)


class TestIdentifiers:
    def test_arxivs_stamp_gives_the_number_the_version_and_the_day(self):
        facts = paperpdf.read("x.pdf", _poppler(
            TEXT + "arXiv:2101.00001v3 [cs.LG] 5 Jul 2021\n"))
        assert facts.arxiv == "2101.00001"
        assert facts.edition == (3, False, "2021-07-05")

    def test_so_does_the_file_name(self):
        facts = paperpdf.read("/in/2101.00001v2.pdf", _poppler())
        assert (facts.arxiv, facts.edition.version) == ("2101.00001", 2)

    def test_a_doi_of_the_reference_list_is_not_a_candidate(self):
        facts = paperpdf.read("x.pdf", _poppler(
            TEXT + "doi 10.1234/own\nReferences\n[1] 10.1234/cited\n",
            pages=1))
        assert facts.dois == ["10.1234/own"]
        assert facts.edition.published


class TestTheTitle:
    def test_the_largest_print_is_it(self):
        facts = paperpdf.read("x.pdf", _poppler(layout=_layout(
            (40, 10, "Journal of Tides"), (80, 20, "The Slow Turning"),
            (104, 20, "of Tides"), (140, 12, "Ilse Voss and others"))))
        assert facts.titles[0] == "The Slow Turning of Tides"

    def test_a_masthead_too_short_for_a_title_is_passed_over(self):
        facts = paperpdf.read("x.pdf", _poppler(layout=_layout(
            (20, 40, "TIDES"), (80, 20, "The Slow Turning of Tides"))))
        assert facts.titles[0] == "The Slow Turning of Tides"

    def test_the_stated_one_counts_where_the_page_has_it(self):
        layout = _layout((80, 20, "Some Other Large Print"))
        said = "Pages: 4\nTitle: %s\n"
        assert paperpdf.read("x.pdf", _poppler(
            info=said % "The slow turning of tides", layout=layout)
        ).titles[0] == "The slow turning of tides"
        assert paperpdf.read("x.pdf", _poppler(
            info=said % "Microsoft Word - draft7.doc", layout=layout)
        ).titles[0] == "Some Other Large Print"

    def test_ocrs_text_starts_with_it(self):
        facts = paperpdf.Facts("x.pdf", text=TEXT)
        paperpdf.understand(facts)
        assert facts.titles[0] == "The Slow Turning of Tides Ilse Voss"


    def test_the_next_largest_print_is_a_guess_too(self):
        facts = paperpdf.read("x.pdf", _poppler(layout=_layout(
            (20, 40, "News and Views Today"),
            (80, 20, "The Slow Turning of Tides"), (140, 12, "Ilse Voss"))))
        assert facts.titles[:2] == ["News and Views Today",
                                    "The Slow Turning of Tides"]


def test_ocr_tells_the_lines_and_how_large_they_are(tmp_path):
    def row(level, line, top, height, text):
        return "\t".join(str(cell) for cell in (
            level, 1, 1, 1, line, 1, 0, top, 9, height, 90, text))

    def run(argv):
        if argv[0] == "pdftoppm":
            (tmp_path / "page-1.png").touch()
            return ""
        return "\n".join(["level", row(1, 0, 0, 1000, ""),
                          row(5, 1, 40, 18, "Tides"), row(5, 1, 40, 18, "12"),
                          row(5, 2, 90, 40, "Slow"), row(5, 2, 92, 38, "Tides"),
                          row(5, 3, 900, 40, "Footer")])

    text, lines = paperpdf.ocr("x.pdf", str(tmp_path), run=run)
    assert text == "Tides 12\nSlow Tides\nFooter"
    assert lines == [(40, 18, "Tides 12"), (90, 38, "Slow Tides")]
    assert not list(tmp_path.iterdir())


class TestWhatItsMetadataNames:
    def read(self, title, author):
        return paperpdf.read("a.pdf", run=_poppler(
            info="Pages: 4\nTitle: %s\nAuthor: %s\n" % (title, author)))

    def test_what_the_page_carries_too_counts(self):
        facts = self.read("The Slow Turning of Tides", "Ilse Voss")
        assert (facts.stated, facts.author) == (
            "The Slow Turning of Tides", "Ilse Voss")

    def test_what_it_does_not_is_left_out(self):
        facts = self.read("A Template for Papers", "admin")
        assert (facts.stated, facts.author) == ("", "")


class TestLinks:
    def test_web_addresses_are_read_once_each(self):
        facts = paperpdf.read("a.pdf", run=_poppler(links=(
            "   1  Annotation    https://example.org/a\n"
            "   2  Annotation    https://example.org/a\n"
            "   2  Annotation    mailto:voss@example.org\n"
            "   3  Annotation    http://[broken\n")))
        assert facts.links == ["https://example.org/a"]

    def test_a_title_is_found_in_an_address(self):
        tides = "https://example.org/The-Slow-Turning-of-Tides-May-2021/a.pdf"
        assert paperpdf.link_to(["The Slow Turning of Tides"], [
            "https://example.org/Waves", tides,
            tides.replace("Tides", "Tides-II-The-Return")]) == tides

    def test_a_short_title_is_in_too_many(self):
        assert not paperpdf.link_to(["On Tides"], [
            "https://example.org/on-tides-and-waves"])

    def test_the_place_linked_to_most_comes_first(self):
        place = "https://example.org/sea/papers/"
        links = ["https://doi.org/10.1/a", "https://doi.org/10.1/b",
                 "https://dx.doi.org/10.1/c", "https://once.example/x/y/z",
                 "https://other.example/x/y/1", "https://other.example/x/y/2",
                 place + "1", place + "2", place + "3"]
        assert paperpdf.cited_places(links) == [
            place + "1", place + "2", place + "3",
            "https://other.example/x/y/1", "https://other.example/x/y/2"]


class TestWhetherItIsAPaper:
    def test_a_paper_reads_like_one(self):
        assert paperpdf.read("x.pdf", _poppler()).paperlike

    def test_a_cv_does_not_however_many_journals_it_names(self):
        assert not paperpdf.read("x.pdf", _poppler(
            "Ilse Voss\nCurriculum Vitae\n" + TEXT)).paperlike

    def test_an_invoice_does_not(self):
        assert not paperpdf.read("x.pdf", _poppler(
            "Invoice 12\nTotal due: 120 EUR\nPlease pay in 30 days\n" * 5)
        ).paperlike
