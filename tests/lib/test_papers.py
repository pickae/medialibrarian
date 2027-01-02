"""The rules for a paper's record - medialib.lib.papers."""

from __future__ import annotations

import pytest

from medialib.lib import papers
from medialib.lib.papers import Creator, Edition, Kind, Paper

pytestmark = pytest.mark.pure

VOSS = Creator("Ilse", "Voss")
TAM = Creator("Rui", "Tam")
ODE = Creator("Bea", "Ødegård")


class TestDates:
    @pytest.mark.parametrize("text,date", [
        ("2016", "2016"), ("2016-07", "2016-07"), ("2016-7-5", "2016-07-05"),
        ("2016/07/05", "2016-07-05"), ("07/2016", "2016-07"),
        ("2016-07-05T10:11:12Z", "2016-07-05"), ("July 2016", "2016-07"),
        ("5 Jul 2016", "2016-07-05"), ("July 5th, 2016", "2016-07-05"),
        ("25/12/2016", "2016-12-25"), ("12/25/2016", "2016-12-25"),
        ("05/05/2016", "2016-05-05"), ("3 août 2016", "2016-08-03"),
        ("März 2016", "2016-03")])
    def test_every_style_becomes_the_one(self, text, date):
        assert papers.iso_date(text) == date

    @pytest.mark.parametrize("text", [
        "", "03/04/2016", "2016-13", "2016-02-30", "in press", "2015-2016",
        "Spring 2016", "2016 (reprint)"])
    def test_what_could_be_two_dates_or_none_is_left_alone(self, text):
        assert papers.iso_date(text) == ""


class TestNames:
    def test_one_two_and_more_authors(self):
        name = papers.file_name
        assert name("On Tides", [VOSS], "2016-07") == (
            "Voss - On Tides (2016).pdf")
        assert name("On Tides", [VOSS, TAM], "2016") == (
            "Voss and Tam - On Tides (2016).pdf")
        assert name("On Tides", [VOSS, TAM, ODE], "2016") == (
            "Voss et al. - On Tides (2016).pdf")

    def test_what_is_not_known_is_left_out(self):
        assert papers.file_name("On Tides", [], "") == "On Tides.pdf"
        assert papers.file_name("", [VOSS], "2016") == ""

    def test_the_subtitle_goes(self):
        assert papers.file_name("TideNet: A Model of Tides", [VOSS], "") == (
            "Voss - TideNet.pdf")
        assert papers.file_name("Do Tides Turn? A Reply", [VOSS], "") == (
            "Voss - Do Tides Turn.pdf")

    def test_what_android_refuses_is_a_space(self):
        assert papers.file_name('Is "A/B" <i>one</i> | two*', [VOSS], "") == (
            "Voss - Is A B one two.pdf")

    def test_latex_marks_go(self):
        assert papers.file_name(r"The $abc$ of $\mathbb{R}$", [VOSS], "") == (
            "Voss - The abc of R.pdf")

    def test_a_long_title_is_cut_between_words(self):
        name = papers.file_name("tide " * 40, [VOSS], "2016")
        title = name[len("Voss - "):-len(" (2016).pdf")]
        assert len(title) <= 80
        assert title.endswith("tide…")

    @pytest.mark.parametrize("pattern,name", [
        ("[{year} - ][{author} - ]{fulltitle}",
         "2016 - Voss - Tides A Model.pdf"),
        ("{title} [{date}] {authors}", "Tides 2016-07 Voss et al.pdf"),
        ("{title}", "Tides.pdf")])
    def test_a_pattern_of_ones_own(self, monkeypatch, pattern, name):
        monkeypatch.setenv("paperFileName", pattern)
        assert not papers.pattern_problem(pattern)
        assert papers.file_name("Tides: A Model", [VOSS, TAM, ODE],
                                "2016-07") == name

    def test_a_title_keeps_its_own_brackets_and_braces(self, monkeypatch):
        monkeypatch.setenv("paperFileName", "{title}[ ({year})]")
        assert papers.file_name("Tides [draft]", [], "") == "Tides [draft].pdf"

    def test_the_title_s_length_is_a_setting(self, monkeypatch):
        monkeypatch.setenv("paperTitleLength", "20")
        assert papers.file_name("tide " * 40, [], "") == "tide tide tide tide….pdf"

    def test_no_name_is_longer_than_a_file_system_takes(self, monkeypatch):
        monkeypatch.setenv("paperTitleLength", "400")
        assert len(papers.file_name("潮汐" * 200, [VOSS], "2016")
                   .encode("utf-8")) <= 255

    @pytest.mark.parametrize("pattern,said", [
        ("{title} {journal}", "{journal}"), ("{title", "other half"),
        ("[{title}", "other half"), ("[a [{title}]]", "inside another"),
        ("{year}/{title}", "'/'"), ("{authors}", "{title}"), ("", "{title}")])
    def test_a_pattern_that_names_no_file(self, pattern, said):
        assert said in papers.pattern_problem(pattern)


class TestIdentifiers:
    @pytest.mark.parametrize("text,doi", [
        ("https://doi.org/10.1234/Tide.5", "10.1234/tide.5"),
        ("doi:10.1234/tide(90)5.", "10.1234/tide(90)5"),
        ("(see 10.1234/tide.5)", "10.1234/tide.5"), ("10.12/x", ""),
        ("", "")])
    def test_a_doi_out_of_its_wrapping(self, text, doi):
        assert papers.normal_doi(text) == doi

    @pytest.mark.parametrize("text,arxiv", [
        ("arXiv:2101.00001v3 [cs.LG]", "2101.00001"),
        ("10.48550/arXiv.2101.00001", "2101.00001"),
        ("math/0101001", "math/0101001"),
        ("math.AG/0101001v2", "math.AG/0101001"), ("12.5", "")])
    def test_an_arxiv_number_without_its_version(self, text, arxiv):
        assert papers.normal_arxiv(text) == arxiv

    @pytest.mark.parametrize("text,pmid", [
        ("PMID: 12345678", "12345678"),
        ("pmid:12345678.", "12345678"),
        ("PMID 9876543", "9876543"),
        ("PubMed ID: 31415926", "31415926"),
        ("https://pubmed.ncbi.nlm.nih.gov/12345678/", "12345678"),
        ("http://www.ncbi.nlm.nih.gov/pubmed/12345678", "12345678"),
        ("12345678", ""),
        ("PMC12345678", ""),
        ("PMID: 0", ""),
        ("", "")])
    def test_a_pubmed_id_when_labeled_or_in_a_url(self, text, pmid):
        assert papers.normal_pmid(text) == pmid


class TestSamePaper:
    def test_a_title_however_it_is_spelled(self):
        assert papers.same_title("Eﬃcient Tides – Revisited",
                                 "Efficient tides - revisited")
        assert papers.same_title("Tides over ℚ", "Tides over Q")
        assert papers.folded("Tides over ℚ") == papers.folded("Tides over Q")
        assert papers.same_title("TideNet Explained: A Model of Tides",
                                 "TideNet explained")

    def test_another_part_is_another_paper(self):
        assert not papers.same_title("A long survey of tidal motion, part 1",
                                     "A long survey of tidal motion, part 2")

    @pytest.mark.parametrize("subtitle", [
        "Further Results", "A Reply", "Part II", "Some Further Remarks",
        "Corrigendum", "An Extension"])
    def test_so_is_a_sequel(self, subtitle):
        assert not papers.same_title("The Slow Turning of Tides",
                                     "The Slow Turning of Tides: " + subtitle)

    def test_authors_in_another_order(self):
        assert papers.same_authors([VOSS, TAM], [TAM, VOSS])
        assert papers.same_authors([ODE], [Creator("B.", "Odegard")])
        assert not papers.same_authors([VOSS], [TAM])


class TestOnPage:
    PAGE = ("Journal of Tides 12\n\nThe Slow Turning of the\nTides in Winter\n"
            "Ilse Voss and Rui Tam\nAbstract\nWe study tides.\n")

    def paper(self, title="The slow turning of the tides in winter", who=VOSS):
        return Paper(title=title, creators=[who])

    def test_its_own_page(self):
        assert papers.on_page(self.paper(), self.PAGE)

    def test_ocr_slips_are_forgiven(self):
        assert papers.on_page(self.paper(), self.PAGE.replace(
            "Turning", "Tuming"))

    def test_lines_in_another_order_are_too(self):
        page = self.PAGE.replace("The Slow Turning of the\nTides in Winter",
                                 "Tides in Winter\nThe Slow Turning of the")
        assert papers.on_page(self.paper(), page)

    def test_the_title_alone_is_not_enough(self):
        assert not papers.on_page(self.paper(who=ODE), self.PAGE)
        assert not papers.on_page(Paper(title=self.paper().title), self.PAGE)

    def test_nor_is_the_author(self):
        assert not papers.on_page(self.paper("The fast turning of wheels"),
                                  self.PAGE)

    def test_a_reprint_is_younger_than_all_the_page_speaks_of(self):
        page = self.PAGE + "Working paper 12, March 1982\n"
        def dated(date):
            return Paper(title="T", date=date)
        assert papers.too_late(dated("2026-10"), page)
        assert not papers.too_late(dated("1983"), page)
        assert not papers.too_late(dated(""), page)
        assert not papers.too_late(dated("2026"), "no year, but 10.1234/1982.5")

    def test_a_guess_with_the_authors_run_in(self):
        guess = "THE SLOW TURNING OF THE TIDES IN WINTER By Ilse Voss"
        assert papers.guessed("The slow turning of the tides in winter", guess)
        assert not papers.guessed("The slow turning of wheels", guess)


class TestTheBetterPdf:
    """A newer revision first, then digital over OCR over a bare scan."""

    V1, V2 = Edition(1, False, "2016-01-01"), Edition(2, False, "2017-05-01")

    @pytest.mark.parametrize("new,old", [
        (Kind.DIGITAL, Kind.SCAN_OCR), (Kind.SCAN_OCR, Kind.SCAN),
        (Kind.DIGITAL, Kind.SCAN), (Kind.SCAN, Kind.UNKNOWN)])
    def test_the_ladder_of_one_revision(self, new, old):
        assert papers.better(Edition(), new, Edition(), old)[0]
        assert not papers.better(Edition(), old, Edition(), new)[0]

    def test_the_same_again_is_no_better(self):
        assert not papers.better(self.V1, Kind.DIGITAL, self.V1,
                                 Kind.DIGITAL)[0]

    def test_a_newer_scan_beats_an_older_digital_file(self):
        assert papers.better(self.V2, Kind.SCAN, self.V1, Kind.DIGITAL)[0]
        assert not papers.better(self.V1, Kind.DIGITAL, self.V2, Kind.SCAN)[0]

    def test_the_published_one_beats_the_preprint_before_it(self):
        out = Edition(0, True, "2016-09")
        assert papers.better(out, Kind.DIGITAL, self.V1, Kind.DIGITAL)[0]
        assert not papers.better(self.V1, Kind.DIGITAL, out, Kind.DIGITAL)[0]

    def test_a_preprint_revised_after_it_came_out_beats_it(self):
        out = Edition(0, True, "2016-09")
        assert papers.better(self.V2, Kind.DIGITAL, out, Kind.DIGITAL)[0]

    def test_a_year_that_holds_the_other_date_decides_nothing(self):
        out = Edition(0, True, "2017")
        assert papers.better(out, Kind.DIGITAL, self.V2, Kind.DIGITAL)[0]

    def test_an_unreadable_file_is_never_the_better_one(self):
        assert not papers.better(self.V2, Kind.UNKNOWN, self.V1, Kind.SCAN)[0]


class TestPrintedDate:
    @pytest.mark.parametrize("text,date", [
        ("Voss\nDecember 30, 2026\nAbstract", "2026-12-30"),
        ("Voss\nDec. 30, 2026\nAbstract", "2026-12-30"),
        ("Anonymous manuscript\n25 August 2026\nAbstract", "2026-08-25"),
        ("30. Dezember 2026", "2026-12-30"),
        ("published July 5th, 2016 by the press", "2016-07-05"),
        ("Manuscrit du 3 août 2026", "2026-08-03"),
        ("dated 2026-02-12 on the preprint server", "2026-02-12"),
        # the first printed day wins, whichever kind of statement it is
        ("list compiled October 31, 2025; paper dated November 20, 2025",
         "2025-10-31"),
        # an impossible day is passed over for the next
        ("February 30, 2026 never happened; June 1, 2026 did", "2026-06-01"),
        # a 5-digit number is not a 4-digit year prefix
        ("May 12, 20260", ""),
        ("12 May 20260", ""),
        # a month with no day is not what this is for
        ("submitted December 2026", ""),
        ("no date prints here", ""),
    ])
    def test_the_first_full_day_it_prints(self, text, date):
        assert papers.printed_date(text) == date

    def test_printed_dates_returns_all_valid_days_in_order(self):
        text = ("Received: October 31, 2025; Invalid: February 30, 2026; "
                "Published: Dec. 30, 2026")
        assert papers.printed_dates(text) == ["2025-10-31", "2026-12-30"]
