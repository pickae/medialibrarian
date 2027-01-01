r"""A scan recreated in LaTeX - medialib.lib.ailatex."""

from __future__ import annotations

import contextlib
import re
import shutil
import subprocess

import pytest

from medialib.lib import (
    ailatex,
    latexbuild,
    latexsource,
    llmclient,
    llmroster,
    pdfocr,
    resolutionlimit,
    runcontext,
)
from medialib.lib.pdftextlayer import Box, Word
from tests import pdfs

_LINE = "the slow turning of the tides over mud and sand"


def _line(text: str, top: int = 500, sure: float = 95.0) -> pdfocr.Found:
    words = text.split()
    return pdfocr.Found(Box(100, top, 900, top + 20), [
        Word(word, Box(100 + 80 * at, top, 170 + 80 * at, top + 20))
        for at, word in enumerate(words)], sure)


def _page(*lines: pdfocr.Found, number: int = 1) -> ailatex._Page:
    return ailatex._Page(number, width=1000, height=1000, lines=list(lines))


@pytest.mark.pure
class TestPassedOver:
    def test_nothing_where_the_words_are_there(self):
        assert ailatex._passed_over(_page(_line(_LINE)), r"The slow \emph{turning} "
                                    "of the tides, over mud and sand.") == []

    def test_a_passage_that_is_missing_is_one(self):
        more = "salt marshes grow where grass holds what water brings"
        page = _page(_line("a first line that is there"), _line(_LINE, 530),
                     _line(more, 560))
        assert ailatex._passed_over(page, "A first line that is there.") == [
            _LINE + " " + more]

    @pytest.mark.parametrize("line", [
        _line(_LINE, 20), _line(_LINE, 960),    # a running head, a foot
        _line(_LINE, sure=40),                  # a guess
        _line("two words")])
    def test_what_is_not_held_against_it(self, line):
        assert ailatex._passed_over(_page(line), "Other text.") == []

    def test_nor_a_figure_s_labels(self):
        assert ailatex._passed_over(
            _page(_line(_LINE)), r"\scan{50,400,950,600}{plot}") == []


@pytest.mark.pure
def test_a_head_is_what_three_pages_have_at_their_top():
    pages = [_page(_line("slow tides", 20), _line("page text here", 20 + at),
                   number=at) for at in (1, 2)]
    assert ailatex._running_heads(pages) == []
    pages += [_page(_line("slow tides", 20), number=3)]
    assert ("slow", "tides") in ailatex._running_heads(pages)


class _Reader(llmclient.Llm):
    """A vision model that answers what ``said`` makes of the prompt."""

    def __init__(self, said):
        super().__init__(api="openai", url="http://127.0.0.1:1/v1", model="m")
        object.__setattr__(self, "said", said)
        object.__setattr__(self, "asked", [])

    def ask(self, system, prompt, tally=None, images=(), **kwargs):
        self.asked.append(prompt)
        answer = self.said(prompt)
        if isinstance(answer, Exception):
            raise answer
        return answer

    def serving(self, *_args, **_kwargs):
        return contextlib.nullcontext(self)

    def sees_images(self):
        return True


def _work(tmp_path, llm) -> ailatex._Work:
    work = object.__new__(ailatex._Work)
    work.llm, work.tally, work.name = llm, None, "in.pdf"
    work.tex = latexbuild.Engine("lualatex", "newcm")
    work.scratch = str(tmp_path)
    return work


@pytest.mark.pure
class TestTranscribed:
    def test_a_page_is_asked_for_again_with_what_it_lacks(self, tmp_path):
        answers = iter(["Something else.", "Here: " + _LINE])
        llm = _Reader(lambda _prompt: next(answers))
        page = _page(_line(_LINE))
        assert _LINE in _work(tmp_path, llm)._transcribed(page)
        assert "- " + _LINE in llm.asked[1]

    def test_the_user_s_instructions_are_in_both_requests(self, tmp_path):
        llm = _Reader(lambda _prompt: "Something else.")
        page = _page(_line(_LINE))
        _work(tmp_path, llm)._transcribed(page)
        assert llm.asked[0] == ailatex._PROMPT
        runcontext.settle(runcontext.INSTRUCTIONS_VARIABLE, r"100% \vec{x}")
        _work(tmp_path, llm)._transcribed(page)
        for prompt in llm.asked[2:]:
            assert prompt.startswith(ailatex._PROMPT) and r"100% \vec{x}" in prompt
        assert "- " + _LINE in llm.asked[3]

    def test_no_better_answer_ends_it(self, tmp_path):
        llm = _Reader(lambda _prompt: "Something else.")
        assert _work(tmp_path, llm)._transcribed(
            _page(_line(_LINE))).strip() == "Something else."
        assert len(llm.asked) == 2


@pytest.mark.pure
class TestTheLevelsOfHeadings:
    """Each page was read alone, so one may call a chapter a section."""

    _BOOK = "\\chapter{Mud}\nOne.\n\\section{Sand}\nTwo.\n\\chapter{Silt}\nThree.\n"

    def _levelled(self, tmp_path, text, said="", contents=()):
        llm = _Reader(lambda _prompt: said)
        work = _work(tmp_path, llm)
        work.pages = [
            _page(*(_line(line, 100 + 40 * at) for at, line in enumerate(contents)),
                  number=1),
            *(_page(_line(title, 200), _line(str(number), 960), number=number)
              for number, title in ((2, "Mud"), (3, "Sand"), (4, "Silt")))]
        return work._levelled(text), llm.asked

    def test_the_model_sees_them_together(self, tmp_path):
        text, asked = self._levelled(tmp_path, self._BOOK, "2|1")
        assert text == self._BOOK.replace("section", "chapter")
        assert "2|0|2?|Sand" in asked[0]

    def test_the_printed_contents_say_without_a_model(self, tmp_path):
        text, asked = self._levelled(
            tmp_path, self._BOOK, contents=["Contents", "Mud 2", "Sand 3", "Silt 4"])
        assert text == self._BOOK.replace("section", "chapter") and asked == []

    @pytest.mark.parametrize("text", [
        "\\section{Mud}\nOne.\n\\section{Sand}\nTwo.\n",
        "\\chapter{1 Mud}\nOne.\n\\section{1.1 Sand}\nTwo.\n"])
    def test_an_article_and_a_numbered_book_need_no_look(self, tmp_path, text):
        assert self._levelled(tmp_path, text) == (text, [])

    def test_no_answer_leaves_them(self, tmp_path):
        assert self._levelled(tmp_path, self._BOOK,
                              llmclient.LlmError("gone"))[0] == self._BOOK


@pytest.mark.fs
class TestPutRight:
    """What LaTeX stops at; here at every ``\\mudd``."""

    @pytest.fixture(autouse=True)
    def tex(self, monkeypatch):
        def typeset(_found, _preamble, body, *_args):
            for at, line in enumerate(body.splitlines(), 1):
                if r"\mudd" in line:
                    return latexbuild.Fault("Missing $ inserted.", at, line)
            return None
        monkeypatch.setattr(latexbuild, "typeset", typeset)

    def _page(self):
        page = _page()
        page.source = "One.\n\nThe \\mudd settles.\n\nThree."
        return page

    def test_by_the_model_and_only_the_paragraph(self, tmp_path):
        llm, page = _Reader(lambda _prompt: "The mud settles."), self._page()
        _work(tmp_path, llm)._put_right(page)
        assert page.source == "One.\n\nThe mud settles.\n\nThree."
        assert page.unset == 0 and "Three." not in llm.asked[0]

    def test_else_it_stands_as_source(self, tmp_path):
        llm, page = _Reader(lambda prompt: prompt.split("\n\n")[-1]), self._page()
        _work(tmp_path, llm)._put_right(page)
        assert page.unset == 1 and "textbackslash" in page.source
        assert page.source.startswith("One.") and page.source.endswith("Three.")

    def test_an_answer_that_drops_the_text_is_not_taken(self, tmp_path):
        llm, page = _Reader(lambda _prompt: "x"), self._page()
        _work(tmp_path, llm)._put_right(page)
        assert page.unset == 1 and "settles" in page.source


@pytest.mark.fs
class TestRecreate:
    def test_no_tex_no_project(self, tmp_path, monkeypatch):
        monkeypatch.setattr(latexbuild, "engine", lambda *_a: (None, "none"))
        said = []
        assert ailatex.recreate("in.pdf", str(tmp_path / "out"),
                                log=said.append) is None
        assert "none" in said[0] and not (tmp_path / "out").exists()


_TOOLS = ailatex.missing_tools() or not (
    shutil.which("lualatex") or shutil.which("pdflatex"))


@pytest.mark.media
@pytest.mark.skipif(bool(_TOOLS), reason="needs TeX, tesseract and poppler")
class TestWhole:
    """With the real tools and a model that answers from a list."""

    _SAID = {
        1: "\\title{On Tides}\n\n\\section{1 Mud}\n\nThe mud settles slowly "
           "where the water stands still for long, as in Figure 1.\n\n"
           "\\begin{figure}\\scan{100,500,600,800}{plot}\\caption{A square}"
           "\\label{fig:1}\\end{figure}",
        2: "\\section{2 Sand}\n\nThe sand stays where the water runs, $v > 1$."}

    @pytest.fixture
    def scan(self, tmp_path):
        pdfs.printed(
            str(tmp_path / "printed.pdf"),
            b"BT /F 12 Tf 72 700 Td (The mud settles slowly where the water "
            b"stands still for long, as in Figure 1.) Tj ET "
            b"4 w 150 250 200 100 re S",
            b"BT /F 12 Tf 72 700 Td (The sand stays where the water runs.) Tj ET")
        return str(tmp_path / "printed.pdf")

    def _reader(self, monkeypatch, said):
        llm = _Reader(said)
        monkeypatch.setattr(llmroster, "optional", lambda *_a: ([llm], ""))
        return llm

    def test_a_project_that_typesets(self, tmp_path, monkeypatch, scan):
        # One request at a time, so that the answers are in the pages' order.
        monkeypatch.setattr(llmclient, "at_once",
                            lambda items, work, _jobs: list(map(work, items)))
        pages = iter((1, 2))
        self._reader(monkeypatch, lambda _prompt: self._SAID[next(pages)])
        folder = tmp_path / "out"
        outcome = ailatex.recreate(scan, str(folder), languages="eng")
        assert outcome == ailatex.Outcome(2, [], 0, 0, 0, True)
        main = (folder / "main.tex").read_text(encoding="utf-8")
        assert r"\title{On Tides}" in main and r"\section{Sand}" in main
        assert r"Figure~\ref{fig:1}" in main and "figures/fig-1" in main
        assert (folder / "figures" / "fig-1.png").is_file()
        assert "$pdf_mode" in (folder / ".latexmkrc").read_text(encoding="utf-8")
        said = subprocess.run(["pdftotext", str(folder / "main.pdf"), "-"],
                              capture_output=True, text=True, check=True).stdout
        assert re.search(r"2\s+Sand", said) and "Figure 1" in said
        assert sorted(path.name for path in folder.iterdir()) == [
            ".latexmkrc", "figures", "main.pdf", "main.tex", "preamble.tex"]

    def test_a_limit_makes_the_figures_smaller(self, tmp_path, monkeypatch, scan):
        monkeypatch.setattr(llmclient, "at_once",
                            lambda items, work, _jobs: list(map(work, items)))
        wide = []
        # A letter page is 3300 pixels high at the 300 dpi figures are cut at.
        for at, limit in enumerate((
                resolutionlimit.NONE, resolutionlimit.Limit(1650),
                resolutionlimit.Limit(dpi=150))):
            pages = iter((1, 2))
            self._reader(monkeypatch, lambda _prompt, pages=pages: self._SAID[
                next(pages)])
            folder = tmp_path / ("out%d" % at)
            assert ailatex.recreate(scan, str(folder), languages="eng",
                                    limit=limit)
            png = (folder / "figures" / "fig-1.png").read_bytes()
            wide.append(int.from_bytes(png[16:20], "big"))
        assert wide[1] == wide[2]
        assert abs(wide[2] * 2 - wide[0]) <= 2

    def test_a_page_the_model_fails_on_has_tesseract_s_text(
            self, tmp_path, monkeypatch, scan):
        monkeypatch.setattr(llmclient, "at_once",
                            lambda items, work, _jobs: list(map(work, items)))
        answers = iter([self._SAID[1], llmclient.LlmError("no answer")])
        self._reader(monkeypatch, lambda _prompt: next(answers))
        outcome = ailatex.recreate(scan, str(tmp_path / "out"), languages="eng",
                                   log=lambda _line: None)
        assert outcome is not None and outcome.unread == [2] and outcome.built
        assert "sand stays" in (tmp_path / "out" / "main.tex").read_text(
            encoding="utf-8")

    def test_a_model_that_reads_nothing_leaves_no_folder(
            self, tmp_path, monkeypatch, scan):
        self._reader(monkeypatch, lambda _prompt: llmclient.LlmError("away"))
        assert ailatex.recreate(scan, str(tmp_path / "out"), languages="eng",
                                log=lambda _line: None) is None
        assert not (tmp_path / "out").exists()


def _figure(page: ailatex._Page, box=(100, 300, 600, 700), caption=""
            ) -> ailatex._Figure:
    return ailatex._Figure(page, "fig-1", box, "drawing", caption)


def _drawn(*ink: tuple[int, int, int, int]) -> pdfocr.Greys:
    """A page of 200 by 200 with these rectangles of ink."""
    pixels = bytearray(b"\xff" * 200 * 200)
    for left, top, right, bottom in ink:
        for y in range(top, bottom):
            pixels[y * 200 + left:y * 200 + right] = bytes(right - left)
    return pdfocr.Greys(200, 200, bytes(pixels))


@pytest.mark.pure
class TestTextAroundAFigure:
    def _boxes(self, *lines, source="", heads=(), **figure):
        page = _page(*lines)
        page.source = source or _LINE
        return ailatex._text_boxes(page, _figure(page, **figure), heads)

    def test_a_line_beside_it_is_the_page_s(self):
        assert self._boxes(_line(_LINE, 500)) == [(100, 500, 890, 520)]

    def test_of_a_line_joined_with_a_label_only_the_text(self):
        line = _line("Q " + _LINE, 500)
        line.words[0] = Word("Q", Box(10, 500, 30, 520))
        (left, *_rest), = self._boxes(line)
        assert left == 180

    def test_a_label_that_reads_like_the_text_stays_within(self):
        source = "Slow tides\n\nMore."
        assert self._boxes(_line("slow tides", 500), source=source,
                           box=(0, 300, 1000, 700)) == []
        assert len(self._boxes(_line("slow tides", 310), source=source,
                               box=(0, 300, 1000, 700))) == 1

    def test_its_own_caption_and_a_running_head_are_none_of_it(self):
        assert len(self._boxes(_line("ex. 4.", 690), caption="ex. 4.")) == 1
        assert len(self._boxes(_line("plane motion", 20),
                               heads=[("plane", "motion")])) == 1

    def test_a_formula_between_lines_goes_with_them(self):
        formula = _line("v = 2 r w", 530)
        formula = formula._replace(box=Box(100, 530, 700, 550))
        assert len(self._boxes(_line(_LINE, 500), formula,
                               box=(0, 520, 1000, 900))) == 3


    def test_a_caption_ends_where_a_label_beside_it_begins(self):
        line = _line("Fig. 3. 1 2 3", 690)
        words = [Word(word.text, word.box._replace(
            left=word.box.left + 300, right=word.box.right + 300))
            if at > 1 else word for at, word in enumerate(line.words)]
        line = line._replace(words=words, box=line.box._replace(
            right=words[-1].box.right))
        (_left, _top, right, _bottom), = self._boxes(line)
        assert right == line.words[1].box.right

    def test_the_last_words_of_a_paragraph_under_it(self):
        source = _LINE + " tomorrow evening."
        assert len(self._boxes(_line(_LINE, 500), _line("evening.", 525),
                               source=source, box=(0, 300, 1000, 900))) == 3

    def test_a_formula_stands_after_the_words_before_it(self):
        page = _page(_line(_LINE, 200))
        page.source = _LINE + "\n\\begin{equation*}\na = b\n\\end{equation*}\nMore."
        picture = _drawn((60, 48, 90, 52))
        boxes = ailatex._text_boxes(page, _figure(page), (), picture)
        assert any(top <= 245 and bottom >= 255 for _l, top, _r, bottom in boxes)

    def test_text_within_the_figure_s_own_frame_is_the_figure_s(self):
        page = _page(_line(_LINE, 500))
        page.source = _LINE
        frame = [(10, 60, 190, 62), (10, 138, 190, 140),
                 (10, 60, 12, 140), (188, 60, 190, 140)]
        figure = _figure(page, box=(50, 300, 950, 700))
        assert not ailatex._text_boxes(page, figure, (), _drawn(*frame))
        assert ailatex._text_boxes(page, figure, (), _drawn(*frame[:3]))

    def test_a_stroke_that_runs_on_is_no_text(self):
        page = _page(_line(_LINE, 500))
        page.source = _LINE
        picture = _drawn((100, 60, 102, 140))
        boxes = ailatex._text_boxes(page, _figure(page), (), picture)
        assert boxes and all(right <= 500 or left >= 510
                             for left, _t, right, _b in boxes)


@pytest.mark.pure
class TestFitted:
    _SQUARE = (40, 80, 100, 140)

    def test_text_beside_it_is_left_out(self):
        picture = _drawn(self._SQUARE, (110, 100, 180, 106))
        left, top, right, bottom = ailatex._fitted(
            picture, (150, 350, 900, 750), [(550, 495, 900, 535)])
        assert right < 550 and left == 180 and (top, bottom) == (380, 720)

    def test_what_is_over_a_whole_line_of_text_is_cut_off(self):
        # A word tesseract missed, and the line it stands in.
        picture = _drawn(self._SQUARE, (30, 50, 40, 54), (50, 50, 150, 54))
        box = ailatex._fitted(picture, (100, 200, 800, 750), [(250, 250, 750, 270)])
        assert box[1] == 380

    def test_a_column_of_text_goes_though_some_of_it_was_not_read(self):
        picture = _drawn(self._SQUARE, *(
            (120, at, 180, at + 4) for at in range(80, 140, 10)))
        text = [(600, at * 5, 900, at * 5 + 20) for at in range(80, 120, 10)]
        box = ailatex._fitted(picture, (150, 350, 950, 750), text)
        assert box[2] < 600

    def test_the_figure_beside_it_is_not_let_in(self):
        picture = _drawn(self._SQUARE, (120, 80, 180, 140))
        box = ailatex._fitted(picture, (150, 350, 800, 750), [],
                              [(600, 400, 900, 700)])
        assert 490 < box[2] < 600

    def test_a_line_read_outside_it_stays_outside(self):
        picture = _drawn(self._SQUARE, (40, 140, 100, 146))
        assert ailatex._fitted(picture, (180, 380, 520, 700), [], [],
                               [(200, 702, 500, 730)])[3] <= 725

    def test_no_cut_runs_through_the_figure(self):
        picture = _drawn(self._SQUARE, (60, 50, 62, 80), (70, 50, 150, 54))
        box = ailatex._fitted(picture, (200, 250, 750, 750), [(350, 250, 750, 270)])
        assert box[1] <= 250


@pytest.mark.pure
@pytest.mark.parametrize("told,size", [("", 10), ("12", 12), ("40", 10), ("x", 10)])
def test_the_font_s_size(told, size):
    assert ailatex._font_size({"latexFontSize": told}) == size


@pytest.mark.pure
@pytest.mark.parametrize("told,paper", [
    ("", "a4"), ("Letter", "letter"), ("scan", "a5"), ("x", "a4")])
def test_the_paper(told, paper):
    assert ailatex._sheet({"latexPaper": told}, "a5") == paper


@pytest.mark.pure
@pytest.mark.parametrize("scale,width", [(1.0, "1.00"), (0.7, "0.70"), (1.4, "1.00")])
def test_a_figure_does_not_grow_with_the_paper(scale, width):
    figure = _figure(_page())
    assert r"width=%s\linewidth" % width in ailatex._shown(
        figure, (100, 0, 900, 500), False, scale)


@pytest.mark.pure
def test_words_of_a_repair_are_kept():
    assert ailatex._keeps("The mud settles slowly.", r"The \emph{mud} settles slowly.")
    assert not ailatex._keeps("The mud settles slowly in the bay.", "The bay.")
    assert latexsource.plain_words("a") == []


@pytest.mark.pure
def test_plan_parsing_extracts_json():
    raw = ('```json\n{"domain": "chemistry", '
           '"packages": ["mhchem", "minted", "physics", "siunitx"], '
           '"guidance": "Use \\\\ce{} for formulas and \\\\qty{} for units."}\n```')
    domain, pkgs, guidance = ailatex._parse_plan(raw)
    assert domain == "chemistry"
    assert pkgs == ["mhchem", "minted", "physics", "siunitx"]
    assert "\\ce{}" in guidance


@pytest.mark.fs
def test_plan_document_filters_unsafe_missing_and_web_only(monkeypatch, tmp_path):
    work = object.__new__(ailatex._Work)
    work.tex = latexbuild.Engine("lualatex", "newcm", "/usr/bin/lualatex")
    work.title = "Chemistry Lab"
    work.name = "chem"
    work.book = False
    work.drawings = False
    work.language = "en"
    work.font_size = 10
    work.paper = "a4"
    work.wide_px = 1000
    work.work_dir = str(tmp_path)

    monkeypatch.setattr(latexbuild, "installed_packages",
                        lambda _tex, pkgs: set(pkgs) - {"braket"})
    monkeypatch.setattr(latexbuild, "has_package",
                        lambda _tex, pkg: pkg != "braket")
    monkeypatch.setattr(latexbuild, "_try", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        work, "_ask",
        lambda *_a, **_kw: '{"domain": "chemistry", '
        '"packages": ["mhchem", "chemfig", "minted", "braket", "siunitx"], '
        '"guidance": "Use \\\\ce{} for chemical formulas."}')

    sample = [ailatex._Page(1, "", "", 1000, 1400, [])]
    plan = work._plan_document(sample, ("html", "epub"))
    # minted is unsafe, chemfig is print-only in web-only mode, braket is missing.
    assert plan.domain == "chemistry"
    assert plan.packages == ("mhchem", "siunitx")
    assert plan.web_formats is True

