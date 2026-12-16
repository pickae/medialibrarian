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

    def test_no_better_answer_ends_it(self, tmp_path):
        llm = _Reader(lambda _prompt: "Something else.")
        assert _work(tmp_path, llm)._transcribed(
            _page(_line(_LINE))).strip() == "Something else."
        assert len(llm.asked) == 2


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


@pytest.mark.pure
def test_words_of_a_repair_are_kept():
    assert ailatex._keeps("The mud settles slowly.", r"The \emph{mud} settles slowly.")
    assert not ailatex._keeps("The mud settles slowly in the bay.", "The bay.")
    assert latexsource.plain_words("a") == []
