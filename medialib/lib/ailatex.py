r"""A scanned document recreated as a LaTeX project by a vision model.

:func:`recreate` makes a folder that typesets to the document again:
``main.tex``, a book's chapters in files of their own, its figures, and the
PDF. The text can be edited, the formulas are formulas, and the numbers of
headings, figures and equations are those that are printed.

A model does what only a model can, page by page, and everything that can be
worked out or checked without one is:

1. Each page is drawn upright and tesseract finds its lines.
2. The model transcribes the page into LaTeX, one page to a request, as many
   requests at once as it takes (:meth:`medialib.lib.llmclient.Llm.lanes`).
3. What tesseract read and the transcription lacks is a passage the model
   passed over (:func:`_passed_over`): the page is asked for again, with those
   passages named.
4. Each page is typeset alone. What LaTeX stops at is put right by the model,
   a paragraph at a time, and what it cannot put right stands in the document
   as source, so that nothing is lost unseen.
5. The figures are cut out of the scan where the model saw them, the edges
   moved to where the ink ends (:func:`_fitted`). With ``tikz``, each drawing
   is also redrawn, compared with the scan and done again where it differs;
   one that does not come out stays a picture.
6. :mod:`medialib.lib.latexsource` makes one document of the pages, and
   :mod:`medialib.lib.latexbuild` typesets it.
"""

from __future__ import annotations

import itertools
import os
import re
import shutil
import subprocess
import tempfile
import threading
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import NamedTuple

from medialib.lib import (
    aitikz,
    booklanguage,
    imagemagick,
    latexbuild,
    latexsource,
    llmclient,
    llmroster,
    modelmeter,
    ocrengines,
    pdfocr,
    pdfprobe,
    runcontext,
    runlog,
    toolcapture,
    tooldeps,
)
from medialib.lib import languages as languages_

__all__ = ["Outcome", "missing_tools", "recreate"]

# The long side of the page's picture the model is shown, in pixels, and the
# most it may write of one page, in tokens.
_SIDE = 1600
_PAGE_TOKENS = 6000
# How often a page is asked for again because of passages passed over, and
# how often a paragraph LaTeX stops at is put right by the model.
_REREADS = 2
_REPAIRS = 2
# How many faulty paragraphs of a page are gone into.
_FAULTS = 12
_QUEUE_WAITS = 6

# A line tesseract read counts as passed over where it was this sure of it, in
# percent, and the transcription holds fewer than this share of its pairs of
# words; a passage is this many words at least.
_SURE = 70.0
_HELD = 0.34
_PASSAGE_WORDS = 7
# Where running heads and page numbers stand, as shares of the page's height.
_HEAD = 0.09
_FOOT = 0.93

# The resolution figures are measured at and cut out at.
_MEASURE_DPI = 100
_CUT_DPI = 300
# How far a figure's edge may be moved out to where its ink ends, as a share
# of the page, and the paper left around it, in pixels at _MEASURE_DPI.
_REACH = 0.05
_PAPER = 4

# The programs run here are one core each, whatever document they are for. The
# threads are more, so that the model is never left waiting for one of them.
_CORES = threading.BoundedSemaphore(runlog.jobs_per_core())

_PAGE_SIZES = {"a4": (210, 297), "letter": (216, 279), "a5": (148, 210),
               "b5": (176, 250)}

_PROMPT = r"""This image is one page of a scanned document. Transcribe it into LaTeX,
completely and in reading order, as source that will be typeset again.

Text
- Write what is printed, word for word, in its own language. Do not summarize,
  translate, correct or leave out anything. Join words hyphenated at the end of a
  line. Read columns one after the other, each from its top to its bottom; write a
  single column.
- Leave out running heads, page numbers, and stamps in the margins.
- Keep bold (\textbf), italic (\emph) and lists (itemize, enumerate, description).
  Footnotes go where their mark is, without the mark: \footnote{...}.
- Escape & % # _ $ in text.
Headings
- \chapter, \section, \subsection, \subsubsection or \paragraph, with the printed
  number kept in front of the title: \section{2.1 Results}. "Chapter 4" with its title
  under it is one heading: \chapter{Chapter 4 The title}. Only for real headings.
- The document's own title, authors and date: \title{...} \author{...} \date{...}. An
  abstract: \begin{abstract}...\end{abstract}.
- A printed table of contents: only the line %%CONTENTS in its place.
Mathematics
- $...$ in text; displayed formulas in equation*, or align* or gather* over several
  lines. A printed number goes in as \tag{12}. Use amsmath, amssymb, mathtools and no
  commands of your own. Copy every symbol, index and accent as printed.
- Theorems, definitions, examples and the like: \begin{statement}{Theorem 3.2} ...
  \end{statement}; proofs: \begin{proof} ... \end{proof}.
Tables
- tabular with booktabs rules (\toprule, \midrule, \bottomrule), in
  \begin{table}[htbp] \centering \caption{...} ... \end{table}. Captions without their
  printed number: \caption{...}\label{tab:3} for Table 3.
Figures
- For each drawing, plot, diagram or photo: \begin{figure}[htbp] \centering
  \scan{x0,y0,x1,y1}{kind} \caption{...}\label{fig:7} \end{figure}, for Figure 7. The
  box holds the whole figure with its labels but not its caption, in thousandths of
  the page's width and height from the top left corner. kind is drawing, plot or
  photo. Do not draw it and do not transcribe its labels.
References
- A numbered citation in the text, [12]: \cite{12}. One by name and year stays text as
  printed.
- Only where the page prints the bibliography itself: its entries as \bibitem{12}
  text, in \begin{thebibliography}{99} ... \end{thebibliography}. Never make up an
  entry.

Output LaTeX only: no preamble, no \begin{document}, no comments, no code fences. For
a page with nothing printed on it output only %%EMPTY."""

_PASSED_OVER = """

A first transcription of this page passed over the passages below, which are given as
a poor OCR read them. They are printed on the page. Transcribe the whole page again,
with these passages in their places:
"""

_REPAIR = r"""This LaTeX, transcribed from the page in the image, does not typeset.
LuaLaTeX with amsmath, mathtools, unicode-math, booktabs and enumitem says: {fault}

Output the same source put right, and nothing else. Change only what is wrong with the
LaTeX and keep all of its text; define no commands. Where a command does not exist,
look at the image for what is printed there.

"""


class Outcome(NamedTuple):
    """What became of a document: the pages it has, those only tesseract
    read, the places left as source, the drawings redrawn of all there are,
    and whether it typesets."""

    pages: int
    unread: list[int]
    unset: int
    redrawn: int
    drawings: int
    built: bool


@dataclass
class _Page:
    """A page under way: its picture for the model, what tesseract found on
    it, and its source so far."""

    number: int
    picture: str = ""
    turned: int = 0
    width: int = 0
    height: int = 0
    lines: list[pdfocr.Found] = field(default_factory=list)
    source: str = ""
    unread: bool = False
    unset: int = 0


class _Figure(NamedTuple):
    """A picture to cut out: its page, its name in the project, its box in
    thousandths of the page, its kind, and its caption."""

    page: _Page
    name: str
    box: tuple[float, float, float, float]
    kind: str
    caption: str


def missing_tools() -> list[str]:
    """What has to be installed before :func:`recreate` can work, besides
    a TeX (:func:`medialib.lib.latexbuild.engine`)."""
    needed = ["pdfinfo", "pdftoppm", "tesseract", imagemagick.CONVERT_SPEC]
    return [tool for tool in needed if not tooldeps.tool_present(tool)]


def recreate(src: str, folder: str, *, tikz: bool = False, languages: str = "",
             title: str = "", log: Callable[[str], None] = runlog.log,
             tally: modelmeter.Tally | None = None, environ=None
             ) -> Outcome | None:
    """Recreate the PDF ``src`` as a LaTeX project in ``folder``, which is
    made; None - and no folder - where no model could read it. ``languages``
    are tesseract's names for the languages the text may be in; ``title`` the
    document's, where the pages name none."""
    environ = os.environ if environ is None else environ
    name = os.path.basename(src)
    tex, why = latexbuild.engine(tikz, environ)
    if tex is None:
        log("  %s cannot be typeset: %s" % (name, why))
        return None
    models, why = llmroster.optional(llmroster.DOCUMENT_LATEX, environ)
    for llm in models:
        try:
            with llm.serving(runlog.detail, announce=False) as served:
                if not served.sees_images():
                    why = "%s sees no pictures" % served.model
                    continue
                with tempfile.TemporaryDirectory(
                        dir=os.path.dirname(folder) or ".") as scratch:
                    work = _Work(src, folder, scratch, served, tex, log,
                                 languages or pdfocr.languages_told(environ),
                                 title, tally)
                    return work.done(tikz, environ)
        except llmclient.RunInterruptedError:
            raise
        except (llmclient.LlmError, pdfocr.GaveUpError) as error:
            why = str(error)
            runlog.detail("  %s: %s" % (llm.name, error))
    log("  %s could not be transcribed: %s" % (name, why))
    return None


class _Work:
    """One document on its way to a project."""

    def __init__(self, src: str, folder: str, scratch: str, llm: llmclient.Llm,
                 tex: latexbuild.Engine, log: Callable[[str], None], languages: str, title: str,
                 tally: modelmeter.Tally | None) -> None:
        self.src = src
        self.folder = folder
        self.scratch = scratch
        self.llm = llm
        self.tex = tex
        self.log = log
        self.languages = languages
        self.title = title
        self.tally = tally
        self.name = os.path.basename(src)
        told = _told(["pdfinfo", "-f", "1", "-l", "99999", "--", src])
        self.sizes = pdfprobe.parse_page_sizes(told)
        self.pages = [_Page(number) for number in sorted(self.sizes)]
        if not self.pages:
            raise pdfocr.GaveUpError("it has no pages")
        self.lost: list[str] = []

    @property
    def workers(self) -> int:
        return self.llm.lanes() + runlog.jobs_per_core()

    def done(self, tikz: bool, environ) -> Outcome:
        llmclient.at_once(self.pages, self._read, self.workers)
        unread = [page.number for page in self.pages if page.unread]
        if len(unread) == len(self.pages):
            raise llmclient.LlmError(
                self.lost[0] if self.lost else "no page was transcribed")
        heads = _running_heads(self.pages)
        for page in self.pages:
            page.source = latexsource.without_heads(page.source, heads)
        os.makedirs(os.path.join(self.folder, "figures"), exist_ok=True)
        figures = self._figures()
        boxes = llmclient.at_once(figures, self._cut_out, self.workers)
        drawings = [figure for figure, box in zip(figures, boxes, strict=True)
                    if box and figure.kind != "photo"] if tikz else []
        redrawn: set[str] = set()
        if drawings:
            redrawn = self._redrawn(drawings, environ)
        shown = {figure.name: _shown(figure, box, figure.name in redrawn)
                 for figure, box in zip(figures, boxes, strict=True) if box}
        built = self._assemble(shown, bool(redrawn))
        return Outcome(len(self.pages), unread,
                       sum(page.unset for page in self.pages),
                       len(redrawn), len(drawings), built)

    # --- a page

    def _read(self, page: _Page) -> None:
        """Have the page transcribed, checked and put right."""
        if runcontext.interrupted():
            raise llmclient.RunInterruptedError("the run was interrupted")
        self._find(page)
        try:
            page.source = self._transcribed(page)
        except llmclient.RunInterruptedError:
            raise
        except llmclient.LlmError as error:
            self.lost.append(str(error))
            self.log("  page %d of %s could not be transcribed, so it has "
                     "tesseract's text: %s" % (page.number, self.name, error))
            page.unread = True
            page.source = _as_paragraphs(page.lines)
        self._put_right(page)
        runlog.detail("  %s: page %d transcribed" % (self.name, page.number))

    def _find(self, page: _Page) -> None:
        """Draw the page, for tesseract and for the model."""
        stem = os.path.join(self.scratch, "page%d" % page.number)
        with _CORES:
            path, page.turned = pdfocr.draw_upright(self.src, page.number, stem)
            try:
                page.width, page.height, page.lines, _shown_ = pdfocr.lines_on(
                    path, self.languages)
            except ValueError:
                runlog.detail("  tesseract failed on page %d of %s"
                              % (page.number, self.name))
            finally:
                os.remove(path)
            page.picture = self._drawn(page, stem + "-shown",
                                       ["-scale-to", str(_SIDE)])

    def _drawn(self, page: _Page, stem: str, size: Sequence[str]) -> str:
        """The page in greys and upright, as a PNG."""
        _told(["pdftoppm", *size, "-cropbox", "-gray", "-f", str(page.number),
               "-singlefile", "--", self.src, stem])
        path = stem + ".pgm"
        if not os.path.isfile(path):
            raise pdfocr.GaveUpError("page %d could not be drawn" % page.number)
        picture = pdfocr.read_picture(path)
        if page.turned:
            picture = pdfocr.turned_picture(picture, page.turned)
        os.remove(path)
        pdfocr.write_png(stem + ".png", picture)
        return stem + ".png"

    def _ask(self, prompt: str, images: Sequence[str],
             llm: llmclient.Llm | None = None, tokens: int = _PAGE_TOKENS) -> str:
        llm = llm or self.llm
        return llm.ask("", prompt, self.tally, images=images,
                       options=ocrengines.vision_options(llm),
                       max_tokens=tokens, queue_waits=_QUEUE_WAITS)

    def _transcribed(self, page: _Page) -> str:
        """The page in LaTeX, with nothing passed over as far as tesseract
        can tell."""
        best = latexsource.cleaned(self._ask(_PROMPT, [page.picture]))
        missing = _passed_over(page, best)
        for _turn in range(_REREADS):
            if not missing:
                break
            runlog.detail("  %s: page %d is asked for again, %d passage(s) "
                          "were passed over" % (self.name, page.number,
                                                len(missing)))
            try:
                again = latexsource.cleaned(self._ask(
                    _PROMPT + _PASSED_OVER + "\n".join(
                        "- " + passage for passage in missing), [page.picture]))
            except llmclient.RunInterruptedError:
                raise
            except llmclient.LlmError:
                break
            left = _passed_over(page, again)
            if _words_in(left) >= _words_in(missing):
                break
            best, missing = again, left
        return best

    def _put_right(self, page: _Page) -> None:
        """Have every paragraph of the page typeset, or stand as source."""
        head = latexsource.preamble(book=r"\chapter" in page.source,
                                    fonts=self.tex.fonts)
        # What was put right of a paragraph so far: how often in all, the last
        # fault, and how often that one.
        tried: dict[str, tuple[int, str, int]] = {}
        parts = latexsource.blocks(page.source)
        for _turn in range(_FAULTS * _REPAIRS):
            fault = self._fault(head, "\n\n".join(parts))
            if fault is None:
                break
            at = _at_line(parts, fault.line)
            if at is None:
                at = next((at for at, part in enumerate(parts)
                           if self._fault(head, part)), None)
                if at is None:
                    break
            part = parts[at]
            count, last, same = tried.pop(part, (0, "", 0))
            same = same + 1 if str(fault) == last else 1
            if count < 3 * _REPAIRS and same <= _REPAIRS and not page.unread:
                mended = self._mended(page, part, fault)
                if mended:
                    parts[at] = mended
                    tried[mended] = count + 1, str(fault), same
                    continue
            named = latexsource.without_unknown(part, fault.near) \
                if fault.message.startswith("Undefined control") else part
            if named != part:
                parts[at] = named
                tried[named] = count, last, same
                continue
            page.unset += 1
            runlog.detail("  %s: a paragraph of page %d stays source: %s"
                          % (self.name, page.number, fault))
            parts[at] = _as_source(part)
        page.source = "\n\n".join(parts)

    def _mended(self, page: _Page, part: str, fault: latexbuild.Fault) -> str:
        """A paragraph put right by the model, "" where it was not."""
        try:
            mended = latexsource.cleaned(self._ask(
                _REPAIR.replace("{fault}", str(fault)) + part,
                [page.picture])).strip()
        except llmclient.RunInterruptedError:
            raise
        except llmclient.LlmError:
            return ""
        return mended if "`" not in mended.replace("``", "") \
            and _keeps(part, mended) else ""

    def _fault(self, head: str, body: str) -> latexbuild.Fault | None:
        with _CORES:
            return latexbuild.typeset(self.tex, head, latexsource.drawn(
                body, [r"\rule{3cm}{2cm}"] * len(latexsource.scans(body))),
                self.scratch)

    # --- figures

    def _figures(self) -> list[_Figure]:
        """Every picture the pages place, its mark in the source given its
        name."""
        found: list[_Figure] = []
        used: set[str] = set()
        for page in self.pages:
            placed = latexsource.placed(page.source)
            for at, (scan, number, caption) in enumerate(placed):
                stem = "fig-" + number if number else "page-%03d" % page.number
                name = next(one for one in itertools.chain(
                    [stem], ("%s-%d" % (stem, count) for count in itertools.count(2)))
                    if one not in used)
                used.add(name)
                found.append(_Figure(page, name, scan.box, scan.kind, caption))
                page.source = latexsource.named(page.source, at, name)
        return found

    def _cut_out(self, figure: _Figure
                 ) -> tuple[float, float, float, float] | None:
        """Cut the figure out of the scan into the project: its box as it was
        cut, None where there is nothing but paper."""
        page = figure.page
        stem = os.path.join(self.scratch, figure.name)
        with _CORES:
            picture = self._greys(page, stem)
            text = _text_boxes(page)
            box = _fitted(picture, figure.box, text)
            if not _has_ink(picture, box):
                # The model missed it: it is where the page has no text.
                box = _fitted(picture, _without_text(text), text)
                if not _has_ink(picture, box):
                    self.log("  %s: the figure %s of page %d was not found"
                             % (self.name, figure.name, page.number))
                    return None
            wide, high = (side / 72 * _CUT_DPI / 1000
                          for side in self.sizes[page.number])
            left, top, right, bottom = _unturned(box, page.turned)
            _told(["pdftoppm", "-r", str(_CUT_DPI), "-cropbox", "-png",
                   "-x", "%d" % (left * wide), "-y", "%d" % (top * high),
                   "-W", "%d" % ((right - left) * wide),
                   "-H", "%d" % ((bottom - top) * high), "-f", str(page.number),
                   "-singlefile", "--", self.src, stem])
            photo = figure.kind == "photo"
            dest = os.path.join(self.folder, "figures",
                                figure.name + (".jpg" if photo else ".png"))
            _told(imagemagick.convert_argv([
                stem + ".png",
                *(["-rotate", str(page.turned)] if page.turned else []),
                "+repage",
                *(["-quality", "90"] if photo else _whitened(picture, box)),
                dest]))
        if not os.path.isfile(dest):
            raise pdfocr.GaveUpError("a figure of page %d could not be cut out"
                                     % page.number)
        return box

    def _greys(self, page: _Page, stem: str) -> pdfocr.Greys:
        _told(["pdftoppm", "-r", str(_MEASURE_DPI), "-cropbox", "-gray",
               "-f", str(page.number), "-singlefile", "--", self.src, stem])
        picture = pdfocr.read_picture(stem + ".pgm")
        os.remove(stem + ".pgm")
        return pdfocr.turned_picture(picture, page.turned) if page.turned \
            else picture

    def _redrawn(self, figures: Sequence[_Figure], environ) -> set[str]:
        """Redraw what can be in TikZ: the names of those that came out."""
        return aitikz.redraw(
            [(one.name, os.path.join(self.folder, "figures", one.name + ".png"),
              one.caption) for one in figures],
            os.path.join(self.folder, "figures"), self.scratch, _CORES,
            self.tex, self.tally, environ)

    # --- the project

    def _assemble(self, shown: dict[str, str], drawings: bool) -> bool:
        """Write the project's files and typeset it."""
        text = latexsource.joined([page.source for page in self.pages])
        text, front = latexsource.front_matter(text)
        text, setup = latexsource.numbered(text)
        text = latexsource.referenced(text)
        text = latexsource.filled(text, shown)
        code = booklanguage.detect_text_language(
            " ".join(latexsource.plain_words(text)))
        language = languages_.code_from_tag(code) if code else ""
        book = r"\chapter" in text
        head = latexsource.preamble(
            book=book, language=language or "", paper=self._paper(),
            title=front.get("title", "") or self.title,
            author=front.get("author", ""), setup=setup, drawings=drawings,
            fonts=self.tex.fonts,
            babel_file=latexbuild.has_language(self.tex, language or ""))
        _write(os.path.join(self.folder, "preamble.tex"), head)
        inputs = []
        parts = latexsource.split_chapters(text) if book else [("", text)]
        for name, part in parts:
            if not name:
                inputs.append(part.strip())
                continue
            os.makedirs(os.path.join(self.folder, "chapters"), exist_ok=True)
            _write(os.path.join(self.folder, "chapters", name + ".tex"),
                   part.strip() + "\n")
            inputs.append(r"\include{chapters/%s}" % name)
        program = self.tex.program.replace("tectonic", "xelatex")
        lines = ["% !TeX program = " + program, r"\input{preamble}", ""]
        lines += [r"\%s{%s}" % one for one in front.items()]
        lines += ["", r"\begin{document}"]
        lines += [r"\maketitle"] if front else []
        lines += ["", "\n".join(inputs) if len(inputs) > 1 else inputs[0], "",
                  r"\end{document}"]
        _write(os.path.join(self.folder, "main.tex"),
               re.sub(r"\n{3,}", "\n\n", "\n".join(lines)) + "\n")
        _write(os.path.join(self.folder, ".latexmkrc"),
               "# %s\n$pdf_mode = %d;\n" % (
                   program, {"lualatex": 4, "xelatex": 5}.get(program, 1)))
        figures = os.path.join(self.folder, "figures")
        if not os.listdir(figures):
            shutil.rmtree(figures)
        built, said = latexbuild.build(self.tex, self.folder, "main")
        for line in said:
            self.log("  %s: LaTeX says: %s" % (self.name, line))
        if not built:
            self.log("  %s: the project was written but does not typeset"
                     % self.name)
        return built

    def _paper(self) -> str:
        """The paper size nearest the pages'."""
        wide, high = sorted(self.sizes[self.pages[len(self.pages) // 2].number])
        return min(_PAGE_SIZES, key=lambda name: (
            abs(_PAGE_SIZES[name][0] - wide / 72 * 25.4)
            + abs(_PAGE_SIZES[name][1] - high / 72 * 25.4)))


# --- what was passed over

def _pairs(words: Sequence[str]) -> set[tuple[str, str]]:
    return set(zip(words, words[1:], strict=False))


def _passed_over(page: _Page, source: str) -> list[str]:
    """The passages tesseract read on the page that ``source`` lacks. Not
    what stands in a figure, whose labels are not transcribed, nor a running
    head or foot."""
    words = latexsource.plain_words(source)
    have, single = _pairs(words), set(words)
    figures = [scan.box for scan in latexsource.scans(source)]
    if r"\tableofcontents" in source:
        return []
    missing: list[list[str]] = []
    going = False
    for line in page.lines:
        told = latexsource.words_of(line.text)
        if len(told) < 2 or line.confidence < _SURE:
            continue
        box = line.box
        middle = ((box.left + box.right) / 2 / max(1, page.width) * 1000,
                  (box.top + box.bottom) / 2 / max(1, page.height) * 1000)
        if not _HEAD * 1000 < middle[1] < _FOOT * 1000 or any(
                left - 15 <= middle[0] <= right + 15
                and top - 15 <= middle[1] <= bottom + 15
                for left, top, right, bottom in figures):
            continue
        pairs = list(zip(told, told[1:], strict=False))
        held = sum(pair in have for pair in pairs) / len(pairs)
        known = sum(word in single for word in told) / len(told)
        if held >= _HELD or known >= 0.8:
            going = False
            continue
        if going:
            missing[-1].append(line.text)
        else:
            missing.append([line.text])
        going = True
    passages = [" ".join(lines) for lines in missing]
    return [passage for passage in passages
            if len(latexsource.words_of(passage)) >= _PASSAGE_WORDS]


def _running_heads(pages: Sequence[_Page]) -> list[tuple[str, ...]]:
    """What the pages have printed at their top, in words, where three of
    them and more have the same."""
    counted: Counter[tuple[str, ...]] = Counter()
    for page in pages:
        counted.update({tuple(latexsource.words_of(line.text))
                        for line in page.lines
                        if line.box.bottom < _HEAD * page.height})
    return [words for words, count in counted.items() if words and count >= 3]


def _words_in(passages: Sequence[str]) -> int:
    return sum(len(passage.split()) for passage in passages)


def _as_paragraphs(lines: Sequence[pdfocr.Found]) -> str:
    """tesseract's lines as plain text, parted where the space is wide."""
    out: list[str] = []
    last = None
    for line in lines:
        if not line.words:
            continue
        box = line.box
        if last is not None and box.top - last.bottom > 0.8 * box.height:
            out.append("")
        out.append(latexsource.escaped(line.text))
        last = box
    return "\n".join(out) + "\n"


# --- what does not typeset

def _at_line(parts: Sequence[str], line: int) -> int | None:
    """Which of the paragraphs a line of them all stands in."""
    if line <= 0:
        return None
    start = 1
    for at, part in enumerate(parts):
        end = start + part.count("\n") + 1
        if line <= end:
            return at
        start = end + 1
    return None


def _keeps(part: str, mended: str) -> bool:
    """Whether the paragraph put right still says what it said."""
    before, after = latexsource.plain_words(part), latexsource.plain_words(mended)
    return len(after) <= 2 * len(before) + 12 and \
        len(set(before) & set(after)) >= 0.7 * len(set(before))


def _as_source(part: str) -> str:
    """A paragraph that cannot be typeset, shown as it is written."""
    marks = "".join("\n\n\\begin{center}\\scan{%g,%g,%g,%g}{%s}\\end{center}"
                    % (*scan.box, scan.kind) for scan in latexsource.scans(part))
    text = latexsource.SCAN.sub("", part)
    return "{\\small\\ttfamily\\raggedright %% This could not be typeset.\n%s\\par}%s" % (
        "\\\\\n".join(latexsource.escaped(line) or "~"
                      for line in text.strip().splitlines()), marks)


# --- figures

def _text_boxes(page: _Page) -> list[tuple[float, float, float, float]]:
    """The places of the lines that are text of the page, its captions too,
    in thousandths of the page."""
    have = _pairs(latexsource.plain_words(page.source))
    found = []
    for line in page.lines:
        told = latexsource.words_of(line.text)
        pairs = list(zip(told, told[1:], strict=False))
        if (len(pairs) >= 2 and sum(pair in have for pair in pairs)
                >= 0.6 * len(pairs)) or re.match(
                    latexsource.CAPTION_START, line.text):
            box = line.box
            found.append((box.left / page.width * 1000,
                          box.top / page.height * 1000,
                          box.right / page.width * 1000,
                          box.bottom / page.height * 1000))
    return found


def _paper_and_ink(picture: pdfocr.Greys) -> tuple[int, int]:
    """The grey most of the picture has, and the one below which is ink."""
    paper = max(range(96, 256), key=picture.pixels.count)
    return paper, max(40, paper - 70)


def _fitted(picture: pdfocr.Greys, box: tuple[float, float, float, float],
            text: Sequence[tuple[float, float, float, float]]
            ) -> tuple[float, float, float, float]:
    """A figure's box, which the model gave roughly, with its edges where the
    ink ends: let out where one runs through ink, drawn in over bare paper,
    and clear of the lines of text above and below."""
    wide, high = picture.width, picture.height
    _paper, dark = _paper_and_ink(picture)
    ink = picture.pixels.translate(bytes(1 if grey < dark else 0
                                         for grey in range(256)))
    left, top, right, bottom = (
        max(0, int(box[0] * wide / 1000) - _PAPER),
        max(0, int(box[1] * high / 1000) - _PAPER),
        min(wide, int(box[2] * wide / 1000) + _PAPER),
        min(high, int(box[3] * high / 1000) + _PAPER))
    if right - left < 8 or bottom - top < 8:
        return box
    beside = sorted(
        (int(one[1] * high / 1000), int(one[3] * high / 1000) + 1) for one in text
        if min(right, one[2] * wide / 1000) - max(left, one[0] * wide / 1000)
        >= 0.3 * (one[2] - one[0]) * wide / 1000)
    # Only lines at the very edge are cut off, one after the other: text
    # further in belongs to the figure.
    ceiling, floor, middle = 0, high, (top + bottom) / 2
    for upper, lower in beside:
        if lower < middle and upper - max(top, ceiling) < lower - upper:
            ceiling = max(ceiling, lower)
    for upper, lower in reversed(beside):
        if upper > middle and min(bottom, floor) - lower < lower - upper:
            floor = min(floor, upper)
    top, bottom = max(top, ceiling), min(bottom, floor)

    def row(at: int) -> int:
        return ink.count(1, at * wide + left, at * wide + right)

    def column(at: int) -> int:
        return ink[top * wide + at:bottom * wide:wide].count(1)

    reach_down, reach_across = int(_REACH * high), int(_REACH * wide)
    limit = max(ceiling, top - reach_down)
    while top > limit and row(top):
        top -= 1
    limit = min(floor, bottom + reach_down)
    while bottom < limit and row(bottom - 1):
        bottom += 1
    limit = max(0, left - reach_across)
    while left > limit and column(left):
        left -= 1
    limit = min(wide, right + reach_across)
    while right < limit and column(right - 1):
        right += 1
    while bottom - top > 8 and not row(top):
        top += 1
    while bottom - top > 8 and not row(bottom - 1):
        bottom -= 1
    while right - left > 8 and not column(left):
        left += 1
    while right - left > 8 and not column(right - 1):
        right -= 1
    fitted = (max(0, left - _PAPER) * 1000 / wide,
              max(ceiling, top - _PAPER) * 1000 / high,
              min(wide, right + _PAPER) * 1000 / wide,
              min(floor, bottom + _PAPER) * 1000 / high)
    if (fitted[2] - fitted[0]) * (fitted[3] - fitted[1]) \
            < 0.3 * (box[2] - box[0]) * (box[3] - box[1]):
        return box
    return fitted


def _has_ink(picture: pdfocr.Greys, box: tuple[float, float, float, float]
             ) -> bool:
    """Whether more than specks is in the box."""
    wide, high = picture.width, picture.height
    _paper, dark = _paper_and_ink(picture)
    left, right = int(box[0] * wide / 1000), int(box[2] * wide / 1000)
    count = sum(grey < dark for at in range(int(box[1] * high / 1000),
                                            int(box[3] * high / 1000))
                for grey in picture.pixels[at * wide + left:at * wide + right])
    return count > 100


def _without_text(text: Sequence[tuple[float, float, float, float]]
                  ) -> tuple[float, float, float, float]:
    """The highest part of the page with no line of text, across the page."""
    best, last = (0.0, 0.0), _HEAD * 1000
    for top, bottom in [*sorted((one[1], one[3]) for one in text),
                        (_FOOT * 1000, _FOOT * 1000)]:
        if top - last > best[1] - best[0]:
            best = last, top
        last = max(last, bottom)
    return 60.0, best[0], 940.0, best[1]


def _unturned(box: tuple[float, float, float, float], degrees: int
              ) -> tuple[float, float, float, float]:
    """A box on the upright page as it lies on the page as it was scanned."""
    left, top, right, bottom = box
    return {90: (top, 1000 - right, bottom, 1000 - left),
            180: (1000 - right, 1000 - bottom, 1000 - left, 1000 - top),
            270: (1000 - bottom, left, 1000 - top, right)}.get(degrees, box)


def _whitened(picture: pdfocr.Greys, box: tuple[float, float, float, float]
              ) -> list[str]:
    """What makes the paper of a drawing white and its ink black."""
    wide, high = picture.width, picture.height
    left, right = int(box[0] * wide / 1000), int(box[2] * wide / 1000)
    inside = pdfocr.Greys(right - left, 0, b"".join(
        picture.pixels[at * wide + left:at * wide + right]
        for at in range(int(box[1] * high / 1000), int(box[3] * high / 1000))))
    if not inside.pixels:
        return []
    paper, _dark = _paper_and_ink(inside)
    darkest = sorted(inside.pixels)[len(inside.pixels) // 200]
    white = (paper - 12) / 255 * 100
    black = min(darkest / 255 * 100, white - 20)
    return ["-level", "%.1f%%,%.1f%%" % (max(0.0, black), white),
            "-define", "png:compression-level=9"]


def _shown(figure: _Figure, box: tuple[float, float, float, float],
           redrawn: bool) -> str:
    """What stands in the source for a figure, as wide as in the scan."""
    if redrawn:
        return r"\input{figures/%s}" % figure.name
    # The text takes about three quarters of the page's width here.
    share = min(1.0, (box[2] - box[0]) / 750)
    return r"\includegraphics[width=%.2f\linewidth]{figures/%s}" % (
        share, figure.name)


def _write(path: str, text: str) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)


def _told(argv: list[str]) -> str:
    """What a tool printed, "" where it failed."""
    try:
        done = toolcapture.watched(argv, announce=False,
                                   stdin=subprocess.DEVNULL,
                                   stdout=subprocess.PIPE)
    except OSError:
        return ""
    return done.stdout.decode("utf-8", "replace") if done.returncode == 0 else ""
