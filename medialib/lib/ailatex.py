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
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import NamedTuple

from medialib.lib import (
    aitikz,
    booklanguage,
    console,
    headinglook,
    headings,
    imagemagick,
    instructions,
    latexbuild,
    latexsource,
    latexweb,
    llmclient,
    llmroster,
    modelmeter,
    ocrengines,
    pdfocr,
    pdfprobe,
    pdfstructure,
    pdftextlayer,
    resolutionlimit,
    runcontext,
    runlog,
    toolcapture,
    tooldeps,
)
from medialib.lib import languages as languages_
from medialib.lib.pdftextlayer import Box, Word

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

# How far in from its edge, as a share of it, a figure may hold text that is
# not its own.
_EDGE = 0.12
# How much of a figure's width a line of text above or below it takes.
_ACROSS = 0.6
# The white an edge is let out over: what is between letters, and no more, as
# a caption can be next that tesseract did not read.
_APART = 0.006
# How far from the model's box a figure's frame can be.
_NEAR = 0.02
# The white between a figure and a column of text, as a share of the page.
_GUTTER = 0.012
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

# The text's size where the setting names none, in points.
_SIZE = 10
# The paper where the setting names none, and those it can name, in mm.
_SHEET = "a4"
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

# What the user's own instructions leave as it is: the marks the project is made
# from, and the text, which is held against what tesseract read.
_INSTRUCTED = r"""They say how the page is written in LaTeX, not what is left out: all
of its text stays. The lines %%CONTENTS and %%EMPTY and the \scan{...}{...} of a figure
stay as described above. Only commands of the packages named above typeset."""

_PASSED_OVER = """

A first transcription of this page passed over the passages below, which are given as
a poor OCR read them. They are printed on the page. Transcribe the whole page again,
with these passages in their places:
"""

_REPAIR = r"""This LaTeX, transcribed from the page in the image, does not typeset.
LuaLaTeX with {packages} says: {fault}

Output the same source put right, and nothing else. Change only what is wrong with the
LaTeX and keep all of its text; define no commands. Where a command does not exist,
look at the image for what is printed there.

"""

_PLAN_PROMPT = """These sample page image(s) and OCR excerpts are from a scanned document to be
recreated in modern LaTeX (LuaLaTeX/KOMA-Script with mathtools, unicode-math, booktabs,
enumitem, caption, subcaption, graphicx, microtype, hyperref already loaded).

Inspect the document's subject and notation and choose the best modern LaTeX packages
and conventions for transcribing it (for example: mhchem for chemistry formulas and
reactions, siunitx v3 for physical units/quantities, listings for source code,
algpseudocode or algorithm2e for algorithms, braket for quantum Dirac notation,
tcolorbox for callout boxes, csquotes for quotations, longtable/threeparttable for
specialized tables, linguex for linguistic glosses, or other modern CTAN packages that
genuinely fit this document).

Rules:
- Only request packages that are genuinely needed for this document's content; leave
  "packages" empty for plain prose or standard math/tables.
- Prefer modern LaTeX conventions (siunitx v3 \\qty/\\unit/\\num, mhchem v4 \\ce,
  listings instead of shell-escape minted, booktabs, mathtools, braket instead of
  physics). Never request shell-escape or file-IO packages.
- {format_note}
- Programmatic pre-scan suggested: {detected}
- Curated packages installed in this TeX: {available}

OCR excerpt:
{excerpt}

Respond with JSON only, no markdown fences, with keys "domain" (short subject
description), "packages" (array of package names), and "guidance" (1-3 concise
LaTeX rules for transcribing pages of this document, or empty string):
{{"domain": "...", "packages": ["pkg1"], "guidance": "..."}}"""

_PLAN_TOKENS = 600


class _Plan(NamedTuple):
    """Document-level LaTeX steering chosen by programmatic detection and AI
    judgment: the subject, validated packages, extra transcription guidance,
    and whether HTML/EPUB output is also requested."""

    domain: str = ""
    packages: tuple[str, ...] = ()
    guidance: str = ""
    web_formats: bool = False


def _parse_plan(answer: str) -> tuple[str, list[str], str]:
    """Extract (domain, packages, guidance) from the planner's JSON answer."""
    text = answer.strip()
    fenced = re.search(r"```(?:json)?\s*\n(.*?)\n```", text, re.S)
    if fenced:
        text = fenced[1].strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return "", [], ""
    try:
        data = json.loads(text[start:end + 1])
    except ValueError:
        return "", [], ""
    if not isinstance(data, dict):
        return "", [], ""
    domain = str(data.get("domain") or "").strip()[:120]
    raw_pkgs = data.get("packages")
    pkgs = [str(item).strip() for item in raw_pkgs
            if isinstance(item, str) and item.strip()] \
        if isinstance(raw_pkgs, list) else []
    guidance = str(data.get("guidance") or "").strip()[:800]
    return domain, pkgs, guidance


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
    thousandths of the page, its kind, its caption, and the boxes of the
    others on the page."""

    page: _Page
    name: str
    box: tuple[float, float, float, float]
    kind: str
    caption: str
    others: tuple[tuple[float, float, float, float], ...] = ()


def missing_tools() -> list[str]:
    """What has to be installed before :func:`recreate` can work, besides
    a TeX (:func:`medialib.lib.latexbuild.engine`)."""
    needed = ["pdfinfo", "pdftoppm", "tesseract", imagemagick.CONVERT_SPEC]
    return [tool for tool in needed if not tooldeps.tool_present(tool)]


def recreate(src: str, folder: str, *, tikz: bool = False, languages: str = "",
             title: str = "",
             limit: resolutionlimit.Limit = resolutionlimit.NONE,
             turned: Mapping[int, int] | None = None,
             slanted: Collection[int] = (),
             formats: Sequence[str] = ("tex",), web_name: str = "",
             log: Callable[[str], None] = runlog.log,
             tally: modelmeter.Tally | None = None, environ=None
             ) -> Outcome | None:
    """Recreate the PDF ``src`` as a LaTeX project in ``folder``, which is
    made; None - and no folder - where no model could read it. ``languages``
    are tesseract's names for the languages the text may be in; ``title`` the
    document's, where the pages name none. ``formats`` say what each
    document becomes: the LaTeX project and its PDF (the default), an HTML
    page with the formulas as MathML, an EPUB 3 book with them natively, or
    any mix; ``web_name`` the document's name for those last two, where its
    pages name none. The figures are cut out no finer than ``limit`` allows.
    ``turned`` is how far pages must be turned clockwise to stand upright, by
    number, where that is known; the others are looked at. ``slanted`` are
    the pages whose picture the PDF turns by a few degrees."""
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
                                 title, tally, limit, turned,
                                 slanted)
                    return work.done(tikz, environ, formats, web_name)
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
                 tally: modelmeter.Tally | None,
                 limit: resolutionlimit.Limit = resolutionlimit.NONE,
                 turned: Mapping[int, int] | None = None,
                 slanted: Collection[int] = ()) -> None:
        self.src = src
        self.known = turned or {}
        self.slanted = slanted
        self.limit = limit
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
        self.heads: list[tuple[str, ...]] = []
        self.plan: _Plan = _Plan()
        self.progress = console.progress()

    @property
    def workers(self) -> int:
        return self.llm.lanes() + runlog.jobs_per_core()

    def _active_plan(self) -> _Plan:
        return getattr(self, "plan", _Plan())

    def done(self, tikz: bool, environ, formats: Sequence[str] = ("tex",),
             web_name: str = "") -> Outcome:
        sample = self._sample_pages()
        self.progress.phase("planning LaTeX", len(sample),
                            detail="%d sample page(s) with %s"
                            % (len(sample), self.llm.model))

        def sample_find(page: _Page) -> None:
            self._find(page)
            self.progress.advance()

        llmclient.at_once(sample, sample_find,
                          min(self.workers, max(1, len(sample))))
        self.plan = self._plan_document(sample, formats)
        self.progress.phase("transcribing", len(self.pages),
                            detail="%d page(s) with %s"
                            % (len(self.pages), self.llm.model))
        llmclient.at_once(self.pages, self._read, self.workers)
        unread = [page.number for page in self.pages if page.unread]
        if len(unread) == len(self.pages):
            raise llmclient.LlmError(
                self.lost[0] if self.lost else "no page was transcribed")
        heads = self.heads = _running_heads(self.pages)
        for page in self.pages:
            page.source = latexsource.without_heads(page.source, heads)
        os.makedirs(os.path.join(self.folder, "figures"), exist_ok=True)
        figures = self._figures()
        if figures:
            self.progress.phase("cutting figures", len(figures),
                                detail="%d figure(s)" % len(figures))
        boxes = llmclient.at_once(figures, self._cut_out, self.workers)
        drawings = [figure for figure, box in zip(figures, boxes, strict=True)
                    if box and figure.kind != "photo"] if tikz else []
        redrawn: set[str] = set()
        if drawings:
            self.progress.phase("redrawing in TikZ", len(drawings),
                                detail="%d drawing(s)" % len(drawings))
            redrawn = self._redrawn(drawings, environ)
        scanned = self._paper()
        scale = _PAGE_SIZES[scanned][0] / _PAGE_SIZES[_sheet(environ, scanned)][0]
        shown = {figure.name: _shown(figure, box, figure.name in redrawn, scale)
                 for figure, box in zip(figures, boxes, strict=True) if box}
        built = self._assemble(shown, bool(redrawn), environ, scale,
                               formats, web_name)
        return Outcome(len(self.pages), unread,
                       sum(page.unset for page in self.pages),
                       len(redrawn), len(drawings), built)

    # --- document planning (programmatic + AI steering)

    def _sample_pages(self) -> list[_Page]:
        """Up to three representative pages for document-level LaTeX planning."""
        count = len(self.pages)
        if count <= 3:
            return list(self.pages)
        picks = sorted({0, count // 3, (2 * count) // 3})
        return [self.pages[at] for at in picks[:3]]

    def _verify_packages(self, packages: Sequence[str]) -> tuple[str, ...]:
        """Keep only safe packages that are installed in ``self.tex`` and
        compile cleanly alongside the base preamble."""
        safe = []
        for raw in packages:
            pkg = latexsource.safe_package(raw)
            if pkg and pkg not in safe:
                safe.append(pkg)
        if not safe:
            return ()
        present = latexbuild.installed_packages(self.tex, safe)
        candidates = [pkg for pkg in safe if pkg in present]
        if not candidates:
            return ()
        # Fast path: verify the whole chosen set in one trial compile.
        head = latexsource.preamble(book=False, fonts=self.tex.fonts,
                                    packages=candidates)
        if not latexbuild._try(self.tex, head, latexsource.SAMPLE):
            return tuple(candidates)
        # Fallback: keep each package that compiles cleanly with the rest.
        kept: list[str] = []
        for pkg in candidates:
            trial = [*kept, pkg]
            head = latexsource.preamble(book=False, fonts=self.tex.fonts,
                                        packages=trial)
            if not latexbuild._try(self.tex, head, latexsource.SAMPLE):
                kept.append(pkg)
        return tuple(kept)

    def _plan_document(self, sample: Sequence[_Page],
                       formats: Sequence[str]) -> _Plan:
        """Choose domain packages and LaTeX conventions for the document:
        programmatic heuristics first, then AI judgment on sample pages,
        verified against the active TeX installation."""
        web_formats = any(fmt in ("html", "epub") for fmt in formats)
        web_only = web_formats and "tex" not in formats
        parts = [self.title, self.name] + [
            " ".join(line.text for line in page.lines) for page in sample
        ]
        sample_text = "\n".join(part for part in parts if part).strip()
        detected = latexsource.detect_packages(sample_text, web_only=web_only)
        curated = sorted(latexbuild.installed_packages(
            self.tex, latexsource.PACKAGE_SPECS))
        if web_only:
            curated = [pkg for pkg in curated
                       if pkg in latexsource.WEB_PORTABLE_PACKAGES]
        format_note = (
            "Output is HTML/EPUB only (no PDF): choose only semantic packages "
            "that lower cleanly to HTML/MathML (such as mhchem, siunitx, "
            "listings, algpseudocode, braket, cancel, tcolorbox, csquotes, "
            "longtable, threeparttable, linguex); keep diagrams as \\scan figures."
            if web_only else
            "HTML/EPUB is also requested alongside LaTeX: prefer semantic "
            "packages (mhchem, siunitx, listings, algpseudocode, braket, "
            "tcolorbox, csquotes) and keep complex structural drawings/circuits "
            "as \\scan figures so all formats stay faithful."
            if web_formats else
            "Output is a LaTeX project and PDF: choose any modern packages "
            "installed in TeX that best serve this document."
        )
        prompt = _PLAN_PROMPT.format(
            format_note=format_note,
            detected=", ".join(detected) if detected else "none",
            available=", ".join(curated) if curated else "standard base only",
            excerpt=sample_text[:2500] or "(no OCR text)",
        )
        images = [page.picture for page in sample if page.picture]
        domain = ""
        ai_pkgs: list[str] = []
        guidance = ""
        try:
            answer = self._ask(prompt, images, tokens=_PLAN_TOKENS)
            domain, ai_pkgs, guidance = _parse_plan(answer)
        except llmclient.RunInterruptedError:
            raise
        except llmclient.LlmError as error:
            runlog.detail("  %s: LaTeX planner skipped (%s)" % (self.name, error))
        combined = list(dict.fromkeys([*detected, *ai_pkgs]))
        if web_only:
            combined = [pkg for pkg in combined
                        if pkg in latexsource.WEB_PORTABLE_PACKAGES]
        verified = self._verify_packages(combined)
        if domain or verified:
            runlog.detail(
                "  %s: LaTeX plan (%s): packages=%s" % (
                    self.name, domain or "general",
                    ", ".join(verified) if verified else "base"))
        return _Plan(domain=domain, packages=verified, guidance=guidance,
                     web_formats=web_formats)

    # --- a page

    def _read(self, page: _Page) -> None:
        """Have the page transcribed, checked and put right."""
        if runcontext.interrupted():
            raise llmclient.RunInterruptedError("the run was interrupted")
        if not page.picture:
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
        self.progress.advance()
        runlog.detail("  %s: page %d transcribed" % (self.name, page.number))

    def _find(self, page: _Page) -> None:
        """Draw the page, for tesseract and for the model."""
        stem = os.path.join(self.scratch, "page%d" % page.number)
        with _CORES:
            path, page.turned = pdfocr.draw_upright(
                self.src, page.number, stem, self.known.get(page.number),
                page.number in self.slanted)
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

    def _page_prompt(self) -> str:
        """The transcription prompt with any document-level package hints and
        AI conventions, followed by the user's -P instructions."""
        plan = self._active_plan()
        base = _PROMPT
        hints = latexsource.package_hints(plan.packages,
                                          web_formats=plan.web_formats)
        extra: list[str] = []
        if plan.domain:
            extra.append("Document subject: %s." % plan.domain)
        if hints:
            extra.append("Active packages for this document:\n" + hints)
        if plan.guidance:
            extra.append("Document-specific LaTeX conventions:\n" + plan.guidance)
        if extra:
            base = base + "\n\n" + "\n\n".join(extra)
        return instructions.after(base, llmroster.DOCUMENT_LATEX, _INSTRUCTED)

    def _transcribed(self, page: _Page) -> str:
        """The page in LaTeX, with nothing passed over as far as tesseract
        can tell."""
        prompt = self._page_prompt()
        best = latexsource.cleaned(self._ask(prompt, [page.picture]))
        missing = _passed_over(page, best)
        for _turn in range(_REREADS):
            if not missing:
                break
            runlog.detail("  %s: page %d is asked for again, %d passage(s) "
                          "were passed over" % (self.name, page.number,
                                                len(missing)))
            try:
                again = latexsource.cleaned(self._ask(
                    prompt + _PASSED_OVER + "\n".join(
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
        plan = self._active_plan()
        head = latexsource.preamble(book=r"\chapter" in page.source,
                                    fonts=self.tex.fonts,
                                    packages=plan.packages)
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
        plan = self._active_plan()
        loaded = ", ".join(["amsmath", "mathtools", "unicode-math", "booktabs",
                            "enumitem", *plan.packages])
        try:
            mended = latexsource.cleaned(self._ask(
                _REPAIR.replace("{packages}", loaded).replace("{fault}", str(fault))
                + part, [page.picture])).strip()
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
                found.append(_Figure(page, name, scan.box, scan.kind, caption, tuple(
                    other.box for other, *_rest in placed if other is not scan)))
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
            text = _text_boxes(page, figure, self.heads, picture)
            box = _fitted(picture, figure.box, text, figure.others, _read(page))
            if not _has_ink(picture, box):
                # The model missed it: it is where the page has no text.
                box = _fitted(picture, _without_text(text), text)
                if not _has_ink(picture, box):
                    self.log("  %s: the figure %s of page %d was not found"
                             % (self.name, figure.name, page.number))
                    self.progress.advance()
                    return None
            dpi = self._cut_dpi(page)
            wide, high = (side / 72 * dpi / 1000
                          for side in self.sizes[page.number])
            left, top, right, bottom = _unturned(box, page.turned)
            _told(["pdftoppm", "-r", "%.3f" % dpi, "-cropbox", "-png",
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
                *([] if photo else _blanked(text, box, dpi, self.sizes[
                    page.number], page.turned)),
                *(["-quality", "90"] if photo else _whitened(picture, box)),
                dest]))
        if not os.path.isfile(dest):
            raise pdfocr.GaveUpError("a figure of page %d could not be cut out"
                                     % page.number)
        self.progress.advance()
        return box

    def _cut_dpi(self, page: _Page) -> float:
        """The resolution the page's figures are cut out at."""
        wide, high = self.sizes[page.number]
        if page.turned % 180:
            wide, high = high, wide
        if not self.limit or min(wide, high) <= 0:
            return _CUT_DPI
        return min(_CUT_DPI, self.limit.dpi_on(wide, high))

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

    def _levelled(self, text: str) -> str:
        """The text of a book with its headings without a number at the level
        the printed contents give them, or else the one they have among the
        others: each page was read alone."""
        found = latexsource.outline(text)
        if not any(level <= 1 for _title, level, _number in found) \
                or all(number or level > 2 for _title, level, number in found):
            return text
        printed = pdfstructure.contents({page.number: pdftextlayer.Page(
            page.width, page.height, pdfocr.DPI,
            [pdftextlayer.Line(line.box, line.words) for line in page.lines if line.words])
            for page in self.pages if page.lines}, len(self.pages))
        top = min(level for _title, level, _number in found)
        # Chapters are the first level of the contents, or the second under parts.
        first = 0 if any((said := headings.numbered(entry.title))
                         and said.named == headings.PART for entry in printed) else 1
        shown = []
        for title, level, number in found:
            listed = [entry.level for entry in printed
                      if pdfstructure.alike(entry.title, title)]
            alone = len(listed) == 1 == sum(title == other for other, _level, _n in found)
            if alone and not number:
                level = min(first + listed[0] - 1, len(latexsource.LEVELS) - 1)
            shown.append(headinglook.Shown(title, max(1, level - top + 1), 0,
                                           number or alone))

        def ask(prompt: str) -> str | None:
            try:
                return self._ask(instructions.after(
                    prompt, llmroster.DOCUMENT_LATEX,
                    headinglook.INSTRUCTED), [])
            except llmclient.RunInterruptedError:
                raise
            except llmclient.LlmError as error:
                runlog.detail("  %s: the headings stay as they are: %s" % (
                    self.name, error))
                return None

        levels = [level + top - 1 for level in headinglook.levels(shown, ask)]
        changed = sum(level != was for level, (_title, was, _n)
                      in zip(levels, found, strict=True))
        if changed:
            runlog.detail("  %s: %d heading(s) moved to the level of their kind"
                          % (self.name, changed))
        return latexsource.relevelled(text, levels)

    def _assemble(self, shown: dict[str, str], drawings: bool, environ,
                  scale: float, formats: Sequence[str] = ("tex",),
                  web_name: str = "") -> bool:
        """Write what the run asked for out of the one source the pages were
        transcribed into: the project and its PDF, the HTML page, the EPUB
        book, or any mix of them."""
        text = latexsource.joined([page.source for page in self.pages])
        text, front = latexsource.front_matter(text)
        text = self._levelled(text)
        built = False
        if "tex" in formats:
            self.progress.phase("typesetting LaTeX")
            built = self._project(text, shown, front, drawings, environ,
                                  scale)
        if "html" in formats or "epub" in formats:
            forms = " and ".join(name for name, flag in (
                ("HTML", "html"), ("EPUB", "epub")) if flag in formats)
            self.progress.phase("writing " + forms)
            self._web(text, shown, front, environ, formats, web_name)
            if "tex" not in formats:
                # Nothing was typeset; what was written is the document.
                built = True
        return built

    def _project(self, text: str, shown: dict[str, str],
                 front: dict[str, str], drawings: bool, environ,
                 scale: float) -> bool:
        """The LaTeX project and its PDF."""
        text, setup = latexsource.numbered(text)
        text = latexsource.referenced(text)
        text = latexsource.filled(text, shown)
        code = booklanguage.detect_text_language(
            " ".join(latexsource.plain_words(text)))
        language = languages_.code_from_tag(code) if code else ""
        book = r"\chapter" in text
        head = latexsource.preamble(
            book=book, language=language or "", paper=_sheet(environ, self._paper()),
            title=front.get("title", "") or self.title,
            author=front.get("author", ""), setup=setup, drawings=drawings,
            fonts=self.tex.fonts, size=_font_size(environ), widest=scale,
            babel_file=latexbuild.has_language(self.tex, language or ""),
            packages=self._active_plan().packages)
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

    def _web(self, text: str, shown: dict[str, str], front: dict[str, str],
             environ, formats: Sequence[str], web_name: str) -> None:
        """The HTML page and/or the EPUB book, by medialib.lib.latexweb.
        The numbers of headings, figures and equations stand here in the
        titles and captions as the pages print them, so the counters
        ``numbered`` sets for LaTeX are none of it."""
        text = latexsource.referenced(text)
        text = latexsource.filled(text, shown)
        code = booklanguage.detect_text_language(
            " ".join(latexsource.plain_words(text)))
        language = languages_.code_from_tag(code) if code else ""
        stem = web_name or os.path.splitext(self.name)[0]
        latexweb.write(
            self.folder, latexsource.split_chapters(text), front=front,
            title=web_name or self.title, language=language,
            figures=os.path.join(self.folder, "figures"),
            html="html" in formats, epub="epub" in formats,
            epub_name=stem, log=self.log)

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

def _text_boxes(page: _Page, figure: _Figure,
                heads: Sequence[tuple[str, ...]] = (),
                picture: pdfocr.Greys | None = None
                ) -> list[tuple[float, float, float, float]]:
    """Where the page has text that is none of the figure's, its caption too,
    in thousandths of the page. The ``picture`` of the page shows where its
    formulas stand, of which tesseract reads little."""
    parts = [tuple(latexsource.plain_words(part))
             for part in latexsource.blocks(page.source)]
    words = latexsource.plain_words(page.source)
    have, single = _pairs(words), set(words)
    high = page.height or 1
    left, top, right, bottom = (
        side * of / 1000 for side, of in zip(
            figure.box, (page.width, high, page.width, high), strict=True))
    caption = _letters(" ".join(latexsource.escaped(figure.caption).split()))
    found: list[Box] = []
    unknown: list[tuple[Box, list[str], int]] = []
    for line in page.lines:
        box, told = line.box, latexsource.words_of(line.text)
        run = _text_run(line, have, single)
        if run:
            found.append(run)
            continue
        # A label can read like a word of the text, so away from the edge of
        # the figure only whole lines of it count.
        inside = (left + _EDGE * (right - left) < (box.left + box.right) / 2
                  < right - _EDGE * (right - left)
                  and top + _EDGE * (bottom - top) < (box.top + box.bottom) / 2
                  < bottom - _EDGE * (bottom - top))
        count = len(told)
        ended = not inside and (count > 1 or len("".join(told)) > 4) and any(
            part[:count] == tuple(told) or part[-count:] == tuple(told)
            for part in parts)
        at_head = not inside and box.bottom < _HEAD * high and (
            tuple(told) in heads or line.text.strip(" -.").isdigit())
        if re.match(latexsource.CAPTION_START, line.text) or (
                caption and _letters(line.text) == caption):
            found.append(_first_run(line))
        elif ended or at_head:
            found.append(box)
        else:
            unknown.append((box, told, len(line.words)))
    # What stands in a column of text goes with it: a formula with words in
    # it, and the last words of a paragraph.
    going = True
    while going:
        near = [one for one in unknown if any(
            _follows(one[0], other) if one[2] >= 4
            and one[0].right - one[0].left > page.width / 4
            else _ends_below(one[0], other) and any(
                _ends(part, one[1]) for part in parts) for other in found)]
        found += [one[0] for one in near]
        unknown = [one for one in unknown if one not in near]
        going = bool(near)
    if picture:
        found += _formulas(page, found, picture)
    found.sort(key=lambda box: box.top)
    # What tesseract did not read between two lines of a column.
    for at, one in enumerate(list(found)):
        below = next((other for other in found[at + 1:at + 6]
                      if other.top >= one.bottom and _follows(other, one)
                      and _overlap(one, other, across=True)), None)
        if below:
            found.append(Box(max(one.left, below.left), one.bottom,
                             min(one.right, below.right), below.top))
    boxes = [(box.left / page.width * 1000, box.top / high * 1000,
              box.right / page.width * 1000, box.bottom / high * 1000)
             for box in found]
    if not picture or not page.lines:
        return boxes
    heights = sorted(line.box.bottom - line.box.top for line in page.lines)
    ink = _ink(picture)
    if _framed(ink, picture.width, picture.height, figure.box):
        # What is set within the figure's own frame is the figure's.
        boxes = [box for box in boxes if not (
            figure.box[0] < (box[0] + box[2]) / 2 < figure.box[2]
            and figure.box[1] < (box[1] + box[3]) / 2 < figure.box[3])]
    return [part for box in boxes for part in _beside_strokes(
        box, ink, picture, int(heights[len(heights) // 2] * picture.height / high))]


def _framed(ink: bytearray, wide: int, high: int,
            box: tuple[float, float, float, float]) -> bool:
    """Whether a rule runs along each side of the box, near its edge."""
    left, right = (int(box[at] * wide / 1000) for at in (0, 2))
    top, bottom = (int(box[at] * high / 1000) for at in (1, 3))
    near_x, near_y = int(_NEAR * wide), int(_NEAR * high)
    if right - left < 6 * near_x or bottom - top < 6 * near_y:
        return False

    def ruled(edge: int, near: int, size: int, start: int, end: int,
              along: Callable[[int], bytearray]) -> bool:
        # A scan is never quite straight, so the rule may cross a few rows.
        band = max(3, (end - start) // 60)
        rows = [along(at)[start:end]
                for at in range(max(0, edge - near), min(size, edge + near))]
        return any(sum(map(any, zip(*rows[at:at + band], strict=True)))
                   > 0.95 * (end - start)
                   for at in range(0, max(1, len(rows) - band), 2))

    def across(at: int) -> bytearray:
        return ink[at * wide:(at + 1) * wide]

    def down(at: int) -> bytearray:
        return ink[at::wide]

    return (all(ruled(edge, near_y, high, left + near_x, right - near_x, across)
                for edge in (top, bottom))
            and all(ruled(edge, near_x, wide, top + near_y, bottom - near_y, down)
                    for edge in (left, right)))


def _beside_strokes(box: tuple[float, float, float, float], ink: bytearray,
                    picture: pdfocr.Greys, line: int
                    ) -> list[tuple[float, float, float, float]]:
    """What of a text's box is left and right of where a stroke runs on out
    of it, up or down, for more than the height of a ``line``: that is a
    drawing, which tesseract joined with the text."""
    wide, high = picture.width, picture.height
    left, right = int(box[0] * wide / 1000), int(box[2] * wide / 1000) + 1
    reach = max(6, line * 5 // 4)
    crossed: list[int] = []
    for start, end in ((int(box[1] * high / 1000) - reach, int(box[1] * high / 1000) + 3),
                       (int(box[3] * high / 1000) - 2,
                        int(box[3] * high / 1000) + reach)):
        if start < 0 or end > high:
            continue
        through = [True] * (right - left)
        for at in range(start, end):
            # A scan is never quite straight, so a stroke can sway a little.
            row = ink[at * wide + left:at * wide + right]
            through = [was and 1 in row[max(0, x - 1):x + 2]
                       for x, was in enumerate(through)]
            if True not in through:
                break
        crossed += [left + x for x, was in enumerate(through) if was]
    if not crossed:
        return [box]
    apart = 2 * line
    west, east = ((min(crossed) - line / 2) * 1000 / wide,
                  (max(crossed) + line / 2) * 1000 / wide)
    return [part for part in ((box[0], box[1], west, box[3]),
                              (east, box[1], box[2], box[3]))
            if (part[2] - part[0]) * wide / 1000 > apart]


def _read(page: _Page) -> list[tuple[float, float, float, float]]:
    """Where tesseract read more than a letter or two, in thousandths."""
    return [(line.box.left / page.width * 1000, line.box.top / page.height * 1000,
             line.box.right / page.width * 1000, line.box.bottom / page.height * 1000)
            for line in page.lines if len(_letters(line.text)) >= 3]


def _first_run(line: pdfocr.Found) -> Box:
    """A line up to the first wide space in it, after which another begins."""
    high = line.box.bottom - line.box.top
    last = next((at for at, (one, other) in enumerate(
        itertools.pairwise(line.words)) if other.box.left - one.box.right
        > 2 * high), len(line.words) - 1)
    return line.box._replace(right=line.words[last].box.right) if line.words \
        else line.box


def _ends(part: Sequence[str], told: Sequence[str]) -> bool:
    """Whether a passage ends with these words, the first of which can be the
    rest of one that was parted."""
    count = len(told)
    return bool(told) and len(part) >= count \
        and tuple(part[-count:][1:]) == tuple(told[1:]) \
        and part[-count].endswith(told[0])


def _begins(part: Sequence[str], told: Sequence[str]) -> bool:
    """Whether a passage begins with these words, the last of which can be
    the start of one that was parted."""
    count = len(told)
    return bool(told) and len(part) >= count \
        and tuple(part[:count - 1]) == tuple(told[:-1]) \
        and part[count - 1].startswith(told[-1])


def _ends_below(box: Box, other: Box) -> bool:
    """Whether a line is the next of the paragraph the other stands in."""
    high = other.bottom - other.top
    return (-0.3 * high < box.top - other.bottom < high
            and abs(box.left - other.left) < 3 * high)


def _formulas(page: _Page, text: Sequence[Box], picture: pdfocr.Greys
              ) -> list[Box]:
    """Where the displayed formulas stand: each next to the line of text the
    source has before it, or the one after it."""
    around = latexsource.around_displays(page.source)
    if not around or not text:
        return []
    ink = _ink(picture)
    across, down = page.width / picture.width, page.height / picture.height
    lines = [(line.box, latexsource.words_of(line.text)) for line in page.lines]
    lines = [one for one in lines if any(_overlap(one[0], box) for box in text)]
    found: list[Box] = []
    for before, count, after in around:
        # The line that has the most of the words is the one.
        way, line = 1, _one_line(lines, before, _ends)
        if not line:
            way, line = -1, _one_line(lines, after, _begins)
        if not line:
            continue
        column = [box for box in text if _overlap(box, line, across=True)
                  and abs(box.top - line.top) < 12 * (line.bottom - line.top)]
        column.sort(key=lambda box: abs(box.top - line.top))
        # Beside a figure the column is as wide as the paragraph is.
        passage = [line]
        for box in column:
            if any(0 < abs(box.top - one.top) < 2 * (one.bottom - one.top)
                   for one in passage) and (box.top < line.top) == (way > 0):
                passage.append(box)
        column = passage if len(passage) > 1 else column[:4]
        left = int(min(box.left for box in column) / across)
        right = int(max(box.right for box in column) / across)
        high = max(4, int((line.bottom - line.top) / down))
        at = int((line.bottom if way > 0 else line.top) / down) + 2 * way
        for _formula in range(count):
            span = _band(ink, picture, left, right, at, way, high)
            if not span:
                break
            found.append(Box(int(left * across), int(span[0] * down),
                             int(right * across), int(span[1] * down)))
            at = span[1] if way > 0 else span[0] - 1
    return found


def _one_line(lines: Sequence[tuple[Box, list[str]]], part: Sequence[str],
              fits: Callable[[Sequence[str], Sequence[str]], bool]) -> Box | None:
    """The line whose words fit the passage, the longest; None where two are
    as long."""
    found = sorted(((len(told), at) for at, (_box, told) in enumerate(lines)
                    if fits(part, told)), reverse=True)
    if not found or (len(found) > 1 and found[0][0] == found[1][0]):
        return None
    return lines[found[0][1]][0]


def _band(ink: bytearray, picture: pdfocr.Greys, left: int, right: int,
          at: int, way: int, high: int) -> tuple[int, int] | None:
    """The next rows with ink from ``at`` on, down or up, as far as they are
    no higher than a formula; ``high`` is a line's height."""
    wide = picture.width

    def bare(row: int) -> bool:
        return not 0 <= row < picture.height \
            or 1 not in ink[row * wide + left:row * wide + right]

    first = next((row for row in range(at, at + way * 3 * high, way)
                  if not bare(row)), None)
    if first is None:
        return None
    last, row = first, first
    while abs(row - last) < 0.5 * high:
        row += way
        if not bare(row):
            last = row
        if abs(last - first) > 5 * high:
            return None
    return min(first, last), max(first, last) + 1


def _overlap(box: Box, other: Box, across: bool = False) -> bool:
    """Whether two boxes share a place, or only some of the page's width."""
    return box.left < other.right and other.left < box.right and (
        across or (box.top < other.bottom and other.top < box.bottom))


def _letters(text: str) -> str:
    return re.sub(r"[\W_]", "", text).lower()


def _text_run(line: pdfocr.Found, have: set[tuple[str, str]], single: set[str]
              ) -> Box | None:
    """The part of a line that the page's text holds, which is not all of it
    where tesseract joined it with a label beside it."""
    told = [(at, word) for at, one in enumerate(line.words)
            for word in latexsource.words_of(one.text)]
    while told and told[0][1] not in single:
        told = told[1:]
    while told and told[-1][1] not in single:
        told = told[:-1]
    pairs = list(zip(told, told[1:], strict=False))
    if len(pairs) < 2 or sum((one[1], other[1]) in have
                             for one, other in pairs) < 0.6 * len(pairs):
        return None
    first, last = told[0][0], told[-1][0]
    heights = sorted(line.words[at].box.bottom - line.words[at].box.top
                     for at, _word in told)
    tall = heights[len(heights) // 2]
    space = 2 * tall

    def near(one: Word, other: Word, new: Word) -> bool:
        # Strokes of a figure are read as dashes, or as words far too high.
        return (other.box.left - one.box.right < space
                and new.box.bottom - new.box.top < 1.8 * tall
                and re.fullmatch(r"[-–—_=|~]+", new.text) is None)

    while first and near(line.words[first - 1], line.words[first],
                         line.words[first - 1]):
        first -= 1
    while last + 1 < len(line.words) and near(
            line.words[last], line.words[last + 1], line.words[last + 1]):
        last += 1
    boxes = [word.box for word in line.words[first:last + 1]
             if word.box.bottom - word.box.top < 1.8 * tall]
    return Box(line.words[first].box.left, min(box.top for box in boxes),
               line.words[last].box.right, max(box.bottom for box in boxes))


def _follows(box: Box, other: Box) -> bool:
    """Whether a line stands in the same column as the other, the next to it."""
    high = max(box.bottom - box.top, other.bottom - other.top)
    return (max(box.top - other.bottom, other.top - box.bottom) < 2 * high
            and other.left - 2 * high < box.left < other.right)


def _paper_and_ink(picture: pdfocr.Greys) -> tuple[int, int]:
    """The grey most of the picture has, and the one below which is ink."""
    paper = max(range(96, 256), key=picture.pixels.count)
    return paper, max(40, paper - 70)


def _fitted(picture: pdfocr.Greys, box: tuple[float, float, float, float],
            text: Sequence[tuple[float, float, float, float]],
            others: Sequence[tuple[float, float, float, float]] = (),
            read: Sequence[tuple[float, float, float, float]] = ()
            ) -> tuple[float, float, float, float]:
    """A figure's box, which the model gave roughly, with its edges where the
    ink ends: let out where one runs through ink and drawn in over bare paper,
    which is what the ``text`` around it counts as. None of the ``others`` on
    the page is let in, nor any line that was ``read`` and stands outside."""
    wide, high = picture.width, picture.height
    ink = _ink(picture)
    walls = _parted(ink, wide, high, box, others)
    box = (max(box[0], walls[0]), max(box[1], walls[1]),
           min(box[2], walls[2]), min(box[3], walls[3]))
    full = bytes(ink)
    for one in text:
        _wipe(ink, wide, high, one)
    left, top, right, bottom = (
        max(0, int(box[0] * wide / 1000) - _PAPER),
        max(0, int(box[1] * high / 1000) - _PAPER),
        min(wide, int(box[2] * wide / 1000) + _PAPER),
        min(high, int(box[3] * high / 1000) + _PAPER))
    if right - left < 8 or bottom - top < 8:
        return box

    def row(at: int) -> int:
        return ink.count(1, at * wide + left, at * wide + right)

    # A line of text right across is where the figure ends, whatever else of it
    # tesseract did not read: there the cut is made, between ink and ink.
    ceiling, floor, middle = 0, high, (top + bottom) / 2
    for one in text:
        upper, lower = one[1] * high / 1000, one[3] * high / 1000
        level = [other for other in text
                 if min(other[3], one[3]) - max(other[1], one[1])
                 > 0.5 * (one[3] - one[1])]
        across, reached = 0.0, left * 1.0
        for other in sorted(level):
            begun, ended = (min(float(right), max(reached, side * wide / 1000))
                            for side in (other[0], other[2]))
            across, reached = across + ended - begun, ended
        if across < _ACROSS * (right - left):
            continue
        near = int(0.6 * (lower - upper)) + 1
        if upper < middle:
            ceiling = max(ceiling, next((
                at for at in range(int(lower) - 1, min(high, int(lower) + near))
                if not row(at)), 0))
        else:
            floor = min(floor, next((
                at for at in range(min(high - 1, int(upper) + 1),
                                   max(0, int(upper) - near), -1)
                if not row(at)), high))
    if floor - ceiling > 8:
        top, bottom = max(top, ceiling), min(bottom, floor)
    else:
        ceiling, floor = 0, high

    def column(at: int) -> int:
        return ink[top * wide + at:bottom * wide:wide].count(1)

    west, east = _without_columns(full, ink, wide, left, top, right, bottom)
    left, right = max(left, west), min(right, east)
    west, east = max(west, int(walls[0] * wide / 1000)), min(
        east, int(walls[2] * wide / 1000))
    ceiling = max(ceiling, int(walls[1] * high / 1000))
    floor = min(floor, int(walls[3] * high / 1000))

    reach_down, reach_across = int(_REACH * high), int(_REACH * wide)
    for one in read:
        # Its accents and the rule under it stand out of its box.
        more = 0.5 * (one[3] - one[1])
        upper, lower = one[1] - more, one[3] + more
        if one[3] <= box[1]:
            _wipe(ink, wide, high, (one[0] - more, upper, one[2] + more,
                                    min(lower, box[1])))
        elif one[1] >= box[3]:
            _wipe(ink, wide, high, (one[0] - more, max(upper, box[3]),
                                    one[2] + more, lower))
        elif one[2] <= box[0]:
            _wipe(ink, wide, high, (one[0] - more, upper,
                                    min(one[2] + more, box[0]), lower))
        elif one[0] >= box[2]:
            _wipe(ink, wide, high, (max(one[0] - more, box[2]), upper,
                                    one[2] + more, lower))
    top = _out(top, max(ceiling, top - reach_down), row, int(_APART * high))
    bottom = _out(bottom - 1, min(floor, bottom + reach_down) - 1, row,
                  int(_APART * high)) + 1
    left = _out(left, max(west, left - reach_across), column, int(_APART * wide))
    right = _out(right - 1, min(east, right + reach_across) - 1, column,
                 int(_APART * wide)) + 1
    while bottom - top > 8 and not row(top):
        top += 1
    while bottom - top > 8 and not row(bottom - 1):
        bottom -= 1
    while right - left > 8 and not column(left):
        left += 1
    while right - left > 8 and not column(right - 1):
        right -= 1
    fitted = (max(west, left - _PAPER) * 1000 / wide,
              max(ceiling, top - _PAPER) * 1000 / high,
              min(east, right + _PAPER) * 1000 / wide,
              min(floor, bottom + _PAPER) * 1000 / high)
    if (fitted[2] - fitted[0]) * (fitted[3] - fitted[1]) \
            < 0.1 * (box[2] - box[0]) * (box[3] - box[1]):
        return box
    return fitted


def _wipe(ink: bytearray, wide: int, high: int,
          box: tuple[float, float, float, float]) -> None:
    """Take the ink out of a box in thousandths of the page."""
    start, end = (min(wide, max(0, int(side * wide / 1000) + more))
                  for side, more in ((box[0], -1), (box[2], 2)))
    for at in range(max(0, int(box[1] * high / 1000) - 1),
                    min(high, int(box[3] * high / 1000) + 2)):
        ink[at * wide + start:at * wide + end] = bytes(max(0, end - start))


def _out(edge: int, limit: int, ink: Callable[[int], int], apart: int) -> int:
    """An edge let out to where the ink ends, over as much white as
    ``apart``."""
    way = 1 if limit > edge else -1
    last = edge
    for at in range(edge, limit + way, way):
        if ink(at):
            last = at
        elif abs(at - last) > apart:
            break
    return last


def _ink(picture: pdfocr.Greys) -> bytearray:
    """The picture with 1 where there is ink."""
    _paper, dark = _paper_and_ink(picture)
    return bytearray(picture.pixels.translate(
        bytes(1 if grey < dark else 0 for grey in range(256))))


def _without_columns(full: bytes, ink: bytearray, wide: int, left: int,
                     top: int, right: int, bottom: int) -> tuple[int, int]:
    """How far to the left and right the figure can reach: up to the white
    beside a column of text, which is ink in ``full`` that ``ink`` lacks."""
    parts: list[tuple[int, int, int, int]] = []
    start, last, told, left_over = -1, -1, 0, 0
    for at in range(left, right + 1):
        count = full[top * wide + at:bottom * wide:wide].count(1) if at < right else 0
        if count:
            if start < 0:
                start = at
            last = at
            told += count
            left_over += ink[top * wide + at:bottom * wide:wide].count(1)
        elif start >= 0 and (at == right or at - last > _GUTTER * wide):
            parts.append((start, last + 1, told, left_over))
            start, told, left_over = -1, 0, 0
    west, east = 0, wide
    while len(parts) > 1 and parts[0][3] < 0.5 * parts[0][2]:
        west = (parts[0][1] + parts[1][0]) // 2
        parts = parts[1:]
    while len(parts) > 1 and parts[-1][3] < 0.5 * parts[-1][2]:
        east = (parts[-2][1] + parts[-1][0]) // 2
        parts = parts[:-1]
    return west, east


def _parted(ink: bytearray, wide: int, high: int,
            box: tuple[float, float, float, float],
            others: Sequence[tuple[float, float, float, float]]
            ) -> tuple[float, float, float, float]:
    """How far a figure can reach before another begins, each way: the middle
    of the widest white between the two."""
    walls = [0.0, 0.0, 1000.0, 1000.0]
    for other in others:
        # They stand side by side, or one above the other, whichever way they
        # are further apart.
        apart = [abs(box[at] + box[at + 2] - other[at] - other[at + 2])
                 / max(1.0, box[at + 2] - box[at] + other[at + 2] - other[at])
                 for at in (0, 1)]
        way = 0 if apart[0] > apart[1] else 1
        if apart[way] < 0.3:
            continue
        one, two = (box, other) if box[way] + box[way + 2] < other[way] + other[way + 2] \
            else (other, box)
        low, upper = sorted((one[way + 2], two[way]))
        size, span = (wide, high) if way == 0 else (high, wide)
        low, upper = max(one[way], low - 20), min(two[way + 2], upper + 20)
        start, end = (int(min(one[1 - way], two[1 - way]) * span / 1000),
                      int(max(one[3 - way], two[3 - way]) * span / 1000))
        best, last = (0, 0), int(low * size / 1000)
        for at in range(last, int(upper * size / 1000) + 1):
            there = ink[start * wide + at:end * wide:wide] if way == 0 \
                else ink[at * wide + start:at * wide + end]
            if 1 in there:
                last = at + 1
            elif at + 1 - last > best[1] - best[0]:
                best = last, at + 1
        middle = (best[0] + best[1]) / 2 * 1000 / size if best[1] else (
            low + upper) / 2
        if one is box:
            walls[way + 2] = min(walls[way + 2], middle)
        else:
            walls[way] = max(walls[way], middle)
    return walls[0], walls[1], walls[2], walls[3]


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


def _blanked(text: Sequence[tuple[float, float, float, float]],
             box: tuple[float, float, float, float], dpi: float,
             size: tuple[float, float], turned: int) -> list[str]:
    """What paints out the lines of text that reach into a cut-out box."""
    wide, high = (side / 72 * dpi / 1000
                  for side in (size if turned % 180 == 0 else size[::-1]))
    drawn = [word for one in text
             if one[0] < box[2] and one[2] > box[0]
             and one[1] < box[3] and one[3] > box[1]
             for word in ("-draw", "rectangle %d,%d %d,%d" % (
                 (one[0] - box[0]) * wide - 4, (one[1] - box[1]) * high - 4,
                 (one[2] - box[0]) * wide + 4, (one[3] - box[1]) * high + 4))]
    return ["-fill", "white", *drawn] if drawn else []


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
           redrawn: bool, scale: float = 1.0) -> str:
    """What stands in the source for a figure: as wide as in the scan, and
    never more than the page holds. ``scale`` is how wide the scan's paper is
    in that of the document, so that larger paper does not blow it up."""
    if redrawn:
        return r"\drawing{figures/%s}" % figure.name
    # The text takes about three quarters of the page's width here.
    share = min(1.0, (box[2] - box[0]) / 750) * min(1.0, scale)
    return (r"\includegraphics[width=%.2f\linewidth, height=0.8\textheight, "
            r"keepaspectratio]{figures/%s}") % (
        share, figure.name)


def _sheet(environ, scanned: str) -> str:
    """The ``latexPaper`` setting's paper; ``scanned`` is what "scan" stands for."""
    told = (environ.get("latexPaper") or "").strip().lower()
    if told == "scan":
        return scanned
    return told if told in _PAGE_SIZES else _SHEET


def _font_size(environ) -> int:
    """The ``latexFontSize`` setting, in points."""
    try:
        size = int(environ.get("latexFontSize") or _SIZE)
    except ValueError:
        return _SIZE
    return size if 8 <= size <= 14 else _SIZE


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
