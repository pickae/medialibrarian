r"""The drawings of a scanned document redrawn in TikZ by a vision model.

:func:`redraw` takes the pictures cut out of the scan and, for each, has the
model draw it as vectors, typesets that, and lays the two over each other
(:func:`likeness`). A drawing LaTeX stops at goes back with the fault, one
that differs goes back with the picture of what came out beside the original,
and the best of the attempts is kept - where it is good enough: a wrong
drawing is worse than a picture of the right one. Which is good enough is
said by the overlap and by the model, asked to compare them.
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
import threading
from collections.abc import Sequence
from typing import NamedTuple

from medialib.lib import (
    console,
    imagemagick,
    latexbuild,
    latexsource,
    llmclient,
    llmroster,
    modelmeter,
    ocrengines,
    pdfocr,
    runlog,
)

__all__ = ["likeness", "redraw"]

# How often a drawing is asked for: the first time, and again for a fault or
# a difference. Of 27 drawings a 35B model got 10 right at once, 13 by the
# third time and 15 by the fourth; without reasoning 6.
_ATTEMPTS = 3
_TOKENS = 8000
_QUEUE_WAITS = 6
# The long side of the pictures the model is shown, in pixels.
_SIDE = 1000
# The least overlap (0 to 1) and the least mark of the model's (0 to 10) a
# drawing is kept with, and those it needs no second look at.
# Two drawings of different things overlap by half.
_LIKE = 0.7
_MARK = 7
_VERY_LIKE = 0.9
_TOP_MARK = 8
# The grid drawings are compared on, and how many of its cells ink may be off.
_GRID = 96
_OFF = 2

# What reads a file or runs a program from within TikZ.
_UNSAFE = re.compile(
    r"\\(?:pgfdeclareimage|pgfimage|pgfplotstableread|pgfplotstabletypeset"
    r"|tikzexternalize|pgfkeys|pgfplotsset|tikzset|pgfmathsetseed|pgfsys\w*"
    r"|pgfutil\w*|foreach\s*\\\w+\s*in\s*\\jobname)(?![A-Za-z])"
    r"|\b(?:shell|gnuplot|externalize?|raw\s+gnuplot|plot\s+file|graphics)\b"
    r"|\b(?:table|plot)\s*(?:\[[^\]]*\])?\s*\{\s*[^\s{}\\,;]+\.\w+\s*\}")

_PROMPT = r"""This image is a drawing cut out of a scanned document. Redraw it in TikZ
as close to the original as you can: the same shapes in the same places and
proportions, the same line styles (thick, dashed, dotted), arrow heads, hatching and
shading, and every label where it stands.{caption}

- First settle a coordinate system: the image is {width} cm wide and {height} cm high.
  Put the origin at its lower left corner, use cm, and read every point's coordinates
  off the image.
- Labels are LaTeX, in math mode where they are symbols: \node at (2.1, 3.4)
  {{$\vec{{v}}_A$}};
- Labels must be as large beside the drawing as in the original and cover nothing. A
  capital is 0.20 cm high in \small, the size here, 0.15 cm in \scriptsize and 0.11 cm
  in \tiny: choose for the tikzpicture with [font=\scriptsize] or the like.
- Curves: smooth points (plot [smooth] coordinates {{...}}) or Bezier curves written
  with both points: (0,0) .. controls (1,1) and (2,1) .. (3,0).
- For a plot with axes use pgfplots: an axis in the tikzpicture, sized to the image.
- The libraries angles, arrows.meta, calc, decorations.markings,
  decorations.pathmorphing, decorations.pathreplacing, intersections, patterns,
  positioning, quotes and shapes.geometric are loaded. Define no commands and load
  nothing.
- Leave out specks and stains of the scan.

Output only \begin{{tikzpicture}} ... \end{{tikzpicture}}."""

_FAULTY = r"""

Your drawing below does not typeset: {fault}
Output it put right.

"""

_DIFFERS = r"""

Image 1 is the original; image 2 is what your source below draws. Differences: {notes}
Output the source with them put right, as close to the original as you can.

"""

_COMPARE = """Image 1 is a drawing cut out of a scanned document; image 2 is the same
drawing made again. Compare them as a proofreader: shapes, where they stand to each
other, arrows and their directions, line styles, and every label. The thickness of
lines, the font, and specks of the scan do not matter.
Answer with one line "MARK n", n from 0 (a different drawing) over 7 (a reader learns
the same from it, small differences) to 10 (nothing differs), and then one line for
each difference, the worst first, saying what to change. At most six.
Labels that cover lines or each other, a missing arrow head and a wrong label are no
small differences: 5 at most."""


class _Attempt(NamedTuple):
    """A drawing that typesets: its source, its picture, how far it overlaps
    with the scan, the model's mark, and what it says differs."""

    source: str
    picture: str
    like: float
    mark: int
    notes: str

    @property
    def worth(self) -> float:
        return self.mark / 10 + self.like

    @property
    def good(self) -> bool:
        return self.mark >= _MARK and self.like >= _LIKE

    @property
    def done(self) -> bool:
        return self.mark >= _TOP_MARK and self.like >= _VERY_LIKE


def redraw(drawings: Sequence[tuple[str, str, str]], folder: str, scratch: str,
           cores: threading.BoundedSemaphore, tex: latexbuild.Engine,
           tally: modelmeter.Tally | None = None, environ=None) -> set[str]:
    """Redraw each of ``drawings`` - a name, the picture cut out at 300 dpi,
    the caption - as ``folder``/<name>.tex: the names of those that came out
    well enough. ``cores`` bounds the programs run at once."""
    reporter = console.progress()
    models, why = llmroster.optional(llmroster.DOCUMENT_TIKZ, environ)
    for llm in models:
        try:
            with llm.serving(runlog.detail, announce=False) as served:
                def one(drawing: tuple[str, str, str], served=served) -> str:
                    try:
                        return _drawn(served, *drawing, folder, scratch, cores,
                                      tex, tally)
                    finally:
                        reporter.advance()
                return set(filter(None, llmclient.at_once(
                    drawings, one, served.lanes() + 4)))
        except llmclient.RunInterruptedError:
            raise
        except llmclient.LlmError as error:
            why = str(error)
            runlog.detail("  %s: %s" % (llm.name, error))
    runlog.detail("  no drawing is redrawn: %s" % why)
    return set()


def _drawn(llm: llmclient.Llm, name: str, picture: str, caption: str,
           folder: str, scratch: str, cores: threading.BoundedSemaphore,
           tex: latexbuild.Engine, tally: modelmeter.Tally | None) -> str:
    """Redraw one: its name where that is good enough, "" where not."""
    with tempfile.TemporaryDirectory(dir=scratch) as work:
        with cores:
            original, wide, high = _prepared(picture, os.path.join(work, "original"))
        if not original:
            return ""
        prompt = _PROMPT.format(
            width="%.1f" % wide, height="%.1f" % high,
            caption=" Its caption: " + caption if caption else "")
        head = latexsource.preamble(book=False, drawings=True,
                                    fonts=tex.fonts)
        best: _Attempt | None = None
        more, images = "", [original]
        for turn in range(_ATTEMPTS):
            try:
                source = _cleaned(_ask(llm, prompt + more, images, tally))
            except llmclient.RunInterruptedError:
                raise
            except llmclient.LlmError as error:
                runlog.detail("  %s could not be redrawn: %s" % (name, error))
                break
            made = os.path.join(work, "made%d.png" % turn)
            with cores:
                fault = latexbuild.picture_of(tex, head, source, work, made) \
                    if source else latexbuild.Fault("there is no tikzpicture", 0, "")
            if fault is not None:
                more = _FAULTY.replace("{fault}", str(fault)) + source
                images = [original]
                continue
            attempt = _judged(llm, source, original, made, tally)
            if best is None or attempt.worth > best.worth:
                best = attempt
            if best.done or not best.notes:
                break
            more = _DIFFERS.replace("{notes}", "\n" + best.notes) + best.source
            images = [original, best.picture]
        said = "could not be drawn" if best is None else (
            "overlap %.2f, mark %d" % (best.like, best.mark))
        kept = best is not None and best.good
        runlog.detail("  %s %s in TikZ: %s" % (
            name, "redrawn" if kept else "stays a picture,", said))
        if best is None or not kept:
            return ""
        with open(os.path.join(folder, name + ".tex"), "w",
                  encoding="utf-8") as handle:
            handle.write(best.source + "\n")
        return name


def _ask(llm: llmclient.Llm, prompt: str, images: Sequence[str],
         tally: modelmeter.Tally | None, tokens: int = _TOKENS) -> str:
    return llm.ask("", prompt, tally, images=images, numbered=True,
                   options=ocrengines.vision_options(llm), max_tokens=tokens,
                   queue_waits=_QUEUE_WAITS)


def _cleaned(answer: str) -> str:
    """The drawing in an answer, without what it may not do; "" where there
    is none."""
    found = re.search(r"\\begin\{tikzpicture\}.*\\end\{tikzpicture\}", answer, re.S)
    if found is None:
        return ""
    text = latexsource.without_unsafe(re.sub(r"(?<!\\)%.*", "", found[0]))
    return "" if _UNSAFE.search(text) else text


def _judged(llm: llmclient.Llm, source: str, original: str, made: str,
            tally: modelmeter.Tally | None) -> _Attempt:
    """An attempt with what is to be said of it."""
    like = likeness(original, made)
    try:
        said = _ask(llm, _COMPARE, [original, made], tally, 2500)
    except llmclient.RunInterruptedError:
        raise
    except llmclient.LlmError:
        said = ""
    mark = re.search(r"MARK\D{0,5}(\d+)", said)
    notes = said[mark.end():].strip() if mark else ""
    return _Attempt(source, made, like, min(10, int(mark[1])) if mark else 0,
                    notes[:1500])


def _prepared(picture: str, stem: str) -> tuple[str, float, float]:
    """The scan's drawing as the model is shown it, and its size in cm."""
    told = _magick([picture, "-format", "%w %h", "info:"]).split()
    if len(told) != 2:
        return "", 0.0, 0.0
    wide, high = (int(side) / 300 * 2.54 for side in told)
    path = stem + ".png"
    _magick([picture, "-resize", "%dx%d>" % (_SIDE, _SIDE), path])
    return (path if os.path.isfile(path) else ""), wide, high


def likeness(one: str, other: str) -> float:
    """How far the ink of two pictures is in the same places, 0 to 1: each
    drawn in to its ink and laid over the same grid, the second moved and
    stretched a little to where it fits best, the share of either's that has
    ink of the other's beside it. A label further out or a speck moves where
    the ink ends, and with it all the rest."""
    first, second = _grid(one), _grid(other)
    if not first or not second:
        return 0.0
    wide = _beside(first)

    def laid(fit: tuple[float, float, int, int]) -> set[tuple[int, int]]:
        return {(round(x * fit[0]) + fit[2], round(y * fit[1]) + fit[3])
                for x, y in second}

    def worth(fit: tuple[float, float, int, int]) -> float:
        cells = laid(fit)
        there = len(cells & wide) / len(cells)
        back = len(first & _beside(cells)) / len(first)
        return 2 * there * back / (there + back) if there + back else 0.0

    best = (1.0, 1.0, 0, 0)
    like = worth(best)
    for step, move in ((0.08, 6), (0.04, 3), (0.02, 1)):
        going = True
        while going:
            going = False
            for at, by in ((0, step), (1, step), (2, move), (3, move)):
                for sign in (1, -1):
                    trial = list(best)
                    trial[at] += sign * by
                    if not 0.8 <= min(trial[:2]) <= max(trial[:2]) <= 1.25:
                        continue
                    fit = (trial[0], trial[1], int(trial[2]), int(trial[3]))
                    value = worth(fit)
                    if value > like + 1e-9:
                        best, like, going = fit, value, True
    return like


def _beside(cells: set[tuple[int, int]]) -> set[tuple[int, int]]:
    """The cells and those at most :data:`_OFF` away."""
    reach = range(-_OFF, _OFF + 1)
    return {(x + dx, y + dy) for x, y in cells for dx in reach for dy in reach}


def _grid(path: str) -> set[tuple[int, int]]:
    """The cells of the grid a picture has ink in, its longer side all of it."""
    made = path + ".pgm"
    _magick([path, "-background", "white", "-alpha", "remove", "-colorspace",
             "Gray", "-fuzz", "25%", "-trim", "+repage", "-filter", "Box",
             "-resize", "%dx%d" % (_GRID, _GRID), "-depth", "8", made])
    try:
        picture = pdfocr.read_picture(made)
    except (OSError, pdfocr.GaveUpError):
        return set()
    return {(at % picture.width, at // picture.width)
            for at, grey in enumerate(picture.pixels) if grey < 225}


def _magick(argv: list[str]) -> str:
    try:
        done = subprocess.run(imagemagick.convert_argv(argv), stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    except OSError:
        return ""
    return done.stdout.decode("utf-8", "replace")
