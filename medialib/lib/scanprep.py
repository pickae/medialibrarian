"""Scanned pages made ready to be read: crooked ones are put straight.

:func:`prepare` writes a copy of a PDF in which that is done. A page is turned
by a matrix in front of what it draws (:meth:`medialib.lib.pdfobjects.Document.straighten`),
so no picture is decoded, scaled or coded again, and one that needs nothing is
carried over as it is. The corners that come free get the colour of the page's
edge: with white ones on a sheet of dark paper, tesseract found no text at all.

How crooked a page is, ImageMagick's ``-deskew`` measures: it finds the angle
at which the rows of ink are sharpest. It always gives an answer, also for a
drawing, a black edge or an empty sheet, so one answer is not believed. A page
is turned only where

- tesseract can tell which way up it is, which takes print, or writing as even
  as print: pencil notes, drawings and nearly empty pages stay as they are;
- its middle is crooked, so that the edge of the sheet does not decide;
- the ink on it is straighter for it, part by part (:func:`lean`). One crooked
  stamp on a straight page does not make it so, nor do two facing pages that
  each lean their own way;
- the page measures straighter once it is turned.
"""

from __future__ import annotations

import os
import re
import statistics
import subprocess
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import NamedTuple, TypeVar

from medialib.lib import (
    enums,
    imagemagick,
    llmclient,
    pdfobjects,
    pdfocr,
    runcontext,
    runlog,
    settings,
    toolcapture,
    tooldeps,
)

__all__ = ["STEPS", "STEPS_VARIABLE", "Part", "Prepared", "Report", "lean",
           "prepare", "steps_wanted"]

STEPS_VARIABLE = "documentScanPrep"
STEPS = ("straighten",)

# The least and the most a page is turned, in degrees. Up to the least,
# tesseract reads as well as on a straight page.
_LEAST = 0.3
_MOST = 10.0
# The most that may be left of how crooked the parts of a page are, as a share.
# Of 304 pages of old scans, those whose lines all lean one way came out at
# 0.02 to 0.6, and those that should stay at 0.68 and more: a cover with
# crooked stamps, a page with one crooked line, facing pages that lean apart.
_LEFT_OVER = 0.65
# ``-deskew`` sees no more than 7.1 degrees, so a page that leans further is
# turned in steps, each measured.
_ROUNDS = 3

# How far apart red, green and blue may be, of 255, to pass for a grey, so that
# a PDF without colour gets none.
_GREY = 4

# What is measured: the page at 100 dpi, in black and white against its
# neighbourhood so that dark paper and shadows do not count as ink; its middle,
# and six parts. At 150 dpi it took two and a half times as long for 0.05
# degrees.
_SCALE = "%.3f%%" % (100 * 100 / pdfocr.DPI)
_INK = ("-negate", "-lat", "17x17+12%", "-negate")
_DESKEW = ("+repage", "-deskew", "40%", ")")
_PARTS = (
    "-background", "white", "-gravity", "center",
    "(", "-clone", "0", "-crop", "80%x80%+0+0", *_DESKEW,
    "(", "-clone", "0", "-crop", "84%x84%+0+0", "+repage", "+gravity",
    "-crop", "2x3@", *_DESKEW)

R = TypeVar("R")


class Part(NamedTuple):
    """A part of a page: how far clockwise it is to be turned to be straight,
    in degrees, and how much of it is ink, from 0 to 1."""

    degrees: float
    ink: float


@dataclass(frozen=True)
class Report:
    """What was done, by page number: how far each page was straightened,
    clockwise in degrees, and how far each page that was looked at still has to
    be turned clockwise to stand upright."""

    straightened: Mapping[int, float] = field(default_factory=dict)
    turned: Mapping[int, int] = field(default_factory=dict)

    def __str__(self) -> str:
        return "%d page(s) straightened" % len(self.straightened) \
            if self.straightened else ""


class Prepared(NamedTuple):
    """The PDF to go on with, and what was done to it."""

    path: str
    report: Report


def steps_wanted() -> tuple[str, ...]:
    """The steps the ``documentScanPrep`` setting names."""
    named = map(enums.shell_lower,
                settings.value(STEPS_VARIABLE).replace(",", " ").split())
    return tuple(one for one in named if one in STEPS)


def prepare(src: str, scratch: str, steps: Collection[str],
            log: Callable[[str], None] = runlog.log) -> Prepared:
    """The PDF ``src`` with ``steps``, of :data:`STEPS`, done to its pages that
    are only pictures: a copy in the folder ``scratch``, or ``src`` itself where
    nothing needs doing. ``src`` is never changed."""
    if "straighten" not in steps or pdfocr.is_signed(src):
        return Prepared(src, Report())
    if not tooldeps.tool_present(imagemagick.CONVERT_SPEC):
        runlog.detail("  ImageMagick not installed, crooked pages stay so")
        return Prepared(src, Report())
    numbers = pdfocr.pages_to_read(src)
    if not numbers:
        return Prepared(src, Report())
    folder = os.path.join(scratch, "prepared")
    try:
        os.makedirs(folder, exist_ok=True)
        return _Straightening(src, folder).done(numbers)
    except llmclient.RunInterruptedError:
        pass
    except (pdfobjects.PdfError, OSError) as error:
        log("  the pages of %s could not be straightened: %s"
            % (os.path.basename(src), error))
    return Prepared(src, Report())


class _Straightening:
    """The crooked pages of one PDF, turned until they measure straight."""

    def __init__(self, src: str, folder: str) -> None:
        self.src = src
        self.folder = folder
        self.dest = os.path.join(folder, os.path.basename(src))
        # How far each page must be turned to stand upright, as far as
        # tesseract can tell.
        self.facing: dict[int, int] = {}
        # The colour of the edge of each page that is turned.
        self.edges: dict[int, tuple[float, ...]] = {}

    def done(self, numbers: Sequence[int]) -> Prepared:
        document = pdfobjects.Document(self.src)
        # What is laid over a page - a note, a link, a field - would not turn
        # with it.
        bare = [number for number in numbers if not document.resolved(
            document.page_values(document.pages[number - 1]).get("/Annots"))]
        left = {number: degrees for number, degrees in
                self._each(bare, self._look).items() if degrees}
        self.edges = self._each(list(left), lambda number: _edge(
            self.src, number, os.path.join(self.folder, "edge%d" % number)))
        turns: dict[int, float] = {}
        written: dict[int, float] = {}
        for _round in range(_ROUNDS):
            if not left:
                break
            tried = {number: turns.get(number, 0.0) + degrees
                     for number, degrees in left.items()}
            tried = {number: degrees for number, degrees in tried.items()
                     if abs(degrees) <= _MOST}
            written = {**turns, **tried}
            self._write(written)
            measured = self._each(list(tried), self._still)
            better = {number: degrees for number, degrees in measured.items()
                      if degrees is not None
                      and abs(degrees) < abs(left[number])}
            turns.update((number, tried[number]) for number in better)
            left = {number: degrees for number, degrees in better.items()
                    if abs(degrees) >= _LEAST}
        if turns and turns != written:
            # The last file has turns in it that did not help.
            self._write(turns)
        for number, degrees in sorted(turns.items()):
            runlog.detail("  page %d straightened by %.2f degrees"
                          % (number, degrees))
        return Prepared(self.dest if turns else self.src,
                        Report(turns, self.facing))

    def _write(self, turns: Mapping[int, float]) -> None:
        document = pdfobjects.Document(self.src)
        for number, degrees in turns.items():
            document.straighten(number, degrees, self.edges[number])
        document.write(self.dest)

    def _each(self, numbers: Sequence[int],
              one: Callable[[int], R]) -> dict[int, R]:
        def unless_stopped(number: int) -> R:
            if runcontext.interrupted():
                raise llmclient.RunInterruptedError("the run was interrupted")
            return one(number)
        return dict(zip(numbers, llmclient.at_once(
            numbers, unless_stopped, runlog.jobs_per_core()), strict=True))

    def _look(self, number: int) -> float | None:
        """How far a page is to be turned to be straight; None to leave it."""
        path = self._drawn(self.src, number)
        if not path:
            return None
        try:
            facing = pdfocr.facing(path)
            self.facing[number] = facing or 0
            return None if facing is None else lean(_measured(path, facing))
        finally:
            os.remove(path)

    def _still(self, number: int) -> float | None:
        """How far a page that was turned is from straight."""
        path = self._drawn(self.dest, number)
        if not path:
            return None
        try:
            measured = _measured(path, self.facing[number])
            return measured[0].degrees if measured else None
        finally:
            os.remove(path)

    def _drawn(self, src: str, number: int) -> str:
        """The page's picture as it lies in the PDF, "" where there is none."""
        try:
            return pdfocr.draw_upright(
                src, number, os.path.join(self.folder, "page%d" % number), 0)[0]
        except pdfocr.GaveUpError:
            return ""


def _edge(src: str, number: int, stem: str) -> tuple[float, ...]:
    """The usual colour along the edge of a page, as red, green and blue or as
    one grey, from 0 to 1; nothing where it cannot be told."""
    toolcapture.watched(
        ["pdftoppm", "-scale-to", "100", "-cropbox", "-f", str(number),
         "-singlefile", "--", src, stem], announce=False,
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
    try:
        with open(stem + ".ppm", "rb") as handle:
            data = handle.read()
        os.remove(stem + ".ppm")
    except OSError:
        return ()
    header = re.match(rb"P6\s+(\d+)\s+(\d+)\s+255\s", data)
    if header is None:
        return ()
    width, height, pixels = int(header[1]), int(header[2]), data[header.end():]
    edge = [pixels[3 * (row * width + column):][:3] for row in range(height)
            for column in (range(width) if row in (0, height - 1)
                           else (0, width - 1))]
    usual = [statistics.median_low(shades) for shades in zip(*edge, strict=True)]
    if max(usual) - min(usual) <= _GREY:
        usual = usual[1:2]
    return tuple(round(shade / 255, 3) for shade in usual)


def _measured(path: str, facing: int) -> list[Part]:
    """How far the picture in ``path``, once turned ``facing`` degrees clockwise,
    is from straight: its middle, then its six parts. Nothing where it cannot
    be measured."""
    done = toolcapture.watched(
        imagemagick.convert_argv(
            [path, *(["-rotate", str(facing)] if facing else []),
             "-resize", _SCALE, *_INK, *_PARTS, "-delete", "0",
             "-format", "%[deskew:angle] %[fx:1-mean]\n", "info:"]),
        announce=False, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)
    if done.returncode != 0:
        return []
    try:
        told = [Part(*map(float, line.split())) for line in
                (done.stdout or b"").decode("ascii", "replace").splitlines()]
    except (TypeError, ValueError):
        return []
    return told if len(told) == 7 else []


def lean(measured: Sequence[Part]) -> float | None:
    """How far a page is to be turned clockwise to be straight, in degrees, by
    its middle and then its parts; None where it is straight or they do not
    tell. Each part counts for the ink on it: an empty one can come out at any
    angle."""
    if not measured:
        return None
    (degrees, _ink), *parts = measured
    if not _LEAST <= abs(degrees) <= _MOST:
        return None
    before = sum(part.ink * abs(part.degrees) for part in parts)
    after = sum(part.ink * abs(part.degrees - degrees) for part in parts)
    return degrees if before > 0 and after <= _LEFT_OVER * before else None
