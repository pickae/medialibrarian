"""Scanned pages made ready to be read: specks are covered, a sheet that shows
two facing pages becomes two, and crooked pages are put straight.

:func:`prepare` writes a copy of a PDF in which that is done. Which marks are
specks, and what goes over them, is :mod:`medialib.lib.scanclean`'s. Of a sheet, each
of the two pages shows its half of the picture, which is stored once. Which
sheets are cut, and where, :mod:`medialib.lib.scansheets` decides, for the
document as a whole. This comes first, as facing pages can each lean their own
way.

A page is turned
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
from dataclasses import dataclass, field, replace
from typing import NamedTuple, TypeVar

from medialib.lib import (
    console,
    enums,
    imagemagick,
    llmclient,
    pagedirt,
    pdfobjects,
    pdfocr,
    pdfpages,
    runcontext,
    runlog,
    scanclean,
    scansheets,
    settings,
    toolcapture,
    tooldeps,
)

__all__ = ["PAPER_STEPS_VARIABLE", "STEPS", "STEPS_VARIABLE", "Judge", "Part",
           "Prepared", "Report", "crop_wanted", "lean", "prepare", "steps_wanted"]

# What is done to the documents a user converts, and to the papers of a library,
# whose page numbers others may refer to.
STEPS_VARIABLE = "documentScanPrep"
PAPER_STEPS_VARIABLE = "paperScanPrep"
STEPS = ("clean", "split", "straighten")
# Done as a document is written, by medialib.lib.scancrop.
CROP = "crop"

# Says of pictures of sheets, given a folder for its files, which of them show
# two facing pages.
Judge = Callable[[Sequence[str], str], Sequence[bool]]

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

# The resolution that a page's colours are taken at, for what goes over a speck.
_COLOUR_DPI = "36"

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
    """What was done: how many specks were covered on how many pages, which
    sheets were split in two and, by the number the page has now, how far each
    was straightened, clockwise in degrees, and how far each that was looked at
    still has to be turned clockwise to stand upright."""

    straightened: Mapping[int, float] = field(default_factory=dict)
    turned: Mapping[int, int] = field(default_factory=dict)
    split: tuple[int, ...] = ()
    specks: int = 0
    cleaned: int = 0

    def __str__(self) -> str:
        said = []
        if self.specks:
            said.append("%d speck(s) removed from %d page(s)"
                        % (self.specks, self.cleaned))
        if self.split:
            said.append("%d sheet(s) split into %d pages"
                        % (len(self.split), 2 * len(self.split)))
        if self.straightened:
            said.append("%d page(s) straightened" % len(self.straightened))
        return ", ".join(said)

    def sheets(self, pages: int) -> list[int]:
        """The number of the sheet that each of the ``pages`` there are now came
        from."""
        return [sheet for sheet in range(1, pages - len(self.split) + 1)
                for _half in range(2 if sheet in self.split else 1)]

    def without(self, gone: Collection[int]) -> Report:
        """The same once the pages ``gone`` are taken out, by the numbers the
        others then have."""
        def left(told: Mapping[int, R]) -> dict[int, R]:
            return {number - sum(one < number for one in gone): value
                    for number, value in told.items() if number not in gone}
        return replace(self, straightened=left(self.straightened),
                       turned=left(self.turned))


class Prepared(NamedTuple):
    """The PDF to go on with, and what was done to it."""

    path: str
    report: Report


class _Look(NamedTuple):
    """What a page looks like: how far it must be turned clockwise to stand
    upright, None where tesseract cannot tell; how far it is to be turned to be
    straight, None to leave it; what tells whether it is two pages; and its
    specks, as they lie once it stands upright."""

    facing: int | None
    lean: float | None
    sheet: scansheets.Sheet | None
    specks: Sequence[pagedirt.Mark] = ()


def crop_wanted() -> bool:
    """Whether the setting for documents asks for their crop."""
    return CROP in map(enums.shell_lower,
                       settings.value(STEPS_VARIABLE).replace(",", " ").split())


def steps_wanted(variable: str = STEPS_VARIABLE) -> tuple[str, ...]:
    """The steps the setting ``variable`` names."""
    named = map(enums.shell_lower,
                settings.value(variable).replace(",", " ").split())
    return tuple(one for one in named if one in STEPS)


def prepare(src: str, scratch: str, steps: Collection[str],
            log: Callable[[str], None] = runlog.log,
            judge: Judge | None = None) -> Prepared:
    """The PDF ``src`` with ``steps``, of :data:`STEPS`, done to its pages that
    are only pictures: a copy in the folder ``scratch``, or ``src`` itself where
    nothing needs doing. ``src`` is never changed. ``judge`` is asked of sheets
    that nothing else can tell of whether they are two pages."""
    if not set(steps) & set(STEPS) or pdfocr.is_signed(src):
        return Prepared(src, Report())
    if not tooldeps.tool_present(imagemagick.CONVERT_SPEC):
        runlog.detail("  ImageMagick not installed, the pages stay as they are")
        return Prepared(src, Report())
    numbers = pdfocr.pages_to_read(src)
    if not numbers:
        return Prepared(src, Report())
    folder = os.path.join(scratch, "prepared")
    try:
        os.makedirs(folder, exist_ok=True)
        return _Preparing(src, folder, steps, judge).done(numbers)
    except llmclient.RunInterruptedError:
        pass
    except (pdfobjects.PdfError, OSError) as error:
        log("  the pages of %s could not be made ready: %s"
            % (os.path.basename(src), error))
    return Prepared(src, Report())


class _Preparing:
    """The pages of one PDF, split and then turned until they measure
    straight."""

    def __init__(self, src: str, folder: str, steps: Collection[str],
                 judge: Judge | None) -> None:
        self.src = self.original = src
        self.folder = folder
        self.steps = steps
        self.judge = judge
        self.dest = os.path.join(folder, os.path.basename(src))
        # How far each page must be turned to stand upright, as far as
        # tesseract can tell.
        self.facing: dict[int, int] = {}
        # How wide each page is against its height, while sheets are looked for.
        self.shapes: dict[int, float] = {}
        # The colour of the edge of each page that is turned.
        self.edges: dict[int, tuple[float, ...]] = {}
        self.languages = pdfocr.languages_told(os.environ) \
            if "clean" in steps else ""
        self.progress = console.progress()

    def done(self, numbers: Sequence[int]) -> Prepared:
        document = pdfobjects.Document(self.src)
        # What is laid over a page - a note, a link, a field - would not turn
        # with it.
        bare = [number for number in numbers if not document.resolved(
            document.page_values(document.pages[number - 1]).get("/Annots"))]
        self.shapes = {number: (page.crop[2] - page.crop[0])
                       / (page.crop[3] - page.crop[1]) if page.turned % 180 == 0
                       else (page.crop[3] - page.crop[1])
                       / (page.crop[2] - page.crop[0])
                       for number, page in enumerate(document.pages, 1)}
        if bare:
            self.progress.phase("preparing scan", len(bare),
                                detail="%d page(s)" % len(bare))
        looks = self._each(bare, self._look)
        dirty = {number: look for number, look in looks.items() if look.specks}
        if dirty:
            self.progress.phase("cleaning specks", len(dirty),
                                detail="%d page(s)" % len(dirty))
            document = self._cleaned(document, dirty)
        looks = _righted(looks)
        cuts = self._cuts(document, looks) if "split" in self.steps else {}
        if cuts:
            self.progress.phase("splitting sheets",
                                detail="%d sheet(s)" % len(cuts))
            looks = self._split(document, cuts, looks)
        self.facing = {number: look.facing or 0 for number, look in looks.items()}
        leaning = ({number: look.lean for number, look in looks.items()
                    if look.lean} if "straighten" in self.steps else {})
        if leaning:
            self.progress.phase("straightening", len(leaning),
                                detail="%d page(s)" % len(leaning))
        turns = self._straightened(leaning)
        return Prepared(self.dest if turns else self.src,
                        Report(turns, self.facing, tuple(sorted(cuts)),
                               sum(len(look.specks) for look in dirty.values()),
                               len(dirty)))

    def _cleaned(self, document: pdfobjects.Document,
                 dirty: Mapping[int, _Look]) -> pdfobjects.Document:
        """The PDF with the specks covered, which the rest goes on with."""
        colours = self._each(list(dirty), lambda number: _drawn_small(
            self.src, number, os.path.join(self.folder, "colours%d" % number),
            "-r", _COLOUR_DPI))
        for number, look in dirty.items():
            shown = colours[number]
            if shown is None:
                raise pdfobjects.PdfError("page %d could not be drawn" % number)
            scanclean.cover(document, number, look.specks, look.facing or 0, shown)
            self.progress.advance()
            runlog.detail("  page %d: %d speck(s) removed"
                          % (number, len(look.specks)))
        folder = os.path.join(self.folder, "clean")
        os.makedirs(folder, exist_ok=True)
        self.src = os.path.join(folder, os.path.basename(self.src))
        document.write(self.src)
        return pdfobjects.Document(self.src)

    def _cuts(self, document: pdfobjects.Document,
              looks: Mapping[int, _Look]) -> dict[int, pdfpages.Cut]:
        """Where to cut which of the pages that were looked at."""
        def turned(number: int) -> int:
            return looks[number].facing or 0

        def drawn(some: Sequence[int]) -> dict[int, str]:
            return {number: path for number, path in self._each(
                some, lambda number: self._drawn(self.src, number)).items() if path}

        def numbered(some: Sequence[int]) -> list[int]:
            def told(number: int) -> bool:
                path = self._drawn(self.src, number)
                if not path:
                    return False
                try:
                    return scansheets.numbered(
                        path, turned(number), sum(sheets[number].band) / 2)
                finally:
                    os.remove(path)
            return [number for number, two in self._each(some, told).items() if two]

        def judged(some: Sequence[int]) -> list[int]:
            pictures = drawn(some)
            for number, path in pictures.items():
                if turned(number):
                    pdfocr.turn_file(path, turned(number))
            try:
                said = self.judge(list(pictures.values()), self.folder) \
                    if self.judge else []
                return [number for number, two in
                        zip(pictures, said, strict=False) if two]
            finally:
                for path in pictures.values():
                    os.remove(path)

        sheets = {number: look.sheet for number, look in looks.items()
                  if look.sheet and pdfpages.can_split(document, number)}
        found = scansheets.cuts(sheets, numbered,
                                *([judged] if self.judge else []))
        whole = sum(sheet.printed_twice for number, sheet in sheets.items()
                    if number not in found)
        if whole:
            runlog.detail("  %d sheet(s) could be two pages, and stay whole as "
                          "that is not sure" % whole)
        return {number: pdfpages.Cut(at, turned(number))
                for number, at in found.items()}

    def _split(self, document: pdfobjects.Document,
               cuts: Mapping[int, pdfpages.Cut],
               looks: Mapping[int, _Look]) -> dict[int, _Look]:
        """Split the pages, and say what those there are now look like."""
        folder = os.path.join(self.folder, "split")
        os.makedirs(folder, exist_ok=True)
        pdfpages.split(document, cuts)
        dest = os.path.join(folder, os.path.basename(self.src))
        document.write(dest)
        self.src = dest
        self.shapes = {}
        now: dict[int, _Look] = {}
        halves: dict[int, int] = {}
        behind = 0
        for number in range(1, len(document.pages) - len(cuts) + 1):
            if number in cuts:
                halves.update({number + behind + at: cuts[number].turned
                               for at in (0, 1)})
                behind += 1
            elif number in looks:
                now[number + behind] = looks[number]
        if "straighten" in self.steps:
            now.update(self._each(list(halves), self._look))
        # Print on a half can be too little to tell which way up it is.
        now.update({number: _Look(turned, now[number].lean
                                  if number in now
                                  and now[number].facing == turned else None, None)
                    for number, turned in halves.items()})
        return dict(sorted(now.items()))

    def _straightened(self, left: dict[int, float]) -> dict[int, float]:
        """Turn the pages, each as far as it is from straight, and say how far
        each was turned in the end."""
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
        return turns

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

    def _look(self, number: int) -> _Look:
        path = self._drawn(self.src, number)
        if not path:
            return _Look(None, None, None)
        try:
            facing = pdfocr.facing(path)
            shape = self.shapes.get(number, 0.0)
            if (facing or 0) % 180 and shape:
                shape = 1 / shape
            return _Look(
                facing,
                lean(_measured(path, facing)) if facing is not None
                and "straighten" in self.steps else None,
                scansheets.measured(path, facing or 0, shape)
                if "split" in self.steps and scansheets.looks_wide(shape)
                else None,
                # A half of a sheet was cleaned with it.
                self._specks(path, facing or 0) if self.languages
                and self.src == self.original else ())
        finally:
            os.remove(path)
            self.progress.advance()

    def _specks(self, path: str, facing: int) -> list[pagedirt.Mark]:
        if facing:
            pdfocr.turn_file(path, facing)
        return scanclean.specks(path, self.languages)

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


def _righted(looks: Mapping[int, _Look]) -> dict[int, _Look]:
    """``looks``, with the few sheets that seem to stand upside down against the
    rest of the document the way the rest is. Two pages at once are more than
    tesseract can always tell the top of, and cut the wrong way up they would
    change places."""
    told = [look.facing for look in looks.values() if look.facing is not None]
    if not told:
        return dict(looks)
    usual = statistics.mode(told)
    over = {number: look for number, look in looks.items()
            if look.sheet and look.facing == (usual + 180) % 360}
    if 4 * len(over) > len(told):
        return dict(looks)
    return {**looks, **{number: _Look(usual, look.lean, look.sheet.turned_over())
                        for number, look in over.items() if look.sheet}}


def _drawn_small(src: str, number: int, stem: str,
                 *size: str) -> scanclean.Colours | None:
    """A page in colour, as small as poppler's options ``size`` say."""
    toolcapture.watched(
        ["pdftoppm", *size, "-cropbox", "-f", str(number),
         "-singlefile", "--", src, stem], announce=False,
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
    try:
        with open(stem + ".ppm", "rb") as handle:
            data = handle.read()
        os.remove(stem + ".ppm")
    except OSError:
        return None
    header = re.match(rb"P6\s+(\d+)\s+(\d+)\s+255\s", data)
    return scanclean.Colours(int(header[1]), int(header[2]),
                             data[header.end():]) if header else None


def _edge(src: str, number: int, stem: str) -> tuple[float, ...]:
    """The usual colour along the edge of a page, as red, green and blue or as
    one grey, from 0 to 1; nothing where it cannot be told."""
    shown = _drawn_small(src, number, stem, "-scale-to", "100")
    if shown is None:
        return ()
    width, height, pixels = shown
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
