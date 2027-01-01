"""A searchable text layer for the pages of any PDF that are only pictures.

:func:`add_text_layer` writes a copy of a PDF whose scanned pages can be
searched, selected and copied from. It looks the same: the text is laid over
the pages unseen (:mod:`medialib.lib.pdftextlayer`), a page scanned sideways
or upside down is turned, and a page that has text already is left as it is.
With the text known the copy gets the rest of what a digital PDF has, as far as
``pdfOcrExtras`` asks for it: bookmarks, links, page numbers and the structure
a screen reader goes by (:mod:`medialib.lib.pdfstructure`), and the claim to
PDF/A and PDF/UA where it holds (:mod:`medialib.lib.pdfarchive`). Its pictures
are stored as ``pdfOcrPictures`` says (:mod:`medialib.lib.pdfpictures`).

Reading a page takes two things, where each word stands and what it says. The
engines are tried in the order of :mod:`medialib.lib.ocrengines`, or of the
``pdfOcrEngines`` setting, each reading the whole PDF and the next one where
it fails:

1. ``vision``: tesseract finds the lines and a vision model of the roster's
   ``pdf-ocr`` task reads them, so each does what it is better at. A line's
   picture is all the model sees of the page, so it cannot put text in the
   wrong place. The lines of all pages go into full batches, as many at once
   as the model takes, while tesseract still works on later pages. An answer
   far from what a confident tesseract read is asked for again alone, as an
   answer can slip to the neighbouring line, and a line the model cannot read
   keeps tesseract's text.
2. ``paddle`` on the GPU, which finds and reads the lines itself.
3. ``tesseract`` alone, on the CPU.
4. ``paddle`` on the CPU, slow, where there is no tesseract.

Measured on three pages of a two-column newsletter transcribed by hand, letters
wrong in the finished PDF, case aside: the vision engine 0.3 to 0.4%, paddle
0.4 to 0.6%, tesseract 1.1%. Having the model then correct the whole text
without the pictures did not help: 0.8% where it was 0.6%, as it also improved
on what the author wrote.
"""

from __future__ import annotations

import contextlib
import difflib
import json
import mmap
import os
import re
import statistics
import struct
import subprocess
import tempfile
import unicodedata
import zlib
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from typing import NamedTuple, TypeVar

from medialib.lib import (
    booklanguage,
    console,
    enums,
    gpu,
    headinglook,
    imagemagick,
    instructions,
    llmbatch,
    llmclient,
    llmroster,
    modelmeter,
    ocrengines,
    pdfarchive,
    pdfobjects,
    pdfpictures,
    pdfprobe,
    pdfstructure,
    pdftextlayer,
    resolutionlimit,
    runcontext,
    runlog,
    scancrop,
    settings,
    toolcapture,
    tooldeps,
)
from medialib.lib import languages as languages_
from medialib.lib.pdftextlayer import Box, Line, Page, Word

__all__ = ["DPI", "Found", "GaveUpError", "Greys", "draw_upright", "facing",
           "is_signed", "languages_told", "lines_on", "read_picture", "turned_picture",
           "words_on", "write_png", "ENGINES_VARIABLE", "EXTRAS", "EXTRAS_VARIABLE",
           "LANGUAGES_VARIABLE", "PICTURES_VARIABLE", "add_text_layer",
           "extras_wanted", "missing_tools", "pages_to_read"]

ENGINES_VARIABLE = "pdfOcrEngines"
LANGUAGES_VARIABLE = "pdfOcrLanguages"
EXTRAS_VARIABLE = "pdfOcrExtras"
PICTURES_VARIABLE = "pdfOcrPictures"

# What is added beside the text, worked out from it.
EXTRAS = ("bookmarks", "links", "pagenumbers", "tags", "archive")

# What the pages are drawn at: the resolution tesseract is trained on.
DPI = 300

# A page drawn over by a picture counts as unread with fewer letters than
# this: a repository's stamp on a scan is not its text.
_LETTERS_A_PAGE = 100
_PICTURED = 0.8

# How many pages one start of paddle reads: loading its models takes seconds,
# and the pages' pictures wait in the scratch folder meanwhile.
_PADDLE_PAGES = 40
# The least paddle must be sure of a line.
_PADDLE_SCORE = 0.5

# tesseract's confidence, in percent: the least its reading of a line counts
# for where the model saw no text, the least a model's answer is checked
# against, and the least it is preferred at to a wholly different answer.
_WORTH_KEEPING = 60.0
_WORTH_CHECKING = 70.0
_CONFIDENT = 85.0
# How alike the two readings must be (1 is the same) for the answer to stand
# unchecked, and to be the same line at all.
_ALIKE = 0.75
_SAME_LINE = 0.4

# A line's picture: the paper left around it, as a share of its height and in
# pixels at least, and the least height a vision model is shown.
_MARGIN = 0.25
_MARGIN_PIXELS = 6
_LEAST_HEIGHT = 64

# How many line-heights of nothing part two lines that tesseract took for one,
# and what a page number at the end of one looks like.
_APART = 3.0
# How far apart, in line-heights, words stand at least where a gutter between
# columns may run through: a space is about a third.
_GUTTER = 0.6
# How dark ink is at least, between the paper (0) and the darkest (1).
_INKED = 0.4
_RULE = re.compile(r"[|¦│┃]+")
_BARE = re.compile(r"[\d\s\-–—,./]+")

# The least a photo or figure takes up of its page, to be described, and the
# longest side a model is shown of it.
_SHOWN = 0.015
_SHOWN_SIDE = 1000
_SHOWN_TOKENS = 160

# How sure tesseract must be of which way is up for a page to be turned: its
# own measure, about 1 where it guesses and 5 and more where it can tell.
_SURE_OF_UP = 3.0

# The most a line's answer may run to, in tokens.
_LINE_TOKENS = 200
# How many times a local server's full queue is waited out.
_QUEUE_WAITS = 6

_Told = TypeVar("_Told")

_CHINESE = re.compile("[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")

# What tesseract reads in a smudge seldom holds.
_A_WORD = re.compile(r"[^\W\d_]{3}|\d{2}")

# An answer longer than this many letters for each line-height of width is not
# what is printed there: print runs to about three.
_LETTERS_A_SQUARE = 6

# What a model says of a picture without text. Told to say nothing, it
# describes the picture instead.
_NOTHING = "<none>"
_RULES = ("exactly as it appears: the same spelling, punctuation, "
          "capitalization, accents, quotation marks and end-of-line hyphens. "
          "Do not correct, translate or complete anything")
_ALONE_PROMPT = ("This image is one line of printed text. Transcribe it "
                 + _RULES + ". Output the text alone, on one line. If there "
                 "is no printed text (a logo, a photo, handwriting), output "
                 "exactly: " + _NOTHING)
# Numbered lines and not a JSON array: of the same 154 requests of up to 16
# lines, a 35B-A3B model answered 27 with an empty or a short array, and none
# with lines missing here.
_GROUP_PROMPT = ("Each of these {count} images is one line of printed text. "
                 "Transcribe each " + _RULES + ", and carry no text from one "
                 "image to another. Answer with exactly {count} lines, in "
                 "image order, each starting with the image number and a bar, "
                 "like:\n1|text of image 1\n2|text of image 2\nIf an image "
                 "has no printed text (a logo, a photo, handwriting), write "
                 + _NOTHING + " as its text.")


_HEADINGS_PROMPT = (
    "These lines of a scanned document may be headings. Each is given as: "
    "number|height, 1.0 being the usual line|page|text. Say which of them "
    "are headings of the document: its title, its chapters, articles, "
    "sections and subsections. Not a heading: a sentence of the text, a "
    "caption, a line of a table, a list, a reference or an address, an "
    "author's name, a date, the document's running head. A heading over "
    "several lines has each of its lines given. Answer with one line for "
    "each heading, its number and its level, 1 for the highest, like:\n"
    "4|1\n9|2\nIf there is none, answer: 0|0\n\n")
_PICTURE_PROMPT = (
    "This picture is cut from a page of a document. Say in one sentence{language} "
    "what it shows, for a reader who cannot see it: for a chart or diagram, "
    "what it is of and what it shows; for a photo, the scene. Name nobody. "
    "Output the sentence alone. If there is nothing but text, an ornament or "
    "an empty area, output exactly: " + _NOTHING)


class Found(NamedTuple):
    """A line as tesseract found it: its place, its words, and how sure it is
    of them in percent. Without words, it is a place that looks like a line."""

    box: Box
    words: list[Word]
    confidence: float

    @property
    def text(self) -> str:
        return " ".join(word.text for word in self.words)


class Greys(NamedTuple):
    """A page drawn in greys, a byte a pixel."""

    width: int
    height: int
    pixels: bytes


L = TypeVar("L", Line, Found)


class GaveUpError(Exception):
    """An engine cannot read this PDF; the message says why."""


def extras_wanted(environ=None) -> tuple[str, ...]:
    """What :data:`EXTRAS` the ``pdfOcrExtras`` setting asks for, or all of
    them where it is unset."""
    environ = os.environ if environ is None else environ
    named = (environ.get(EXTRAS_VARIABLE) or "").replace(",", " ").split()
    return tuple(one for one in map(enums.shell_lower, named)
                 if one in EXTRAS) if named else EXTRAS


def missing_tools() -> list[str]:
    """What has to be installed before :func:`add_text_layer` can work: the
    tools it always needs, and ``tesseract`` where there is no OCR engine."""
    missing = [tool for tool in ("pdfinfo", "pdfimages", "pdffonts",
                                 "pdftotext", "pdftoppm", "qpdf")
               if not tooldeps.tool_present(tool)]
    if not any(map(tooldeps.tool_present, ("tesseract", "paddleocr"))):
        missing.append("tesseract")
    return missing


def add_text_layer(src: str, dest: str, *, languages: str = "", title: str = "",
                   pictures: str = "",
                   limit: resolutionlimit.Limit = resolutionlimit.NONE,
                   extras: Collection[str] | None = None,
                   turned: Mapping[int, int] | None = None,
                   slanted: Collection[int] = (),
                   crop: scancrop.Crop | None = None,
                   log: Callable[[str], None] = runlog.log,
                   environ=None) -> str:
    """Write ``src`` to ``dest`` with a text layer on its pages that have no
    text: the name of the engine that read them, or "" - and nothing at
    ``dest`` - where there was nothing to read or none could.

    ``languages`` are tesseract's names for the languages the text may be in,
    joined by ``+``; without it the ``pdfOcrLanguages`` setting's, or every
    one tesseract has data for. A model and paddle need no telling. ``title``
    is the document's, where it is known.

    ``extras`` are what is added beside the text, of :data:`EXTRAS`; without
    it the ``pdfOcrExtras`` setting's, or all. ``pictures`` is how the scans
    are stored, one of :data:`medialib.lib.pdfpictures.WAYS`; without it the
    ``pdfOcrPictures`` setting's. Those finer than ``limit`` allows are
    scaled down to it, once they are read.

    ``turned`` is how far pages must be turned clockwise to stand upright, by
    number, where that is known; the others are looked at. ``slanted`` are the
    pages whose picture the PDF turns by a few degrees. ``crop`` hides the
    paper around the print of the pages that are read.

    ``dest``'s folder holds the pages' pictures while they are read. A vision
    model is asked only under -A."""
    environ = os.environ if environ is None else environ
    name = os.path.basename(src)
    if is_signed(src):
        log("  %s is digitally signed, which a text layer would break, so it "
            "is left as it is" % name)
        return ""
    numbers = pages_to_read(src)
    if not numbers:
        log("  %s has no page without text" % name)
        return ""
    if extras is None:
        extras = extras_wanted(environ)
    with tempfile.TemporaryDirectory(dir=os.path.dirname(dest) or ".") as folder:
        scan = _Scan(src, folder, numbers,
                     languages or languages_told(environ), log, environ)
        scan.turned.update(turned or {})
        scan.slanted = slanted
        scan.crop = crop
        try:
            said, pages = scan.read_by_the_first(ocrengines.order(
                ENGINES_VARIABLE, llmroster.PDF_OCR, environ))
            if not pages:
                return ""
            _write(scan, dest, pages, title, extras,
                   pictures or settings.value(PICTURES_VARIABLE), limit)
        except (gpu.TurnAborted, llmclient.RunInterruptedError):
            return ""
        except pdfobjects.PdfError as error:
            log("  the text read from %s could not be put into it: %s"
                % (name, error))
            return ""
        finally:
            scan.close()
    return said


def _write(scan: _Scan, dest: str, pages: dict[int, Page], title: str,
           extras: Collection[str], pictures: str,
           limit: resolutionlimit.Limit) -> None:
    """Write the PDF with what was read from it and made of that."""
    document = pdfobjects.Document(scan.src)
    for number, degrees in scan.turned.items():
        if degrees and number in pages:
            document.turn(number, degrees)
    tagged = {}
    if extras:
        scan.progress.phase("studying structure")
        text = "\n".join(_said(line) for page in pages.values()
                         for line in page.lines)
        code = booklanguage.detect_text_language(text)
        language = languages_.code_from_tag(code) if code else ""
        models = scan.models()
        # A page without a word on it is a page all the same.
        whole = {number: pages.get(number) or Page(
                     *(scan.found[number][:2] if number in scan.found
                       else (1, 1)), DPI, [])
                 for number in scan.numbers}
        asked = _Headings(models) if models else None
        found = pdfstructure.study(
            whole, len(document.pages),
            asked.choose if asked else None, asked.look if asked else None,
            asked.steer if asked and instructions.given() else None)
        if "tags" in extras and models:
            found.pictures = scan.described(models, language)
        tagged = pdfstructure.apply(
            document, whole, found, language=language, title=title,
            bookmarks="bookmarks" in extras, links="links" in extras,
            labels="pagenumbers" in extras, tags="tags" in extras)
        pages = whole if tagged else pages
        runlog.detail("  %d heading(s), %d line(s) of contents, %d picture(s) "
                      "described" % (len(found.headings), len(found.contents),
                                     len(found.pictures)))
    scan.progress.phase("writing PDF")
    pdftextlayer.lay(document, pages, tagged)
    saved = pdfpictures.shrink_pictures(document, pictures, scan.folder,
                                        limit)
    if saved > 0:
        runlog.detail("  the scans take %.1f MB less" % (saved / 1e6))
    if scan.crop is not None:
        # Last, as all of the above places things from the corner that is shown.
        scan.crop.put(document, {
            number: [scancrop.Word(word.text, (
                         word.box.left, word.box.top, word.box.right,
                         word.box.bottom))
                     for line in page.lines for word in line.words]
            for number, page in pages.items()})
    pdfarchive.describe(document)
    document.write(dest)
    if "archive" in extras:
        # Written beside the plain one, which stays where the check fails.
        claimed = dest + ".archive.pdf"
        try:
            if pdfarchive.declare(document, bool(tagged)):
                document.write(claimed)
                if pdfarchive.passes(claimed, bool(tagged)):
                    os.replace(claimed, dest)
                    runlog.detail("  keeps to PDF/A-2b%s"
                                  % (" and PDF/UA-1" if tagged else ""))
        finally:
            with contextlib.suppress(OSError):
                os.remove(claimed)


class _Headings:
    """What a document's headings are, asked of the first of ``models`` that
    answers."""

    def __init__(self, models: Sequence[llmclient.Llm]) -> None:
        self.models = models
        # The requests the lines went out in.
        self.parts = 0

    def choose(self, lines: Sequence[pdfstructure.Candidate]) -> dict[int, int] | None:
        """The level of each of ``lines`` a model takes for a heading, by its
        place; None where none answers."""
        def asked(served: llmclient.Llm) -> list[str]:
            size = llmroster.batch_size(llmroster.PDF_STRUCTURE, served)
            parts = llmbatch.split(range(len(lines)), size)
            self.parts = len(parts)
            return llmclient.at_once(parts, lambda some: self._ask(
                served, _HEADINGS_PROMPT + "\n".join(
                    "%d|%.1f|%d|%s" % (at + 1, lines[at].height,
                                       lines[at].place[0], lines[at].text)
                    for at in some)), served.lanes())

        told = self._answered(asked)
        if told is None:
            return None
        levels = {int(number) - 1: min(6, int(level)) for number, level in
                  re.findall(r"^\s*(\d+)\s*\|\s*(\d)\b", "\n".join(told), re.M)}
        return {at: level for at, level in levels.items()
                if 0 <= at < len(lines) and level}

    def look(self, found: Sequence[headinglook.Shown]) -> list[int]:
        """The level of each heading, seen together, unless one request saw all
        of them before."""
        if self.parts < 2:
            return [one.level for one in found]
        return headinglook.levels(found, lambda prompt: self._answered(
            lambda served: self._ask(served, prompt)))

    def steer(self, found: Sequence[headinglook.Shown]) -> list[int]:
        """The level of each bookmark as the user's own instructions have it,
        0 for one that is to go."""
        def ask(prompt: str, shown: str) -> str | None:
            prompt = instructions.after(prompt, llmroster.PDF_STRUCTURE,
                                        headinglook.INSTRUCTED)
            # Straight off, a model now and then says that nothing changes.
            return self._answered(lambda served: served.at_effort("medium").ask(
                "", prompt + "\n\n" + shown, None, queue_waits=_QUEUE_WAITS))

        return headinglook.steered(found, ask)

    @staticmethod
    def _ask(served: llmclient.Llm, prompt: str) -> str:
        return served.ask("", prompt, None, queue_waits=_QUEUE_WAITS,
                          options=ocrengines.vision_options(served))

    def _answered(self, asked: Callable[[llmclient.Llm], _Told]) -> _Told | None:
        for llm in self.models:
            try:
                with llm.serving(runlog.detail, announce=False) as served:
                    return asked(served)
            except llmclient.RunInterruptedError:
                raise
            except llmclient.LlmError as error:
                runlog.detail("  %s: %s" % (llm.name, error))
        return None


def pages_to_read(path: str) -> list[int]:
    """The numbers of the pages that are only pictures: those without a
    letter of text, and those a picture covers with no more on it than a
    stamp - unless that is the text layer of a page with little to read."""
    sheets = _told(["pdftotext", "-q", "-enc", "UTF-8", "--", path, "-"]
                   ).split("\f")[:-1]
    letters = {number: sum(map(str.isalpha, sheet))
               for number, sheet in enumerate(sheets, 1)}
    if all(count >= _LETTERS_A_PAGE for count in letters.values()):
        return []
    reach = ["-f", "1", "-l", str(len(sheets))]
    sizes = pdfprobe.parse_page_sizes(_told(["pdfinfo", *reach, "--", path]))
    covered = pdfprobe.image_coverage_by_page(pdfprobe.parse_pdfimages_list(
        _told(["pdfimages", "-list", *reach, "--", path])))

    def pictured(number: int) -> bool:
        wide, high = sizes.get(number, (0.0, 0.0))
        return 0 < wide * high * _PICTURED <= covered.get(number, 0.0)

    def layered(number: int) -> bool:
        # The font of this module's layers, and of tesseract's and ocrmypdf's.
        return "GlyphLess" in _told(["pdffonts", "-f", str(number),
                                     "-l", str(number), "--", path])

    return [number for number, count in letters.items()
            if not count or (count < _LETTERS_A_PAGE and pictured(number)
                             and not layered(number))]


def is_signed(path: str) -> bool:
    """Whether the PDF holds a digital signature. Its byte range stands in the
    file uncompressed, as it speaks of places in the file."""
    try:
        with open(path, "rb") as handle, \
                mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
            return data.find(b"/ByteRange") >= 0
    except (OSError, ValueError):
        return False


def _told(argv: list[str]) -> str:
    """What a tool printed, "" where it failed."""
    try:
        done = toolcapture.watched(argv, announce=False,
                                   stdin=subprocess.DEVNULL,
                                   stdout=subprocess.PIPE)
    except OSError:
        return ""
    return (done.stdout.decode("utf-8", "replace")
            if done.returncode == 0 and done.stdout else "")


def languages_told(environ) -> str:
    """The languages tesseract is told: the setting's it has data for, or all
    it has, English first."""
    have = ocrengines.tesseract_languages() - {"osd", "equ", ""}
    named = re.split(r"[\s,+]+", environ.get(LANGUAGES_VARIABLE) or "")
    chosen = [name for name in named if name in have]
    return "+".join(chosen or sorted(have, key=lambda name: (name != "eng", name)))


def _ready(engine: str, said: str) -> bool:
    """Whether what ``engine`` runs is installed. The vision model needs
    tesseract to find the lines."""
    tool = "paddleocr" if engine == "paddle" else "tesseract"
    if tooldeps.tool_present(tool):
        return True
    runlog.detail("  %s not installed, %s OCR is not tried" % (tool, said))
    return False


def draw_upright(src: str, number: int, stem: str, turned: int | None = None,
                 slanted: bool = False) -> tuple[str, int]:
    """Draw a page of the PDF ``src`` for tesseract, in greys and upright, at
    ``stem``.pgm: the file, and how far the page had to be turned clockwise in
    degrees - ``turned`` where that is known already.

    One whose picture the PDF puts on the page at a slant is ``slanted``.
    Poppler leaves the edges of its letters ragged, so it is drawn at twice the
    size and halved: on ten such pages tesseract was sure of 2284 words, where
    it was of 2184."""
    path = stem + ".pgm"
    _told(["pdftoppm", "-r", str(DPI * 2 if slanted else DPI), "-cropbox",
           "-gray", "-f", str(number), "-singlefile", "--", src, stem])
    if not os.path.isfile(path):
        raise GaveUpError("page %d could not be drawn" % number)
    if slanted:
        halved = stem + "-halved.pgm"
        _told(imagemagick.convert_argv(
            [path, "-scale", "50%", "-depth", "8", halved]))
        if not os.path.isfile(halved):
            raise GaveUpError("page %d could not be drawn" % number)
        os.replace(halved, path)
    if turned is None:
        turned = facing(path) or 0
    if turned:
        turn_file(path, turned)
    return path, turned


def turn_file(path: str, degrees: int) -> None:
    """Turn the picture in ``path``, in greys, by quarter turns clockwise."""
    picture = turned_picture(read_picture(path), degrees)
    with open(path, "wb") as handle:
        handle.write(b"P5\n%d %d\n255\n" % picture[:2] + picture.pixels)


def facing(path: str) -> int | None:
    """How far the page in ``path`` must be turned clockwise to stand
    upright, in degrees: None unless tesseract is sure, which takes print."""
    if "osd" not in ocrengines.tesseract_languages():
        return None
    said = _told(["tesseract", path, "stdout", "--dpi", str(DPI), "--psm", "0"])
    told = dict(re.findall(r"^(Rotate|Orientation confidence):\s*([\d.]+)",
                           said, re.M))
    sure = float(told.get("Orientation confidence", 0)) >= _SURE_OF_UP
    return int(float(told.get("Rotate", 0))) % 360 if sure else None


def lines_on(path: str, languages: str
             ) -> tuple[int, int, list[Found], list[Box]]:
    """What tesseract finds on the page in ``path``: the page's size, its
    lines in reading order, and the places of its photos and figures.
    ValueError where it fails."""
    return _lines_found(_table(path, languages))


def words_on(path: str, languages: str) -> list[Found]:
    """Every word tesseract reads on the page in ``path``, each by itself with
    how sure it is of it. ValueError where it fails."""
    rows = [row.split("\t") for row in _table(path, languages).splitlines()[1:]]
    found = []
    for cells in rows:
        if len(cells) > 11 and cells[0] == "5" and cells[11].strip():
            left, top, wide, high = map(int, cells[6:10])
            box = Box(left, top, left + wide, top + high)
            found.append(Found(box, [Word(cells[11].strip(), box)],
                               float(cells[10])))
    return found


def _table(path: str, languages: str) -> str:
    """What tesseract says of the page in ``path``, as its ``tsv``."""
    # One page a core goes further than one page over four.
    done = toolcapture.watched(
        ["tesseract", path, "stdout", "--dpi", str(DPI),
         *(["-l", languages] if languages else []), "tsv"],
        announce=False, skipped="the next OCR engine is tried",
        env=dict(os.environ, OMP_THREAD_LIMIT="1"),
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)
    if done.returncode != 0:
        raise ValueError("tesseract failed")
    return done.stdout.decode("utf-8", "replace")


class _Scan:
    """The pages of one PDF to be read, and what tesseract made of them, kept
    so that falling back to it from the model costs nothing."""

    def __init__(self, src: str, folder: str, numbers: Sequence[int],
                 languages: str, log: Callable[[str], None], environ) -> None:
        self.src = src
        self.folder = folder
        self.numbers = numbers
        self.languages = languages
        self.log = log
        self.environ = environ
        self.found: dict[int, tuple[int, int, list[Found]]] = {}
        # Where the pages show something that is not text, and how far each
        # must be turned clockwise to stand upright.
        self.shown: dict[int, list[Box]] = {}
        self.turned: dict[int, int] = {}
        self.slanted: Collection[int] = ()
        self.crop: scancrop.Crop | None = None
        self._strips = False
        self._pool: ThreadPoolExecutor | None = None
        self._finding: dict[Future, int] | None = None
        self.progress = console.progress()

    def read_by_the_first(self, engines: Sequence[tuple[str, str]]
                          ) -> tuple[str, dict[int, Page]]:
        """The first of ``engines`` that finds text, by name, and the pages it
        found it on; none where none does."""
        name = os.path.basename(self.src)
        for engine, device in engines:
            said = ocrengines.said(engine, device)
            if not _ready(engine, said):
                continue
            try:
                pages = self.read(engine, device)
            except GaveUpError as error:
                self.log("  %s OCR could not read %s: %s" % (said, name, error))
                continue
            if pages:
                return said, pages
            self.log("  %s OCR found no text in %s" % (said, name))
        return "", {}

    def models(self) -> Sequence[llmclient.Llm]:
        """The models to ask what the document is made of."""
        return llmroster.optional(llmroster.PDF_STRUCTURE, self.environ)[0]

    def described(self, models: Sequence[llmclient.Llm],
                  language: str) -> list[pdfstructure.Picture]:
        """The photos and figures found on the pages, in a model's words."""
        places = [(number, at) for number in sorted(self.shown)
                  for at in range(len(self.shown[number]))
                  if os.path.isfile(self._shown(number, at))]
        prompt = _PICTURE_PROMPT.format(
            language=", in the language of code %s," % language if language
            else "")
        for llm in models if places else ():
            try:
                with llm.serving(runlog.detail, announce=False) as served:
                    self.progress.phase(
                        "describing pictures", len(places),
                        detail="%d picture(s) with %s"
                        % (len(places), served.model))

                    def ask(place: tuple[int, int], served=served) -> str:
                        try:
                            return _tidy(served.ask(
                                "", prompt, None, images=[self._shown(*place)],
                                options=ocrengines.vision_options(served),
                                max_tokens=_SHOWN_TOKENS, allow_empty=True,
                                queue_waits=_QUEUE_WAITS))
                        except llmclient.RunInterruptedError:
                            raise
                        except llmclient.LlmError:
                            return ""
                        finally:
                            self.progress.advance()
                    said = llmclient.at_once(places, ask, served.lanes())
            except llmclient.RunInterruptedError:
                raise
            except llmclient.LlmError as error:
                runlog.detail("  %s: %s" % (llm.name, error))
                continue
            return [pdfstructure.Picture(number, self.shown[number][at], text)
                    for (number, at), text in zip(places, said, strict=True)
                    if text]
        return []

    def read(self, engine: str, device: str) -> dict[int, Page]:
        """The pages ``engine`` found text on."""
        if engine == "vision":
            pages = self._by_vision()
        elif engine == "paddle":
            pages = self._by_paddle(device)
        else:
            pages = self._by_tesseract()
        return {number: page for number, page in pages.items() if page.lines}

    # --- tesseract

    def _by_tesseract(self) -> dict[int, Page]:
        self.progress.phase("reading (tesseract)", len(self.numbers),
                            detail="%d page(s)" % len(self.numbers))
        for _number in self._as_found():
            self.progress.advance()
        return {number: Page(width, height, DPI, [
                    Line(line.box, line.words) for line in lines if line.words])
                for number, (width, height, lines) in self.found.items()}

    def start(self, strips: bool) -> None:
        """Have tesseract go through the pages from now on, while a model's
        server is started; with ``strips``, each line's picture is kept for
        the model."""
        if self._finding is not None:
            return
        self._strips = strips
        self._pool = ThreadPoolExecutor(max_workers=runlog.jobs_per_core())
        self._finding = {self._pool.submit(self._find, number): number
                         for number in self.numbers}

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(cancel_futures=True)

    def _as_found(self) -> Iterator[int]:
        """The pages' numbers as soon as tesseract found their lines."""
        self.start(strips=False)
        for done in as_completed(self._finding or {}):
            if runcontext.interrupted():
                raise llmclient.RunInterruptedError("the run was interrupted")
            done.result()
            yield (self._finding or {})[done]

    def _draw(self, number: int) -> str:
        """The page's picture, upright, as a PGM file."""
        path, self.turned[number] = draw_upright(
            self.src, number, os.path.join(self.folder, "page%d" % number),
            self.turned.get(number), number in self.slanted)
        if self.crop is not None:
            self.crop.look(number, path, DPI)
        return path

    def _find(self, number: int) -> None:
        """Have tesseract find the page's lines."""
        path = self._draw(number)
        try:
            width, height, lines, shown = lines_on(path, self.languages)
            if self._strips:
                picture = read_picture(path)
                for at, line in enumerate(lines):
                    write_png(self._strip(number, at), _cut(picture, line.box))
                for at, box in enumerate(shown):
                    write_png(self._shown(number, at),
                               _smaller(_cut(picture, box), _SHOWN_SIDE))
            self.shown[number] = shown
            self.found[number] = width, height, lines
        except OSError as error:
            raise GaveUpError(str(error)) from error
        except ValueError as error:
            raise GaveUpError("tesseract failed on page %d" % number) from error
        finally:
            os.remove(path)

    def _shown(self, number: int, at: int) -> str:
        """The picture of a photo or figure on a page."""
        return os.path.join(self.folder, "shown%d-%d.png" % (number, at))

    # --- a vision model

    def _by_vision(self) -> dict[int, Page]:
        models, why = llmroster.optional(llmroster.PDF_OCR, self.environ)
        self.start(strips=True)
        for llm in models:
            try:
                with llm.serving(runlog.detail, announce=False) as served:
                    if not served.sees_images():
                        why = "%s sees no pictures" % served.model
                        continue
                    self.progress.phase(
                        "reading (vision)", len(self.numbers),
                        detail="%d page(s) with %s"
                        % (len(self.numbers), served.model))
                    return self._with_model(served)
            except llmclient.RunInterruptedError:
                raise
            except (llmclient.LlmError, GaveUpError) as error:
                why = str(error)
                runlog.detail("  %s: %s" % (llm.name, why))
        raise GaveUpError(why or "no vision model can be asked")

    def _with_model(self, llm: llmclient.Llm) -> dict[int, Page]:
        """Every line's text from the model, a full batch as soon as enough
        lines are found, whatever pages they are on, as many batches at once
        as the model takes."""
        tally, spans = modelmeter.Tally(), modelmeter.Spans()
        most, lanes = llmroster.batch_size(llmroster.PDF_OCR, llm), llm.lanes()
        answers: dict[tuple[int, int], str | None] = {}
        failed: list[tuple[int, int]] = []
        options = ocrengines.vision_options(llm)

        def ask(prompt: str, places: Sequence[tuple[int, int]]) -> str | None:
            try:
                return llm.ask(
                    "", prompt, tally, images=[self._strip(*at) for at in places],
                    numbered=True, options=options,
                    max_tokens=_LINE_TOKENS * len(places), allow_empty=True,
                    queue_waits=_QUEUE_WAITS)
            except llmclient.RunInterruptedError:
                raise
            except llmclient.LlmError:
                return None

        def together(places: Sequence[tuple[int, int]]) -> None:
            if len(places) == 1:
                alone(places[0])
                return
            text = ask(_GROUP_PROMPT.format(count=len(places)), places)
            if text is None:
                failed.extend(places)
            given = _numbered(text or "")
            for at, place in enumerate(places, 1):
                answers[place] = given.get(at)

        def alone(place: tuple[int, int]) -> None:
            text = ask(_ALONE_PROMPT, [place])
            if text is not None or place not in answers:
                answers[place] = text
            if text is None:
                failed.append(place)

        with spans.timing(), ThreadPoolExecutor(max_workers=lanes) as pool:
            asked: list[Future] = []
            waiting: list[tuple[int, int]] = []
            try:
                for number in self._as_found():
                    self.progress.advance()
                    waiting += [(number, at) for at in
                                range(len(self.found[number][2]))]
                    while len(waiting) >= most:
                        asked.append(pool.submit(together, waiting[:most]))
                        del waiting[:most]
                # What is left over, over the lanes a full batch would leave
                # empty.
                free = max(1, lanes - sum(not one.done() for one in asked))
                asked += [pool.submit(together, some) for some in
                          llmbatch.spread(waiting, most, free)]
                if asked:
                    done_batches = sum(one.done() for one in asked)
                    self.progress.update(done_batches, len(asked))
                    for one in as_completed(asked):
                        one.result()
                        done_batches = sum(f.done() for f in asked)
                        self.progress.update(done_batches, len(asked))
                if len(failed) * 2 > len(answers):
                    raise GaveUpError("%s left most lines unanswered" % llm.model)
                doubtful = [place for place, text in answers.items()
                            if _doubtful(text, self._line(*place))]
                for one in [pool.submit(alone, place) for place in doubtful]:
                    one.result()
            except BaseException:
                pool.shutdown(wait=False, cancel_futures=True)
                raise
        if tally.requests:
            runlog.detail("  " + modelmeter.rate_line("ocr", spans.seconds, tally))
        return {number: Page(width, height, DPI, [
                    Line(line.box, _placed(text, line))
                    for at, line in enumerate(lines)
                    if (text := _settled(answers.get((number, at)), line))])
                for number, (width, height, lines) in self.found.items()}

    def _line(self, number: int, at: int) -> Found:
        return self.found[number][2][at]

    def _strip(self, number: int, at: int) -> str:
        """The picture of a page's line."""
        return os.path.join(self.folder, "line%d-%d.png" % (number, at))

    # --- paddle

    def _by_paddle(self, device: str) -> dict[int, Page]:
        self.progress.phase("reading (paddle %s)" % device, len(self.numbers),
                            detail="%d page(s)" % len(self.numbers))
        pages: dict[int, Page] = {}
        with ocrengines.card_turn("paddle", device, self.log):
            for some in llmbatch.split(self.numbers, _PADDLE_PAGES):
                if runcontext.interrupted():
                    raise llmclient.RunInterruptedError("the run was interrupted")
                with tempfile.TemporaryDirectory(dir=self.folder) as folder:
                    pages.update(self._paddled(some, folder, device))
                self.progress.advance(len(some))
        return pages

    def _paddled(self, numbers: Sequence[int], folder: str,
                 device: str) -> dict[int, Page]:
        drawn, out = os.path.join(folder, "in"), os.path.join(folder, "out")
        os.mkdir(drawn)
        paths: dict[int, str] = {}

        def draw(number: int) -> None:
            paths[number] = self._draw(number)
            write_png(os.path.join(drawn, "%d.png" % number),
                       read_picture(paths[number]))

        llmclient.at_once(numbers, draw, runlog.jobs_per_core())
        try:
            done = toolcapture.watched(
                ["paddleocr", "ocr", "-i", drawn, "--save_path", out,
                 # These turn and unbend the page first, and the lines would
                 # no longer be where they are on it. Where each word stands
                 # it can say too, in four times the time.
                 "--use_doc_orientation_classify", "False",
                 "--use_doc_unwarping", "False",
                 "--use_textline_orientation", "False",
                 *(["--device", "cpu"] if device == "cpu" else [])],
                announce=False, skipped="the next OCR engine is tried",
                env=ocrengines.environment(device),
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
        except OSError as error:
            raise GaveUpError(str(error)) from error
        if done.returncode != 0:
            raise GaveUpError("paddleocr failed")
        pages = {}
        for number, path in sorted(paths.items()):
            picture = read_picture(path)
            os.remove(path)
            try:
                with open(os.path.join(out, "%d_res.json" % number),
                          encoding="utf-8") as handle:
                    lines = _paddle_lines(json.load(handle), picture)
            except (OSError, ValueError) as error:
                raise GaveUpError("paddleocr wrote nothing for page %d"
                                   % number) from error
            pages[number] = Page(picture.width, picture.height, DPI, lines)
        return pages


# --- a page's lines

def _lines_found(table: str) -> tuple[int, int, list[Found], list[Box]]:
    """The page's size, its lines in reading order and the places of its
    photos and figures, out of tesseract's ``tsv``."""
    width = height = 0
    boxes: dict[tuple[str, ...], Box] = {}
    words: dict[tuple[str, ...], list[tuple[Word, float]]] = {}
    for row in table.splitlines()[1:]:
        # level page block par line word left top width height conf text
        cells = row.split("\t")
        if len(cells) < 11:
            continue
        left, top, wide, high = map(int, cells[6:10])
        box = Box(left, top, left + wide, top + high)
        line = tuple(cells[1:5])
        if cells[0] == "1":
            width, height = wide, high
        elif cells[0] == "4":
            boxes[line] = box
        elif cells[0] == "5" and len(cells) > 11 and cells[11].strip():
            words.setdefault(line, []).append(
                (Word(cells[11].strip(), box), float(cells[10])))
    found = [Found(box, [word for word, _sure in words.get(line, [])],
                    statistics.fmean([sure for _word, sure in words[line]])
                    if line in words else 0.0)
             for line, box in boxes.items()]
    lines = [part for line in _text_lines(found) for part in _apart(line)]
    shown = [line.box for line in found if not line.words and line not in lines
             and line.box.width * line.box.height >= _SHOWN * width * height
             and min(line.box.width, line.box.height) >= DPI / 2]
    return width, height, _in_reading_order(lines), [
        box for box in shown if not any(
            box != other and _inside(box, other) for other in shown)]


def _apart(line: Found) -> list[Found]:
    """A line as the several it is where tesseract joined it to one of the
    column beside it: cut at gaps far wider than one between words, and
    without the upright rules between them. A page number at the end of a line
    of the contents stays with it."""
    printed = [word for word in sorted(line.words, key=lambda word: word.box.left)
               if not _RULE.fullmatch(word.text)]
    if line.words and not printed:
        return []
    parts: list[list[Word]] = []
    for word in printed:
        if parts and (word.box.left - parts[-1][-1].box.right
                      <= _APART * line.box.height or _BARE.fullmatch(word.text)):
            parts[-1].append(word)
        else:
            parts.append([word])
    if len(parts) < 2 and len(printed) == len(line.words):
        return [line]
    return [_with_words(line, part) for part in parts]


def _inside(box: Box, other: Box) -> bool:
    """Whether ``box``'s middle lies in ``other``, the larger of the two."""
    return (other.left <= (box.left + box.right) / 2 <= other.right
            and other.top <= (box.top + box.bottom) / 2 <= other.bottom
            and box.width * box.height <= other.width * other.height)


def _text_lines(lines: list[Found]) -> list[Found]:
    """``lines`` without the places that are no line of text: of those
    tesseract read no word in, the photos, rules and frames, and the coloured
    bands behind a line it did read. The rest - light print on a dark ground,
    often - a model may still read."""
    read = [line for line in lines if line.words]
    usual = statistics.median([line.box.height for line in read] or [50])

    def holds_one(box: Box) -> bool:
        return any(box.left <= (line.box.left + line.box.right) / 2 <= box.right
                   and box.top <= (line.box.top + line.box.bottom) / 2 <= box.bottom
                   for line in read)

    return [line for line in lines if line.words or (
        line.box.height <= 6 * usual
        and min(line.box.height, line.box.width) >= 0.4 * usual
        and not holds_one(line.box))]


def _doubtful(answer: str | None, line: Found) -> bool:
    """Whether a line has to be asked for alone: it was given no answer, none
    where tesseract read a word, or one unlike what tesseract is sure of, as
    where an answer slipped to the line beside it."""
    if answer is None:
        return True
    text, printed = _tidy(answer), _tidy(line.text)
    if not text:
        return bool(_A_WORD.search(printed))
    return line.confidence >= _WORTH_CHECKING and _likeness(text, printed) < _ALIKE


def _numbered(answer: str) -> dict[int, str]:
    """The texts of an answer in lines of ``number|text``, by number."""
    texts: dict[int, str] = {}
    for number, text in re.findall(r"^[ \t]*(\d+)[ \t]*\|(.*)$", answer, re.M):
        texts.setdefault(int(number), text)
    return texts


def _settled(answer: str | None, line: Found) -> str:
    """The text a line gets: the model's, unless it saw none where tesseract
    read a real word, or reads nothing like what tesseract is sure of."""
    text, printed = _tidy(answer or ""), _tidy(line.text)
    if len(text) > 10 + _LETTERS_A_SQUARE * line.box.width / line.box.height:
        text = ""
    if not text:
        real = _A_WORD.search(printed)
        return printed if real and (answer is None or
                                    line.confidence >= _WORTH_KEEPING) else ""
    if line.confidence >= _CONFIDENT and _likeness(text, printed) < _SAME_LINE:
        return printed
    return text


def _likeness(one: str, other: str) -> float:
    return difflib.SequenceMatcher(None, one.casefold(), other.casefold(),
                                   autojunk=False).ratio()


def _tidy(text: str) -> str:
    """Text as it is searched for: composed characters, a ligature as its
    letters, no soft hyphens, single spaces - and none where a model said it
    saw none. The wide signs of Chinese print, which paddle sees in Latin
    print too, are the usual ones there."""
    text = unicodedata.normalize("NFC", text.replace(_NOTHING, ""))
    if not _CHINESE.search(text):
        text = re.sub("[\uff01-\uff5e]", lambda found: chr(
            ord(found[0]) - 0xfee0) + " " * (found[0] in "：；，"), text)
    text = re.sub("[\ufb00-\ufb06]",
                  lambda found: unicodedata.normalize("NFKC", found[0]),
                  text.replace("\u00ad", ""))
    return " ".join(text.split())


def _placed(text: str, line: Found) -> list[Word]:
    """The words of ``text`` at the places of those tesseract found in the
    line: its own where the two agree on how many there are, and otherwise
    those of the words they agree on, with the rest spread between."""
    words = text.split()
    there = line.words
    if len(words) == len(there):
        return [Word(word, old.box) for word, old in zip(words, there, strict=True)]
    if not there:
        return _spread(words, line.box)

    def bare(word: str) -> str:
        return word.casefold().strip(".,;:!?\"'()[]„“”‘’«»")

    placed: list[Word] = []
    matcher = difflib.SequenceMatcher(
        None, [bare(word) for word in words],
        [bare(old.text) for old in there], autojunk=False)
    for _tag, start, end, old_start, old_end in matcher.get_opcodes():
        some, old = words[start:end], there[old_start:old_end]
        if not some:
            continue
        if len(some) == len(old):
            placed += [Word(word, was.box) for word, was in zip(some, old, strict=True)]
            continue
        left = old[0].box.left if old else (
            there[old_start - 1].box.right if old_start else line.box.left)
        right = old[-1].box.right if old else (
            there[old_start].box.left if old_start < len(there)
            else line.box.right)
        if right - left < len(some):
            # No room between its neighbours: over the one before it.
            near = there[max(0, old_start - 1)].box
            left, right = near.left, near.right
        placed += _spread(some, Box(left, line.box.top, right, line.box.bottom))
    return placed


def _spread(words: Sequence[str], box: Box) -> list[Word]:
    """``words`` over the width of ``box``, each by its length."""
    if not words:
        return []
    letter = box.width / (sum(map(len, words)) + len(words) - 1)
    placed, left = [], box.left
    for word in words:
        right = left + len(word) * letter
        placed.append(Word(word, Box(left, box.top, right, box.bottom)))
        left = right + letter
    return placed


def _paddle_lines(answer: dict, picture: Greys) -> list[Line]:
    """The lines of the page in ``picture`` as paddleocr's JSON gives them."""
    lines = []
    for text, sure, box in zip(answer["rec_texts"], answer["rec_scores"],
                               answer["rec_boxes"], strict=True):
        words = _tidy(text).split()
        if words and sure >= _PADDLE_SCORE:
            place = Box(*map(float, box))
            lines.append(Line(place, _between_gaps(words, place, picture)
                              or _spread(words, place)))
    return _in_reading_order(lines)


def _between_gaps(words: Sequence[str], box: Box,
                  picture: Greys) -> list[Word]:
    """``words`` at the places of their print in a line's ``box``: between its
    widest gaps without ink, as many as it takes. None where there are not so
    many, or the print is lighter than its ground."""
    left, right = max(0, int(box.left)), min(picture.width, int(box.right))
    # Letters are told by their middles: a frame or the next line may reach
    # into the box's edge.
    inset = int(box.height / 6)
    rows = range(max(0, int(box.top) + inset),
                 min(picture.height, int(box.bottom) - inset))
    if right - left < len(words) or not rows:
        return []
    wide = right - left
    strip = b"".join(picture.pixels[at * picture.width + left:
                                    at * picture.width + right] for at in rows)
    darkest = [min(strip[at::wide]) for at in range(wide)]
    paper = sorted(strip[::7])[len(strip[::7]) // 2]
    ink = [at for at, grey in enumerate(darkest)
           if grey < paper - (paper - min(darkest)) * _INKED]
    if not ink:
        return []
    gaps = sorted(((after - before, before, after)
                   for before, after in zip(ink, ink[1:], strict=False)
                   if after - before > 1), reverse=True)[:len(words) - 1]
    if len(gaps) < len(words) - 1:
        return []
    gaps.sort(key=lambda gap: gap[1])
    starts = [ink[0], *(after for _wide, _before, after in gaps)]
    ends = [*(before for _wide, before, _after in gaps), ink[-1]]
    return [Word(word, Box(left + start, box.top, left + end + 1, box.bottom))
            for word, start, end in zip(words, starts, ends, strict=True)]


def _in_reading_order(lines: list[L], usual: float = 0.0) -> list[L]:
    """Lines given from the top of the page down, column by column: split at an
    upright gutter, left part first; or else, where a title runs over the
    columns, at the widest level gap; and each part again.
    ``usual`` is the height of a usual line of the page."""
    usual = usual or statistics.median(
        [line.box.height for line in lines if line.words]
        or [line.box.height for line in lines] or [1])
    parts = (_side_by_side(lines, usual) or _above_and_below(lines, 0.4 * usual)
             ) if len(lines) > 1 else None
    if parts is None:
        return sorted(lines, key=lambda line: (line.box.top, line.box.left))
    return [line for part in parts for line in _in_reading_order(part, usual)]


def _above_and_below(lines: list[L], least: float
                     ) -> tuple[list[L], list[L]] | None:
    """``lines`` in two at the widest level gap, where it is ``least`` high."""
    ordered = sorted(lines, key=lambda line: line.box.top)
    widest, cut, end = 0.0, 0, ordered[0].box.bottom
    for at, line in enumerate(ordered[1:], 1):
        if line.box.top - end > widest:
            widest, cut = line.box.top - end, at
        end = max(end, line.box.bottom)
    return (ordered[:cut], ordered[cut:]) if cut and widest >= least else None


def _side_by_side(lines: list[L], usual: float) -> tuple[list[L], list[L]] | None:
    """``lines`` in two columns, at a gutter that runs down between them.

    A line tesseract took the columns' lines for together is cut in two there:
    where its words stand further apart than in a sentence it does not close
    the gutter. Up to two short lines may reach into it, specks often."""
    worded = [line for line in lines if line.words]
    if len(worded) < 4:
        return None
    left = min(line.box.left for line in worded)
    right = max(line.box.right for line in worded)
    # Where each line's print starts and stops, and what it counts for: one
    # over half the width, as a title over both columns, closes any gutter.
    stops: list[tuple[float, int]] = []
    for line in worded:
        worth = 100 if line.box.width > (right - left) / 2 else 1
        near = _GUTTER * min(line.box.height, 1.6 * usual)
        start = end = None
        for word in sorted(line.words, key=lambda word: word.box.left):
            if end is not None and word.box.left - end < near:
                end = max(end, word.box.right)
                continue
            if start is not None and end is not None:
                stops += [(start, worth), (end, -worth)]
            start, end = word.box.left, word.box.right
        if start is not None and end is not None:
            stops += [(start, worth), (end, -worth)]
    stops.sort()
    reaching, gutters = 0, []
    for (here, worth), (there, _next) in zip(stops, stops[1:], strict=False):
        reaching += worth
        if reaching <= 2 and there - here >= usual / 2:
            gutters.append((reaching, here - there, (here + there) / 2))
    for _reaching, _width, middle in sorted(gutters):
        parts: tuple[list[L], list[L]] = [], []
        for line in lines:
            before = [word for word in line.words if word.box.right <= middle]
            after = [word for word in line.words if word.box.left >= middle]
            if before and after and len(before) + len(after) == len(line.words):
                parts[0].append(_with_words(line, before))
                parts[1].append(_with_words(line, after))
            else:
                centre = (line.box.left + line.box.right) / 2
                parts[centre >= middle].append(line)
        # A column of page numbers belongs to the titles beside it.
        if all(sum(bool(line.words) for line in part) >= 2 and not all(
                _BARE.fullmatch(_said(line)) for line in part if line.words)
               for part in parts):
            return parts
    return None


def _with_words(line: L, words: Sequence[Word]) -> L:
    """The part of ``line`` that holds ``words``."""
    return line._replace(words=list(words), box=Box(
        min(word.box.left for word in words), min(word.box.top for word in words),
        max(word.box.right for word in words),
        max(word.box.bottom for word in words)))


def _said(line: Line | Found) -> str:
    return " ".join(word.text for word in line.words)


# --- pictures

def read_picture(path: str) -> Greys:
    """The greys of a PGM file as pdftoppm writes it."""
    with open(path, "rb") as handle:
        data = handle.read()
    header = re.match(rb"P5\s+(\d+)\s+(\d+)\s+255\s", data)
    if header is None:
        raise GaveUpError("%s is no picture" % os.path.basename(path))
    return Greys(int(header[1]), int(header[2]), data[header.end():])


def turned_picture(picture: Greys, degrees: int) -> Greys:
    """The picture turned clockwise by a quarter, a half or three quarters."""
    wide, high, pixels = picture
    if degrees == 180:
        return Greys(wide, high, pixels[::-1])
    # A column, from its bottom up, is a row of the page turned by a quarter.
    columns = range(wide) if degrees == 90 else range(wide - 1, -1, -1)
    rows = [pixels[at::wide] for at in columns]
    return Greys(high, wide, b"".join(
        row[::-1] if degrees == 90 else row for row in rows))


def _smaller(picture: Greys, side: int) -> Greys:
    """The picture with no side longer than ``side``, by leaving pixels out."""
    step = -(-max(picture.width, picture.height) // side)
    if step < 2:
        return picture
    rows = [picture.pixels[at * picture.width:(at + 1) * picture.width][::step]
            for at in range(0, picture.height, step)]
    return Greys(len(rows[0]), len(rows), b"".join(rows))


def _cut(picture: Greys, box: Box) -> Greys:
    """A line's part of the page with some paper around it, and more of it
    above and below where the line is too low to be shown alone."""
    margin = max(_MARGIN_PIXELS, int(_MARGIN * box.height))
    left = max(0, int(box.left) - margin)
    right = min(picture.width, int(box.right) + margin)
    top = max(0, int(box.top) - margin)
    bottom = min(picture.height, int(box.bottom) + margin)
    rows = [picture.pixels[at * picture.width + left:at * picture.width + right]
            for at in range(top, bottom)]
    short = _LEAST_HEIGHT - len(rows)
    if short > 0:
        edge = sorted(rows[0] + rows[-1])
        paper = bytes([edge[len(edge) // 2]]) * (right - left)
        rows = [paper] * (short // 2) + rows + [paper] * (short - short // 2)
    return Greys(right - left, len(rows), b"".join(rows))


def write_png(path: str, picture: Greys) -> None:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return (struct.pack(">L", len(data)) + kind + data
                + struct.pack(">L", zlib.crc32(kind + data)))
    wide = picture.width
    rows = b"".join(b"\0" + picture.pixels[at * wide:(at + 1) * wide]
                    for at in range(picture.height))
    with open(path, "wb") as handle:
        handle.write(
            b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">LLBBBBB", wide, picture.height,
                                         8, 0, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows, 1)) + chunk(b"IEND", b""))
