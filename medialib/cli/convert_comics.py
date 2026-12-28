"""convert-comics: a tree of comic books recompressed into .cbz of AVIF pages.

Every book goes archive -> extracted pages -> AVIF pages -> archive again, and
only that last step touches the disk: the pages in between live in RAM.

A comic that arrived as a PDF is the same book in a different container, so it
joins the pipeline at the same place - its pages are rendered rather than
unzipped, and from the folder of pages onwards nothing knows the difference.
Unlike an archive, though, a PDF does not announce that it is a comic: a
magazine and a manual are also stacks of pages. So every PDF is inspected first
and only the ones shaped like a scan are taken.

A few books at a time are in RAM, not one collection. The run's own process
prepares the next book - unpacks it into RAM, drops its duplicate pages, judges
whether it is starved - while the workers encode the books prepared before it,
and a worker takes one prepared book through convert -> number -> zip and
then frees that book's two RAM folders. One prepared book waits per worker and a
few more are being prepared behind them, so peak RAM is a small multiple of
the number of workers times ONE book however many thousands of archives the
run was handed.

What cannot be decided one book at a time is the collective NAME cleaning, which
strips the affixes sibling books share and so has to see all of them together.
That happens first, on a throwaway tree of markers, before anything is converted
- which is also what makes a re-run able to recognise a finished book instead of
converting it a second time.

The one thing decided per BOOK rather than per page is whether to convert it at
all. A book's pages are judged against medialib/lib/imagebitrate.py's model, and if
more than STARVED_PAGE_PERCENT of them are already starved the book is repackaged
into a .cbz with its own pages untouched: what is left of such a scan is all
there is, and a second generation of loss over most of a book buys nothing. Below
that share every page is converted, starved ones included - which is why the
conversion is asked for with -a. A book whose pages came out in two formats is
not a book, it is a bag of pages, and no reader shows it as one.
"""

import collections
import contextlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import (
    FIRST_COMPLETED,
    Future,
    ThreadPoolExecutor,
    wait,
)
from dataclasses import dataclass

from medialib import commands
from medialib.cli.convert_comics_archive import (
    _COMIC_CONTAINERS,
    _COMIC_EXTENSION_OF,
    comic_container,
    discover_comic_inputs,
    extract,
    package_book,
    plain_archive_verdict,
    ran_out_of_space,
)
from medialib.cli.convert_images import (
    CHROMAS,
    CROP_BOXES_VARIABLE,
    DEFAULT_GRAYSCALE,
    GRAY_PAGES_VARIABLE,
    GRAY_REASONS_VARIABLE,
    GRAYSCALE_MODES,
    LANE_GRAY_VARIABLE,
    LANE_VARIABLE,
    LIGHTNESS_THRESHOLD,
    MAX_SPEED,
    MIN_TRIM_PERCENT,
    SPECK_CELLS,
    cpu_trim,
    gpu_trim_arguments,
    threads_per_conversion,
    trim_verdict,
)
from medialib.launch import launch
from medialib.lib import (
    adequacy,
    aiads,
    aicomicads,
    aicomicchapters,
    aicomiccrop,
    aicomicpage,
    aicomicpdf,
    aicomicscan,
    archives,
    av1gpu,
    chapterimprove,
    chapterphases,
    clioptions,
    comicchapters,
    comicpdf,
    encodercalibration,
    enums,
    errorlog,
    formatting,
    gpulane,
    imagebitrate,
    imagegray,
    imagemagick,
    instructions,
    keepparts,
    llmclient,
    llmroster,
    modelmeter,
    modelserver,
    numbering,
    pageframe,
    pageink,
    ramscratch,
    redo,
    resolutionlimit,
    runcontext,
    runlog,
    safety,
    settings,
    toolcapture,
    tooldeps,
    workerpool,
)
from medialib.lib.pageorder import is_cover_name, page_key
from medialib.lib.runlog import log

# The uses of a model a comic may make, whose servers the run holds for its
# workers.
_LLM_TASKS = (llmroster.COMIC_PAGE_CHECK, llmroster.COMIC_ADS,
              llmroster.COMIC_CROP_REVIEW,
              llmroster.COMIC_PDF_JUDGE, llmroster.COMIC_CHAPTERS,
              llmroster.COMIC_CONTENTS, llmroster.CHAPTER_TITLES)

# Content gets the book's frame only when it is less than this share of it in a
# direction. A page a little smaller than the frame keeps its own tight crop:
# the frame of a book with many specked pages is itself a little wide, and
# widening a well-trimmed page to it would only add paper.
FRAME_SHARE = 0.85

# A page left whole is cropped only where that takes at least this share of it off.
LEAST_CROP = 0.01

USAGE_HEAD = """Usage:
    {program} [options] <inputDir> <outputDir>
    {program} -O <phases> [options] <input> <outputDir>

Converts every comic book under <inputDir> into a .cbz of AVIF pages in the
mirrored folder under <outputDir>. Books may be .cbr/.cbz/.cb7/.cbt/.cba
archives, plain .rar/.zip/.7z/.tar/.ace archives of page images, or PDFs that
hold one large image per page; a plain archive of anything else, and a PDF that
is not shaped like a scanned comic (a magazine, a text document), is reported
and skipped.

Options:"""

# Pages are written 4:4:4, which keeps coloured line art and lettering sharp but
# costs about a quarter more per page at the same quality. The slower speed and
# the lower quality below are what pay for it: on a flat-coloured, inked page,
# 4:4:4 at speed 4 and quality 45 came out the size 4:2:0 at speed 5 and quality
# 50 did.
DEFAULT_CHROMA = "444"
DEFAULT_QUALITY = 45
# More than a page of an AVIF can be high.
ANY_HEIGHT = 65536
DEFAULT_SPEED_PRESET = 4
DEFAULT_FUZZ = 10

# The spec is DATA, and the page it renders is compared byte for byte against the
# recorded contract under tests/data/cliContract.
# What -R does again: the chapters a book brought along, and a .cbz that is
# in the output already.
REDO_PARTS = (redo.CHAPTERS, redo.OUTPUT)

OPT_SPEC = """
h |  | Print this help page.
k | [part] | keep <part>: takes nothing away. The parts are pages and input,
                    comma-separated, and a bare -k keeps both. pages: the light,
                    plain margins a run otherwise trims off every page, and the
                    blank pages it drops with them. Kept, both stay; -m still
                    caps the height, and pages are still numbered. input: an
                    archive is not renamed to the extension of what it really
                    is - a zip called .cbr stays named .cbr, because the run
                    unpacks by content either way. A folder literally named
                    "input" is written ./input: the word after -k goes to -k
                    when it is a part.
Q | <quality> | quality level of the output images, default {quality}
u | <chroma> | page chroma: {chromas}. 444 keeps colour at full resolution,
                    420 at a quarter of it, for smaller books with colour
                    fringes on thin lines and lettering. Default {chroma}.
g | <mode> | monochrome encoding: {grayscales}. auto encodes greyscale pages
                    as monochrome while keeping colour covers and inserts in
                    colour; always forces monochrome; off leaves colour planes
                    on every page. Default {grayscale}.
s | <speed> | av1 speed preset, lower is slower, default {speed}
m | <maxRes> | maximum resolution to keep: a page's height in pixels
                    (2960h or 2960) or width (2000w), a resolution (300dpi),
                    for which the pages of an archive count as A4, or none for
                    no limit. Default: the comicMaxResolution setting, 2960h
                    as shipped.
f | <fuzz> | when trimming, how many percent color difference gets still
                    trimmed, default {fuzz}
O | <phases> | do only these lossless phases on <input>, comma-separated, in
                    the order typed and stopping at the first that fails:
                    names, repack, empty, ads, add-chapters (for books that
                    have none) and improve-chapters (better titles for those
                    that have some). <input> is left as it is: a book the
                    phases change is written as a stored .cbz into the mirrored
                    folder under <outputDir>, a book they leave as it was is
                    not (-c copies it), and a book already there is skipped.
                    Cannot be combined with -k, -Q, -u, -g, -s, -m or -f.
P | <text> | With -A: your own instructions for the chapters of a long
                    book: which pages start one and how they are titled, e.g.
                    "one chapter per issue, titled 'Issue 3: <story title>'";
                    and for which pages are ads, e.g. "keep the letters
                    pages". They can keep any page, and lose only what they
                    name as unwanted. Not used for blank pages or the crop.
                    With -O, ads, add-chapters or improve-chapters has to be
                    among the phases.
{redo}
c |  | with -O, copy the books the phases left as they were from <input>
                    into <outputDir> verbatim too
""".format(quality=DEFAULT_QUALITY, chromas=" or ".join(CHROMAS),
           chroma=DEFAULT_CHROMA,
           grayscales="%s or %s" % (", ".join(GRAYSCALE_MODES[:-1]),
                                    GRAYSCALE_MODES[-1]),
           grayscale=DEFAULT_GRAYSCALE,
           speed=DEFAULT_SPEED_PRESET,
           redo=redo.option(REDO_PARTS),
           fuzz=DEFAULT_FUZZ)

# Checked here rather than left to convert-images, where a bad value would be
# refused once per book, deep into the run.
OPT_CHECKS = """
s | int:0:{top} | speed preset
u | enum:{chromas} | chroma
g | enum:{grayscales} | grayscale mode
m | resolution | maximum resolution
""".format(chromas="\\|".join(CHROMAS),
           grayscales="\\|".join(GRAYSCALE_MODES),
           top=MAX_SPEED)

# The setting -m overrides.
MAX_RESOLUTION_VARIABLE = "comicMaxResolution"

OPT_VARS = ("Q:quality u:chroma g:grayscale s:speedPreset m:maxRes f:fuzz "
            "k:keepParts O:onlyPhases c:copyOthers P:instructions R:redo")
OPT_COLUMN = 20
OPT_LONG = ("h:help Q:quality u:chroma g:grayscale s:speed m:max-resolution "
            "f:fuzz k:keep O:only c:copy-others P:prompt R:redo")

# The smallest an AVIF page can plausibly be, in bytes, under the size-only
# rule (without AI). A page that encodes to less than this is dropped as empty.
MIN_PAGE_SIZE = 10 * 1024

# Candidate ceiling when the AI empty-page check is active: eased above the
# 10 KiB size-only rule so sparse "this page is intentionally blank" notices,
# lone page numbers, or noisy uniform-colour scans are shown to the vision model
# instead of relying on the tight byte cutoff.
AI_CANDIDATE_PAGE_SIZE = 40 * 1024

# Beside a book's AVIF folder while it is converted: the per-book
# convert-images said a page of it failed. A file rather than a return value
# because under the GPU lane the book is packaged by the run's process, after
# the worker that converted it has gone on to the next book.
INCOMPLETE_SUFFIX = ".incomplete"

# How much of a book has to be starved before the book is left as it is, in
# percent of the pages that could be measured. Above four fifths the book IS a
# starved scan - the handful of pages still holding bytes are the covers and the
# text pages, not evidence that the rest can be improved - and converting it
# would spend a generation of loss on nearly every page to save bytes off a file
# that is already small. Below it the odd thin page is converted with the rest,
# because a book whose pages are half AVIF and half JPEG is worse than either.
STARVED_PAGE_PERCENT = 80

# Pages converting at once inside one book, when there are books enough to keep
# the host busy; fewer books than workers each get a wider share. What one page
# costs in threads is convert-images' figure, which moves with -s.
IMAGES_PER_BOOK = 4
# Deliberate oversubscription: a book worker is not converting the whole time -
# it zips at the end, and the encoder winds down over a book's last pages - so
# sizing the pool to the bare thread count would leave the CPU idling through
# those stretches.
OVERSUBSCRIBE = 2

# Under the lane a book worker only sorts its pages - a header read, the trim's
# box and, for a page it cut, the crop the card is given - and the lane encodes
# them. That is what feeds the card, so it is run wider than the encoding it
# replaced: this many books at once, this many pages of each.
LANE_BOOKS = 4
LANE_PAGES_PER_BOOK = 8

# What av1gpu is asked for in place of -s and -Q. convert-images' calibration
# was measured on photographs at 4:2:0, and on comic pages at 4:4:4 it is off:
# its quality 47 for -Q 45 scored 65 in SSIMULACRA2 where the CPU's page scored
# 73, so the card's pages would be visibly worse than the CPU's in the same
# book. Measured 2026-10-31 on an RTX 5090 (av1gpu 84394ca) against ImageMagick
# 7.1.2 / libaom at -s 4 4:4:4, over 24 1280x1280 crops of four comics - a
# digital colour comic and three album scans. The preset is turbo whatever -s
# says: at equal score its files were 6 % larger than fast's, at twice the
# speed (129-148 MP/s against 69); faster bought nothing at the same 6 %, and
# turbo2 and turbo3 cost 19 % and 26 % on line art. Only -s 4 was measured.
COMIC_CALIBRATION = encodercalibration.Calibration(
    presets={4: "turbo"},
    qualities={4: [(35, 46.6), (45, 56.1), (55, 66.9)]})

# Prepared books waiting for a worker, per worker. Each one is a whole book
# unpacked in RAM, so the buffer is kept to what a freed worker needs to start
# again at once.
BOOKS_BUFFERED_PER_WORKER = 1

# Threads one book's preparation is spread over: the unpacking of a .cbz and
# the header probe of every page. The preparation runs in the run's own process,
# one book at a time, and the workers can only start a book once it is
# prepared, so a serial unzip - 3.6 s of one core for a 360 MB book, against
# 0.3 s on eight - left the workers waiting for it on every book that encodes
# faster than it unpacks.
PREPARE_THREADS = 8

# Threads a book's pages are measured on for the crop review, beside the other
# books' encodes.
CROP_MEASURE_THREADS = 4

# Books prepared at once. A .cbr is unpacked by unrar on one core - 1.5 s for
# a 100-page album - and the next books' unpacking and probing overlap it.
PREPARE_BOOKS = 3

# Books whose crop review is asked at once, under the lane: the model's server
# answers several requests at a time, and a review waiting for the model's turn
# holds its thread.
REVIEW_BOOKS = 8

# How often the producer looks again for room to unpack another book while
# the oldest is still being reviewed, in seconds.
_HAND_OVER_POLL = 0.5

# How far the input reader runs ahead of the unpacking, in bytes of archives
# read into RAM and not yet unpacked. The input is often a mechanical drive, so
# one thread reads every archive whole, back to back, in the order they will be
# prepared: two books read at once would make the heads seek between them, and
# a read that waited for the unpacking would leave the drive idle meanwhile.
# The budget is this setting, read when the reader starts.
READ_AHEAD_VARIABLE = "comicsReadAheadBytes"

# The record separator between a book and the output path it is destined for: a
# comic's name may contain anything else.
UNIT = "\x1f"


USAGE_TAIL = """

Phases (-O):
    names       clean book and folder names
    repack      clean junk, alternate-format duplicates, numbering, chapter
                layout and stored zip
    empty       drop blank pages (uses the vision model under -A)
    ads         drop advertisement pages (needs -A)
    add-chapters      find and write chapters for long books that have none
                      (needs -A)
    improve-chapters  make the chapter titles of books that have some better
                      (needs -A)"""


def spec(program: str) -> clioptions.Spec:
    return clioptions.with_shared_options(clioptions.Spec(
        head=USAGE_HEAD.format(program=program),
        options=OPT_SPEC,
        long=OPT_LONG,
        vars=OPT_VARS,
        checks=OPT_CHECKS,
        flags="optionalArg:k:^(pages|input)(,(pages|input))*$",
        column=OPT_COLUMN,
        tail=USAGE_TAIL,
    ))


def page_slots(threads: int, speed: int) -> int:
    """How many pages the whole run converts at once, across every book."""
    return int(threads * OVERSUBSCRIBE / threads_per_conversion("avif", speed))


def book_workers(threads: int, speed: int = DEFAULT_SPEED_PRESET) -> int:
    """How many books convert at once.

    Books, not pages, is what scales with the host, because that is the axis that
    costs RAM: one more book worker is one more book resident, while a fifth page
    inside an already-unpacked book would cost none. Two is the floor - with a
    single worker there is no second book to convert through the first one's
    zipping.
    """
    return max(2, page_slots(threads, speed) // IMAGES_PER_BOOK)


def pages_per_book(threads: int, speed: int, books: int) -> int:
    """How many pages one book converts at once.

    IMAGES_PER_BOOK while the pool is full. A run with fewer books than workers
    leaves slots no book would fill, so the books that are running share them:
    one book alone on a 32-thread host would otherwise hold half of it.
    """
    running = max(1, min(books, book_workers(threads, speed)))
    return max(IMAGES_PER_BOOK, page_slots(threads, speed) // running)


def _files_matching(root: str, extensions, exact_case: bool = False) -> list:
    """Every file under <root> with one of these extensions."""
    wanted = tuple("." + extension for extension in extensions) if exact_case \
        else tuple("." + extension.lower() for extension in extensions)
    found = []
    for parent, _dirs, names in os.walk(root):
        for name in names:
            candidate = name if exact_case else name.lower()
            if candidate.endswith(wanted):
                found.append(os.path.join(parent, name))
    return found


# What each plain archive turned out to be, by the file itself rather than its
# path: the run asks again once its names are cleaned, and listing a large
# archive on a slow drive twice is worth avoiding.
_plain_verdicts: dict[tuple, tuple[bool, str]] = {}


def plain_comics(root: str, *, exact_case: bool = False,
                 say: bool = False) -> list:
    """The plain archives under <root> that hold a comic's pages.
    With <say>, each one that does not is named, with what it was judged on."""
    comics = []
    for path in sorted(_files_matching(root, _COMIC_EXTENSION_OF, exact_case)):
        try:
            found = os.stat(path)
        except OSError:
            continue
        key = (found.st_dev, found.st_ino, found.st_size, found.st_mtime_ns)
        if key not in _plain_verdicts:
            _plain_verdicts[key] = plain_archive_verdict(path)
        comic, why = _plain_verdicts[key]
        if comic:
            comics.append(path)
        elif say:
            runlog.say("Not a comic, skipped: %s (%s)\n"
                       % (os.path.relpath(path, root), why))
    return comics


def containers_held(root: str) -> set:
    """The archive types (``zip``, ``rar``, ``7z``...) this input's comic archives
    really are - which extractors it needs. A library of .cbz should not have to
    have unrar and 7-Zip installed, and one whose .cbz is really a RAR does."""
    return {comic_container(path)
            for path in discover_comic_inputs([root]).all_archives} - {""}


# The steps a book goes through, each the name of its own counter. They overlap
# - under the lane's crop review every book is unpacked before the first is
# encoded - so one count for all of them would be through with the first step
# while the work was still to come.
UNPACKING = "unpacking"
REVIEWED = "reviewed"
ENCODED = "encoded"
PACKAGED = "done"


class Counters:
    """The shared counters and the progress lines, which the workers keep as
    they go - so the closing report is already correct for a part-run."""

    def __init__(self, counter_dir: str, total: int = 0) -> None:
        self.dir = counter_dir
        self.total = total

    def _lock(self, name: str = "lock"):
        return open(os.path.join(self.dir, name), "w")

    def read(self, name: str) -> int:
        """A counter the run has not created yet reads as 0: the footer is named
        above every point the run can be cut short, so it can be asked for
        figures from before the phase that produces them."""
        try:
            with open(os.path.join(self.dir, name)) as handle:
                return int(handle.read() or 0)
        except (OSError, ValueError):
            return 0

    def progress(self, step: str, line: str) -> None:
        """One book further along in <step>, said with its place among the
        run's books in that step."""
        with self._lock() as lock, runlog.take_lock(lock):
            current = self._advance(step)
            runlog.say("%s%s\n" % (
                runlog.counted_prefix(current, self.total), line))
            sys.stderr.flush()

    def pass_over(self, *steps: str) -> None:
        """One book that will not go through <steps> - it failed, or is
        repackaged unconverted - counted in each without a line, so that the
        step still ends at the run's total."""
        with self._lock() as lock, runlog.take_lock(lock):
            for step in steps:
                self._advance(step)

    def _advance(self, step: str) -> int:
        current = self.read(step) + 1
        with open(os.path.join(self.dir, step), "w") as handle:
            handle.write(str(current))
        return current

    def note(self, line: str, failed: bool = False) -> None:
        """One uncounted line about a book, between its steps or in place of
        the last one: saying it must not make the run look one book further
        along than it is. A book
        that FAILED is said under -q too: the footer counts it but never names
        it."""
        with self._lock() as lock, runlog.take_lock(lock):
            if failed:
                sys.stderr.write("    %s\n" % line)
            else:
                runlog.say("    %s\n" % line)
            sys.stderr.flush()

    def bump(self, name: str, amount: int = 1) -> None:
        with self._lock(name + ".lock") as lock, runlog.take_lock(lock):
            current = self.read(name) + amount
            with open(os.path.join(self.dir, name), "w") as handle:
                handle.write(str(current))


def pretreat_input(in_path: str, skips: safety.SkipLog,
                   keep_input: bool = False) -> None:
    """Only the known problems in names and paths."""
    root_depth = in_path.rstrip("/").count(os.sep)
    by_depth: dict[int, list[str]] = {}
    for parent, dirs, _names in os.walk(in_path):
        for name in dirs:
            path = os.path.join(parent, name)
            by_depth.setdefault(path.count(os.sep) - root_depth, []).append(path)
    # Breadth first, so a tree needing several levels cleaned is cleaned from the
    # top down and each level still carries the path it was found at.
    for depth in sorted(by_depth):
        for folder in by_depth[depth]:
            safety.safe_rename(folder, safety.clean_input_path(folder), skips)

    found_inputs = discover_comic_inputs([in_path])
    for path in found_inputs.all_archives + found_inputs.pdfs:
        safety.safe_rename(path, safety.clean_input_path(path), skips)

    safety.lower_case_extensions(in_path, skips)
    # The one rename that changes a name the user chose - a wrong suffix is
    # corrected either way: the unpack goes by content, and the library stops
    # being told otherwise. Kept, the name stays as it was.
    if not keep_input:
        name_by_content(in_path, skips)


def name_by_content(in_path: str, skips: safety.SkipLog) -> None:
    """Every comic archive renamed to the extension of what it really is: a
    zip called .cbr becomes .cbz, a RAR called .cbz becomes .cbr. Its listing
    and unpacking go by what it is either way; the rename is so the library
    stops saying otherwise. A name already taken is left alone and recorded.
    A plain archive never claimed to be a comic and keeps its name."""
    for path in discover_comic_inputs([in_path], exact_case=True,
                                      include_plain=False).archives:
        real = archives.archive_type_by_content(path)
        stem, _, ext = path.rpartition(".")
        if not real or _COMIC_CONTAINERS[ext] == real:
            continue
        renamed = stem + "." + _COMIC_EXTENSION_OF[real]
        if safety.safe_rename(path, renamed, skips):
            log('  renamed "%s" to "%s": it is a %s archive'
                % (os.path.basename(path), os.path.basename(renamed), real))


COMIC_INPUT_EXTENSIONS = tuple(enums.COMIC_EXTENSIONS) + tuple(
    enums.COMIC_PDF_EXTENSIONS)

def starved_pages(book_dir: str) -> tuple[int, int]:
    """``(starved, measured)`` over the pages of one unpacked book.

    One ``identify -ping`` per page - the header and nothing else - so this is a
    read of a few hundred bytes per page against a book that is already in RAM,
    PREPARE_THREADS of them at once.
    Pages nothing could measure are left out of BOTH counts rather than counted
    as sound: the share is what decides the book's fate, and an unreadable page
    is evidence about neither side of it.
    """
    starved = measured = 0
    pages = _files_matching(book_dir, enums.IMAGE_EXTENSIONS)
    with ThreadPoolExecutor(PREPARE_THREADS) as pool:
        verdicts = list(pool.map(imagebitrate.image_adequacy, pages))
    for verdict in verdicts:
        if verdict == adequacy.UNKNOWN:
            continue
        measured += 1
        if adequacy.is_starved(verdict):
            starved += 1
    return starved, measured


def book_is_starved(starved: int, measured: int) -> bool:
    """Whether that count puts the book past :data:`STARVED_PAGE_PERCENT`.

    A book none of whose pages could be measured is NOT starved: the share is
    undefined, and the answer that converts it is the one that matches what every
    other unmeasurable thing in this repo gets.
    """
    return measured > 0 and starved * 100 > STARVED_PAGE_PERCENT * measured


def _page_limit(max_res: int | str, book: str) -> str:
    """The -m convert-images is given for the pages of <book> under one of
    <max_res>, in pixels.

    For a resolution, an archive's pages count as an A4 sheet high, whatever
    their files name: that is seldom the paper's, and a double page is as high
    as a single one. A PDF knows its paper and was rendered at the resolution
    already, so its pages are held to no less than any page is high."""
    limit = resolutionlimit.parse(str(max_res))
    if not limit.dpi:
        return str(limit)
    if book.lower().endswith(".pdf"):
        return str(ANY_HEIGHT)
    return str(resolutionlimit.Limit(
        max(1, round(limit.dpi * resolutionlimit.A4))))


class Run:
    """One run's settings, and the per-book work that reads them."""

    # Declared, not defaulted: the settings dict supplies every one, so a name
    # it does not carry is still an AttributeError at the read.
    in_path: str
    out_path: str
    script_dir: str
    temp_path: str
    avif_path: str
    counters: "Counters"
    quality: str
    chroma: str
    grayscale: str = DEFAULT_GRAYSCALE
    speed_preset: str
    pages_per_book: int
    # What -m or its setting says, as resolutionlimit.parse() reads it.
    max_res: int | str
    fuzz: str
    # -k pages: the trim and the blank-page drop it ends with are both skipped.
    keep_pages: bool
    # -k input: the rename of an archive to the extension of what it really is
    # is skipped - the unpack goes by content either way.
    keep_input: bool
    # The books already packaged and the .cbz each is in, so a resumed run
    # skips them.
    converted: dict[str, str]
    input_list: str
    stats_file: str
    total: int
    # The phase clock, unset until the phase it times has begun.
    phase_start: float | None
    phase_end: float | None
    # The GPU lane, None when the pages are all encoded on the CPU - and the
    # one setting with a default, since it is made after the rest. It lives in
    # the run's process only: its threads cannot go to a worker.
    lane: "gpulane.Lane | None" = None
    # Where each archive is read into RAM before it is unpacked; "" reads it
    # where it is.
    read_path: str = ""
    # The lane's av1gpu, "" for none: the crop review measures the pages it
    # reads on the card (--identify) rather than decoding each on the CPU.
    card: str = ""
    # Where the empty-page and ad-check vision models' usage is recorded
    # across workers.
    model_meter: str = ""
    ads_meter: str = ""
    # Whether the pages cropped out of line with their book are looked at
    # again before they are encoded (aicomiccrop), and where that model's
    # usage is recorded.
    crop_review: bool = False
    crop_meter: str = ""
    # Under the lane the crop review is made in the run's process, as the book
    # is prepared, so that it can take its turn with the card's encodes
    # (gpulane.Lane.model_turn); the worker then only reads what it decided.
    reviews_ahead: bool = False
    # Where the chapter search's two steps record their model usage
    # (aicomicchapters): reading the pages, and researching what was read.
    chapter_meter: str = ""
    contents_meter: str = ""
    # -R: the chapters of a book that brought its own looked for all the same,
    # and a book converted although its .cbz is there.
    again: redo.Redo = redo.NOTHING
    # Those .cbz, by their place under the output, which the new one takes.
    replaced: frozenset[str] = frozenset()

    def __init__(self, **settings) -> None:
        self.__dict__.update(settings)

    def __getstate__(self) -> dict:
        state = dict(self.__dict__)
        state["lane"] = None
        return state

    def prepare_book(self, record: str, staged: str = ""):
        """The comic this is about, named for every error recorded meanwhile -
        a page of it that fails in RAM, or in the convert-images it starts."""
        with self._about(record):
            return self._prepare_book(record, staged)

    def _about(self, record: str):
        partial_path = record.partition(UNIT)[0]
        return errorlog.working_on(os.path.join(self.in_path, partial_path),
                                   item=partial_path)

    def _prepare_book(self, record: str, staged: str = ""):
        """One book's preparation, in the RUN's process: the unpacking into RAM
        and the starved verdict, while the workers encode the books prepared
        before it. <staged> is the archive's copy the reader made in RAM,
        unpacked in place of the input and removed once it has been.
        ``(item, size)`` for the queue, or None for a book that ends here,
        holding no page. A book already on disk never
        gets this far: split_packaged keeps it out of the queue.

        Its line is said at the START of the unpacking, with where the book
        is going; the steps after it are said as each is done.
        """
        partial_path = record.partition(UNIT)[0]
        book_temp = os.path.join(self.temp_path, partial_path)

        # The whole path as the user gave it, not just the file name: a collection
        # has several "01.cbz" in different series folders, and with parallel
        # workers interleaving their lines it has to say which is being worked on.
        # And the path it is going to, which the collective naming decided.
        self.counters.progress(UNPACKING, "Unpacking: %s\n    into: %s"
                               % (os.path.join(self.in_path, partial_path),
                                  os.path.join(self.out_path,
                                               record.partition(UNIT)[2])))

        # The pages unpacked into RAM, and the encodes made from them, name the
        # comic they came from in any error about one of them.
        source = os.path.join(self.in_path, partial_path)
        errorlog.note_origin(book_temp, source)
        errorlog.note_origin(os.path.join(self.avif_path, partial_path), source)
        staged = staged or source
        try:
            unpacked = extract(staged, book_temp, self.max_res, source=source,
                               threads=PREPARE_THREADS,
                               record=self._source_path(partial_path))
        finally:
            if staged != source:
                shutil.rmtree(os.path.dirname(staged), ignore_errors=True)

        if not os.path.isdir(book_temp):
            comicchapters.take_source(self._source_path(partial_path))
            if unpacked is not None and not unpacked.ok:
                toolcapture.report_failure(
                    unpacked, warning="could not unpack %s"
                    % os.path.basename(partial_path))
            self.counters.note("Skip (no pages): %s"
                               % os.path.basename(partial_path), failed=True)
            self.counters.bump("failedBooks")
            self.counters.pass_over(REVIEWED, ENCODED, PACKAGED)
            return None
        if unpacked is not None and ran_out_of_space(unpacked):
            # The pages are missing because of this machine, not the archive:
            # packaged without them, the book would pass for a finished one.
            unpacked.label = os.path.basename(partial_path)
            toolcapture.report_failure(unpacked)
            comicchapters.take_source(self._source_path(partial_path))
            shutil.rmtree(book_temp, ignore_errors=True)
            self.counters.note("Not packaged (no space left to unpack it): %s"
                               % os.path.basename(partial_path), failed=True)
            self.counters.bump("failedBooks")
            self.counters.pass_over(REVIEWED, ENCODED, PACKAGED)
            return None
        if unpacked is not None and not unpacked.ok:
            # Pages came out, but the unpacker did not finish cleanly. Status 1
            # is unrar's, unzip's and 7-Zip's own word for "done, with
            # warnings"; anything else gave up partway, and the book goes on
            # with the pages before the damage - an error, not a footnote.
            unpacked.label = os.path.basename(partial_path)
            if unpacked.returncode == 1:
                toolcapture.report_warnings(unpacked)
            else:
                toolcapture.report_failure(unpacked)
                if record.partition(UNIT)[2] in self.replaced:
                    # The .cbz that is there may hold every page of it.
                    comicchapters.take_source(self._source_path(partial_path))
                    shutil.rmtree(book_temp, ignore_errors=True)
                    self.counters.note(
                        "Not converted again (it could not be unpacked "
                        "whole): %s" % os.path.basename(partial_path),
                        failed=True)
                    self.counters.bump("failedBooks")
                    self.counters.pass_over(REVIEWED, ENCODED, PACKAGED)
                    return None
        self.counters.bump("pagesFound")

        # Judged before a single page is encoded, because the answer decides
        # whether any of them are.
        starved, measured = starved_pages(book_temp)
        if book_is_starved(starved, measured):
            # Last in the buffer: repackaging is a zip, not an encode.
            return (record, starved, measured), 0
        # The unpacked bytes stand in for how long the encode takes: the queue
        # only needs the ORDER right, and a book's bytes follow its pixels.
        size = sum(entry.stat().st_size for entry in os.scandir(book_temp)
                   if entry.is_file())
        return (record, starved, measured), size

    def finish_book(self, item: tuple):
        """The comic this is about, named for every error recorded meanwhile -
        a page of it that fails in RAM, or in the convert-images it starts."""
        with self._about(item[0]):
            return self._finish_book(item)

    def _finish_book(self, item: tuple) -> None:
        """One prepared book, in a worker: convert, zip, free.

        Under the lane the worker only sorts the pages: each one's encode,
        on the card or the CPU, is listed in the book's lane folder, marked
        ready, and the lane calls :meth:`package_pages` once every page has
        been encoded. The unpacked pages stay until then, since the encoders
        read them where they are."""
        record, starved, measured, lane_folder = item
        partial_path, _, out_rel = record.partition(UNIT)
        book_temp = os.path.join(self.temp_path, partial_path)
        book_avif = os.path.join(self.avif_path, partial_path)
        file_name = os.path.basename(partial_path)

        if book_is_starved(starved, measured):
            self.counters.pass_over(REVIEWED, ENCODED)
            self._repackage_book(book_temp, out_rel, partial_path, file_name,
                                 starved, measured)
            shutil.rmtree(book_temp, ignore_errors=True)
            return

        os.makedirs(os.path.dirname(book_avif) or self.avif_path, exist_ok=True)
        if self.reviews_ahead:
            crops = _crops_file(book_temp)
            crops = crops if os.path.exists(crops) else ""
        else:
            crops = self._review_crops(book_temp, file_name)
        try:
            if not self._convert_pages(book_temp, book_avif, file_name,
                                       lane_folder, crops):
                open(book_avif + INCOMPLETE_SUFFIX, "w").close()
        finally:
            if crops:
                safety.remove_quietly(crops)
            safety.remove_quietly(_gray_file(book_temp))
        if lane_folder:
            open(os.path.join(lane_folder, gpulane.READY), "w").close()
            return
        self.book_encoded(item)
        self.package_pages(item)

    def book_encoded(self, item: tuple) -> None:
        """Every page of a book encoded: said by the worker that converted it,
        or by the lane when the book's last page is out - not when the book is
        packaged, which under -A can be minutes of chapter search later."""
        if not safety.abort_requested():
            self.counters.progress(ENCODED, "Encoded: %s" % os.path.basename(
                item[0].partition(UNIT)[0]))

    def package_pages(self, item: tuple):
        """The comic this is about, named for every error recorded meanwhile -
        a page of it that fails in RAM, or in the convert-images it starts."""
        with self._about(item[0]):
            return self._package_pages(item)

    def _package_pages(self, item: tuple) -> None:
        """A converted book: drop its empty pages, say which are missing,
        zip, free."""
        record = item[0]
        partial_path, _, out_rel = record.partition(UNIT)
        book_temp = os.path.join(self.temp_path, partial_path)
        book_avif = os.path.join(self.avif_path, partial_path)
        file_name = os.path.basename(partial_path)
        source = comicchapters.take_source(self._source_path(partial_path))
        shutil.rmtree(book_temp, ignore_errors=True)
        try:
            os.remove(book_avif + INCOMPLETE_SUFFIX)
            incomplete = True
        except OSError:
            incomplete = False
        # A book the lane gives back after a Ctrl+C may be missing pages the
        # card never got to; it is not packaged as if it were whole.
        if safety.abort_requested():
            shutil.rmtree(book_avif, ignore_errors=True)
            return

        # The empty pages, counted as they are dropped: this is the only place
        # the run learns of them, because the converter counted such a page as
        # converted - it wrote a file and exited 0 - and only its size
        # afterwards says it holds nothing. -k pages keeps the page as it came
        # in, and the small ones are among the pages it keeps.
        empty = kept_small = 0
        if not self.keep_pages:
            # The book's model checks under one time limit, started once the
            # model has the card: a page the model had no time for falls back
            # to the size rule.
            empty, kept_small = drop_empty_pages(
                book_avif, file_name, meter_file=self.model_meter,
                turn=lambda: self._model_turn(llmroster.item_seconds()))
        if empty:
            self.counters.bump("pagesEmpty", empty)
        if kept_small:
            self.counters.bump("pagesSmallKept", kept_small)

        # The pages the lane could not encode at all - the card left them to
        # the CPU, and the CPU wrote nothing - are missing from the book: an
        # error, each one's encode already replayed and kept on its own.
        missing = (self.lane.missing.pop(item[3], 0)
                   if self.lane is not None and len(item) > 3 and item[3]
                   else 0)
        if missing:
            self.counters.bump("pagesMissing", missing)
            runlog.error("%d page(s) of %s could not be encoded and are "
                         "missing from it" % (missing, file_name),
                         kind="output-check",
                         files=[os.path.join(self.in_path, partial_path)])

        if not _files_matching(book_avif, ("avif",)):
            self.counters.note("Skip (nothing converted): %s" % file_name,
                               failed=True)
            self.counters.bump("failedBooks")
            self.counters.pass_over(PACKAGED)
            shutil.rmtree(book_avif, ignore_errors=True)
            return

        # A book short of a page is not packaged at all. Its .cbz would be
        # taken for the finished book by every later run, which skips any book
        # whose archive is on disk, so the page would never be tried again; left
        # out, the book is converted afresh next time.
        if missing or incomplete:
            self.counters.note("Not packaged (pages missing): %s" % file_name,
                               failed=True)
            self.counters.bump("failedBooks")
            self.counters.pass_over(PACKAGED)
            shutil.rmtree(book_avif, ignore_errors=True)
            return

        # Asked only of a book that is being packaged: a model's time is not
        # spent on one left out above. Selected per-book phases run in
        # dependency waves via llmclient.at_once.
        post_phases: tuple[str, ...] = (
            "chapters", chapterphases.IMPROVE, "repack")
        if not self.keep_pages:
            post_phases = ("ads", *post_phases)
        phase_result = apply_book_phases(
            book_avif, file_name, post_phases,
            source=source,
            source_path=os.path.join(self.in_path, partial_path or file_name),
            again=self.again,
            out_name=os.path.basename(out_rel),
            ads_meter=self.ads_meter,
            chapter_meter=self.chapter_meter,
            contents_meter=self.contents_meter,
            ads_turn=lambda pages: self._model_turn(_ads_time_limit(pages)),
            chapter_turn=self._model_turn,
            on_chapter_search=lambda n: self.counters.note(
                "Looking for chapters (%d pages): %s" % (n, file_name)),
            extensions=("avif",),
        )
        if phase_result.ads_dropped:
            self.counters.bump("pagesAds", phase_result.ads_dropped)
        self._record_chapter_outcome(file_name, phase_result.chapter_outcome,
                                     phase_result.chapter_count)
        if self._package(book_avif, out_rel, partial_path, self.avif_path):
            self._count_greys(book_avif, file_name)
            self.counters.bump("packaged")
            self.counters.progress(PACKAGED, "Packaged: %s" % out_rel)
        else:
            self.counters.bump("failedBooks")
            self.counters.pass_over(PACKAGED)

        # The pages are inside the archive on disk now: this book's RAM back
        # before the next one is unpacked into it.
        shutil.rmtree(book_avif, ignore_errors=True)

    def _package(self, book_dir: str, out_rel: str, partial_path: str,
                 stage_root: str) -> bool:
        """The finished book into its .cbz - over the one that is there when
        it is converted again (-R), whose chapters are written down first."""
        cbz = os.path.join(self.out_path, out_rel)
        over = out_rel in self.replaced
        if over and not self.again.keep(out_rel, chapter_lines(
                comicchapters.packaged_chapters(cbz))):
            return False
        if not package_book(book_dir, self.out_path, out_rel, partial_path,
                            stage_root, self.counters, over=over):
            return False
        self.again.done(redo.OUTPUT, os.path.join(self.in_path, partial_path),
                        cbz)
        return True

    def _repackage_book(self, book_temp: str, out_rel: str, partial_path: str,
                        file_name: str, starved: int, measured: int) -> None:
        """A book past the starved share, into a .cbz with its OWN pages.

        The same archive every other book gets - numbered, stored rather than
        deflated, stamped with the archive it came from - so a library converted
        by this command is one shelf of .cbz whether or not a given book was
        worth re-encoding. What differs is only that the pages inside it are the
        ones that came out of the original.
        """
        self.counters.note(
            "Repackaged unconverted (%d of %d page(s) already starved): %s"
            % (starved, measured, file_name))
        source = comicchapters.take_source(self._source_path(partial_path))
        post_phases: tuple[str, ...] = (
            "chapters", chapterphases.IMPROVE, "repack")
        if not self.keep_pages:
            post_phases = ("ads", *post_phases)
        phase_result = apply_book_phases(
            book_temp, file_name, post_phases,
            source=source,
            source_path=os.path.join(self.in_path, partial_path or file_name),
            again=self.again,
            out_name=os.path.basename(out_rel),
            ads_meter=self.ads_meter,
            chapter_meter=self.chapter_meter,
            contents_meter=self.contents_meter,
            ads_turn=lambda pages: self._model_turn(_ads_time_limit(pages)),
            chapter_turn=self._model_turn,
            on_chapter_search=lambda n: self.counters.note(
                "Looking for chapters (%d pages): %s" % (n, file_name)),
            extensions=enums.IMAGE_EXTENSIONS,
        )
        if phase_result.ads_dropped:
            self.counters.bump("pagesAds", phase_result.ads_dropped)
        self._record_chapter_outcome(file_name, phase_result.chapter_outcome,
                                     phase_result.chapter_count)
        if self._package(book_temp, out_rel, partial_path, self.temp_path):
            self.counters.bump("packaged")
            self.counters.bump("repackaged")
            self.counters.progress(PACKAGED, "Packaged: %s" % out_rel)
        else:
            self.counters.bump("failedBooks")
            self.counters.pass_over(PACKAGED)

    def _source_path(self, partial_path: str) -> str:
        """Where what a book's archive said of itself is kept from its
        unpacking to its packaging (comicchapters.source_record)."""
        return (os.path.join(self.avif_path, partial_path)
                + comicchapters.SOURCE_SUFFIX)

    def _record_chapter_outcome(self, file_name: str, outcome: str,
                                count: int) -> None:
        if outcome in ("kept", "improved"):
            self.counters.bump("booksChaptersKept")
            runlog.detail("%s: its own %d chapter(s) kept%s"
                          % (file_name, count, ", with better titles"
                             if outcome == "improved" else ""))
        elif outcome == "written":
            self.counters.bump("booksChaptered")
            runlog.detail("%s: %d chapter(s) written" % (file_name, count))

    def _review_crops(self, book_temp: str, file_name: str) -> str:
        """The second look at the crops of one book's pages, before they are
        encoded: the file of those it changed, for convert-images
        (:data:`CROP_BOXES_VARIABLE`), or "" when it changed none - under -k pages
        included, since that keeps the trim out. A book of so few pages that none can
        stand out is not measured."""
        if self.keep_pages:
            return ""
        if len(_files_matching(book_temp, enums.IMAGE_EXTENSIONS)) < pageframe.MIN_GROUP:
            if self.crop_review:
                self.counters.pass_over(REVIEWED)
            return ""
        return self._decide_crops(book_temp, file_name,
                                  self._measure_crops(book_temp))

    def measure_book(self, record: str) -> list:
        """What the crop review is told of a prepared book's pages, measured
        in the run's process ahead of the review (:attr:`reviews_ahead`)."""
        with self._about(record):
            return self._measure_crops(
                os.path.join(self.temp_path, record.partition(UNIT)[0]))

    def review_measured(self, record: str, pages: list) -> None:
        """The crop review of a book measured by :meth:`measure_book`: the
        crops it changed are left where the book's worker reads them."""
        partial_path = record.partition(UNIT)[0]
        with self._about(record):
            self._decide_crops(os.path.join(self.temp_path, partial_path),
                               os.path.basename(partial_path), pages)

    def _measure_crops(self, book_temp: str) -> list:
        """The book's pages as the crop review sees them, measured on the
        card where it can, the rest on the CPU. Under -g auto the card's call
        measures their colour too, left for convert-images
        (:data:`GRAY_PAGES_VARIABLE`)."""
        paths = _files_matching(book_temp, enums.IMAGE_EXTENSIONS)
        on_card: dict = {}
        with self._card_turn() as card:
            if card:
                on_card = av1gpu.identify(
                    card, [path for path in paths
                           if path.rpartition(".")[2].lower()
                           in av1gpu.EXTENSIONS],
                    [*gpu_trim_arguments("%s%%" % self.fuzz),
                     *(av1gpu.chroma_arguments(card)
                       if self.grayscale == "auto" else ())])
        told = [path for path, entry in on_card.items()
                if imagegray.from_identify(entry) is not None]
        with ThreadPoolExecutor(CROP_MEASURE_THREADS) as pool:
            verdicts = list(pool.map(
                lambda path: imagegray.judge(path, "auto", on_card[path]),
                told))
        gray = {os.path.relpath(path, book_temp).lower(): verdict
                for path, verdict in zip(told, verdicts, strict=True)}
        if gray:
            with open(_gray_file(book_temp), "w", encoding="utf-8") as handle:
                json.dump(gray, handle)
        on_cpu = [path for path in paths if path not in on_card]
        with ThreadPoolExecutor(CROP_MEASURE_THREADS) as pool:
            measured = list(pool.map(
                lambda path: _crop_page(path, book_temp, self.fuzz), on_cpu))
        measured += [_card_page(path, book_temp, on_card[path])
                     for path in paths if path in on_card]
        return [found for found in measured if found is not None]

    def _decide_crops(self, book_temp: str, file_name: str,
                      pages: list) -> str:
        """The pages the trim left whole cropped by their ink, and under -A those that
        stand out reviewed by the model: the file of the crops that change, or ""
        when none does."""
        before = {page.name: page for _path, page in pages}
        frames = pageframe.survey(list(before.values()))
        crops = {}
        for name, page in before.items():
            if page.landscape in frames:
                box, how = ink_crop(page, frames[page.landscape])
                if how:
                    crops[name] = box
                    runlog.detail("%s: %s recropped %s" % (
                        file_name, os.path.splitext(name)[0],
                        pageframe.recropped(page, box, how)))
        looked_at = set(crops)
        if self.crop_review:
            review = aicomiccrop.Review()
            with self._model_turn(llmroster.item_seconds()), \
                    llmclient.guarded("the crop review of %s" % file_name, log):
                review = aicomiccrop.review_book(
                    pages, plan=crop_plan, least=SPECK_CELLS,
                    fuzz="%s%%" % self.fuzz, book_name=file_name,
                    meter_file=self.crop_meter)
            crops.update(review.boxes)
            looked_at.update(review.looked_at)
        changed = {name: box for name, box in crops.items() if box != before[name].box}
        if looked_at:
            became = [pageframe.change(before[name].box, box)
                      for name, box in changed.items()]
            with contextlib.suppress(OSError):
                self.counters.bump("cropsLookedAt", len(looked_at))
                self.counters.bump("cropsTighter", became.count("tighter"))
                self.counters.bump("cropsLooser", became.count("looser"))
        if self.crop_review and not safety.abort_requested():
            self.counters.progress(REVIEWED, "Crops reviewed: %s%s" % (
                file_name, " (%d page(s) recropped)" % len(changed)
                if changed else ""))
        if not changed:
            return ""
        self.counters.bump("pagesRecropped", len(changed))
        decided = _crops_file(book_temp)
        with open(decided, "w", encoding="utf-8") as handle:
            json.dump({name.lower(): [box[2] - box[0], box[3] - box[1],
                                      box[0], box[1]]
                       for name, box in changed.items()}, handle)
        return decided

    @contextlib.contextmanager
    def _model_turn(self, seconds: float | None = None):
        """The model's turn with the lane's card, when there is a lane, and
        <seconds> of time limit for what is asked in it, started once the
        turn has come."""
        with (self.lane.model_turn() if self.lane is not None
              else contextlib.nullcontext()):
            if seconds is None:
                yield
            else:
                with llmclient.time_limit(seconds):
                    yield

    @contextlib.contextmanager
    def _card_turn(self):
        """The av1gpu to measure pages on, or "" to measure them on the CPU:
        none without a card, nor while the model has the lane's card."""
        if not self.card:
            yield ""
        elif self.lane is None:
            yield self.card
        else:
            with self.lane.card_turn() as free:
                yield self.card if free else ""

    def _convert_pages(self, book_temp: str, book_avif: str,
                       file_name: str, lane_folder: str = "",
                       crops: str = "") -> bool:
        """This book's pages, converted by convert-images as its own process -
        with its output kept rather than shown, because a few dozen books' worth
        of its progress would bury this run's own. Replayed when the conversion
        actually fails. With a <lane_folder>, the pages the GPU can take are
        only made ready there.

        Whether it succeeded: convert-images exits non-zero when any page it
        was given could not be converted, so a failure is a book short of a
        page."""
        # Named here rather than inherited: this runs in a worker, which a
        # forkserver started with the environment of its own start - before
        # the run set the stats file, when PDFs were vetted first.
        environment = dict(os.environ, imageStatsFile=self.stats_file)
        if crops:
            environment[CROP_BOXES_VARIABLE] = crops
        gray = _gray_file(book_temp)
        if os.path.exists(gray):
            environment[GRAY_PAGES_VARIABLE] = gray
        # Under the lane the pages are encoded there, and it says this itself.
        reasons = ("" if lane_folder
                   else _gray_reasons_file(self.counters.dir))
        environment[GRAY_REASONS_VARIABLE] = reasons
        if lane_folder:
            environment[LANE_VARIABLE] = lane_folder
            if self.card and av1gpu.supports_identify_chroma(self.card):
                environment[LANE_GRAY_VARIABLE] = "1"
        # -c is the trim and the blank-page drop it ends with: the part -k
        # keeps is both, so a kept run hands the pages over without it.
        # Everything the pages still get - the -m cap, the numbering - is on
        # this side of that question.
        flags = (["-c"] if not self.keep_pages else []) + [
            # -a: every page or none. That command's own default leaves a
            # starved image alone, which is the right answer for a folder of
            # loose pictures and the wrong one inside a book - the decision
            # was already taken above, for the WHOLE book, and a book that
            # got this far is one being converted.
            "-a", "-u", self.chroma, "-g", self.grayscale,
            "-j", self.pages_per_book,
            "-m", _page_limit(self.max_res, file_name),
            "-Q", self.quality, "-s", self.speed_preset, "-f", self.fuzz, book_temp, book_avif]
        argv, env = commands.command_line(
                "convert-images", flags,
                script_dir=self.script_dir, env=environment)
        done = toolcapture.run(argv, file_name, tool="convert-images", env=env,
                               warning="conversion failed for %s" % file_name)
        _say_gray_reasons(reasons, file_name)
        return done.ok

    def _count_greys(self, book_avif: str, file_name: str) -> None:
        """How many of a packaged book's pages went out without colour, read
        from the pages themselves, since the encoder does not always write what
        -g asked for. A count that cannot be kept, on a full scratch disk, is
        no reason to lose the book."""
        written = [imagegray.is_monochrome(path)
                   for path in _files_matching(book_avif, ("avif",))]
        greys, colour = written.count(True), written.count(False)
        if not greys and not colour:
            return
        with contextlib.suppress(OSError):
            self.counters.bump("pagesInGreys", greys)
            self.counters.bump("pagesInColour", colour)
        self.counters.note("%s: %d page(s) in greys, %d in colour"
                           % (file_name, greys, colour))

    def vet_pdf(self, relative: str) -> None:
        """Whether one PDF is a comic, with the numbers the verdict was reached
        on - because "this PDF is not a comic" is a claim the user has to be able
        to check: 2 full-page images in 80 pages is a magazine, 23 in 24 is a
        comic with a credits page."""
        comic, pages, good, dpi = comicpdf.comic_pdf_verdict(
            os.path.join(self.in_path, relative), str(self.max_res))
        with open(os.path.join(self.counters.dir, "pdfList.lock"), "w") as lock, \
                runlog.take_lock(lock):
            share = "%d of %d page(s) hold one full-page image" % (good, pages)
            if comic:
                with open(self.input_list, "a") as handle:
                    handle.write(relative + "\0")
                runlog.say("Comic: %s (%s, rendering at %d dpi)\n"
                           % (relative, share, dpi))
            elif pages <= 0:
                # No page count at all - a damaged file, or the poppler tools
                # missing, which was said above - so there is no share to give.
                sys.stderr.write("Not a comic, skipped: %s (its pages could not "
                                 "be read)\n" % relative)
            else:
                runlog.say("Not a comic, skipped: %s (%s)\n"
                           % (relative, share))
            sys.stderr.flush()
        self.counters.bump("pdf.comic" if comic else "pdf.other")


def _card_page(path: str, book_temp: str, entry: dict):
    """``(path, page)`` for the crop review, from what the card measured of
    the page (:func:`av1gpu.identify`): the page as its trim leaves it, specks
    left out, named as convert-images will know it - None for a page it found
    blank or answered for in a way this cannot read."""
    try:
        width, height = int(entry["width"]), int(entry["height"])
        trim = entry["trim"]
        if trim["verdict"] == "blank":
            return None
        box = _geometry_box(trim["box"]) if trim.get("box") else None
        output = _geometry_box(trim["keep"])
        corners = [("srgb(%d,%d,%d)" % tuple(round(value)
                                             for value in corner["rgb"]),
                    float(corner["lightness"]))
                   for corner in trim["corners"]]
    except (KeyError, TypeError, ValueError, IndexError):
        return None
    if output is None or len(corners) != 4:
        return None
    colour, lightness = max(corners, key=lambda corner: corner[1])
    return path, pageframe.Page(
        os.path.relpath(path, book_temp), width, height, output, box,
        colour if lightness >= LIGHTNESS_THRESHOLD else "",
        sorted(corners, key=lambda corner: corner[1])[1][1] >= LIGHTNESS_THRESHOLD)


def _geometry_box(text: str):
    """``WxH+X+Y`` as a box, (left, top, right, bottom); None when it is not
    one."""
    size, _, offsets = str(text).partition("+")
    try:
        width, height = (int(part) for part in size.split("x"))
        left, top = (int(part) for part in offsets.split("+"))
    except ValueError:
        return None
    return left, top, left + width, top + height


def _crop_page(path: str, book_temp: str, fuzz):
    """``(path, page)`` for the crop review: the page as the -c trim would
    leave it (:func:`trim_verdict`, with the margin given back as the lane
    gives it, and the specks in a paper margin left out as the trim leaves
    them out), named as convert-images will know it - None for a page that
    cannot be read or that the trim would drop as blank."""
    found = pageink.measure(path, "%s%%" % fuzz)
    if found is None:
        return None
    width, height, box, corners = found
    margin = sorted(corners, key=lambda corner: corner[1])[1]
    if box is not None and margin[1] >= LIGHTNESS_THRESHOLD:
        box = pageink.box_without_specks(path, margin[0], "%s%%" % fuzz, width,
                                         height, box, SPECK_CELLS)
        if box is None:
            return None
    cut = (box[2] - box[0], box[3] - box[1]) if box else (0, 0)
    verdict, _colour, border, _lightness = trim_verdict(
        width, height, cut,
        lambda: sorted(corners, key=lambda corner: corner[1])[1])
    if verdict == "blank":
        return None
    output = (0, 0, width, height)
    if verdict == "trimmed" and box is not None:
        output = (max(0, box[0] - border), max(0, box[1] - border),
                  min(width, box[2] + border), min(height, box[3] + border))
    colour, lightness = max(corners, key=lambda corner: corner[1])
    return path, pageframe.Page(
        os.path.relpath(path, book_temp), width, height, output, box,
        colour if lightness >= LIGHTNESS_THRESHOLD else "",
        margin[1] >= LIGHTNESS_THRESHOLD)


def ink_crop(page: pageframe.Page, frame: pageframe.Frame) -> tuple[pageink.Box, str]:
    """The crop of a page that the trim left whole because it took too much of it, or
    almost nothing on one side, and how it was found: ``(page.box, "")`` where it
    stays as it is. A page that was trimmed keeps that crop.

    It is the trim's own box with the margin given back; or the book's usual <frame>
    around content smaller than :data:`FRAME_SHARE` of it, so that a page holding one
    small picture is cropped like its neighbours rather than enlarged to fill the
    screen. Smaller in one direction is enough: a tall, narrow picture gets the frame's
    width and keeps its own height."""
    as_it_is = page.box, ""
    if not page.whole or page.trim is None or not page.plain:
        return as_it_is
    margin = _margin(page)
    left, top, right, bottom = page.trim
    usual_w, usual_h = frame.size(page)
    if (right - left + 2 * margin < FRAME_SHARE * usual_w
            or bottom - top + 2 * margin < FRAME_SHARE * usual_h):
        box = pageframe.framed(page.trim, margin, frame, page)
        how = "framed like the book's other pages"
    else:
        box = pageframe.around(page.trim, margin, page)
        how = "cropped to its ink without specks"
    if pageframe.area(box) > (1 - LEAST_CROP) * pageframe.area(page.box):
        return as_it_is
    return box, how


def _margin(page: pageframe.Page) -> int:
    """The margin the trim gives back around what is on <page>, in pixels."""
    return min(page.width * MIN_TRIM_PERCENT // 100,
               page.height * MIN_TRIM_PERCENT // 100)


def crop_plan(page: pageframe.Page, frame: pageframe.Frame,
              mask: pageink.Mask) -> aicomiccrop.Plan | None:
    """The crop of a page that stands out from its book's <frame>, never looser than
    the one it has: :func:`ink_crop`, and the bands of its speck-free <mask> at the
    edges where it is still larger than the frame, for judging. None when the mask
    holds no ink."""
    cells = mask.bounds()
    if cells is None:
        return None
    content = mask.to_page(cells)
    if page.trim is not None:
        content = (max(content[0], page.trim[0]), max(content[1], page.trim[1]),
                   min(content[2], page.trim[2]), min(content[3], page.trim[3]))
        if content[0] >= content[2] or content[1] >= content[3]:
            return None
    box, how = ink_crop(page, frame)
    width, height = page.share(box)
    sides: list[str] = []
    if width - frame.width > frame.tolerance_w:
        sides += ["left", "right"]
    if height - frame.height > frame.tolerance_h:
        sides += ["top", "bottom"]
    return aicomiccrop.Plan(page, box, how,
                            pageframe.bands(mask, content, _margin(page), sides))


def _crops_file(book_temp: str) -> str:
    """Where the crop review leaves the crops it changed in a book."""
    return book_temp.rstrip(os.sep) + ".crops.json"


def _gray_file(book_temp: str) -> str:
    """Where the crop review's measuring leaves which pages are greyscale."""
    return book_temp.rstrip(os.sep) + ".gray.json"


def _gray_reasons_file(folder: str) -> str:
    """A new file in <folder> where convert-images leaves how a book's pages
    went out, or "" when nobody will read it or it cannot be made. Not named
    after the book, whose name may leave no room for more."""
    if not runlog.tells_details():
        return ""
    try:
        handle, path = tempfile.mkstemp(prefix="greys.", dir=folder)
    except OSError:
        return ""
    os.close(handle)
    return path


def _say_gray_reasons(path: str, file_name: str) -> None:
    """How convert-images says at <path> its pages went out, said by the book
    they are in, and the file removed. Nothing for no <path>."""
    if not path:
        return
    try:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                page, verdict = json.loads(line)
                runlog.detail("%s: %s - %s" % (file_name, page, verdict))
    except (OSError, ValueError):
        pass
    safety.remove_quietly(path)


def drop_empty_pages(book_avif: str, file_name: str, *,
                     meter_file: str = "",
                     check_blank=None,
                     turn=contextlib.nullcontext,
                     extensions: tuple[str, ...] = ("avif",)) -> tuple[int, int]:
    """Drop empty AVIF pages in ``book_avif``, returning ``(dropped, kept)``.

    Without AI (``comicEmptyPageLlm=off`` or no vision model configured), the
    status-quo size-only rule applies unchanged: pages under
    :data:`MIN_PAGE_SIZE` (10 KiB) are dropped and larger pages are untouched.

    When AI checking is active (or a custom ``check_blank`` is supplied), the
    hard size rule is eased to :data:`AI_CANDIDATE_PAGE_SIZE` (40 KiB) so the
    vision model judges whether each small candidate has real comic-book
    content worth keeping. ``True`` drops the page, ``False`` keeps it (counting
    sub-10 KiB saves in ``kept``), and ``None`` falls back to the 10 KiB
    size-only rule.

    The model is asked about the book's candidates together, in batches
    (:func:`aicomicpage.are_blank`); a custom ``check_blank`` is asked a
    page at a time. Either is asked inside ``turn()``, and only when there
    is a candidate to ask about.
    """
    models: list[llmclient.Llm] = []
    if check_blank is None:
        models = aicomicpage.resolve_models()
        ai_active = bool(models)
    else:
        ai_active = True
    threshold = AI_CANDIDATE_PAGE_SIZE if ai_active else MIN_PAGE_SIZE
    wanted = tuple("." + ext.lower() for ext in extensions)
    candidates: list[tuple[str, str, int]] = []
    for parent, _dirs, names in os.walk(book_avif):
        for name in sorted(names):
            if not name.lower().endswith(wanted):
                continue
            path = os.path.join(parent, name)
            try:
                size = os.path.getsize(path)
            except OSError:
                continue
            if size < threshold:
                candidates.append((path, name, size))

    # A check that breaks is no verdict: the size rule decides, and the book
    # is still packaged.
    verdicts: list[bool | None] = [None] * len(candidates)
    if check_blank is not None and candidates:
        with turn():
            for at, (path, name, _size) in enumerate(candidates):
                with llmclient.guarded("the blank-page check of %s: %s"
                                       % (file_name, name), log):
                    verdicts[at] = check_blank(path, book_name=file_name,
                                               page_name=name,
                                               meter_file=meter_file)
    elif ai_active and candidates:
        with turn(), \
                llmclient.guarded("the blank-page check of %s" % file_name, log):
            verdicts = aicomicpage.are_blank(
                [path for path, _name, _size in candidates],
                book_name=file_name,
                page_names=[name for _path, name, _size in candidates],
                models=models, meter_file=meter_file)

    dropped = 0
    kept = 0
    for (path, name, size), verdict in zip(candidates, verdicts, strict=True):
        if verdict is False:
            if size < MIN_PAGE_SIZE:
                kept += 1
            runlog.detail("%s: %s - kept small page - its encode is %s, under %s"
                          % (file_name, name, formatting.fmt_bytes(size),
                             formatting.fmt_bytes(threshold)))
            continue
        if verdict is None and size >= MIN_PAGE_SIZE:
            continue
        try:
            os.remove(path)
        except OSError:
            continue
        dropped += 1
        reason = ("dropped empty (confirmed blank)"
                  if verdict is True else "dropped empty")
        runlog.detail("%s: %s - %s - its encode is %s, under %s"
                      % (file_name, name, reason, formatting.fmt_bytes(size),
                         formatting.fmt_bytes(threshold)))
    return dropped, kept


def _ads_time_limit(page_count: int) -> float:
    """Time budget for checking ``page_count`` pages for ads: one item's
    time for every :data:`aicomicads.PAGES_PER_ITEM` pages."""
    items = max(1, (page_count + aicomicads.PAGES_PER_ITEM - 1)
                // aicomicads.PAGES_PER_ITEM)
    return llmroster.item_seconds() * items


def report_empty_page_model(meter_file: str) -> None:
    """What the vision model was asked about small pages over the run, said
    only when at least one request was made."""
    if not meter_file:
        return
    spans, tally = modelmeter.gathered(meter_file)
    if tally.requests:
        runlog.say("Empty-page model: %s\n"
                   % modelmeter.rate_line("all", spans.seconds, tally))


def report_ads_model(meter_file: str) -> None:
    """What the vision model was asked about advertisement pages over the run,
    said only when at least one request was made."""
    if not meter_file:
        return
    spans, tally = modelmeter.gathered(meter_file)
    if tally.requests:
        runlog.say("Ad-check model: %s\n"
                   % modelmeter.rate_line("all", spans.seconds, tally))


def report_crop_model(meter_file: str) -> None:
    """What the crop review asked its model over the run, said only when at
    least one request was made."""
    if not meter_file:
        return
    spans, tally = modelmeter.gathered(meter_file)
    if tally.requests:
        runlog.say("Crop-review model: %s\n"
                   % modelmeter.rate_line("all", spans.seconds, tally))


def report_crops(counters: Counters, meter_file: str) -> None:
    """What the crop review changed over the run, said only when it looked at
    a page again."""
    looked_at = counters.read("cropsLookedAt")
    if not looked_at:
        return
    tighter, looser = counters.read("cropsTighter"), counters.read("cropsLooser")
    requests = modelmeter.gathered(meter_file)[1].requests if meter_file else 0
    runlog.say("Crops: %d page(s) looked at again, %d tighter, %d looser, %d "
               "as they were; %d model request(s)\n"
               % (looked_at, tighter, looser, looked_at - tighter - looser,
                  requests))


def report_chapter_model(meter_file: str, contents_file: str = "") -> None:
    """What the chapter search asked its models over the run - the vision
    model that read the pages, the searching one that researched them - each
    said only when at least one request was made."""
    for label, path in (("Chapter-search model", meter_file),
                        ("Chapter-research model", contents_file)):
        if not path:
            continue
        spans, tally = modelmeter.gathered(path)
        if tally.requests:
            runlog.say(label + ": %s\n"
                       % modelmeter.rate_line("all", spans.seconds, tally))


def chapter_lines(chapters: Iterable[comicchapters.ComicChapter]) -> list[str]:
    """A book's chapters as they are written down before others take their
    place: each one's first page and its title."""
    return ["%d %s" % (chapter.first_page + 1, chapter.title)
            for chapter in chapters]


def _input_chapters(book_dir: str, source: dict) -> list:
    """The chapters a book arrived with (comicchapters.input_chapters), on
    its pages in the order _number_pages is about to number them."""
    if not source:
        return []
    return comicchapters.input_chapters(
        source, sorted((entry.path for entry in os.scandir(book_dir)
                        if entry.is_file()), key=page_key))


def _better_titles(kept: Sequence, file_name: str, meter_file: str) -> list[str]:
    """The titles of the chapters a book brought along, made better."""
    titles = [chapter.title for chapter in kept]
    with llmclient.time_limit(llmroster.item_seconds()), llmclient.guarded(
            "the look over the chapter titles of %s" % file_name, log):
        titles = chapterimprove.improved(
            titles, os.path.splitext(file_name)[0], meter_file=meter_file)
    return titles


def _number_pages(book_dir: str) -> None:
    """A book's pages renamed 01, 02, 03 ... in their reading order, so every
    reader shows them in that order whatever their names said. Per folder by
    nature, so it needs nothing from the other books and is done just before
    the book is packaged."""
    numbering.number_files_in_folder(
        book_dir,
        [entry.path for entry in os.scandir(book_dir) if entry.is_file()],
        announce=False, key=page_key)


def remap_chapters_after_drops(
    chapters,
    total_pages: int,
    dropped_indices: set[int],
) -> list:
    """Shift chapter start indices after removing ``dropped_indices`` from a
    ``total_pages``-page book. A chapter starting on a dropped page moves to
    the next surviving page; duplicate starts collapse to one."""
    if not chapters or not dropped_indices:
        return list(chapters)
    surviving = [i for i in range(total_pages) if i not in dropped_indices]
    if not surviving:
        return []
    new_index = {orig: pos for pos, orig in enumerate(surviving)}
    remapped = []
    seen_pos: set[int] = set()
    for chapter in chapters:
        pos = None
        for orig in range(chapter.first_page, total_pages):
            if orig in new_index:
                pos = new_index[orig]
                break
        if pos is None or pos in seen_pos:
            continue
        seen_pos.add(pos)
        remapped.append(comicchapters.ComicChapter(pos, chapter.title))
    return remapped


def _ordered_pages(book_dir: str,
                   extensions: tuple[str, ...] = ("avif",)) -> list[str]:
    wanted = tuple("." + ext.lower() for ext in extensions)
    return sorted(
        (
            os.path.join(parent, name)
            for parent, _dirs, names in os.walk(book_dir)
            for name in names
            if name.lower().endswith(wanted)
        ),
        key=page_key,
    )


def _name_in_folder(source_path: str, file_name: str) -> str:
    """``file_name`` with the folder the book is in, which often is what names
    the series ("Series/05.cbz"): a model asked for ads has to tell the book's
    own title from another's."""
    folder = os.path.basename(os.path.dirname(source_path))
    return "%s/%s" % (folder, file_name) if folder else file_name


def _detect_ads(
    pages: list[str], file_name: str, *,
    chapters=(), models=(), meter_file: str = "", turn=None,
) -> list[aiads.Verdict | None]:
    verdicts: list[aiads.Verdict | None] = [None] * len(pages)
    turn_ctx = (
        turn(len(pages)) if turn is not None else contextlib.nullcontext()
    )
    with turn_ctx, llmclient.guarded("the ad check of %s" % file_name, log):
        verdicts = aicomicads.verdicts(
            pages, book_name=file_name, chapters=chapters, models=models, meter_file=meter_file)
    return verdicts


def _scan_pages(pages: list[str], file_name: str, *, models,
                meter_file: str = "", turn=None) -> aicomicscan.Scan:
    """The verdict on each of a book's ``pages`` as an ad, and what each starts,
    from one look at each (aicomicscan); no verdicts and nothing read when that
    fails."""
    scan = aicomicscan.Scan([None] * len(pages), None)
    turn_ctx = (
        turn(len(pages)) if turn is not None else contextlib.nullcontext()
    )
    with turn_ctx, llmclient.guarded(
            "the ad and chapter check of %s" % file_name, log):
        scan = aicomicscan.scan_pages(
            pages, book_name=file_name, models=models, meter_file=meter_file)
    return scan


def _apply_ad_verdicts(pages: list[str], verdicts: list[aiads.Verdict | None],
                       file_name: str) -> set[int]:
    """The pages found to be ads deleted, and their indices. A page named as
    the book's cover stays, whatever the model took it for."""
    dropped: set[int] = set()
    for index in aiads.to_drop(
            verdicts, aicomicads.KIND, paths=pages, name=file_name,
            protected=[at for at, page in enumerate(pages)
                       if is_cover_name(page)]):
        try:
            os.remove(pages[index])
        except OSError as error:
            log("%s: %s could not be removed: %s"
                % (file_name, os.path.basename(pages[index]), error))
            continue
        dropped.add(index)
    return dropped


def _find_chapters(
    pages: list[str], file_name: str, *,
    source: dict | None = None, source_path: str = "", out_name: str = "",
    chapter_meter: str = "", contents_meter: str = "",
    turn=None, on_search=None, reads=None,
) -> list:
    """The chapters of a book's ``pages``; ``reads`` are the pages as a scan
    already read them (:func:`_scan_pages`), which are not looked at again."""
    if on_search is not None and reads is None:
        on_search(len(pages))
    chapters: list = []
    with (turn() if turn is not None else contextlib.nullcontext()), \
            llmclient.guarded("the chapter search of %s" % file_name, log):
        account = aicomicchapters.account(
            source_path or file_name, out_name or file_name,
            (source or {}).get("metadata") or {})
        chapters = aicomicchapters.find_comic_chapters(
            pages, book_name=file_name, account=account,
            meter_file=chapter_meter,
            contents_meter_file=contents_meter, reads=reads)
    return list(chapters or ())


@dataclass(frozen=True)
class BookPhase:
    """One per-book phase with its prerequisite phase names."""

    name: str
    after: tuple[str, ...]
    run: Callable[[], None]


@dataclass
class BookPhaseResult:
    """Outcome of :func:`apply_book_phases` for one unpacked book."""

    empty_dropped: int = 0
    small_kept: int = 0
    all_empty: bool = False
    ads_dropped: int = 0
    chapter_outcome: str = "off"
    chapter_count: int = 0


def run_phase_waves(phases: Sequence[BookPhase]) -> None:
    """Run ``phases`` respecting each phase's ``after`` dependencies.

    Phases whose prerequisites (among the selected phases) are satisfied form
    a wave and run concurrently through :func:`llmclient.at_once`, sharing the
    model's request lanes via :mod:`medialib.lib.runcontext`.
    """
    remaining = {phase.name: phase for phase in phases}
    done: set[str] = set()
    while remaining:
        ready = [
            phase for phase in remaining.values()
            if all(dep not in remaining or dep in done for dep in phase.after)
        ]
        if not ready:
            raise ValueError("cyclic book phases: %s"
                             % ", ".join(sorted(remaining)))
        llmclient.at_once(ready, lambda phase: phase.run(), len(ready))
        for phase in ready:
            done.add(phase.name)
            remaining.pop(phase.name, None)


def apply_book_phases(
    book_dir: str, file_name: str, phases: Sequence[str], *,
    source: dict | None = None,
    source_path: str = "",
    out_name: str = "",
    empty_meter: str = "",
    ads_meter: str = "",
    chapter_meter: str = "",
    contents_meter: str = "",
    empty_turn=None,
    ads_turn=None,
    chapter_turn=None,
    on_chapter_search=None,
    extensions: tuple[str, ...] = ("avif",),
    finalize: bool = False,
    again: redo.Redo = redo.NOTHING,
) -> BookPhaseResult:
    """Run the selected per-book ``phases`` (a subset of ``empty``, ``ads``,
    ``chapters``, ``improve-chapters``, ``repack``) on ``book_dir`` in dependency waves via
    :func:`run_phase_waves`.

    Shared by full ``convert-comics`` runs and ``-O`` phase runs. Where
    ``ads`` and ``chapters`` are both to look at the book's pages, one scan
    (:func:`_scan_pages`) answers for both, and ``chapters`` only researches
    what it read. Page drops, chapter remapping, numbering, and
    chapter writing are applied in the finalization step after them.
    ``again`` (-R) looks for the chapters of a book that brought its own too,
    and the new ones take their place.
    """
    selected = frozenset(phases)
    do_empty = "empty" in selected
    do_ads = "ads" in selected
    do_chapters = "chapters" in selected
    do_improve = chapterphases.IMPROVE in selected
    do_repack = "repack" in selected
    ways = comicchapters.styles()
    fields = (source or {}).get("fields") or ()

    result = BookPhaseResult()
    state: dict = {
        "pages": [],
        "kept": [],
        "ad_verdicts": [],
        "raw_chapters": [],
        "scan": None,
    }

    def snapshot_pages() -> None:
        state["pages"] = _ordered_pages(book_dir, extensions)
        state["kept"] = _input_chapters(book_dir, source) if source else []

    def step_empty() -> None:
        dropped, kept_small = drop_empty_pages(
            book_dir, file_name, meter_file=empty_meter,
            turn=empty_turn, extensions=extensions)
        result.empty_dropped = dropped
        result.small_kept = kept_small
        if dropped and not _files_matching(book_dir, extensions):
            result.all_empty = True
            return
        snapshot_pages()

    def looks_for_chapters() -> bool:
        pages = state["pages"]
        return bool(ways and pages
                    and (not state["kept"] or again.wants(redo.CHAPTERS))
                    and aicomicchapters.enabled()
                    and aicomicchapters.wanted(len(pages)))

    def step_scan() -> None:
        if result.all_empty or not looks_for_chapters():
            return
        models = aiads.models_for(aicomicads.KIND)
        if not models:
            return
        pages = state["pages"]
        if on_chapter_search is not None:
            on_chapter_search(len(pages))
        state["scan"] = _scan_pages(
            pages, _name_in_folder(source_path, file_name), models=models,
            meter_file=ads_meter, turn=ads_turn)
        state["ad_verdicts"] = state["scan"].verdicts

    def step_ads() -> None:
        if result.all_empty or state["scan"] is not None:
            return
        pages = state["pages"]
        ads_models = aiads.models_for(aicomicads.KIND) if pages else []
        if not ads_models:
            return
        state["ad_verdicts"] = _detect_ads(
            pages, _name_in_folder(source_path, file_name),
            chapters=state["kept"], models=ads_models,
            meter_file=ads_meter, turn=ads_turn)

    def step_chapters() -> None:
        if result.all_empty or not looks_for_chapters():
            return
        scan = state["scan"]
        if scan is not None and scan.reads is None:
            return
        state["raw_chapters"] = _find_chapters(
            state["pages"], file_name,
            reads=scan.reads if scan is not None else None,
            source=source, source_path=source_path, out_name=out_name,
            chapter_meter=chapter_meter, contents_meter=contents_meter,
            turn=chapter_turn, on_search=on_chapter_search)

    def step_finalize() -> None:
        if result.all_empty:
            return
        pages = state["pages"]
        kept = state["kept"]
        dropped_indices: set[int] = set()
        if state["ad_verdicts"]:
            dropped_indices = _apply_ad_verdicts(pages, state["ad_verdicts"],
                                                 file_name)
            result.ads_dropped = len(dropped_indices)
            if dropped_indices and source:
                kept = _input_chapters(book_dir, source)

        found_chapters: list = []
        if state["raw_chapters"]:
            remapped = remap_chapters_after_drops(
                state["raw_chapters"], len(pages), dropped_indices)
            if len(remapped) >= 2:
                found_chapters = remapped

        if found_chapters and kept:
            # Under its own folder's name, which tells one series from another.
            folder = os.path.basename(os.path.dirname(source_path))
            if again.keep(os.path.join(folder, file_name),
                          chapter_lines(kept)):
                kept = []
            else:
                found_chapters = []

        improved = False
        if do_improve and kept and ways and not found_chapters:
            titles = _better_titles(kept, file_name, contents_meter)
            improved = titles != [chapter.title for chapter in kept]
            kept = [chapter._replace(title=title)
                    for chapter, title in zip(kept, titles, strict=True)]

        should_finalize = (
            finalize or do_repack or result.empty_dropped > 0
            or result.ads_dropped > 0 or bool(found_chapters) or improved
        )
        if should_finalize:
            _number_pages(book_dir)

        if not do_chapters:
            if should_finalize and kept and ways:
                comicchapters.write_comic_chapters(book_dir, kept, ways, fields)
            result.chapter_outcome = "improved" if improved else "off"
            result.chapter_count = len(kept) if improved else 0
            return

        if not ways:
            result.chapter_outcome = "off"
            return
        if kept:
            if should_finalize:
                if comicchapters.write_comic_chapters(book_dir, kept, ways, fields):
                    result.chapter_outcome = "improved" if improved else "kept"
                    result.chapter_count = len(kept)
                else:
                    result.chapter_outcome = "none"
            else:
                result.chapter_outcome = "kept"
                result.chapter_count = len(kept)
            return
        if found_chapters:
            if comicchapters.write_comic_chapters(book_dir, found_chapters,
                                                  ways, fields):
                result.chapter_outcome = "written"
                result.chapter_count = len(found_chapters)
            else:
                result.chapter_outcome = "none"
            return
        surviving_count = len(pages) - len(dropped_indices)
        if not surviving_count or not aicomicchapters.wanted(surviving_count):
            result.chapter_outcome = "short"
        elif not aicomicchapters.enabled():
            result.chapter_outcome = "off"
        else:
            result.chapter_outcome = "none"

    if not do_empty:
        snapshot_pages()

    steps: list[BookPhase] = []
    if do_empty:
        steps.append(BookPhase("empty", (), step_empty))
    if do_ads and do_chapters:
        steps.append(BookPhase("scan", ("empty",), step_scan))
    if do_ads:
        steps.append(BookPhase("ads", ("empty", "scan"), step_ads))
    if do_chapters:
        # Not beside the ads: where both are asked for, the scan leaves only
        # one of them anything to ask, which then has all the book's lanes.
        steps.append(BookPhase("chapters", ("empty", "scan", "ads"),
                               step_chapters))
    steps.append(BookPhase("finalize", ("empty", "ads", "chapters"),
                           step_finalize))
    run_phase_waves(steps)
    return result


class _Reader:
    """The input's one reader: every archive of the run read whole into
    <read_path>, in the order given, back to back, up to
    :data:`READ_AHEAD_VARIABLE`'s bytes ahead of what :meth:`release` has
    given back. :meth:`take` hands over one archive's copy - ``(path,
    size)`` - once it is read; the input itself and 0 when there was nowhere
    to read it to, the copy failed, or the run is stopping, which leaves the
    unpacker to read it and say what is wrong."""

    def __init__(self, sources: list, read_path: str) -> None:
        self.read_path = read_path
        self.room = threading.Condition()
        self.held = 0
        self.stopping = False
        self.budget = settings.number(READ_AHEAD_VARIABLE)
        self.copies: list[Future] = [Future() for _ in sources]
        self.thread = threading.Thread(target=self._read, args=(sources,),
                                       name="input-reader", daemon=True)
        self.thread.start()

    def take(self, index: int) -> tuple:
        return self.copies[index].result()

    def release(self, size: int) -> None:
        with self.room:
            self.held -= size
            self.room.notify_all()

    def stop(self) -> None:
        with self.room:
            self.stopping = True
            self.room.notify_all()
        self.thread.join()

    def _read(self, sources: list) -> None:
        for index, source in enumerate(sources):
            with self.room:
                # One archive is always let through, however large: the
                # budget only keeps the reader from running further ahead.
                while (self.held > 0 and self.held >= self.budget
                       and not self.stopping
                       and not safety.abort_requested()):
                    self.room.wait(0.5)
                halted = self.stopping or safety.abort_requested()
            copy = (source, 0) if (halted or not self.read_path
                                   or os.path.isdir(source)) \
                else self._copy(source)
            with self.room:
                self.held += copy[1]
            self.copies[index].set_result(copy)

    def _copy(self, source: str) -> tuple:
        folder = tempfile.mkdtemp(dir=self.read_path)
        staged = os.path.join(folder, os.path.basename(source))
        errorlog.note_origin(folder, source)
        try:
            shutil.copyfile(source, staged)
            return staged, os.path.getsize(staged)
        except OSError:
            shutil.rmtree(folder, ignore_errors=True)
            return source, 0


def _prepared_books(state: Run, book_list: list):
    """The queue's producer: every book that still needs a worker, prepared,
    in the order they were found.

    With a lane, a book to be converted gets a lane folder, and the next book
    is unpacked as soon as either of the lane's sides is short of work and
    there is RAM to hold it. Which side asked does not pick the book: nearly
    every page goes to the card, and the CPU's encoders take the card's pages
    when they have none of their own.

    PREPARE_BOOKS are unpacked at once and handed over in the order they were
    found, so the next ones go on unpacking while the queue has not yet asked
    for them. Only the oldest is waited for when the lane has no room - the
    others start once it has. Their archives are read by the one reader, which
    goes on reading while they unpack.

    Under the lane's crop review a prepared book is also measured, on the
    card, and then reviewed by the model on threads of their own
    (REVIEW_BOOKS), so the unpacking goes on while the reviews wait for the
    model's turn: books are unpacked and measured as far as RAM allows, and
    the model then reviews them all in one turn (gpulane.Lane.model_turn)."""
    ordered = collections.deque(enumerate(book_list))
    preparing: collections.deque = collections.deque()
    unpacking: set = set()
    reader = _Reader([os.path.join(state.in_path, record.partition(UNIT)[0])
                      for record in book_list], state.read_path)
    # A book whose crop review will ask the model is counted by the lane from
    # when it is handed over: until it is measured, the model's turn waits
    # for it; until it is reviewed, the turn lasts (gpulane.Lane.preparing).
    reviewed = (state.lane if state.reviews_ahead and state.crop_review
                and not state.keep_pages else None)

    def unpack(index: int, record: str):
        staged, size = reader.take(index)
        try:
            if safety.abort_requested():
                return None
            return state.prepare_book(record, staged)
        finally:
            reader.release(size)

    def prepare(index: int, record: str):
        try:
            return unpack(index, record)
        finally:
            if reviewed is not None:
                reviewed.prepared()

    def measure(index: int, record: str):
        assert reviewed is not None
        try:
            prepared = unpack(index, record)
            pages = None
            if prepared is not None and not safety.abort_requested() \
                    and not book_is_starved(*prepared[0][1:]):
                pages = state.measure_book(record)
            return prepared, pages
        finally:
            reviewed.measured()

    def review(measuring: Future, done: Future) -> None:
        assert reviewed is not None
        try:
            prepared, pages = measuring.result()
            if pages is not None:
                state.review_measured(prepared[0][0], pages)
            done.set_result(prepared)
        except BaseException as error:
            done.set_exception(error)
        finally:
            reviewed.prepared()

    def hand_over(index: int, record: str) -> Future:
        if reviewed is None:
            future = pool.submit(prepare, index, record)
            unpacking.add(future)
            return future
        reviewed.preparing()
        measuring = pool.submit(measure, index, record)
        unpacking.add(measuring)
        done: Future = Future()

        def measured(finished: Future) -> None:
            # A book the run's ending cancelled before its measuring or its
            # review began is still counted out, or the lane would wait for
            # it.
            if finished.cancelled():
                reviewed.measured()
                reviewed.prepared()
                done.cancel()
                return
            reviews.submit(review, finished, done).add_done_callback(
                cancelled_review)

        def cancelled_review(ran: Future) -> None:
            if ran.cancelled():
                reviewed.prepared()
                done.cancel()

        measuring.add_done_callback(measured)
        return done

    def may_hand_over() -> bool:
        busy = {future for future in unpacking if not future.done()}
        unpacking.intersection_update(busy)
        if len(busy) >= PREPARE_BOOKS:
            return False
        if reviewed is None and len(preparing) >= PREPARE_BOOKS:
            return False
        if state.lane is not None:
            if not preparing:
                state.lane.wait_for_room()
            elif not state.lane.has_room():
                return False
        return True

    pool = ThreadPoolExecutor(PREPARE_BOOKS, thread_name_prefix="prepare")
    reviews = ThreadPoolExecutor(REVIEW_BOOKS, thread_name_prefix="review")
    try:
        while ordered or preparing:
            while ordered and may_hand_over():
                if safety.abort_requested():
                    return
                preparing.append(hand_over(*ordered.popleft()))
            if reviewed is not None and ordered:
                # The oldest is waited for, but no longer than it takes an
                # unpacking to end or the lane to have room for another.
                wait([preparing[0], *unpacking], timeout=_HAND_OVER_POLL,
                     return_when=FIRST_COMPLETED)
                if not preparing[0].done():
                    continue
            prepared = preparing.popleft().result()
            if prepared is None or safety.abort_requested():
                continue
            (record, starved, measured), size = prepared
            folder = ""
            if state.lane is not None and not book_is_starved(starved,
                                                              measured):
                folder = state.lane.folder()
                state.lane.expect(folder, (record, starved, measured, folder))
            yield (record, starved, measured, folder), size
    finally:
        reader.stop()
        pool.shutdown(wait=True, cancel_futures=True)
        reviews.shutdown(wait=True, cancel_futures=True)


def _megapixels_per_second(pixels: int, busy: float) -> str:
    """", 85.2 MP/s": a side's pixels over the time it was working, or
    nothing for a side that was never timed."""
    return ", %.1f MP/s" % (pixels / 1e6 / busy) if busy > 0 else ""


def _page_stats(stats_file: str) -> tuple:
    """The per-book page counts, summed by column.

    One line per book, written by the converter, because its own report went into
    a per-book log this script threw away. An empty file sums to zeroes rather
    than to nothing, so a run in which every book was already on disk still lands
    on numbers.
    """
    totals = [0] * 8
    books = 0
    try:
        with open(stats_file) as handle:
            for line in handle:
                if not line.strip():
                    continue
                books += 1
                for index, field in enumerate(line.split()[:8]):
                    try:
                        totals[index] += int(field)
                    except ValueError:
                        pass
    except OSError:
        pass
    return totals, books


def _print_page_stat(label: str, count: int, total: int) -> None:
    """One line per category that actually occurred: an ordinary run of comics
    would otherwise carry three lines of zeroes."""
    if count <= 0:
        return
    runlog.say("    %-26s %d/%d (%s%%)\n"
               % (label + ":", count, total, "%.1f" % (100.0 * count / total)))


def footer(state: Run) -> None:
    """The closing report, named above every point the run can be cut short - so
    a Ctrl+C still reports the books and pages it got through."""
    counters = state.counters
    # Every figure below is produced by the conversion phase, so a run stopped
    # before that phase began has only the safety recap to give, and says so by
    # printing nothing rather than a page of zeroes about work that never began.
    if state.phase_start is not None:
        # A book an earlier run already packaged counts as packaged - it is
        # what lets a resumed run of a finished library refuse nothing - but it
        # took no time here, so it is kept out of the books this run converted
        # and out of the time per book.
        existing = counters.read("existing")
        packaged = counters.read("packaged") - existing
        end = state.phase_end if state.phase_end is not None else time.time()
        runtime = end - state.phase_start
        runlog.say("\n")
        runlog.say("Converted and packaged %d of %d book(s) in %.2f seconds\n"
                   % (packaged, state.total, runtime))
        if packaged > 0:
            runlog.say("%.2f seconds per book\n" % (runtime / packaged))
        repackaged = counters.read("repackaged")
        if repackaged > 0:
            runlog.say("%d of those were repackaged with their own pages: more "
                       "than %d%% of each was\n"
                       % (repackaged, STARVED_PAGE_PERCENT))
            runlog.say("already starved, so re-encoding could only have cost "
                       "them.\n")
        lane = state.lane
        if lane is not None and lane.calls:
            share = (" (%.0f%% of the run)" % (100.0 * lane.busy / runtime)
                     if runtime > 0 else "")
            runlog.say("GPU: %d page(s), %.0f MP in %d call(s), busy %.1f "
                       "seconds%s%s\n" % (lane.pages, lane.pixels / 1e6,
                                           lane.calls, lane.busy, share,
                                           _megapixels_per_second(
                                               lane.pixels, lane.busy)))
        if lane is not None and lane.cpu_pages:
            runlog.say("CPU: %d page(s), %.0f MP, %d of them the GPU did not "
                       "write, busy %.1f seconds%s\n"
                       % (lane.cpu_pages, lane.cpu_pixels / 1e6,
                          lane.fallbacks, lane.cpu_busy,
                          _megapixels_per_second(lane.cpu_pixels,
                                                 lane.cpu_busy)))
        report_empty_page_model(state.model_meter)
        report_ads_model(state.ads_meter)
        report_crops(counters, state.crop_meter)
        report_crop_model(state.crop_meter)
        report_chapter_model(state.chapter_meter, state.contents_meter)
        kept_chapters = counters.read("booksChaptersKept")
        if kept_chapters > 0:
            runlog.say("%d book(s) kept the chapters they arrived with\n"
                       % kept_chapters)
        chaptered = counters.read("booksChaptered")
        if chaptered > 0:
            runlog.say("%d book(s) given chapters by the chapter search\n"
                       % chaptered)
        # Said under -q too, as each failed book's own line is.
        failed = counters.read("failedBooks")
        if failed > 0:
            sys.stderr.write("%d book(s) failed and were not packaged\n"
                             % failed)
        # Last, so the "of those" above cannot be read as being about these.
        if existing > 0:
            runlog.say("%d already packaged by an earlier run, skipped\n"
                       % existing)

        # A book is a coarse unit to judge a run by - collections hold 20-page
        # floppies and 300-page omnibuses in the same folder - so seconds per PAGE
        # is the number comparable between runs.
        totals, books = _page_stats(state.stats_file)
        page_total = totals[0]
        if lane is not None:
            # The pages whose trim the lane decided were listed as converted:
            # what it decided is known only now.
            totals[1] -= lane.trimmed + lane.blank
            totals[2] += lane.trimmed
            totals[3] += lane.blank
        if page_total > 0:
            runlog.say("\n")
            runlog.say("%d page(s) in %d converted book(s), %.3f seconds per "
                       "page\n" % (page_total, books, runtime / page_total))
            # The six below partition the page total - the converter puts every
            # page in exactly one of them - so what is printed adds up to 100%.
            # (The seventh column, starved, is never set here: -a converts
            # every page of a book that is converted at all.)
            _print_page_stat("converted", totals[1], page_total)
            _print_page_stat("trimmed", totals[2], page_total)
            _print_page_stat("blank, dropped", totals[3], page_total)
            _print_page_stat("already done, skipped", totals[4], page_total)
            _print_page_stat("not found, failed", totals[5], page_total)
            _print_page_stat("failed, missing", totals[7], page_total)
            # Not categories of their own but subsets of the first two, hence
            # "of those": a page counted as converted when it was sorted onto
            # the GPU lane, which then wrote it empty - or could not write it.
            _print_page_stat("of those empty, dropped",
                             counters.read("pagesEmpty"), page_total)
            _print_page_stat("of those small, kept",
                             counters.read("pagesSmallKept"), page_total)
            _print_page_stat("of those ads, dropped",
                             counters.read("pagesAds"), page_total)
            _print_page_stat("of those failed, missing",
                             counters.read("pagesMissing"), page_total)
            _print_page_stat("of those recropped by the crop review",
                             counters.read("pagesRecropped"), page_total)
            _print_page_stat("of those written in greys",
                             counters.read("pagesInGreys"), page_total)
            _print_page_stat("of those written in colour",
                             counters.read("pagesInColour"), page_total)

        if os.path.isdir(state.out_path):
            for parent, _dirs, _names in os.walk(state.out_path, topdown=False):
                if parent != state.out_path:
                    try:
                        os.rmdir(parent)
                    except OSError:
                        pass
            runlog.say("\n")
            written = len(_files_matching(state.out_path, ("cbz",)))
            # With books from an earlier run among them, the count is what the
            # folder holds now rather than what this run wrote.
            if existing > 0:
                runlog.say("%s now holds %d cbz file(s)\n"
                           % (state.out_path, written))
            else:
                runlog.say("Wrote %d cbz file(s) to %s\n"
                           % (written, state.out_path))

    # The recap goes to stderr and everything above it to stdout, so the two are
    # only in the order they were written if this one is flushed first - a log
    # capturing both would otherwise show the recap ahead of the report.
    sys.stderr.flush()
    safety.report_safety_skips()


def _records(path: str) -> list:
    """The NUL-terminated records of one list file."""
    try:
        with open(path, encoding="utf-8", errors="surrogateescape") as handle:
            return [record for record in handle.read().split("\0") if record]
    except OSError:
        return []


def _naming_pass(state: Run, archives: list) -> list:
    """The name every book will be packaged under: :func:`name_books` over the
    run's own marker tree."""
    return name_books(os.path.join(state.counters.dir, "names"),
                      state.script_dir, archives)


def name_books(name_root: str, script_dir: str, archives: list) -> list:
    """The name every book will be packaged under, worked out BEFORE anything is
    converted.

    Two things force this order. The collective rules strip the affixes sibling
    books share, so they have to see every book at once - which converting one
    book at a time gives up. And the name has to be final before a book is
    written, or resume is impossible: a .cbz written under a provisional name and
    renamed afterwards matches nothing on the next run.

    So the naming runs on a tree of MARKERS - one file per archive, named as its
    .cbz would be, in the mirrored folder - and the real clean-folder-structure
    is run over that throwaway tree. Each marker CONTAINS the path of the archive
    it stands for, which is what makes the result usable: renaming reorders the
    tree and a collision resolves to a suffixed name, so no before/after listing
    could be paired up - but a file still knows what it came from.
    """
    os.makedirs(name_root, exist_ok=True)
    for archive_rel in archives:
        marker_dir = name_root
        if "/" in archive_rel:
            marker_dir = os.path.join(name_root, os.path.dirname(archive_rel))
        os.makedirs(marker_dir, exist_ok=True)
        marker_name = os.path.basename(archive_rel)
        # One marker per output NAME, and a book APPENDS rather than replacing
        # what is there: "Nighthawk.cbz" and "Nighthawk.pdf" in one folder are
        # two books that both want to be called "Nighthawk.cbz". Overwriting
        # would drop one of them; giving the second a " (2)" marker would be
        # worse - the collective rules would then see two siblings sharing
        # "Nighthawk" and strip it from both, so a pair of books would come out
        # as "Nighthawk.cbz" and "(2).cbz".
        marker = os.path.join(marker_dir,
                              os.path.splitext(marker_name)[0] + ".cbz")
        with open(marker, "a", encoding="utf-8",
                  errors="surrogateescape") as handle:
            handle.write(archive_rel + "\0")

    # Quiet unless it fails: what it says is about the tree of markers, which
    # the user never sees - each book's own line says what it is named.
    argv, env = commands.command_line("clean-folder-structure", [name_root],
                                      script_dir=script_dir)
    toolcapture.run(argv, "the books' names", tool="clean-folder-structure",
                    env=env, warning="the books' names could not be cleaned")

    books = []
    for parent, _dirs, names in os.walk(name_root):
        for name in sorted(names):
            marker = os.path.join(parent, name)
            out_rel = os.path.relpath(marker, name_root)
            for copy, source in enumerate(_records(marker)):
                book_out = out_rel
                if copy > 0:
                    # The " (N)" suffix the rest of the repo gives a collision,
                    # applied HERE to the finished name - so it is not something
                    # the name cleaning ever saw and could strip back off as a
                    # shared affix.
                    book_out = "%s (%d).cbz" % (out_rel[:-len(".cbz")], copy + 1)
                books.append(source + UNIT + book_out)
    return books


def is_packaged(state: Run, record: str) -> bool:
    """Whether a named book is already in the output, by PROVENANCE first:
    every .cbz records the archive it was made from, which survives the
    collective naming being set-dependent. Then by name, for a .cbz written
    before provenance was recorded: no comment to go by, but a matching name
    is still a finished book."""
    partial_path, _, out_rel = record.partition(UNIT)
    if out_rel in state.replaced:
        return False
    return (partial_path in state.converted
            or os.path.exists(os.path.join(state.out_path, out_rel)))


def convert_again(state: Run, book_list: list[str]) -> list[str]:
    """The named books, those that -R converts again under the name of the
    .cbz they are in: the one that says it was made of the book, or else the
    one of that name that does not say what it was made of. Those are noted
    in the run (``replaced``); every other is left as it was named."""
    if not state.again.wants(redo.OUTPUT):
        return book_list
    says = set(state.converted.values())
    books, sources, replaced = [], [], set()
    for record in book_list:
        partial_path, _, out_rel = record.partition(UNIT)
        source = os.path.join(state.in_path, partial_path)
        there = state.converted.get(partial_path, "")
        if not there and out_rel not in says and os.path.exists(
                os.path.join(state.out_path, out_rel)):
            there = out_rel
        if there:
            sources.append(source)
            if state.again.again(redo.OUTPUT, source):
                replaced.add(there)
                record = partial_path + UNIT + there
        books.append(record)
    state.replaced = frozenset(replaced)
    state.again.announce(redo.OUTPUT, sources)
    return books


def split_packaged(state: Run,
                   book_list: list) -> tuple[list[str], list[str]]:
    """The named books as ``(pending, packaged)``, settled in memory before the
    queue is fed - so the queue, its [n/total] count, the GPU lane and the
    pages-per-book split are all sized by the books that still need work, and
    a resumed run of a large library does not walk the finished ones through
    the workers one by one."""
    pending: list[str] = []
    packaged: list[str] = []
    for record in book_list:
        (packaged if is_packaged(state, record) else pending).append(record)
    return pending, packaged


def main(argv: list, program: str = "convert-comics",
         script_dir: str = "") -> int:
    declaration = spec(program)
    result, status = clioptions.read_command_line(declaration, argv)
    if result is None:
        return status
    try:
        # A part the run will not keep is refused with the page, like a bad
        # option. A bare -k keeps them all; without the flag none is kept.
        keep_parts = (keepparts.parse(result.values["keepParts"],
                                      ("pages", "input"))
                      if "k" in result.given else frozenset())
    except clioptions.UsageError as error:
        clioptions.refuse_usage(declaration, error.message)
        return 1

    script_dir = script_dir or commands.script_dir()
    parts = redo.typed(declaration, result, REDO_PARTS)
    if parts is None or redo.refuse(declaration, parts, redo.CHAPTERS,
                                    "A" in result.given, "needs -A") \
            or clioptions.refuse_instructions(
                declaration, result, "A" in result.given, "needs -A"):
        return 1

    only_plan = None
    if "O" in result.given:
        from medialib.cli import convert_comics_only as only_mod
        only_plan = only_mod.validate_only(declaration, result)
        if only_plan is None or redo.refuse(
                declaration, parts, redo.CHAPTERS,
                "chapters" in only_plan[0],
                "needs add-chapters among the phases named in -O") \
                or clioptions.refuse_instructions(
                    declaration, result,
                    bool({"ads", "chapters", chapterphases.IMPROVE}
                         & set(only_plan[0])),
                    "needs ads, add-chapters or improve-chapters among the "
                    "phases named in -O") \
                or redo.refuse(declaration, parts, redo.OUTPUT, False,
                               "converts the books anew, which -O does not"):
            return 1
        tasks = only_mod.tasks_for_phases(
            only_plan[0], has_pdfs=only_mod.has_pdf_inputs([only_plan[1]]))
    else:
        tasks = _LLM_TASKS
    chaptered = bool(comicchapters.styles() and aicomicchapters.enabled()
                     and llmroster.optional(llmroster.COMIC_CHAPTERS)[0])
    ads_checked = bool(aiads.enabled(aicomicads.KIND)
                       and llmroster.optional(llmroster.COMIC_ADS)[0])
    instructions.announce([
        task for task in tasks
        if (ads_checked if task is llmroster.COMIC_ADS else chaptered)])
    again = redo.Redo(program, script_dir, parts,
                      (*result.positionals, result.values["onlyPhases"] or ""))

    # Where the counters and both work trees are created. An explicit
    # comicsRamBase wins over the default tmpfs - a caller that wants the work
    # somewhere else, or a test that needs a private base it can assert on
    # without reading a directory the whole machine shares.
    ramscratch.init_ram_base(os.environ.get("comicsRamBase", ""))
    try:
        counter_dir, status = ramscratch.ram_scratch_dir("counters")
        if status != 0 or not counter_dir:
            return safety.no_scratch()
        ramscratch.add_exit_cleanup([counter_dir])
        # The model servers held here rather than in the workers: one a
        # worker started would stop with it, under every other worker.
        with llmclient.held_for_run(
                llmroster.run_models(tasks),
                os.path.join(counter_dir, "llmSlots"), log):
            if only_plan is not None:
                from medialib.cli import convert_comics_only as only_mod
                return only_mod.run_only(
                    only_plan[0], only_plan[1], only_plan[2],
                    copy_others="c" in result.given, program=program,
                    script_dir=script_dir, counter_dir=counter_dir,
                    again=again)
            return _run(result, declaration, program, script_dir,
                        counter_dir, keep_parts, again)
    finally:
        # The run directory, both RAM work trees and the counter dir go back
        # to the tmpfs however this run ends.
        ramscratch.run_exit_cleanup()


def _run(result, declaration, program: str, script_dir: str,
         counter_dir: str, keep_parts: frozenset,
         again: redo.Redo = redo.NOTHING) -> int:
    paths = clioptions.path_arguments(declaration, result.positionals, 2, 2)
    if paths is None:
        return 1
    in_path, out_path = paths

    # A full conversion writes every book, so there is nothing left over to copy.
    if "c" in result.given:
        clioptions.refuse_usage(
            declaration,
            "-c copies the books an -O run leaves as they were, and a full "
            "conversion converts every book.\nDrop -c, or give -O.")
        return 1

    # -k pages keeps the trim in, and -f is the fuzz the trim trims with: the
    # same switch told two ways, refused before the run touches the input.
    if "pages" in keep_parts and "f" in result.given:
        clioptions.refuse_usage(
            declaration,
            "-k pages keeps the trim in, and -f is the fuzz it trims with: "
            "give one or the other.")
        return 1

    quality = result.values["quality"] or DEFAULT_QUALITY
    chroma = result.values["chroma"] or DEFAULT_CHROMA
    grayscale = result.values["grayscale"] or DEFAULT_GRAYSCALE
    speed_preset = result.values["speedPreset"] or DEFAULT_SPEED_PRESET
    speed = int(speed_preset)
    max_res = str(resolutionlimit.asked(result.values["maxRes"],
                                        MAX_RESOLUTION_VARIABLE))
    fuzz = result.values["fuzz"] or DEFAULT_FUZZ

    # A .cbz written inside the input tree is exactly what this script converts,
    # so the next run would convert it again - and the de-duplication of the input
    # would reach into the finished archives first.
    if safety.require_separate_output(in_path, out_path):
        return 1

    # The tools every run needs, before the input is de-duplicated and its names
    # are pretreated. The extractors join that list only when this input actually
    # holds the format that needs them.
    tools = ["zip", "unzip", imagemagick.CONVERT_SPEC,
             imagemagick.IDENTIFY_SPEC]
    plain = plain_comics(in_path, say=True)
    held = containers_held(in_path)
    if "rar" in held:
        tools.append("unrar")
    if "7z" in held:
        tools.append("7z|7zz|7za")
    if "ace" in held:
        tools.append("unace")
    if tooldeps.require_tools(program, tools):
        return 1

    have_fdupes = _settle_fdupes()
    runlog.warn_uncounted_progress()

    # Both work directories live in the RAM base, so no intermediate file ever
    # hits the disk: temp_path holds each book's extracted pages, avif_path
    # receives its AVIF pages and is where the zipping happens.
    scratch = _settle_scratch()
    if scratch is None:
        return 1
    temp_path, avif_path, read_path = scratch

    safety.init_safety_log(os.path.join(counter_dir, "safetySkips.log"))
    skips = safety.RunSkipLog()
    safety.init_abort_flag(os.path.join(counter_dir, "abortRequested"))
    safety.trap_run_abort()

    counters = Counters(counter_dir)
    state = Run(
        in_path=in_path, out_path=out_path, script_dir=script_dir,
        temp_path=temp_path, avif_path=avif_path, counters=counters,
        quality=quality, chroma=chroma, grayscale=grayscale,
        speed_preset=speed_preset,
        pages_per_book=IMAGES_PER_BOOK, max_res=max_res, fuzz=fuzz,
        keep_pages="pages" in keep_parts,
        keep_input="input" in keep_parts,
        converted={}, input_list=os.path.join(counter_dir, "inputs"),
        stats_file=os.path.join(counter_dir, "pageStats"),
        phase_start=None, phase_end=None, total=0, lane=None,
        read_path=read_path,
        model_meter=os.path.join(counter_dir, "emptyPageModel.meter"),
        ads_meter=os.path.join(counter_dir, "adsModel.meter"),
        crop_review=("pages" not in keep_parts
                     and bool(aicomiccrop.resolve_models())),
        crop_meter=os.path.join(counter_dir, "cropModel.meter"),
        chapter_meter=os.path.join(counter_dir, "chapterModel.meter"),
        contents_meter=os.path.join(counter_dir, "contentsModel.meter"),
        again=again,
    )
    safety.set_run_footer(lambda: footer(state))

    # Nothing to convert? Said before the input is de-duplicated, before any
    # folder is created and before pretreatment renames anything, so a refused run
    # leaves the input exactly as it was. A PDF counts here on the strength of its
    # extension alone: whether it is really a comic takes reading the file, which
    # happens in the PDF pass below.
    if not plain and not discover_comic_inputs([in_path]).has_any:
        return safety.fail_no_relevant_input(
            in_path, "comic archives (%s), plain archives of page images (%s) "
            "or comic PDFs (%s)"
            % (enums.extension_list(list(enums.COMIC_EXTENSIONS)),
               enums.extension_list(list(_COMIC_EXTENSION_OF)),
               enums.extension_list(list(enums.COMIC_PDF_EXTENSIONS))))

    if not _tidy_input(in_path, temp_path, have_fdupes, skips,
                       state.keep_input):
        return 1

    # The books this run converts: every archive, plus the PDFs that turn out to
    # be comics. Collected into one list rather than re-found later, because the
    # naming pass has to see exactly the set that will be converted - a magazine
    # left in it would change the affixes the collective rules strip from its
    # siblings.
    found = discover_comic_inputs([in_path], exact_case=True)
    archives = sorted(os.path.relpath(path, in_path)
                      for path in found.all_archives)
    with open(state.input_list, "w", encoding="utf-8",
              errors="surrogateescape") as handle:
        for relative in archives:
            handle.write(relative + "\0")

    pdfs = sorted(os.path.relpath(path, in_path) for path in found.pdfs)
    if pdfs:
        _vet_pdfs(state, pdfs, counter_dir, speed)

    books_found = _records(state.input_list)
    # Everything found is a PDF and none of them is a comic. Refused here with
    # what was actually looked at, rather than left to the generic refusal at the
    # end: no page of this input is worth rasterising.
    if not books_found:
        sys.stderr.write('\nNothing to do: none of the %d PDF(s) in "%s" is a '
                         "comic book.\n" % (len(pdfs), in_path))
        sys.stderr.write("A comic PDF holds one large image per page; a magazine "
                         "or a text\n")
        sys.stderr.write("document does not, and rasterising it page by page "
                         "would only produce\n")
        sys.stderr.write("a large, unreadable .cbz. Nothing was converted.\n")
        return 1

    runlog.say("Naming\n======\n\n")

    # What is already converted, read out of the archives themselves rather than
    # guessed from their names. Only .cbz written by a version that records it are
    # listed; older ones fall back to the name check in prepare_book.
    if os.path.isdir(out_path):
        state.converted.update(_converted_in(out_path))

    named = _naming_pass(state, books_found)
    named = convert_again(state, named)
    book_list, packaged = split_packaged(state, named)
    cleaner = sum(1 for record in named
                  if os.path.splitext(record.partition(UNIT)[0])[0]
                  != record.partition(UNIT)[2][:-len(".cbz")])
    runlog.say("%d book(s) named, %d of them more cleanly than their "
               "archive\n" % (len(named), cleaner))

    runlog.say("\nConverting\n==========\n\n")
    # The footer reports against every book found; the progress count only
    # against the ones this run works on.
    state.total = len(book_list) + len(packaged)
    counters.total = len(book_list)
    _open_converting(state, counter_dir, out_path, packaged,
                     bool(book_list))
    state.phase_start = time.time()

    state.pages_per_book = pages_per_book(runlog.cpu_count(), speed,
                                          len(book_list))
    # The card, when this host has one: owned by this process for the whole
    # run, and fed the pages of every book, since a call per book would pay
    # av1gpu's start-up per book. The book workers then only sort the pages,
    # and the lane encodes them - the card's and the CPU's at once, across
    # books. -Q and -s are the CPU's; what av1gpu has to be asked for to match
    # them on comic pages was measured (COMIC_CALIBRATION).
    # Nothing left to convert starts no card: av1gpu's start-up would be all
    # a resumed run of a finished library spent.
    if book_list:
        _start_gpu_lane(state, speed, quality, chroma, fuzz, state.keep_pages)
        runlog.say(_steps_line(state, len(book_list)))
    workers = book_workers(runlog.cpu_count(), speed)
    if state.lane is not None:
        workers, state.pages_per_book = LANE_BOOKS, LANE_PAGES_PER_BOOK
    # One prepared book waiting per worker: enough that a freed worker starts
    # its next book at once, and no more, because every book waiting is a book
    # held in RAM.
    # The first worker starts on the first book prepared, not once the buffer
    # is full: on a cold drive four books took 15 s to read and unpack, and the
    # card waited for all of them.
    try:
        workerpool.run(_prepared_books(state, book_list), workers,
                       workerpool.in_worker,
                       lambda item: (state.finish_book, item), prepared=True,
                       buffer_factor=BOOKS_BUFFERED_PER_WORKER, log=log,
                       start_after=1)
    finally:
        if state.lane is not None:
            state.lane.close()
    safety.exit_if_aborted()
    state.phase_end = time.time()

    # Two refusals, answered from what the workers saw: the archives were
    # found, but did any of them hold a page, and did any page survive being
    # converted? A run that only found books already on disk counts as packaged
    # and so refuses nothing, which is what a resumed run of a finished library
    # is.
    if counters.read("packaged") == 0:
        if counters.read("pagesFound") == 0:
            return safety.fail_no_relevant_input(
                in_path, "comic books holding pages (%s, or PDF pages that "
                "could be rendered)"
                % enums.extension_list(list(enums.IMAGE_EXTENSIONS)))
        return safety.fail_no_relevant_input(
            in_path, "pages that could be converted to AVIF (all encodes failed "
            "or came out empty)")

    again.finish()
    safety.print_run_footer()
    # A book that could not be unpacked, converted whole or packaged is a run
    # that did not do what it was asked, as it is for convert-images.
    return workerpool.exit_status(1 if counters.read("failedBooks") else 0)


def _steps_line(state: Run, books: int) -> str:
    """What the conversion phase opens with: the steps its books go through,
    in the words their lines use."""
    steps = ["unpacked"]
    if state.crop_review and not state.keep_pages:
        steps.append("crop-reviewed by the model")
    steps.append("encoded on the %s"
                 % ("GPU" if state.lane is not None else "CPU"))
    return ("%d book(s), each %s and packaged. The steps overlap, and each "
            "counts its books on its own.\n\n" % (books, ", ".join(steps)))


def _settle_scratch() -> "tuple | None":
    """The run's (temp, avif, read) folders in RAM scratch - read "" when it
    could not be had - or None, said, when the first two could not."""
    temp_path, temp_status = ramscratch.ram_scratch_dir("convertComics")
    avif_path, avif_status = ramscratch.ram_scratch_dir("convertComics.avif")
    read_path, read_status = ramscratch.ram_scratch_dir("convertComicsRead")
    if temp_status != 0 or avif_status != 0 or not temp_path or not avif_path:
        safety.no_scratch()
        return None
    ramscratch.add_exit_cleanup([temp_path, avif_path])
    if read_status == 0 and read_path:
        ramscratch.add_exit_cleanup([read_path])
    else:
        read_path = ""
    return temp_path, avif_path, read_path


def _open_converting(state, counter_dir: str, out_path: str, packaged: list,
                     converting: bool) -> None:
    """The conversion phase's counters zeroed, the books already packaged
    said, and the page statistics file and the output folder made."""
    for name in (UNPACKING, REVIEWED, ENCODED, PACKAGED, "pagesFound",
                 "pagesEmpty", "pagesSmallKept", "pagesAds", "pagesMissing",
                 "failedBooks"):
        with open(os.path.join(counter_dir, name), "w") as handle:
            handle.write("0")
    for name in ("packaged", "existing"):
        with open(os.path.join(counter_dir, name), "w") as handle:
            handle.write(str(len(packaged)))
    for record in packaged:
        runlog.say("Skip (exists): %s\n"
                   % os.path.basename(record.partition(UNIT)[2]))
    if packaged and converting:
        runlog.say("\n")
    # Where each book's page counters are collected: the converter appends one
    # line per book here, because its own report goes into a per-book log this
    # script throws away.
    open(state.stats_file, "w").close()
    # The child converter appends one line per book here, so it has to be told
    # where: its own report goes into a per-book log this script throws away, and
    # the closing statistics are summed out of this file.
    runcontext.settle("imageStatsFile", state.stats_file)
    os.makedirs(out_path, exist_ok=True)


def _tidy_input(in_path: str, temp_path: str, have_fdupes: bool,
                skips, keep_input: bool = False) -> bool:
    """The input de-duplicated, its empty folders pruned and its names
    pretreated, with the run moved into it and its folder tree mirrored in the
    scratch. False when the input could not be entered."""
    if have_fdupes:
        toolcapture.watched(["fdupes", "-rdN", in_path],
                            skipped="duplicates were not removed",
                            stdout=subprocess.DEVNULL)
    # Prune empty folders inside the input, but never the input folder itself.
    for parent, _dirs, _names in os.walk(in_path, topdown=False):
        if parent != in_path:
            try:
                os.rmdir(parent)
            except OSError:
                pass

    try:
        os.chdir(in_path)
    except OSError:
        return False

    for parent, _dirs, _names in os.walk(in_path):
        os.makedirs(os.path.join(temp_path, os.path.relpath(parent, in_path)),
                    exist_ok=True)

    pretreat_input(in_path, skips, keep_input)
    return True


def _vet_pdfs(state, pdfs: list, counter_dir: str, speed: int) -> None:
    """Each PDF read for whether it is a comic, the ones that are added to the
    run's input list."""
    runlog.say("PDFs\n====\n\n")
    # Asked once and said out loud: with the poppler tools absent every PDF
    # reads as "no full-page images" and is skipped as not a comic, which is
    # indistinguishable from a correct verdict on a folder of magazines.
    missing = _missing_pdf_tools()
    if missing:
        runlog.say("WARNING: %s not found - PDFs cannot be inspected and "
                   "are all skipped.\n\n" % missing, sys.stderr)
    for name in ("pdf.comic", "pdf.other"):
        with open(os.path.join(counter_dir, name), "w") as handle:
            handle.write("0")
    meter_file = os.path.join(counter_dir, "comic-pdf-meter")
    runcontext.settle(aicomicpdf.METER_VARIABLE, meter_file)
    # At the page-conversion width rather than the book width: reading a
    # PDF's page and image tables is a short burst of parsing, not a book's
    # worth of work, and none of it is held in RAM afterwards.
    workerpool.map(pdfs, max(1, int(runlog.cpu_count()
                                   / threads_per_conversion("avif", speed))),
                   state.vet_pdf)
    safety.exit_if_aborted()
    spans, tally = modelmeter.gathered(meter_file)
    if tally.requests > 1:
        log("Comic PDF model over the run: "
            + modelmeter.rate_line("all", spans.seconds, tally))
    runlog.say("\n")
    # A single PDF's verdict is its own line above; the tally only adds
    # something once there are several.
    if len(pdfs) > 1:
        comic_count = state.counters.read("pdf.comic")
        runlog.say("%d of %d PDF(s) taken as comic book(s)\n\n"
                   % (comic_count, len(pdfs)))


def _converted_in(out_path: str) -> dict[str, str]:
    """The books the .cbz under ``out_path`` say they were converted from,
    and the .cbz that says so, by its place there."""
    converted: dict[str, str] = {}
    for existing in _files_matching(out_path, ("cbz",)):
        done = subprocess.run(["unzip", "-z", "-qq", "--", existing],
                              stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL)
        first = done.stdout.decode("utf-8", "surrogateescape").split("\n")
        if first and first[0].strip():
            converted.setdefault(first[0].strip(),
                                 os.path.relpath(existing, out_path))
    return converted


def _start_gpu_lane(state, speed: int, quality, chroma: str,
                    fuzz, keep_pages: bool) -> None:
    """The card's lane on ``state``, when this host has a card and a scratch
    for it: owned by this process for the whole run, and fed the pages of
    every book."""
    encoder = av1gpu.binary()
    if encoder:
        lane_root, lane_status = ramscratch.ram_scratch_dir("convertComics.gpu")
        if lane_status == 0 and lane_root:
            ramscratch.add_exit_cleanup([lane_root])
            preset, gpu_quality = COMIC_CALIBRATION.gpu_settings(
                speed, int(quality))
            runlog.detail("the card is asked for quality %d, preset %s - what "
                          "the calibration measured for -Q %d -s %d"
                          % (gpu_quality, preset, int(quality), speed))
            # The trim, specks left out, is decided on the card: the
            # per-book runs then only read each page's header, and the CPU is
            # left to the pages the card cannot take. A kept page is not
            # trimmed at all, so there is nothing to decide.
            state.card = encoder
            # The model's turns are taken only where it shares the card and
            # does not fit beside the encoder: otherwise both work at once.
            turns = not modelserver.fits_beside(
                [llm.url for llm in llmroster.run_models(_LLM_TASKS)],
                av1gpu.NEED_MIB)
            state.lane = gpulane.Lane(
                encoder, lane_root, gpu_quality, preset, chroma,
                state.package_pages, page_slots(runlog.cpu_count(), speed),
                log,
                trim=(gpu_trim_arguments("%s%%" % fuzz)
                      if not keep_pages else ()),
                resolve=cpu_trim,
                encoded=state.book_encoded,
                name_of=lambda item: os.path.basename(
                    item[0].partition(UNIT)[0]),
                turns=turns)
            # Made ahead, in the run's process, only to take its turn there;
            # otherwise each worker makes its own as before.
            state.reviews_ahead = turns


def _missing_pdf_tools() -> str:
    """The poppler tools that are not installed, space separated."""
    return " ".join(tool for tool in ("pdfinfo", "pdfimages", "pdftoppm")
                    if shutil.which(tool) is None)


def _settle_fdupes() -> bool:
    """fdupes de-duplicates the input before the run, so identical files are
    converted once and stored as hard links. It is the one tool here whose
    absence changes WHAT happens rather than whether it happens - without it the
    duplicates are converted and stored as separate copies, and nothing else is
    lost. Settled once and shared with the per-book children, so the fact is said
    once per run."""
    inherited = runcontext.get("HAVE_FDUDES", None)
    if inherited is not None:
        return bool(inherited)
    present = tooldeps.tool_present("fdupes")
    runcontext.settle("HAVE_FDUDES", "1" if present else "")
    if not present:
        log("WARNING: fdupes not found (apt install fdupes) - the input will not "
            "be de-duplicated,")
        log("         so identical files are converted and stored as separate "
            "copies. The")
        log("         conversion itself is unaffected.")
    return present


def cli(argv: list | None = None) -> int:
    return launch(main, __spec__.name, argv)


if __name__ == "__main__":
    sys.exit(cli())
