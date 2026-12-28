"""read-library: a library of e-books read aloud into a library of audiobooks.

Every e-book anywhere under <inputDir> is narrated into an audiobook under
<outputDir>, keeping the same name and sub-folder layout. The input tree is never
modified, each book is narrated inside a RAM workspace of its own, and only the
finished audiobook is written to disk - so an interrupted run leaves no half-read
book behind and a re-run picks up exactly where it stopped.

Each book comes out TWICE, in two libraries side by side: a mono Opus to listen
to under <outputDir>/opus, and the engine's own lossless master to keep under
<outputDir>/flac. Each is a complete mirror of the input's sub-folders on its
own, so the listening library can go to a phone and the lossless one to an
archive disk without either dragging the other along.

The reading itself is the narration library; everything here is the library-level
work around it - which books, in what order, how many at a time, where the output
goes, and what the run cost.
"""

import os
import re
import sys
import tempfile
import time

from medialib import commands
from medialib.launch import launch
from medialib.lib import (
    aicover,
    booklanguage,
    booknarration,
    bookpublishing,
    booktext,
    clioptions,
    console,
    covercheck,
    enums,
    ffmpegselect,
    formatting,
    imagemagick,
    imagesizes,
    instructions,
    llmclient,
    llmroster,
    modelmeter,
    mutagentags,
    onlinecover,
    ramscratch,
    redo,
    runcontext,
    runlog,
    safety,
    settings,
    statusline,
    thumbnails,
    toolcapture,
    tooldeps,
    voicesamples,
    workerpool,
)
from medialib.lib.runlog import log

USAGE_HEAD = """Usage:
    {program} [options] <inputDir> <outputDir>

    inputDir      scanned RECURSIVELY for e-books.
    outputDir     where the audiobooks are written: one folder per format, and
                  inside each the same name and sub-folder as the book -
                  <outputDir>/opus/... for the listening copy and
                  <outputDir>/flac/... (or /m4b/...) for the lossless one, two
                  complete libraries beside each other. Created if missing, and
                  refused if it lies inside inputDir.

Options:"""

REDO_PARTS = (redo.OUTPUT,)

# The spec is DATA, and the page it renders is compared byte for byte against the
# recorded contract under tests/data/cliContract.
OPT_SPEC = """
h |  | Print this help page.
j | <jobs> | Narrate up to <jobs> books at a time.
                    Default: what the device has room for - free VRAM divided by
                    5 GB on a GPU, and 1 on a CPU, which one narration saturates
                    on its own.
V | <sample> | Voice sample(s) to clone the narrator's voice from.
                    A FILE is used for every book: any audio or video file, one in
                    the wrong format is transcoded to WAV first, and one longer
                    than a minute is cut down to a slice of speech from its middle.
                    A DIRECTORY holds one sample per language, each named after
                    the language it speaks (deu.wav, german.m4a, de.mp3, plus an
                    optional default.wav): every book is then read by the voice of
                    its own language, because a cloned voice carries the accent of
                    the sample it was cloned from.
                    Default the engine's own voice
b | <kbps> | Bitrate of the Opus listening copy. 0 writes none, leaving
                    only the lossless file.
                    Default 36
o |  | Only the Opus: do not keep the lossless file beside it.
c | <dir> | The ebook2audiobook checkout to drive.
                    Default $narrationHome, else ~/ebook2audiobook
d | <device> | Where the model runs: cpu, cuda, mps, rocm, xpu, jetson.
                    Default cuda when an NVIDIA GPU is present, cpu otherwise
e | <engine> | TTS engine: xtts, bark, vits, fairseq, tacotron, yourtts.
                    Voice cloning (-V) needs one that supports it.
                    Default xtts
l | <language> | Language of the books, ISO 639-3 (eng, deu, ita, ...). Given,
                    it is used for every book and nothing is detected. Omitted,
                    each book's own language is established from its metadata,
                    or from its text when the metadata says nothing.
                    Default: detected per book
P | <text> | With -A: your own instructions for which cover an audiobook
                    gets, e.g. "the original edition's". A cover of
                    another book is never taken.
""" + redo.option(REDO_PARTS)

OPT_VARS = ("j:jobs V:voiceSample b:opusBitrate c:narrationCheckout "
            "d:narrationDeviceArg e:narrationEngine l:languageArg "
            "P:instructions R:redo")

# -j left out is the device's own answer, which is why only a value somebody
# typed is checked. -b takes 0 as "write no Opus at all", so zero belongs in its
# range - what 0 must not combine with is -o, and that pairing is settled where
# both are known.
OPT_CHECKS = """
j | posInt | job count
b | nonNegInt | bitrate in kbps
"""

OPT_COLUMN = 20
OPT_LONG = ("h:help j:jobs V:voice b:opus-bitrate o:opus-only c:checkout d:device "
            "e:engine l:language P:prompt R:redo")

# The listening copy and the archival one. 36 kbps of mono Opus is transparent
# for one synthetic voice; 0 writes no Opus at all.
DEFAULT_OPUS_BITRATE = 36

# How often the per-book percentages are worked out afresh. They come from
# reading the tail of each book's engine log, far too much work to repeat every
# two seconds for a number that moves by a percent every few minutes - so the
# answer is cached for a minute and the row redraws the cached one in between.
BOOK_PROGRESS_INTERVAL = 60

# Each audiobook's cover is held to what find-covers holds one to: a cover
# smaller than this is looked to be replaced, and one found smaller is not
# embedded.
MIN_COVER_PIXELS = round(covercheck.DEFAULT_MIN_MEGAPIXELS * 1_000_000)


def spec(program: str) -> clioptions.Spec:
    return clioptions.with_shared_options(clioptions.Spec(
        head=USAGE_HEAD.format(program=program),
        options=OPT_SPEC,
        long=OPT_LONG,
        vars=OPT_VARS,
        checks=OPT_CHECKS,
        column=OPT_COLUMN,
    ))


def output_path_for(out_path: str, relative: str, extension: str) -> str:
    """Where the audiobook for one input book belongs: under a folder of its own
    FORMAT, and inside that the same name and sub-folder as the input book.

    One library of e-books therefore comes out as two complete libraries side by
    side, each a whole tree that can be synced or handed to a media server on its
    own - the listening library to a phone, the lossless one to the archive disk,
    and neither dragging the other along.

    The folder is the extension itself, so it never claims anything the files in
    it are not: a book whose lossless copy could only be the engine's own m4b
    lands in <out>/m4b/ rather than among the FLACs.

    Deterministic, so the resume check and the emit derive it independently
    without agreeing on anything but the input path.
    """
    stem = os.path.splitext(os.path.basename(relative))[0]
    relative_dir = os.path.dirname(relative)
    parts = [out_path, extension]
    if relative_dir and relative_dir != ".":
        parts.append(relative_dir)
    return os.path.join(*parts, "%s.%s" % (stem, extension))


def book_already_read(out_path: str, relative: str, resume_extensions: list,
                      run_marker: str, again: redo.Redo = redo.NOTHING,
                      source: str = "") -> bool:
    """Whether an EARLIER run finished this book, which is what makes a re-run
    resume instead of reading everything again - unless ``source``, the book,
    is to be read ``again``.

    Asked of the file published LAST, so a book interrupted between its two
    output files reads as unfinished and is done again rather than remembered as
    one whose lossless copy is missing forever.

    An output newer than the run-start marker belongs to THIS run - a same-stem
    sibling emitted moments ago - so it must not be skipped here; the emit keeps
    both instead.
    """
    return any(again.keeps(redo.OUTPUT, source,
                           output_path_for(out_path, relative, extension),
                           run_marker)
               for extension in resume_extensions)


def emit_output(source: str, target: str, over: str = "") -> str:
    """Publish a finished audiobook, never clobbering: a collision keeps BOTH via
    a " (N)" suffix. ``over`` is an earlier output it takes the place of, whose
    name this worker holds already. Returns where it is, or "".

    Two steps on purpose. The scratch is a tmpfs and the output is a disk, so the
    "move" out of RAM is really a COPY - and a copy straight onto the final name
    would leave a growing, incomplete file sitting exactly where the resume check
    looks, so an interrupted run would mark that book done forever. The bytes go
    to a hidden staging name in the destination folder first and are only then
    renamed, and a rename within one filesystem is atomic.

    The staging name is dotted and carries no audio extension, so nothing that
    scans the output can mistake it for an audiobook if the run is killed between
    the two steps.
    """
    if not os.path.exists(source):
        return ""
    destination_dir = os.path.dirname(target)
    try:
        os.makedirs(destination_dir, exist_ok=True)
        handle, staged = tempfile.mkstemp(prefix=".readLibrary.",
                                          dir=destination_dir)
        os.close(handle)
    except OSError:
        return ""

    try:
        os.replace(source, staged)
    except OSError:
        try:
            import shutil
            shutil.move(source, staged)
        except (OSError, Exception):
            safety.remove_quietly(staged)
            return ""

    if over:
        try:
            os.replace(staged, over)
            return over
        except OSError:
            safety.remove_quietly(staged)
            return ""

    # Several books are published at once, so another worker can take the same
    # name between choosing it and renaming - the rename must never overwrite, and
    # the next suffix is tried instead. Bounded, so a destination that refuses
    # every rename fails the book rather than spinning forever.
    for _attempt in range(100):
        candidate = target
        if os.path.exists(candidate):
            candidate = safety.unique_suffix_path(candidate)
        try:
            os.link(staged, candidate)
        except OSError:
            if not os.path.exists(staged):
                return candidate
            continue
        # Published once the link exists. A staging name that will not go is
        # dotted litter, not a reason to link the book under another name.
        safety.remove_quietly(staged)
        return candidate
    safety.remove_quietly(staged)
    return ""


class Counters:
    """What the console says while a run is going on.

    A book takes hours and several are read at once, so the console has three
    jobs: say when a book STARTS, say when it FINISHES, and in between show that
    the run is still moving. The first two are ordinary lines that scroll; the
    third is the one row pinned under them.

    Both scrolling lines carry the SAME number for the same book - "[3/12]
    Reading ..." and, hours later, "[3/12] Done ..." - so a start can be paired
    with its finish in a console where four books' lines interleave. That number
    is the book's own, claimed when it starts, not a position in a queue that
    finishes out of order.
    """

    def __init__(self, counter_dir: str, total: int) -> None:
        self.dir = counter_dir
        self.total = total
        # The run's console: the lock every reader prints under, and the row.
        self.console = console.Console(counter_dir)

    def read(self, name: str) -> int:
        try:
            with open(os.path.join(self.dir, name)) as handle:
                return int(handle.read() or 0)
        except (OSError, ValueError):
            return 0

    def write(self, name: str, value) -> None:
        with open(os.path.join(self.dir, name), "w") as handle:
            handle.write(str(value))

    def claim_book_number(self) -> int:
        """The next book's number, claimed under the console lock so two books
        that start at the same moment cannot take the same one."""
        return self.console.count("started")

    def book_line(self, number: int, line: str, failed: bool = False,
                  said: str = "") -> None:
        """One scrolling line about a book, printed without disturbing the status
        row: the row is erased before the line goes out and re-pinned under it
        afterwards, under the lock the row's own refresher takes before it
        draws. Under -q only a failed book's line is printed - with ``said``,
        what the tool that failed it said, under it."""
        text = "%s%s\n" % (runlog.counted_prefix(number, self.total), line)
        if failed:
            self.console.say(text + said, always=True)
        else:
            self.console.say(text)

    def note(self, line: str) -> None:
        """What a book says between its start and its finish. Indented, so it
        reads as subordinate to the numbered lines rather than as another book."""
        self.console.say("        %s\n" % line)

    def report_progress(self, category: str, number: int, line: str,
                        said: str = "") -> None:
        """Record one FINISHED book, then print its closing line.

        The counter counts BOOKS FINISHED against a denominator of books found,
        so this is called exactly ONCE per book on every path through it - read,
        skipped or failed - and always as that book's last line.
        """
        with self.console.locked():
            self.write("current", self.read("current") + 1)
            self.write(category, self.read(category) + 1)
        self.book_line(number, line, failed=category == "failed", said=said)

    def mark_book_active(self, number: int, what: str) -> None:
        """One file per book being read, named after that book's number and
        holding what the status row should say about it: the path of the engine's
        log while it is being narrated, or "=<word>" for the short phases
        afterwards, where there is no percentage to read."""
        try:
            os.makedirs(os.path.join(self.dir, "active"), exist_ok=True)
            with open(os.path.join(self.dir, "active", str(number)),
                      "w") as handle:
                handle.write(what)
        except OSError:
            pass

    def mark_book_done(self, number: int) -> None:
        safety.remove_quietly(os.path.join(self.dir, "active", str(number)))

    def tally_duration(self, add: str) -> None:
        """Accumulate the audiobook-seconds actually produced, serialised across
        the parallel readers. Tallied as books finish rather than re-probed at the
        end, so a resumed run reports the speed-up of the work IT did."""
        if not add:
            return
        duration_file = os.path.join(self.dir, "duration")
        with open(duration_file + ".lock", "w") as lock, runlog.take_lock(lock):
            try:
                with open(duration_file) as handle:
                    current = float(handle.read() or 0)
            except (OSError, ValueError):
                current = 0.0
            try:
                current += float(add)
            except ValueError:
                pass
            with open(duration_file, "w") as handle:
                handle.write("%.3f\n" % current)


class Run:
    """One run's settings, and the per-book work that reads them."""

    # Declared, not defaulted: the settings dict supplies every one, so a name
    # it does not carry is still an AttributeError at the read.
    in_path: str
    out_path: str
    temp_path: str
    script_dir: str
    counters: "Counters"
    total: int
    opus_bitrate: int
    keep_lossless: bool
    opus_jobs: int
    narration_jobs: int
    resume_extensions: list[str]
    run_marker: str
    # What -R asks for, the names earlier runs gave what is made of the books,
    # by extension, and where a worker reserves one.
    again: redo.Redo = redo.NOTHING
    names: dict[str, dict[str, list[str]]]
    claims_dir: str
    narration_language: str
    narration_engine: str
    language_meter: str
    # What the models asked about the covers cost, and whether the catalogues
    # are asked for a cover before a model is: not when one searches straight
    # away under -A.
    cover_meter: str
    cover_catalogues: bool
    # The run's clocks, the end unset until the run has one.
    run_start: float
    run_start_epoch: int
    run_end: float | None

    def __init__(self, **settings) -> None:
        self.__dict__.update(settings)

    # --- the live status row --------------------------------------------------

    def active_book_progress(self) -> str:
        """The "[3] 41%  [4] 12%" part: one entry per book in flight, cheapest
        first - the cache is only rebuilt once a minute, and the rebuild is what
        reads the logs."""
        cache = os.path.join(self.counters.dir, "activeProgress")
        try:
            if time.time() - os.stat(cache).st_mtime < BOOK_PROGRESS_INTERVAL:
                with open(cache) as handle:
                    return handle.read()
        except OSError:
            pass

        text = ""
        active = os.path.join(self.counters.dir, "active")
        try:
            numbers = sorted(os.listdir(active), key=lambda name: int(name)
                             if name.isdigit() else 0)
        except OSError:
            numbers = []
        for number in numbers:
            try:
                with open(os.path.join(active, number)) as handle:
                    what = handle.read()
            except OSError:
                continue
            if what.startswith("="):
                percent = what[1:]
            else:
                percent = booknarration.narration_progress(what) or ""
                percent = ("%s%%" % percent) if percent else "..."
            text += "  [%s] %s" % (number, percent)

        # Whole: two workers may rebuild it at once, and a third read it.
        try:
            safety.write_text(cache, text)
        except OSError:
            pass
        return text

    def reading_status_text(self) -> str:
        """ONE line, pinned at the bottom while the per-book lines scroll past
        above it. It answers the two questions a run this slow raises: how the RUN
        is doing, and how the books being read RIGHT NOW are doing.

        Deliberately no ETA: the books left are of unknown length, so extrapolating
        from a position in the queue would be inventing a number.
        """
        current = self.counters.read("current")
        duration_file = os.path.join(self.counters.dir, "duration")
        with open(duration_file + ".lock", "w") as lock, runlog.take_lock(lock):
            try:
                with open(duration_file) as handle:
                    duration = float(handle.read() or 0)
            except (OSError, ValueError):
                duration = 0.0

        elapsed = max(0, int(time.time()) - self.run_start_epoch)
        speed = formatting.fmt_ratio(
            "%.6f" % (duration / elapsed) if elapsed > 0 else "0")

        # Without flock the counter can lose increments, so the row says how much
        # work there is without claiming a position in it - the same distinction
        # the counted prefix draws for the per-book lines.
        position = ("%d/%d books" % (current, self.total)
                    if runlog.have_flock() else
                    "%d books" % self.total)
        # The books being read come LAST: the row is truncated to the terminal's
        # width from the right, so what a narrow console loses is the fourth
        # book's percentage rather than the run's own figures.
        return "  reading %s: elapsed %s  narrated %s  %sx realtime%s" % (
            position, formatting.fmt_clock(elapsed),
            formatting.fmt_clock("%.3f" % duration), speed,
            self.active_book_progress())

    # --- how long a book will take to read ------------------------------------

    def book_queue_weight(self, relative: str) -> tuple:
        """How many WORDS the book holds, which is what the queue is ordered by.

        A TTS engine speaks at a near-constant rate, so a word count is very
        nearly a minute count, and nothing else about a book predicts its reading
        time half as well. Byte size is that prediction only for the formats
        whose bytes ARE the text: an illustrated epub is mostly JPEG and a
        scanned PDF is entirely pictures, any of which outranks a 200k-word
        novel that zips down to 3 MB, putting the longest book in the library at
        the BACK of the queue.

        Zero is the answer for a book that could not be measured, which sends it
        to the back - right twice over: a book Calibre cannot turn into text is
        usually one the engine cannot read either, and a PDF that yields no text
        is a scan, which would narrate to an hour of silence.
        """
        # An already-read book is a resume skip - it costs milliseconds, and it is
        # not worth a conversion to place it. Zero puts every one of them behind
        # the books that actually have to be read, which is also where they
        # belong: the first book of a run may be read alone to populate the
        # checkout, and a skip in that slot would install nothing.
        if self.is_read(relative):
            return 0, relative

        words = ""
        try:
            handle, text = tempfile.mkstemp(prefix="weigh.", suffix=".txt",
                                            dir=self.temp_path)
            os.close(handle)
        except OSError:
            return 0, relative
        try:
            if booktext.book_to_text_fast(
                    os.path.join(self.in_path, relative), text) == 0:
                words = booktext.book_text_counts(text)[0]
        finally:
            safety.remove_quietly(text)
        # The count is left EMPTY rather than 0 for a file that could not be read,
        # and is not reached at all when the conversion itself failed, so both
        # arrive here as "not a number" and mean the same thing: unplaced.
        return (int(words) if re.fullmatch(r"[0-9]+", words or "") else 0,
                relative)

    def is_read(self, relative: str) -> bool:
        return book_already_read(
            self.out_path, relative, self.resume_extensions, self.run_marker,
            self.again, os.path.join(self.in_path, relative))

    # --- one book, all the way into the library -------------------------------

    def read_book(self, relative: str) -> None:
        """Narrated, encoded, and published under the output in its format folder
        and mirrored sub-folder. Runs entirely inside a private RAM workspace that
        is removed on the way out, whatever happened.

        A book that cannot be read is reported and the run carries on: a library
        holds the odd DRM-locked, empty or malformed file, and one of them must
        not end a run that has hours of good books left in it.
        """
        import shutil

        source = os.path.join(self.in_path, relative)
        base = os.path.basename(relative)
        number = self.counters.claim_book_number()

        if self.is_read(relative):
            self.counters.report_progress(
                "skipped", number, "Skip (already read): %s" % base)
            return

        # What language to read it in. Established per book unless -l settled it
        # for the run, and done HERE rather than in the scan so it costs nothing
        # for a book that was skipped above. A language the engine cannot speak is
        # dropped rather than passed on: the engine would refuse the book outright
        # over it, and reading it in the default voice is the lesser wrong.
        language = self.narration_language or ""
        if not language:
            # A language check that breaks reads the book in the default voice
            # rather than not at all.
            with llmclient.guarded("the language check for %s" % base, log):
                language = booklanguage.book_language(
                    source, ram_base=self.temp_path,
                    meter_file=getattr(self, "language_meter", ""))
            if language and not booknarration.narration_supports_language(
                    language):
                self.counters.note(
                    "%s cannot speak %s - reading in its default: %s"
                    % (self.narration_engine, language, base))
                language = ""

        voice = voicesamples.voice_sample_for(language)

        try:
            work = tempfile.mkdtemp(prefix="book.", dir=self.temp_path)
        except OSError:
            self.counters.report_progress(
                "failed", number, "FAILED (no scratch): %s" % base)
            return

        # Everything below happens before ANYTHING is published, and the
        # publishing is ordered so that the file the resume check looks at is
        # written last. A book is therefore either fully in the library or not in
        # it at all: a run interrupted between the two files leaves a book to read
        # again, never one remembered as done while half of it is missing.
        narration_log = os.path.join(work, "narration.log")
        try:
            self.counters.book_line(
                number, "Reading (%s%s): %s"
                % (language or "default", ", cloned" if voice else "", base))
            self.counters.mark_book_active(number, narration_log)

            # Several books read at once: the engine's output that reaches the
            # console under -v is tagged with the book it is about.
            prefix = base + ": " if self.narration_jobs > 1 else ""
            produced = booknarration.narrate_book(source,
                                                  os.path.join(work, "audiobook"),
                                                  voice, language, narration_log,
                                                  prefix)
            if not produced:
                # Its log is in the scratch that goes below, so what the engine
                # said is replayed now or never.
                self.counters.report_progress(
                    "failed", number, "FAILED: %s" % base,
                    toolcapture.replay_text(toolcapture.from_log(
                        narration_log, "read nothing", base,
                        "the narration engine")))
                return

            narrated_seconds = booknarration._media_duration(produced)
            # A cover check that breaks leaves the book with the cover the
            # engine gave it, rather than unread.
            self.counters.mark_book_active(number, "=cover")
            with llmclient.guarded("the cover check for %s" % base, log):
                self.settle_cover(base, relative, produced,
                                  os.path.join(work, "cover"))
            lossless = ""
            if self.keep_lossless:
                # The lossless file, if the engine left a master behind: finished
                # the way the audiobook itself was, given the chapter marks and
                # the cover art the engine only wrote into the m4b. A conversion
                # that left none keeps the m4b itself, which is still a generation
                # better than the Opus made from it.
                self.counters.mark_book_active(number, "=mastering")
                master = booknarration.narration_lossless_master(narration_log,
                                                                 produced)
                if master:
                    lossless = bookpublishing.audiobook_lossless(
                        master, produced, work, self.script_dir) or ""
                if not lossless:
                    lossless = produced

            opus = ""
            opus_log = os.path.join(work, "opus.log")
            if self.opus_bitrate != 0:
                self.counters.mark_book_active(number, "=encoding")
                opus = bookpublishing.audiobook_to_opus(
                    produced, work, self.opus_bitrate, self.opus_jobs,
                    opus_log, self.script_dir) or ""

            self.counters.mark_book_active(number, "=writing")
            self._publish(number, base, relative, lossless, opus,
                          narrated_seconds, opus_log)
        finally:
            self.counters.mark_book_done(number)
            # The engine keeps its own working copy of every book it converts -
            # the whole audiobook as FLAC, plus one file per chapter and one per
            # sentence, and the cloned voice sample beside them - and only clears
            # it out by age. Over a library that is several times the size of
            # what this run produces.
            booknarration.narration_drop_session(narration_log)
            shutil.rmtree(work, ignore_errors=True)

    # --- the audiobook's cover ------------------------------------------------

    def settle_cover(self, base: str, relative: str, produced: str,
                     scratch: str) -> None:
        """The cover the audiobook ``produced`` carries judged by the rules
        find-covers -j holds a cover to, and where it has none or an unfit
        one, a better one looked for the way find-covers looks: embedded in
        ``produced``, which both of the book's files are made from. An unfit
        cover nothing replaces is taken out; one only too small is kept."""
        if not produced.lower().endswith(mutagentags.COVER_SUFFIXES):
            runlog.detail("    %s: a %s carries no cover this run can judge"
                          % (base, os.path.splitext(produced)[1]))
            return
        try:
            os.makedirs(scratch, exist_ok=True)
        except OSError:
            return
        name = os.path.splitext(base)[0]
        known: list[onlinecover.Subject] = []

        def subject() -> onlinecover.Subject:
            if not known:
                known.append(self.cover_subject(relative, produced))
            return known[0]

        held = covercheck.carried_cover(produced, scratch)
        verdict = None
        if held:
            lookers, _why = llmroster.optional(llmroster.COVER_LOOK)
            verdict = covercheck.judge(held, name, subject,
                                       min_pixels=MIN_COVER_PIXELS,
                                       lookers=lookers,
                                       meter_file=self.cover_meter)
            if verdict.unseen:
                runlog.detail("    %s: its cover not judged on sight, %s"
                              % (base, verdict.unseen))
            if not verdict.why:
                runlog.detail("    %s: its cover is kept" % base)
                return
            self.counters.note("%s: %s - looking for another"
                               % (base, verdict.why))
        small = covercheck.image_size(held) if verdict and verdict.small \
            else (0, 0)

        image = thumbnails.online_cover_for(
            subject(), os.path.dirname(os.path.join(self.in_path, relative)),
            name, [os.path.join(self.in_path, relative)],
            os.path.join(scratch, "search"), model_meter=self.cover_meter,
            catalogues=self.cover_catalogues,
            probe=lambda _path: onlinecover.probe_tags(produced))
        found = covercheck.settled_image(image, scratch, keep_png=False) \
            if image else ""
        if found:
            size = covercheck.image_size(found)
            why = covercheck.under_minimum(size, MIN_COVER_PIXELS)
            if not why and small != (0, 0) \
                    and covercheck.pixels(size) <= covercheck.pixels(small):
                why = "%s, is no larger than its own %s" % (
                    covercheck.shown(size), covercheck.shown(small))
            if not why and thumbnails.embed_cover_file(
                    base, produced, found, os.path.join(scratch, "cover.jpg"),
                    thumbnails.cover_threshold(), thumbnails.cover_quality(),
                    imagesizes.geometry(imagesizes.DEFAULT_TIER) or "",
                    origin="an online search") == 0:
                self.counters.note("%s: a cover found online is embedded"
                                   % base)
                return
            runlog.detail("    %s: the cover found, %s" % (
                base, why or "could not be embedded"))
        if verdict is None:
            self.counters.note("%s: has no cover, and none was found" % base)
        elif verdict.small:
            self.counters.note("%s: keeps its small cover, no larger one was "
                               "found" % base)
        elif (mutagentags.remove_cover(produced) == 0
              and not onlinecover.has_embedded_cover(produced)):
            self.counters.note("%s: its unfit cover is taken out, and no other "
                               "was found" % base)
        else:
            self.counters.note("%s: its unfit cover could not be taken out"
                               % base)

    def cover_subject(self, relative: str,
                      produced: str) -> onlinecover.Subject:
        """What the audiobook read from the e-book ``relative`` is looked for
        as: an audiobook, by the book's file name and the tags the engine
        gave ``produced``, the folders it lies in as its possible author."""
        source = os.path.join(self.in_path, relative)
        tags = onlinecover.probe_tags(produced)
        folders = onlinecover.folders_below(self.in_path,
                                            os.path.dirname(source))
        subject = onlinecover.subject_for(
            os.path.splitext(os.path.basename(relative))[0],
            onlinecover.media_seconds(produced),
            tag_titles=[tags.get("title", ""), tags.get("album", "")],
            tag_creators=[tags.get("artist", ""), tags.get("album_artist", ""),
                          tags.get("composer", "")],
            guessed_creators=list(reversed(folders or [])))
        subject.content, subject.why = "audiobook", "read aloud from an e-book"
        subject.folders = folders
        return subject

    def _publish(self, number: int, base: str, relative: str, lossless: str,
                 opus: str, narrated_seconds: str, opus_log: str = "") -> None:
        """The two output files, the lossless one first so the file the resume
        check reads is written last. ``opus_log`` is what the encode said, for
        a book it failed."""
        if self.opus_bitrate != 0 and not opus:
            self.counters.report_progress(
                "failed", number,
                "FAILED (read, but could not be encoded to Opus): %s" % base,
                toolcapture.replay_text(toolcapture.from_log(
                    opus_log, "encoded nothing", base, "convert-audio")))
            return

        def emit(made: str, extension: str) -> str:
            """One of the two files into the output, in place of an earlier
            run's where the book is read again."""
            target = output_path_for(self.out_path, relative, extension)
            return emit_output(made, target, self.again.place(
                redo.OUTPUT, source,
                self.names.get(extension, {}).get(target, [target]),
                self.run_marker, self.claims_dir)
                if self.again.wants(redo.OUTPUT) else "")

        source = os.path.join(self.in_path, relative)
        landed = []
        written = ""
        if lossless:
            extension = lossless.rsplit(".", 1)[-1]
            landed.append(emit(lossless, extension))
            if not landed[-1]:
                self.counters.report_progress(
                    "failed", number,
                    "FAILED (could not write the output): %s" % base)
                return
            written = extension

        if opus:
            landed.append(emit(opus, "opus"))
            if not landed[-1]:
                self.counters.report_progress(
                    "failed", number,
                    "FAILED (could not write the output): %s" % base)
                return
            written = "%s + opus" % written if written else "opus"

        self.again.done(redo.OUTPUT, source, *landed)
        self.counters.tally_duration(narrated_seconds)
        self.counters.report_progress("narrated", number,
                                      "Done (%s): %s" % (written, base))


def footer(state: Run) -> None:
    """What a run of this shape is judged on: how many books it got through, what
    it cost in wall-clock, and how much faster than real time it read.

    Per book and the speed-up both divide by what was READ, not by what was
    found: a resumed run that skipped 40 of 43 books did the work of three, and
    dividing by 43 would report a machine four times faster than it is.

    Named above every point the run can be cut short, so a Ctrl+C - which on a
    library of audiobooks can easily land hours in - reports the same figures for
    the books that were finished instead of throwing the whole account away.
    """
    counters = state.counters
    narrated = counters.read("narrated")
    try:
        with open(os.path.join(counters.dir, "duration")) as handle:
            audio_seconds = float(handle.read() or 0)
    except (OSError, ValueError):
        audio_seconds = 0.0
    end = state.run_end if state.run_end is not None else time.time()
    total_seconds = end - state.run_start

    runlog.say("\n")
    runlog.say("Stats\n")
    runlog.say("=====\n")
    runlog.say("Books found:       %d\n" % state.total)
    runlog.say("Read:              %d\n" % narrated)
    runlog.say("Skipped (done):    %d\n" % counters.read("skipped"))
    runlog.say("Failed:            %d\n" % counters.read("failed"))
    runlog.say("Total time:        %.2f s (%s)\n"
               % (total_seconds, formatting.fmt_hms("%.2f" % total_seconds)))
    # The rows about the audio only once there is some: a run that skipped or
    # failed every book produced none, and "0 s" at "0x" says nothing the counts
    # above have not.
    if narrated > 0:
        runlog.say("Audio produced:    %.0f s (%s)\n"
                   % (audio_seconds,
                      formatting.fmt_hms("%.2f" % audio_seconds)))
        per_book = total_seconds / narrated
        runlog.say("Time per book:     %.2f s (%s)\n"
                   % (per_book, formatting.fmt_hms("%.2f" % per_book)))
        if total_seconds > 0:
            runlog.say("Real-time speedup: %sx\n" % formatting.fmt_ratio(
                "%.6f" % (audio_seconds / total_seconds)))
    for label, meter_file in (
            ("Language model:    ", getattr(state, "language_meter", "")),
            ("Cover model:       ", getattr(state, "cover_meter", ""))):
        if meter_file:
            spans, tally = modelmeter.gathered(meter_file)
            if tally.requests > 1:
                runlog.say("%s%s\n" % (label, modelmeter.rate_line(
                    "all", spans.seconds, tally)))

    sys.stderr.flush()
    safety.report_safety_skips()


def order_books_by_size(scan: list) -> list:
    """The fallback ordering, and the one the whole run uses when nothing can
    measure a book: biggest byte count first, path order breaking the ties - so a
    re-run of an unchanged library queues in the same order twice."""
    return [relative for _size, relative in
            sorted(scan, key=lambda entry: (-entry[0], entry[1]))]


def _weigh_queue(state: Run, scan: list) -> list:
    """The books, longest first.

    Starting the long books at the front means they finish near the beginning of
    the run instead of one huge book landing last and holding the device on its
    own while everything else has drained.
    """
    weighed = []
    for _size, relative in scan:
        if safety.abort_requested():
            break
        weighed.append(state.book_queue_weight(relative))
    return [relative for _words, relative in
            sorted(weighed, key=lambda entry: (-entry[0], entry[1]))]


def main(argv: list, program: str = "read-library",
         script_dir: str = "") -> int:
    declaration = spec(program)
    result, status = clioptions.read_command_line(declaration, argv)
    if result is None:
        return status

    keep_lossless = "o" not in result.given
    opus_bitrate = int(result.values["opusBitrate"] or DEFAULT_OPUS_BITRATE)

    # Refused rather than quietly reduced to "read the books and throw them
    # away": hours of narration whose output nobody kept is the one outcome no
    # run wants.
    if opus_bitrate == 0 and not keep_lossless:
        sys.stderr.write("%s\n\nerror: -o with -b 0 would leave nothing to "
                         "write.\n\n%s\n"
                         % (declaration.credits,
                            clioptions.page(declaration)))
        return 1

    # Which extensions a finished book occupies in the output, in the order they
    # are published - and therefore which of them means "this book is done" (the
    # LAST one). With an Opus that is the Opus; without one, the lossless file,
    # which is a .flac when the engine left a master behind and its own .m4b when
    # it did not.
    resume_extensions = ["opus"] if opus_bitrate != 0 else ["flac", "m4b"]

    if clioptions.refuse_instructions(declaration, result,
                                      "A" in result.given, "needs -A"):
        return 1
    parts = redo.typed(declaration, result, REDO_PARTS)
    if parts is None:
        return 1
    paths = clioptions.path_arguments(declaration, result.positionals, 2, 2)
    if paths is None:
        return 1

    in_path, out_path = paths

    if not os.path.isdir(in_path):
        clioptions.refuse_missing_dir(declaration, in_path)
        return 1

    # An audiobook is not an e-book, so this could not read its own output back
    # in - but the guard is asked for anyway, and before anything is created: the
    # output tree mirrors the input's sub-folders, so an output INSIDE the input
    # would grow a copy of the library's own structure inside itself.
    if safety.require_separate_output(in_path, out_path):
        return 1

    script_dir = script_dir or commands.script_dir()
    result.values["again"] = redo.Redo(program, script_dir, parts,
                                       (in_path, out_path))

    try:
        return _settle_and_read(result, program, script_dir, in_path, out_path,
                                opus_bitrate, keep_lossless,
                                resume_extensions)
    finally:
        # The ffmpeg pin can make the run directory before init_ram_base
        # does, and every refusal after it must hand it back.
        ramscratch.run_exit_cleanup()


def _settle_and_read(result, program: str, script_dir: str, in_path: str,
                     out_path: str, opus_bitrate: int, keep_lossless: bool,
                     resume_extensions: list) -> int:
    # The external tools THIS script drives. The narration's own belong to the
    # checkout and are settled by the narration library below.
    # ImageMagick sizes up and recompresses each book's cover as well.
    tools = ["ffmpeg", "ffprobe", imagemagick.CONVERT_SPEC]
    if opus_bitrate != 0:
        tools += ["rsync", "python3"]
    ffmpegselect.select_ffmpeg()
    ffmpegselect.report_ffmpeg_selection()
    if tooldeps.require_tools(program, tools):
        return 1
    runlog.warn_uncounted_progress()
    _settle_mkvtoolnix(opus_bitrate != 0)

    narration_engine = result.values["narrationEngine"] or "xtts"
    # The narration library reads the engine from the environment - for the
    # language check just below as much as for the engine's own command line - so
    # -e only selects anything once it is set there.
    runcontext.settle("narrationEngine", narration_engine)
    narration_language = ""
    language_arg = result.values["languageArg"]
    if language_arg:
        # Checked HERE, once, rather than discovered by the engine inside a queue
        # that is hours deep: an engine that cannot speak it refuses every single
        # book, one by one, after the model has loaded.
        narration_language = booklanguage.book_language_code(language_arg)
        if (not narration_language
                or not booknarration.narration_supports_language(
                    narration_language)):
            sys.stderr.write('\nCannot read a library in "%s" with the %s '
                             "engine.\n\n" % (language_arg, narration_engine))
            supported = booknarration.narration_language_list()
            if supported:
                sys.stderr.write("  it speaks (ISO 639-3):  %s\n" % supported)
            else:
                sys.stderr.write("  give a language as an ISO 639-3 code (eng, "
                                 "deu, fra, ita, ...)\n")
            sys.stderr.write("\nNothing was changed.\n")
            return 1

    # Nothing to read? Said before the output folder is created, so a run refused
    # here leaves nothing behind.
    book_what = "e-books (%s)" % enums.extension_list(
        list(enums.NARRATABLE_BOOK_EXTENSIONS))
    scan = _scan_books(in_path)
    if not scan:
        return safety.fail_no_relevant_input(in_path, book_what)

    # A PDF's text is read by poppler when it is there, so a library of nothing
    # but PDFs loses nothing to a missing Calibre on this count.
    text_needs_calibre = (
        not tooldeps.tool_present("pdftotext")
        or any(not relative.lower().endswith(".pdf")
               for _size, relative in scan))
    if (not narration_language and text_needs_calibre
            and not tooldeps.tool_present("ebook-convert")):
        log("WARNING: Calibre's ebook-convert is not installed (apt install "
            "calibre) - a book whose")
        log("         metadata does not state its language cannot have it read "
            "out of its text, and")
        log("         is narrated in the engine's default (English) instead. "
            "Pass -l to set one for")
        log("         the whole run.")

    statusline.init_status_line()

    ramscratch.init_ram_base(os.environ.get("readLibraryRamBase", ""))
    temp_path, temp_status = ramscratch.ram_scratch_dir("readLibrary")
    counter_dir, counter_status = ramscratch.ram_scratch_dir(
        "readLibrary.counters")
    if temp_status != 0 or counter_status != 0 or not temp_path \
            or not counter_dir:
        return safety.no_scratch()
    ramscratch.add_exit_cleanup([temp_path, counter_dir])

    try:
        return _read(result, program, script_dir, in_path, out_path, temp_path,
                     counter_dir, scan, opus_bitrate, keep_lossless,
                     resume_extensions, narration_language, narration_engine)
    finally:
        # The refresher is stopped here as well as after the queue drains: an
        # early exit leaves the run without reaching that line, and a refresher
        # that outlived it would keep redrawing over whatever was printed next.
        console.hide_active()


def _scan_books(in_path: str) -> list:
    """Every readable book anywhere under the input tree, as (size, relpath).

    The size is carried along because it is the fallback ordering; the ordering
    this run actually wants is by word count, which costs a conversion per book
    and is done in the pass after this one.
    """
    wanted = tuple("." + extension.lower()
                   for extension in enums.NARRATABLE_BOOK_EXTENSIONS)
    found = []
    for parent, _dirs, names in os.walk(in_path):
        for name in names:
            if not name.lower().endswith(wanted):
                continue
            path = os.path.join(parent, name)
            try:
                size = os.path.getsize(path)
            except OSError:
                size = 0
            found.append((size, os.path.relpath(path, in_path)))
    return found


def _read(result, program: str, script_dir: str, in_path: str, out_path: str,
          temp_path: str, counter_dir: str, scan: list,
          opus_bitrate: int, keep_lossless: bool, resume_extensions: list,
          narration_language: str, narration_engine: str) -> int:
    run_start = time.time()

    safety.init_safety_log(os.path.join(counter_dir, "safetySkips.log"))
    safety.init_abort_flag(os.path.join(counter_dir, "abortRequested"))
    safety.trap_run_abort()

    # Stamped at run start. The resume guard must only fire for audiobooks left
    # by a PREVIOUS run, not for a same-run sibling whose stem happens to collide
    # (a "story.epub" and a "story.pdf" in one folder both target "story.m4b").
    run_marker = os.path.join(counter_dir, "runStart")
    open(run_marker, "w").close()

    # Settle the checkout, its interpreter and the device once, before any book is
    # read - and before the output folder is created, so a machine without a
    # usable checkout is told so by a run that changed nothing.
    if booknarration.init_book_narration(
            result.values["narrationCheckout"],
            result.values["narrationDeviceArg"]) != 0:
        return 1

    device = runcontext.get("narrationDevice", "")
    if result.values["jobs"]:
        jobs = int(result.values["jobs"])
        jobs_from = "-j"
    else:
        # One book is one loaded model, so what decides this is what the device
        # has room for.
        jobs = int(booknarration.narration_job_budget(device))
        jobs_from = device

    # The engine's own output is what says whether a book is hung and which stage
    # it is in, so it reaches the console under -v, at every job count: several
    # books read at once tag each line with the book it is about, and the long
    # silences of a slow model stop looking like a hung run without a -j 1 rerun
    # that slows the run down several times over. Under -q it is progress like
    # any other, and stays in the log.
    runcontext.settle("narrationVerbose", (
        "1" if runlog.verbosity() >= runlog.VERBOSE else "0"))

    # How many cores the Opus encode of a finished book may use. The narration of
    # the NEXT books runs alongside it, so one full set of cores per reader would
    # oversubscribe the machine by exactly <jobs>.
    opus_jobs = max(1, runlog.cpu_count() // max(1, jobs))

    # The voice sample(s), prepared once for the whole run rather than per book:
    # the cut and the transcode are the same work for every book that uses one.
    voice_sample = result.values["voiceSample"]
    voice_map = ""
    if voice_sample:
        if not os.path.exists(voice_sample):
            sys.stderr.write('\nVoice sample "%s" does not exist.\n\n%s\n'
                             % (voice_sample,
                                clioptions.page(spec(program))))
            return 1
        # The log is passed, not defaulted: preparing the samples is where a
        # file that names no language is reported, and that report goes through
        # the run's own log rather than being swallowed.
        voice_map = voicesamples.prepare_voice_samples(voice_sample, temp_path,
                                                       log)
        if not voice_map:
            sys.stderr.write('\nNo usable voice sample was found in "%s".\n'
                             % voice_sample)
            sys.stderr.write("Give an audio or video file with speech in it, or "
                             "a folder of them named\n")
            sys.stderr.write("after the languages they speak (deu.wav, "
                             "german.m4a, de.mp3, default.wav),\n")
            sys.stderr.write("or omit -V to use the engine's own voice. Nothing "
                             "was changed.\n")
            return 1
    runcontext.settle("narrationVoiceMap", voice_map or "")

    os.makedirs(out_path, exist_ok=True)

    total = len(scan)
    counters = Counters(counter_dir, total)
    straight_away, why_not = covercheck.model_straight_away()
    state = Run(
        in_path=in_path, out_path=out_path, temp_path=temp_path,
        script_dir=script_dir, counters=counters, total=total,
        opus_bitrate=opus_bitrate, keep_lossless=keep_lossless,
        opus_jobs=opus_jobs, narration_jobs=jobs,
        resume_extensions=resume_extensions,
        run_marker=run_marker, again=result.values["again"],
        names={extension: redo.names_given(
            output_path_for(out_path, relative, extension)
            for _size, relative in scan)
               for extension in ("opus", "flac", "m4b")},
        claims_dir=os.path.join(counter_dir, "claims"),
        narration_language=narration_language,
        narration_engine=narration_engine,
        language_meter=os.path.join(counter_dir, "language.meter"),
        cover_meter=os.path.join(counter_dir, "cover.meter"),
        cover_catalogues=not straight_away,
        run_start=run_start,
        run_start_epoch=int(run_start), run_end=None,
    )

    # Named BEFORE the measuring pass, not after it: the pass is the long step a
    # Ctrl+C lands in, and the abort trap ends the run by printing the closing
    # report - which is nothing until it is named. The counters it reads are not
    # written yet, and the footer reads a missing counter as zero.
    safety.set_run_footer(lambda: footer(state))

    state.again.announce(redo.OUTPUT, [
        os.path.join(in_path, relative) for _size, relative in scan
        if book_already_read(out_path, relative, resume_extensions, run_marker)])
    books = _order_the_queue(state, scan, total)
    if safety.abort_requested():
        safety.exit_if_aborted()

    for counter in ("current", "started", "narrated", "skipped", "failed"):
        counters.write(counter, 0)
    os.makedirs(os.path.join(counter_dir, "active"), exist_ok=True)
    with open(os.path.join(counter_dir, "duration"), "w") as handle:
        handle.write("0\n")

    _announce(state, jobs, jobs_from, device, voice_map, voice_sample,
              why_not)

    # The row is pinned whenever the engine's own output stays in its log, at
    # every job count - its progress is read from the tail of that very log.
    # Under -v the output is teed to the console instead, and would scroll a row
    # that is rewritten in place into litter.
    if runcontext.get("narrationVerbose", None) == "0":
        counters.console.show(state.reading_status_text)

    # On a checkout whose environment is not populated yet, the FIRST book is read
    # on its own: that book's run is also the checkout's own dependency install,
    # and two of those installing into the same environment at once is how a
    # half-written package tree happens - which would break every book after it.
    first_book = 0
    if (runcontext.get("narrationEnvReady", "1") == "0" and jobs > 1
            and total > 1):
        log("The checkout's environment is not populated yet - reading the first "
            "book on its own,")
        log("so the dependency install it triggers happens once instead of in %d "
            "processes at once." % jobs)
        workerpool.map(books[:1], 1, state.read_book)
        first_book = 1

    workerpool.map(books[first_book:], jobs, state.read_book)
    counters.console.hide()
    safety.exit_if_aborted()

    state.again.finish()
    state.run_end = time.time()
    safety.print_run_footer()
    return workerpool.exit_status(1 if counters.read("failed") else 0)


def _order_the_queue(state: Run, scan: list, total: int) -> list:
    """The queue, longest book first - or by byte size when nothing can measure a
    book.

    Whether the measuring can be spent at all depends on what is installed.
    Calibre reads every narratable format; poppler reads only PDF, and is merely
    the fast way to do it. So the pass needs Calibre, unless the library is
    nothing but PDFs and poppler is there to read them - and with neither present
    there is nothing to measure with.
    """
    needs_calibre = any(not relative.lower().endswith(".pdf")
                        for _size, relative in scan)
    weigh = True
    if not tooldeps.tool_present("ebook-convert"):
        if needs_calibre or not tooldeps.tool_present("pdftotext"):
            weigh = False
            log("WARNING: Calibre's ebook-convert is not installed (apt install "
                "calibre), so how long")
            log("         each book is cannot be measured. The queue is ordered "
                "by file size instead,")
            log("         which reads an illustrated book or a scanned PDF as "
                "though it were long.")
    has_pdf = any(relative.lower().endswith(".pdf") for _size, relative in scan)
    if weigh and has_pdf and not tooldeps.tool_present("pdftotext"):
        log("NOTE: poppler-utils is not installed (apt install poppler-utils), "
            "so the PDFs are")
        log("      measured with Calibre instead, which is much slower at it. "
            "Only the ordering")
        log("      pass below is affected; nothing about the audiobooks changes.")

    if not weigh:
        return order_books_by_size(scan)

    log("Measuring %d book(s) to read the longest first - this takes a moment."
        % total)
    weigh_start = time.time()
    books = _weigh_queue(state, scan)
    # A Ctrl+C during a pass this long has to end the run HERE. Left to itself it
    # would fall through to a queue built from however many books were weighed,
    # and start narrating them.
    safety.exit_if_aborted()
    log("Measured %d book(s) in %s."
        % (total, formatting.fmt_clock(int(time.time() - weigh_start))))
    return books


def _announce(state: Run, jobs: int, jobs_from: str, device: str,
              voice_map: str, voice_sample: str,
              no_model_why: str = "") -> None:
    line = "Reading %d book(s), %d at a time" % (state.total, jobs)
    if jobs_from == "-j":
        line += " (-j)"
    elif device == "cuda":
        line += " (%s, %s GB of free VRAM each)" % (
            device, booknarration.narration_vram_per_book())
    else:
        line += " (%s)" % device
    runlog.say(line + "\n")

    description = "the engine's own"
    if voice_map:
        entries = [entry for entry in voice_map.split("\n") if entry]
        languages = [entry.split("\t")[0] for entry in entries]
        if len(entries) <= 1 and languages == ["-"]:
            description = "cloned from %s" % voice_sample
        else:
            description = "cloned, one per language (%s)" % " ".join(languages)
    runlog.say("Voice: %s\n" % description)

    if state.opus_bitrate == 0:
        runlog.say("Output: the lossless file only\n")
    elif state.keep_lossless:
        runlog.say("Output: %d kbps mono Opus, with the lossless file beside "
                   "it\n" % state.opus_bitrate)
    else:
        runlog.say("Output: %d kbps mono Opus\n" % state.opus_bitrate)
    runlog.say("Covers: %s\n" % _covers_line(state.cover_catalogues,
                                               no_model_why))
    instructions.announce(aicover.tasks())
    runlog.say("\n")


def _covers_line(catalogues: bool, no_model_why: str) -> str:
    """How each book's cover is judged and looked for, as the run opens.
    ``no_model_why`` is why no model searches straight away under -A."""
    lookers, why_not_seen = llmroster.optional(llmroster.COVER_LOOK)
    if lookers:
        judged = "judged by size and on sight"
    elif runcontext.get(runcontext.AI_VARIABLE):
        judged = "judged by size only (%s)" % why_not_seen
    else:
        judged = "judged by size"
    if not catalogues:
        searched = "a model searches for a missing or unfit one"
    elif not onlinecover.enabled():
        searched = "none is looked for, since the coverSearch setting is off"
    else:
        searched = "the catalogues are asked for a missing or unfit one"
        if no_model_why:
            searched += " (no model searches straight away: %s)" % no_model_why
    return "%s; %s" % (judged, searched)


def _settle_mkvtoolnix(opus_wanted: bool) -> None:
    """Settled once and shared with the encoder children this run spawns, so the
    warning is said once by this run rather than by every book's encoder.

    Said at all only when it can cost something: what mkvtoolnix reaches here is
    the cover attached to a Matroska file, and the only file this run hands the
    Opus encoder is the engine's own audiobook - an m4b unless the engine was
    told otherwise, and nothing at all without an Opus copy."""
    present, newly_settled = tooldeps.settle_mkvtoolnix()
    if not newly_settled or present:
        return
    narrated_as = settings.value("narrationFormat").lower()
    if opus_wanted and narrated_as in ("mka", "mkv"):
        log("WARNING: mkvtoolnix not found (apt install mkvtoolnix) - cover art "
            "embedded in Matroska sources")
        log("         will not be extracted for the Opus listening copies; "
            "sidecar images and the other cover")
        log("         sources still work. The chapters are written by mutagen "
            "and do not need it - nothing")
        log("         else is lost.")


def cli(argv: list | None = None) -> int:
    return launch(main, __spec__.name, argv)


if __name__ == "__main__":
    sys.exit(cli())
