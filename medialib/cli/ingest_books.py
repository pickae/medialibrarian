"""ingest-books: a folder of e-books ingested into a clean, uniform library.

Every ingestible book under the input becomes one output file under the output,
keeping the name and the sub-folder layout:

* PDFs are copied across - they never enter the epub pipeline, because a PDF is
  not something to re-flow;
* everything else that is not an epub is converted to epub;
* epubs (and the just-converted ones) are re-converted once more for consistent
  readability - unless -k keeps them: with -k an epub is copied across as a
  PDF is, and the other formats are converted to epub, once, without that
  re-conversion.

An epub is written as EPUB 2, the version the most readers open, unless the
book holds MathML, audio or video, which only an EPUB 3 carries. An epub with a
fixed layout or read-aloud is not re-converted at all: Calibre drops both
whichever version it writes.

None of that throws any of a book away. The steps that DO - dropping the
embedded fonts, deleting the junk/teaser images, downscaling the illustrations,
and stripping a PDF's images - are the ones a reader cannot get back from the
output, so they are all behind -d and off by default. Ask for -d when the
library is for reading on a device and the bytes matter; leave it off when the
output is the copy being kept.

With -t the whole thing is bypassed: every recognised input becomes a raw .txt,
a PDF read by poppler and everything else by ebook-convert.

The input tree is never modified. All intermediate work happens in RAM and only
the finished book reaches the disk, so a book's workspace can be dropped the
moment it is emitted and only a handful are ever resident.
"""

import os
import shutil
import stat
import subprocess
import sys
import tempfile

from medialib import commands
from medialib.lib import (
    adequacy,
    aibookimages,
    archives,
    booktext,
    clioptions,
    console,
    enums,
    epubversion,
    imagebitrate,
    imagecodecs,
    imagemagick,
    imagesizes,
    llmclient,
    llmroster,
    modelmeter,
    ramscratch,
    runlog,
    safety,
    settings,
    toolcapture,
    tooldeps,
    workerpool,
)

USAGE_HEAD = """Usage:
    {program} [options] <inputDir> <outputDir>
Options:"""

OPT_SPEC = """
h |  | Print this help page.
d |  | Discard what only costs bytes: drop the embedded fonts, delete the
          junk/teaser images, downscale the illustrations to at most fullHD,
          and strip a PDF's images. Off by default - none of it can be got
          back from the output.
c |  | Run clean-folder-structure on the output folder when done.
k |  | Keep: an epub is copied across as a PDF is, rather than re-converted.
          The other formats are still converted to epub, once, without that
          re-conversion.
t |  | Text mode: convert every recognized input to a raw .txt file,
          mirroring the input sub-folder layout, instead of the epub pipeline.
z |  | Text mode only: also create a zpaq archive of the resulting folder
          (output folder, or input folder when no conversion was done).
"""

OPT_VARS = ("d:discardExtras c:runCleanFolderStructure k:keep t:textMode "
            "z:zpaqArchive")
OPT_COLUMN = 10
OPT_LONG = "h:help d:discard-extras c:clean-structure k:keep t:text z:zpaq"

# Images larger than this are downscaled to at most the tier's geometry; smaller
# ones are left alone. An illustration inside an epub is read on a reader, not on
# a monitor, which is what the table's default tier is for. The size, in bytes,
# and the quality they are recompressed to are settings.
FILE_SIZE_LIMIT_VARIABLE = "bookImageRecompressBytes"
IMAGE_QUALITY_VARIABLE = "bookImageQuality"


def file_size_limit() -> int:
    """The size, in bytes, from which an e-book's image is downscaled."""
    return int(settings.number(FILE_SIZE_LIMIT_VARIABLE))

# Case-insensitive name substrings that mark a throwaway image (teasers, "back
# matter" adverts) to delete during cleaning.
JUNK_IMAGE_SUBSTRINGS = ("teaser", "backadd")

FONT_EXTENSIONS = ("ttf", "otf")


def spec(program: str) -> clioptions.Spec:
    return clioptions.with_shared_options(clioptions.Spec(
        head=USAGE_HEAD.format(program=program),
        options=OPT_SPEC,
        long=OPT_LONG,
        vars=OPT_VARS,
        column=OPT_COLUMN,
    ))


def _grant_tree_access(path: str) -> None:
    """``chmod -R u+rwX``: the owner gets read and write on everything under
    ``path``, and execute on the directories and on whatever already carried an
    execute bit.

    Each directory is granted BEFORE it is listed, the way chmod's own descent
    does it - a directory missing its write or execute bit cannot have its
    entries reached until it has them. Symlinks are passed over rather than
    followed, which is chmod's own rule, and an entry that refuses is passed
    over too, its error swallowed.
    """
    def grant(target: str) -> None:
        try:
            info = os.stat(target)
        except OSError:
            return
        mode = stat.S_IMODE(info.st_mode)
        wanted = mode | stat.S_IRUSR | stat.S_IWUSR
        # +X, not +x: execute only where some execute bit is already there, so
        # a plain file does not come out of this an executable one.
        any_execute = stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
        if stat.S_ISDIR(info.st_mode) or mode & any_execute:
            wanted |= stat.S_IXUSR
        if wanted != mode:
            try:
                os.chmod(target, wanted)
            except OSError:
                pass

    def descend(directory: str) -> None:
        grant(directory)
        try:
            entries = list(os.scandir(directory))
        except OSError:
            return
        for entry in entries:
            if entry.is_symlink():
                continue
            if entry.is_dir(follow_symlinks=False):
                descend(entry.path)
            else:
                grant(entry.path)

    if os.path.isdir(path):
        descend(path)
    else:
        grant(path)


def safe_rmrf(*paths) -> None:
    """Remove a tree even when an epub extracted read-only content: a directory
    needs write+execute before its own entries can go."""
    for path in paths:
        if not path or not os.path.exists(path):
            continue
        _grant_tree_access(path)
        shutil.rmtree(path, ignore_errors=True)


def _is_image(name: str) -> bool:
    return enums.lower_extension_of(name) in [
        e.lower() for e in enums.BOOK_IMAGE_EXTENSIONS]


def resize_image(path: str, geometry: str,
                 run=subprocess.run, verdict_of=None) -> None:
    """Downscale one image in place, but only when it is big enough to be worth
    it AND has bytes to spare. The name and extension are kept so references
    inside the epub stay valid - for an image-wrapper SVG that rasterises the
    payload, which is exactly the shrink wanted without breaking the link.

    Two questions, and the illustration has to fail both to be left as it is.
    Being under the size limit means the shrink would save nothing worth having;
    being STARVED means it has already been compressed past what its format and
    size need, so scaling it down and re-compressing it at the fixed quality
    below would take a second helping out of a picture that had none to give.
    Either way the file passes through untouched, which is what the copy under
    the branch is for.

    An image nothing could measure is resized, the way an unmeasurable file is
    converted everywhere else here: the check is there to avoid harm, not to
    become a new way of skipping work.
    """
    stem, _, extension = path.rpartition(".")
    temporary = "%s.temp.%s" % (stem or path, extension)
    try:
        size = os.path.getsize(path)
    except OSError:
        return
    if verdict_of is None:
        verdict_of = imagebitrate.image_adequacy
    if size >= file_size_limit() and not adequacy.is_starved(verdict_of(path)):
        done = run(
            imagemagick.convert_argv(
                [imagecodecs.coder_prefixed(path),
                 "-quality", "%d" % settings.number(IMAGE_QUALITY_VARIABLE,
                                                    least=1.0),
                 "-resize", geometry + ">", temporary]),
            stderr=subprocess.DEVNULL)
        if getattr(done, "returncode", 1) != 0:
            return
    else:
        shutil.copyfile(path, temporary)
    os.remove(path)
    shutil.move(temporary, path)


def clean_book_folder(directory: str, geometry: str = "",
                      run=subprocess.run, verdict_of=None, *,
                      book_name: str = "", meter_file: str = "",
                      lookers=None, prepare=None) -> None:
    """Tidy an unpacked epub in place: drop the embedded fonts (the reader falls
    back to a sane default), delete the junk/advertising images (classified by a
    vision model where one is available, else by name substring), and downscale
    what is left.

    Every one of those is a deletion the output cannot be walked back from,
    which is why this is only ever reached under -d.
    """
    for parent, _dirs, names in os.walk(directory):
        for name in names:
            if enums.lower_extension_of(name) in FONT_EXTENSIONS:
                try:
                    os.remove(os.path.join(parent, name))
                except OSError:
                    pass

    images: list[str] = []
    for parent, _dirs, names in os.walk(directory):
        for name in sorted(names, key=os.fsencode):
            if _is_image(name):
                images.append(os.path.join(parent, name))

    # Under the book's time limit, and kept from costing the book: when the
    # check fails, every image stays and the book is still written.
    junk: list[str] = []
    with llmclient.time_limit(llmroster.item_seconds()), \
            llmclient.guarded("the image check for %s"
                              % (book_name or os.path.basename(directory)),
                              runlog.log):
        junk = list(aibookimages.junk_images(
            directory, images, JUNK_IMAGE_SUBSTRINGS,
            book_name=book_name, lookers=lookers,
            meter_file=meter_file, prepare=prepare))
    for path in junk:
        try:
            os.remove(path)
        except OSError:
            pass

    if not geometry:
        return
    for parent, _dirs, names in os.walk(directory):
        for name in sorted(names, key=os.fsencode):
            if _is_image(name):
                resize_image(os.path.join(parent, name), geometry, run=run,
                             verdict_of=verdict_of)


def emit_output(source: str, destination: str, claims_dir: str) -> None:
    """Move a finished book to the output, never clobbering: a collision keeps
    BOTH via a " (N)" suffix. A missing source is a silent no-op - a failed
    conversion simply produces no output for that book.

    The workspace is in RAM and the library on disk, so this is a copy - and a
    copy straight onto the final name would leave a short book exactly where
    the resume check looks if the run is cut off mid-copy. The bytes go to a
    hidden staging name in the destination folder first, and only a finished
    copy is given the real name. The name is claimed by a token in the shared
    scratch before the copy is moved over it, so the final name never appears
    empty or half-written - on a filesystem that cannot hard-link (exFAT),
    claiming it empty was how a cut-off run left a 0-byte book under a
    finished name.

    Several books are emitted in parallel, so another worker may take the same
    name between choosing it and claiming it; the claim never overwrites, and
    is retried with the next free suffix until it actually lands.
    """
    if not os.path.exists(source):
        return
    destination_dir = os.path.dirname(destination) or "."
    try:
        os.makedirs(destination_dir, exist_ok=True)
        handle, staged = tempfile.mkstemp(prefix=".ingestBooks.",
                                          dir=destination_dir)
        os.close(handle)
    except OSError:
        return
    try:
        shutil.copyfile(source, staged)
        for _attempt in range(100):
            candidate = destination
            if os.path.exists(candidate):
                candidate = safety.unique_suffix_path(candidate)
            try:
                if not _claim_name(claims_dir, candidate):
                    continue          # another worker took it; next suffix
            except OSError:
                return                # the scratch itself is failing
            os.replace(staged, candidate)
            os.remove(source)
            return
    finally:
        if os.path.exists(staged):
            os.remove(staged)


def _claim_name(claims_dir: str, candidate: str) -> bool:
    """Reserve ``candidate`` for this worker before anything is placed under
    the name.

    The reservation is a token file in the shared scratch, mirroring the
    destination's path and claimed with O_EXCL, so two workers can never take
    one name: the loser is the one who retries with the next free suffix. The
    token lives in the scratch rather than as an empty file at the destination
    itself, because the destination's filesystem may be one that cannot
    hard-link (exFAT, FAT32), and an empty file there is what a cut-off run
    would leave under a finished book's name.
    """
    token = os.path.join(claims_dir, *candidate.split(os.sep))
    os.makedirs(os.path.dirname(token), exist_ok=True)
    try:
        handle = os.open(token, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        return False
    os.close(handle)
    return True


class Run:
    """One ingest: the settled world its workers inherit, and the counters they
    speak back through because each is a separate process."""

    def __init__(self, in_path, out_path, counter_dir, temp_path, options,
                 total, run_marker):
        self.in_path = in_path
        self.out_path = out_path
        self.counter_dir = counter_dir
        # The run's console: the lock every worker prints under, and the count
        # of books finished.
        self.console = console.Console(counter_dir)
        # Where emit_output's name claims live: fresh with the run, shared by
        # every worker, gone with it - so a claim can never outlive the run it
        # guarded.
        self.claims_dir = os.path.join(counter_dir, "claims")
        self.model_meter = os.path.join(counter_dir, "bookImagesModel.meter")
        self.temp_path = temp_path
        self.options = options
        self.total = total
        self.run_marker = run_marker

    def progress(self, line: str, said: str = "") -> None:
        """Bump the shared counter and print one clean line - and under a FAILED
        one, ``said``: what the tool that failed said
        (:func:`toolcapture.replay_text`), in the same lock.

        The counter counts BOOKS FINISHED against the number of input books, so
        this is called exactly ONCE per book - on every path through, including
        the ones that skip or fail, and always as that book's last line. A step
        inside one book's pipeline reports through note() instead, which prints
        without counting: calling this twice for one book is what produced
        "[2/1]".

        Under -q only a FAILED line is printed; the counting goes on regardless.
        """
        failed = line.startswith("FAILED")
        self.console.counted(line, self.total, name="current", always=failed,
                             after=said if failed else "")

    def note(self, line: str) -> None:
        """An UNCOUNTED line about a step inside one book's pipeline, indented
        so it reads as subordinate. Shares progress()'s lock so the two never
        interleave."""
        self.console.say("        %s\n" % line)

    def _output_extension(self, extension: str) -> str:
        if self.options["textMode"]:
            return "txt"
        return "pdf" if extension == "pdf" else "epub"

    def process_book(self, relative: str) -> None:
        """One input book, all the way to a single output file under the output,
        mirroring its sub-folder. Runs inside a private RAM workspace that is
        removed on the way out."""
        source = os.path.join(self.in_path, relative)
        base = os.path.basename(relative)
        stem = base.rsplit(".", 1)[0] if "." in base else base
        extension = enums.lower_extension_of(base)
        relative_dir = os.path.dirname(relative)
        dest_dir = os.path.join(self.out_path, relative_dir) if relative_dir \
            else self.out_path

        # Skip entirely when the finished output already exists FROM A PREVIOUS
        # RUN. An output newer than the run-start marker belongs to THIS run - a
        # same-stem sibling emitted moments ago - and that collision is
        # emit_output's to settle, which keeps both.
        target = os.path.join(dest_dir,
                              "%s.%s" % (stem, self._output_extension(extension)))
        if os.path.exists(target) and not _newer_than(target, self.run_marker):
            self.progress("Skip (exists): " + base)
            return

        work = tempfile.mkdtemp(prefix="book.", dir=self.temp_path)
        try:
            if self.options["textMode"]:
                self.note("Text: " + base)
                out = os.path.join(work, "out.txt")
                if booktext.book_to_text(source, out) == 0:
                    emit_output(out, os.path.join(dest_dir, stem + ".txt"),
                                self.claims_dir)
                    self.progress("Done (txt): " + base)
                else:
                    self.progress("FAILED (txt): " + base)
                return

            # A PDF is not something to re-flow, so it never enters the epub
            # pipeline: it goes across as a PDF, with its images stripped to
            # shrink it only when -d asked for that.
            if extension == "pdf":
                out = os.path.join(work, "out.pdf")
                if not self.options["discardExtras"]:
                    self.note("PDF (copy): " + base)
                    shutil.copyfile(source, out)
                    emit_output(out, os.path.join(dest_dir, stem + ".pdf"),
                                self.claims_dir)
                    self.progress("Done (pdf): " + base)
                    return
                self.note("PDF: " + base)
                done = toolcapture.run(
                    ["gs", "-sDEVICE=pdfwrite", "-dCompatibilityLevel=1.4",
                     "-dPDFSETTINGS=/default", "-dNOPAUSE", "-dQUIET",
                     "-dBATCH", "-dFILTERIMAGE", "-dCompressFonts=true",
                     "-r25", "-sOutputFile=" + out, source],
                    base, report=False)
                if done.ok:
                    emit_output(out, os.path.join(dest_dir, stem + ".pdf"),
                                self.claims_dir)
                    self.progress("Done (pdf): " + base)
                else:
                    self.progress("FAILED (pdf): " + base,
                                  toolcapture.replay_text(done))
                return

            # An epub with -k goes across whole, the way a PDF goes across
            # without -d: the copy is the book. With -d the cleaning still
            # runs, because -d is what asked to throw part of the book away.
            if extension == "epub" and self.options["keep"] \
                    and not self.options["discardExtras"]:
                out = os.path.join(work, "out.epub")
                self.note("EPUB (copy): " + base)
                shutil.copyfile(source, out)
                emit_output(out, os.path.join(dest_dir, stem + ".epub"),
                            self.claims_dir)
                self.progress("Done (epub): " + base)
                return

            # Everything else is normalised to an epub first.
            epub = os.path.join(work, "book.epub")
            if extension == "epub":
                shutil.copyfile(source, epub)
            else:
                # The scan admits nothing but the input list, so whatever is
                # neither a PDF nor an epub is one of the convertible formats.
                self.note("Converting: " + base)
                done = toolcapture.run(
                    ["ebook-convert", source, epub, "--no-default-epub-cover"],
                    base, report=False)
                if not done.ok:
                    self.progress("FAILED (convert): " + base,
                                  toolcapture.replay_text(done))
                    return
                # With -k this conversion is the book. It was written as the
                # default EPUB 2, which Calibre fills with the EPUB 3 content
                # all the same, so the content says whether it has to be
                # written again as the version that content is valid in.
                needs = (epubversion.needs_epub3(epub)
                         if self.options["keep"] else [])
                if needs:
                    self.note("EPUB 3 (%s): %s" % (", ".join(needs), base))
                    done = toolcapture.run(
                        ["ebook-convert", source, epub,
                         "--no-default-epub-cover", "--epub-version", "3"],
                        base, report=False)
                    if not done.ok:
                        self.progress("FAILED (convert): " + base,
                                      toolcapture.replay_text(done))
                        return

            # Unpacking and repacking exist only to reach the cleaner between
            # them, and the cleaner is what -d gates - so without -d the epub
            # goes to the re-conversion whole, rather than through a round trip
            # that would put back exactly what it took out.
            source_epub = epub
            refused = (archives.unsafe_members(epub, "zip")
                       if self.options["discardExtras"] else [])
            if refused:
                # The archive policy every other unpacker here follows: a
                # member that would land outside the folder is not unpacked,
                # and neither is the rest. The book goes on whole, as it
                # would without -d.
                runlog.error('not unpacking "%s" to clean it: %s (%s)'
                             % (base, refused[0][1], refused[0][0]),
                             files=[source])
            elif self.options["discardExtras"]:
                unpacked = os.path.join(work, "unpacked")
                os.makedirs(unpacked, exist_ok=True)
                toolcapture.run(
                    ["unzip", "-q", "-o", "-d", unpacked, "--", epub], base,
                    warning="could not unpack %s to clean it" % base)
                # A link member allowed in, one pointing inside the book, is
                # still a link on disk; a book is files in folders.
                archives.prune_irregular(unpacked)

                clean_book_folder(unpacked, self.options["imageResolution"],
                                  book_name=base, meter_file=self.model_meter)

                # -y: a link stored as a link, never followed into whatever
                # file it points at.
                source_epub = os.path.join(work, "repacked.epub")
                toolcapture.run(
                    ["zip", "-q", "-r", "-X", "-y", source_epub, "."],
                    base, cwd=unpacked,
                    warning="could not repack %s after cleaning it" % base)

            # Re-converted once more for consistent readability - the step -k
            # answers to - and the epub that went in is the fallback when that
            # heavier step is unavailable. EPUB 2, which the most readers
            # open, unless the book holds what only an EPUB 3 carries; and not
            # at all when Calibre would drop part of the book in either one.
            dropped = ([] if self.options["keep"]
                       else epubversion.calibre_drops(source_epub))
            if dropped:
                self.note("Not re-converted (%s would be lost): %s"
                          % (", ".join(dropped), base))
            if self.options["keep"] or dropped:
                final = source_epub
            else:
                final = os.path.join(work, "final.epub")
                needs = epubversion.needs_epub3(source_epub)
                version = []
                if needs:
                    self.note("EPUB 3 (%s): %s" % (", ".join(needs), base))
                    version = ["--epub-version", "3"]
                done = toolcapture.run(
                    ["ebook-convert", source_epub, final,
                     "--no-default-epub-cover", *version],
                    base, report=False)
                if not done.ok or not os.path.exists(final):
                    runlog.detail("        Re-conversion of %s did not finish (%s), "
                                  "keeping the epub as it was"
                                  % (base, done.failure or "it wrote nothing"))
                    shutil.copyfile(source_epub, final)

            emit_output(final, os.path.join(dest_dir, stem + ".epub"),
                        self.claims_dir)
            self.progress("Done: " + base)
        finally:
            safe_rmrf(work)


def _newer_than(path: str, marker: str) -> bool:
    """``[[ a -nt b ]]``: is a's modification time later than b's?"""
    try:
        return os.path.getmtime(path) > os.path.getmtime(marker)
    except OSError:
        return False


# --- the run -------------------------------------------------------------------

def _books_under(in_path: str):
    """Every ingestible book under the input, LARGEST FILE FIRST.

    Byte size is a cheap probe-free proxy for how long a book takes through its
    single-threaded pipeline, so the big ones start at the front instead of one
    huge book landing last and pinning a core while everything else has drained.
    """
    wanted = {e.lower() for e in enums.BOOK_INPUT_EXTENSIONS}
    found = []
    for parent, _dirs, names in os.walk(in_path):
        for name in names:
            if enums.lower_extension_of(name) not in wanted:
                continue
            full = os.path.join(parent, name)
            try:
                size = os.path.getsize(full)
            except OSError:
                continue
            found.append((size, os.path.relpath(full, in_path)))
    found.sort(key=lambda item: -item[0])
    return [relative for _size, relative in found]


def _word_count(path: str) -> int:
    """``wc -w``: runs of non-whitespace."""
    try:
        with open(path, "rb") as handle:
            return len(handle.read().split())
    except OSError:
        return 0


def _text_output_path(out_path: str, relative: str) -> str:
    """Where text mode puts one input book: its stem plus ``.txt``, in the
    mirrored sub-folder - the same destination process_book emits to."""
    base = os.path.basename(relative)
    stem = base.rsplit(".", 1)[0] if "." in base else base
    relative_dir = os.path.dirname(relative)
    dest_dir = os.path.join(out_path, relative_dir) if relative_dir \
        else out_path
    return os.path.join(dest_dir, stem + ".txt")


def _summary_name(out_path: str, book_outputs) -> str:
    """The word-count summary's path: named after the output folder, unless a
    book's own output claims that name - a top-level book whose stem is the
    folder's name emits exactly there. Then the summary takes the first " (N)"
    variant no book claims, so the book keeps its name.

    The choice is deterministic in the book set rather than in whatever files
    happen to sit in the output: a second run lands on the same summary file
    and overwrites it instead of breeding a new one.
    """
    stem, dot, extension = (os.path.basename(out_path) + ".txt").rpartition(
        ".")
    number = 1
    while True:
        base = stem + dot + extension if number == 1 \
            else "%s (%d)%s%s" % (stem, number, dot, extension)
        candidate = os.path.join(out_path, base)
        if candidate not in book_outputs:
            return candidate
        number += 1


def _text_mode_report(state, books, out_path, temp_path, all_txt,
                      in_path) -> str:
    """Word-count every measured .txt, write the summary the run is named after,
    and say what the whole corpus came to."""
    if all_txt:
        measured = [os.path.join(in_path, relative) for relative in books]
        book_outputs = set()
    else:
        measured = []
        for parent, _dirs, names in os.walk(out_path):
            for name in names:
                if enums.lower_extension_of(name) == "txt":
                    measured.append(os.path.join(parent, name))
        measured.sort(key=os.fsencode)
        book_outputs = {_text_output_path(out_path, relative)
                        for relative in books}

    report = _summary_name(out_path, book_outputs)
    rows, total_words, counted = [], 0, 0
    for path in measured:
        if path == report:
            continue
        words = _word_count(path)
        rows.append((words, path))
        total_words += words
        counted += 1
    rows.sort(key=lambda row: -row[0])
    with open(report, "w") as handle:
        for words, path in rows:
            handle.write("%d\t%s\n" % (words, path))

    runlog.say("Word-count summary written to: %s\n" % report)
    runlog.say("Total words across %d file(s): %d\n" % (counted, total_words))
    return report


def discard_summary(discard_extras: bool, image_resolution: str,
                    has_pdf: bool, has_reflowable: bool) -> str:
    """The run's one line about -d, naming only what it touches in THIS input.

    A PDF loses its images and nothing else; every other book loses its fonts
    and junk images and has its illustrations downscaled. An input of only PDFs
    or of no PDF at all has only one of those two to talk about.
    """
    if discard_extras:
        parts = []
        if has_reflowable:
            parts.append("fonts and junk images dropped, illustrations "
                         "downscaled to %s"
                         % (image_resolution or "the default tier"))
        if has_pdf:
            parts.append("PDF images stripped")
        return "-d: " + ", ".join(parts)
    if not has_reflowable:
        return "Every book kept whole (-d strips a PDF's images)"
    if not has_pdf:
        return ("Every book kept whole (-d discards fonts, junk images and "
                "image resolution)")
    return ("Every book kept whole (-d discards fonts, junk images, image "
            "resolution and a PDF's images)")


def main(argv: list, program: str = "ingest-books",
         script_dir: str = "") -> int:
    declaration = spec(program)
    try:
        result = clioptions.parse(declaration, argv)
        clioptions.settle_verbosity(result)
    except clioptions.HelpRequested:
        sys.stdout.write(clioptions.help_text(declaration))
        return 0
    except clioptions.UsageError as error:
        clioptions.refuse_usage(declaration,
                                error.message)
        return 1

    if clioptions.args_out_of_range(len(result.positionals), 2, None):
        sys.stdout.write(clioptions.no_args_text(declaration))
        return 1

    in_path = result.positionals[0].rstrip("/")
    out_path = result.positionals[1].rstrip("/")
    text_mode = "t" in result.given
    zpaq_archive = "z" in result.given
    clean_structure = "c" in result.given
    discard_extras = "d" in result.given
    keep = "k" in result.given
    script_dir = script_dir or commands.script_dir()

    temp_path = counter_dir = ""
    try:
        ramscratch.init_ram_base()
        temp_path, status = ramscratch.ram_scratch_dir("ingestBooks")
        counter_dir, counter_status = ramscratch.ram_scratch_dir(
            "ingestBooks.counter")
        if status != 0 or counter_status != 0 or not temp_path \
                or not counter_dir:
            sys.stderr.write("\nError: no scratch directory could be made for "
                             "this run.\nNothing was changed.\n")
            return 1
        ramscratch.add_exit_cleanup([temp_path, counter_dir])

        # An emitted epub or pdf is itself an ingestible book, so an output
        # folder inside the input would be ingested again by the next run.
        if safety.require_separate_output(in_path, out_path):
            return 1

        # Built per mode rather than one fixed list: the two modes share almost
        # nothing, and one call names everything a bare machine is missing at
        # once. pdftotext is deliberately absent - book_to_text falls back to
        # ebook-convert without it, so it buys speed and never capability.
        tools = ["ebook-convert"]
        if not text_mode and discard_extras:
            # All of these exist to throw part of a book away: Ghostscript
            # strips a PDF's images, unzip/zip open an epub for the cleaner, and
            # ImageMagick does the downscaling and, through identify, decides
            # which illustration has bytes to spare for it. Without -d none of
            # them runs, so asking for them would refuse a run that has no use
            # for them.
            tools += ["gs", "unzip", "zip", imagemagick.CONVERT_SPEC,
                      imagemagick.IDENTIFY_SPEC]
        if zpaq_archive:
            tools += ["zpaq"]
        runlog.settle_flock()
        if tooldeps.require_tools(
                program, tools):
            return 1
        runlog.warn_uncounted_progress()

        safety.init_safety_log(os.path.join(counter_dir, "safetySkips.log"))
        safety.init_abort_flag(os.path.join(counter_dir, "abortRequested"))
        safety.trap_run_abort()
        safety.set_run_footer(safety.report_safety_skips)

        # Stamped at run start, so the "skip when the output exists" guard fires
        # only for outputs left by a PREVIOUS run.
        run_marker = os.path.join(counter_dir, "runStart")
        open(run_marker, "w").close()

        books = _books_under(in_path)
        total = len(books)
        with open(os.path.join(counter_dir, "current"), "w") as handle:
            handle.write("0")
        if total == 0:
            return safety.fail_no_relevant_input(
                in_path, "e-books (%s)" % enums.extension_list(
                    list(enums.BOOK_INPUT_EXTENSIONS)))

        os.makedirs(out_path, exist_ok=True)
        image_resolution = imagesizes.geometry() or ""
        options = {
            "textMode": text_mode,
            "discardExtras": discard_extras,
            "keep": keep,
            "imageResolution": image_resolution,
        }
        state = Run(os.path.abspath(in_path), os.path.abspath(out_path),
                    counter_dir, temp_path, options, total, run_marker)
        jobs = runlog.cpu_count()

        if text_mode:
            runlog.say("Ingesting %d book(s) in text mode\n" % total)
            runlog.say("=====================================\n")
            runlog.say("\n")
            # All inputs already plain .txt? Then nothing is copied or
            # converted: the originals stay untouched and are measured in place.
            all_txt = all(enums.lower_extension_of(relative) == "txt"
                          for relative in books)
            if all_txt:
                runlog.say("All inputs are already .txt - skipping copy and "
                           "conversion\n")
                runlog.say("\n")
                archive_root = in_path
            else:
                workerpool.map(books, jobs, state.process_book)
                safety.exit_if_aborted()
                archive_root = out_path
            _text_mode_report(state, books, out_path, temp_path, all_txt,
                              in_path)
            if zpaq_archive:
                _archive(out_path, archive_root)
        else:
            runlog.say("Ingesting %d book(s)\n" % total)
            runlog.say("========================\n")
            has_pdf = any(enums.lower_extension_of(relative) == "pdf"
                          for relative in books)
            has_reflowable = any(enums.lower_extension_of(relative) != "pdf"
                                 for relative in books)
            runlog.say(discard_summary(discard_extras, image_resolution,
                                       has_pdf, has_reflowable) + "\n")
            runlog.say("\n")
            # The model servers held here rather than in the workers: one a
            # worker started would stop with it, under every other worker.
            with llmclient.held_for_run(
                    llmroster.run_models((llmroster.BOOK_IMAGE_CHECK,))
                    if discard_extras else [],
                    os.path.join(temp_path, "llmSlots"), runlog.log):
                workerpool.map(books, jobs, state.process_book)
            safety.exit_if_aborted()
            if discard_extras:
                report_image_model(state.model_meter)

        if clean_structure:
            runlog.say("\n")
            runlog.say("Cleaning output folder structure\n")
            commands.run_command("clean-folder-structure", [out_path],
                                 script_dir=script_dir)

        safety.print_run_footer()
        return workerpool.exit_status()
    finally:
        ramscratch.run_exit_cleanup()


def report_image_model(meter_file: str) -> None:
    """What the book-image vision model was asked over the whole run, added up
    from what each book recorded - said only where more than one request ran,
    since one request's line already stands under its book."""
    spans, tally = modelmeter.gathered(meter_file)
    if tally.requests > 1:
        runlog.log("Book-image model over the run: "
                   + modelmeter.rate_line("all", spans.seconds, tally))


def _archive(out_path: str, archive_root: str) -> None:
    """The optional zpaq archive of the resulting corpus: the output folder when
    a conversion happened, or the untouched input when all inputs were already
    text. Named after the output folder and written into it."""
    archive = os.path.join(out_path, os.path.basename(out_path) + ".zpaq")
    runlog.say("\n")
    runlog.say('Creating zpaq archive of "%s" -> %s\n'
               % (archive_root, archive))
    done = toolcapture.run(["zpaq", "a", archive, archive_root, "-m5"],
                           warning='zpaq archiving failed for "%s"'
                           % archive_root)
    if done.ok:
        runlog.say("Archive written: %s\n" % archive)


def cli(argv: list | None = None) -> int:
    settings.load()
    runlog.start_run(argv)
    if tooldeps.require_declared_packages(
            commands.program_name(__spec__.name)):
        return 1
    if argv is None:
        argv = sys.argv[1:]
    return main(argv, program=commands.program_name(__spec__.name),
                script_dir=commands.script_dir())


if __name__ == "__main__":
    sys.exit(cli())
