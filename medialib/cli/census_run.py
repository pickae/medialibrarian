"""The census itself: what content-census does once its command line is read.

Two things here are not visible from the code and decide its shape. One WORKER
per path given, because that is one per disk, and the books alone go to a pool
as wide as the cores - the book row is the one whose cost is the cores rather
than the seek. And every worker is a separate PROCESS, so nothing it learns can
come back in a variable: rows, skips and counts go to files, which the parent
reads back in the order the paths were given.
"""

import os
import shutil
import signal
import sys

from medialib import commands
from medialib.lib import (
    aicomicpdf,
    census,
    censusreuse,
    contentcensus,
    enums,
    ffmpegselect,
    imagemagick,
    llmclient,
    llmroster,
    modelmeter,
    ramscratch,
    runcontext,
    runlog,
    safety,
    tooldeps,
    workerpool,
)
from medialib.lib.runlog import log

CENSUS_TYPES = ("audio", "video", "images", "books", "comics")


class Refusal(Exception):
    """A refusal that ends the run: the text is already what the user sees."""

    def __init__(self, text: str, status: int = 1):
        super().__init__(text)
        self.text = text
        self.status = status


def _capitalise(text: str) -> str:
    """The first character upper-cased, the rest untouched."""
    return text[:1].upper() + text[1:]


def _absolute(path: str) -> str:
    """The physical path, symlinks resolved."""
    return os.path.realpath(path)


# --- the libraries -------------------------------------------------------------

def resolve_input_paths(arguments):
    """Every path given, resolved and checked before anything is scanned - so a
    typo in the third of five folders is found now rather than after the first
    two have been read.

    Returns (paths, report_names). The same folder named twice is one library:
    censusing it twice would write the same report twice and say nothing new.
    """
    in_paths: list = []
    report_names: list = []
    for argument in arguments:
        if not os.path.isdir(argument):
            raise Refusal('\nError: "%s" is not a folder.\n'
                          "Nothing was changed.\n" % argument)
        absolute = _absolute(argument)
        if absolute in in_paths:
            log('Ignoring "%s": that folder is already being censused'
                % argument)
            continue

        name = os.path.basename(absolute)
        if name in ("/", ""):
            name = "root"
        report_name = _capitalise(name)
        # Two libraries named the same would be given the same report names, and
        # the reports are the only thing carrying a library's identity into the
        # cube. Refused up front, naming both, because the two ways it could go
        # wrong are both silent: an overwrite under -o, or a merge into one
        # library in the backend afterwards.
        if report_name in report_names:
            first = in_paths[report_names.index(report_name)]
            raise Refusal(
                '\nError: two of the folders given are both named "%s":\n'
                "  %s\n  %s\n"
                "Their reports would be named the same, and a library is known "
                "by its\nreport name from here on. Rename one, or census them "
                "in separate runs\ninto separate folders. Nothing was "
                "changed.\n" % (name, first, absolute))
        in_paths.append(absolute)
        report_names.append(report_name)

    if not in_paths:
        raise Refusal("\nError: no folder to census.\nNothing was changed.\n")
    return in_paths, report_names


def _folders_at_depth(root: str, depth: int):
    """The folders at exactly <depth> levels below <root>, bytewise-sorted."""
    level = [root]
    for _ in range(depth):
        below: list[str] = []
        for parent in level:
            try:
                with os.scandir(parent) as entries:
                    below.extend(entry.path for entry in entries
                                 if entry.is_dir(follow_symlinks=False))
            except OSError:
                continue
        level = below
    return sorted(level, key=os.fsencode)


def resolve_libraries(in_paths, report_names, depth):
    """Which folders are the libraries, what each is reported as, and which path
    given it was found under - the three parallel lists the run walks.

    The report name is the given folder's name followed by each step down to it,
    every one capitalised, so the whole reads as one camel-case word after the
    type ("videoFilmsMarvel.csv").
    """
    lib_paths, lib_names, lib_roots = [], [], []
    for root_index, root in enumerate(in_paths):
        root_name = report_names[root_index]
        if depth == 0:
            lib_paths.append(root)
            lib_names.append(root_name)
            lib_roots.append(root_index)
            continue

        found = 0
        for candidate in _folders_at_depth(root, depth):
            relative = candidate[len(root):].lstrip("/")
            name = root_name + "".join(
                _capitalise(segment) for segment in relative.split("/"))
            lib_paths.append(candidate)
            lib_names.append(name)
            lib_roots.append(root_index)
            found += 1
        if found == 0:
            log('Nothing %d level(s) below "%s" - no library there, nothing '
                "censused from it" % (depth, root))

    if not lib_paths:
        raise Refusal(
            "\nError: -d %d was asked for, and none of the %d folder(s) given "
            "holds a\nfolder that many levels down, so there is no library to "
            "census.\nNothing was changed.\n" % (depth, len(in_paths)))

    # The same refusal one level further in: two libraries found under different
    # shelves can still work out to one report name ("Films" holding "ExtraX"
    # against "FilmsExtra" holding "X"), and a collision is just as silent here.
    seen_names: dict = {}
    for index, name in enumerate(lib_names):
        if name in seen_names:
            raise Refusal(
                '\nError: two of the libraries found would both be reported as '
                '"%s":\n  %s\n  %s\n'
                "Their reports would be named the same, and a library is known "
                "by its\nreport name from here on. Rename one, or census them "
                "in separate runs\ninto separate folders. Nothing was "
                "changed.\n"
                % (name, lib_paths[seen_names[name]], lib_paths[index]))
        seen_names[name] = index
    return lib_paths, lib_names, lib_roots


# --- where the reports go ------------------------------------------------------

def resolve_out_dirs(lib_paths, out_dir):
    """One report folder per library: the shared -o one, or each library's own.

    Returns (out_dirs, created_root) - the topmost level -o had to create, which
    the run gives back if it writes no report into it.
    """
    if not out_dir:
        for path in lib_paths:
            if not os.access(path, os.W_OK):
                raise Refusal(
                    '\nCannot write the reports into "%s": no write '
                    "permission.\nGive a writable folder with -o instead. "
                    "Nothing was changed.\n" % path)
        return list(lib_paths), ""

    created_root = ""
    if not os.path.exists(out_dir):
        # The topmost level that is missing, remembered before it is made, so the
        # run can take back exactly what it created and nothing that was there.
        probe = out_dir
        while not os.path.isdir(probe):
            created_root = probe
            parent = os.path.dirname(probe) or "."
            if parent == probe:
                break
            probe = parent
        try:
            os.makedirs(out_dir, exist_ok=True)
        except OSError:
            raise Refusal(
                '\nError: the report folder "%s" is not there and could not be '
                "made.\nGive a path whose parent exists and is writable. "
                "Nothing was changed.\n" % out_dir) from None
        log('Created the report folder "%s"' % out_dir)

    if not os.path.isdir(out_dir):
        raise Refusal('\nError: the report folder "%s" is not a folder.\n'
                      "Nothing was changed.\n" % out_dir)
    if not os.access(out_dir, os.W_OK):
        raise Refusal('\nCannot write the reports into "%s": no write '
                      "permission.\nGive a writable folder with -o instead. "
                      "Nothing was changed.\n" % out_dir)
    resolved = _absolute(out_dir)
    return [resolved] * len(lib_paths), created_root


# --- the file lists ------------------------------------------------------------

def collect_files(lib_paths, extensions):
    """Every file this census can read, all libraries at once.

    Collected up front rather than streamed, for the two things that need the
    whole list before the first file is probed: the "[n/total]" progress lines,
    and the tool preflight, which asks only for the tools the types actually
    present in THESE trees need.

    One flat list with the per-library ranges beside it, bytewise-sorted, so
    the run is deterministic and the reports diff against the last one.
    """
    wanted = {extension.lower() for extension in extensions}
    files: list = []
    totals: list = []
    starts: list = []
    for path in lib_paths:
        starts.append(len(files))
        found = []
        for parent, _dirs, names in os.walk(path):
            for name in names:
                candidate = os.path.join(parent, name)
                if not os.path.isfile(candidate):
                    continue
                extension = os.path.splitext(name)[1].lstrip(".").lower()
                if extension in wanted:
                    found.append(candidate)
        found.sort(key=os.fsencode)
        files.extend(found)
        totals.append(len(found))
        if not found:
            log('Nothing this census can read under "%s" - no report for it'
                % path)
    return files, totals, starts


# --- the tools THIS tree needs -------------------------------------------------
# Asked for per content type actually present - unrar only when the input holds a
# .cbr: a library of audiobooks should not have to have mediainfo, poppler and
# Calibre installed to be censused. The split between "refuse without it" and
# "say it is missing and go on" is what its absence COSTS - a whole report, or
# one column.

def seen_extensions(files):
    """The extensions the trees hold, in the order the file list meets them."""
    seen = []
    for path in files:
        extension = enums.lower_extension_of(path)
        if extension and extension not in seen:
            seen.append(extension)
    return seen


def needed_tools(seen, run_bi):
    """The tools whose absence would cost a whole content type, each named once -
    a tool two types both need is not reported as missing twice."""
    def any_seen(*extensions):
        return any(extension in seen for extension in extensions)

    tools = []

    def add(*specs):
        for spec in specs:
            if spec not in tools:
                tools.append(spec)

    if any_seen(*enums.AUDIO_EXTENSIONS):
        add("ffprobe")
    if any_seen(*runcontext.get(
            "censusVideoExtensions",
            contentcensus.census_video_extensions()).split()):
        add("ffprobe")
    if any_seen(*enums.IMAGE_EXTENSIONS):
        add(imagemagick.IDENTIFY_SPEC)
    if any_seen("cbz"):
        add("unzip", imagemagick.IDENTIFY_SPEC)
    if any_seen("cbr"):
        add("unrar", imagemagick.IDENTIFY_SPEC)
    if any_seen("cb7"):
        add("7z|7zz|7za", imagemagick.IDENTIFY_SPEC)
    if any_seen("cbt"):
        add(imagemagick.IDENTIFY_SPEC)
    # duckdb is asked for HERE and not when the cubes are built, which is the
    # whole point of a preflight: -b's work happens after the census, so a
    # machine without DuckDB would otherwise walk an entire library and only then
    # discover it cannot do the half it was asked for.
    if run_bi:
        add("duckdb")
    return tools


def _books_needing_calibre():
    """The book formats Calibre is asked for: everything that is neither already
    text nor a PDF, because a PDF is read by pdftotext instead - so its word
    count survives a machine with no Calibre on it."""
    comic_pdf = os.environ.get(
        "comicPdfExtensions", " ".join(enums.COMIC_PDF_EXTENSIONS)).split()
    return [extension for extension in enums.BOOK_INPUT_EXTENSIONS
            if extension != "txt" and extension not in comic_pdf]


def warn_optional_tools(seen):
    """The optional tools, announced once here rather than discovered per file.
    Each says which column it costs, so an empty cell in a report is never a
    surprise."""
    def any_seen(extensions):
        return any(extension in seen for extension in extensions)

    video = runcontext.get("censusVideoExtensions",
                           contentcensus.census_video_extensions()).split()
    comic_pdf = os.environ.get(
        "comicPdfExtensions", " ".join(enums.COMIC_PDF_EXTENSIONS)).split()

    if not runcontext.get("CENSUS_HAVE_MEDIAINFO", "") and any_seen(video):
        log("WARNING: mediainfo is not installed, so the video report's "
            "dynamicRange column is")
        log("         read from ffprobe instead: SDR, HLG, HDR10 and Dolby "
            "Vision are still")
        log("         told apart, but an HDR10+ film reads as the HDR10 it "
            "also is.")

    # Only the formats this input holds: the rest lose nothing it would see.
    calibre_books = [extension for extension in _books_needing_calibre()
                     if extension in seen]
    if not runcontext.get("CENSUS_HAVE_EBOOK_CONVERT", "") and calibre_books:
        log("WARNING: ebook-convert is not installed (it ships in Calibre), so "
            "the books")
        log("         report's word and character counts will be empty for %s."
            % enums.extension_list(calibre_books))
        log("         Every book is still listed with its path and size.")

    if not any_seen(comic_pdf):
        return
    have_pdftotext = runcontext.get("CENSUS_HAVE_PDFTOTEXT", "")
    have_calibre = runcontext.get("CENSUS_HAVE_EBOOK_CONVERT", "")
    # Both halves missing is poppler-utils missing, which is one package and
    # so one warning, saying everything its absence costs.
    if not runcontext.get("CENSUS_HAVE_POPPLER", ""):
        log("WARNING: poppler-utils is not installed, so no PDF can be "
            "examined: every one")
        log("         of them is counted as a book (never as a comic) and "
            "without a page count.")
        if have_pdftotext:
            return
        if have_calibre:
            log("         Their text is read by Calibre instead - the same word "
                "count by a much")
            log("         slower route, so expect this run to take considerably "
                "longer.")
        else:
            log("         With no Calibre either, their word and character "
                "counts will be empty.")
        return

    if not have_pdftotext:
        if have_calibre:
            log("WARNING: pdftotext is not installed (it ships in "
                "poppler-utils), so every PDF")
            log("         is read by Calibre instead. That is the same word "
                "count by a much")
            log("         slower route - expect this run to take considerably "
                "longer.")
        else:
            log("WARNING: neither pdftotext (poppler-utils) nor ebook-convert "
                "(Calibre) is")
            log("         installed, so the books report's word and character "
                "counts will be")
            log("         empty for PDFs. Every one is still listed with its "
                "path and size.")


def census_subject(in_paths, run_bi, program):
    """What the tool refusal says cannot run."""
    subject = "%s on %s" % (program,
                            "these folders" if len(in_paths) > 1
                            else "this folder")
    return subject + " with -b" if run_bi else subject


# --- the census ----------------------------------------------------------------
# Ctrl+C stops the walk but still writes the reports for the files already
# probed, rather than throwing away an hour of reading a slow disk. A flag, not a
# kill: the handler cannot interrupt the probe in flight, so it asks the loop to
# stop after the current file, and with several libraries it stops the run after
# the current one.

class Run:
    """One census: the settled world the workers share, and the files each
    worker writes back into it.

    A class rather than a pile of arguments because a worker is a separate
    process that inherits this whole state at fork and then may only speak back
    through files.
    """

    def __init__(self, lib_paths, lib_names, lib_roots, lib_out_dirs,
                 files, totals, starts, in_paths, scratch, separator,
                 extension, book_jobs, parallel, total, update=False):
        self.lib_paths = lib_paths
        self.lib_names = lib_names
        self.lib_roots = lib_roots
        self.lib_out_dirs = lib_out_dirs
        self.files = files
        self.totals = totals
        self.starts = starts
        self.in_paths = in_paths
        self.scratch = scratch
        self.results = os.path.join(scratch, "results")
        self.counter = os.path.join(scratch, "counter")
        self.console_lock = os.path.join(scratch, "console.lock")
        self.separator = separator
        self.extension = extension
        self.book_jobs = book_jobs
        self.parallel = parallel
        self.total = total
        self.update = update
        self.index = 0                      # the serial run's own progress count

    # --- progress ---------------------------------------------------------
    def progress(self, library, label):
        """The one progress line a file gets.

        Under several workers the counter has to be shared, and the line says
        which library it belongs to - the workers' lines interleave, and
        "[812/40000] 03 - Chapter.opus" on its own would say nothing about which
        of four libraries is 812 files in.
        """
        if not self.parallel:
            self.index += 1
            runlog.say("[%d/%d] %s\n" % (self.index, self.total, label),
                       sys.stderr)
            return
        with open(self.console_lock, "r+b") as handle, runlog.take_lock(handle):
            count = self._count_on(1)
            runlog.say("%s%s: %s\n" % (
                runlog.counted_prefix(count, self.total), library, label),
                sys.stderr)

    def _count_on(self, files):
        """The shared counter moved on by that many. The caller holds the
        console lock."""
        try:
            with open(self.counter) as counter:
                count = int(counter.read() or "0")
        except (OSError, ValueError):
            count = 0
        count += files
        with open(self.counter, "w") as counter:
            counter.write(str(count))
        return count

    def pass_over(self, files):
        """Move the progress on past files that need no reading, which get no
        line of their own."""
        if not self.parallel:
            self.index += files
            return
        with open(self.console_lock, "r+b") as handle, runlog.take_lock(handle):
            self._count_on(files)

    # --- one book, in a worker of the pool --------------------------------
    def book_one(self, file_index, path, shared_scratch, skipped,
                 pdf_stats=""):
        """One book's row. Runs in its own process - the pool's whole reason for
        being - and so gets a PRIVATE scratch: the row builder writes the
        converted text to a fixed name inside CENSUS_SCRATCH, which two
        concurrent book workers must not share.

        Its row and its skip reason go to per-worker files keyed by the file's
        index in the run's sorted list, which merge_book_results folds back in
        that order: the file list is sorted for a reason, and a books report
        whose rows landed in the order the workers finished would not diff
        against the last run.
        """
        # Dispatched but not yet started, and the run was stopped in the
        # meantime: this file was never read, so it gets neither a row nor a
        # skip.
        if safety.abort_requested():
            return
        try:
            work = os.path.join(shared_scratch, "bookwork.%d" % file_index)
            os.makedirs(work, exist_ok=True)
        except OSError:
            log('  WARNING: skipping "%s": no scratch could be made for its '
                "text" % path)
            _write_bytes(os.path.join(shared_scratch,
                                      "bookskip.%d" % file_index),
                         _skip_entry(path, "no scratch could be made for its "
                                           "text"))
            return

        runcontext.settle("CENSUS_SCRATCH", work)
        row, reason = contentcensus.census_row("books", path, self.separator,
                                               pdf_stats)
        if row is not None:
            with open(os.path.join(shared_scratch, "bookrow.%d" % file_index),
                      "w") as handle:
                handle.write(row + "\n")
            # The sanitised flag is raised inside this process, where a variable
            # would die with it, so it is handed back as a marker file the way
            # the row itself is.
            if getattr(row, "sanitised", False):
                open(os.path.join(shared_scratch,
                                  "bookSanitised.%d" % file_index), "w").close()
        else:
            log('  WARNING: skipping "%s": %s' % (path, reason))
            _write_bytes(os.path.join(shared_scratch,
                                      "bookskip.%d" % file_index),
                         _skip_entry(path, reason))
        shutil.rmtree(work, ignore_errors=True)

    def report_path(self, library_index, content):
        """Where that library's report of that type goes."""
        return os.path.join(
            self.lib_out_dirs[library_index],
            "%s%s.%s" % (content, self.lib_names[library_index],
                         self.extension))

    def reuse_rows(self, library_index, rows):
        """Put every row of the last census that still holds into <rows>, and
        return the indexes of the files that got one."""
        earlier = censusreuse.earlier_rows(
            {content: self.report_path(library_index, content)
             for content in CENSUS_TYPES}, self.separator)
        adequacy_wanted = bool(runcontext.get("CENSUS_ADEQUACY", ""))
        start = self.starts[library_index]
        count = self.totals[library_index]
        reused = set()
        for file_index in range(start, start + count):
            found = censusreuse.reusable_row(
                self.files[file_index], earlier, self.separator,
                adequacy_wanted)
            if found is not None:
                content, row = found
                rows[content][file_index] = row + "\n"
                reused.add(file_index)
        self.pass_over(len(reused))
        log('%d of %d file(s) under "%s" are unchanged since the last census, '
            "%d to read" % (len(reused), count, self.lib_paths[library_index],
                            count - len(reused)))
        return reused

    def merge_book_results(self, scratch, start, count, rows, skipped):
        """Fold the pool's per-worker files back into this library's book rows
        and skip log. Returns whether any row had to be sanitised."""
        sanitised = False
        for file_index in range(start, start + count):
            row_file = os.path.join(scratch, "bookrow.%d" % file_index)
            if os.path.exists(row_file):
                with open(row_file, newline="") as handle:
                    rows[file_index] = handle.read()
                os.remove(row_file)
            skip_file = os.path.join(scratch, "bookskip.%d" % file_index)
            if os.path.exists(skip_file):
                with open(skip_file, "rb") as handle:
                    _append_bytes(skipped, handle.read())
                os.remove(skip_file)
            marker = os.path.join(scratch, "bookSanitised.%d" % file_index)
            if os.path.exists(marker):
                sanitised = True
                os.remove(marker)
        return sanitised

    # --- one library ------------------------------------------------------
    def library(self, library_index, scratch, reports_path, skipped_path):
        """Probe every file of one library and write its reports.

        Everything but the books is probed here, one after the other; the books
        are handed to a pool at book_jobs width and their rows folded back in
        file order before the reports are assembled. Returns
        (censused, written, sanitised).
        """
        path = self.lib_paths[library_index]
        report_name = self.lib_names[library_index]
        count = self.totals[library_index]
        start = self.starts[library_index]
        if count == 0:
            return 0, 0, False

        # By the file's index, because rows do not arrive in the order of the
        # file list and the reports are written in it: a report whose rows
        # landed as they were found would not diff against the last one.
        rows: dict = {content: {} for content in CENSUS_TYPES}
        reused = self.reuse_rows(library_index, rows) if self.update else set()
        censused = len(reused)
        sanitised = False

        def walk():
            """Every file read here, in the library's order, but the books:
            handed to the queue as ``((path, index, pdf stats), 0)``. An
            interrupt stops it between two files - here, or in the queue before
            it is asked for the next."""
            nonlocal censused, sanitised
            for file_index in range(start, start + count):
                if safety.abort_requested():
                    break
                if file_index in reused:
                    continue
                file_path = self.files[file_index]
                label = file_path[len(path):].lstrip("/")
                self.progress(report_name, label)
                censused += 1

                content, stats = contentcensus.census_classify(file_path)
                if not content:
                    # cannot happen (the walk matched one of the lists), but a
                    # row is never written for a file whose type cannot be
                    # named
                    continue
                if content == "books":
                    # The one row that is CPU-bound rather than seek-bound, so
                    # the one the cores share. The progress line and the census
                    # count were taken above, in this process, on purpose: the
                    # counter stays one sequence whether or not the books run
                    # in parallel, and the line keeps its place in the
                    # library's file order.
                    yield (file_path, file_index, stats), 0
                    continue

                row, reason = contentcensus.census_row(content, file_path,
                                                       self.separator, stats)
                if row is not None:
                    rows[content][file_index] = row + "\n"
                    if getattr(row, "sanitised", False):
                        sanitised = True
                else:
                    log('  WARNING: skipping "%s": %s' % (file_path, reason))
                    _append_bytes(skipped_path, _skip_entry(file_path, reason))

        log('Censusing %d file(s) under "%s"' % (count, path))
        # A book is started as soon as the walk finds it, beside the walk,
        # rather than once a buffer of them is found. The books' workers are
        # waited for, then their rows and skips folded back in the library's
        # file order - only then is the books file complete, which is what the
        # reports below read.
        workerpool.run(walk(), self.book_jobs, self.book_one,
                       lambda book: (book[1], book[0], scratch, skipped_path,
                                     book[2]),
                       prepared=True, start_after=1)
        if censused < count and safety.abort_requested():
            log("Interrupted - stopping after the file(s) already read "
                'under "%s"' % path)
        if self.merge_book_results(scratch, start, count, rows["books"],
                                   skipped_path):
            sanitised = True

        # --- this library's reports ---------------------------------------
        # Assembled in the scratch and moved into place at the end of each
        # library, so an interrupted or failed run never leaves a half-written
        # report next to a library. A report is only written for a type that got
        # at least one row: four files of which three hold nothing but a header
        # say less than one file does.
        written = 0
        for content in CENSUS_TYPES:
            row_count = len(rows[content])
            if row_count == 0:
                continue
            report = self.report_path(library_index, content)
            if os.path.exists(report):
                log("Replacing the existing %s" % os.path.basename(report))
            staged = os.path.join(scratch, content + ".report")
            with open(staged, "w") as out:
                out.write((census.columns(content, self.separator) or "")
                          + "\n")
                out.writelines(row for _, row
                               in sorted(rows[content].items()))
            failure = safety.put_in_place(staged, report)
            if failure:
                raise OSError("%s could not be written: %s"
                              % (report, failure))
            log('Wrote %d %s row(s) to "%s"' % (row_count, content, report))
            written += 1
            _append_bytes(reports_path, os.fsencode(report) + b"\0")
        return censused, written, sanitised

    # --- one worker's whole job -------------------------------------------
    def root(self, root_index):
        """Every library found under one path given, one after the other,
        because they share its disk.

        Its own CENSUS_SCRATCH, and not only for tidiness: the book conversions
        write their text to one fixed name inside it, so two workers sharing a
        scratch would count each other's books.
        """
        scratch = os.path.join(self.scratch, "worker%d" % root_index)
        os.makedirs(scratch, exist_ok=True)
        runcontext.settle("CENSUS_SCRATCH", scratch)

        reports_path = os.path.join(self.results, "%d.reports" % root_index)
        skipped_path = os.path.join(self.results, "%d.skipped" % root_index)
        open(reports_path, "wb").close()
        open(skipped_path, "wb").close()

        censused = written = 0
        sanitised = False
        for library_index, root in enumerate(self.lib_roots):
            if root != root_index:
                continue
            if safety.abort_requested():
                break
            one, wrote, dirty = self.library(library_index, scratch,
                                             reports_path, skipped_path)
            censused += one
            written += wrote
            sanitised = sanitised or dirty

        with open(os.path.join(self.results, "%d.counts" % root_index),
                  "w") as handle:
            handle.write("%d %d %d\n" % (censused, written, 1 if sanitised
                                         else 0))


def _skip_entry(path, reason):
    """One skip entry: "<path>: <reason>" and a NUL, so a name holding a
    newline survives the round trip."""
    return os.fsencode("%s: %s" % (path, reason)) + b"\0"


def _write_bytes(path, payload):
    with open(path, "wb") as handle:
        handle.write(payload)


def _append_bytes(path, payload):
    with open(path, "ab") as handle:
        handle.write(payload)


# --- the whole run -------------------------------------------------------------

def _cleanup(scratch, created_out_root):
    """What an exit gives back.

    A report folder this run made and then never wrote a report into is given
    back, deepest level first and only while each is empty, so a run that says
    "nothing was changed" has changed nothing - not even a directory.
    """
    if scratch:
        shutil.rmtree(scratch, ignore_errors=True)
    ramscratch.run_exit_cleanup()
    if not created_out_root:
        return
    # Not by os.walk's own listing, which was taken before the children below
    # were removed: a folder that held only an empty folder would still look
    # occupied. rmdir itself refuses a folder that is not empty.
    for parent, _dirs, _files in os.walk(created_out_root, topdown=False):
        try:
            os.rmdir(parent)
        except OSError:
            pass


def run(arguments, depth, out_dir, run_bi, separator, extension,
        script_dir, program, adequacy=False, update=False):
    """Everything after the command line. Returns the process status."""
    in_paths, report_names = resolve_input_paths(arguments)
    lib_paths, lib_names, lib_roots = resolve_libraries(in_paths, report_names,
                                                        depth)

    lib_out_dirs, created_out_root = resolve_out_dirs(lib_paths, out_dir)
    scratch = ""
    try:
        runcontext.settle("CENSUS_SEP", separator)
        contentcensus.census_init(adequacy_wanted=adequacy)
        runlog.settle_flock()

        files, totals, starts = collect_files(
            lib_paths, runcontext.get("censusAllExtensions").split())
        total = len(files)
        if total == 0:
            # It speaks about one folder, which is the only case it can say
            # anything useful about; several empty ones have each been named
            # above.
            readable = enums.extension_list(
                runcontext.get("censusAllExtensions").split())
            if len(lib_paths) == 1:
                return safety.fail_no_relevant_input(
                    lib_paths[0],
                    "files this census can read (%s)" % readable)
            raise Refusal(
                "\nNothing to do: none of the %d libraries holds a file this "
                "census\ncan read (%s).\nNothing was changed.\n"
                % (len(lib_paths), readable))

        seen = seen_extensions(files)
        ffmpegselect.select_ffmpeg()
        ffmpegselect.report_ffmpeg_selection()
        tools = needed_tools(seen, run_bi)
        if tools and tooldeps.require_tools(
                census_subject(in_paths, run_bi, program), tools):
            return 1
        warn_optional_tools(seen)

        ramscratch.init_ram_base(os.environ.get("censusRamBase", ""))
        # The scratch helpers answer with what they printed, and the status
        # beside it.
        scratch, status = ramscratch.ram_scratch_dir("contentCensus")
        if status != 0 or not scratch:
            raise Refusal("\nError: no scratch directory could be made for "
                          "this run.\nNothing was changed.\n")
        results = os.path.join(scratch, "results")
        os.makedirs(results, exist_ok=True)
        runcontext.settle(aicomicpdf.METER_VARIABLE,
                          os.path.join(scratch, "comic-pdf-meter"))

        # The flag is a FILE rather than a variable, because the workers are
        # separate processes and a variable one of them sets is one nobody else
        # ever sees. It lives in the scratch, so it goes when the scratch does.
        safety.init_abort_flag(os.path.join(scratch, "abortRequested"))
        _install_interrupt_handlers()

        # One worker per path given, which is one per disk. A path that turned
        # out to hold no library at all gets no worker.
        worker_roots = [index for index in range(len(in_paths))
                        if index in lib_roots]
        parallel = len(worker_roots) > 1

        # Not named "census": that is the module this file reads its column
        # headers from, and shadowing it here would be a trap for the next edit.
        state = Run(lib_paths, lib_names, lib_roots, lib_out_dirs, files,
                    totals, starts, in_paths, scratch, separator, extension,
                    runlog.cpu_count(), parallel, total, update=update)
        if parallel:
            with open(state.counter, "w") as handle:
                handle.write("0")
            open(state.console_lock, "w").close()
            if not runlog.have_flock():
                log("WARNING: flock is not installed (it ships in util-linux), "
                    "so the progress lines")
                log("         of the libraries being read side by side carry "
                    'no "[n/total]"')
                log("         position. The census itself and its closing "
                    "counts are unaffected.")
            log("Censusing %d libraries from the %d folders given, one worker "
                "each" % (len(lib_paths), len(worker_roots)))
            # The comic judge's server held here rather than in the
            # library workers: one a worker started would stop with it,
            # under the others.
            with llmclient.held_for_run(
                    llmroster.run_models((llmroster.COMIC_PDF_JUDGE,)),
                    os.path.join(scratch, "llmSlots"), log):
                workerpool.run([(in_paths[index], index)
                                for index in worker_roots],
                               len(worker_roots), state.root,
                               lambda root: (root[1],))
        else:
            for root_index in worker_roots:
                state.root(root_index)

        return _summarise(state, worker_roots, results, run_bi, script_dir,
                          total)
    finally:
        _cleanup(scratch, created_out_root)


def _install_interrupt_handlers():
    """TERM and HUP alongside INT: closing the terminal window mid-census is the
    same request as Ctrl+C, and it is the one nobody is watching."""
    def handler(_number, _frame):
        safety.request_abort()

    for number in safety.interrupt_signals():
        try:
            signal.signal(number, handler)
        except (OSError, ValueError):      # pragma: no cover - a odd platform
            pass


def _summarise(state, worker_roots, results, run_bi, script_dir, total):
    """What the workers did, read back in the order the paths were given - so
    the summary, the skip list and the reports handed to -b are the same
    whichever worker happened to finish first."""
    interrupted = safety.abort_requested()
    censused = written = 0
    sanitised = False
    reports, skipped = [], []
    for root_index in worker_roots:
        counts = os.path.join(results, "%d.counts" % root_index)
        if os.path.isfile(counts):
            with open(counts) as handle:
                parts = handle.read().split()
            if len(parts) == 3:
                censused += int(parts[0])
                written += int(parts[1])
                sanitised = sanitised or parts[2] != "0"
        reports.extend(_read_entries(
            os.path.join(results, "%d.reports" % root_index)))
        skipped.extend(_read_entries(
            os.path.join(results, "%d.skipped" % root_index)))

    runlog.say("\n", sys.stderr)
    # Not said of an interrupted run: a worker stopped between writing its
    # report and recording it leaves the count short of what is on disk.
    if written == 0 and not interrupted:
        runlog.error("No report was written: none of the %d file(s) found "
                     "could be censused." % total)
    elif len(state.lib_paths) > 1:
        log("Censused %d of %d file(s) from %d libraries into %d report(s)."
            % (censused, total, len(state.lib_paths), written))
    else:
        log('Censused %d of %d file(s) into %d report(s) in "%s".'
            % (censused, total, written, state.lib_out_dirs[0]))

    if skipped:
        log("%d file(s) were skipped because they are not what their suffix "
            "says:" % len(skipped))
        for entry in skipped:
            log("  " + entry)

    if sanitised:
        log("Tab-separated output: a tab or line break inside a path was "
            "replaced by a space")
        log("in at least one row (a .tsv has no way to quote one). Use the "
            "default .csv to")
        log("keep such paths exactly as they are.")

    meter_file = runcontext.get(aicomicpdf.METER_VARIABLE, "")
    if meter_file:
        spans, tally = modelmeter.gathered(meter_file)
        if tally.requests > 1:
            log("Comic PDF model over the run: "
                + modelmeter.rate_line("all", spans.seconds, tally))

    if run_bi:
        _build_cubes(reports, written, interrupted, script_dir)

    if interrupted:
        return safety.INTERRUPTED_EXIT_STATUS
    if written == 0:
        # The "No report was written" line above: files were found, none was
        # readable, nothing was produced. That is a failed ask, and the status
        # is how the caller tells it from a quiet success.
        return 1
    return workerpool.exit_status()


def _build_cubes(reports, written, interrupted, script_dir):
    """The reports this run wrote are handed over BY NAME rather than by the
    folder they are in, so a -o folder that already holds another census's
    reports is not quietly folded into these cubes.

    An interrupted run is the one case where they are not built: the reports are
    valid files, but they hold only the part of the library that was read, and a
    cube says nothing about how complete the thing it was built from is - so a
    total out of it would be wrong in a way nobody could see afterwards.
    """
    # The interrupt first, whatever was counted: a worker stopped between
    # writing its report and recording it leaves the count at nothing while a
    # report of part of the library is on disk - and that is exactly the case
    # the cubes must not be built from, and must be said.
    if not interrupted and written == 0:
        log("-b: no report was written, so there is nothing to build cubes "
            "from.")
        return
    if interrupted:
        runlog.say("\n", sys.stderr)
        log("-b: the run was interrupted, so the cubes were NOT built - the "
            "reports hold")
        if reports:
            log("    only part of the libraries. Build them from a finished "
                "census with:")
            log("    content-census-bi %s" % os.path.dirname(reports[0]))
        else:
            log("    only part of the libraries.")
        return
    runlog.say("\n", sys.stderr)
    log("Building the cubes from the %d report(s) just written" % written)
    commands.run_command("content-census-bi", reports, script_dir=script_dir,
                         check=False)


def _read_entries(path):
    """The NUL-delimited entries a worker left behind."""
    try:
        with open(path, "rb") as handle:
            payload = handle.read()
    except OSError:
        return []
    return [os.fsdecode(entry) for entry in payload.split(b"\0") if entry]
