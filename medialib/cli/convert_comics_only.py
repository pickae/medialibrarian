"""Standalone lossless ``-O`` phases for ``convert-comics``.

Accepts any comic input that ``convert-comics`` understands — single files
(``.cbz`` including already-AVIF books, ``.cbr``, ``.cb7``, comic ``.pdf``),
loose folders of page images, or folder trees holding any mix of them. Input
discovery is shared with full ``convert-comics`` via
``convert_comics_archive.discover_comic_inputs``.

Books are processed in parallel through the same per-book pipeline as a full
run: read ahead into RAM (:class:`convert_comics._Reader`), unpacked once into
RAM, treated with the selected phases in dependency waves via
:func:`convert_comics.apply_book_phases` and :func:`llmclient.at_once`, and
written atomically to ``<outputDir>`` as soon as each book finishes.

* ``names`` - cleans book and folder names collectively with
  ``clean-folder-structure``, settled before the books are worked on, as in a
  full run;
* ``repack`` - cleans each ``.cbz`` (strips ``__MACOSX``/``._`` and non-image
  junk, flattens stray non-chapter folders, drops duplicate copies of a page
  in another format, numbers pages in reading order, writes existing chapters
  in ``comicChapterStyle`` and stores members at zip level 0), rewriting an
  archive only when something actually changed;
* ``empty`` - drops blank/empty pages (``< 10 KiB`` without ``-A``, or
  ``< 40 KiB`` judged by the ``comic-page-check`` vision model under ``-A``),
  keeping existing chapters aligned with the surviving pages;
* ``ads`` - drops advertisement and promotional pages judged by the
  ``comic-ads`` vision model (needs ``-A``), telling the model the page range
  and any existing chapter overlap, and keeping chapters aligned with the
  surviving pages;
* ``chapters`` - finds and writes chapters into unchaptered long books (over
  ``comicChapterMinPages`` pages; needs ``-A``).

The input is never changed. A book whose ``.cbz`` (or verbatim copy) is
already in ``<outputDir>`` is skipped, as in a full run. A book the phases
leave unchanged is not written (unless ``-c`` copies it verbatim) and is
recorded in ``logs/convert-comics/convert-comics-only-skipped.txt`` for the
phases it passed, so a rerun skips it too.
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import threading
import time
import zipfile
import zlib
from collections.abc import Sequence

from medialib import commands
from medialib.cli import convert_comics as cc
from medialib.cli.convert_comics_archive import (
    comic_container,
    discover_comic_inputs,
    extract,
)
from medialib.lib import (
    aiads,
    aicomicads,
    aicomicchapters,
    aicomicpage,
    aititles,
    chapterphases,
    clioptions,
    comicchapters,
    comicpdf,
    donelog,
    enums,
    errorlog,
    imagemagick,
    keepparts,
    llmclient,
    llmroster,
    ramscratch,
    redo,
    runlog,
    safety,
    toolcapture,
    tooldeps,
)
from medialib.lib.runlog import log

ONLY_PHASES = ("names", "repack", "empty", "ads", *chapterphases.PHASES)
ONLY_NEEDS_AI = ("ads", *chapterphases.PHASES)
# What add-chapters is called among a book's phases, and may be typed as.
CHAPTERS = "chapters"
_FULL_ONLY_FLAGS = ("k", "Q", "u", "g", "s", "m", "f")

# Record of books left unchanged by an -O run, per phase scope, so a rerun
# skips them even though they were not written to <outputDir>.
ONLY_SKIPPED_LOG = os.path.join("convert-comics",
                                "convert-comics-only-skipped.txt")

_PHASE_TASKS = {
    "empty": (llmroster.COMIC_PAGE_CHECK,),
    "ads": (llmroster.COMIC_ADS,),
    CHAPTERS: (llmroster.COMIC_CHAPTERS, llmroster.COMIC_CONTENTS,
               llmroster.CHAPTER_TITLES),
    chapterphases.IMPROVE: (llmroster.CHAPTER_TITLES,),
}


def has_pdf_inputs(comic_paths: Sequence[str]) -> bool:
    """Whether any comic path contains a PDF that may need LLM vetting."""
    return bool(discover_comic_inputs(comic_paths, include_folders=True).pdfs)


def tasks_for_phases(phases: Sequence[str], *,
                     has_pdfs: bool = False) -> tuple:
    """The LLM roster tasks needed by ``phases`` (and PDF vetting when
    ``has_pdfs`` is true), in order and deduplicated."""
    seen: list = []
    if has_pdfs:
        seen.append(llmroster.COMIC_PDF_JUDGE)
    for phase in phases:
        for task in _PHASE_TASKS.get(phase, ()):
            if task not in seen:
                seen.append(task)
    return tuple(seen)


def validate_only(declaration, result) -> tuple[list[str], str, str] | None:
    """Validate ``-O`` phases, incompatible flags and ``<input> <outputDir>``.

    Returns ``(phases, input, output)`` or ``None`` after printing the refusal.
    """
    raw = ",".join(chapterphases.ADD if phase == CHAPTERS else phase
                   for phase in result.values["onlyPhases"].split(","))
    try:
        keepparts.parse(raw, ONLY_PHASES, flag="-O", word="phase")
    except clioptions.UsageError as error:
        clioptions.refuse_usage(declaration, error.message)
        return None
    phases = raw.split(",")
    for letter in _FULL_ONLY_FLAGS:
        if letter in result.given:
            clioptions.refuse_usage(
                declaration,
                "-O names the phases to run on their own, and -%s belongs to "
                "a full conversion.\nDrop one." % letter)
            return None
    for phase in phases:
        if phase in ONLY_NEEDS_AI and "A" not in result.given:
            clioptions.refuse_usage(
                declaration,
                "-O %s asks a language model, and one is asked only under -A."
                % phase)
            return None
    paths = clioptions.path_arguments(declaration, result.positionals, 2, 2)
    if paths is None:
        return None
    in_path, out_path = paths
    phases = [CHAPTERS if phase == chapterphases.ADD else phase
              for phase in phases]
    if not os.path.exists(in_path):
        safety.refuse('path not found: "%s"\nNothing was changed.' % in_path,
                      kind="input-missing", files=[in_path])
        return None
    return phases, in_path, out_path


def _book_key(src: str) -> str:
    """Stable identity for one input comic (file or loose page folder) for the
    skipped-book :class:`donelog.DoneLog`: changes whenever the file is
    replaced or modified."""
    abs_path = os.path.abspath(src).replace("\t", " ").replace("\n", " ")
    try:
        if os.path.isdir(src):
            count = total = newest = 0
            for parent, _dirs, names in os.walk(src):
                for name in names:
                    try:
                        info = os.stat(os.path.join(parent, name))
                    except OSError:
                        continue
                    count += 1
                    total += info.st_size
                    if info.st_mtime_ns > newest:
                        newest = info.st_mtime_ns
            return "%s|dir:%d:%d:%d" % (abs_path, count, total, newest)
        info = os.stat(src)
        return "%s|%d|%d" % (abs_path, info.st_size, info.st_mtime_ns)
    except OSError:
        return ""


def _effective_scope(phases: Sequence[str], *, ai_empty: bool,
                     run_ads: bool, run_chapters: bool,
                     run_improve: bool) -> tuple[str, ...]:
    """The phase tags a book that comes out unchanged has passed."""
    tags: list[str] = []
    phase_set = set(phases)
    if "names" in phase_set:
        tags.append("names")
    if "repack" in phase_set:
        tags.append("repack")
    if "empty" in phase_set:
        tags.append("empty")
        if ai_empty:
            tags.append("empty:ai")
    if "ads" in phase_set and run_ads:
        tags.append("ads")
    if "chapters" in phase_set and run_chapters:
        tags.append("chapters")
    if run_improve:
        tags.append(chapterphases.IMPROVE)
    return tuple(tags)


def run_only(phases: Sequence[str], in_path: str, out_path: str, *,
             copy_others: bool = False, program: str, script_dir: str,
             counter_dir: str, again: redo.Redo = redo.NOTHING) -> int:
    """Run ``phases`` over every comic book under ``in_path`` in parallel,
    writing each changed book as a stored ``.cbz`` into the mirrored folder
    under ``out_path`` as soon as it finishes. Unchanged books are copied
    verbatim only under ``copy_others``, and otherwise recorded in the
    skipped-book log so a rerun skips them - but for one under ``again``
    (-R), which looks at every book."""
    # What -O writes is what it reads, so an output inside the input would be
    # read back as input by the next run.
    if safety.require_separate_output(in_path, out_path):
        return 1
    safety.init_abort_flag(os.path.join(counter_dir, "abortRequested"))
    safety.trap_run_abort()

    phase_set = frozenset(phases)
    ways = comicchapters.styles()
    ai_empty = "empty" in phase_set and bool(aicomicpage.resolve_models())
    run_ads = "ads" in phase_set
    if run_ads and not aiads.enabled(aicomicads.KIND):
        runlog.say("comicAdsLlm is off; nothing to do.\n")
        run_ads = False
    run_chapters = "chapters" in phase_set
    if run_chapters and not ways:
        runlog.say("comicChapterStyle is off; nothing to write.\n")
        run_chapters = False
    elif run_chapters and not aicomicchapters.enabled():
        runlog.say("comicChapterLlm is off; nothing to do.\n")
        run_chapters = False

    run_improve = chapterphases.IMPROVE in phase_set and bool(ways)
    if run_improve and not aititles.enabled():
        runlog.say("chapterTitlesLlm is off; no title to make better.\n")
        run_improve = False

    active_later = (
        ("repack" in phase_set)
        or ("empty" in phase_set)
        or run_ads
        or run_chapters
        or run_improve
    )
    if not active_later and "names" not in phase_set:
        return 0

    needs_im = (
        ai_empty
        or (run_ads and bool(aiads.models_for(aicomicads.KIND)))
        or run_chapters
    )
    if needs_im and tooldeps.require_tools(program,
                                           [imagemagick.CONVERT_SPEC]):
        return 1

    scope = _effective_scope(phases, ai_empty=ai_empty,
                             run_ads=run_ads, run_chapters=run_chapters,
                             run_improve=run_improve)
    skipped_log = donelog.DoneLog(
        commands.logs_file(script_dir, ONLY_SKIPPED_LOG), key=_book_key)

    books = _plan_books(in_path, out_path, "names" in phase_set, program,
                        script_dir, counter_dir,
                        skipped_log=None if copy_others else skipped_log,
                        scope=scope, again=again)
    if books is None:
        return 1
    if not books:
        again.finish()
        return 0

    again.announce(redo.CHAPTERS, [book.src for book in books])
    return _process_books(
        phase_set, books, out_path,
        copy_others=copy_others,
        counter_dir=counter_dir,
        run_ads=run_ads,
        run_chapters=run_chapters,
        run_improve=run_improve,
        ways=ways,
        skipped_log=skipped_log,
        scope=scope,
        again=again,
    )


class _Book:
    """One book of an -O run: where it comes from and where it goes."""

    def __init__(self, src: str, source_rel: str, rel: str, folder: bool,
                 renamed: bool) -> None:
        self.src = src
        # Its place under the input, as a verbatim copy keeps it.
        self.source_rel = source_rel
        # Its .cbz under the output, named as the names phase left it.
        self.rel = rel
        self.folder = folder
        self.renamed = renamed
        self.packed = not (not folder and src.lower().endswith(".cbz")
                           and comic_container(src) == "zip")


class _Stats:
    """Thread-safe totals for an -O run."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.written = 0
        self.copied = 0
        self.unchanged = 0
        self.failed = 0
        self.empty_dropped = 0
        self.small_kept = 0
        self.ads_dropped = 0
        self.chaptered = 0
        self.already_chaptered = 0
        self.retitled = 0
        self.too_short = 0

    def add(self, **counts: int) -> None:
        with self._lock:
            for name, amount in counts.items():
                setattr(self, name, getattr(self, name) + amount)


def _plan_books(
    in_path: str, out_path: str, names: bool, program: str, script_dir: str,
    counter_dir: str, *,
    skipped_log: donelog.DoneLog | None = None,
    scope: tuple[str, ...] = (),
    again: redo.Redo = redo.NOTHING,
) -> list[_Book] | None:
    """The books under ``in_path`` this run works on, named, with those
    already in ``out_path`` or previously unchanged in ``skipped_log`` said
    and left out. None when the run has to stop."""
    found = discover_comic_inputs([in_path], include_folders=True)
    if not found.has_any:
        safety.fail_no_relevant_input(
            in_path,
            "comic archives (%s), comic PDFs / DjVu documents (%s) or folders of page images"
            % (enums.extension_list(list(enums.COMIC_EXTENSIONS)),
               enums.extension_list(list(enums.COMIC_DOCUMENT_EXTENSIONS))))
        return None

    held = {comic_container(path) for path in found.all_archives} - {"", "zip"}
    tools: list[str] = []
    if "rar" in held:
        tools.append("unrar")
    if "7z" in held:
        tools.append("7z|7zz|7za")
    if tools and tooldeps.require_tools(program, tools):
        return None

    # A magazine left in would change the affixes the collective naming strips
    # from its siblings, so the PDFs are vetted before anything is named.
    pdfs = _vetted_pdfs(found.pdfs) if found.pdfs else []
    if found.pdfs and not pdfs and not found.all_archives and not found.folders:
        sys.stderr.write(
            '\nNothing to do: none of the %d PDF(s) in "%s" is a comic '
            "book.\n" % (len(found.pdfs), in_path))
        return None

    # A single book given on its own lands directly in the output folder.
    root = (in_path if found.container_dirs
            else os.path.dirname(os.path.abspath(in_path)))
    folders = set(found.folders)
    sources = sorted(list(found.all_archives) + pdfs + list(found.folders),
                     key=lambda path: os.path.relpath(path, root))
    plain = [_book_rel(path, root, path in folders) for path in sources]
    rels = plain
    if names:
        runlog.say("Naming\n======\n\n")
        rels = _cleaned_rels(plain, script_dir, counter_dir)
    rels = _suffixed(rels)

    books: list[_Book] = []
    skipped_before = 0
    for src, rel, plain_rel in zip(sources, rels, plain, strict=True):
        book = _Book(src, os.path.relpath(src, root).replace(os.sep, "/"),
                     rel, src in folders, rel != plain_rel)
        if (os.path.lexists(os.path.join(out_path, book.rel))
                or os.path.lexists(os.path.join(out_path, book.source_rel))):
            runlog.say("Skip (exists): %s\n" % book.rel)
            continue
        if again.wants(redo.CHAPTERS):
            if not again.again(redo.CHAPTERS, src):
                runlog.say("Skip (done before the run was stopped): %s\n"
                           % book.source_rel)
                continue
        elif skipped_log is not None and scope and skipped_log.has(src, scope):
            skipped_before += 1
            runlog.detail("Skip (unchanged before): %s" % book.source_rel)
            continue
        books.append(book)
    if skipped_before and skipped_log is not None:
        log('%d book(s) skipped, unchanged in an earlier run - recorded in '
            '"%s"' % (skipped_before, skipped_log.path))
    return books


def _process_books(
    phase_set: frozenset[str], books: list[_Book], out_path: str, *,
    copy_others: bool, counter_dir: str,
    run_ads: bool, run_chapters: bool, run_improve: bool, ways: tuple[str, ...],
    skipped_log: donelog.DoneLog, scope: tuple[str, ...],
    again: redo.Redo = redo.NOTHING,
) -> int:
    work_dir = _make_work_dir("convertComicsOnly")
    if work_dir is None:
        return 1
    read_dir, read_status = ramscratch.ram_scratch_dir("convertComicsOnlyRead")
    if read_status == 0 and read_dir:
        ramscratch.add_exit_cleanup([read_dir])
    else:
        read_dir = ""

    empty_meter = os.path.join(counter_dir, "emptyPageModel.meter")
    ads_meter = os.path.join(counter_dir, "adsModel.meter")
    chapter_meter = os.path.join(counter_dir, "chapterModel.meter")
    contents_meter = os.path.join(counter_dir, "contentsModel.meter")

    stats = _Stats()
    total = len(books)
    started = time.time()
    workers = max(1, min(total, cc.LANE_BOOKS))
    min_pages = aicomicchapters.min_pages() if run_chapters else 0

    reader = cc._Reader([book.src for book in books], read_dir)
    try:
        llmclient.at_once(
            list(enumerate(books)),
            lambda item: _process_one_book(
                item[0], total, item[1], reader,
                phase_set=phase_set,
                out_path=out_path,
                work_dir=work_dir,
                copy_others=copy_others,
                run_ads=run_ads,
                run_chapters=run_chapters,
                run_improve=run_improve,
                ways=ways,
                min_pages=min_pages,
                empty_meter=empty_meter,
                ads_meter=ads_meter,
                chapter_meter=chapter_meter,
                contents_meter=contents_meter,
                skipped_log=skipped_log,
                scope=scope,
                stats=stats,
                again=again,
            ),
            workers,
        )
    finally:
        reader.stop()

    safety.exit_if_aborted()
    runtime = time.time() - started
    _report_summary(stats, total, runtime,
                    empty_meter=empty_meter, ads_meter=ads_meter,
                    chapter_meter=chapter_meter, contents_meter=contents_meter)
    again.finish()
    return 1 if stats.failed else 0


def _process_one_book(
    index: int, total: int, book: _Book, reader: cc._Reader, *,
    phase_set: frozenset[str], out_path: str, work_dir: str,
    copy_others: bool, run_ads: bool, run_chapters: bool, run_improve: bool,
    ways: tuple[str, ...], min_pages: int,
    empty_meter: str, ads_meter: str,
    chapter_meter: str, contents_meter: str,
    skipped_log: donelog.DoneLog, scope: tuple[str, ...],
    stats: _Stats, again: redo.Redo = redo.NOTHING,
) -> None:
    staged, size = reader.take(index)
    try:
        if safety.abort_requested():
            return
        _treat_one_book(
            index + 1, total, book, staged,
            phase_set=phase_set,
            out_path=out_path,
            work_dir=work_dir,
            copy_others=copy_others,
            run_ads=run_ads,
            run_chapters=run_chapters,
            run_improve=run_improve,
            ways=ways,
            min_pages=min_pages,
            empty_meter=empty_meter,
            ads_meter=ads_meter,
            chapter_meter=chapter_meter,
            contents_meter=contents_meter,
            skipped_log=skipped_log,
            scope=scope,
            stats=stats,
            again=again,
        )
    finally:
        if staged != book.src:
            shutil.rmtree(os.path.dirname(staged), ignore_errors=True)
        reader.release(size)


def _treat_one_book(
    number: int, total: int, book: _Book, staged: str, *,
    phase_set: frozenset[str], out_path: str, work_dir: str,
    copy_others: bool, run_ads: bool, run_chapters: bool, run_improve: bool,
    ways: tuple[str, ...], min_pages: int,
    empty_meter: str, ads_meter: str,
    chapter_meter: str, contents_meter: str,
    skipped_log: donelog.DoneLog, scope: tuple[str, ...],
    stats: _Stats, again: redo.Redo = redo.NOTHING,
) -> None:
    file_name = os.path.basename(book.src)
    do_repack = "repack" in phase_set
    do_empty = "empty" in phase_set

    # Fast paths that need no unpacking at all:
    # 1. names-only on an unchanged book, or on a renamed .cbz.
    if not (do_repack or do_empty or run_ads or run_chapters or run_improve):
        if book.renamed:
            target = os.path.join(out_path, book.rel)
            if not book.packed:
                os.makedirs(os.path.dirname(target), exist_ok=True)
                if _copy_book(staged, target):
                    runlog.say("%sWritten: %s\n"
                               % (runlog.counted_prefix(number, total),
                                  book.rel))
                    stats.add(written=1)
                else:
                    stats.add(failed=1)
                return
            if _pack_archive_to_cbz(staged, target, work_dir, ways,
                                    source_name=file_name):
                runlog.say("%sWritten: %s\n"
                           % (runlog.counted_prefix(number, total), book.rel))
                stats.add(written=1)
            else:
                stats.add(failed=1)
            return
        _handle_unchanged(book, out_path, copy_others, skipped_log, scope,
                          stats)
        return

    # 2. chapters-only on a .cbz that is already too short to chapter.
    if (run_chapters
            and not (do_repack or do_empty or run_ads or run_improve)
            and not book.packed and not book.renamed):
        page_estimate = _zip_image_count(staged)
        if page_estimate is not None and page_estimate <= min_pages:
            stats.add(too_short=1)
            runlog.detail("%s: %d page(s) (<= %d), skipped"
                          % (file_name, page_estimate, min_pages))
            _handle_unchanged(book, out_path, copy_others, skipped_log, scope,
                              stats)
            return

    runlog.say("%sProcessing: %s\n"
               % (runlog.counted_prefix(number, total), book.src))

    with errorlog.working_on(book.src, item=file_name):
        snapshot = (_archive_snapshot(staged)
                    if (do_repack and not book.packed) else None)
        comment = (read_zip_comment(staged) if not book.packed
                   else file_name.encode("utf-8", errors="surrogateescape"))

        book_dir = tempfile.mkdtemp(prefix="book.", dir=work_dir)
        source_path = book_dir + comicchapters.SOURCE_SUFFIX
        try:
            unpacked = extract(staged, book_dir, 0, source=book.src,
                               threads=cc.PREPARE_THREADS,
                               record=source_path)
            if not os.path.isdir(book_dir) or not cc._files_matching(
                    book_dir, enums.IMAGE_EXTENSIONS):
                comicchapters.take_source(source_path)
                if unpacked is not None and not unpacked.ok:
                    toolcapture.report_failure(
                        unpacked, warning="could not unpack %s" % file_name)
                sys.stderr.write("    Skip (no pages): %s\n" % file_name)
                stats.add(failed=1)
                return

            source = comicchapters.take_source(source_path)
            active_phases: list[str] = []
            if do_empty:
                active_phases.append("empty")
            if run_ads:
                active_phases.append("ads")
            if run_chapters:
                active_phases.append("chapters")
            if run_improve:
                active_phases.append(chapterphases.IMPROVE)
            if do_repack:
                active_phases.append("repack")
            phase_result = cc.apply_book_phases(
                book_dir, file_name, active_phases,
                source=source,
                source_path=book.src,
                out_name=os.path.basename(book.rel),
                empty_meter=empty_meter,
                ads_meter=ads_meter,
                chapter_meter=chapter_meter,
                contents_meter=contents_meter,
                empty_turn=lambda: llmclient.time_limit(
                    llmroster.item_seconds()),
                ads_turn=lambda pages: llmclient.time_limit(
                    cc._ads_time_limit(pages)),
                chapter_turn=None,
                extensions=enums.IMAGE_EXTENSIONS,
                finalize=book.renamed and book.packed,
                again=again,
            )
            # A book that comes out unchanged leaves nothing in the output that
            # says it was looked at.
            if not phase_result.all_empty and not safety.abort_requested():
                again.done(redo.CHAPTERS, book.src)
            if phase_result.small_kept:
                stats.add(small_kept=phase_result.small_kept)
            if phase_result.all_empty:
                runlog.error(
                    "%s: every page looked empty; archive left untouched"
                    % file_name, files=[book.src])
                stats.add(failed=1)
                return

            empty_dropped = phase_result.empty_dropped
            ads_dropped = phase_result.ads_dropped
            chapter_outcome = phase_result.chapter_outcome
            chapter_count = phase_result.chapter_count
            if empty_dropped:
                stats.add(empty_dropped=empty_dropped)
                runlog.say("    Dropped %d empty page(s): %s\n"
                           % (empty_dropped, file_name))
            if ads_dropped:
                stats.add(ads_dropped=ads_dropped)
                runlog.say("    Dropped %d ad page(s): %s\n"
                           % (ads_dropped, file_name))
            if chapter_outcome == "written":
                stats.add(chaptered=1)
                runlog.say("    Wrote %d chapter(s): %s\n"
                           % (chapter_count, file_name))
            elif chapter_outcome == "improved":
                stats.add(retitled=1)
                runlog.say("    Titles of %d chapter(s) made better: %s\n"
                           % (chapter_count, file_name))
            elif chapter_outcome == "kept" and run_chapters:
                stats.add(already_chaptered=1)
                runlog.detail("    %s: already has %d chapter(s)"
                              % (file_name, chapter_count))
            elif chapter_outcome == "short" and run_chapters:
                stats.add(too_short=1)

            repack_changed = False
            if do_repack:
                if (book.packed or snapshot is None or not snapshot[0]
                        or snapshot[1] != _dir_snapshot(book_dir)):
                    repack_changed = True
                else:
                    runlog.detail("    %s: already clean" % file_name)

            changed = (
                book.renamed
                or repack_changed
                or empty_dropped > 0
                or ads_dropped > 0
                or chapter_outcome in ("written", "improved")
            )
            if not changed:
                _handle_unchanged(book, out_path, copy_others, skipped_log,
                                  scope, stats)
                return

            target = os.path.join(out_path, book.rel)
            if os.path.lexists(target):
                runlog.say("Skip (exists): %s\n" % book.rel)
                return
            os.makedirs(os.path.dirname(target), exist_ok=True)
            # If only renamed and already a zip .cbz with no content edits,
            # copy directly without re-packing.
            if (book.renamed and not book.packed and not repack_changed
                    and empty_dropped == 0 and ads_dropped == 0
                    and chapter_outcome not in ("written", "improved")):
                ok = _copy_book(staged, target)
            else:
                ok = repack_cbz_in_place(book_dir, target, work_dir, comment)
            if ok:
                runlog.say("Written: %s\n" % book.rel)
                stats.add(written=1)
            else:
                stats.add(failed=1)
        finally:
            comicchapters.take_source(source_path)
            shutil.rmtree(book_dir, ignore_errors=True)


def _handle_unchanged(
    book: _Book, out_path: str, copy_others: bool,
    skipped_log: donelog.DoneLog, scope: tuple[str, ...],
    stats: _Stats,
) -> None:
    if not copy_others:
        if scope:
            skipped_log.add(book.src, scope)
        runlog.say("Unchanged, not written: %s\n" % book.source_rel)
        stats.add(unchanged=1)
        return
    target = os.path.join(out_path, book.source_rel)
    if os.path.lexists(target):
        runlog.say("Skip (exists): %s\n" % book.source_rel)
        return
    os.makedirs(os.path.dirname(target), exist_ok=True)
    if book.folder:
        if not _copy_book_folder(book.src, target):
            stats.add(failed=1)
            return
    elif not _copy_book(book.src, target):
        stats.add(failed=1)
        return
    runlog.say("Copied unchanged: %s\n" % book.source_rel)
    stats.add(copied=1)


def _report_summary(
    stats: _Stats, total: int, runtime: float, *,
    empty_meter: str, ads_meter: str,
    chapter_meter: str, contents_meter: str,
) -> None:
    runlog.say("\n%d changed book(s) written" % stats.written)
    if stats.copied:
        runlog.say(", %d unchanged copied" % stats.copied)
    if stats.unchanged:
        runlog.say(", %d unchanged left out (-c copies them)" % stats.unchanged)
    runlog.say(" in %.2f seconds\n" % runtime)
    if stats.empty_dropped:
        runlog.say("%d empty page(s) dropped\n" % stats.empty_dropped)
    if stats.small_kept:
        runlog.say("%d small page(s) kept\n" % stats.small_kept)
    if stats.ads_dropped:
        runlog.say("%d ad page(s) dropped\n" % stats.ads_dropped)
    if stats.chaptered:
        runlog.say("%d book(s) chaptered\n" % stats.chaptered)
    if stats.retitled:
        runlog.say("%d book(s) with better chapter titles\n" % stats.retitled)
    if stats.already_chaptered:
        runlog.say("%d already had chapters\n" % stats.already_chaptered)
    if stats.too_short:
        runlog.say("%d too short for chapters, skipped\n" % stats.too_short)
    cc.report_empty_page_model(empty_meter)
    cc.report_ads_model(ads_meter)
    cc.report_chapter_model(chapter_meter, contents_meter)
    if stats.failed:
        sys.stderr.write("%d book(s) failed\n" % stats.failed)


def _book_rel(path: str, root: str, folder: bool) -> str:
    """Where the book at ``path`` lands under the output: its place under
    ``root`` with a ``.cbz`` ending (a page folder keeps its whole name)."""
    rel = os.path.relpath(path, root).replace(os.sep, "/")
    return (rel if folder else os.path.splitext(rel)[0]) + ".cbz"


def _suffixed(rels: Sequence[str]) -> list[str]:
    """``rels`` with a second book wanting a name already taken in this run
    given " (N)", as the naming pass does."""
    seen: dict[str, int] = {}
    named: list[str] = []
    for rel in rels:
        key = os.path.normcase(rel)
        seen[key] = seen.get(key, 0) + 1
        named.append(rel if seen[key] == 1
                     else "%s (%d).cbz" % (rel[:-len(".cbz")], seen[key]))
    return named


def _cleaned_rels(rels: Sequence[str], script_dir: str,
                  counter_dir: str) -> list[str]:
    """The output names of ``rels`` once ``clean-folder-structure`` has seen
    them all together, in the same order."""
    records = cc.name_books(os.path.join(counter_dir, "onlyNames"),
                            script_dir, list(rels))
    waiting: dict[str, list[int]] = {}
    for index, rel in enumerate(rels):
        waiting.setdefault(rel, []).append(index)
    named = list(rels)
    for record in records:
        source, _, cleaned = record.partition(cc.UNIT)
        if waiting.get(source):
            named[waiting[source].pop(0)] = cleaned
    return named


def _vetted_pdfs(pdfs: Sequence[str]) -> list[str]:
    """The PDFs among ``pdfs`` shaped like scanned comics; the rest said."""
    comics: list[str] = []
    for pdf_path in pdfs:
        comic, pages, good, _dpi = comicpdf.comic_pdf_verdict(pdf_path)
        if comic:
            comics.append(pdf_path)
            continue
        reason = ("its pages could not be read" if pages <= 0
                  else "%d of %d page(s) hold one full-page image"
                  % (good, pages))
        runlog.say("    Skip (not a comic PDF): %s (%s)\n"
                   % (os.path.basename(pdf_path), reason))
    return comics


def _copy_book(src: str, target: str) -> bool:
    """``src`` copied to ``target`` whole or not at all."""
    failure = safety.copy_in_place(src, target)
    if failure:
        runlog.error("could not copy %s: %s" % (os.path.basename(src), failure),
                     files=[src, target])
    return not failure


def _copy_book_folder(src: str, target: str) -> bool:
    """:func:`_copy_book` for a book that is a folder of pages."""
    sibling = tempfile.mkdtemp(prefix=".copy.", dir=os.path.dirname(target) or ".")
    copied = os.path.join(sibling, os.path.basename(target))
    try:
        shutil.copytree(src, copied)
        os.rename(copied, target)
        return True
    except (OSError, shutil.Error) as error:
        runlog.error("could not copy %s: %s" % (os.path.basename(src), error),
                     files=[src, target])
        return False
    finally:
        shutil.rmtree(sibling, ignore_errors=True)


def _pack_archive_to_cbz(src: str, target: str, work_dir: str,
                         ways: tuple[str, ...],
                         source_name: str = "") -> bool:
    file_name = source_name or os.path.basename(src)
    runlog.say("Packing: %s -> %s\n" % (src, os.path.basename(target)))
    book_dir = tempfile.mkdtemp(prefix="pack.", dir=work_dir)
    source_path = book_dir + comicchapters.SOURCE_SUFFIX
    try:
        with errorlog.working_on(src, item=file_name):
            unpacked = extract(src, book_dir, 0, source=src,
                               threads=cc.PREPARE_THREADS,
                               record=source_path)
            if not os.path.isdir(book_dir) or not cc._files_matching(
                    book_dir, enums.IMAGE_EXTENSIONS):
                comicchapters.take_source(source_path)
                if unpacked is not None and not unpacked.ok:
                    toolcapture.report_failure(
                        unpacked, warning="could not unpack %s" % file_name)
                sys.stderr.write("    Skip (no pages): %s\n" % file_name)
                return False
            source = comicchapters.take_source(source_path)
            kept = cc._input_chapters(book_dir, source)
            cc._number_pages(book_dir)
            if kept and ways:
                comicchapters.write_comic_chapters(
                    book_dir, kept, ways, source.get("fields") or ())
            comment = file_name.encode("utf-8", errors="surrogateescape")
            os.makedirs(os.path.dirname(target), exist_ok=True)
            return repack_cbz_in_place(book_dir, target, work_dir, comment)
    finally:
        comicchapters.take_source(source_path)
        shutil.rmtree(book_dir, ignore_errors=True)


def read_zip_comment(cbz_path: str) -> bytes:
    """The zip central-directory comment of ``cbz_path``, or empty bytes."""
    try:
        with zipfile.ZipFile(cbz_path) as book:
            return book.comment or b""
    except (OSError, zipfile.BadZipFile):
        return b""


def _zip_image_count(cbz_path: str) -> int | None:
    """Number of image page members in ``cbz_path`` without unpacking, or
    ``None`` when the archive cannot be opened as a zip."""
    wanted = tuple("." + ext for ext in enums.IMAGE_EXTENSIONS)
    try:
        with zipfile.ZipFile(cbz_path) as book:
            count = 0
            for member in book.infolist():
                if member.is_dir():
                    continue
                parts = member.filename.replace("\\", "/").split("/")
                if "__MACOSX" in parts or parts[-1].startswith("._"):
                    continue
                if parts[-1].lower().endswith(wanted):
                    count += 1
            return count
    except (OSError, zipfile.BadZipFile):
        return None


def _archive_snapshot(cbz_path: str) -> tuple[bool, set[tuple[str, int, int]]] | None:
    """``(all_stored, {(rel_path, size, crc)})`` for ``cbz_path``, or ``None``
    if it cannot be read."""
    try:
        with zipfile.ZipFile(cbz_path) as book:
            all_stored = True
            entries: set[tuple[str, int, int]] = set()
            for member in book.infolist():
                if member.is_dir():
                    continue
                if member.compress_type != zipfile.ZIP_STORED:
                    all_stored = False
                rel = member.filename.replace("\\", "/").lstrip("./")
                entries.add((rel, member.file_size, member.CRC & 0xFFFFFFFF))
            return all_stored, entries
    except (OSError, zipfile.BadZipFile):
        return None


def _dir_snapshot(book_dir: str) -> set[tuple[str, int, int]]:
    """``{(rel_path, size, crc)}`` for every file under ``book_dir``."""
    entries: set[tuple[str, int, int]] = set()
    for parent, _dirs, names in os.walk(book_dir):
        for name in names:
            path = os.path.join(parent, name)
            rel = os.path.relpath(path, book_dir).replace(os.sep, "/")
            with open(path, "rb") as handle:
                data = handle.read()
            entries.add((rel, len(data), zlib.crc32(data) & 0xFFFFFFFF))
    return entries


def repack_cbz_in_place(book_dir: str, cbz_path: str, stage_root: str,
                        comment: bytes = b"") -> bool:
    """Pack ``book_dir`` as a stored ``.cbz`` in ``stage_root`` and atomically
    replace ``cbz_path``, preserving ``comment``."""
    files = sorted(
        os.path.relpath(os.path.join(parent, name), book_dir).replace(
            os.sep, "/")
        for parent, _dirs, names in os.walk(book_dir)
        for name in names
    )
    if not files:
        return False
    stage_dir = tempfile.mkdtemp(prefix=".repack.", dir=stage_root)
    staged = os.path.join(stage_dir, os.path.basename(cbz_path))
    try:
        with zipfile.ZipFile(staged, "w",
                             compression=zipfile.ZIP_STORED) as packed:
            for rel in files:
                packed.write(os.path.join(book_dir, rel), arcname=rel)
            if comment:
                packed.comment = comment
        failure = safety.put_in_place(staged, cbz_path)
    except OSError as error:
        failure = str(error)
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)
    if failure:
        runlog.error("could not repack %s: %s"
                     % (os.path.basename(cbz_path), failure),
                     files=[cbz_path])
    return not failure


def _make_work_dir(prefix: str) -> str | None:
    work_dir, status = ramscratch.ram_scratch_dir(prefix)
    if status != 0 or not work_dir:
        safety.no_scratch()
        return None
    ramscratch.add_exit_cleanup([work_dir])
    return work_dir

