"""Standalone lossless ``-O`` phases for ``convert-comics``.

Accepts any comic input that ``convert-comics`` understands — single files
(``.cbz`` including already-AVIF books, ``.cbr``, ``.cb7``, comic ``.pdf``),
loose folders of page images, or folder trees holding any mix of them. Input
discovery is shared with full ``convert-comics`` via
``convert_comics_archive.discover_comic_inputs``.

Any non-``.cbz`` input (``.cbr``, ``.cb7``, a wrong-extension ``.cbz``, a
vetted comic ``.pdf``, or a loose page folder) is first packed into a stored
``.cbz`` beside it without re-encoding any page image. Then only the phases
requested by ``-O`` run over the resulting ``.cbz`` books:

* ``names`` - cleans book and folder names collectively with
  ``clean-folder-structure``;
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

Every archive write builds the ``.cbz`` in RAM scratch, preserves or records
the zip comment (provenance), and swaps it into place atomically on the
destination filesystem.
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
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
    aicomicads,
    aicomicchapters,
    aicomicpage,
    clioptions,
    comicchapters,
    comicpdf,
    enums,
    errorlog,
    imagemagick,
    keepparts,
    llmclient,
    llmroster,
    ramscratch,
    runlog,
    safety,
    toolcapture,
    tooldeps,
)
from medialib.lib.runlog import log

ONLY_PHASES = ("names", "repack", "empty", "ads", "chapters")
ONLY_NEEDS_AI = ("ads", "chapters")
_FULL_ONLY_FLAGS = ("k", "Q", "u", "g", "s", "m", "f")

_PHASE_TASKS = {
    "empty": (llmroster.COMIC_PAGE_CHECK,),
    "ads": (llmroster.COMIC_ADS,),
    "chapters": (llmroster.COMIC_CHAPTERS, llmroster.COMIC_CONTENTS),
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


def validate_only(declaration, result) -> tuple[list[str], list[str]] | None:
    """Validate ``-O`` phases, incompatible flags and ``<comicPath>...``.

    Returns ``(phases, comic_paths)`` or ``None`` after printing the refusal.
    """
    raw = result.values["onlyPhases"]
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
    if clioptions.args_out_of_range(len(result.positionals), 1, None):
        sys.stdout.write(clioptions.no_args_text(declaration))
        return None
    comic_paths = [path.rstrip("/\\") or path for path in result.positionals]
    for path in comic_paths:
        if not os.path.exists(path):
            sys.stderr.write(
                '\nError: path not found: "%s"\nNothing was changed.\n'
                % path)
            return None
    return phases, comic_paths


def run_only(phases: Sequence[str], comic_paths: Sequence[str], *,
             program: str, script_dir: str, counter_dir: str) -> int:
    """Ensure every comic input under ``comic_paths`` is a stored ``.cbz``
    (without re-encoding) and run ``phases`` in order, stopping at the first
    that fails."""
    safety.init_abort_flag(os.path.join(counter_dir, "abortRequested"))
    safety.trap_run_abort()

    prepared = _ensure_cbz_books(comic_paths, program, counter_dir)
    if prepared is None:
        return 1
    books, container_dirs, standalone_books = prepared
    if not books:
        return 1

    for number, phase in enumerate(phases, 1):
        if len(phases) > 1:
            log("-O phase %d/%d: %s" % (number, len(phases), phase))
        if phase == "names":
            status, books, standalone_books = _run_names(
                container_dirs, standalone_books, script_dir)
        elif phase == "repack":
            status = _run_repack(books, counter_dir)
        elif phase == "empty":
            status = _run_empty(books, program, counter_dir)
        elif phase == "ads":
            status = _run_ads(books, program, counter_dir)
        elif phase == "chapters":
            status = _run_chapters(books, program, counter_dir)
        else:
            status = 1
        safety.exit_if_aborted()
        if status:
            return status
    return 0


def _dedupe_paths(paths: Sequence[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for path in paths:
        key = os.path.normcase(os.path.abspath(path))
        if key not in seen:
            seen.add(key)
            result.append(path)
    return result


def _is_under_any(path: str, roots: Sequence[str]) -> bool:
    abs_path = os.path.normcase(os.path.abspath(path))
    for root in roots:
        abs_root = os.path.normcase(os.path.abspath(root))
        try:
            if os.path.commonpath([abs_path, abs_root]) == abs_root:
                return True
        except ValueError:
            continue
    return False


def _ensure_cbz_books(
    comic_paths: Sequence[str], program: str, counter_dir: str,
) -> tuple[list[str], list[str], list[str]] | None:
    """Discover all comic inputs via the shared parser and pack any non-``.cbz``
    inputs into stored ``.cbz`` archives without re-encoding."""
    found = discover_comic_inputs(comic_paths, include_folders=True)
    if not found.has_any:
        safety.fail_no_relevant_input(
            comic_paths[0],
            "comic archives (%s), comic PDFs (%s) or folders of page images"
            % (enums.extension_list(list(enums.COMIC_EXTENSIONS)),
               enums.extension_list(list(enums.COMIC_PDF_EXTENSIONS))))
        return None

    cbz_books: list[str] = []
    other_archives: list[str] = []
    for path in found.all_archives:
        if path.lower().endswith(".cbz") and comic_container(path) == "zip":
            cbz_books.append(path)
        else:
            other_archives.append(path)

    held = {comic_container(path) for path in other_archives} - {""}
    tools: list[str] = []
    if "rar" in held:
        tools.append("unrar")
    if "7z" in held:
        tools.append("7z|7zz|7za")
    if tools and tooldeps.require_tools(program, tools):
        return None

    books: list[str] = list(cbz_books)
    if other_archives or found.pdfs or found.folders:
        work_dir = _make_work_dir("convertComicsPack")
        if work_dir is None:
            return None

        runlog.say("Packing to .cbz\n===============\n\n")
        packed_count = skipped_existing = non_comic_pdfs = failed = 0
        ways = comicchapters.styles()

        for src in other_archives:
            if safety.abort_requested():
                break
            target = _target_cbz_for_file(src)
            if (os.path.normcase(os.path.abspath(target))
                    != os.path.normcase(os.path.abspath(src))
                    and os.path.isfile(target)):
                skipped_existing += 1
                books.append(target)
                runlog.detail("    %s: using existing %s"
                              % (os.path.basename(src),
                                 os.path.basename(target)))
                continue
            if _pack_archive_to_cbz(src, target, work_dir, ways):
                packed_count += 1
                books.append(target)
            else:
                failed += 1

        for pdf_path in found.pdfs:
            if safety.abort_requested():
                break
            target = _target_cbz_for_file(pdf_path)
            if os.path.isfile(target):
                skipped_existing += 1
                books.append(target)
                runlog.detail("    %s: using existing %s"
                              % (os.path.basename(pdf_path),
                                 os.path.basename(target)))
                continue
            comic, pages, good, _dpi = comicpdf.comic_pdf_verdict(pdf_path)
            if not comic:
                non_comic_pdfs += 1
                reason = (
                    "its pages could not be read" if pages <= 0
                    else "%d of %d page(s) hold one full-page image"
                    % (good, pages)
                )
                runlog.say("    Skip (not a comic PDF): %s (%s)\n"
                           % (os.path.basename(pdf_path), reason))
                continue
            if _pack_archive_to_cbz(pdf_path, target, work_dir, ways):
                packed_count += 1
                books.append(target)
            else:
                failed += 1

        for folder_path in found.folders:
            if safety.abort_requested():
                break
            target = folder_path.rstrip("/\\") + ".cbz"
            if os.path.isfile(target):
                skipped_existing += 1
                books.append(target)
                runlog.detail("    %s: using existing %s"
                              % (os.path.basename(folder_path),
                                 os.path.basename(target)))
                continue
            if _pack_archive_to_cbz(folder_path, target, work_dir, ways):
                packed_count += 1
                books.append(target)
            else:
                failed += 1

        runlog.say("Packed %d book(s) to .cbz" % packed_count)
        if skipped_existing:
            runlog.say(" (%d already had .cbz)" % skipped_existing)
        runlog.say("\n\n")
        if failed:
            sys.stderr.write("%d book(s) failed to pack\n" % failed)
            return None
        if not books and non_comic_pdfs:
            sys.stderr.write(
                '\nNothing to do: none of the %d PDF(s) in "%s" is a comic '
                "book.\n" % (non_comic_pdfs, comic_paths[0]))
            return None

    books = _dedupe_paths(books)
    container_dirs = _dedupe_paths(found.container_dirs)
    standalone_books = [
        path for path in books if not _is_under_any(path, container_dirs)
    ]
    return books, container_dirs, standalone_books


def _target_cbz_for_file(path: str) -> str:
    stem, _ext = os.path.splitext(path)
    return stem + ".cbz"


def _pack_archive_to_cbz(src: str, target: str, work_dir: str,
                         ways: tuple[str, ...]) -> bool:
    file_name = os.path.basename(src)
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
                comicchapters.write_comic_chapters(book_dir, kept, ways)
            comment = file_name.encode("utf-8", errors="surrogateescape")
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
    parent = os.path.dirname(os.path.abspath(cbz_path)) or "."
    sibling = ""
    try:
        with zipfile.ZipFile(staged, "w",
                             compression=zipfile.ZIP_STORED) as packed:
            for rel in files:
                packed.write(os.path.join(book_dir, rel), arcname=rel)
            if comment:
                packed.comment = comment
        fd, sibling = tempfile.mkstemp(prefix=".repack.", suffix=".cbz",
                                       dir=parent)
        os.close(fd)
        shutil.copyfile(staged, sibling)
        os.replace(sibling, cbz_path)
        sibling = ""
        return True
    except OSError as error:
        runlog.error("could not repack %s: %s"
                     % (os.path.basename(cbz_path), error),
                     files=[cbz_path])
        return False
    finally:
        if sibling:
            safety.remove_quietly(sibling)
        shutil.rmtree(stage_dir, ignore_errors=True)


def _make_work_dir(prefix: str) -> str | None:
    work_dir, status = ramscratch.ram_scratch_dir(prefix)
    if status != 0 or not work_dir:
        sys.stderr.write("\nError: no scratch directory could be made for "
                         "this run.\nNothing was changed.\n")
        return None
    ramscratch.add_exit_cleanup([work_dir])
    return work_dir


def _clean_single_book_name(cbz_path: str, script_dir: str) -> tuple[bool, str]:
    """Clean a single standalone ``.cbz`` filename via ``clean-folder-structure``
    using an isolated marker directory so sibling files are never touched."""
    parent = os.path.dirname(os.path.abspath(cbz_path)) or "."
    old_name = os.path.basename(cbz_path)
    marker_dir = tempfile.mkdtemp(prefix=".comicName.")
    try:
        marker = os.path.join(marker_dir, old_name)
        with open(marker, "wb"):
            pass
        argv, env = commands.command_line(
            "clean-folder-structure", [marker_dir], script_dir=script_dir)
        done = toolcapture.run(
            argv, marker_dir, tool="clean-folder-structure", env=env,
            warning="could not clean name of %s" % old_name)
        if not done.ok:
            return False, cbz_path
        remaining = [name for name in os.listdir(marker_dir)
                     if os.path.isfile(os.path.join(marker_dir, name))]
        if len(remaining) != 1 or remaining[0] == old_name:
            return True, cbz_path
        new_path = os.path.join(parent, remaining[0])
        skips = safety.SkipLog()
        if safety.safe_rename(cbz_path, new_path, skips):
            return True, new_path
        return True, cbz_path
    finally:
        shutil.rmtree(marker_dir, ignore_errors=True)


def _run_names(
    container_dirs: Sequence[str], standalone_books: Sequence[str],
    script_dir: str,
) -> tuple[int, list[str], list[str]]:
    runlog.say("Names\n=====\n\n")
    failed = 0
    for comic_dir in container_dirs:
        if safety.abort_requested():
            break
        argv, env = commands.command_line(
            "clean-folder-structure", [comic_dir], script_dir=script_dir)
        done = toolcapture.run(
            argv, comic_dir, tool="clean-folder-structure", env=env,
            warning="could not clean names in %s" % comic_dir)
        if not done.ok:
            failed += 1

    updated_standalone: list[str] = []
    for cbz_path in standalone_books:
        if safety.abort_requested():
            updated_standalone.append(cbz_path)
            continue
        ok, new_path = _clean_single_book_name(cbz_path, script_dir)
        updated_standalone.append(new_path)
        if not ok:
            failed += 1

    refreshed: list[str] = []
    if container_dirs:
        found = discover_comic_inputs(container_dirs)
        refreshed.extend(
            path for path in found.archives
            if path.lower().endswith(".cbz") and comic_container(path) == "zip"
        )
    refreshed.extend(updated_standalone)
    refreshed = _dedupe_paths(refreshed)

    cleaned = (len(container_dirs) + len(standalone_books)) - failed
    runlog.say("Cleaned names in %d target(s)\n" % cleaned)
    return (1 if failed else 0), refreshed, updated_standalone


def _run_repack(books: Sequence[str], counter_dir: str) -> int:
    work_dir = _make_work_dir("convertComicsRepack")
    if work_dir is None:
        return 1

    runlog.say("Repack\n======\n\n")
    started = time.time()
    repacked = clean = failed = 0
    ways = comicchapters.styles()
    total = len(books)

    for index, cbz_path in enumerate(books, 1):
        if safety.abort_requested():
            break
        file_name = os.path.basename(cbz_path)
        runlog.say("%sRepacking: %s\n"
                   % (runlog.counted_prefix(index, total), cbz_path))
        with errorlog.working_on(cbz_path, item=file_name):
            snapshot = _archive_snapshot(cbz_path)
            comment = read_zip_comment(cbz_path)
            book_dir = tempfile.mkdtemp(prefix="book.", dir=work_dir)
            source_path = book_dir + comicchapters.SOURCE_SUFFIX
            try:
                unpacked = extract(cbz_path, book_dir, 0, source=cbz_path,
                                   threads=cc.PREPARE_THREADS,
                                   record=source_path)
                if not os.path.isdir(book_dir) or not cc._files_matching(
                        book_dir, enums.IMAGE_EXTENSIONS):
                    comicchapters.take_source(source_path)
                    if unpacked is not None and not unpacked.ok:
                        toolcapture.report_failure(
                            unpacked,
                            warning="could not unpack %s" % file_name)
                    sys.stderr.write("    Skip (no pages): %s\n" % file_name)
                    failed += 1
                    continue
                source = comicchapters.take_source(source_path)
                kept = cc._input_chapters(book_dir, source)
                cc._number_pages(book_dir)
                if kept and ways:
                    comicchapters.write_comic_chapters(book_dir, kept, ways)
                if (snapshot is not None and snapshot[0]
                        and snapshot[1] == _dir_snapshot(book_dir)):
                    clean += 1
                    runlog.detail("    %s: already clean" % file_name)
                    continue
                if repack_cbz_in_place(book_dir, cbz_path, work_dir, comment):
                    repacked += 1
                else:
                    failed += 1
            finally:
                comicchapters.take_source(source_path)
                shutil.rmtree(book_dir, ignore_errors=True)

    runtime = time.time() - started
    runlog.say("\nRepacked %d of %d book(s) in %.2f seconds (%d already clean)\n"
               % (repacked, total, runtime, clean))
    if failed:
        sys.stderr.write("%d book(s) failed\n" % failed)
    return 1 if failed else 0


def _run_empty(books: Sequence[str], program: str,
               counter_dir: str) -> int:
    if aicomicpage.resolve_models():
        if tooldeps.require_tools(program, [imagemagick.CONVERT_SPEC]):
            return 1
    work_dir = _make_work_dir("convertComicsEmpty")
    if work_dir is None:
        return 1

    model_meter = os.path.join(counter_dir, "emptyPageModel.meter")
    runlog.say("Empty pages\n===========\n\n")
    started = time.time()
    updated = dropped_total = kept_total = failed = 0
    ways = comicchapters.styles()
    total = len(books)

    for index, cbz_path in enumerate(books, 1):
        if safety.abort_requested():
            break
        file_name = os.path.basename(cbz_path)
        runlog.say("%sChecking: %s\n"
                   % (runlog.counted_prefix(index, total), cbz_path))
        with errorlog.working_on(cbz_path, item=file_name):
            comment = read_zip_comment(cbz_path)
            book_dir = tempfile.mkdtemp(prefix="book.", dir=work_dir)
            source_path = book_dir + comicchapters.SOURCE_SUFFIX
            try:
                unpacked = extract(cbz_path, book_dir, 0, source=cbz_path,
                                   threads=cc.PREPARE_THREADS,
                                   record=source_path)
                if not os.path.isdir(book_dir) or not cc._files_matching(
                        book_dir, enums.IMAGE_EXTENSIONS):
                    comicchapters.take_source(source_path)
                    if unpacked is not None and not unpacked.ok:
                        toolcapture.report_failure(
                            unpacked,
                            warning="could not unpack %s" % file_name)
                    sys.stderr.write("    Skip (no pages): %s\n" % file_name)
                    failed += 1
                    continue
                dropped, kept_small = cc.drop_empty_pages(
                    book_dir, file_name, meter_file=model_meter,
                    turn=lambda: llmclient.time_limit(
                        llmroster.item_seconds()),
                    extensions=enums.IMAGE_EXTENSIONS)
                kept_total += kept_small
                if not dropped:
                    continue
                if not cc._files_matching(book_dir, enums.IMAGE_EXTENSIONS):
                    runlog.error(
                        "%s: every page looked empty; archive left untouched"
                        % file_name, files=[cbz_path])
                    failed += 1
                    continue
                source = comicchapters.take_source(source_path)
                kept_chapters = cc._input_chapters(book_dir, source)
                cc._number_pages(book_dir)
                if kept_chapters and ways:
                    comicchapters.write_comic_chapters(book_dir, kept_chapters,
                                                       ways)
                if repack_cbz_in_place(book_dir, cbz_path, work_dir, comment):
                    updated += 1
                    dropped_total += dropped
                    runlog.say("    Dropped %d empty page(s): %s\n"
                               % (dropped, file_name))
                else:
                    failed += 1
            finally:
                comicchapters.take_source(source_path)
                shutil.rmtree(book_dir, ignore_errors=True)

    runtime = time.time() - started
    runlog.say("\nUpdated %d of %d book(s) in %.2f seconds (%d empty page(s) "
               "dropped)\n" % (updated, total, runtime, dropped_total))
    if kept_total:
        runlog.say("%d small page(s) kept\n" % kept_total)
    cc.report_empty_page_model(model_meter)
    if failed:
        sys.stderr.write("%d book(s) failed\n" % failed)
    return 1 if failed else 0


def _run_ads(books: Sequence[str], program: str,
             counter_dir: str) -> int:
    if not aicomicads.enabled():
        runlog.say("comicAdsLlm is off; nothing to do.\n")
        return 0
    if aicomicads.resolve_models():
        if tooldeps.require_tools(program, [imagemagick.CONVERT_SPEC]):
            return 1
    work_dir = _make_work_dir("convertComicsAds")
    if work_dir is None:
        return 1

    model_meter = os.path.join(counter_dir, "adsModel.meter")
    runlog.say("Ad pages\n========\n\n")
    started = time.time()
    updated = dropped_total = failed = 0
    ways = comicchapters.styles()
    total = len(books)

    for index, cbz_path in enumerate(books, 1):
        if safety.abort_requested():
            break
        file_name = os.path.basename(cbz_path)
        runlog.say("%sChecking for ads: %s\n"
                   % (runlog.counted_prefix(index, total), cbz_path))
        with errorlog.working_on(cbz_path, item=file_name):
            comment = read_zip_comment(cbz_path)
            book_dir = tempfile.mkdtemp(prefix="book.", dir=work_dir)
            source_path = book_dir + comicchapters.SOURCE_SUFFIX
            try:
                unpacked = extract(cbz_path, book_dir, 0, source=cbz_path,
                                   threads=cc.PREPARE_THREADS,
                                   record=source_path)
                if not os.path.isdir(book_dir) or not cc._files_matching(
                        book_dir, enums.IMAGE_EXTENSIONS):
                    comicchapters.take_source(source_path)
                    if unpacked is not None and not unpacked.ok:
                        toolcapture.report_failure(
                            unpacked,
                            warning="could not unpack %s" % file_name)
                    sys.stderr.write("    Skip (no pages): %s\n" % file_name)
                    failed += 1
                    continue
                source = comicchapters.take_source(source_path)
                kept_chapters = cc._input_chapters(book_dir, source)
                dropped = cc.drop_ad_pages(
                    book_dir, file_name,
                    chapters=kept_chapters,
                    meter_file=model_meter,
                    turn=lambda pages: llmclient.time_limit(
                        cc._ads_time_limit(pages)),
                    extensions=enums.IMAGE_EXTENSIONS)
                if not dropped:
                    continue
                kept_chapters = cc._input_chapters(book_dir, source)
                cc._number_pages(book_dir)
                if kept_chapters and ways:
                    comicchapters.write_comic_chapters(book_dir, kept_chapters,
                                                       ways)
                if repack_cbz_in_place(book_dir, cbz_path, work_dir, comment):
                    updated += 1
                    dropped_total += dropped
                    runlog.say("    Dropped %d ad page(s): %s\n"
                               % (dropped, file_name))
                else:
                    failed += 1
            finally:
                comicchapters.take_source(source_path)
                shutil.rmtree(book_dir, ignore_errors=True)

    runtime = time.time() - started
    runlog.say("\nUpdated %d of %d book(s) in %.2f seconds (%d ad page(s) "
               "dropped)\n" % (updated, total, runtime, dropped_total))
    cc.report_ads_model(model_meter)
    if failed:
        sys.stderr.write("%d book(s) failed\n" % failed)
    return 1 if failed else 0


def _run_chapters(books: Sequence[str], program: str,
                  counter_dir: str) -> int:
    ways = comicchapters.styles()
    if not ways:
        runlog.say("comicChapterStyle is off; nothing to write.\n")
        return 0
    if not aicomicchapters.enabled():
        runlog.say("comicChapterLlm is off; nothing to do.\n")
        return 0
    if tooldeps.require_tools(program, [imagemagick.CONVERT_SPEC]):
        return 1
    work_dir = _make_work_dir("convertComicsChapters")
    if work_dir is None:
        return 1

    chapter_meter = os.path.join(counter_dir, "chapterModel.meter")
    contents_meter = os.path.join(counter_dir, "contentsModel.meter")
    runlog.say("Chapters\n========\n\n")
    started = time.time()
    chaptered = already_chaptered = too_short = unchaptered = failed = 0
    min_pages = aicomicchapters.min_pages()
    total = len(books)

    for index, cbz_path in enumerate(books, 1):
        if safety.abort_requested():
            break
        file_name = os.path.basename(cbz_path)
        page_estimate = _zip_image_count(cbz_path)
        if page_estimate is not None and page_estimate <= min_pages:
            too_short += 1
            runlog.detail("%s: %d page(s) (<= %d), skipped"
                          % (file_name, page_estimate, min_pages))
            continue
        runlog.say("%sChaptering: %s\n"
                   % (runlog.counted_prefix(index, total), cbz_path))
        with errorlog.working_on(cbz_path, item=file_name):
            comment = read_zip_comment(cbz_path)
            book_dir = tempfile.mkdtemp(prefix="book.", dir=work_dir)
            source_path = book_dir + comicchapters.SOURCE_SUFFIX
            try:
                unpacked = extract(cbz_path, book_dir, 0, source=cbz_path,
                                   threads=cc.PREPARE_THREADS,
                                   record=source_path)
                if not os.path.isdir(book_dir) or not cc._files_matching(
                        book_dir, enums.IMAGE_EXTENSIONS):
                    comicchapters.take_source(source_path)
                    if unpacked is not None and not unpacked.ok:
                        toolcapture.report_failure(
                            unpacked,
                            warning="could not unpack %s" % file_name)
                    sys.stderr.write("    Skip (no pages): %s\n" % file_name)
                    failed += 1
                    continue
                source = comicchapters.take_source(source_path)
                kept = cc._input_chapters(book_dir, source)
                if kept:
                    already_chaptered += 1
                    runlog.detail("    %s: already has %d chapter(s)"
                                  % (file_name, len(kept)))
                    continue
                cc._number_pages(book_dir)
                outcome, count = cc.apply_chapters(
                    book_dir, file_name,
                    kept=None, source=source,
                    source_path=cbz_path, out_name=file_name,
                    chapter_meter=chapter_meter,
                    contents_meter=contents_meter,
                )
                if outcome == "short":
                    too_short += 1
                elif outcome == "written":
                    if repack_cbz_in_place(book_dir, cbz_path, work_dir,
                                           comment):
                        chaptered += 1
                        runlog.say("    Wrote %d chapter(s): %s\n"
                                   % (count, file_name))
                    else:
                        failed += 1
                else:
                    unchaptered += 1
            finally:
                comicchapters.take_source(source_path)
                shutil.rmtree(book_dir, ignore_errors=True)

    runtime = time.time() - started
    runlog.say("\nChaptered %d of %d book(s) in %.2f seconds\n"
               % (chaptered, total, runtime))
    if already_chaptered:
        runlog.say("%d already had chapters\n" % already_chaptered)
    if too_short:
        runlog.say("%d had %d page(s) or fewer, skipped\n"
                   % (too_short, min_pages))
    if unchaptered:
        runlog.say("%d had no chapters found\n" % unchaptered)
    cc.report_chapter_model(chapter_meter, contents_meter)
    if failed:
        sys.stderr.write("%d book(s) failed\n" % failed)
    return 1 if failed else 0
