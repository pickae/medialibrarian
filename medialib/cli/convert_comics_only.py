"""Standalone lossless ``-O`` phases for ``convert-comics``.

Accepts any comic input that ``convert-comics`` understands — single files
(``.cbz`` including already-AVIF books, ``.cbr``, ``.cb7``, comic ``.pdf``),
loose folders of page images, or folder trees holding any mix of them. Input
discovery is shared with full ``convert-comics`` via
``convert_comics_archive.discover_comic_inputs``.

Every book under ``<input>`` is written as a stored ``.cbz`` into the mirrored
folder under ``<outputDir>`` without re-encoding any page image: a ``.cbz`` is
copied, anything else (``.cbr``, ``.cb7``, a wrong-extension ``.cbz``, a vetted
comic ``.pdf``, a loose page folder) is packed. The input is never changed, and
a book whose ``.cbz`` is already in the output is skipped, as in a full run.
Then only the phases requested by ``-O`` run over the books written:

* ``names`` - cleans book and folder names collectively with
  ``clean-folder-structure``, settled before the books are written, as in a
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


def validate_only(declaration, result) -> tuple[list[str], str, str] | None:
    """Validate ``-O`` phases, incompatible flags and ``<input> <outputDir>``.

    Returns ``(phases, input, output)`` or ``None`` after printing the refusal.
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
    if clioptions.args_out_of_range(len(result.positionals), 2, 2):
        sys.stdout.write(clioptions.no_args_text(declaration))
        return None
    in_path, out_path = (path.rstrip("/\\") or path
                         for path in result.positionals)
    if not os.path.exists(in_path):
        sys.stderr.write(
            '\nError: path not found: "%s"\nNothing was changed.\n' % in_path)
        return None
    return phases, in_path, out_path


def run_only(phases: Sequence[str], in_path: str, out_path: str, *,
             copy_others: bool = False, program: str, script_dir: str,
             counter_dir: str) -> int:
    """Run ``phases`` in order over every comic book under ``in_path``,
    stopping at the first that fails, and write the books they changed as
    stored ``.cbz`` into the mirrored folder under ``out_path``. The books
    they left as they were are copied verbatim only under ``copy_others``.
    ``names`` is settled before anything is written."""
    # What -O writes is what it reads, so an output inside the input would be
    # read back as input by the next run.
    if safety.require_separate_output(in_path, out_path):
        return 1
    safety.init_abort_flag(os.path.join(counter_dir, "abortRequested"))
    safety.trap_run_abort()

    books = _plan_books(in_path, out_path, "names" in phases, program,
                        script_dir, counter_dir)
    if books is None:
        return 1
    if not books:
        return 0

    made_output = not os.path.isdir(out_path)
    os.makedirs(out_path, exist_ok=True)
    # The books are worked on inside the output, so placing one is a rename on
    # the same filesystem, and the input is never written to.
    stage = tempfile.mkdtemp(prefix=".comicsOnly.", dir=out_path)
    try:
        status = _treat_books(phases, books, stage, program, counter_dir)
        _place_books(books, out_path, copy_others, "repack" in phases)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
        if made_output:
            try:
                os.rmdir(out_path)
            except OSError:
                pass
    return status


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
        self.staged = ""
        self.stamp: tuple[int, int, int] | None = None


def _stamp(path: str) -> tuple[int, int, int] | None:
    """What tells a rewritten book from an untouched one: every phase writes
    by replacing the file, so the inode changes."""
    try:
        info = os.stat(path)
    except OSError:
        return None
    return info.st_ino, info.st_size, info.st_mtime_ns


def _plan_books(
    in_path: str, out_path: str, names: bool, program: str, script_dir: str,
    counter_dir: str,
) -> list[_Book] | None:
    """The books under ``in_path`` this run works on, named, with those
    already in ``out_path`` said and left out. None when the run has to
    stop."""
    found = discover_comic_inputs([in_path], include_folders=True)
    if not found.has_any:
        safety.fail_no_relevant_input(
            in_path,
            "comic archives (%s), comic PDFs (%s) or folders of page images"
            % (enums.extension_list(list(enums.COMIC_EXTENSIONS)),
               enums.extension_list(list(enums.COMIC_PDF_EXTENSIONS))))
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
    for src, rel, plain_rel in zip(sources, rels, plain, strict=True):
        book = _Book(src, os.path.relpath(src, root).replace(os.sep, "/"),
                     rel, src in folders, rel != plain_rel)
        if (os.path.lexists(os.path.join(out_path, book.rel))
                or os.path.lexists(os.path.join(out_path, book.source_rel))):
            runlog.say("Skip (exists): %s\n" % book.rel)
            continue
        books.append(book)
    return books


def _stage_book(book: _Book, stage: str, work_dir: str,
                ways: tuple[str, ...]) -> bool:
    """``book`` as a stored ``.cbz`` at its place under ``stage``: a ``.cbz``
    linked (every phase replaces rather than edits, so the input's file is
    never written through the link) or copied, anything else packed."""
    book.staged = os.path.join(stage, book.rel)
    os.makedirs(os.path.dirname(book.staged), exist_ok=True)
    if book.packed:
        done = _pack_archive_to_cbz(book.src, book.staged, work_dir, ways)
    else:
        try:
            os.link(book.src, book.staged)
            done = True
        except OSError:
            done = _copy_book(book.src, book.staged)
    book.stamp = _stamp(book.staged) if done else None
    return done


def _treat_books(phases: Sequence[str], books: list[_Book], stage: str,
                 program: str, counter_dir: str) -> int:
    """Every book staged, then ``phases`` run over them in order, stopping at
    the first that fails; that phase's status."""
    work_dir = _make_work_dir("convertComicsPack")
    if work_dir is None:
        return 1
    ways = comicchapters.styles()
    failed = 0
    for book in books:
        if safety.abort_requested():
            break
        if not _stage_book(book, stage, work_dir, ways):
            failed += 1
    safety.exit_if_aborted()
    if failed:
        sys.stderr.write("%d book(s) could not be read\n" % failed)
    staged = [book.staged for book in books if book.stamp is not None]

    later = [phase for phase in phases if phase != "names"]
    for number, phase in enumerate(later, 1):
        if not staged:
            break
        if len(later) > 1:
            log("-O phase %d/%d: %s" % (number, len(later), phase))
        if phase == "repack":
            status = _run_repack(staged, counter_dir)
        elif phase == "empty":
            status = _run_empty(staged, program, counter_dir)
        elif phase == "ads":
            status = _run_ads(staged, program, counter_dir)
        elif phase == "chapters":
            status = _run_chapters(staged, program, counter_dir)
        else:
            status = 1
        safety.exit_if_aborted()
        if status:
            return status
    return 1 if failed else 0


def _changed(book: _Book, repacked: bool) -> bool:
    """Whether the phases made ``book`` anything other than it was: rewritten,
    renamed, or - under repack - turned from another container into a stored
    ``.cbz``."""
    if book.stamp is None:
        return False
    return (book.renamed or (repacked and book.packed)
            or _stamp(book.staged) != book.stamp)


def _place_books(books: list[_Book], out_path: str, copy_others: bool,
                 repacked: bool = False) -> None:
    """The changed books moved from the stage to their place under
    ``out_path``; the others copied verbatim under ``copy_others``, or said
    and left out."""
    runlog.say("\nOutput\n======\n\n")
    written = copied = unchanged = 0
    for book in books:
        if book.stamp is None:
            continue
        if _changed(book, repacked):
            target = os.path.join(out_path, book.rel)
            if os.path.lexists(target):
                runlog.say("Skip (exists): %s\n" % book.rel)
                continue
            os.makedirs(os.path.dirname(target), exist_ok=True)
            os.replace(book.staged, target)
            runlog.say("Written: %s\n" % book.rel)
            written += 1
            continue
        if not copy_others:
            runlog.say("Unchanged, not written: %s\n" % book.source_rel)
            unchanged += 1
            continue
        target = os.path.join(out_path, book.source_rel)
        if os.path.lexists(target):
            runlog.say("Skip (exists): %s\n" % book.source_rel)
            continue
        os.makedirs(os.path.dirname(target), exist_ok=True)
        if book.folder:
            shutil.copytree(book.src, target)
        elif not _copy_book(book.src, target):
            continue
        runlog.say("Copied unchanged: %s\n" % book.source_rel)
        copied += 1
    runlog.say("\n%d changed book(s) written" % written)
    if copied:
        runlog.say(", %d unchanged copied" % copied)
    if unchanged:
        runlog.say(", %d unchanged left out (-c copies them)" % unchanged)
    runlog.say("\n")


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
    """``src`` copied to ``target`` through a temporary beside it, so a
    stopped run never leaves a half-written book under the final name."""
    sibling = ""
    try:
        fd, sibling = tempfile.mkstemp(prefix=".copy.", suffix=".cbz",
                                       dir=os.path.dirname(target) or ".")
        os.close(fd)
        shutil.copyfile(src, sibling)
        os.replace(sibling, target)
        sibling = ""
        return True
    except OSError as error:
        runlog.error("could not copy %s: %s" % (os.path.basename(src), error),
                     files=[src, target])
        return False
    finally:
        if sibling:
            safety.remove_quietly(sibling)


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
