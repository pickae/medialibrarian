"""concat-audio's -O: the chapters of books that are joined already.

generate-chapters does the work, in a scratch folder of links to the books, so
that what a book's chapters look like is decided in one place. Here only the
books are written: each one whose chapters came out other than they were is
copied into the output folder, where it was under the input, with the new ones
in it and nothing encoded again. The books given are left as they are.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Collection

from medialib import commands
from medialib.lib import (
    aichapters,
    chapters,
    enums,
    ramscratch,
    runlog,
    safety,
)

__all__ = ["run"]


def _books(input_dir: str) -> list[str]:
    """The audio files under the input, as relative paths, in path order."""
    wanted = tuple("." + extension.lower() for extension in enums.AUDIO_EXTENSIONS)
    return sorted(
        os.path.relpath(os.path.join(parent, name), input_dir)
        for parent, _dirs, names in os.walk(input_dir) for name in names
        if name.lower().endswith(wanted))


def _written(source: str, target: str, rows: list[str]) -> bool:
    """Whether a copy of ``source`` with the chapters ``rows`` is at ``target``,
    put there only once it is whole."""
    scratch, _on_disk, status = ramscratch.ram_scratch_dir_for(
        str(2 * os.path.getsize(source)), "concatAudio.chapters",
        os.path.dirname(target))
    if status != 0 or not scratch:
        return False
    ramscratch.add_exit_cleanup([scratch])
    try:
        copy = os.path.join(scratch, os.path.basename(source))
        shutil.copy2(source, copy)
        return chapters.write_chapters(copy, rows, scratch) == 0 \
            and chapters._move_over(copy, target) == 0
    except OSError as error:
        runlog.error("%s: %s" % (os.path.basename(source), error))
        return False
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def run(input_dir: str, output_dir: str, phases: Collection[str],
        script_dir: str) -> int:
    """The ``phases`` (:mod:`medialib.lib.chapterphases`) over every book under
    ``input_dir``. 1 when a book could not be done."""
    books = _books(input_dir)
    if not books:
        return safety.fail_no_relevant_input(
            input_dir, "audio files (%s)"
            % enums.extension_list(list(enums.AUDIO_EXTENSIONS)))
    safety.init_abort_flag()
    safety.trap_run_abort()
    ramscratch.init_ram_base()
    links, status = ramscratch.ram_scratch_dir("concatAudio.books")
    made, made_status = ramscratch.ram_scratch_dir("concatAudio.made")
    if status != 0 or made_status != 0 or not links or not made:
        return safety.no_scratch()
    ramscratch.add_exit_cleanup([links, made])

    # A folder to each, as two books in one can differ in their type alone.
    pending = {}
    for number, relative in enumerate(books):
        if os.path.exists(os.path.join(output_dir, relative)):
            runlog.say("already present: %s\n" % relative)
            continue
        folder = os.path.join(links, str(number))
        os.makedirs(folder)
        source = os.path.abspath(os.path.join(input_dir, relative))
        transcript = aichapters.find_transcript(os.path.splitext(source)[0])
        for path in filter(None, (source, transcript)):
            os.symlink(path, os.path.join(folder, os.path.basename(path)))
        pending[relative] = os.path.join(
            made, str(number), os.path.splitext(os.path.basename(relative))[0]
            + chapters.SIDECAR_SUFFIX)
    if not pending:
        return 0
    failed = 1 if commands.run_command(
        "generate-chapters", ["-O", ",".join(sorted(phases)), links, made],
        script_dir=script_dir).returncode else 0
    safety.exit_if_aborted()

    written = 0
    for relative, chapter_file in pending.items():
        safety.exit_if_aborted()
        source = os.path.join(input_dir, relative)
        rows = chapters.read_sidecar(os.path.splitext(chapter_file)[0]
                                     .removesuffix(".chapters"))
        if not rows or chapters.carries_chapters(source, rows):
            continue
        target = os.path.join(output_dir, relative)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        if _written(source, target, rows):
            written += 1
            runlog.say("chapters written into a copy: %s\n" % relative)
        else:
            runlog.error("%s: the chapters could not be written into a copy of it"
                         % relative)
            failed = 1
    runlog.say("Done: %d of %d book(s) written with new chapters.\n"
               % (written, len(pending)))
    return failed
