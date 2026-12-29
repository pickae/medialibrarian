"""The names of a recording's chapters made better, the same in every command.

In this order, each step for what the one before left without a name:

1. what Audible's own list has for the recording
   (:mod:`medialib.lib.audiblechapters`), which needs no model;

and under -A alone:

2. the names that are read out where the chapters start
   (:mod:`medialib.lib.chapteropenings`);
3. the table of contents found on the web (:mod:`medialib.lib.aicontents`);
4. all titles put right as a whole (:mod:`medialib.lib.chapterimprove`).

:func:`prepared` does what needs no model or needs the GPU for whisper, and
:func:`improved` asks the models, so that a command with many files can do the
first for all of them before a model is loaded. Where a chapter starts never
changes.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import NamedTuple

from medialib.lib import (
    aicontents,
    aititles,
    audiblechapters,
    chapterimprove,
    chapteropenings,
    chapters,
    llmclient,
    llmroster,
    runcontext,
    runlog,
)

__all__ = ["TASKS", "Prepared", "improved", "prepared"]

# What the steps ask of a model.
TASKS = (llmroster.CONTENTS_SEARCH, llmroster.CHAPTER_TITLES)


class Prepared(NamedTuple):
    """A chapter list before a model has seen it."""

    # Its OGM rows.
    rows: list[str]
    # What is heard at the start of those that are only numbered, by their place.
    openings: Mapping[int, str]


def prepared(rows: Sequence[str], audio: str, tracks: Sequence[str] = (), *,
             transcript: str = "", script_dir: str = "", name: str = "",
             log: Callable[[str], None] = runlog.log) -> Prepared:
    """The chapters ``rows`` of ``audio`` with the names Audible has for them, and
    under -A what is heard where the others start. ``tracks`` are the files the
    recording was made from, which can say what it is where it does not itself, and
    ``transcript`` is one of all of it. ``name`` is what the lines call the
    recording, its file name unless given. An error costs a step and no more."""
    made, openings = _told_apart(rows), {}
    with llmclient.guarded("the look for Audible's chapter list", log):
        made = audiblechapters.named_rows(made, audio, tracks)
    # Without a model that can pick a name out of it, there is no use in listening.
    if llmroster.optional(llmroster.CHAPTER_TITLES)[0]:
        with llmclient.guarded("listening for the chapter names", log):
            openings = chapteropenings.listen(made, audio, transcript, script_dir,
                                              name=name)
    return Prepared(made, openings)


def _told_apart(rows: Sequence[str]) -> list[str]:
    """``rows`` with titles that differ (:func:`chapters.told_apart`), so that a
    chapter no step finds a name for has a number of its own."""
    titles = [title for _start, title in chapters._row_chapters(rows)]
    return aicontents.renamed(rows, chapters.told_apart(titles))


def improved(ready: Prepared, audio: str, name: str, folder: str,
             tracks: Sequence[str] = (), *, contents: bool = True,
             models: Sequence[llmclient.Llm] | None = None,
             meter_file: str = "",
             log: Callable[[str], None] = runlog.log) -> list[str]:
    """The rows of ``ready`` as the models leave them; as they are without -A.
    ``name`` is what the recording is called, ``folder`` where it or its ``tracks``
    lie. ``models`` title the chapters, the roster's unless given. ``contents`` is
    False for what is no book."""
    if not ready.rows or not runcontext.get(runcontext.AI_VARIABLE):
        return ready.rows
    ready = ready._replace(rows=_told_apart(ready.rows))
    made = ready.rows
    heard: list[int] = []
    if ready.openings and aititles.enabled():
        with llmclient.guarded("the chapter names of %s" % name, log), \
                chapterimprove.asking(models, meter_file) as ask:
            if ask is not None:
                made = chapteropenings.named_rows(made, ready.openings, name, ask=ask)
                heard = [at for at, (old, new) in enumerate(zip(
                    ready.rows[1::2], made[1::2], strict=True)) if old != new]
    if contents:
        titles = [title for _start, title in chapters._row_chapters(made)]
        with llmclient.guarded("the chapter-name search for %s" % name, log):
            made = aicontents.book_titles(
                folder, name, made, list(tracks) or [audio], audio,
                meter_file=meter_file, openings=ready.openings,
                # Next to nothing but numbers, there is nothing to line it up by.
                heard=None if not heard and aicontents.numbered(titles) else heard)
    with llmclient.guarded("the look over the chapter titles of %s" % name, log):
        made = chapterimprove.improved_rows(made, name, models=models,
                                            meter_file=meter_file)
    return made
