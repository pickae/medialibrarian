"""The books convert-audio joins while it is still encoding, for
convert-and-concat.

That command hands down which folders of the output are books, where each goes,
and which archives stand in for one. Three kinds of jobs then share the queue
with the encodes: an archive is unpacked, and its files are encoded as soon as
it is; a file is encoded; a book is joined once its last file is done. Nothing
waits for a book it has nothing to do with, and a joined book gives back the RAM
its files took.
"""

from __future__ import annotations

import collections
import json
import os
import shutil
from collections.abc import Iterable, Iterator
from typing import NamedTuple

from medialib.cli import concat_audio
from medialib.cli import convert_audio as rules
from medialib.cli.convert_audio_queue import Followers, Rejoin
from medialib.lib import (
    archives,
    enums,
    llmclient,
    redo,
    runcontext,
    runlog,
    safety,
    tooldeps,
    workerpool,
)

__all__ = ["PLAN_VARIABLE", "Book", "BookFollowers", "Books", "Unpack",
           "copy_cue_files", "handed_down", "write_plan"]

# The file convert-and-concat hands the plan down in.
PLAN_VARIABLE = "BOOKS_TO_JOIN"

# How many archives are unpacked at once: two, so that one that decompresses
# slowly does not hold up the next, and a mechanical drive is not read by more.
_UNPACKED_AT_ONCE = 2


class Book(NamedTuple):
    """A finished folder to be joined."""

    # The folder, relative to the input and to the tree of converted files.
    group: str
    # The converted files, and the book's name without an extension.
    source: str
    target: str
    # The folder of books it is in, "" where the run makes only one.
    shelf: str = ""
    tracks: tuple[str, ...] = ()
    # Why it cannot be joined, where that is known already.
    failed: str = ""


class Unpack(NamedTuple):
    """An archive standing in for a folder."""

    group: str
    archive: str


class _Arrived(NamedTuple):
    """An unpacked folder whose files are yet to be queued."""

    group: str


def write_plan(path: str, shelves: list, unpacked: list, stage: str,
               keep_names: bool, again: tuple = ()) -> None:
    """The plan as :func:`handed_down` reads it: ``shelves`` pairs a folder of
    the converted tree with where the books in it go, ``unpacked`` a folder of
    that tree with the archive standing in for it, unpacked under ``stage``.
    ``again`` is what a :class:`redo.Redo` of the joined books is made of."""
    with open(path, "w", encoding="utf-8", errors="surrogateescape") as handle:
        json.dump({"shelves": shelves, "archives": unpacked, "stage": stage,
                   "keepNames": keep_names, "again": again}, handle)


def handed_down() -> dict:
    """The plan of the run that started this one, or nothing."""
    path = runcontext.get(PLAN_VARIABLE)
    if not path:
        return {}
    with open(path, encoding="utf-8", errors="surrogateescape") as handle:
        return json.load(handle)


def copy_cue_files(source: str, destination: str) -> None:
    """The cue sheets of a tree, at the same place in another: only they, and
    the folders on the way to them."""
    for parent, _dirs, names in os.walk(source):
        for name in names:
            if enums.lower_extension_of(name) != "cue":
                continue
            relative = os.path.relpath(os.path.join(parent, name), source)
            target = os.path.join(destination, relative)
            os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
            shutil.copyfile(os.path.join(parent, name), target)


class Books:
    """What the workers need to unpack and join: pickled to each of them with
    the run."""

    def __init__(self, plan: dict, state: rules.Run) -> None:
        self.stage = str(plan.get("stage") or "")
        self.archives = [Unpack(*entry) for entry in plan["archives"]]
        for group, _archive in self.archives:
            os.makedirs(os.path.join(state.output_dir, group), exist_ok=True)
        self.books: list[Book] = []
        for folder, target in plan["shelves"]:
            os.makedirs(target, exist_ok=True)
            sources, targets = concat_audio.name_output_files(
                os.path.normpath(os.path.join(state.output_dir, folder)),
                target, mobile=not plan["keepNames"])
            self.books += [
                Book(os.path.relpath(source, state.output_dir), source, made,
                     folder)
                for source, made in zip(sources, targets, strict=True)]
        self.failure_file = os.path.join(state.plan_root, "joinFailures.log")
        self.joining = concat_audio.run_state(
            state.plan_root, state.script_dir, tooldeps.settle_mkvtoolnix()[0],
            state.counters.console, self.failure_file,
            [book.target for book in self.books],
            again=redo.Redo(*plan["again"]) if plan.get("again")
            else redo.NOTHING)

    def unpack(self, job: Unpack) -> None:
        name = os.path.basename(job.archive)
        if archives.extract_archive_as_folder(
                job.archive, os.path.join(self.stage, job.group)) != 0:
            runlog.error("could not unpack, skipping: " + name)
            workerpool.item_failed(name)
            return
        runlog.say("Unpacked: %s -> %s\n" % (name, os.path.basename(job.group)))

    def join(self, book: Book, state: rules.Run) -> None:
        """One book, or why there is none. Its converted files go either way:
        nothing reads them after this, nor what came out of its archive."""
        # This worker's own copy of it.
        self.joining.shelf = book.shelf
        try:
            failed = book.failed or self._incomplete(book, state)
            if failed:
                name = os.path.basename(book.target)
                self.joining.report_progress(name)
                self.joining.record_failure(name, failed + ".", failed)
                return
            for track in book.tracks:
                if os.path.isfile(state.output_path(track)):
                    rules.add_sidecars(state, track)
            self.joining.process_subfolder(book.source, book.target)
        finally:
            shutil.rmtree(book.source, ignore_errors=True)
            if state.root_of(book.tracks[0] if book.tracks else "") == self.stage:
                shutil.rmtree(os.path.join(self.stage, book.group),
                              ignore_errors=True)

    @staticmethod
    def _incomplete(book: Book, state: rules.Run) -> str:
        """A book is not made from part of its files."""
        missing = [track for track in book.tracks
                   if not (os.path.isfile(state.output_path(track))
                           or os.path.isfile(state.copy_path(track)))]
        if not missing:
            return ""
        return "%d of its %d files could not be converted (%s%s)" % (
            len(missing), len(book.tracks), os.path.basename(missing[0]),
            ", ..." if len(missing) > 1 else "")

    def failures(self) -> list:
        return concat_audio.join_failures(self.failure_file)

    def report(self) -> None:
        concat_audio.report_join_failures(self.failure_file)


class BookFollowers(Followers):
    """:class:`Followers` that also releases each book after its last file,
    and queues the files of each archive after it is unpacked."""

    def __init__(self, separator: str, books: Books, state: rules.Run,
                 planner, total_file: str) -> None:
        super().__init__(separator)
        self._books = {book.group: book for book in books.books}
        self._state = state
        self._planner = planner
        self._total_file = total_file
        self._stage = books.stage
        self._archives = collections.deque(books.archives)
        # The archives whose files are not queued yet.
        self._arriving = {job.group for job in books.archives}
        # What each book still waits for, and why it cannot be made.
        self._left: dict[str, set[str]] = {}
        self._broken: dict[str, str] = {}
        self._encodes = 0
        members: dict[str, list[str]] = {group: [] for group in self._books}
        for track in state.tracks:
            group = state.group_of(track)
            if group in members:
                members[group].append(track)
        with self._room:
            for _ in range(_UNPACKED_AT_ONCE):
                self._unpack_next()
            for group, tracks in members.items():
                if group not in self._arriving:
                    self._expect(group, tracks)

    # Everything below that starts with an underscore is called with the room
    # held, but for the generators.

    def _unpack_next(self) -> None:
        if self._archives:
            self._ready.append(self._archives.popleft())

    def _expect(self, group: str, tracks: Iterable[str]) -> None:
        tracks = tuple(tracks)
        self._books[group] = self._books[group]._replace(tracks=tracks)
        self._left[group] = set(tracks)
        self._release(group)

    def _release(self, group: str) -> None:
        if self._left[group]:
            return
        del self._left[group]
        # In front of whatever else is ready: it frees the most.
        self._ready.appendleft(self._books.pop(group)._replace(
            failed=self._broken.get(group, "")))

    def handed_out(self, job) -> None:
        super().handed_out(job)
        if isinstance(job, str):
            self._encodes += 1

    def _ended(self, item) -> None:
        super()._ended(item)
        if isinstance(item, Unpack):
            self._ready.append(_Arrived(item.group))
            self._unpack_next()
            return
        if isinstance(item, Book):
            return
        track = item.track if isinstance(item, Rejoin) else item.split(
            self._separator)[0]
        group = self._state.group_of(track)
        # Its worker died: what it left is not to be trusted.
        name = workerpool.label(item)
        if any(label == name for label, _reason in workerpool.failed_workers()):
            self._broken.setdefault(group, "%s could not be converted"
                                    % os.path.basename(track))
        if group in self._left and (isinstance(item, Rejoin)
                                    or self._separator not in item):
            self._left[group].discard(track)
            self._release(group)

    def take(self, wait: bool = False):
        ready = super().take(wait)
        if ready is None and wait and not safety.abort_requested():
            with self._room:
                # Files that needed no job of their own.
                for group in list(self._left):
                    self._left[group].clear()
                    self._release(group)
            ready = super().take()
        return ready

    def expand(self, job) -> Iterator:
        if isinstance(job, _Arrived):
            yield from self._arrived(job.group)
        else:
            yield from super().expand(job)

    def listed(self) -> None:
        """The run's own files are all queued: with nothing left to arrive,
        the queue knows its length."""
        super().listed()
        self._tell_total()

    def _tell_total(self) -> None:
        if self._all_listed and not self._arriving:
            rules.write_total(self._total_file, self._encodes)

    def _arrived(self, group: str) -> Iterator:
        """The files of an unpacked archive, prepared like the run's own."""
        state, tracks = self._state, []
        folder = os.path.join(self._stage, group)
        if os.path.isdir(folder):
            rules.pretreat_input(self._stage, safety.RunSkipLog(), (group,))
            rules.mirror_folders_and_covers(self._stage, state.output_dir,
                                            (group,))
            copy_cue_files(folder, os.path.join(state.output_dir, group))
            tracks = rules.scan_tracks(self._stage, (group,))
            if not tracks:
                runlog.say('"%s" holds no audio, so nothing is joined from '
                           "it\n" % os.path.basename(group))
        else:
            self._broken[group] = "its archive could not be unpacked"
        with self._room:
            self._expect(group, tracks)
        if tracks:
            # Replaced and never changed: another thread may just be pickling
            # them for a worker.
            state.unpacked = {**state.unpacked, group: self._stage}
            state.tracks = [*state.tracks, *tracks]
            yield from rules.queue_of(state, self._planner, tracks,
                                      self._total_file + ".part")
        with self._room:
            self._arriving.discard(group)
        self._tell_total()


def archive_bytes(plan: dict) -> int:
    """How much the archives of a plan come to, packed."""
    total = 0
    for _group, archive in plan.get("archives", ()):
        try:
            total += os.path.getsize(archive)
        except OSError:
            pass
    return total


def finished(books: Books) -> None:
    """The closing lines of the joins."""
    concat_audio.report_model(books.joining.model_meter,
                              "Cover and book-tags model")
    concat_audio.report_model(books.joining.contents_meter,
                              "Chapter-name model")
    books.joining.again.finish()


def models() -> list[llmclient.Llm]:
    """The models a book may ask while the files are still being encoded."""
    return concat_audio.run_models()


