"""ingest-movies's lanes: the work on the films run side by side, each kind on
the part of the machine it uses.

The middle of a full ingest is four kinds of work on every film, and each
leans on something else: the lossless transcode on the CPU, the commentary
transcription on the GPU, the improved-copy remux on the disk, the subtitle
download on the network. Run one after the other, each leaves the other three
idle for as long as it lasts. Here they overlap where that is safe:

- The REMUX LANE remuxes a film as soon as its own converted lossless tracks and
  transcripts are done, the subtitle lane has had its turn at it (the
  subtitles it kept are muxed in) and what it carries over from the Plex
  library's copy is ready, one film at a time on a thread of its
  own, while the transcode and the transcription go on with the rest. A film
  it never heard was ready is remuxed by the walk after it.
- The SUBTITLE LANE asks TMDb which film each folder is - a dry run of the
  tagging the run does at its end, its answers remembered for that - and
  downloads the missing subtitles of every film it got an id for, one film
  after another, at the download's polite pace. It is finished before
  the tagging renames anything; what it did not get to is downloaded after
  the tagging.

- The CHAPTER LANE gives each extra without chapters some, worked out by a
  language model, one extra at a time on a thread of its own. An extra with a
  dialogue subtitle needs only a read of the file and the model, so it is done
  at once, beside everything else. One that has to be transcribed needs the
  GPU whisper has, so it waits until the commentary transcription is done.
  The model, where it runs on this machine's GPU, takes its turn on it
  (:mod:`medialib.lib.gputurn`) beside whisper.

What keeps the overlap from costing more than it saves:

- A disk-bound job takes the disk's turn (:mod:`medialib.lib.diskturn`), so
  a spinning disk is never asked to read two films at once.
- A film is held by one lane at a time (:class:`FilmLocks`): the remux
  swaps the file out from under its name, and a subtitle synced against a
  film halfway through being swapped would be synced against nothing.
- A remux into the RAM scratch while the transcription is still extracting
  commentary into it sizes itself with room to spare for those extracts.
"""

from __future__ import annotations

import contextlib
import os
import queue
import threading

from medialib.lib import (
    console,
    diskturn,
    errorlog,
    safety,
    subtitlefiles,
    tmdblookup,
)

__all__ = ["ChapterLane", "FilmLocks", "FilmTags", "RemuxLane", "SubtitleLane",
           "TranscriptTracker", "key"]

# The RAM a remux leaves free while the transcription may still be extracting
# commentary into the same scratch: a few commentary tracks' worth, each a
# couple of gigabytes at the most for a long film's DTS.
TRANSCRIBING_RAM_HEADROOM = 8 * 1024 ** 3


def key(path: str) -> str:
    """A film as every lane names it: absolute and normalised, so the walks
    that spell it from different starting points agree on it."""
    return os.path.normpath(os.path.abspath(path))


class FilmLocks:
    """One lock per film, for the lanes that must not work on it at once.

    Taken BEFORE the disk's turn, always: a lane holding a film's lock and
    waiting for the disk, and another holding the disk and waiting for that
    film, would wait for each other forever."""

    def __init__(self) -> None:
        self._locks: dict = {}
        self._guard = threading.Lock()

    @contextlib.contextmanager
    def held(self, movie: str):
        with self._guard:
            lock = self._locks.setdefault(key(movie), threading.Lock())
        with lock:
            yield


class RemuxLane:
    """Films remuxed one at a time on a thread of their own, each as soon as
    everything it waits for is done.

    ``films`` are the main movies the remux walk would improve, as it spells
    them. A film waits for its lossless transcode always, for its transcripts
    when ``transcripts`` is True, and for the ``subtitles`` lane's turn at it
    when one is given and has the film still to come, and for the ``carry``
    over from the Plex library (:mod:`medialib.cli.ingest_movies_carry`)
    likewise; :meth:`lossless_done`, :meth:`transcripts_done`,
    :meth:`subtitles_done` and :meth:`carry_done` say a film's are, from
    whichever thread finished them. ``improve`` is the
    remux of one film. :attr:`done` are the films this lane has seen to,
    whatever came of each, for the walk after it to pass over.
    """

    def __init__(self, films: list, improve, locks: FilmLocks,
                 transcripts: bool, log, row=None, subtitles=None,
                 carry=None) -> None:
        self._films = {key(film): film for film in films}
        self._row = row
        if row is not None:
            row.total("remux")
        self._improve = improve
        self._locks = locks
        self._log = log
        self._guard = threading.Lock()
        self._waiting_lossless = set(self._films)
        self._waiting_transcripts = set(self._films) if transcripts else set()
        self._waiting_subtitles: set = set()
        self._waiting_carry: set = set()
        self._queue: queue.Queue = queue.Queue()
        self._thread: threading.Thread | None = None
        self._said = False
        self.done: set = set()
        if subtitles is not None:
            # Under the guard, so a film the subtitle lane finishes while this
            # is being asked waits for the set to be filled before it leaves it.
            with self._guard:
                coming = subtitles.watch(self.subtitles_done)
                self._waiting_subtitles = coming & set(self._films)
        if carry is not None:
            with self._guard:
                coming = carry.watch(self.carry_done)
                self._waiting_carry = coming & set(self._films)

    def lossless_done(self, movie) -> None:
        if movie is None:
            return
        with self._guard:
            self._waiting_lossless.discard(key(movie))
        self._maybe(key(movie))

    def transcripts_done(self, movie: str) -> None:
        with self._guard:
            self._waiting_transcripts.discard(key(movie))
        self._maybe(key(movie))

    def subtitles_done(self, movie: str) -> None:
        with self._guard:
            self._waiting_subtitles.discard(key(movie))
        self._maybe(key(movie))

    def carry_done(self, movie: str) -> None:
        with self._guard:
            self._waiting_carry.discard(key(movie))
        self._maybe(key(movie))

    def _maybe(self, film: str) -> None:
        with self._guard:
            if (film not in self._films or film in self._waiting_lossless
                    or film in self._waiting_transcripts
                    or film in self._waiting_subtitles
                    or film in self._waiting_carry):
                return
            # Queued once: a film both of whose waits end is not queued
            # again by the second.
            spelled = self._films.pop(film)
            if self._thread is None:
                self._thread = threading.Thread(
                    target=self._run, name="ingest-remux-lane", daemon=True)
                self._thread.start()
        self._queue.put(spelled)

    def _run(self) -> None:
        while True:
            film = self._queue.get()
            if film is None:
                return
            if safety.abort_requested():
                continue
            if not self._said:
                self._said = True
                self._log("Remux lane: improving main movies as their tracks "
                          "and transcripts are ready")
            try:
                with console.about(film, "remux"), \
                        errorlog.work_item(film), \
                        self._locks.held(film), diskturn.turn(film):
                    self._improve(film)
            except Exception as error:  # noqa: BLE001 - one film, not the run
                self._log("WARNING: the remux lane could not improve %s: %s"
                          % (film, error))
            if self._row is not None:
                self._row.done("remux")
            # Seen to whatever came of it: the walk after the lane would only
            # do the same thing again.
            self.done.add(key(film))

    def finish(self) -> None:
        """Remux every film that is ready and wait for it; a film still waiting
        is left to the walk after the lane."""
        with self._guard:
            thread = self._thread
        if thread is None:
            return
        self._queue.put(None)
        thread.join()


class ChapterLane:
    """The extras' chapters, worked out one extra at a time on a thread of
    their own.

    ``work(movie, whisper)`` chapters one extra and answers "done" (chapters
    written), "left" (nothing to write) or, when ``whisper`` is False and the
    extra would have to be transcribed, "later". The extras answered "later"
    are done once :meth:`whisper_free` says the GPU is no longer the
    commentary transcription's. :meth:`finish` waits for the thread, and
    must be called before anything renames the films.
    """

    def __init__(self, films: list, work, log, row=None) -> None:
        self._films = films
        self._work = work
        self._log = log
        self._row = row
        if row is not None:
            row.total("chapters", len(films))
        self._free = threading.Event()
        self._thread = threading.Thread(target=self._run,
                                        name="ingest-chapter-lane",
                                        daemon=True)
        self.given = 0
        self.left = 0

    def start(self) -> None:
        self._thread.start()

    def whisper_free(self) -> None:
        self._free.set()

    def _one(self, movie: str, whisper: bool) -> str:
        try:
            with console.about(movie, "chapters"), errorlog.work_item(movie):
                return self._work(movie, whisper)
        except Exception as error:  # noqa: BLE001 - one extra, not the run
            if not safety.abort_requested():
                self._log("WARNING: the chapter lane could not chapter %s: "
                          "%s" % (movie, error))
            return "left"

    def _settled(self, verdict: str) -> None:
        if verdict == "done":
            self.given += 1
        else:
            self.left += 1
        if self._row is not None:
            self._row.done("chapters")

    def _run(self) -> None:
        later: list = []
        for movie in self._films:
            if safety.abort_requested():
                return
            verdict = self._one(movie, False)
            if verdict == "later":
                later.append(movie)
            else:
                self._settled(verdict)
        if not later:
            return
        while not self._free.wait(1):
            if safety.abort_requested():
                return
        for movie in later:
            if safety.abort_requested():
                return
            self._settled(self._one(movie, True))

    def finish(self) -> None:
        """Wait for the lane, letting it have whisper if it has not: nothing
        else is going to use it now."""
        self._free.set()
        if self._thread.is_alive():
            self._log("Waiting for the extras' chapters to finish")
        if self._thread.ident is not None:
            self._thread.join()
        if self.given or self.left:
            self._log("Extras: %d given chapters, %d left as they were"
                      % (self.given, self.left))


class TranscriptTracker:
    """Which film each queued transcription is of, and so when a film's
    transcripts are all done.

    The commentary walk queues one film's transcriptions after another and
    says when it has queued the last of a film's (:meth:`film_queued`); the
    queue says when each transcription is done (:meth:`record_done`), on its
    own thread and in any order. A film is done once it has been queued and
    every transcription queued for it is done - at once, for one with none.
    ``row``, when given, counts the transcriptions queued and done."""

    def __init__(self, done, row=None) -> None:
        self._done = done
        self._row = row
        self._guard = threading.Lock()
        self._unclaimed: list = []
        self._finished: set = set()
        self._film_of: dict = {}
        self._left: dict = {}

    def record_queued(self, record: str) -> None:
        with self._guard:
            self._unclaimed.append(record)
        if self._row is not None:
            self._row.total("whisper", add=1)

    def film_queued(self, movie: str) -> None:
        with self._guard:
            records, self._unclaimed = self._unclaimed, []
            left = {record for record in records
                    if record not in self._finished}
            self._finished.difference_update(records)
            if left:
                self._left[key(movie)] = left
                for record in left:
                    self._film_of[record] = key(movie)
                return
        self._done(movie)

    def record_done(self, record) -> None:
        if record is None:
            return
        if self._row is not None:
            self._row.done("whisper")
        with self._guard:
            film = self._film_of.pop(record, None)
            if film is None:
                # Finished before the walk said which film it was of.
                self._finished.add(record)
                return
            left = self._left[film]
            left.discard(record)
            if left:
                return
            del self._left[film]
        self._done(film)


class FilmTags:
    """Which film each folder under a root is, asked once and shared.

    A dry run of the tagging the run does at its end, which says nothing and
    renames nothing: the subtitle lane searches by its ids, and the remux
    reads each film's original language off them, both long before the
    tagging puts the ids into the names. Asked the first time either wants
    it, and the other waits for that one asking rather than repeating it; an
    asking that failed is tried again by the next to want it.
    """

    def __init__(self, root: str, meter_file: str = "",
                 imdb: str = "") -> None:
        self._root = root
        self._meter_file = meter_file
        self._imdb = imdb
        self._lock = threading.Lock()
        self._tags: dict | None = None

    def __getstate__(self) -> dict:
        # The run is handed to its worker processes with this inside it: they
        # get the answer as far as it is known, and a lock of their own.
        return {"_root": self._root, "_meter_file": self._meter_file,
                "_imdb": self._imdb, "_tags": self._tags}

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self._lock = threading.Lock()

    def start(self) -> None:
        """Ask now, on a thread of its own, so a remux that wants the answer
        finds it waiting rather than asking while it holds the disk's turn."""
        def ask() -> None:
            try:
                self.tags()
            except Exception:  # noqa: BLE001 - the next to want it asks again
                pass
        threading.Thread(target=ask, name="ingest-film-tags",
                         daemon=True).start()

    def tags(self) -> dict:
        """{folder: id tag}, keyed the way :func:`key` spells a path."""
        with self._lock:
            if self._tags is None:
                self._tags = self._ask()
            return self._tags

    def tag_of(self, movie: str) -> str:
        """The id tag of the film folder ``movie`` is in, or ""."""
        return self.tags().get(key(os.path.dirname(movie)), "")

    def known_tag_of(self, movie: str) -> str:
        """:meth:`tag_of` as far as the asking has got: "" while it is still
        going, rather than waiting for it."""
        tags = self._tags
        return tags.get(key(os.path.dirname(movie)), "") if tags else ""

    def _ask(self) -> dict:
        tagged: dict = {}
        tmdblookup.tag_plex_ids(self._root, _quiet, safety.SkipLog(),
                                dry_run=True, tagged=tagged,
                                long_names=tmdblookup.LongNames(),
                                imdb=self._imdb,
                                meter_file=self._meter_file)
        return {key(folder): tag for tag, folders in tagged.items()
                for folder in folders}


class SubtitleLane:
    """The subtitle download, run ahead on a thread of its own.

    ``films`` are the films the download walk would fetch for. The thread
    first asks TMDb, in a dry run of the tagging, which film each folder is,
    and then downloads the missing subtitles of every film it now has an id
    for, by that id, one film at a time. ``download`` is
    :func:`subtitlefiles.download_subs_for` with the run's settings bound.
    :meth:`finish` waits for it, and must be called before anything renames
    the films. :meth:`watch` says each film once the lane is past it.
    """

    def __init__(self, root: str, films: list, download, locks: FilmLocks,
                 log, row=None, film_tags: FilmTags | None = None,
                 check_existing: bool = False) -> None:
        self._root = root
        self._film_tags = film_tags or FilmTags(root)
        self._films = films
        self._row = row
        if row is not None:
            row.total("subs", len(films))
        self._download = download
        self._locks = locks
        self._log = log
        self._check_existing = check_existing
        self._thread = threading.Thread(target=self._run,
                                        name="ingest-subtitle-lane",
                                        daemon=True)
        self._said: list = []
        self._guard = threading.Lock()
        self._coming = {key(movie) for movie in films}
        self._watchers: list = []

    def start(self) -> None:
        self._thread.start()

    def watch(self, callback) -> set:
        """The films the lane has still to come to, and ``callback`` called
        with each of them once it is past it. One it stops before is never
        called back."""
        with self._guard:
            self._watchers.append(callback)
            return set(self._coming)

    def _past(self, movie: str) -> None:
        with self._guard:
            self._coming.discard(key(movie))
            watchers = list(self._watchers)
        for callback in watchers:
            callback(movie)

    def _run(self) -> None:
        try:
            ids = self._ids()
            for movie in self._films:
                if safety.abort_requested():
                    return
                imdb = ids.get(key(os.path.dirname(movie)), "")
                if not imdb:
                    imdb = subtitlefiles.film_imdb_id(movie)
                if imdb or self._check_existing:
                    with console.about(movie, "subs"), \
                            self._locks.held(movie):
                        self._download([(movie, imdb)])
                if self._row is not None:
                    self._row.done("subs")
                self._past(movie)
        except Exception as error:  # noqa: BLE001 - the walk after it remains
            self._said.append("WARNING: the subtitles fetched ahead stopped "
                              "early (%s); the rest are fetched after the "
                              "tagging" % error)

    def _ids(self) -> dict:
        """{folder: IMDb id} for every film folder the tagging would name."""
        ids = {}
        for folder, tag in self._film_tags.tags().items():
            imdb = subtitlefiles.imdb_of_name(tag)
            if imdb:
                ids[folder] = imdb
        return ids

    def finish(self) -> None:
        if self._thread.is_alive():
            self._log("Waiting for the subtitles fetched ahead to finish")
        if self._thread.ident is not None:
            self._thread.join()
        # Said once, however often it is finished.
        said, self._said = self._said, []
        for line in said:
            self._log(line)


def _quiet(_line: str) -> None:
    """The dry run's voice: it says what it would rename, which is the
    tagging's to say when it does."""
