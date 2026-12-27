"""The lane: one owner of the encoders for a run made of many small runs.

convert-comics converts a book at a time, each through a convert-images of its
own. Were each of those to call av1gpu it would pay the encoder's start-up of
about 2 s per book, and several would share the card at once for no gain
(medialib/lib/av1gpu.py has the measurements); and were each to encode its own
CPU pages, a book of pages too large for the card would hold its worker for
minutes while the card waited for the next book. So under a lane the per-book
runs only SORT their pages - the card's, with the crop and resize the card does
after its decode, and the CPU's, each with its ImageMagick call - into a
manifest in a folder of their own, and the lane, threads in the run's own process, encodes
them as they are listed, pages from every book at once:

- the card's pages in chunks, one av1gpu call started the moment the card has
  nothing to do and something is waiting, a second beside it once a full
  chunk is waiting - av1gpu reads its whole list before it starts, so the
  second call's start-up is paid while the first is still encoding;
- the CPU's pages on ``cpu_jobs`` encoders: the pages the card cannot take,
  and those it did not write. They never take the card's pages from its queue:
  with the card deciding the trim itself, on 6 comic albums (1,621 pages) the
  16-21 pages the CPU would take cost about 550 seconds of CPU for no gain in
  the run's time (46.1 / 45.3 s without against 48.3 / 46.0 s with): an
  ImageMagick encode of a page takes the CPU about as long as the card takes
  for a book.

Under -g auto the card also measures which of its pages are greyscale: such a
page is listed undecided (``"cpuGray"`` in its line, the ImageMagick call for
the greyscale answer), and one av1gpu call measures those that are waiting,
pages from every book at once, before they are queued for their encode. Only
the pages it does not answer for are measured on the CPU.

A book is handed back to the run - to be numbered and zipped - once every page
of it has an output: written by the card, or by the ImageMagick call its
manifest line names. A page whose trim the card decides (``"trim"`` in its
line) may have none: one the card found blank is done without. Should such a
page come to the CPU instead, its trim is decided there, just before its
encode, by the lane's <resolve>. A page the card did not write goes to that call; a card
whose call wrote nothing and failed could not start the encoder at all, and
every later page goes straight to the CPU.

The run unpacks the next book, in the order the books were found, whenever
:meth:`Lane.wait_for_room` says the card is short of work - or, once the card
has failed, the CPU. The CPU's own pages come with the books unpacked for the
card: nearly every page is the card's. The CPU's encodes run niced, below the
sorting that feeds the card. What bounds the looking
ahead is RAM, read live: every book unpacked and not yet zipped is held there,
and none is unpacked while less than the lane's reserve is left - the full
:data:`RAM_RESERVE` on a big machine, a share of the RAM on a machine that has
less of it.

Under -v the lane says each page's road as the manifest lists it - which side
it was sorted onto, and why the card declined it, from the page's own run -
and what each trim verdict was reached on: the page's run's figures for a trim
it measured, the encoder's own words for a page it found blank, and the
CPU's figures for a trim the CPU decided. A page the trim found blank has no
encode to wait for: its manifest line says so, and the book moves on without it.

The run's model work - the crop review before a book is sorted, the empty-page
check and chapter search after it is encoded - shares the card with the lane,
and every switch between the two reloads the model, about 18 s each time,
against a few seconds of encoding per book. So the two take the card in turns
of their own. The model is given it (:meth:`Lane.model_turn`) once the card
has nothing queued or running and every book handed over to be prepared has
been measured for its crop review - on the card, before the model takes it -
and keeps it until nothing asks it and no book whose crop review will is still
being prepared (:meth:`Lane.preparing`);
meanwhile the card takes no chunk, and books are unpacked as far as RAM
allows rather than only until the card has its queue's worth. On a machine
with RAM to spare the model is loaded about once for the reviews of every
book and once for the checks after; with less, once per batch that fits.
None of this is done where the model is not on this machine's card, or the
settings say it fits there beside the encoder (``llmVramGB``): the two then
work at once. The crop review's measuring on the card (:meth:`Lane.card_turn`) is part of
the card's turn; a book that comes while the model has the card is measured
on the CPU instead.
"""

from __future__ import annotations

import collections
import contextlib
import functools
import json
import os
import shutil
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from medialib.lib import (
    av1gpu,
    errorlog,
    hostmem,
    imagegray,
    ramscratch,
    runlog,
    safety,
    toolcapture,
)

__all__ = ["READY", "MANIFEST", "Lane"]

# What a per-book run leaves in its lane folder: the manifest it appended a line
# to per page, and READY once it has exited - before then the manifest may
# still grow.
MANIFEST = "manifest"
READY = "ready"

# Pages a call, in megapixels: what a fresh call takes at most. Far below
# av1gpu.CHUNK_MEGAPIXELS, because a book is only finished once its LAST page is
# out of the card, and every page waiting for that is a page in RAM.
CHUNK_MEGAPIXELS = 3000

# Calls at once: the second hides the first one's start-up and draining tail.
CALLS = 2

# Work waiting, below which the run unpacks another book: chunks for the card,
# pages per encoder for the CPU.
QUEUED_CHUNKS = 2
QUEUED_PER_ENCODER = 2

# RAM kept free of unpacked books: what the encoders themselves need - an
# ImageMagick AVIF encode of a large page takes a few GB - and room for the
# book being unpacked. The ceiling the lane asks for on a big machine; on a
# machine with less RAM it is scaled to a quarter of what the machine has, so
# a small machine is never asked to keep free more than it can ever have
# (which is what left it unpacking nothing at all).
RAM_RESERVE = 16 * 1024 ** 3

# The divisor that scales the reserve down on a machine with less RAM than it:
# the reserve becomes a share of the machine's RAM - a quarter - which is
# always less than the RAM that is realistically free, so a book can be
# unpacked.
RAM_RESERVE_SHARE = 4

# The CPU's encodes run below the sorting that feeds the card: with every core
# taken by encoders, the next books' pages were sorted - and the card fed -
# only as fast as the scheduler's fair share let them, and the card sat idle
# between chunks.
NICE = ["nice", "-n", "10"] if shutil.which("nice") else []

_POLL_SECONDS = 0.2


def _written(path: str) -> bool:
    """Whether an encode left a file with something in it at <path>."""
    try:
        return bool(path) and os.path.getsize(path) > 0
    except OSError:
        return False


def _unwritten(path: str) -> str:
    """Why an encode that exited 0 still failed, or "" when it did not."""
    return "" if _written(path) else "exited 0 but wrote no image"


class _Book:
    def __init__(self, folder: str, item) -> None:
        self.folder = folder
        self.item = item
        self.outstanding = 0
        # How far into its manifest the lane has read, and whether its run
        # has exited, after which the manifest is complete.
        self.read = 0
        self.ready = False


class Lane:
    """The lane for one run. <encoder> is av1gpu, or "" to encode every page
    on the CPU. <finish> is called with a book's item, on a thread of the
    lane's, once all its pages have outputs; <cpu_jobs> is how many CPU
    encodes run at once. <trim> are the encoder's options for the pages whose
    trim the card decides, and <resolve> is handed such a page's manifest line
    when the CPU takes it instead: it answers the ImageMagick call that trims
    and encodes it, or None for a blank page, and the verdict ("trimmed",
    "converted" or "blank") with the figures it was reached on, which the run
    says under -v. <name_of> answers a book's display name from its item, for
    those lines. <encoded>, when given, is called with a book's item the
    moment its last page has an output, before the book waits for a <finish>
    thread. <turns> False is a model that runs beside the card - not
    on it, or fitting beside the encoder - and the model's turns are not
    taken at all."""

    def __init__(self, encoder: str, root: str, quality: int, preset: str,
                 chroma: str, finish, cpu_jobs: int, log, trim=(),
                 resolve=None, name_of=None, turns: bool = True,
                 encoded=None) -> None:
        self.encoder = encoder
        self.turns = turns
        self.trim = list(trim)
        self.resolve = resolve
        self.name_of = name_of or str
        self.root = root
        self.quality = quality
        self.preset = preset
        self.chroma = chroma
        self.finish = finish
        self.encoded = encoded
        self.log = log
        self.cpu_jobs = max(1, cpu_jobs)
        self.budget = CHUNK_MEGAPIXELS * 1_000_000
        self.room = threading.Condition()
        # The machine's total RAM, read once from /proc/meminfo; 0 when it
        # cannot be read, which leaves the full reserve in force.
        self._total_ram = 0
        self.expected: dict[str, _Book] = {}
        self.dropped: list[_Book] = []
        self.pending: list = []
        self.pending_pixels = 0
        self.cpu_queue: collections.deque = collections.deque()
        # The card's pages whose colour is still to be measured, before they
        # are pending: those waiting, and whether a call has some now.
        self.undecided: list = []
        self.undecided_pixels = 0
        self.deciding = False
        self.running = 0
        # The model's turn: how many are asking it, and how many wait to; and
        # the card's work outside the chunks (the crop review's measuring).
        self.models_active = 0
        self.models_waiting = 0
        self.side_jobs = 0
        # Whether the model has the card: from when it was first given it
        # until nothing asks it and no book that will is still being
        # prepared (:meth:`preparing`). Meanwhile the card takes no chunk,
        # and books are unpacked as far as RAM allows.
        self.model_phase = False
        self.ahead = 0
        # The books handed over and not yet measured for their crop review:
        # the model's turn waits for them, so that they are measured on the
        # card rather than on the CPU once it has begun.
        self.unmeasured = 0
        self.closing = False
        self.broken = not encoder
        # A lane thread ended by an exception: what it held - a chunk
        # running, a book still expected - would otherwise be waited for
        # forever, so every wait gives up on it, and the books it held are
        # not finished.
        self.failed = False
        # What the closing report says.
        self.calls = 0
        self.pages = 0
        self.pixels = 0
        self.cpu_pages = 0
        self.cpu_pixels = 0
        self.fallbacks = 0
        # The pages whose trim was decided here, on either side, by what it
        # decided: what convert-images could only count as converted.
        self.trimmed = 0
        self.blank = 0
        # The pages whose last encode wrote nothing, by book folder: what the
        # run says is missing from that book when it packs it.
        self.missing: dict[str, int] = {}
        self.busy = 0.0
        self._busy_since = 0.0
        # The CPU's the same way: wall time while any of its encoders works.
        self.cpu_busy = 0.0
        self._cpu_running = 0
        self._cpu_busy_since = 0.0
        self.finishers = ThreadPoolExecutor(max_workers=2)
        targets = [("lane-watch", self._watch)]
        if encoder:
            targets += [("lane-gray", self._decide_gray)]
            targets += [("lane-gpu-%d" % n, self._feed) for n in range(CALLS)]
        targets += [("lane-cpu-%d" % n, self._encode)
                    for n in range(self.cpu_jobs)]
        self.threads = [threading.Thread(target=self._guarded, args=(target,),
                                         daemon=True, name=name)
                        for name, target in targets]
        for thread in self.threads:
            thread.start()

    # --- what the run says of a page, under -v -----------------------------
    def _page_name(self, entry) -> str:
        """The page as its run knew it - the name the lines say it by."""
        page = entry.get("page") or entry.get("output", "")
        return os.path.basename(page)

    def _road_lines(self, book: _Book, entry) -> list:
        """What the run says of a page the manifest lists: which side it was
        sorted onto and why the card declined it - and the trim its run
        measured, when the line carries one. A page the trim found blank went
        to no side: its line is its note alone."""
        book_name = self.name_of(book.item)
        page = self._page_name(entry)
        lines = []
        if entry.get("blank"):
            if entry.get("note"):
                lines.append("%s: %s - %s" % (book_name, page,
                                              entry["note"]))
            return lines
        if "input" in entry and not self.broken:
            lines.append("%s: %s - to the card - %.1f MP"
                         % (book_name, page, entry.get("pixels", 0) / 1e6))
        else:
            why = entry.get("why", "")
            lines.append("%s: %s - to the CPU - %s" % (book_name, page, why)
                         if why else "%s: %s - to the CPU" % (book_name,
                                                              page))
        if entry.get("note"):
            lines.append("%s: %s - %s" % (book_name, page, entry["note"]))
        return lines

    def _say_colour(self, book: _Book, entry: dict) -> None:
        """Whether an encoded page went out in greys, and what that was judged
        on. Said before the page is counted done: the book is packaged, and its
        pages gone, as soon as the last one is."""
        if "judged" in entry and runlog.tells_details():
            runlog.detail("%s: %s - %s" % (
                self.name_of(book.item), self._page_name(entry),
                imagegray.went_out(imagegray.Verdict(*entry["judged"]),
                                   entry["output"])))

    def _card_blank_line(self, book: _Book, entry, reason: str) -> str:
        """A page the encoder's own trim found blank: dropped with what the
        encoder said it found blank about it, the page's own words."""
        line = ("%s: %s - the card dropped it blank"
                % (self.name_of(book.item), self._page_name(entry)))
        if reason:
            line += ": %s" % reason
        return line

    # --- the run's side ---------------------------------------------------
    def folder(self) -> str:
        """A new lane folder for one book."""
        return tempfile.mkdtemp(prefix="book_", dir=self.root)

    def expect(self, folder: str, item) -> None:
        """Wait for the book in <folder> to be READY; <item> is what <finish>
        is handed once it is done."""
        with self.room:
            self.expected[folder] = _Book(folder, item)

    @contextlib.contextmanager
    def model_turn(self):
        """The model's turn on the card: once the card has nothing queued or
        running and every book handed over has been measured, or at once
        while the model has it already. No wait once the card has failed or
        the run is stopping, nor where the model takes no turns."""
        if not self.turns:
            yield
            return
        with self.room:
            self.models_waiting += 1
            try:
                while (not self.model_phase and not safety.abort_requested()
                       and not self.failed and not self.broken
                       and (self.pending or self._undecided_left()
                            or self.running or self.side_jobs
                            or self.unmeasured)):
                    self.room.wait(_POLL_SECONDS)
            finally:
                self.models_waiting -= 1
            self.model_phase = True
            self.models_active += 1
        try:
            yield
        finally:
            with self.room:
                self.models_active -= 1
                self._end_model_phase()

    def preparing(self) -> None:
        """A book is handed over to be prepared, and its crop review will ask
        the model: the model's turn waits for it until :meth:`measured`, and
        once begun lasts until :meth:`prepared`, so that the review joins it
        rather than starting the next."""
        with self.room:
            self.ahead += 1
            self.unmeasured += 1

    def measured(self) -> None:
        """That book is measured, on the card or the CPU."""
        with self.room:
            self.unmeasured -= 1
            self.room.notify_all()

    def prepared(self) -> None:
        """That book is prepared."""
        with self.room:
            self.ahead -= 1
            self._end_model_phase()

    def _end_model_phase(self) -> None:
        """The card's turn again, once nothing asks the model and no book
        that will is being prepared. Called under the lock."""
        if (self.model_phase and not self.models_active
                and not self.models_waiting and not self.ahead):
            self.model_phase = False
        self.room.notify_all()

    @contextlib.contextmanager
    def card_turn(self):
        """Card work outside the lane's chunks, as part of the card's turn:
        yields True, or False - without waiting - while the model has the
        card, for the caller to do the work on the CPU."""
        with self.room:
            free = not self.broken and not (self.turns and self.model_phase)
            if free:
                self.side_jobs += 1
        try:
            yield free
        finally:
            if free:
                with self.room:
                    self.side_jobs -= 1
                    self.room.notify_all()

    def wait_for_room(self) -> str:
        """Until another book is worth unpacking - the card short of work, or
        the CPU once the card has failed, and RAM to hold it - and which side
        it is for: "gpu" or "cpu". "" once the run is stopping."""
        with self.room:
            while not safety.abort_requested() and not self.failed:
                side = self._short_side()
                if side:
                    return side
                self.room.wait(_POLL_SECONDS)
        return ""

    def has_room(self) -> bool:
        """Whether another book is worth unpacking now, without waiting."""
        with self.room:
            return bool(self._short_side())

    def _short_side(self) -> str:
        """The side short of work while there is RAM for a book, or "".
        Called under the lock. While the card works, a book is unpacked for
        it alone: the CPU's encoders do not take the card's pages, so a book
        unpacked because they are idle would only wait in RAM. While the
        model has the card, books are unpacked as far as RAM allows: each one
        whose crop review joins the model's turn is a reload of the model
        saved, and the card takes their pages all at once afterwards."""
        gpu = (not self.broken
               and (self.model_phase
                    or self.pending_pixels + self.undecided_pixels
                    < QUEUED_CHUNKS * self.budget))
        cpu = (self.broken
               and len(self.cpu_queue) < QUEUED_PER_ENCODER * self.cpu_jobs)
        if (gpu or cpu) and self._ram_free() > self._ram_reserve():
            return "gpu" if gpu else "cpu"
        return ""

    def _ram_free(self) -> int:
        """What is left for another book: the RAM the kernel says is
        available, and what this user can still write to the scratch
        filesystem, whichever is less. Both are read afresh - other programs
        use the machine too."""
        free = ramscratch.free_bytes(self.root)
        available = hostmem.available_ram_bytes()
        if available:
            free = min(free, available)
        return free

    def _total_ram_bytes(self) -> int:
        """The machine's total RAM, read once; 0 when it cannot be read."""
        if self._total_ram:
            return self._total_ram
        self._total_ram = hostmem.total_ram_bytes()
        return self._total_ram

    def _ram_reserve(self) -> int:
        """The headroom the lane keeps free of unpacked books, on THIS machine:
        the full reserve, or a share of the RAM when the machine has less of
        it - a machine that cannot keep the full reserve free cannot wait for
        it, and would unpack nothing at all."""
        total = self._total_ram_bytes()
        if not total:
            return RAM_RESERVE
        return min(RAM_RESERVE, total // RAM_RESERVE_SHARE)

    def close(self) -> None:
        """No more books: every one still expected is collected, both sides
        drained, and each book finished, before this returns. A book whose run
        never said it was ready had its worker fail, which the queue has
        already reported; its pages are dropped with it."""
        with self.room:
            self.closing = True
            self.room.notify_all()
        for thread in self.threads:
            thread.join()
        self.finishers.shutdown(wait=True)
        for book in self.dropped:
            shutil.rmtree(book.folder, ignore_errors=True)

    def _guarded(self, target) -> None:
        """Run a lane thread's <target>; should it raise, say so and mark the
        lane failed, so that no other thread waits for what it held."""
        try:
            target()
        except Exception as error:
            self.log("WARNING: the lane's %s stopped: %r - books it held are "
                     "not finished." % (threading.current_thread().name,
                                        error))
            with self.room:
                self.failed = True
                self.room.notify_all()

    # --- collecting ready books --------------------------------------------
    def _watch(self) -> None:
        while True:
            with self.room:
                closing = self.closing
                waiting = list(self.expected.values())
            for book in waiting:
                self._collect(book)
            if closing:
                with self.room:
                    self.dropped = list(self.expected.values())
                    self.expected.clear()
                    self.room.notify_all()
                return
            time.sleep(_POLL_SECONDS)

    def _collect(self, book: _Book) -> None:
        """The pages <book>'s run has listed since the last look, queued at
        once rather than when the run exits: a book of several hundred pages
        takes its sorters tens of seconds, and the card sat idle for them.
        Only whole lines are taken - the run may be writing the next one.
        READY is looked for first, so the read after it sees every line."""
        ready = os.path.exists(os.path.join(book.folder, READY))
        entries = []
        try:
            with open(os.path.join(book.folder, MANIFEST), "rb") as handle:
                handle.seek(book.read)
                text = handle.read()
            whole = text[:text.rfind(b"\n") + 1]
            book.read += len(whole)
            entries = [json.loads(line) for line in whole.splitlines()
                       if line.strip()]
        except (OSError, ValueError):
            pass
        lines = []
        with self.room:
            book.outstanding += len(entries)
            for entry in entries:
                if entry.get("blank"):
                    # The trim found it blank: no encode is coming for it, so
                    # it is done the moment it is listed.
                    self._page_done(book)
                elif "input" in entry and "cpuGray" in entry \
                        and not self.broken:
                    self.undecided.append((book, entry))
                    self.undecided_pixels += entry["pixels"]
                elif "input" in entry and not self.broken:
                    self.pending.append((book, entry))
                    self.pending_pixels += entry["pixels"]
                else:
                    self.cpu_queue.append((book, entry))
                lines.extend(self._road_lines(book, entry))
            if ready:
                del self.expected[book.folder]
                book.ready = True
            done = ready and book.outstanding == 0
            self.room.notify_all()
        for line in lines:
            runlog.detail(line)
        if done:
            self._finished(book)

    # --- greyscale or colour ------------------------------------------------
    def _undecided_left(self) -> bool:
        """Whether pages are still to come from :meth:`_decide_gray`. Called
        under the lock."""
        return bool(self.undecided) or self.deciding

    @staticmethod
    def _settle_gray(entry: dict, verdict: imagegray.Verdict) -> None:
        """The answer to a page listed undecided (``"cpuGray"``): the
        ImageMagick call that fits it stays, and the card is told of a
        greyscale one."""
        argv = entry.pop("cpuGray")
        if verdict.gray:
            entry["grayscale"] = True
            entry["cpu"] = argv
        entry["judged"] = list(verdict)

    def _decide_gray(self) -> None:
        """Settle the undecided pages, those waiting in one call of at most
        a chunk's pixels, and queue them for their encode. Part of the card's
        turn: none is measured while the model has the card."""
        while True:
            with self.room:
                while not self.undecided or self.model_phase:
                    if (safety.abort_requested() or self.failed or self.broken
                            or (self.closing and not self.expected
                                and not self.undecided)):
                        return
                    self.room.wait(_POLL_SECONDS)
                if safety.abort_requested() or self.failed:
                    return
                taken: list = []
                pixels = 0
                while self.undecided and (
                        not taken or pixels
                        + self.undecided[0][1]["pixels"] <= self.budget):
                    taken.append(self.undecided.pop(0))
                    pixels += taken[-1][1]["pixels"]
                self.deciding = True
            started = time.time()
            try:
                measured = av1gpu.identify_chroma(
                    self.encoder, [entry["input"] for _book, entry in taken])
            except Exception as error:
                self.log("WARNING: the card could not measure the pages' "
                         "colour: %s" % error)
                measured = {}
            on_cpu = [entry for _book, entry in taken
                      if imagegray.from_identify(
                          measured.get(entry["input"])) is None]
            if not safety.abort_requested():
                with ThreadPoolExecutor(self.cpu_jobs) as pool:
                    verdicts = list(pool.map(
                        lambda path, told: imagegray.judge(path, "auto", told),
                        [entry["input"] for _book, entry in taken],
                        [measured.get(entry["input"])
                         for _book, entry in taken]))
                for (_book, entry), verdict in zip(taken, verdicts,
                                                   strict=True):
                    self._settle_gray(entry, verdict)
            runlog.detail(
                "greyscale check: %d page(s) in %.1f s, %d of them on the CPU"
                % (len(taken), time.time() - started, len(on_cpu)))
            with self.room:
                self.deciding = False
                self.undecided_pixels -= pixels
                if self.broken:
                    self.cpu_queue.extend(taken)
                else:
                    self.pending.extend(taken)
                    self.pending_pixels += pixels
                self.room.notify_all()

    # --- the card -----------------------------------------------------------
    def _take(self):
        """The next chunk, or None once there is no more for the card. Waits
        while there is nothing worth a call."""
        with self.room:
            while True:
                if safety.abort_requested() or self.broken or self.failed:
                    return None
                if self.pending and not self.model_phase and (
                        self.running == 0
                        or self.pending_pixels >= self.budget
                        or self.closing):
                    break
                if self.closing and not self.pending and not self.expected \
                        and not self._undecided_left():
                    return None
                self.room.wait(_POLL_SECONDS)
            # One call is given one set of options, so a chunk is either the
            # pages the card trims or the others - all of that kind that are
            # waiting, not just those in a row: under -A the pages the crop
            # review recropped are among the others, and a call ended at each
            # of them made calls of a page or two, each paying the encoder's
            # start-up.
            chunk: list = []
            left: list = []
            filled = 0
            first = self.pending[0][1]
            key = (bool(first.get("trim")), bool(first.get("grayscale")))
            for book, entry in self.pending:
                entry_key = (bool(entry.get("trim")),
                             bool(entry.get("grayscale")))
                if entry_key == key and (
                        not chunk or filled + entry["pixels"] <= self.budget):
                    chunk.append((book, entry))
                    filled += entry["pixels"]
                else:
                    left.append((book, entry))
            self.pending = left
            self.pending_pixels -= filled
            if self.running == 0:
                self._busy_since = time.time()
            self.running += 1
            self.room.notify_all()
            return chunk

    def _feed(self) -> None:
        while True:
            chunk = self._take()
            if chunk is None:
                break
            items = [(entry["input"], entry["output"], entry.get("crop", ""),
                      entry.get("maxSize", "")) for _book, entry in chunk]
            report: dict = {}
            workdir = ""
            scratch_full = False
            # A call that raises - the encoder cannot be started, its inputs
            # cannot be linked, the scratch disk is full - is one that wrote
            # nothing and failed: its pages go to the CPU like any other's.
            # Were the exception to end this thread, the chunk would stay
            # running forever and close() would wait on it forever.
            try:
                workdir = tempfile.mkdtemp(prefix="av1gpu_", dir=self.root)
                extra = list(self.trim) if chunk[0][1].get("trim") else []
                if chunk[0][1].get("grayscale"):
                    extra += ["--colorspace", "Gray"]
                written, status = av1gpu.encode_chunk(
                    self.encoder, items, workdir, self.quality, self.preset,
                    chroma=self.chroma,
                    extra=extra,
                    report=report)
            except Exception as error:
                self.log("WARNING: %s could not be run: %s"
                         % (self.encoder, error))
                written, status, report = [], 1, {}
                scratch_full = "disk-full" in (
                    errorlog.crash_kind(error),
                    errorlog.notable_key(str(error)))
            finally:
                if workdir:
                    shutil.rmtree(workdir, ignore_errors=True)
            runlog.detail(
                "card call: %d page(s), %.0f MP in %.1f s, after %.1f s "
                "waiting for the GPU" % (
                    len(chunk),
                    sum(entry["pixels"] for _book, entry in chunk) / 1e6,
                    report.get("seconds", 0.0), report.get("waited", 0.0)))
            # Images encoded and then not written say the scratch is full, not
            # that the card cannot encode: it keeps the run's other pages.
            scratch_full = scratch_full or bool(report.get("write_failures"))
            done = set(written)
            for index in written:
                self._say_colour(*chunk[index])
            blank = set(report.get("blank", ()))
            blank_lines = report.get("blank_lines", {})
            finished = []
            lines = []
            with self.room:
                self.calls += 1
                if (not written and status > 0 and not scratch_full
                        and not self.broken):
                    self.broken = True
                    self.log("WARNING: %s could not encode (exit status %d) - "
                             "the rest of this run is encoded on the CPU."
                             % (self.encoder, status))
                if self.broken:
                    self.cpu_queue.extend(self.pending)
                    self.pending, self.pending_pixels = [], 0
                    self.cpu_queue.extend(self.undecided)
                    self.undecided_pixels -= sum(
                        entry["pixels"] for _book, entry in self.undecided)
                    self.undecided = []
                self.trimmed += report.get("trimmed", 0)
                for index, (book, entry) in enumerate(chunk):
                    if index in done or index in blank:
                        if index in done:
                            self.pages += 1
                            self.pixels += entry["pixels"]
                        else:
                            self.blank += 1
                            lines.append(self._card_blank_line(
                                book, entry, blank_lines.get(index, "")))
                        if self._page_done(book):
                            finished.append(book)
                    else:
                        self.fallbacks += 1
                        self.cpu_queue.appendleft((book, entry))
                self.running -= 1
                if self.running == 0:
                    self.busy += time.time() - self._busy_since
                self.room.notify_all()
            for line in lines:
                runlog.detail(line)
            for book in finished:
                self._finished(book)

    # --- the CPU ------------------------------------------------------------
    def _next_for_cpu(self):
        """A page for a CPU encoder - never one of the card's while the card
        still has it - or None once nothing is left that could come to the
        CPU."""
        with self.room:
            while True:
                if safety.abort_requested():
                    return None
                if self.cpu_queue:
                    return self.cpu_queue.popleft()
                if self.closing and (self.failed or (
                        not self.expected and not self.pending
                        and not self._undecided_left()
                        and self.running == 0)):
                    return None
                self.room.wait(_POLL_SECONDS)

    def _encode(self) -> None:
        while True:
            taken = self._next_for_cpu()
            if taken is None:
                break
            book, entry = taken
            if "cpuGray" in entry:
                self._settle_gray(entry, imagegray.judge_on_cpu(entry["input"]))
            argv, verdict, note = entry.get("cpu"), "", ""
            if entry.get("trim") and self.resolve is not None:
                try:
                    argv, verdict, note = self.resolve(entry)
                except Exception as error:
                    self.log("WARNING: could not decide the trim of %s: %s"
                             % (entry.get("output", "a page"), error))
                    argv, verdict, note = [], "", ""
            if note:
                runlog.detail("%s: %s - %s"
                              % (self.name_of(book.item),
                                 self._page_name(entry), note))
            if argv is None:
                with self.room:
                    self.blank += 1
                    last = self._page_done(book)
                    self.room.notify_all()
                if last:
                    self._finished(book)
                continue
            # A page that fails here is missing from its book, so the failure
            # is replayed and kept, named by the book it was unpacked from.
            page = entry.get("output") or (argv[-1] if argv else "")
            source = errorlog.origin_of(page) if page else ""
            with self.room:
                if self._cpu_running == 0:
                    self._cpu_busy_since = time.time()
                self._cpu_running += 1
            ok = False
            try:
                if argv:
                    ok = toolcapture.run(
                        NICE + argv, label=os.path.basename(source or page),
                        tool=os.path.basename(argv[0]),
                        verify=functools.partial(_unwritten, page)).ok
                else:
                    self.log("WARNING: no CPU encode listed for %s"
                             % (page or "a page"))
            except Exception as error:
                self.log("WARNING: could not encode %s: %s"
                         % (page or "a page", error))
            if ok:
                self._say_colour(book, entry)
            with self.room:
                self._cpu_running -= 1
                if self._cpu_running == 0:
                    self.cpu_busy += time.time() - self._cpu_busy_since
                if not ok and not safety.abort_requested():
                    self.missing[book.folder] = \
                        self.missing.get(book.folder, 0) + 1
                elif verdict == "trimmed":
                    self.trimmed += 1
                self.cpu_pages += 1
                self.cpu_pixels += entry.get("pixels", 0)
                last = self._page_done(book)
                self.room.notify_all()
            if last:
                self._finished(book)
        # Whatever an abort left waiting is not encoded, but its book still
        # has its folders to give back.
        with self.room:
            left = list(self.cpu_queue) + self.pending + self.undecided
            self.cpu_queue.clear()
            self.undecided, self.undecided_pixels = [], 0
            self.pending, self.pending_pixels = [], 0
            finished = [book for book, _entry in left if self._page_done(book)]
        for book in finished:
            self._finished(book)

    # --- books ----------------------------------------------------------------
    def _page_done(self, book: _Book) -> bool:
        """One page of <book> has an output; whether it was the last - which
        it cannot be while the book's run may still list more. Called under
        the lock."""
        book.outstanding -= 1
        return book.ready and book.outstanding == 0

    def _finished(self, book: _Book) -> None:
        shutil.rmtree(book.folder, ignore_errors=True)
        if self.encoded is not None:
            self.encoded(book.item)
        self.finishers.submit(self.finish, book.item)
