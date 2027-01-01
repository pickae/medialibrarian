"""The run's console: one per run, shared by every thread and worker of it.

A run prints from many places at once - its own thread, threads beside it,
worker processes - and keeps a status row pinned under what scrolls past. The
:class:`Console` is what all of them print through:

- its LOCK serialises the writers across processes (``flock`` on a file in the
  console's directory) and threads (a lock per directory in each process), so
  a line never lands on the end of another or of the row;
- its COUNTERS are small files beside the lock, bumped under it, so a position
  in the queue is the same number whichever worker prints it;
- its ROW is drawn under the same lock, erased for every line and drawn again
  under it, until its render returns a :class:`LastWord`: that one is left
  where it is drawn, and no process draws the row after it;
- its BLOCKS keep a film's lines together. Work names what it is about with
  :func:`about` - the item, and the lane it runs in when several kinds of work
  run at once. On a terminal a lane's lines about one item are held and
  written as one block when the item is done, and what each lane is doing is
  the row's to say; off a terminal, or under ``-v``, each line is written as
  it comes and names its lane and item in front instead.

A Console is the run's (`medialib/lib/runcontext.py`) and is pickled to the
workers with it. What travels is the directory and the row's render; a worker
draws against the row geometry its parent settled, which travels with the run.
"""

import contextlib
import os
import re
import sys
import threading
import time

from medialib.lib import formatting, runcontext, runlog, statusline

__all__ = ["Console", "LaneRow", "LastWord", "PhaseRow", "Progress", "about",
           "active", "current", "hide_active", "progress", "relay", "subject",
           "tracking", "write"]


# One lock per console directory in this process, with how deep the thread
# holding it is: the file lock is taken by the outermost hold only, because a
# second flock on a fresh descriptor of the same file would wait on the first.
_LOCKS: dict = {}
_LOCKS_GUARD = threading.Lock()

# What the work on each thread is about: a stack of [item, lane, held], where
# held is the list of lines kept back for the block an entry opened, or None.
_ABOUT = threading.local()

# The leader runlog writes in front of a line, which the lane and item go after.
_LEADER = re.compile(r"(==> |\[\d\d:\d\d:\d\d\] )?")


class _DirectoryLock:
    def __init__(self) -> None:
        self.guard = threading.RLock()
        self.depth = 0
        self.fd = -1


def _lock_for(directory: str) -> _DirectoryLock:
    with _LOCKS_GUARD:
        lock = _LOCKS.get(directory)
        if lock is None:
            lock = _LOCKS[directory] = _DirectoryLock()
        return lock


def active() -> "Console | None":
    """The console this process writes its lines through, or None."""
    return runcontext.current().console


def current() -> "Console":
    """The run's console in this process, made and made active the first time
    it is asked for when nothing has made one yet."""
    console = runcontext.current().console
    return console if console is not None else Console().activate()


def hide_active() -> None:
    """Take down the row of this process's console, if it shows one: what a
    run's cleanup calls on every way out."""
    console = runcontext.current().console
    if console is not None:
        console.hide()


def relay():
    """What a child command's lines are to go through (``commands.run_command``)
    while this run has a row pinned, else None: written past it, they would land
    on the end of the row."""
    console = runcontext.current().console
    return console.write if console is not None and console.pinned else None


def write(text: str) -> None:
    """``text`` on stderr, through the run's console when it has one."""
    console = runcontext.current().console
    if console is None:
        sys.stderr.write(text)
        sys.stderr.flush()
    else:
        console.write(text)


class LastWord(str):
    """What a render returns when what the row reports on is over: drawn once
    more, and left standing with later lines under it."""


# The counter that says, to every process of the run, that the row is over.
_ROW_OVER = "row-over"


class Console:
    """One run's console. ``directory`` holds its lock and counters; "" is a
    console no other process shares, locked within this one only."""

    def __init__(self, directory: str = "", render=None) -> None:
        self.directory = directory
        self.render = render
        # Whether a row is pinned: a worker erases it for its lines whether or
        # not it can draw it again.
        self.pinned = False
        self._init_local()

    def _init_local(self) -> None:
        self._over = False
        self._local_render = None
        self._refresher: threading.Thread | None = None
        self._stop: threading.Event | None = None

    def __getstate__(self) -> dict:
        return {"directory": self.directory, "render": self.render,
                "pinned": self.pinned}

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self._init_local()

    @property
    def geometry(self) -> tuple:
        """``(row, cols, interval)`` the row is drawn against: the run's, which
        a worker is handed with the rest of it."""
        return statusline.status_geometry()

    # --- the lock ------------------------------------------------------------

    @property
    def lock_path(self) -> str:
        return os.path.join(self.directory, "lock") if self.directory else ""

    @contextlib.contextmanager
    def locked(self):
        """The console to this thread alone for the block, across every
        process of the run. Re-entrant; the file lock is a no-op where flock
        is not in play."""
        lock = _lock_for(self.directory)
        with lock.guard:
            lock.depth += 1
            try:
                if lock.depth == 1 and self.directory and runlog.have_flock():
                    lock.fd = self._take_file_lock()
                yield
            finally:
                lock.depth -= 1
                if lock.depth == 0 and lock.fd >= 0:
                    os.close(lock.fd)
                    lock.fd = -1

    def _take_file_lock(self) -> int:
        import fcntl

        try:
            fd = os.open(self.lock_path, os.O_RDWR | os.O_CREAT, 0o644)
        except OSError:
            return -1
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
        except OSError:
            pass
        return fd

    # --- the counters --------------------------------------------------------

    def _counter(self, name: str) -> str:
        return os.path.join(self.directory, name)

    def value(self, name: str) -> int:
        """A counter's value; one nobody has bumped, or one caught mid-rewrite,
        reads as 0."""
        if not self.directory:
            return 0
        try:
            with open(self._counter(name)) as handle:
                return int(handle.read().strip() or 0)
        except (OSError, ValueError):
            return 0

    def set(self, name: str, value: int) -> None:
        with self.locked(), open(self._counter(name), "w") as handle:
            handle.write("%d\n" % value)

    def count(self, name: str = "position", amount: int = 1) -> int:
        """Add ``amount`` to a counter and return what it now holds."""
        with self.locked():
            value = self.value(name) + amount
            self.set(name, value)
        return value

    # --- lines ---------------------------------------------------------------

    def write(self, text: str, out=None) -> None:
        """``text`` on rows of its own: the row erased first and drawn again
        under it, all under the console's lock."""
        out = sys.stderr if out is None else out
        # A held look-ahead stream buffers this thread's lines for later; do
        # not erase or repin the live row into its buffer.
        if getattr(out, "holding", lambda: False)():
            out.write(text)
            return
        with self.locked():
            self._erase()
            out.write(text)
            out.flush()
            self._repin()

    def counted(self, line: str, total=None, name: str = "position",
                always: bool = False, after: str = "") -> int:
        """Bump the position and print ``line`` behind its "[n/total] ",
        both under one hold of the lock so the numbers come out in order.
        ``always`` is a line said whatever the verbosity - a failure's - and
        ``after`` is written under it, as it is."""
        with self.locked():
            number = self.count(name)
            text = "%s%s\n%s" % (runlog.counted_prefix(number, total), line,
                                 after)
            self.say(text, always)
        return number

    def say(self, text: str, always: bool = False) -> None:
        """``text`` as :func:`runlog.say` says it, through this console:
        left out under -q unless ``always``."""
        if always:
            self.emit(text)
            runlog.keep(text, runlog.QUIET)
            return
        needs = runlog.needed(text)
        if runlog.verbosity() >= needs:
            self.emit(text)
        runlog.keep(text, needs)

    def emit(self, text: str) -> None:
        """A line of runlog's for the console: held for its item's block, or
        written now with its lane and item in front, or simply written."""
        entry = _lane_entry(getattr(_ABOUT, "stack", None))
        if entry is None:
            self.write(text)
            return
        if self._blocks():
            entry[2].append(text)
            return
        self.write(_prefixed(text, entry))

    def _blocks(self) -> bool:
        return bool(self.geometry[0]) and runlog.verbosity() < runlog.VERBOSE

    # --- the row -------------------------------------------------------------

    def _row(self) -> bool:
        return bool(self.geometry[0]) and runlog.verbosity() >= runlog.NORMAL

    def _erase(self) -> None:
        if self.pinned and self._row():
            sys.stderr.write("\r\033[K")

    def _draw(self, text: str) -> None:
        if runlog.verbosity() < runlog.NORMAL:
            return
        if self.geometry[0]:
            width = self.geometry[1] - statusline.STATUS_ROW_MARGIN
            sys.stderr.write("\r%s\033[K%s" % (
                text[:width], "\n" if isinstance(text, LastWord) else ""))
        else:
            sys.stderr.write("%s\n" % text)
        sys.stderr.flush()

    def _row_over(self) -> bool:
        return self._over or self.value(_ROW_OVER) > 0

    def _set_row_over(self, over: bool) -> None:
        self._over = over
        if self.directory and over != (self.value(_ROW_OVER) > 0):
            self.set(_ROW_OVER, int(over))

    def _redraw(self) -> None:
        """The row as its render has it now. Called with the lock held."""
        render = self._local_render or self.render
        if render is None or self._row_over():
            return
        text = render()
        if text is None:
            return
        self._draw(text)
        if isinstance(text, LastWord):
            self._set_row_over(True)

    def _repin(self) -> None:
        if self.pinned and self._row():
            self._redraw()

    def tick(self) -> None:
        """One refresh of the row, under the lock."""
        with self.locked():
            self._redraw()

    def activate(self) -> "Console":
        """Make this the console this process writes its lines through."""
        runcontext.current().console = self
        return self

    def show(self, render=None, travels: bool = True) -> None:
        """Pin the row ``render`` draws, and keep it fresh on a thread of this
        process. ``travels`` False is a render that cannot be pickled - one
        over this process's memory - and a worker then leaves the row to the
        refresher rather than drawing it."""
        self.hide()
        if render is not None:
            if travels:
                self.render = render
            else:
                self._local_render = render
        self._set_row_over(False)
        self.pinned = True
        self.activate()
        self.tick()
        interval = self.geometry[2]
        stop = threading.Event()

        def refresh() -> None:
            while not stop.wait(interval):
                self.tick()

        self._stop = stop
        self._refresher = threading.Thread(target=refresh, daemon=True,
                                           name="console-row")
        self._refresher.start()

    def hide(self) -> None:
        """Stop the refresher and leave the row behind as its last word,
        lines below it written plainly. Safe when no row is shown."""
        if self._refresher is None:
            return
        if self._stop is not None:
            self._stop.set()
        self._refresher.join()
        with self.locked():
            self._refresher = None
            self._stop = None
            self.render = None
            self._local_render = None
            self.pinned = False
            if self._row() and not self._row_over():
                sys.stderr.write("\n")
                sys.stderr.flush()


def _lane_entry(stack):
    """The outermost entry on the stack that has a lane, or None."""
    for entry in stack or ():
        if entry[1]:
            return entry
    return None


def _name(item: str) -> str:
    """An item as a line names it: a film by its file's stem."""
    base = os.path.basename(os.path.normpath(str(item)))
    stem, extension = os.path.splitext(base)
    return stem if extension else base


def _prefixed(text: str, entry) -> str:
    item, lane = entry[0], entry[1]
    match = _LEADER.match(text)
    lead = match.group(0) if match else ""
    named = "[%s] %s: " % (lane, _name(item)) if item else "[%s] " % lane
    return lead + named + text[len(lead):]


def subject() -> tuple:
    """The (item, lane) the work on this thread is about, innermost first;
    ("", "") when nothing has said."""
    stack = getattr(_ABOUT, "stack", None)
    return (stack[-1][0], stack[-1][1]) if stack else ("", "")


@contextlib.contextmanager
def about(item: str, lane: str = ""):
    """The lines logged on this thread inside the block are about ``item``,
    worked on in ``lane``. Under a lane, on a terminal, they are written as
    one block when the outermost lane's block ends - an exception included.

    The entry is taken off the stack it was put on, by identity: a generator
    that holds the block across its yields may be closed on another thread.
    """
    stack = getattr(_ABOUT, "stack", None)
    if stack is None:
        stack = _ABOUT.stack = []
    entry: list = [item, lane,
                   [] if lane and _lane_entry(stack) is None else None]
    stack.append(entry)
    try:
        yield
    finally:
        for index in range(len(stack) - 1, -1, -1):
            if stack[index] is entry:
                del stack[index]
                break
        if entry[2]:
            write("".join(entry[2]))


class LaneRow:
    """The row of a run whose lanes run side by side: each lane's progress,
    ``opus 12/40 · whisper 3/7 · remux 2 · subs 18/40``. A lane shows once it
    has a count, and as ``done/total`` once it knows its total. Bumped from
    any thread of the process that draws it."""

    def __init__(self, lanes: tuple) -> None:
        self._order = tuple(lanes)
        self._done: dict = {}
        self._total: dict = {}
        self._guard = threading.Lock()

    def total(self, lane: str, total: int | None = None, add: int = 0) -> None:
        with self._guard:
            if total is not None:
                self._total[lane] = total
            if add:
                self._total[lane] = self._total.get(lane, 0) + add
            self._done.setdefault(lane, 0)

    def done(self, lane: str, amount: int = 1) -> None:
        with self._guard:
            self._done[lane] = self._done.get(lane, 0) + amount

    def render(self) -> str | None:
        with self._guard:
            parts = []
            for lane in self._order:
                if lane not in self._done:
                    continue
                if lane in self._total:
                    parts.append("%s %d/%d" % (lane, self._done[lane],
                                               self._total[lane]))
                else:
                    parts.append("%s %d" % (lane, self._done[lane]))
        return "  " + " · ".join(parts) if parts else None


class Progress:
    """Thread-safe phase and item progress for one unit of work.

    The base class is a no-op so library modules can call :func:`progress`
    unconditionally while commands attach a concrete tracker with
    :func:`tracking`.
    """

    def phase(self, label: str, total: int = 0, *, detail: str = "") -> None:
        """Announce a new phase ``label`` with an optional ``total`` count."""

    def advance(self, by: int = 1) -> None:
        """Record ``by`` completed items in the current phase."""

    def update(self, done: int, total: int) -> None:
        """Set the current phase's ``done`` and ``total`` counts directly."""


_NOOP_PROGRESS = Progress()
_PROGRESS = threading.local()


def progress() -> Progress:
    """The :class:`Progress` active on this thread, or a no-op."""
    stack = getattr(_PROGRESS, "stack", None)
    return stack[-1] if stack else _NOOP_PROGRESS


@contextlib.contextmanager
def tracking(reporter: Progress):
    """Make ``reporter`` the active :class:`Progress` on this thread."""
    stack = getattr(_PROGRESS, "stack", None)
    if stack is None:
        stack = _PROGRESS.stack = []
    stack.append(reporter)
    try:
        yield reporter
    finally:
        for index in range(len(stack) - 1, -1, -1):
            if stack[index] is reporter:
                del stack[index]
                break


class _ActiveItem:
    def __init__(self, number: int, name: str) -> None:
        self.number = number
        self.name = name
        self.phase = ""
        self.done = 0
        self.total = 0


class _ItemProgress(Progress):
    def __init__(self, row: "PhaseRow", item: _ActiveItem) -> None:
        self._row = row
        self._item = item

    def phase(self, label: str, total: int = 0, *, detail: str = "") -> None:
        with self._row._guard:
            self._item.phase = label
            self._item.done = 0
            self._item.total = total
        runlog.log("%s: %s%s" % (
            self._item.name, label, " (%s)" % detail if detail else ""))

    def advance(self, by: int = 1) -> None:
        with self._row._guard:
            self._item.done += by

    def update(self, done: int, total: int) -> None:
        with self._row._guard:
            self._item.done = done
            self._item.total = total


class PhaseRow:
    """The row of a run whose items each move through phases, one or several
    at once: ``  ocr 1/5: elapsed 02:30  [2] transcribing 8/20``.

    Each item enters :meth:`item`, which announces its phases through
    :func:`runlog.log` and keeps its current phase and count on the row.
    """

    def __init__(self, label: str, total: int) -> None:
        self._label = label
        self._total = total
        self._started = int(time.time())
        self._guard = threading.Lock()
        self._next = 0
        self._completed = 0
        self._active: dict[int, _ActiveItem] = {}

    @contextlib.contextmanager
    def item(self, name: str):
        """Track one item: yields its 1-based position in the run."""
        with self._guard:
            self._next += 1
            number = self._next
            active_item = _ActiveItem(number, name)
            self._active[number] = active_item
        try:
            with tracking(_ItemProgress(self, active_item)):
                yield number
        finally:
            with self._guard:
                self._active.pop(number, None)
                self._completed += 1

    def render(self) -> str | None:
        with self._guard:
            if not self._active and self._completed == 0:
                return None
            completed = self._completed
            active_items = [(one.number, one.phase, one.done, one.total)
                            for one in self._active.values()]
        elapsed = max(0, int(time.time()) - self._started)
        parts = []
        for number, phase, done, total in active_items:
            if not phase:
                continue
            if total > 0:
                parts.append("[%d] %s %d/%d" % (number, phase, done, total))
            else:
                parts.append("[%d] %s" % (number, phase))
        tail = ("  " + "  ".join(parts)) if parts else ""
        return "  %s %d/%d: elapsed %s%s" % (
            self._label, completed, self._total,
            formatting.fmt_clock(elapsed), tail)


