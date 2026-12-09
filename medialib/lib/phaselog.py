"""What a run says of its phases.

A command that works in phases - ingest-movies, ingest-series, the sweeps
they share, clean-folder-structure - says of each one which of four
situations it is in, and says them differently:

========== ============================================ ========= ==========
Status     When                                         default   ``-v``
========== ============================================ ========= ==========
OFF        left out: omitted (``-o``), or never opted   -         said
           in to by its option or setting
MISSING    chosen, but a tool or key it needs is not    said      said
           there
IDLE       chosen and able, and nothing to do           said      said
WORK       chosen, able, and something to do            said      said, and
                                                                  its end too
========== ============================================ ========= ==========

So a default run names only the phases that did something, or that could
not and should have. ``-v`` names every one, the ones left out among them,
and the end of each that worked with how long it took.

Whether a phase has anything to do is asked of it in one of two ways. A phase
that knows its work before it starts - the split films it found, the remuxes
it was handed - says so: ``Phase(name, work=films)``, and none is IDLE at
once. A phase that only finds out as it walks the library is *lazy*:
``Phase(name)`` holds its line back until the phase first says something on
the console, or changes a file through :mod:`medialib.lib.safety` or tells
:func:`worked` so; it is said then, in front of that line. A lazy phase that
ends having done neither is IDLE, and is said so at its end.

The holding back is per thread: a line another thread says while a phase is
open is not the phase's. A thread a phase starts for its own work takes the
phase on with :func:`adopt` - the worker pool's producer does - and work a
phase hands to worker processes is declared up front, not left to the lazy
line.
"""

from __future__ import annotations

import enum
import sys
import threading
import time
from collections.abc import Callable, Sized

from medialib.lib import runlog

__all__ = ["Status", "Phase", "omitted", "not_opted_in", "missing", "idle",
           "worked", "open_phases", "adopt"]


class Status(enum.Enum):
    """Which of the four situations a phase is in."""

    OFF = "off"
    MISSING = "missing"
    IDLE = "nothing to do"
    WORK = "work"


# This thread's open phases, outermost first.
_OPEN = threading.local()


def _stack() -> list:
    stack = getattr(_OPEN, "stack", None)
    if stack is None:
        stack = _OPEN.stack = []
    return stack


def _line(name: str, situation: str = "") -> str:
    return "Phase: " + name + (" - " + situation if situation else "")


def _say(text: str, log: Callable) -> None:
    """A phase line of this module's own, which is not work of any phase:
    runlog's call back for it is ignored."""
    _OPEN.saying = True
    try:
        log(text)
    finally:
        _OPEN.saying = False


def _verbose_only(text: str, log: Callable) -> None:
    """A line only ``-v`` says: through the caller's ``log`` when it does, so
    the line lands where the phase's others do, and into a verbose info log
    when it does not."""
    if runlog.verbosity() >= runlog.VERBOSE:
        _say(text, log)
    else:
        runlog.keep(text, runlog.VERBOSE)


def omitted(name: str, how: str, log: Callable = runlog.log) -> Status:
    """A phase the run was told to leave out - ``how`` is the option or
    setting that said so, ``-o junk`` - said only under ``-v``."""
    _verbose_only(_line(name, "OMITTED (%s)" % how), log)
    return Status.OFF


def not_opted_in(name: str, how: str, log: Callable = runlog.log) -> Status:
    """A phase that runs only when asked for and was not - ``how`` is what
    would have asked for it, ``-x`` - said only under ``-v``."""
    _verbose_only(_line(name, "not opted in (%s)" % how), log)
    return Status.OFF


def missing(name: str, what: str, log: Callable = runlog.log) -> Status:
    """A phase the run chose and cannot do: ``what`` says what it lacks,
    "curl is not installed". Said at every verbosity but ``-q``."""
    _say(_line(name, "SKIPPED (%s)" % what), log)
    return Status.MISSING


def idle(name: str, log: Callable = runlog.log) -> Status:
    """A phase the run chose and could do, with nothing to do."""
    _say(_line(name, Status.IDLE.value), log)
    return Status.IDLE


def worked() -> None:
    """The phase open on this thread has done something, though it said
    nothing: its line is said now, if it was being held back."""
    _announce_open()


def open_phases() -> list:
    """The phases open on this thread, for a thread it starts to
    :func:`adopt`."""
    return list(_stack())


def adopt(phases: list) -> None:
    """``phases`` - another thread's :func:`open_phases` - made this thread's
    too: what a thread a phase starts to do its work calls first, so the lines
    it says are the phase's."""
    _OPEN.stack = list(phases)


def _announce_open() -> None:
    """Every phase open on this thread has work: the ones held back are said,
    outermost first. What runlog calls before each console line."""
    if getattr(_OPEN, "saying", False):
        return
    for phase in _stack():
        phase._has_work()


class Phase:
    """One phase, as a ``with`` block around its work.

    ``work`` is what the phase has to do when it knows before it starts: a
    count, a list of items, or a bool. Nothing to do makes it IDLE at once;
    the block still runs, and should find nothing. Left out, the phase is
    lazy: see the module's account.

    ``log`` is where its lines go - the command's own ``log``, or a dry run's
    result line.
    """

    def __init__(self, name: str, work: int | bool | Sized | None = None,
                 log: Callable = runlog.log) -> None:
        self.name = name
        self.log = log
        if work is None:
            self._known: bool | None = None
        elif isinstance(work, (bool, int)):
            self._known = bool(work)
        else:
            self._known = len(work) > 0
        self.status = Status.WORK if self._known else Status.IDLE
        self._said = False
        self._closed = False
        self._started = 0.0

    def __enter__(self) -> Phase:
        self._started = time.monotonic()
        if self._known is False:
            idle(self.name, self.log)
            self._said = True
            return self
        if self._known:
            # Work inside a phase is that phase's work too.
            _announce_open()
        _stack().append(self)
        if self._known or runlog.verbosity() >= runlog.VERBOSE:
            # Under -v the line is said at once, lazy or not: the end says
            # whether there was anything to do.
            self._say()
        if self._known:
            self.status = Status.WORK
        return self

    def __exit__(self, kind, _value, _traceback) -> None:
        self._closed = True
        stack = _stack()
        if self in stack:
            stack.remove(self)
        if kind is not None or self._known is False:
            return
        if self.status is not Status.WORK:
            self.status = Status.IDLE
            _say(_line(self.name, Status.IDLE.value), self.log)
            return
        _verbose_only(_line(self.name, "done in %s"
                            % _seconds(time.monotonic() - self._started)),
                      self.log)

    def start(self) -> Phase:
        """The phase begun where no ``with`` block can hold it."""
        return self.__enter__()

    def end(self, failed: bool = False) -> None:
        """A phase begun with :meth:`start` ended, in a ``finally`` or not.
        Cut short - ``failed``, or an exception on its way out - it ends
        without a word."""
        kind = sys.exc_info()[0]
        if kind is None and failed:
            kind = SystemExit
        self.__exit__(kind, None, None)

    def _say(self) -> None:
        if not self._said:
            self._said = True
            _say(_line(self.name), self.log)

    def _has_work(self) -> None:
        # A thread that adopted the phase may outlive it.
        if self._closed:
            return
        self.status = Status.WORK
        self._say()


def _seconds(seconds: float) -> str:
    if seconds < 60:
        return "%.1fs" % seconds
    minutes, rest = divmod(int(seconds), 60)
    if minutes < 60:
        return "%dm%02ds" % (minutes, rest)
    hours, minutes = divmod(minutes, 60)
    return "%dh%02dm%02ds" % (hours, minutes, rest)


runlog.BEFORE_LINE.append(_announce_open)
