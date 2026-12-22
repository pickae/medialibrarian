"""The one queue every request to a website goes through: a request waits only
for the site it is going to, never for another.

How far apart a site is asked is the site's own, and one table says it for
every site: the shipped ``medialib/config/sitepaces.tsv``, or the user's copy
the :data:`TABLE_VARIABLE` setting names (:func:`pace_of`). Some sites are a
lot more liberal than others - an API with a stated rate, an image server made
to hand out pictures, a volunteer's server with no rate at all - and a site
the table has no row for takes its "*" row. The gap is a few seconds with some
jitter either side, drawn afresh for every request, so a run over a library
reads like somebody clicking through the site rather than a metronome. An API
that publishes its rate is given no jitter: spacing each call evenly at the
limit IS the rate.

What a pacer is measured against is not its own last request but the SITE's -
the host of the address asked, "www." left off - as the queue has it. The
queue holds only the sites asked within the last :data:`RETAIN` seconds, so it
stays a handful of rows however long a run goes; a site that is not in it is
asked at once. Two sources that ask the same site share its gap, and a source
that asks one site after another - a catalogue, then the image server it
points at - waits for neither: they are different sites.

The queue is shared by everything on the machine that asks the web: the
threads of a run, its worker processes, and other runs started beside it. It
is a small SQLite file in the cache home (:func:`settings.cache_home`), which
every process locks for the moment it takes to read and move a site's slot -
never for the wait itself, so a thread waiting on one site does not hold up a
thread asking another. A request RESERVES its slot - the later of now and the
site's last request plus the gap - and then sleeps until it, so three threads
asking one site get three slots one gap apart and go in turn. Where the file
cannot be used, the queue is this process's own, and says so once.

What the code does not send itself is still worth knowing about: a language
model's harness fetching pages for it is told of no queue, and asks when its
model decides to. The harness's fetches are :func:`record` ed as they are
reported, so a request the code sends right after one waits out the gap from
it.

A site that complains - "429 Too Many Requests", a 503 - is left alone
(:func:`complained`; a curl's outcome is read by :func:`heard`): for as long
as it asked, or for :data:`FIRST_REST`, and :data:`REST_GROWTH` times longer
each time it complains again after that rest, up to :data:`LONGEST_REST`. An
answer from it (:func:`answered`) starts the count over. The rest is in the
queue, so every thread, worker and run on the machine keeps to it, and so do
the pages a language model's session may fetch (:mod:`llmharness`). A request
to a resting site waits the rest out where that is under :data:`PATIENCE`;
otherwise :meth:`Pacer.wait` raises :class:`SiteResting`, and its caller goes
on without that site as it would had it not answered.

Code that knows its requests ahead - a list of feeds, of pages - can order
them so that no site's turn comes round before its gap has (:func:`interleave`),
and code that can pick its next request asks how long each site would make it
wait (:meth:`Pacer.ready_in`).
"""

from __future__ import annotations

import os
import random
import re
import sqlite3
import subprocess
import threading
import time
import urllib.parse
from collections.abc import Callable, Iterable, Sequence
from typing import NamedTuple, TypeVar

__all__ = ["RETAIN", "DEFAULT_PACE", "FILE_VARIABLE", "TABLE_VARIABLE", "Pace", "Pacer",
           "host_of", "pace_of", "read_table", "table_path", "record",
           "rest", "complained", "answered", "heard", "resting", "SiteResting",
           "FIRST_REST", "REST_GROWTH", "LONGEST_REST", "PATIENCE",
           "interleave", "use", "use_memory", "forget"]

# How long a site's last request is remembered: longer than any gap a site is
# given, so a site leaves the queue only once no request to it can still be
# waiting on it.
RETAIN = 600.0

# How long a site that complains without saying for how long is left alone the
# first time, how many times longer each time after, and the longest that gets.
# A quota that is spent for the day is so asked once an hour.
FIRST_REST = 30.0
REST_GROWTH = 4.0
LONGEST_REST = 3600.0

# The longest rest a site is believed about, whatever it asks for.
_LONGEST_ASKED = 86400.0

# How long after a rest a site's next complaint still counts as the same
# trouble, and is answered with a longer one.
_REST_MEMORY = 7200.0

# The longest rest a request waits out rather than being given up.
PATIENCE = 60.0

# The answers that ask for fewer requests.
_COMPLAINTS = (429, 503)

_FILE_NAME = "webqueue.sqlite"

# Where the queue's file is kept instead of the cache home, when set: the test
# suite gives each case a file of its own, so the commands it starts neither
# wait on the machine's real requests nor on another case's.
FILE_VARIABLE = "WEBQUEUE_FILE"

# The setting naming a table of sites' paces of the user's own, and the table
# that ships (medialib/config/sitepaces.tsv).
TABLE_VARIABLE = "sitePacesTable"
TABLE_NAME = "sitepaces.tsv"

T = TypeVar("T")


def host_of(url: str) -> str:
    """The site ``url`` asks: its host, lower case, without a leading "www."
    - www.example.org and example.org are one server's to answer. A bare
    name without a scheme is taken as the host itself; anything else with no
    "//" in it - ``ytsearch5:...`` - names no site, and is ""."""
    text = (url or "").strip()
    if "//" not in text and ":" in text:
        return ""
    host = urllib.parse.urlsplit(text if "//" in text else "//" + text
                                 ).hostname or ""
    host = host.lower().rstrip(".")
    return host[4:] if host.startswith("www.") else host


class SiteResting(OSError):
    """A request was not sent: its site complained of too many, and is left
    alone for longer than a request waits."""

    def __init__(self, host: str, seconds: float) -> None:
        super().__init__("%s asked for fewer requests: it is left alone for "
                         "another %d seconds" % (host, seconds))
        self.host = host
        self.seconds = seconds


# --- where the queue is kept ----------------------------------------------------

class _Rest(NamedTuple):
    """A site left alone: how often it has complained in a row, and until
    when."""
    times: int
    until: float


def _after_complaint(known: _Rest | None, now: float, asked: float) -> _Rest:
    """The rest of a site that complained at ``now``, asking for ``asked``
    seconds (0 where it did not say). One that comes while the site is already
    resting is of a request sent before, and does not count again."""
    asked = min(max(asked, 0.0), _LONGEST_ASKED)
    if known is not None and now < known.until:
        return known._replace(until=max(known.until, now + asked))
    if known is None or now > known.until + _REST_MEMORY:
        return _Rest(1, now + (asked or FIRST_REST))
    # No further than the longest: the power of a long count overflows.
    grown = FIRST_REST * REST_GROWTH ** min(known.times, 10)
    return _Rest(known.times + 1, now + max(asked, min(grown, LONGEST_REST)))


class _Memory:
    """The queue in this process alone."""

    def __init__(self) -> None:
        self._last: dict[str, float] = {}
        self._rests: dict[str, _Rest] = {}
        self._lock = threading.Lock()

    def reserve(self, host: str, gap: float, now: float) -> float:
        with self._lock:
            self._prune(now)
            last = self._last.get(host)
            slot = now if last is None else max(now, last + gap)
            self._last[host] = slot
            return slot

    def note(self, host: str, at: float) -> None:
        with self._lock:
            self._prune(at)
            self._last[host] = max(self._last.get(host, at), at)

    def last(self, host: str, now: float) -> float | None:
        with self._lock:
            self._prune(now)
            return self._last.get(host)

    def complain(self, host: str, asked: float, now: float) -> _Rest:
        with self._lock:
            rest = _after_complaint(self._rests.get(host), now, asked)
            self._rests[host] = rest
            return rest

    def answer(self, host: str, now: float) -> None:
        with self._lock:
            known = self._rests.get(host)
            if known is not None and now >= known.until:
                del self._rests[host]

    def rests(self) -> dict[str, _Rest]:
        with self._lock:
            return dict(self._rests)

    def _prune(self, now: float) -> None:
        for host, last in list(self._last.items()):
            if not now - RETAIN <= last <= now + RETAIN:
                del self._last[host]


class _File:
    """The queue in a SQLite file every process on the machine opens."""

    def __init__(self, path: str) -> None:
        self.path = path
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with self._open() as db:
            db.execute("CREATE TABLE IF NOT EXISTS hosts "
                       "(host TEXT PRIMARY KEY, last REAL NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS rests (host TEXT PRIMARY "
                       "KEY, count INTEGER NOT NULL, until REAL NOT NULL)")

    def _open(self) -> _Closing:
        # A connection a call: the threads of a run each make their own, and
        # one costs nothing next to the request it paces.
        return _Closing(sqlite3.connect(self.path, timeout=60,
                                        isolation_level=None))

    def _locked(self, work: Callable[[sqlite3.Connection], T]) -> T:
        with self._open() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                result = work(db)
            except BaseException:
                db.execute("ROLLBACK")
                raise
            db.execute("COMMIT")
            return result

    @staticmethod
    def _prune(db: sqlite3.Connection, now: float) -> None:
        db.execute("DELETE FROM hosts WHERE last < ? OR last > ?",
                   (now - RETAIN, now + RETAIN))

    @staticmethod
    def _read(db: sqlite3.Connection, host: str) -> float | None:
        row = db.execute("SELECT last FROM hosts WHERE host = ?",
                         (host,)).fetchone()
        return None if row is None else float(row[0])

    def reserve(self, host: str, gap: float, now: float) -> float:
        def work(db: sqlite3.Connection) -> float:
            self._prune(db, now)
            last = self._read(db, host)
            slot = now if last is None else max(now, last + gap)
            db.execute("INSERT OR REPLACE INTO hosts VALUES (?, ?)",
                       (host, slot))
            return slot
        return self._locked(work)

    def note(self, host: str, at: float) -> None:
        def work(db: sqlite3.Connection) -> None:
            self._prune(db, at)
            last = self._read(db, host)
            db.execute("INSERT OR REPLACE INTO hosts VALUES (?, ?)",
                       (host, at if last is None else max(last, at)))
        self._locked(work)

    def last(self, host: str, now: float) -> float | None:
        def work(db: sqlite3.Connection) -> float | None:
            self._prune(db, now)
            return self._read(db, host)
        return self._locked(work)


    def complain(self, host: str, asked: float, now: float) -> _Rest:
        def work(db: sqlite3.Connection) -> _Rest:
            db.execute("DELETE FROM rests WHERE until < ?",
                       (now - _REST_MEMORY,))
            row = db.execute("SELECT count, until FROM rests WHERE host = ?",
                             (host,)).fetchone()
            rest = _after_complaint(_Rest(*row) if row else None, now, asked)
            db.execute("INSERT OR REPLACE INTO rests VALUES (?, ?, ?)",
                       (host, *rest))
            return rest
        return self._locked(work)

    def answer(self, host: str, now: float) -> None:
        # Read before anything is locked: nearly every answer is from a site
        # that never complained.
        if host in self.rests():
            self._locked(lambda db: db.execute(
                "DELETE FROM rests WHERE host = ? AND until <= ?",
                (host, now)))

    def rests(self) -> dict[str, _Rest]:
        with self._open() as db:
            return {str(host): _Rest(int(count), float(until))
                    for host, count, until
                    in db.execute("SELECT host, count, until FROM rests")}


class _Closing:
    """A connection that is closed, not only committed, at the end of its
    ``with``: sqlite3's own context manager leaves it open."""

    def __init__(self, db: sqlite3.Connection) -> None:
        self.db = db

    def __enter__(self) -> sqlite3.Connection:
        return self.db

    def __exit__(self, *_exc) -> None:
        self.db.close()


_STORE: _Memory | _File | None = None
_STORE_LOCK = threading.Lock()


def _store():
    global _STORE
    with _STORE_LOCK:
        if _STORE is None:
            _STORE = _open_default()
        return _STORE


def _open_default():
    from medialib.lib import settings
    path = (os.environ.get(FILE_VARIABLE, "").strip()
            or os.path.join(settings.cache_home(), _FILE_NAME))
    try:
        return _File(path)
    except (OSError, sqlite3.Error) as error:
        from medialib.lib import runlog
        runlog.warn("the request queue %s cannot be used (%s): requests are "
                    "spaced within this run only, not against other runs"
                    % (path, error))
        return _Memory()


def _guarded(work: Callable[[_Memory | _File], T]) -> T:
    """``work`` done to the queue: against the file, or against this
    process's own queue once the file fails - a locked or vanished file is no
    reason to stop asking the web."""
    global _STORE
    try:
        return work(_store())
    except (OSError, sqlite3.Error) as error:
        with _STORE_LOCK:
            if isinstance(_STORE, _File):
                from medialib.lib import runlog
                runlog.warn("the request queue %s failed (%s): requests are "
                            "spaced within this run only from here on"
                            % (_STORE.path, error))
                _STORE = _Memory()
        return work(_store())


def use(path: str) -> None:
    """Keep the queue in the SQLite file at ``path`` from here on."""
    global _STORE
    with _STORE_LOCK:
        _STORE = _File(path)


def use_memory() -> None:
    """Keep the queue in this process alone, empty, from here on: for a test,
    which must neither wait on the machine's real requests nor add to them."""
    global _STORE
    with _STORE_LOCK:
        _STORE = _Memory()


def forget() -> None:
    """Empty the queue, where it is this process's own; a shared file is left
    to the other processes using it. For a test."""
    with _STORE_LOCK:
        if isinstance(_STORE, _Memory):
            _STORE._last.clear()
            _STORE._rests.clear()


# --- asking ---------------------------------------------------------------------

def record(url: str, at: float | None = None) -> None:
    """Count a request someone else sent - a language model's harness, which
    asks of its own accord - as the site's last, so the code's next request to
    it waits out its gap from there."""
    host = host_of(url)
    if not host:
        return
    when = time.time() if at is None else at
    _guarded(lambda store: store.note(host, when))


def rest(url: str, seconds: float) -> None:
    """Leave the site of ``url`` alone for ``seconds``, as it asked: no run on
    the machine asks it sooner. :data:`RETAIN` is the longest it is held."""
    now = time.time()
    record(url, now + min(max(seconds, 0.0), RETAIN - 1))


def complained(url: str, asked: float = 0.0, *, why: str = "",
               at: float | None = None) -> float:
    """Leave the site of ``url`` alone, which answered that it is asked too
    much: for ``asked`` seconds where it said (its Retry-After), else for a
    rest that grows with each complaint in a row. How long that is, said once
    a rest; ``why`` is the answer it gave."""
    host = host_of(url)
    if not host:
        return 0.0
    now = time.time() if at is None else at
    before = _guarded(lambda store: store.rests()).get(host)
    rest = _guarded(lambda store: store.complain(host, asked, now))
    if before is None or rest.times != before.times:
        from medialib.lib import runlog
        runlog.log("    %s asks for fewer requests%s: not asked for %s"
                   % (host, " (%s)" % why if why else "",
                      "%.0f seconds" % (rest.until - now)))
    return rest.until - now


def answered(url: str, *, at: float | None = None) -> None:
    """The site of ``url`` answered: its next complaint is a first one. An
    answer that comes while it rests is to a request sent before, and changes
    nothing."""
    host = host_of(url)
    if host:
        now = time.time() if at is None else at
        _guarded(lambda store: store.answer(host, now))


# What curl -f says of an answer that is an error.
_CURL_ERROR = re.compile(rb"returned error: (\d{3})")


class NoAnswer(Exception):
    """A site was asked and nothing came back: no network, a timeout, a server
    error, a site left alone. Not the same as an answer of nothing - the
    question is still open, and a later run may ask it again."""


def not_there(done: subprocess.CompletedProcess) -> bool:
    """Whether a finished ``curl -fS`` was told the thing asked for does not
    exist, which is an answer."""
    found = _CURL_ERROR.search(done.stderr or b"")
    return bool(found and int(found.group(1)) in (404, 410))


def heard(url: str, done: subprocess.CompletedProcess) -> None:
    """What the site of ``url`` answered a finished ``curl -fS`` whose error
    output was kept: a complaint, an answer, or - no network, a page that is
    not there - neither."""
    if done.returncode == 0:
        answered(url)
        return
    found = _CURL_ERROR.search(done.stderr or b"")
    if found and int(found.group(1)) in _COMPLAINTS:
        complained(url, why="HTTP %s" % found.group(1).decode("ascii"))


def resting(*, at: float | None = None) -> dict[str, float]:
    """The sites being left alone, and for how many more seconds each."""
    now = time.time() if at is None else at
    return {host: rest.until - now for host, rest
            in _guarded(lambda store: store.rests()).items()
            if rest.until > now}


class Pace(NamedTuple):
    """How far apart requests to one site go: ``gap`` seconds, made longer or
    shorter by up to ``jitter``."""
    gap: float
    jitter: float = 0.0


# The pace of a site the table has no row for, nor a "*" row: the table's own
# "*" row as it ships.
DEFAULT_PACE = Pace(2.0, 0.5)

_PACES: dict[str, tuple[float, dict[str, Pace]]] = {}
_PACES_LOCK = threading.Lock()


def table_path() -> str:
    """The table of sites' paces a run reads: the setting's, else the
    shipped one."""
    named = os.environ.get(TABLE_VARIABLE, "").strip()
    if named:
        return named
    from medialib import commands
    return os.path.join(commands.config_dir(), TABLE_NAME)


def read_table(path: str) -> dict[str, Pace]:
    """The rows of the table at ``path``, by site. A row that cannot be read
    is said and skipped, and a table that cannot be read at all is none: the
    pace of every site is then :data:`DEFAULT_PACE`, and a run still asks the
    web."""
    from medialib.lib import runlog
    paces: dict[str, Pace] = {}
    try:
        with open(path, encoding="utf-8") as handle:
            lines = handle.read().splitlines()
    except OSError as error:
        runlog.warn("the table of sites' paces cannot be read (%s): every "
                    "site is asked %s seconds apart" % (error,
                                                        DEFAULT_PACE.gap))
        return paces
    for number, line in enumerate(lines, start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        fields = [field.strip() for field in line.split("\t")]
        problem = ""
        if len(fields) != 3:
            problem = "%d columns, not 3" % len(fields)
        else:
            site = "*" if fields[0] == "*" else host_of(fields[0])
            try:
                gap, jitter = float(fields[1]), float(fields[2])
            except ValueError:
                gap = jitter = -1.0
            if not site:
                problem = "no site"
            elif gap < 0 or jitter < 0:
                problem = "the gap and the jitter are not numbers of seconds"
            elif jitter > gap:
                problem = "a jitter of %s is more than the gap" % fields[2]
            elif gap > RETAIN:
                problem = "a gap of more than %d seconds" % RETAIN
        if problem:
            runlog.warn("%s line %d skipped: %s" % (path, number, problem))
            continue
        paces[site] = Pace(gap, jitter)
    return paces


def _table() -> dict[str, Pace]:
    """The table in force, read again whenever its file changes."""
    path = table_path()
    try:
        changed = os.path.getmtime(path)
    except OSError:
        changed = -1.0
    with _PACES_LOCK:
        known = _PACES.get(path)
        if known is not None and known[0] == changed:
            return known[1]
    paces = read_table(path)
    with _PACES_LOCK:
        _PACES[path] = (changed, paces)
    return paces


def pace_of(url: str) -> Pace:
    """The pace of the site ``url`` asks: its own row, else the row of the
    nearest site above it, else the "*" row, else :data:`DEFAULT_PACE`."""
    host = host_of(url)
    paces = _table()
    while host:
        if host in paces:
            return paces[host]
        host = host.partition(".")[2]
    return paces.get("*", DEFAULT_PACE)


class Pacer:
    """One source's requests: never closer to their site's last request than
    the site's pace (:func:`pace_of`) - or, where ``seconds`` is given,
    ``seconds`` plus or minus up to ``jitter``, whichever site is asked.

    ``now`` and ``sleep`` are the clock and ``draw`` the dice, so a test waits
    for nothing and knows the gap it will be given. Left out, they are
    :func:`time.time` - the one clock every process agrees on - :func:`time.sleep`
    and :func:`random.uniform`, looked up at each request rather than when the
    pacer is made.
    """

    def __init__(self, seconds: float | None = None, jitter: float = 0.0, *,
                 now: Callable[[], float] | None = None,
                 sleep: Callable[[float], None] | None = None,
                 draw: Callable[[float, float], float] | None = None
                 ) -> None:
        self.fixed = None if seconds is None else Pace(
            seconds, min(jitter, seconds))
        self.now = now
        self.sleep = sleep
        self.draw = draw

    def pace(self, url: str) -> Pace:
        """The pace a request to ``url`` is held to."""
        return self.fixed if self.fixed is not None else pace_of(url)

    def _gap(self, url: str) -> float:
        pace = self.pace(url)
        if not pace.jitter:
            return pace.gap
        return pace.gap + (self.draw or random.uniform)(-pace.jitter,
                                                        pace.jitter)

    def wait(self, url: str) -> None:
        """Hold a request to ``url`` back until its site's gap has run out,
        and count it as sent. A site nobody asked lately is asked at once.
        SiteResting, and nothing counted, for one that complained and is left
        alone for longer than :data:`PATIENCE`."""
        host = host_of(url)
        if not host:
            return
        now = self.now or time.time
        gap = self._gap(url)
        started = now()
        rest = resting(at=started).get(host, 0.0)
        if rest > PATIENCE:
            raise SiteResting(host, rest)
        slot = _guarded(lambda store: store.reserve(host, gap, started + rest))
        waiting = slot - now()
        if waiting > 0:
            (self.sleep or time.sleep)(waiting)

    def ready_in(self, url: str) -> float:
        """How many seconds a request to ``url`` would wait now, at its pace
        without the jitter, or for its site's rest to end; 0 for a site it may
        ask at once. Nothing is reserved."""
        host = host_of(url)
        if not host:
            return 0.0
        now = (self.now or time.time)()
        last = _guarded(lambda store: store.last(host, now))
        gap = self.pace(url).gap
        rest = resting(at=now).get(host, 0.0)
        return rest if last is None else max(rest, last + gap - now)


def interleave(items: Iterable[T], url_of: Callable[[T], str]) -> list[T]:
    """``items`` reordered so that each site's requests are spread evenly over
    the whole run instead of bunched: while one site's gap runs out, the
    others are being asked. Each site's own items keep their order, and so do
    sites with as many items as each other.

    Item ``k`` of a site with ``n`` is placed at ``(k + 1/2) / n`` of the way
    through, so the site with the most items - the one the run's length hangs
    on - is asked from the first item to the last and never left to finish on
    its own."""
    listed: Sequence[T] = list(items)
    by_host: dict[str, list[int]] = {}
    for index, item in enumerate(listed):
        by_host.setdefault(host_of(url_of(item)), []).append(index)
    placed = []
    for indexes in by_host.values():
        count = len(indexes)
        for k, index in enumerate(indexes):
            placed.append(((k + 0.5) / count, index))
    placed.sort()
    return [listed[index] for _place, index in placed]
