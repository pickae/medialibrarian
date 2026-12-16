"""Whose turn it is on this machine's GPU: whisper's, or the language model's.

The card holds one of them at a time, and either fills it. Everything that
uses it for one of the two holds a CLAIM of that kind while it does:

- every request to a model served from this machine, and the start of its
  server (:meth:`medialib.lib.llmclient.Llm.ask`,
  :class:`medialib.lib.modelserver.Server`);
- every whisper process (:func:`medialib.lib.whisper.on_card`), which refuses
  to be started on the card without one (:func:`require`).

Claims of one kind run side by side; the other kind waits. A whisper claim
that does not say what it takes has the card alone: it is what the plan for
the rest is measured in. A model stays on
the card after its last request, so whisper's turn begins with the card being
cleared, once no other command is using the model
(:func:`medialib.lib.modelserver.whispers_turn`).

A claim is a file in one directory of this user's on this machine - not of the
run, and not of the process: the card is the machine's, so a worker, a command
run inside another and a second run started in another terminal all see the
same claims. One whose process is gone counts for nothing.

Whisper goes first. A model has to be loaded again after it, so alternating
one by one would spend the time on loading; a model request that has waited
:data:`PATIENCE_SECONDS` goes before any whisper run that has not started, so
a long transcription cannot keep it out for ever.

Claims are only held around the work itself and never around one another: a
thread that holds one and asks for its kind again goes on at once, and asking
for the other kind is an error, as it would wait for itself.

With :data:`MODEL_GB_VARIABLE` set, the two run side by side where both fit on
the card. Without an NVIDIA card there is nothing to share, and no claim waits.
"""

from __future__ import annotations

import contextlib
import itertools
import json
import os
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Iterator

from medialib.lib import settings

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]

__all__ = ["WHISPER", "MODEL", "DIRECTORY_VARIABLE", "MODEL_GB_VARIABLE",
           "TurnAborted", "claim", "held", "require", "wanted", "card_mib",
           "free_mib", "model_mib", "budget_mib", "nvidia_smi", "records",
           "keep_record", "process_stamp", "is_running"]

WHISPER = "whisper"
MODEL = "model"

# Where the claims are kept, for a test; :func:`_directory` otherwise.
DIRECTORY_VARIABLE = "MEDIALIB_GPU_DIRECTORY"

# The setting for the GPU memory the model needs, in GB.
MODEL_GB_VARIABLE = "llmVramGB"

# The card's memory that neither of the two is given where both are to fit:
# the desktop's, in MiB.
DESKTOP_MIB = 2048

# How long a model request waits behind whisper runs that have not started.
PATIENCE_SECONDS = 600

# How often a waiting claim looks again.
POLL_SECONDS = 0.5

# Within one process: an flock is per open file, and the listing is shared.
_THREADS = threading.Lock()
_COUNTER = itertools.count()
_mine = threading.local()


class TurnAborted(Exception):
    """The run was told to stop while a claim was waiting for its turn."""


# --- the card --------------------------------------------------------------------

def nvidia_smi(args) -> str:
    """nvidia-smi's stdout for these arguments, or ``""`` when the tool is
    absent."""
    try:
        done = subprocess.run(["nvidia-smi", *args], stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL)
    except OSError:
        return ""
    return done.stdout.decode("utf-8", "replace")


def _first_figure(query: str) -> int | None:
    lines = nvidia_smi(["--query-gpu=" + query,
                        "--format=csv,noheader,nounits"]).splitlines()
    try:
        return int(lines[0].strip())
    except (IndexError, ValueError):
        return None


# The card's size, asked once a process: every request to a model reads it.
_card: list = []


def card_mib() -> int | None:
    """The first GPU's whole memory in MiB, or None without a card."""
    if not _card:
        _card.append(_first_figure("memory.total"))
    return _card[0]


def free_mib() -> int | None:
    """The first GPU's free memory in MiB, or None without a card."""
    return _first_figure("memory.free")


def model_mib() -> int | None:
    """The GPU memory the model needs (:data:`MODEL_GB_VARIABLE`) in MiB. None
    where it is not said: it then takes all there is."""
    try:
        figure = float(settings.value(MODEL_GB_VARIABLE))
    except ValueError:
        return None
    return int(figure * 1024) if figure >= 0 else None


def budget_mib() -> int | None:
    """What a whisper run may take of the card, in MiB: what is free, less
    what has to stay free for the model where the two are to run side by
    side. None without a card."""
    free = free_mib()
    model = model_mib()
    if free is None or model is None:
        return free
    return max(0, min(free, (card_mib() or 0) - DESKTOP_MIB - model))


# --- the shared directory ----------------------------------------------------------

_private = ""


def _directory() -> str:
    """The one directory every medialib process of this user on this machine
    keeps its claims in. Not under TMPDIR, which differs from run to run."""
    global _private
    chosen = os.environ.get(DIRECTORY_VARIABLE)
    if not chosen and fcntl is None:
        # Nothing to lock it with: this process's own threads take turns.
        _private = _private or tempfile.mkdtemp(prefix="medialib-gpu-")
        return _private
    if not chosen:
        runtime = os.environ.get("XDG_RUNTIME_DIR", "")
        chosen = (os.path.join(runtime, "medialib-gpu")
                  if runtime and os.access(runtime, os.W_OK)
                  else "/tmp/medialib-gpu-%d" % os.getuid())
    os.makedirs(chosen, mode=0o700, exist_ok=True)
    return chosen


@contextlib.contextmanager
def _locked() -> Iterator[str]:
    directory = _directory()
    with _THREADS, open(os.path.join(directory, ".lock"), "a+") as handle:
        if fcntl is not None:
            fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield directory
        finally:
            # Said, not left to the close: a process forked meanwhile holds
            # the same open file, and the lock with it.
            if fcntl is not None:
                fcntl.flock(handle, fcntl.LOCK_UN)


def _process_fields(pid: int) -> list[str]:
    """/proc's figures for ``pid`` from its state on; [] without any."""
    try:
        with open("/proc/%d/stat" % pid, encoding="utf-8",
                  errors="replace") as handle:
            return handle.read().rpartition(")")[2].split()
    except OSError:
        return []


def process_stamp(pid: int) -> str:
    """What tells ``pid`` from a later process given the same number: when it
    started, where the system says."""
    return "".join(_process_fields(pid)[19:20])


def is_running(pid: int, stamp: str = "") -> bool:
    """Whether the process ``pid`` that had ``stamp`` is still there. One that
    has ended and only waits for its parent to hear of it is not."""
    if pid <= 0:
        return False
    # On Windows os.kill ends the process rather than asking after it.
    if os.name != "nt":
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except OSError:
            pass
    fields = _process_fields(pid)
    if fields[:1] == ["Z"]:
        return False
    return not stamp or "".join(fields[19:20]) in ("", stamp)


def keep_record(name: str, entry: dict | None) -> None:
    """``entry`` kept under ``name`` for every medialib process of this
    machine to read (:func:`records`); None removes it."""
    with _locked() as directory:
        _write(directory, name, entry)


def _write(directory: str, name: str, entry: dict | None) -> None:
    path = os.path.join(directory, name)
    if entry is None:
        with contextlib.suppress(OSError):
            os.remove(path)
        return
    with open(path + ".tmp", "w", encoding="utf-8") as handle:
        json.dump(entry, handle)
    os.replace(path + ".tmp", path)


def _read(directory: str, prefix: str) -> dict[str, dict]:
    found = {}
    for name in sorted(os.listdir(directory)):
        if not name.startswith(prefix) or name.endswith(".tmp"):
            continue
        try:
            with open(os.path.join(directory, name), encoding="utf-8") as handle:
                found[name] = json.load(handle)
        except (OSError, ValueError):
            continue
    return found


def records(prefix: str) -> dict[str, dict]:
    """Every record kept (:func:`keep_record`) under a name that starts with
    ``prefix``."""
    with _locked() as directory:
        return _read(directory, prefix)


# --- the claims --------------------------------------------------------------------

_CLAIM = "claim."


def _claims(directory: str) -> dict[str, dict]:
    """The claims of live processes; a dead one's are removed."""
    found = {}
    for name, entry in _read(directory, _CLAIM).items():
        if is_running(entry["pid"], entry["stamp"]):
            found[name] = entry
        else:
            _write(directory, name, None)
    return found


def _fit(entries: list[dict], card: int) -> bool:
    """Whether all of ``entries`` fit on the card together: each whisper run
    holds its own, the requests to the model share the one it holds."""
    if any(entry["need"] is None for entry in entries):
        return False
    runs = [entry["need"] for entry in entries if entry["kind"] == WHISPER]
    models = [entry["need"] for entry in entries if entry["kind"] == MODEL]
    return sum(runs) + max(models, default=0) + DESKTOP_MIB <= card


def _may_start(name: str, entries: dict[str, dict], card: int,
               now: float) -> bool:
    """Whether the waiting claim ``name`` may start beside the rest."""
    mine = entries[name]
    active = [entry for entry in entries.values() if entry["active"]]
    if any(entry["kind"] != mine["kind"] for entry in active) \
            and not _fit([*active, mine], card):
        return False
    if mine["kind"] == WHISPER:
        runs = [entry for other, entry in entries.items()
                if other != name and entry["kind"] == WHISPER
                and (entry["active"] or entry["arrived"] < mine["arrived"])]
        if any(entry["need"] is None for entry in runs) \
                or mine["need"] is None and any(
                    entry["active"] for entry in runs):
            return False

    def overdue(entry: dict) -> bool:
        return entry["kind"] == MODEL and now - entry["arrived"] >= PATIENCE_SECONDS

    if mine["kind"] == WHISPER:
        first = [entry for entry in entries.values()
                 if not entry["active"] and overdue(entry)]
    elif overdue(mine):
        first = []
    else:
        first = [entry for entry in entries.values()
                 if not entry["active"] and entry["kind"] == WHISPER]
    return not first or _fit([*active, mine, *first], card)


def held(kind: str) -> bool:
    """Whether this thread holds a claim of ``kind``."""
    return getattr(_mine, "kind", None) == kind


def require(kind: str) -> None:
    """RuntimeError unless this thread holds a claim of ``kind``: what puts
    work on the card asks here first, so none can be added that does not take
    its turn."""
    if not held(kind):
        raise RuntimeError("%s was to use the GPU without its turn" % kind)


def wanted(kind: str) -> bool:
    """Whether a claim of ``kind`` is held or waited for, by any process."""
    with _locked() as directory:
        return any(entry["kind"] == kind
                   for entry in _claims(directory).values())


@contextlib.contextmanager
def claim(kind: str, need_mib: int | None = None,
          abort: Callable[[], bool] = lambda: False,
          say: Callable[[str], None] = lambda line: None) -> Iterator[float]:
    """The card's turn for ``kind``, held while the block runs: how long it
    was waited for, in seconds. ``need_mib`` is what it takes of the card,
    None for all of it. TurnAborted when ``abort`` turns true while it
    waits."""
    if held(kind):
        yield 0.0
        return
    if getattr(_mine, "kind", None):
        raise RuntimeError("the GPU's turn for %s asked for inside %s's"
                           % (kind, _mine.kind))
    card = card_mib()
    if card is None:
        _mine.kind = kind
        try:
            yield 0.0
        finally:
            _mine.kind = None
        return

    name = "%s%d.%d.%d" % (_CLAIM, os.getpid(), threading.get_ident(),
                           next(_COUNTER))
    arrived = time.time()
    entry = {"kind": kind, "need": need_mib, "pid": os.getpid(),
             "stamp": process_stamp(os.getpid()), "arrived": arrived,
             "active": False}
    said = False
    try:
        while True:
            with _locked() as directory:
                entries = _claims(directory)
                entries[name] = entry
                entry["active"] = _may_start(name, entries, card, time.time())
                _write(directory, name, entry)
            if entry["active"]:
                break
            if abort():
                raise TurnAborted(kind)
            if not said:
                said = True
                say("Waiting for the GPU: %s"
                    % ("whisper is using it" if kind == MODEL
                       else "the language model is answering"))
            time.sleep(POLL_SECONDS)
        _mine.kind = kind
        yield time.time() - arrived
    finally:
        _mine.kind = None
        keep_record(name, None)
