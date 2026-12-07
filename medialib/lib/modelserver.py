"""A model server a run starts for itself when it needs one, and stops again.

A local model server holds most of a GPU, so the one a step would rather use
is often not running - another holds the card - and a run should neither make
the user start it beforehand nor leave it holding the card afterwards. A
:class:`Server` is an address and, optionally, the command that starts the
server there:

- answering already, it is used, and left as it was found - it is not this
  run's to stop;
- not answering, it is started - in a process group of its own, its output
  kept in a log beside the run's scratch - where the GPU has the room it needs
  free, and used once it answers;
- started here and no longer answering though its process is still there, it
  is stopped and started again;
- started here, it is stopped once nothing has used it for ``idle`` seconds,
  and when the run ends at the latest;
- with no room on the GPU, or no command to start it with, it is not to be had
  now, and the caller goes down its ladder to what it can have.

A run that fans out to worker processes holds its servers in the run's own
process instead (:func:`held_for_run`): a worker lives for one item, and a
server it started would be stopped when it ends, under every other worker still
asking it. The run starts what is not answering, keeps it for the whole run,
starts it again when it goes down, and stops at the end only what it started.
A worker of such a run never starts or stops a server itself: it uses one that
answers, and waits for the run to bring back one that does not.

A server already running may still load a model because this run asked it -
Ollama, LM Studio and the ninfer switcher all load the one a request names -
and that model stays in VRAM after the run. Before a run first asks a local
server for a model, it looks whether the server holds it already
(:func:`loaded_models`); one it did not, the run made it load
(:func:`note_request`). The run unloads those again as it ends
(:func:`eject_loaded`), where the server still holds them: a server that
switches models never lets an idle one go by itself. Work of the run that
needs the GPU - whisper - unloads them before then (:func:`unload_noted`),
wherever in the run it is: a command run inside another, or a worker, finds
the outer run's notes too. A server the run started itself that cannot unload
a model - vLLM, llama.cpp's server, any that cannot say what it holds - is
stopped instead, and stays down until the run next asks for it, when it is
started again. A model the run found loaded, and a server the run found
running, are never its to unload or stop. A run that finishes
unloads them from the process that owns it, so a command run inside another
leaves the outer run its models; an interrupted one from wherever it ends,
since the whole run is stopping. The worker processes of a run note
theirs in a file named after the run's abort flag, so the process that ends the
run unloads what every worker made a server load. It is kept in the temporary
directory rather than beside the flag: a run's scratch, the flag with it, is
handed back before the exit hooks run.
"""

from __future__ import annotations

import atexit
import contextlib
import hashlib
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from collections.abc import Callable, Iterable, Iterator

from medialib.lib import runcontext, settings

__all__ = ["Server", "free_vram", "answering", "served_model", "stop_all",
           "held_for_run", "OWNER_VARIABLE", "loaded_models", "unload",
           "note_request", "share_noted", "eject_loaded", "unload_noted",
           "stop_started"]

# The process that holds the run's servers (:func:`held_for_run`), by its pid,
# handed to the workers and the commands it starts.
OWNER_VARIABLE = "MODEL_SERVER_OWNER"

# The setting for how long a server started here has to answer, in seconds,
# and how often it is asked.
START_SECONDS_VARIABLE = "llmServerStartSeconds"
_POLL = 2.0
# How long a stopped server has to exit before it is killed.
_STOP_GRACE = 30
# How often the run holding its servers looks whether they still answer, and
# how many looks in a row a server whose process is still there may miss
# before it is started again - a server swapping models is slow to answer.
WATCH_SECONDS = 10.0
_WATCH_MISSES = 6

# Every server this process started, so the run's end stops them all.
_started: list = []
_started_lock = threading.Lock()


def free_vram() -> int:
    """The first GPU's free memory in MiB, 0 without one to ask."""
    try:
        done = subprocess.run(["nvidia-smi", "--query-gpu=memory.free",
                               "--format=csv,noheader,nounits"],
                              stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, text=True)
        return int((done.stdout or "0").split()[0])
    except (OSError, ValueError, IndexError):
        return 0


def root(url: str) -> str:
    """The server's address without the API path a user may have given."""
    base = url.strip().rstrip("/")
    for tail in ("/v1/chat/completions", "/v1"):
        if base.endswith(tail):
            base = base[:-len(tail)]
    return base if "://" in base else "http://" + base


def served_model(url: str):
    """The models the server at ``url`` lists at ``/v1/models``: [] when it
    lists none, None when it does not answer at all."""
    try:
        with urllib.request.urlopen(root(url) + "/v1/models",
                                    timeout=10) as reply:
            listing = json.loads(reply.read().decode("utf-8", "replace"))
    except (OSError, ValueError):
        return None
    try:
        return [str(entry.get("id") or "") for entry in listing.get("data")
                or [] if isinstance(entry, dict)]
    except AttributeError:
        return []


def answering(url: str) -> bool:
    return served_model(url) is not None


def _alive(pid: int) -> bool:
    # On Windows os.kill ends the process rather than asking after it.
    if os.name == "nt":
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True
    return True


def _owner() -> int:
    """The live process, other than this one, that holds the run's servers;
    0 where there is none."""
    try:
        pid = int(runcontext.get(OWNER_VARIABLE) or 0)
    except ValueError:
        return 0
    return pid if pid > 0 and pid != os.getpid() and _alive(pid) else 0


def _end(process: subprocess.Popen | None) -> None:
    """``process``, a server started here, and its process group stopped:
    asked first, killed after :data:`_STOP_GRACE` seconds."""
    if process is None or process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=_STOP_GRACE)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()
    except OSError:
        pass


class Server:
    """One model server: its address, and how to start it where it is not
    running - see the module."""

    def __init__(self, url: str, command: str = "", need_mib: int = 0,
                 idle: float = 300.0) -> None:
        self.url = url
        self.command = command
        self.need_mib = need_mib
        self.idle = idle
        self._process: subprocess.Popen | None = None
        self._log_path = ""
        self._lock = threading.Lock()
        self._users = 0
        self._timer: threading.Timer | None = None
        self._answered = False
        self._misses = 0
        # Held for the whole run by :func:`held_for_run`: that use is not a
        # request in flight.
        self._held = False

    @property
    def started_here(self) -> bool:
        return self._process is not None

    def acquire(self, log: Callable[[str], None],
                until: float | None = None) -> bool:
        """Whether the server can be used now - answering, or started here
        and answering - and, when it can, it is held in use until
        :meth:`release`. In a worker of a run that holds its servers, only
        whether it answers, waiting for the run to bring it back - until
        ``until``, a time.monotonic() reading, where that comes sooner."""
        # Asked for again: a server stopped to free the GPU may come back.
        _unpark(self.url)
        owner = _owner()
        if owner:
            return self._await(owner, until)
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
            if not answering(self.url):
                if self._process is not None and self._process.poll() is None \
                        and self._answered:
                    log("  The model server for %s stopped answering; "
                        "restarting it" % self.url)
                    self._stop()
                if not self._start(log):
                    return False
            self._users += 1
            return True

    def release(self) -> None:
        """The use :meth:`acquire` began is over: a server started here is
        stopped once nothing has used it for ``idle`` seconds."""
        with self._lock:
            self._users = max(0, self._users - 1)
            if self._process is None or self._users:
                return
            self._timer = threading.Timer(self.idle, self._idle_stop)
            self._timer.daemon = True
            self._timer.start()

    def _await(self, owner: int, until: float | None) -> bool:
        deadline = time.monotonic() + settings.number(START_SECONDS_VARIABLE)
        if until is not None:
            deadline = min(deadline, until)
        while True:
            if answering(self.url):
                return True
            if time.monotonic() >= deadline or not _alive(owner):
                return False
            time.sleep(_POLL)

    def keep_up(self, log: Callable[[str], None]) -> None:
        """Started again where it has stopped answering: at once when the
        process started here is gone, after :data:`_WATCH_MISSES` looks in a
        row otherwise. A server found running that went away is started here
        as one would be that was never running."""
        with self._lock:
            if answering(self.url) or _parked(self.url):
                self._misses = 0
                return
            self._misses += 1
            gone = self._process is not None and self._process.poll() is not None
            if not gone and self._misses < _WATCH_MISSES:
                return
            self._misses = 0
            if self._process is not None:
                log("  The model server for %s stopped answering; restarting it"
                    % self.url)
                self._stop()
            self._start(log)

    def _start(self, log: Callable[[str], None]) -> bool:
        if self._process is not None and self._process.poll() is None:
            return self._wait(log)
        if not self.command:
            return False
        free = free_vram()
        if free < self.need_mib:
            return False
        handle, self._log_path = tempfile.mkstemp(
            prefix="model-server-", suffix=".log",
            dir=os.environ.get("TMPDIR"))
        log("  Starting the model server for %s (%d MiB free on the GPU): %s"
            % (self.url, free, self.command))
        try:
            self._process = subprocess.Popen(
                shlex.split(self.command), stdin=subprocess.DEVNULL,
                stdout=handle, stderr=subprocess.STDOUT,
                start_new_session=True)
        except OSError as error:
            os.close(handle)
            log("  WARNING: the model server could not be started: %s"
                % error)
            return False
        os.close(handle)
        with _started_lock:
            _started.append(self)
        _note_started(self.url, self._process.pid)
        return self._wait(log)

    def _wait(self, log: Callable[[str], None]) -> bool:
        deadline = time.monotonic() + settings.number(START_SECONDS_VARIABLE)
        while time.monotonic() < deadline:
            if self._process is None or self._process.poll() is not None:
                break
            if answering(self.url):
                self._answered = True
                return True
            time.sleep(_POLL)
        log("  WARNING: the model server for %s did not come up, see %s"
            % (self.url, self._log_path))
        self._stop()
        return False

    def _idle_stop(self) -> None:
        with self._lock:
            if not self._users:
                self._stop()

    def _stop(self) -> None:
        process, self._process = self._process, None
        self._answered = False
        _end(process)

    def _busy(self) -> bool:
        """Whether a request of this process is using the server now."""
        return self._users > (1 if self._held else 0)

    def stop(self) -> None:
        """A server started here stopped now; one found running is left."""
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
            self._stop()


def stop_all() -> None:
    """Every server this process started, stopped: the run is over."""
    with _started_lock:
        servers = list(_started)
        _started.clear()
    for server in servers:
        server.stop()


@contextlib.contextmanager
def held_for_run(servers: Iterable[Server], log: Callable[[str], None],
                 watch: float = WATCH_SECONDS) -> Iterator[list[Server]]:
    """``servers`` held by this process for as long as the block runs, for
    the worker processes it starts - see the module. Each is started where it
    is not answering and there is room for it, watched every ``watch``
    seconds and started again when it goes down, and stopped at the end when
    it was started here; one found running is left running. Yields the ones
    that answer as the block starts.

    Nothing is held where another live process already holds the run's
    servers: that one's workers, and so this process's, use what it holds."""
    if _owner():
        yield []
        return
    unique = list({id(server): server for server in servers}.values())
    answered = [server for server in unique if server.acquire(log)]
    for server in answered:
        server._held = True
    had = runcontext.get(OWNER_VARIABLE, None)
    runcontext.settle(OWNER_VARIABLE, str(os.getpid()))
    done = threading.Event()

    def look() -> None:
        while not done.wait(watch):
            for server in unique:
                server.keep_up(log)

    watcher = threading.Thread(target=look, name="model-server-watch",
                               daemon=True)
    watcher.start()
    try:
        yield answered
    finally:
        done.set()
        watcher.join()
        if had is None:
            runcontext.forget(OWNER_VARIABLE)
        else:
            runcontext.settle(OWNER_VARIABLE, had)
        for server in unique:
            with server._lock:
                server._users = 0
                server._held = False
            server.stop()


# --- the models a run made a server load ----------------------------------------

# How long a server has to say what it holds, and to unload a model - the ninfer
# switcher stops the model's process before it answers.
_PROBE_TIMEOUT = 5
_UNLOAD_TIMEOUT = 90

# The (address, model) pairs this process has looked at, and the ones of them
# its requests made a server load.
_looked: set[tuple[str, str]] = set()
_loaded_here: set[tuple[str, str]] = set()
# Noted before the run settled the file the workers share (:func:`share_noted`).
_unshared: set[tuple[str, str]] = set()
_loaded_lock = threading.Lock()

# What kind of server each address is, once found: "switcher" (ninfer-swap's
# /health names the model it holds), "ollama", "lmstudio", or "" for one that
# cannot say what it holds.
_kinds: dict[str, str] = {}


def _get_json(url: str):
    try:
        with urllib.request.urlopen(url, timeout=_PROBE_TIMEOUT) as reply:
            return json.loads(reply.read().decode("utf-8", "replace"))
    except (OSError, ValueError):
        return None


def _post_json(url: str, payload: dict) -> bool:
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=_UNLOAD_TIMEOUT) as reply:
            reply.read()
        return True
    except (OSError, ValueError):
        return False


def _holding(kind: str, base: str) -> set[str] | None:
    if kind == "switcher":
        health = _get_json(base + "/health")
        if not isinstance(health, dict) or "current" not in health:
            return None
        return {str(health["current"])} if health["current"] else set()
    if kind == "ollama":
        running = _get_json(base + "/api/ps")
        if not isinstance(running, dict) or not isinstance(
                running.get("models"), list):
            return None
        held: set[str] = set()
        for entry in running["models"]:
            if isinstance(entry, dict):
                held.update(str(entry.get(name) or "")
                            for name in ("name", "model"))
        return held - {""}
    if kind == "lmstudio":
        listing = _get_json(base + "/api/v0/models")
        if not isinstance(listing, dict) or not isinstance(
                listing.get("data"), list):
            return None
        return {str(entry.get("id") or "") for entry in listing["data"]
                if isinstance(entry, dict) and entry.get("state") == "loaded"}
    return None


def loaded_models(url: str) -> set[str] | None:
    """The models the server at ``url`` holds in memory now, None where it
    cannot say - it does not answer, or is of no kind this knows."""
    base = root(url)
    kind = _kinds.get(base)
    if kind is not None:
        return _holding(kind, base) if kind else None
    for kind in ("switcher", "ollama", "lmstudio"):
        held = _holding(kind, base)
        if held is not None:
            _kinds[base] = kind
            return held
    if answering(url):
        _kinds[base] = ""
    return None


def _holds(held: set[str], model: str) -> bool:
    # Ollama lists the tag a request left out.
    return model in held or ":" not in model and model + ":latest" in held


def _lms() -> str:
    found = os.path.expanduser("~/.lmstudio/bin/lms")
    return found if os.path.exists(found) else shutil.which("lms") or ""


def unload(url: str, model: str) -> bool:
    """Ask the server at ``url`` to let ``model`` go: whether it took the
    request. The ninfer switcher lets it go once no request is running on it."""
    base = root(url)
    kind = _kinds.get(base)
    if kind == "switcher":
        return _post_json(base + "/unload", {"model": model})
    if kind == "ollama":
        return _post_json(base + "/api/generate",
                          {"model": model, "keep_alive": 0})
    if kind == "lmstudio":
        lms = _lms()
        if not lms:
            return False
        try:
            return subprocess.run([lms, "unload", model],
                                  stdin=subprocess.DEVNULL,
                                  stdout=subprocess.DEVNULL,
                                  stderr=subprocess.DEVNULL,
                                  timeout=_UNLOAD_TIMEOUT).returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            return False
    return False


def _run_file(what: str) -> str:
    """The file every process of the run shares about ``what``, named after
    the run's abort flag; "" before the run has one."""
    flag = runcontext.abort_flag()
    if not flag:
        return ""
    digest = hashlib.sha1(flag.encode("utf-8")).hexdigest()[:16]
    return os.path.join(tempfile.gettempdir(),
                        "medialib-%s.%s" % (what, digest))


def _shared_file() -> str:
    return _run_file("models")


def note_request(url: str, model: str) -> None:
    """Call before asking the server at ``url`` for ``model``: the first time
    for each, it is noted as loaded by this run when the server does not hold
    it yet. A server that cannot say what it holds is not noted."""
    key = (root(url), model)
    with _loaded_lock:
        if key in _looked:
            return
        _looked.add(key)
        held = loaded_models(url)
        if held is None or _holds(held, model):
            return
        _loaded_here.add(key)
        if not _shared_file():
            _unshared.add(key)
            return
    _share({key})


def share_noted() -> None:
    """Call once the run's abort flag is settled: the models noted before it
    was - by the probes that settle the run's models - are written to the file
    named after it, so the workers' unloads and the run's end see them too."""
    with _loaded_lock:
        pairs = set(_unshared)
        _unshared.clear()
    _share(pairs)


def _share(pairs: set[tuple[str, str]]) -> None:
    shared = _shared_file()
    if not shared or not pairs:
        return
    try:
        with open(shared, "a", encoding="utf-8") as handle:
            for base, model in sorted(pairs):
                handle.write("%s\t%s\n" % (base, model))
    except OSError:
        pass


def _read_pairs(path: str) -> set[tuple[str, str]]:
    pairs = set()
    try:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                base, _tab, model = line.rstrip("\n").partition("\t")
                if base and model:
                    pairs.add((base, model))
    except OSError:
        pass
    return pairs


def _claim_shared() -> set[tuple[str, str]]:
    """The pairs the run's processes noted, taken out of the shared file so
    only one process unloads them."""
    shared = _shared_file()
    if not shared:
        return set()
    claimed = "%s.%d" % (shared, os.getpid())
    try:
        os.rename(shared, claimed)
    except OSError:
        return set()
    pairs = _read_pairs(claimed)
    with contextlib.suppress(OSError):
        os.remove(claimed)
    return pairs


# --- the servers a run started, stopped for the GPU ------------------------------

# The servers stopped to free the GPU, by address: not started again until the
# run asks for them. Every process of the run sees them as files named after
# its abort flag; a process without one keeps them here.
_parked_here: set[str] = set()


def _parked_marker(url: str) -> str:
    prefix = _run_file("parked")
    if not prefix:
        return ""
    return prefix + "." + hashlib.sha1(
        root(url).encode("utf-8")).hexdigest()[:12]


def _park(url: str) -> None:
    with _loaded_lock:
        _parked_here.add(root(url))
    marker = _parked_marker(url)
    if marker:
        with contextlib.suppress(OSError), open(marker, "w", encoding="utf-8"):
            pass


def _unpark(url: str) -> None:
    with _loaded_lock:
        _parked_here.discard(root(url))
    marker = _parked_marker(url)
    if marker:
        with contextlib.suppress(OSError):
            os.remove(marker)


def _parked(url: str) -> bool:
    """Whether the server at ``url`` was stopped to free the GPU and the run
    has not asked for it since."""
    with _loaded_lock:
        if root(url) in _parked_here:
            return True
    marker = _parked_marker(url)
    return bool(marker) and os.path.exists(marker)


def _note_started(url: str, pid: int) -> None:
    """A server this process started, by its address and its process group,
    named for the run's other processes."""
    path = _run_file("servers")
    if not path:
        return
    with contextlib.suppress(OSError), \
            open(path, "a", encoding="utf-8") as handle:
        handle.write("%s\t%d\n" % (root(url), pid))


def _started_elsewhere(mine: set[int]) -> dict[str, int]:
    """The live servers another process of the run started, as their
    process group by address; ``mine`` are this process's own."""
    path = _run_file("servers")
    found: dict[str, int] = {}
    if not path:
        return found
    try:
        with open(path, encoding="utf-8") as handle:
            lines = handle.read().splitlines()
    except OSError:
        return found
    for line in lines:
        base, _tab, figure = line.partition("\t")
        try:
            pid = int(figure)
        except ValueError:
            continue
        if base and pid > 0 and pid not in mine and _alive(pid):
            found[base] = pid
    return found


def _cannot_unload(base: str) -> bool:
    """Whether the server at ``base`` answers but cannot say what it holds,
    so cannot be asked to let a model go."""
    return loaded_models(base) is None and answering(base)


def _say_stopped(log: Callable[[str], None] | None, base: str,
                 why: str) -> None:
    if log is not None:
        log("Stopping the model server for %s%s: it cannot unload its model; "
            "it is started again when next asked for"
            % (base, why and ", " + why))


def stop_started(log: Callable[[str], None] | None = None,
                 why: str = "") -> list[tuple[str, str]]:
    """Every server this run started that cannot unload a model, stopped now
    for work that needs the GPU it sits on - see the module. One a request of
    this process is using is left; a server the run found running is never
    stopped. It stays down until the run asks for it again
    (:meth:`Server.acquire`). The addresses stopped come back, each with ""."""
    with _started_lock:
        here = list(_started)
    mine: set[int] = set()
    done: list[tuple[str, str]] = []
    for server in here:
        process = server._process
        if process is None or process.poll() is not None:
            continue
        mine.add(process.pid)
        base = root(server.url)
        if not _cannot_unload(base):
            continue
        with server._lock:
            if server._busy() or server._process is not process:
                continue
            _park(base)
            _end(process)
        _say_stopped(log, base, why)
        done.append((base, ""))
    for base, pid in sorted(_started_elsewhere(mine).items()):
        if not _cannot_unload(base):
            continue
        _park(base)
        try:
            os.killpg(pid, signal.SIGTERM)
        except OSError:
            _unpark(base)
            continue
        _say_stopped(log, base, why)
        done.append((base, ""))
    return done


def _forget_started() -> None:
    """The files naming the run's servers and the ones it stopped, removed:
    the run is over."""
    path = _run_file("servers")
    if not path:
        return
    with contextlib.suppress(OSError):
        os.remove(path)
    prefix = os.path.basename(_run_file("parked")) + "."
    directory = os.path.dirname(path)
    with contextlib.suppress(OSError):
        for name in os.listdir(directory):
            if name.startswith(prefix):
                with contextlib.suppress(OSError):
                    os.remove(os.path.join(directory, name))


def unload_noted(log: Callable[[str], None] | None = None,
                 why: str = "") -> list[tuple[str, str]]:
    """Every model this run made a server load, unloaded now where the server
    still holds it - for work that needs the GPU the model sits on. That is
    also what the run around this process noted - a command run inside
    another, or a worker, finds the outer run's models in the file named after
    its abort flag - but never a model the run found loaded. A server the run
    started that cannot unload is stopped instead (:func:`stop_started`). The
    notes are kept: a model asked for again later is loaded again, and the
    run's end still unloads it. ``why`` is said after each line. The pairs
    whose unload the server took come back, and each server stopped with
    ""."""
    with _loaded_lock:
        pairs = set(_loaded_here)
    shared = _shared_file()
    if shared:
        pairs |= _read_pairs(shared)
    done = []
    for base, model in sorted(pairs):
        held = loaded_models(base)
        if held is None or not _holds(held, model):
            continue
        took = unload(base, model)
        if took:
            done.append((base, model))
        if log is not None:
            log("Unloading %s from %s%s%s"
                % (model, base, why and ", " + why,
                   "" if took else ": the server refused"))
    return done + stop_started(log, why)


def eject_loaded(log: Callable[[str], None] | None = None,
                 why: str = "this run") -> None:
    """Every model this run made a server load unloaded again, where the
    server still holds it; ``why`` is who it was loaded for, as said."""
    with _loaded_lock:
        pairs = set(_loaded_here)
        _loaded_here.clear()
    pairs |= _claim_shared()
    for base, model in sorted(pairs):
        held = loaded_models(base)
        if held is None or not _holds(held, model):
            continue
        done = unload(base, model)
        if log is not None:
            log("Unloading %s from %s, loaded for %s%s"
                % (model, base, why, "" if done else ": the server refused"))


def _eject_at_exit() -> None:
    """The models this run made a server load, unloaded as it ends: from any
    process once the run is interrupted, otherwise only from the one that
    owns the run (or a process no run was settled in)."""
    def say(line: str) -> None:
        print(line, file=sys.stderr)

    if runcontext.interrupted():
        eject_loaded(say, "this interrupted run")
        _forget_started()
        return
    owner = runcontext.get("ABORT_FLAG_OWNER")
    if not owner or owner == str(os.getpid()):
        eject_loaded(say)
        _forget_started()


atexit.register(stop_all)
# After stop_all in the list, so it runs first: a server this run started is
# stopped anyway, one found running is unloaded from.
atexit.register(_eject_at_exit)
