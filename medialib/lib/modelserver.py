"""The model servers on this machine: started when a run needs one, cleared off
the GPU when a job needs it (whisper, av1gpu), and let go of when the run ends.

A local model server holds most of a GPU, so the one a step would rather use
is often not running - another holds the card - and a run should neither make
the user start it beforehand nor leave a model on the card afterwards. A
:class:`Server` is an address and, optionally, the command that starts the
server there:

- answering already, it is used;
- not answering, it is started - in a process group of its own, its output
  kept in a log beside the run's scratch - where the GPU has the room it needs
  free, and used once it answers;
- being started already, by whichever medialib process, that start is waited
  for rather than a second one made: two servers of one address can each keep
  the other from getting it;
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

A job takes the card in its turn (:func:`card_turn`), and then every model
that sits on it goes (:func:`clear_card`) - unless the job fits beside them in
what the card has free, and never one that another medialib command is using:
the job waits for that command to end, outside its turn, so that the command
can go on asking. A command that wants the card for a job itself has no such
hold on it, or two of them would wait for each other. Another program's
request - an interactive session's - is waited for, never cut off. A server
that loads the model a request names (:data:`KINDS`) is asked to let it go
and loads it again for the next request. One that cannot
is stopped where a medialib run started it, and started again once a request
wants it; where none did, it is left, and the job makes do with the rest of
the card.

When a run ends (:func:`finish_run`), the servers it started are stopped and
the models its requests made another server load are let go of, or left to the
last run still using them. A model that was there before the run's first
request stays. A run that is killed cannot do that itself, so a small process
of its own outlives it for as long as it takes (:func:`_watch_over`).

What was started and loaded is kept with the GPU's claims, for the whole
machine: whichever process finds it knows which run it belongs to.
"""

from __future__ import annotations

import atexit
import contextlib
import hashlib
import http.client
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Iterator

from medialib.lib import gpu, runcontext, settings

__all__ = ["Server", "free_vram", "answering", "served_model", "stop_all",
           "held_for_run", "OWNER_VARIABLE", "on_this_machine", "kind",
           "holding", "unload", "clear_card", "card_turn", "was_evicted",
           "note_asked", "finish_run", "fits_beside"]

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
    return gpu.free_mib() or 0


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
    # HTTPException: a server going down mid-reply (headers sent, body cut).
    except (OSError, ValueError, http.client.HTTPException):
        return None
    try:
        return [str(entry.get("id") or "") for entry in listing.get("data")
                or [] if isinstance(entry, dict)]
    except AttributeError:
        return []


def answering(url: str) -> bool:
    return served_model(url) is not None


def _listened_at(url: str) -> bool:
    """Whether anything takes connections at ``url``'s address."""
    parts = urllib.parse.urlsplit(root(url))
    try:
        with socket.create_connection((parts.hostname or "localhost",
                                       parts.port or 80), timeout=2):
            return True
    except (OSError, ValueError):
        return False


def _owner() -> int:
    """The live process, other than this one, that holds the run's servers;
    0 where there is none."""
    try:
        pid = int(runcontext.get(OWNER_VARIABLE) or 0)
    except ValueError:
        return 0
    return pid if pid > 0 and pid != os.getpid() and gpu.is_running(pid) else 0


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
        _want_again(self.url)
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
            _back_up(self.url)
            self._users += 1
            return True

    def bring_up(self, log: Callable[[str], None],
                 until: float | None = None) -> bool:
        """Whether the server answers, after starting it where it does not:
        for a request to one that was stopped so a job had the card."""
        if not self.acquire(log, until):
            return False
        self.release()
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
                _back_up(self.url)
                return True
            if time.monotonic() >= deadline or not gpu.is_running(owner):
                return False
            time.sleep(_POLL)

    def keep_up(self, log: Callable[[str], None]) -> None:
        """Started again where it has stopped answering: at once when the
        process started here is gone, after :data:`_WATCH_MISSES` looks in a
        row otherwise. A server found running that went away is started here
        as one would be that was never running. One stopped for a job is
        left down until a request wants it, and no server is started while
        a job has the card or waits for it."""
        with self._lock:
            if answering(self.url) or gpu.job_wanted() \
                    or was_evicted(self.url, unwanted=True):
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
        try:
            # Starting it may load its model, so it waits for the jobs.
            with gpu.claim(gpu.MODEL, gpu.model_mib(), runcontext.interrupted,
                           log):
                return self._start_on_card(log)
        except gpu.TurnAborted:
            return False

    def _start_on_card(self, log: Callable[[str], None]) -> bool:
        deadline = time.monotonic() + settings.number(START_SECONDS_VARIABLE)
        while True:
            with gpu.alone(_STARTING + _digest(root(self.url))):
                other = _start_of(self.url)
                if other is None and not self._launch(log):
                    return False
            if other is None:
                return self._wait(log)
            log("  The model server for %s is being started by another "
                "process; waiting for that one" % self.url)
            while _leads_group(other["pid"], other["stamp"]):
                if answering(self.url):
                    return True
                if time.monotonic() >= deadline:
                    log("  WARNING: the model server for %s did not come up"
                        % self.url)
                    return False
                time.sleep(_POLL)

    def _launch(self, log: Callable[[str], None]) -> bool:
        """The server's process started, where the GPU has the room."""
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
        return True

    def _wait(self, log: Callable[[str], None]) -> bool:
        deadline = time.monotonic() + settings.number(START_SECONDS_VARIABLE)
        while time.monotonic() < deadline:
            exited = self._process is None or self._process.poll() is not None
            # One that ended may have lost the address to the same server,
            # started at the same moment by another program.
            if exited and not _listened_at(self.url):
                break
            if answering(self.url):
                if exited:
                    log("  The model server for %s was started by another "
                        "program at the same moment; using that one"
                        % self.url)
                    self._stop()
                    return True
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
            server.stop()


# --- what is kept for the whole machine ------------------------------------------

# The servers started by medialib, and the servers whose model a run's
# requests loaded, as records beside the GPU's claims (gpu.keep_record).
_STARTED = "server."
# Held (gpu.alone) from looking for a start of an address to noting one.
_STARTING = "starting."
_LOADED = "loaded."


def _digest(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def _run_pid() -> int:
    """The process that owns this run: the outermost command, for a worker
    and for a command run inside another."""
    try:
        pid = int(runcontext.get("ABORT_FLAG_OWNER") or 0)
    except ValueError:
        pid = 0
    return pid if pid > 0 and gpu.is_running(pid) else os.getpid()


def _of_run(url: str) -> dict:
    from medialib import commands
    pid = _run_pid()
    return {"url": root(url), "run": pid, "run_stamp": gpu.process_stamp(pid),
            "command": commands.current_program()}


def _is_mine(entry: dict) -> bool:
    return entry["run"] == _run_pid() \
        and entry["run_stamp"] == gpu.process_stamp(entry["run"])


def _run_is_over(entry: dict) -> bool:
    return not gpu.is_running(entry["run"], entry["run_stamp"])


# The servers stopped so a job had the card, that no request has brought
# back: every process asking one has to know it is down on purpose.
_EVICTED = "evicted."


def was_evicted(url: str, unwanted: bool = False) -> bool:
    """Whether the server at ``url`` was stopped for a job and is not back;
    with ``unwanted``, only while no request has asked for it either."""
    found = gpu.records(_EVICTED + _digest(root(url)))
    return any(not (unwanted and entry["wanted"]) for entry in found.values())


def _want_again(url: str) -> None:
    if was_evicted(url, unwanted=True):
        gpu.keep_record(_EVICTED + _digest(root(url)), {"wanted": True})


def _back_up(url: str) -> None:
    if was_evicted(url):
        gpu.keep_record(_EVICTED + _digest(root(url)), None)


def _note_started(url: str, pid: int) -> None:
    """A server this process started, by its address and process group."""
    gpu.keep_record("%s%d" % (_STARTED, pid),
                    {**_of_run(url), "pid": pid,
                     "stamp": gpu.process_stamp(pid)})
    _watch_over()


def _started_servers() -> dict[str, dict]:
    """The live servers any medialib run started; the records of ended ones
    are removed."""
    found = {}
    for name, entry in gpu.records(_STARTED).items():
        if _leads_group(entry["pid"], entry["stamp"]):
            found[name] = entry
        else:
            gpu.keep_record(name, None)
    return found


def _start_of(url: str) -> dict | None:
    """The record of the live server a medialib run started at ``url``."""
    return next((entry for entry in _started_servers().values()
                 if entry["url"] == root(url)), None)


def _leads_group(pid: int, stamp: str) -> bool:
    """Whether ``pid`` still leads its own process group, as a server started
    here does. Never on a system without process groups (Windows), where none
    could be signalled."""
    if not hasattr(os, "getpgid"):
        return False
    try:
        return gpu.is_running(pid, stamp) and os.getpgid(pid) == pid
    except OSError:
        return False


def _end_group(entry: dict) -> None:
    """A server started by any process, stopped: asked first, killed after
    :data:`_STOP_GRACE` seconds."""
    pid = entry["pid"]
    deadline = time.monotonic() + _STOP_GRACE
    with contextlib.suppress(OSError):
        os.killpg(pid, signal.SIGTERM)
        while _leads_group(pid, entry["stamp"]):
            # One of this process's own is a zombie until it is waited for.
            with contextlib.suppress(OSError):
                if os.waitpid(pid, os.WNOHANG)[0] == pid:
                    break
            if time.monotonic() >= deadline:
                os.killpg(pid, signal.SIGKILL)
                break
            time.sleep(0.1)


# --- the models servers hold -----------------------------------------------------

# The servers that load the model a request names and can be asked to let it
# go: a switcher in llama-swap's manner, whose /health names the model it
# holds ("current") and which takes POST /unload; and Ollama.
KINDS = ("switcher", "ollama")
# Where each says what it holds.
_HELD_AT = {"switcher": "/health", "ollama": "/api/ps"}

_PROBE_TIMEOUT = 5
# How often a server that is there but does not answer is asked what it holds.
_HOLDING_TRIES = 5
# A switcher answers once the model's process has ended.
_UNLOAD_TIMEOUT = 90

# How long a job waits for a model another program is using.
BUSY_SECONDS = 600

_kinds: dict[str, str] = {}


def on_this_machine(url: str) -> bool:
    """Whether the server at ``url`` is this machine's, and so on its card."""
    host = (urllib.parse.urlsplit(root(url)).hostname or "").lower()
    return host in ("localhost", "::1", "0.0.0.0", socket.gethostname().lower()) \
        or host.startswith("127.")


def _json_at(url: str, payload: dict | None = None,
             timeout: float = _PROBE_TIMEOUT):
    """What ``url`` answers, as JSON: {} for an answer that is none, a refusal
    among them, and None for no answer at all."""
    request = urllib.request.Request(
        url, data=None if payload is None else json.dumps(payload).encode())
    if payload is not None:
        request.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as reply:
            return json.loads(reply.read().decode("utf-8", "replace") or "{}")
    except (urllib.error.HTTPError, ValueError):
        return {}
    except (OSError, http.client.HTTPException):
        return None


def _held_in(sort: str, answer) -> list[str] | None:
    """The models ``answer``, to the question :data:`_HELD_AT` asks a ``sort``
    of server, says it holds; None where it is not that sort's answer."""
    if not isinstance(answer, dict):
        return None
    if sort == "switcher":
        if "current" not in answer:
            return None
        return [str(answer["current"])] if answer["current"] else []
    if not isinstance(answer.get("models"), list):
        return None
    return [str(entry.get("name") or entry.get("model"))
            for entry in answer["models"] if isinstance(entry, dict)]


def _held_by(sort: str, base: str) -> list[str] | None:
    return _held_in(sort, _json_at(base + _HELD_AT[sort]))


def kind(url: str) -> str | None:
    """Which of :data:`KINDS` the server at ``url`` is, "" for another, and
    None where it did not say: it is asked again the next time, as a busy
    switcher taken for another server would keep its model for good."""
    base = root(url)
    if base not in _kinds:
        silent = False
        for sort in KINDS:
            answer = _json_at(base + _HELD_AT[sort])
            silent = silent or answer is None
            if _held_in(sort, answer) is not None:
                _kinds[base] = sort
                break
        else:
            if silent:
                return None
            _kinds[base] = ""
    return _kinds[base]


def holding(url: str) -> list[str] | None:
    """The models the server at ``url`` holds in memory now; None where it
    cannot say."""
    sort = kind(url)
    if not sort:
        return None
    held = _held_by(sort, root(url))
    for _ in range(_HOLDING_TRIES - 1):
        # No answer from one that is there is no answer yet, not "nothing".
        if held is not None or not _listened_at(url):
            break
        time.sleep(_POLL)
        held = _held_by(sort, root(url))
    return held


def unload(url: str, model: str) -> None:
    """Ask the server at ``url`` to let ``model`` go. It does once no request
    is running on it."""
    if kind(url) == "switcher":
        _json_at(root(url) + "/unload", {"model": model}, _UNLOAD_TIMEOUT)
    elif kind(url) == "ollama":
        _json_at(root(url) + "/api/generate",
                 {"model": model, "keep_alive": 0}, _UNLOAD_TIMEOUT)


def _addresses() -> list[str]:
    """Every model server on this machine the settings name, or a run
    started."""
    from medialib.lib import llmroster
    from medialib.lib.llmrequest import LlmError

    found = [entry["url"] for entry in _started_servers().values()]
    try:
        models = llmroster.load().models
    except LlmError:
        models = []
    for llm in models:
        if llm.api == "openai" and llm.local:
            found += [root(url) for url in (llm.url, *llm.fallbacks)
                      if on_this_machine(url)]
    return list(dict.fromkeys(found))


def clear_card(log: Callable[[str], None], need_mib: int | None = None) -> None:
    """Every model off the GPU, for the job whose turn this thread holds -
    see the module. Returns once the card shows the memory, or with what it has where
    another program went on using a model for :data:`BUSY_SECONDS`.
    Nothing goes where both fit (:func:`_both_fit`)."""
    job = gpu.held_job()
    if not job:
        raise RuntimeError("the GPU was to be cleared outside a job's turn")
    if _both_fit(need_mib):
        return
    cleared = False
    # A run killed while its model was loading: no server names that one yet.
    if any(entry["loaded"] and _run_is_over(entry)
           for entry in gpu.records(_LOADED).values()):
        log("Unloading what an ended run left on the GPU")
        cleared = True
        deadline = time.monotonic() + BUSY_SECONDS
        while not _let_go(_run_is_over) and time.monotonic() < deadline:
            if runcontext.interrupted():
                raise gpu.TurnAborted(job)
    for entry in _started_servers().values():
        if kind(entry["url"]):
            continue
        log("Stopping the model server at %s, so %s has the GPU"
            % (entry["url"], job))
        gpu.keep_record(_EVICTED + _digest(entry["url"]), {"wanted": False})
        _end_group(entry)
        cleared = True
    for url in _addresses():
        deadline = time.monotonic() + BUSY_SECONDS
        said = waiting = False
        while held := holding(url):
            if not said:
                log("Unloading %s from %s, so %s has the GPU"
                    % (", ".join(held), url, job))
                said = cleared = True
            elif not waiting:
                waiting = True
                log("Waiting for another program's requests to %s to end"
                    % ", ".join(held))
            if runcontext.interrupted():
                raise gpu.TurnAborted(job)
            if time.monotonic() >= deadline:
                log("WARNING: %s at %s is still in use after %d minutes, "
                    "%s makes do with the rest of the GPU"
                    % (", ".join(held), url, BUSY_SECONDS // 60, job))
                break
            for model in held:
                unload(url, model)
            if holding(url):
                time.sleep(_POLL)
    if cleared:
        _await_memory()


def _await_memory(seconds: float = 15.0) -> None:
    """Wait until the card's free memory has stopped rising: it shows a moment
    after the process that held it is gone."""
    deadline = time.monotonic() + seconds
    before = gpu.free_mib()
    while before is not None and time.monotonic() < deadline:
        time.sleep(1)
        now = gpu.free_mib()
        if now is None or now <= before + 64:
            return
        before = now


# The runs that want the card for a job, by thread.
_WANTING = "wanting."


def fits_beside(urls: Iterable[str], need_mib: int | None) -> bool:
    """Whether a job taking ``need_mib`` runs beside the models at ``urls``
    without the two taking turns: none of them is on this machine's card, or
    the settings say the model (:func:`gpu.model_mib`) and the job fit on it
    together. Said ahead of a run, so free memory - which depends on whether
    the model happens to be loaded - is not asked."""
    if not any(on_this_machine(url) for url in urls):
        return True
    model, card = gpu.model_mib(), gpu.card_mib()
    return (model is not None and card is not None and need_mib is not None
            and model + need_mib + gpu.DESKTOP_MIB <= card)


def _both_fit(need_mib: int | None) -> bool:
    """Whether a job fits beside the model as the card is: ``need_mib`` free
    now - or, where it does not say (None), all that the model leaves by the
    settings (:func:`gpu.model_mib`)."""
    model = gpu.model_mib()
    if model is None:
        return need_mib is not None and (gpu.free_mib() or 0) >= need_mib
    if need_mib is None:
        need_mib = (gpu.card_mib() or 0) - gpu.DESKTOP_MIB - model
    return (gpu.free_mib() or 0) >= need_mib


def _used_by_others() -> list[str]:
    """The other medialib commands that are using a model on the card, by
    name - see the module for the ones that do not count."""
    wanting = {(entry["run"], entry["run_stamp"])
               for entry in gpu.records(_WANTING).values()
               if gpu.is_running(entry["pid"], entry["stamp"])}

    def counts(entry: dict) -> bool:
        return not _is_mine(entry) and not _run_is_over(entry) \
            and (entry["run"], entry["run_stamp"]) not in wanting

    found = [entry["command"] for entry in _started_servers().values()
             if counts(entry) and not kind(entry["url"])]
    found += [entry["command"] for entry in gpu.records(_LOADED).values()
              if counts(entry) and holding(entry["url"])]
    return list(dict.fromkeys(found))


@contextlib.contextmanager
def card_turn(job: str, need_mib: int | None,
              log: Callable[[str], None]) -> Iterator[None]:
    """The turn on the card of the job of kind ``job`` (:mod:`medialib.lib.gpu`),
    with the models off it where it does not fit beside them: what every job
    runs in. ``need_mib`` is what it takes of the card, None for all of it.
    gpu.TurnAborted when the run is told to stop while it waits."""
    if gpu.held(job):
        with gpu.claim(job, need_mib):
            yield
        return
    name = "%s%d.%d" % (_WANTING, os.getpid(), threading.get_ident())
    gpu.keep_record(name, {**_of_run(""), "pid": os.getpid(),
                           "stamp": gpu.process_stamp(os.getpid())})
    try:
        said = False
        while True:
            while not _both_fit(need_mib) and (others := _used_by_others()):
                if not said:
                    said = True
                    log("Waiting for %s to end before %s takes the GPU: "
                        "it is using the model there"
                        % (", ".join(others), job))
                if runcontext.interrupted():
                    raise gpu.TurnAborted(job)
                time.sleep(_POLL)
            with gpu.claim(job, need_mib, runcontext.interrupted, log):
                # One may have begun while the turn was waited for; none can
                # now.
                if _both_fit(need_mib) or not _used_by_others():
                    clear_card(log, need_mib)
                    if said and not _both_fit(need_mib):
                        # What the others let go of shows a moment later.
                        _await_memory()
                    yield
                    return
    finally:
        gpu.keep_record(name, None)


def note_asked(url: str, model: str = "") -> None:
    """Call in the model's turn, before a request for ``model`` to the
    server at ``url``:
    this run is using the model there. Where the request is what loads it, it
    is also this run's to let go of (:func:`finish_run`) - as is one another
    medialib run loaded, since that run leaves it to the last one using it."""
    base = root(url)
    name = "%s%s.%d" % (_LOADED, _digest(base), _run_pid())
    kept = gpu.records(_LOADED + _digest(base))
    mine = kept.get(name)
    if mine is not None and not _is_mine(mine):
        mine = None
    if mine is not None and mine["loaded"]:
        return
    loads = any(entry["loaded"] for entry in kept.values()) \
        or holding(base) == []
    if mine is None or loads:
        gpu.keep_record(name, {**_of_run(base), "loaded": loads,
                               "model": model})
    _watch_over()


def finish_run() -> None:
    """The run is over: the servers it started are stopped, and the models it
    loaded let go of where no other run still uses them. In the process that
    owns the run, or in any once it is interrupted; a command run inside
    another, or a worker, leaves them to it."""
    if _run_pid() != os.getpid() and not runcontext.interrupted():
        return
    stop_all()
    # Interrupted in a request, the model may still be on its way to the card:
    # the process that watches over the run sees to that one.
    interrupted = runcontext.interrupted()
    _let_go(lambda entry: _is_mine(entry) or _run_is_over(entry),
            lambda url, model: interrupted)


def _loading(url: str, model: str) -> bool:
    """Whether the server at ``url`` was still loading ``model``, for a
    request whose run is gone: a switcher names no model while it loads one,
    and answers an unload once the load has ended."""
    if not model or kind(url) != "switcher":
        return False
    time.sleep(_POLL)
    answer = _json_at(root(url) + "/unload", {"model": model}, _UNLOAD_TIMEOUT)
    if answer is None:
        return _listened_at(url)
    return isinstance(answer, dict) \
        and answer.get("status") in ("unloaded", "pending")


def _let_go(over: Callable[[dict], bool],
            loading: Callable[[str, str], bool] = _loading) -> bool:
    """What the runs that are ``over`` started and loaded, stopped and
    unloaded - what a killed one left behind among it. False where a request
    still running keeps a model, or ``loading`` says one may yet come: its
    record stays, for the next to try."""
    for name, entry in _started_servers().items():
        if over(entry):
            _end_group(entry)
            gpu.keep_record(name, None)
    kept = gpu.records(_LOADED)
    ended = {name: entry for name, entry in kept.items() if over(entry)}
    all_gone = True
    for url in dict.fromkeys(entry["url"] for entry in ended.values()):
        here = {name: entry for name, entry in kept.items()
                if entry["url"] == url}
        gone = True
        left = [entry for name, entry in here.items()
                if name in ended and entry["loaded"]]
        if left:
            heirs = {name: entry for name, entry in here.items()
                     if name not in ended}
            for name, entry in heirs.items():
                gpu.keep_record(name, {**entry, "loaded": True})
            if not heirs:
                for model in holding(url) or []:
                    print("Unloading %s from %s: %s run loaded it"
                          % (model, url, "this" if any(map(_is_mine, left))
                             else "an ended"), file=sys.stderr)
                    unload(url, model)
                gone = not holding(url) \
                    and not loading(url, left[0]["model"])
        if gone:
            for name in here:
                if name in ended:
                    gpu.keep_record(name, None)
        all_gone = all_gone and gone
    return all_gone


# The process that watches over a run, by the run's.
_WATCHING = "watching."


def _watch_over() -> None:
    """Have what this run puts on the card let go of where :func:`finish_run`
    does not get to it - the run is killed, or a request outlives it - by one
    process of its own session, which waits for the run to be gone."""
    pid = _run_pid()
    name = "%s%d" % (_WATCHING, pid)
    if any(gpu.is_running(entry["pid"], entry["stamp"])
           for found, entry in gpu.records(name).items() if found == name):
        return
    package = os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))))
    path = os.pathsep.join(filter(None, (package,
                                         os.environ.get("PYTHONPATH", ""))))
    with contextlib.suppress(OSError):
        watcher = subprocess.Popen(
            [sys.executable, "-c",
             "import sys; from medialib.lib import modelserver;"
             "modelserver._after(int(sys.argv[1]), sys.argv[2])",
             str(pid), gpu.process_stamp(pid)],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, start_new_session=True, cwd=package,
            env={**os.environ, "PYTHONPATH": path})
        # It outlives this process by design, and is nobody's to wait for.
        watcher.returncode = 0
        gpu.keep_record(name, {"pid": watcher.pid,
                               "stamp": gpu.process_stamp(watcher.pid)})


def _after(pid: int, stamp: str) -> None:
    """What the process :func:`_watch_over` starts does."""
    atexit.unregister(finish_run)
    while gpu.is_running(pid, stamp):
        time.sleep(_POLL)
    deadline = time.monotonic() + BUSY_SECONDS
    while not _let_go(_run_is_over) and time.monotonic() < deadline:
        time.sleep(_POLL)
    for kept in (_WANTING, _WATCHING):
        for name, entry in gpu.records(kept).items():
            if entry["pid"] == os.getpid() \
                    or not gpu.is_running(entry["pid"], entry["stamp"]):
                gpu.keep_record(name, None)


atexit.register(finish_run)
