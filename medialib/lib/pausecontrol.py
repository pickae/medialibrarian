"""Making a long run pausable from the keyboard.

ffmpeg has no pause: its only interactive keys are ``q`` and the verbosity ones,
and every ffmpeg here runs with ``-nostdin`` so a worker cannot eat the console's
input. So the pause is the operating system's, not the encoder's: SIGSTOP takes a
job off the run queue wherever it is, SIGCONT puts it back, and nothing between has
to be encoder-aware. One keystroke reaches every encoder of a chunked file because
the state is FILES in the run's scratch - a worker in another process cannot
write back into the process reading the keyboard, but it can read the same flag
and register itself in the same directory.

The two orderings that keep the flag and the registry agreeing without a lock:
``pause_jobs`` writes the flag BEFORE it walks the registry, and a job registers
itself BEFORE it looks at the flag. Whichever goes first, the other sees it - so a
job that starts exactly while the run is paused stops itself instead of running on.
The interrupt is the same pair again: the run records the abort BEFORE
``kill_pausable_jobs`` walks the registry, and a job looks at the abort AFTER it
has registered and stopped itself - so a job the walk never saw takes itself
down rather than staying stopped for ever under a worker waiting on it.
Taking a job down is asking first (TERM) and then making sure of it (KILL): an
encoder asked to end flushes everything it holds, on every core, for up to half
a minute.

A run that can keep what an encoder has done so far offers a third key
(:func:`offer_saving`): every job is asked to finish the frames it holds, and none
starts any more. Those that have not ended after :data:`SAVE_GRACE_SECONDS` are killed.
It is ordered as the pause is: the flag first, then the registry.

The state lives in the environment: ``PAUSE_JOBS`` a directory holding one file
per running pausable job (named by its pid, holding when that process started),
``PAUSE_FLAG`` a file that exists while the run is paused and holds the epoch
second the pause began, ``PAUSE_ACCUM`` the seconds already spent paused, and
``SAVE_FLAG`` a file that exists once the run was asked to save and end.
``init`` arms them; a caller that never armed a pause finds them unset and every
question here answers "no, none, zero" rather than erroring.
"""

import atexit
import glob
import os
import signal as _signal
import subprocess
import sys
import time
from collections.abc import Callable

from medialib.lib import console, runcontext, safety

__all__ = [
    "init",
    "offer_saving",
    "save_requested",
    "save_jobs",
    "end_job",
    "pause_requested",
    "pausable_job_pids",
    "process_tree",
    "signal_job_tree",
    "register_pausable_job",
    "unregister_pausable_job",
    "run_pausable",
    "pause_jobs",
    "resume_jobs",
    "paused_seconds",
    "wait_while_paused",
    "kill_pausable_jobs",
    "pause_announce",
    "restore_pause_terminal",
    "pause_key_reader",
    "start_pause_keys",
    "stop_pause_keys",
    "pause_keys_active",
    "abort_requested",
    "PAUSE_ANNOUNCE_PAUSE",
    "PAUSE_ANNOUNCE_RESUME",
]

# The two lines the key reader says. The resume line is a FORMAT - "$spent" is
# filled with the time banked so far - because what was spent depends on when the
# pause began and ended, which the reader measures.
PAUSE_ANNOUNCE_PAUSE = (
    'Paused - the video encode is stopped and the CPU/GPU is free; press "r" '
    'to resume (its memory is still held, and Ctrl+C still ends the run).'
)
SAVE_ANNOUNCE = (
    'Saving - the encoders finish the frames they hold, then the run ends. '
    'Ctrl+C gives up on saving.'
)
PAUSE_ANNOUNCE_RESUME = "Resumed - %s spent paused so far."

# How long a job asked to end may take before it is killed, in seconds. Short,
# because nothing an interrupted job still writes is kept.
END_GRACE_SECONDS = 1.0
_END_POLL_SECONDS = 0.05

# The same for a job whose frames are kept: an encoder holds seconds of film.
SAVE_GRACE_SECONDS = 60.0

# What says why the run cannot be saved right now, "" when it can; None for a run
# that offers no saving.
_saving_refused: Callable[[], str] | None = None


def _env(name: str) -> str:
    return runcontext.get(name)


def _jobs_dir() -> str:
    return _env("PAUSE_JOBS")


def _flag_path() -> str:
    return _env("PAUSE_FLAG")


def _accum_path() -> str:
    return _env("PAUSE_ACCUM")


def _tty_state() -> str:
    return _env("PAUSE_TTY_STATE")


def _set_state(name: str, value: str) -> None:
    runcontext.settle(name, value)


def abort_requested() -> bool:
    """True once any process in this run recorded an interrupt - the flag
    :func:`medialib.lib.runcontext.request_abort` makes. Safe where no flag was
    armed: it is then simply always False, so a caller needs no second
    condition."""
    flag = _env("ABORT_FLAG")
    return bool(flag) and os.path.exists(flag)


# --- arming -------------------------------------------------------------------


def init(pause_dir: str) -> None:
    """Arm the pause state in ``pause_dir``. Inheritance wins, as it does for the
    abort flag: when a wrapper has already armed a pause for the run, the inner
    script shares THAT state, or a keypress would only reach one layer of it. The
    caller passes a directory from its RAM scratch, so the state goes back with
    the rest of the run's scratch."""
    if _env("PAUSE_DIR"):
        return
    _set_state("PAUSE_DIR", pause_dir)
    _set_state("PAUSE_JOBS", os.path.join(pause_dir, "jobs"))
    _set_state("PAUSE_FLAG", os.path.join(pause_dir, "paused"))
    _set_state("PAUSE_ACCUM", os.path.join(pause_dir, "pausedSeconds"))
    _set_state("SAVE_FLAG", os.path.join(pause_dir, "saving"))
    os.makedirs(_jobs_dir(), exist_ok=True)
    safety.remove_quietly(_flag_path())
    with open(_accum_path(), "w", encoding="ascii") as handle:
        handle.write("0\n")
    # The console's line settings as they were before anything read a keypress off
    # it, so they can be put back however the run ends. Off a terminal there is
    # nothing to capture, which is the empty state ``restore`` leaves alone.
    state = _stty_save()
    if state:
        _set_state("PAUSE_TTY_STATE", state)


def _stty_save() -> str:
    try:
        with open("/dev/tty", "rb") as tty:
            out = subprocess.run(
                ["stty", "-g"],
                stdin=tty,
                capture_output=True,
                check=False,
            )
    except (OSError, ValueError):
        return ""
    return out.stdout.decode("utf-8", "replace").strip()


# --- the pause question -------------------------------------------------------


def pause_requested() -> bool:
    """True while the run is paused. Safe in a script that never armed a pause (it
    is then simply always false), so callers need no second condition."""
    flag = _flag_path()
    return bool(flag) and os.path.exists(flag)


# --- saving -------------------------------------------------------------------


def offer_saving(refused: Callable[[], str] | None) -> None:
    """Have the ``i`` key save the run and end it. ``refused`` is asked when it is
    pressed, and says why it cannot be done now, or "". None takes the offer back."""
    global _saving_refused
    _saving_refused = refused


def save_requested() -> bool:
    """True once the run was asked to save what it has and end."""
    flag = _env("SAVE_FLAG")
    return bool(flag) and os.path.exists(flag)


def save_jobs(now: int) -> None:
    """Ask every job to finish, paused or not, and have none start from here on. What
    has not ended after :data:`SAVE_GRACE_SECONDS` is killed, on a thread of its own."""
    import threading

    flag = _env("SAVE_FLAG")
    if not flag or save_requested():
        return
    with open(flag, "w", encoding="ascii"):
        pass
    resume_jobs(now)
    pids = pausable_job_pids()
    for pid in pids:
        signal_job_tree("INT", pid)
    known = {pid: _process_identity(pid) for pid in pids}

    def make_sure() -> None:
        deadline = time.monotonic() + SAVE_GRACE_SECONDS
        while time.monotonic() < deadline:
            if not any(identity and _process_identity(pid) == identity
                       for pid, identity in known.items()):
                return
            time.sleep(0.2)
        for pid, identity in known.items():
            if identity and _process_identity(pid) == identity:
                signal_job_tree("KILL", pid)

    threading.Thread(target=make_sure, daemon=True, name="save-grace").start()


def end_job(pid: int) -> None:
    """End one job of this run and everything under it, registered or not."""
    _end_job_trees([pid])


# --- the jobs a pause reaches -------------------------------------------------


def pausable_job_pids() -> list[int]:
    """Every pid this run has registered as pausable, in the registry's own order,
    which is the directory's sorted order. Entries whose process is gone, or that
    this run does not own, are dropped as they are found, so a stale or recycled
    pid is never signalled."""
    jobs = _jobs_dir()
    if not jobs or not os.path.isdir(jobs):
        return []
    live: list[int] = []
    for name in sorted(os.listdir(jobs)):
        if not name.isdigit():
            continue
        pid = int(name)
        entry = os.path.join(jobs, name)
        proc = "/proc/{}".format(pid)
        if os.path.isdir(proc):
            # -O rather than a bare liveness: a pid this run does not own is a
            # recycled number, and signalling somebody else's process is the one
            # mistake this must not make.
            try:
                owned = os.stat(proc).st_uid == os.geteuid()
            except OSError:
                owned = False
            if not owned:
                safety.remove_quietly(entry)
                continue
        elif not _kill_zero(pid):
            safety.remove_quietly(entry)
            continue
        started = _registered_identity(entry)
        if started and _process_identity(pid) != started:
            safety.remove_quietly(entry)
            continue
        live.append(pid)
    return live


def _kill_zero(pid: int) -> bool:
    """The ``kill -0`` liveness, the fallback off /proc: true when the pid is alive
    and signalable, false when it has gone. A pid we cannot signal for any other
    reason reads the same as one that is gone."""
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def process_tree(pid: int) -> list[int]:
    """That pid and every descendant of it, parents first - the tree and not the pid
    alone. Stopping the tree takes down the helper processes too (a stderr filter,
    a decoder feeding a pipe) that would otherwise spin on a pipe nobody is
    draining."""
    if not str(pid).isdigit():
        return []
    tree = [pid]
    kids = _children(pid)
    for kid in kids:
        tree.extend(process_tree(kid))
    return tree


def _children(pid: int) -> list[int]:
    """The direct children of a pid, in the order the kernel reports them. /proc's
    per-thread ``children`` files where there is one (glob-sorted), ``pgrep -P``
    where there is not."""
    task = "/proc/{}/task".format(pid)
    kids: list[int] = []
    if os.path.isdir(task):
        for path in sorted(glob.glob(os.path.join(task, "*", "children"))):
            if not os.access(path, os.R_OK):
                continue
            try:
                with open(path, encoding="ascii") as handle:
                    kids.extend(int(word) for word in handle.read().split())
            except (OSError, ValueError):
                continue
    else:
        try:
            out = subprocess.run(
                ["pgrep", "-P", str(pid)], capture_output=True, check=False
            )
            kids = [int(word) for word in out.stdout.split()]
        except (OSError, ValueError):
            kids = []
    return kids


def _registered_identity(entry: str) -> str:
    """The identity a job was registered with, or "" where none was read."""
    try:
        with open(entry, encoding="ascii") as handle:
            return handle.read()
    except (OSError, ValueError):
        return ""


def _process_identity(pid: int) -> str:
    """What tells a running process from a later one under the same number: when
    it started. "" once it has ended, which a zombie nobody has collected yet
    has too."""
    if os.path.isdir("/proc/self"):
        try:
            with open("/proc/{}/stat".format(pid), encoding="ascii",
                      errors="replace") as handle:
                # The name in the second field may itself hold spaces and
                # brackets, so the fields are counted from its last bracket.
                fields = handle.read().rpartition(")")[2].split()
        except OSError:
            return ""
        if len(fields) < 20 or fields[0] in ("Z", "X"):
            return ""
        return fields[19]
    try:
        out = subprocess.run(["ps", "-o", "stat=,lstart=", "-p", str(pid)],
                             capture_output=True, check=False)
    except OSError:
        return ""
    state, _sep, started = out.stdout.decode(
        "ascii", "replace").strip().partition(" ")
    return "" if state.startswith("Z") else started.strip()


def _end_job_trees(pids) -> None:
    """End jobs and everything under them, and return once they have ended.

    Each is continued before it is asked to end, because a stopped process acts
    on a TERM only once it runs again. What is still there after
    END_GRACE_SECONDS is killed. The processes are listed before the first
    signal goes out, since a job that ends takes with it the only link to the
    helpers it started, and each is known by when it started, so a number the
    system has handed to another program meanwhile is left alone.
    """
    running = {}
    for pid in pids:
        for member in process_tree(pid):
            identity = _process_identity(member)
            if identity:
                running[member] = identity
        signal_job_tree("CONT", pid)
        signal_job_tree("TERM", pid)

    def left() -> list[int]:
        return [pid for pid, identity in running.items()
                if _process_identity(pid) == identity]

    deadline = time.monotonic() + END_GRACE_SECONDS
    while left():
        if time.monotonic() >= deadline:
            for pid in left():
                signal_job_tree("KILL", pid)
            break
        time.sleep(_END_POLL_SECONDS)
    # A killed process is gone only once the kernel has taken it down, and one
    # held in a disk or driver call can outlast any wait.
    deadline = time.monotonic() + END_GRACE_SECONDS
    while left() and time.monotonic() < deadline:
        time.sleep(_END_POLL_SECONDS)


def _signal_pids(sig_name: str, pids) -> None:
    """Send one signal to a set of pids - or, under the harness, record it. A job
    that finished between being listed and being signalled is the ordinary case, not
    an error, so a delivery that reaches nothing is not a failure.

    ``PAUSE_KILL_RECORD`` is the test switch: set, the call is appended to
    ``PAUSE_KILL_LOG``, so what is asserted is the dispatch and no real process is
    left stopped. Unset, the signal goes to the kernel for real."""
    if _env("PAUSE_KILL_RECORD"):
        log = _env("PAUSE_KILL_LOG")
        if log:
            with open(log, "a", encoding="ascii") as handle:
                handle.write("{}\t{}\n".format("-" + sig_name, " ".join(map(str, pids))))
        return
    num = _SIGNALS.get(sig_name.upper())
    if num is None:
        return
    for pid in pids:
        try:
            os.kill(int(pid), num)
        except OSError:
            pass


# Built by availability: a platform lacking a signal (Windows) gets it absent
# rather than an error at import time.
_SIGNALS = {
    name: getattr(_signal, "SIG" + name)
    for name in ("STOP", "CONT", "TERM", "INT", "KILL", "HUP")
    if hasattr(_signal, "SIG" + name)
}


def signal_job_tree(sig_name: str, pid: int) -> None:
    """Send one signal to a job and everything under it. Never fails: a job that
    finished between being listed and being signalled is the ordinary case."""
    tree = process_tree(pid)
    if not tree:
        return
    _signal_pids(sig_name, tree)


# --- registering --------------------------------------------------------------


def register_pausable_job(pid: int) -> None:
    """From now until it is unregistered, p and r reach this job. A job started while
    the run is ALREADY paused stops itself here, which is what keeps a pause holding
    as the parallel queue rolls on to its next item."""
    jobs = _jobs_dir()
    if not jobs or not os.path.isdir(jobs):
        return
    entry = os.path.join(jobs, str(pid))
    try:
        with open(entry, "w", encoding="ascii") as handle:
            handle.write(_process_identity(pid))
    except OSError:
        pass
    if pause_requested():
        signal_job_tree("STOP", pid)
    if save_requested():
        # Too late for the walk of save_jobs, and nothing is lost: it has just begun.
        signal_job_tree("CONT", pid)
        signal_job_tree("KILL", pid)
    if abort_requested():
        _end_job_trees([pid])


def unregister_pausable_job(pid: int) -> None:
    """It has finished; p and r no longer concern it."""
    jobs = _jobs_dir()
    if not jobs:
        return
    safety.remove_quietly(os.path.join(jobs, str(pid)))


def run_pausable(command, output=None) -> int:
    """Run one job so that p and r can stop and continue it, and return exactly what
    it returned. The job is run in the background and waited for, because a pause
    has to know what to signal.

    ``output`` is an optional :class:`~medialib.lib.toolcapture.ToolOutput`.
    Given one, everything the job prints - standard output and error alike - is
    fed to it rather than shown, and it is the caller's to replay if the job
    failed. A job whose output is being read stays readable while it is stopped:
    it simply writes nothing until it is continued.
    """
    import subprocess as _sp

    # An interrupt between the start and the registration would leave a job
    # running that nothing knows of.
    with safety.interrupts_held():
        if output is None:
            process = _sp.Popen(list(command))
        else:
            process = _sp.Popen(list(command), stdout=_sp.PIPE,
                                stderr=_sp.STDOUT)
        register_pausable_job(process.pid)
    if output is not None:
        output.drain(process.stdout)
        output.close()
    rc = process.wait()
    unregister_pausable_job(process.pid)
    return rc


# --- pausing and resuming -----------------------------------------------------


def pause_jobs(now: int) -> None:
    """Pause the run: every registered job stops where it is, and everything
    registered from here on stops as it starts. The flag is written BEFORE the jobs
    are walked, which is the half of the race note at the top of this module that
    lives here."""
    flag = _flag_path()
    if not flag:
        return
    if pause_requested():
        return
    with open(flag, "w", encoding="ascii") as handle:
        handle.write("{}\n".format(now))
    for pid in pausable_job_pids():
        signal_job_tree("STOP", pid)


def resume_jobs(now: int) -> None:
    """Resume the run: the pause is banked into ``PAUSE_ACCUM`` and the flag is
    dropped BEFORE anything is continued, so a job registering at this very moment
    cannot stop itself just after everything else was let go."""
    flag = _flag_path()
    if not flag:
        return
    if not pause_requested():
        return
    started = _read_number(flag)
    accum = _read_number(_accum_path())
    if started is None:
        started = now
    if accum is None:
        accum = 0
    with open(_accum_path(), "w", encoding="ascii") as handle:
        handle.write("{}\n".format(accum + now - started))
    safety.remove_quietly(flag)
    for pid in pausable_job_pids():
        signal_job_tree("CONT", pid)


def _read_number(path: str) -> int | None:
    """A file's whole number: a value that is not all digits settles to None rather
    than being passed on."""
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="ascii") as handle:
            text = handle.read().strip()
    except OSError:
        return None
    return int(text) if text.isdigit() else None


def paused_seconds(now: int) -> int:
    """How long this run has spent paused, in whole seconds, including a pause that
    is still going on. Prints 0 for a run that never armed a pause, so a caller can
    subtract it unconditionally."""
    accum = _read_number(_accum_path())
    if accum is None:
        accum = 0
    if pause_requested():
        started = _read_number(_flag_path())
        if started is not None:
            accum = accum + now - started
    return accum


def wait_while_paused() -> None:
    """Block the caller for as long as the run is paused - for the points BETWEEN
    pausable jobs, so that pausing holds the whole run off rather than only the
    encoder that happened to be running. The wait is a series of short sleeps rather
    than one long one so that an interrupt is noticed promptly: a paused run is
    exactly when somebody decides to stop it instead."""
    while pause_requested():
        if abort_requested():
            return
        time.sleep(0.5)


def kill_pausable_jobs() -> None:
    """End every job, paused or not, and return once they have ended. What an
    interrupt handler calls: it is the only thing that reaches the encoders of a
    paused run, and the scratch they write to can be handed back after it."""
    pids = pausable_job_pids()
    _end_job_trees(pids)
    for pid in pids:
        unregister_pausable_job(pid)


# --- reading the keys ---------------------------------------------------------


def pause_announce(message: str, error=None) -> None:
    """Say something to the console without landing halfway along a live status row,
    when there is one: through the run's console, which erases the row first and
    draws it again under the line."""
    if error is not None and error is not sys.stderr:
        error.write(message + "\n")
    else:
        console.write(message + "\n")


def restore_pause_terminal() -> None:
    """Put the console's line settings back the way ``init`` found them. Reading
    single keypresses turns off echoing and line buffering, and a reader killed
    mid-keypress would otherwise leave the terminal that way. Always returns None, so
    it can sit in a cleanup."""
    state = _tty_state()
    if not state:
        return
    try:
        with open("/dev/tty", "wb") as tty:
            subprocess.run(
                ["stty", state],
                stdin=tty,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
    except (OSError, ValueError):
        pass


def pause_key_reader(stream, error=None) -> None:
    """The key reader itself, run against a key stream: ``p`` holds the run off,
    ``r`` lets it carry on, ``i`` saves it and ends it where the run offers that, and
    anything else is ignored rather than acted on. The
    loop comes up for air each turn - it is how a reader notices that the run has
    been interrupted and stops reading a console it no longer owns; a stream that
    ends for any other reason means there is no console to read from any more, and
    the reader leaves quietly and the run carries on without the keys, which is the
    same thing that happens when there was no terminal to begin with. The clock is
    read as each key arrives, since a pause lasts from one keypress to another."""
    from medialib.lib import formatting

    while True:
        if abort_requested():
            break
        key = stream.read(1)
        if not key:
            break
        key = key.decode("utf-8", "replace") if isinstance(key, bytes) else key
        now = _time_now()
        if key in ("p", "P"):
            if not pause_requested():
                pause_jobs(now)
                pause_announce(PAUSE_ANNOUNCE_PAUSE, error)
        elif key in ("r", "R"):
            if pause_requested():
                was = paused_seconds(now)
                resume_jobs(now)
                spent = formatting.fmt_hms(was)
                pause_announce(PAUSE_ANNOUNCE_RESUME % spent, error)
        elif key in ("i", "I") and _saving_refused is not None \
                and not save_requested():
            why = _saving_refused()
            if why:
                pause_jobs(now)
                pause_announce(why, error)
            else:
                pause_announce(SAVE_ANNOUNCE, error)
                save_jobs(now)
    restore_pause_terminal()


def start_pause_keys() -> bool:
    """Start reading the keys from the console, in the background. A no-op - silently,
    and leaving ``pause_keys_active`` false - when there is no console to read from:
    a redirected or scripted run has nobody at a keyboard, and the run goes on
    with no pause keys."""
    if not _env("PAUSE_DIR"):
        return False
    if not _is_console():
        return False
    stop_pause_keys()
    import threading

    try:
        # Unbuffered, so a key acts when it is pressed rather than when a
        # buffer fills. Opened here rather than in the thread because a console
        # that cannot be opened is what this answers False to.
        descriptor = os.open("/dev/tty", os.O_RDONLY)
        console = os.fdopen(descriptor, "rb", buffering=0)
    except OSError:
        return False
    _read_single_keys(descriptor)

    def _run() -> None:
        try:
            pause_key_reader(console)
        finally:
            console.close()

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    _set_state("PAUSE_KEY_PID", str(thread.ident or 0))
    return True


def _read_single_keys(console: int) -> None:
    """Have the console hand over each key as it is pressed, without showing it. Ctrl+C
    still interrupts. Left alone where another job has the console: changing it from
    behind stops the process that tries."""
    try:
        import termios
        import tty
    except ImportError:
        return
    try:
        if os.tcgetpgrp(console) != os.getpgrp():
            return
        tty.setcbreak(console)
    except (OSError, termios.error):
        return
    atexit.register(restore_pause_terminal)


def _is_console() -> bool:
    import sys

    return sys.stderr.isatty() and os.access("/dev/tty", os.R_OK)


def _time_now() -> int:
    return int(time.time())


def stop_pause_keys() -> None:
    """Stop the reader and give the console back. Safe to call when none is running,
    so it can sit beside the other cleanups, and always returns None."""
    pid = _env("PAUSE_KEY_PID")
    if pid:
        _set_state("PAUSE_KEY_PID", "")
    restore_pause_terminal()


def pause_keys_active() -> bool:
    """True while the keys are being read, so a startup summary can promise them only
    where they will actually work."""
    return bool(_env("PAUSE_KEY_PID"))