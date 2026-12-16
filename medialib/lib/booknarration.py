"""Turning one e-book into one narrated audiobook file, driven out of a local
ebook2audiobook checkout.

The command is one line - ``app.py --headless --ebook X --output_dir Y`` - and this
module settles what that line is handed - which checkout, which interpreter,
which device - and reads back what the engine left: the audiobook, how far it
has got, the lossless master, and the session it kept. The venv the interpreter
runs in, and the repairs made to it, are :mod:`medialib.lib.narrationenv`'s;
the voice sample the engine clones from is :mod:`medialib.lib.voicesamples`'s.
The interpreter and the tools it reaches for (nvidia-smi, ffprobe, the venv
python) are called through the process boundary, so a test stands the shared
tool stub in for each and asserts on the dispatch: which tool, with which
arguments, and what the module made of the answer.

The state (narrationHome, narrationPython, narrationDevice, narrationEnvReady)
lives in the environment, and the configuration is read from the environment
with its built-in default, so a caller that never initialised anything still
gets the answers the module would have given.
"""

import contextlib
import os
import re
import shutil
import signal
import subprocess
import sys

from medialib.lib import gpu, modelserver, runcontext, runlog, safety
from medialib.lib.enums import shell_lower
from medialib.lib.formatting import awk_gt, awk_number
from medialib.lib.narrationenv import (
    _config,
    _noop,
    _python_ok,
    _run,
    narration_cap_cuda_range,
    narration_drop_empty_unidic,
    narration_ensure_torchcodec,
    narration_ensure_venv,
    narration_install_ffmpeg_shim,
    narration_install_soundfile_fallback,
    narration_remove_soundfile_fallback,
)
from medialib.lib.newestfile import newest_file

__all__ = [
    "narration_supports_language",
    "narration_language_list",
    "narration_has_nvidia",
    "narration_free_vram",
    "narration_job_budget",
    "init_book_narration",
    "narrate_book",
    "narration_progress",
    "narration_lossless_master",
    "narration_session_dir",
    "narration_drop_session",
]

# The two progress shapes narrationProgress reads, both anchored at the start of a
# tqdm redraw so a percent sign inside a spoken sentence is not mistaken for one.
_PROGRESS_PERCENT = re.compile(r"^[ \t\n\r\f\v]*[0-9]+(\.[0-9]+)?%:")
_PROGRESS_BAR = "%|"

# The characters the engine uses in a session id - the id ends at the first
# character outside this set.
_SESSION_ID = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_.-")

# The whitespace of the C locale.
_C_SPACE = " \t\n\r\f\v"


def narration_vram_per_book():
    """The narrationVramPerBookGB setting, or its default - the GB of free VRAM
    each book read in parallel on the GPU is sized for."""
    return _config("narrationVramPerBookGB")


# --- the language the engine speaks --------------------------------------------


def narration_supports_language(code, engine=None):
    """True when the engine can speak that ISO 639-3 code - and true for an
    engine whose set is not tabulated at all, the same "not this repo's answer"
    the list gives."""
    code = shell_lower(code or "")
    if not code:
        return False
    if engine is None:
        engine = _config("narrationEngine", "xtts")
    engine = shell_lower(engine)
    # The table is split on semicolons and then on whitespace.
    for row in _config("narrationEngineLanguages").replace(";", " ").split():
        name, _sep, codes = row.partition(":")
        if name != engine:
            continue
        return ("," + code + ",") in ("," + codes + ",")
    return True


def narration_language_list(engine=None):
    """The codes an engine speaks, space separated, so a refusal can list them
    instead of merely saying no. Empty for an engine with no row."""
    if engine is None:
        engine = _config("narrationEngine", "xtts")
    engine = shell_lower(engine)
    # The table is split on semicolons and then on whitespace.
    for row in _config("narrationEngineLanguages").replace(";", " ").split():
        name, _sep, codes = row.partition(":")
        if name == engine:
            return codes.replace(",", " ")
    return ""


# --- the nvidia question --------------------------------------------------------


def narration_has_nvidia():
    """True when this host has an NVIDIA GPU that is actually usable. -L is
    asked rather than trusting the binary's presence."""
    proc = _run(["nvidia-smi", "-L"], stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL)
    return proc is not None and proc.returncode == 0


def narration_free_vram():
    """The free VRAM, in MiB, of the first GPU, as a string - or None when it
    cannot be asked."""
    if not narration_has_nvidia():
        return None
    proc = _run(["nvidia-smi", "--query-gpu=memory.free",
                 "--format=csv,noheader,nounits"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    if proc is None:
        return None
    lines = proc.stdout.decode("utf-8", "replace").splitlines()
    free = lines[0] if lines else ""
    free = re.sub(r"[ \t\n\r\f\v]", "", free)
    if not re.match(r"^[0-9]+$", free):
        return None
    return free


def narration_job_budget(device=None):
    """How many books this machine should read at once. Never 0 and never a
    fraction; falls back to 1 whenever the answer cannot be established."""
    if device is None:
        device = runcontext.get("narrationDevice", "")
    if device != "cuda":
        return "1"
    free = narration_free_vram()
    if free is None:
        return "1"
    per_book = awk_number(narration_vram_per_book())
    divisor = per_book * 1024
    if divisor == 0:
        return ""
    n = int(awk_number(free) / divisor)
    if n < 1:
        n = 1
    return str(n)


# --- settling the run ----------------------------------------------------------


def init_book_narration(checkout=None, device=None, log=None):
    """Settle everything about HOW this run narrates, once, before any book is
    read: which checkout, which interpreter, which device - and apply the
    preparations to that checkout. Returns 0 on success, 1 on a refusal. The
    settled values are left in the environment."""
    if log is None:
        log = _noop
    checkout = checkout or runcontext.get("narrationHome", "")
    if not checkout:
        checkout = os.path.expanduser("~/ebook2audiobook")

    if not os.path.isfile(os.path.join(checkout, "app.py")):
        sys.stderr.write("\n")
        sys.stderr.write(
            'Cannot narrate: no ebook2audiobook checkout at "%s".\n\n'
            % checkout)
        sys.stderr.write(
            "  ebook2audiobook  the text-to-speech engine that reads the books  "
            "git clone "
            "https://github.com/DrewThomasson/ebook2audiobook\n")
        sys.stderr.write(
            "\nClone it (or name an existing checkout) and run again. Nothing "
            "was changed.\n")
        return 1

    # The checkout is settled to an absolute path, the symlinks still standing.
    runcontext.settle("narrationHome", os.path.abspath(os.path.expanduser(checkout)))

    narration_cap_cuda_range(log)

    python = narration_ensure_venv(log)
    if python is None:
        return 1
    runcontext.settle("narrationPython", python)

    # Keep ~/.local out of this env no matter how it is entered.
    os.environ["PYTHONNOUSERSITE"] = "1"

    if narration_ensure_torchcodec(log):
        narration_remove_soundfile_fallback()
    else:
        narration_install_soundfile_fallback()

    narration_drop_empty_unidic()
    narration_install_ffmpeg_shim()

    if not device:
        device = "cuda" if narration_has_nvidia() else "cpu"
    runcontext.settle("narrationDevice", device)

    # Is the environment POPULATED, or merely created? torch stands in for the
    # whole stack: it is the largest thing installed and nothing narrates
    # without it.
    if _python_ok(python, ["-c", "import torch"]):
        runcontext.settle("narrationEnvReady", "1")
    else:
        runcontext.settle("narrationEnvReady", "0")
    return 0


# --- the narration itself -------------------------------------------------------


def narrate_book(book, out_dir, voice="", language=None, log_file=None,
                 prefix=""):
    """Read ONE book aloud into <out_dir> and return the path of the file that
    came out, or None when nothing was produced. <language> falls back to
    $narrationLanguage; the produced file is FOUND rather than named, newest
    first. With <prefix>, every line the engine's output takes to the console
    under a verbose run carries it in front - the book's name, when several
    books are read at once; its log keeps the lines as the engine said them."""
    if language is None or language == "":
        language = os.environ.get("narrationLanguage", "")
    if log_file is None:
        log_file = os.path.join(out_dir, "narration.log")

    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError:
        return None
    log_dir = os.path.dirname(log_file)
    if log_dir:
        try:
            os.makedirs(log_dir, exist_ok=True)
        except OSError:
            return None

    # app.py is run from inside the checkout, so every path handed to it has to
    # be absolute: a relative one would be resolved against the checkout.
    book = os.path.realpath(book)

    device = runcontext.get("narrationDevice", "")
    args = ["--headless",
            "--device", device,
            "--tts_engine", _config("narrationEngine", "xtts"),
            "--output_format", _config("narrationFormat"),
            "--output_channel", _config("narrationChannel"),
            "--ebook", book,
            "--output_dir", out_dir]
    if voice:
        args += ["--voice", voice]
    if language:
        args += ["--language", language]

    python = runcontext.get("narrationPython", "")
    home = runcontext.get("narrationHome", "")
    if not python or not home:
        return None
    # The venv's own bin first, exactly as activating the env would - a name
    # without a slash staying itself.
    slash = python.rfind("/")
    head = python[:slash] if slash >= 0 else python
    narration_env = dict(os.environ)
    narration_env["PATH"] = head + os.pathsep + os.environ.get("PATH", "")

    argv = [python, "app.py"] + args
    try:
        # On the GPU the book is read in the card's turn
        # (:mod:`medialib.lib.gpu`), so a model is not loaded over it.
        with (modelserver.card_turn(gpu.NARRATION, _book_need_mib(),
                                    runlog.log)
              if device == "cuda" else contextlib.nullcontext()):
            if _config("narrationVerbose", "0") != "0":
                # Verbose runs put the engine's output on the console - on
                # stderr, not stdout - and keep it in the log as well.
                status = _tee_run(argv, log_file, home, narration_env, prefix)
            else:
                status = _quiet_run(argv, log_file, home, narration_env)
    except (OSError, ValueError, gpu.TurnAborted):
        return None
    if status != 0:
        return None

    # Newest first, so a checkout that left something behind from an earlier
    # attempt cannot be mistaken for this run's output.
    produced = newest_file(out_dir, _config("narrationFormat"))
    if not produced or os.path.getsize(produced) == 0:
        return None
    return produced


def _book_need_mib() -> int | None:
    """What one book takes of the card, in MiB (narrationVramPerBookGB); None,
    the whole card, where the setting cannot be read."""
    try:
        return int(float(narration_vram_per_book()) * 1024)
    except ValueError:
        return None


def _kill_engine_tree(proc):
    """Kill the engine and the helpers it started, and wait for the engine.

    The engine runs in its own session (start_new_session=True), so the
    helpers it spawned - the encoders, for instance - sit in its process
    group, and a group kill reaches them all. A kill of the engine alone would
    stop it and leave the helpers running on to recreate the RAM scratch the
    run's cleanup had just removed."""
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    proc.wait()


def _start_engine(argv, cwd, env, stdout):
    """The engine, in a session of its own. Called inside
    safety.interrupts_held, with the handle stored before the hold ends: an
    interrupt that cut the start short would leave the caller nothing to kill,
    and the engine would go on to run after the run itself had ended."""
    return subprocess.Popen(list(argv), cwd=cwd, env=env,
                            stdin=subprocess.DEVNULL, stdout=stdout,
                            stderr=subprocess.STDOUT, start_new_session=True)


def _quiet_run(argv, log_file, cwd, env):
    """The quiet engine call: its output goes only to the log. An interrupt
    arriving while the engine runs kills the engine's whole process group and
    waits for it, as the tee path below does."""
    with open(log_file, "wb") as handle:
        proc = None
        try:
            with safety.interrupts_held():
                proc = _start_engine(argv, cwd, env, handle)
            proc.wait()
        except BaseException:
            if proc is not None:
                _kill_engine_tree(proc)
            raise
        return proc.returncode


def _tee_run(argv, log_file, cwd, env, prefix=""):
    """The verbose engine call: its output goes to the log and to the console
    stderr at once. The console side is file descriptor 2 itself, so it
    survives the test's swap of sys.stderr.

    With ``prefix`` in front of every console line, the log keeps the lines as
    the engine said them - the reader tags several books' engines at once.

    An interrupt arriving while the engine runs kills the engine's whole
    process group and waits for it. Left running, the engine would outlive the
    run and recreate the RAM scratch the run's cleanup had just removed when
    it writes its output, and so would the helpers it had started."""
    prefix_bytes = prefix.encode("utf-8")
    with open(log_file, "wb") as handle:
        console = os.fdopen(2, "wb", closefd=False)

        def console_lines(data: bytes) -> None:
            for line in (data.splitlines(keepends=True)
                         if prefix_bytes else (data,)):
                console.write(prefix_bytes + line)

        proc = None
        pending = b""
        try:
            with safety.interrupts_held():
                proc = _start_engine(argv, cwd, env, subprocess.PIPE)
            stdout = proc.stdout
            assert stdout is not None  # stdout=PIPE
            with stdout:
                for chunk in iter(lambda: stdout.read(65536), b""):
                    data = pending + chunk
                    last = data.rfind(b"\n")
                    if last < 0:
                        pending = data
                        continue
                    done, pending = data[:last + 1], data[last + 1:]
                    handle.write(done)
                    console_lines(done)
            if pending:
                handle.write(pending)
                console_lines(pending)
            console.flush()
            proc.wait()
        except BaseException:
            if proc is not None:
                _kill_engine_tree(proc)
            raise
        return proc.returncode


def _media_duration(path):
    """A media file's duration in seconds, as ffprobe reports it - "0" for a
    file ffprobe cannot read a duration from, so arithmetic on the result never
    trips.

    On failure a "0" is APPENDED to whatever the probe printed, on the same
    stream: a probe that prints something and then fails hands back what it
    printed AND the zero. So a probe that prints "3600.0" with no newline of
    its own and exits 1 answers "3600.00", and one that prints a whole line
    answers two lines - neither of which is the "0" a caller reading only the
    status would expect, and both of which the arithmetic downstream reads
    differently (see awk_gt).
    """
    proc = _run(["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
                 "-of", "default=nk=1:nw=1", path],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    if proc is None:
        return "0"
    out = proc.stdout.decode("utf-8", "replace")
    if proc.returncode != 0:
        out += "0\n"
    return out.rstrip("\n")


def narration_progress(log_file):
    """How far the conversion writing that log has got, as a whole-number
    percentage string, or None when it has not said yet."""
    if not os.path.isfile(log_file) or os.path.getsize(log_file) == 0:
        return None
    try:
        tail = int(_config("narrationProgressTail"))
    except ValueError:
        return None
    if tail <= 0:
        return None
    try:
        with open(log_file, "rb") as handle:
            data = handle.read()[-tail:]
    except OSError:
        return None
    text = data.decode("utf-8", "replace").replace("\r", "\n")
    found = None
    for line in text.split("\n"):
        if _PROGRESS_PERCENT.match(line):
            value = line.lstrip(_C_SPACE).split("%", 1)[0]
            found = awk_number(value)
        elif _PROGRESS_BAR in line:
            value = line.split(_PROGRESS_BAR, 1)[0]
            cut = -1
            for index, char in enumerate(value):
                if char not in "0123456789.":
                    cut = index
            value = value[cut + 1:] if cut >= 0 else value
            if value != "":
                found = awk_number(value)
    if found is None:
        return None
    return str(int(found))


def narration_lossless_master(log_file, audiobook=None):
    """The path of the lossless FLAC master the engine built for <audiobook>,
    or None when this conversion did not leave one behind."""
    if not os.path.isfile(log_file):
        return None
    reference = "0"
    if audiobook:
        reference = _media_duration(audiobook)

    try:
        with open(log_file, encoding="utf-8", errors="replace") as handle:
            lines = handle.read().split("\n")
    except OSError:
        return None

    # The leading run of non-slashes must name a Completed, and the candidate
    # is what the line is from its first slash on.
    candidates = []
    for line in lines:
        slash = line.find("/")
        if slash < 0 or "Completed" not in line[:slash]:
            continue
        candidate = line[slash:]
        if re.search(r"\.flac$", candidate, re.IGNORECASE):
            candidates.append(candidate)

    # Since v26.10 the engine announces only the chapters it assembles, not the
    # whole-book merge - which it still leaves in each process directory of
    # its session, beside the chapters/ it was made from. Those come first in
    # the walk below, the announced ones winning by coming last.
    session = narration_session_dir(log_file)
    if session is not None:
        try:
            for process in sorted(os.listdir(session)):
                process_dir = os.path.join(session, process)
                if not os.path.isdir(process_dir):
                    continue
                for name in sorted(os.listdir(process_dir)):
                    if re.search(r"\.flac$", name, re.IGNORECASE):
                        candidates.insert(0, os.path.join(process_dir, name))
        except OSError:
            pass

    tolerance = awk_number(_config("narrationLosslessTolerance"))
    # Newest last in the log, so the candidates are walked from the back.
    for candidate in reversed(candidates):
        if not (os.path.isfile(candidate) and os.path.getsize(candidate) > 0):
            continue
        if "/chapters/" in candidate:
            continue
        # A reference that does not look like a number is compared as text, and
        # "N/A" > "0" holds - so an audiobook whose duration could not be read
        # still asks for the check.
        if awk_gt(reference, 0):
            duration = _media_duration(candidate)
            ref_number = awk_number(reference)
            diff = awk_number(duration) - ref_number
            if diff < 0:
                diff = -diff
            # The gate can hold by the string comparison while the reference
            # divides to zero, where the division that would follow is
            # undefined - so a zero reference is read as "not this candidate".
            if ref_number == 0:
                continue
            if diff / ref_number > tolerance:
                continue
        return candidate
    return None


def narration_session_dir(log_file):
    """The engine's private working directory for the conversion that wrote
    this log (<checkout>/tmp/proc-<session>), or None when the log names
    none."""
    home = runcontext.get("narrationHome", "")
    if not (os.path.isfile(log_file) and home):
        return None
    prefix = (home[:-1] if home.endswith("/") else home) + "/tmp/proc-"
    try:
        with open(log_file, encoding="utf-8", errors="replace") as handle:
            lines = handle.read().split("\n")
    except OSError:
        return None
    for line in lines:
        pos = line.find(prefix)
        if pos < 0:
            continue
        rest = line[pos + len(prefix):]
        cut = len(rest)
        for index, char in enumerate(rest):
            if char not in _SESSION_ID:
                cut = index
                break
        rest = rest[:cut]
        if rest:
            return prefix + rest
    return None


def narration_drop_session(log_file):
    """Remove everything the engine kept for that book: its work directory, and
    the per-session voice and custom-model folders that live beside it under
    other roots. Always a no-op when the log names none, and refuses anything
    that is not inside the checkout's own tmp.

    All three are named after ONE session id, so the work directory - the only
    one the log spells out - is what finds the other two.
    """
    home = runcontext.get("narrationHome", "")
    if not home:
        return 0
    directory = narration_session_dir(log_file)
    if not directory:
        return 0
    root = home[:-1] if home.endswith("/") else home
    prefix = root + "/tmp/proc-"
    if not directory.startswith(prefix):
        return 0
    session = directory[len(prefix):]
    # A voice sample is written per book and per language, so a run over a
    # library leaves half a megabyte of wav behind for every book it read.
    for path in (directory,
                 root + "/voices/__sessions/voice-" + session,
                 root + "/models/__sessions/model-" + session):
        if os.path.isdir(path):
            shutil.rmtree(path, ignore_errors=True)
    return 0
