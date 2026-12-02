"""The environment the narration engine runs in: the Python it is built on,
the venv it runs in, and the repairs made to that venv and to the engine's
checkout before any book is read.

ebook2audiobook wants a Python 3.10-3.12, a venv that uv made, and a torch
stack that loads, and a machine seldom has all three as it comes. So the
interpreter is looked for (pyenv's versions before PATH), the venv is made, or
an older one handed over to uv, a torchcodec that cannot load is swapped for
the one torch is paired with - or, where that does not help, torchaudio is
pointed at soundfile - and the engine's own snags are worked around: its CUDA
range capped, an empty unidic removed, an ffmpeg put in front of the real one.
:func:`medialib.lib.booknarration.init_book_narration` runs these in order,
once per run.

What the narration modules share for reaching their tools lives here too: the
process boundary every probe goes through, and the reader of the
configuration with its built-in defaults.
"""

import os
import re
import shutil
import subprocess
import sys

from medialib.lib import runcontext, settings, toolcapture
from medialib.lib.formatting import awk_number

__all__ = [
    "narration_base_python",
    "narration_ensure_venv",
    "narration_package_series",
    "narration_wanted_torchcodec",
    "narration_ensure_torchcodec",
    "narration_install_soundfile_fallback",
    "narration_remove_soundfile_fallback",
    "narration_drop_empty_unidic",
    "narration_cap_cuda_range",
    "narration_install_ffmpeg_shim",
]

# The mark that recognises this repo's own sitecustomize.py.
_SOUNDFILE_MARK = "_load_with_soundfile_fallback"

# The text the sitecustomize.py is written with - the mark above is in it, and
# the removal searches the whole file for it rather than only the head.
_SITECUSTOMIZE = '''# Auto-imported by Python at startup for every script run in this venv.
#
# torchaudio >= 2.9's torchaudio.load() routes unconditionally through
# torchcodec with no fallback (see torchaudio/_torchcodec.py). If the
# installed torchcodec build doesn't support this system's FFmpeg version,
# every torchaudio.load() call raises RuntimeError("Could not load
# libtorchcodec..."). coqui-tts calls torchaudio.load() directly in several
# places (XTTS reference-voice loading, VITS zero-shot voice cloning, VAD,
# dataset loading) with no try/except of its own, so this breaks any
# voice-cloning workflow across TTS engines.
#
# Patch torchaudio.load() to fall back to soundfile (libsndfile, no FFmpeg
# or torchcodec involved) only when torchcodec fails to load. If a future
# torchcodec release covers this system's FFmpeg version, this fallback
# simply never triggers.

def _patch_torchaudio_load():
    try:
        import torchaudio
    except ImportError:
        return

    _orig_load = torchaudio.load

    def _load_with_soundfile_fallback(uri, frame_offset=0, num_frames=-1, normalize=True,
                                       channels_first=True, format=None, buffer_size=4096,
                                       backend=None):
        try:
            return _orig_load(uri, frame_offset=frame_offset, num_frames=num_frames,
                               normalize=normalize, channels_first=channels_first,
                               format=format, buffer_size=buffer_size, backend=backend)
        except RuntimeError as e:
            if 'libtorchcodec' not in str(e):
                raise
            import soundfile as sf
            import torch
            start = frame_offset if frame_offset else 0
            frames = num_frames if num_frames and num_frames > 0 else -1
            data, sr = sf.read(uri, start=start, frames=frames, always_2d=True, dtype='float32')
            tensor = torch.from_numpy(data.T.copy() if channels_first else data.copy())
            return tensor, sr

    torchaudio.load = _load_with_soundfile_fallback


_patch_torchaudio_load()
del _patch_torchaudio_load
'''

# The engine's CUDA range, as conf.py spells it, and the line in its installer
# that takes torchaudio from cu130 whatever CUDA torch itself was built for.
_CUDA_RANGE = re.compile(
    r'^(cuda_version_range = \{"min": \(\d+,\d+\), "max": \()(\d+),(\d+)(\)\})',
    re.MULTILINE)
_TORCHAUDIO_CU130 = "torchaudio_url_tag = 'cu130' if"
_CUDA_CAP = (13, 0)

# The mark that recognises this repo's own ffmpeg in the venv's bin.
_FFMPEG_SHIM_MARK = "# medialib ffmpeg shim"

# An ffmpeg in front of the real one that drops -thread_queue_size: the engine
# hands it to every input, and ffmpeg since 2026-09 accepts it on outputs only,
# refusing the whole export with EINVAL. It only sizes a packet queue, which a
# file input never fills.
_FFMPEG_SHIM = r"""#!/usr/bin/env bash
# medialib ffmpeg shim
self_dir=$(cd -- "$(dirname -- "$0")" && pwd)
real=""
IFS=: read -ra dirs <<< "$PATH"
for dir in "${dirs[@]}"; do
    [[ -n "$dir" && ! "$dir" -ef "$self_dir" && -x "$dir/ffmpeg" ]] || continue
    real="$dir/ffmpeg"
    break
done
if [[ -z "$real" ]]; then
    echo "ffmpeg: no ffmpeg on PATH behind $self_dir" >&2
    exit 127
fi
args=()
while (($#)); do
    if [[ "$1" == "-thread_queue_size" && $# -ge 2 ]]; then
        shift 2
        continue
    fi
    args+=("$1")
    shift
done
exec "$real" "${args[@]}"
"""

# The script narration_package_series feeds the venv python on stdin: the
# package's version from its METADATA, never by importing it - torchcodec is
# asked about precisely because importing it is what fails.
_PACKAGE_SERIES = """import sys
from importlib.metadata import version, PackageNotFoundError

try:
    installed = version(sys.argv[1])
except PackageNotFoundError:
    raise SystemExit(1)
# "0.7.0+cu129" -> "0.7"
print('.'.join(installed.split('+')[0].split('.')[:2]))
"""


def _config(name, default=""):
    """A configuration value: the environment's, else the shipped default
    (see :func:`medialib.lib.settings.value`), else ``default`` for a knob
    that has neither."""
    return settings.value(name) or default


def _noop(*_args):
    return None


# --- the process boundary ------------------------------------------------------


def _command_v(name):
    """The path a name resolves to, or None.

    A name with a slash is found when it is executable - a directory with the
    bit set passes. A bare name is the first PATH entry holding a file by that
    name, whether or not executable (a directory and a broken link are not
    commands), an empty entry meaning the current directory and its answer the
    relative spelling.
    """
    if os.sep in name:
        return name if os.access(name, os.X_OK) else None
    path = os.environ.get("PATH", "")
    for entry in path.split(os.pathsep):
        candidate = entry + "/" + name if entry else "./" + name
        if os.path.isfile(candidate):
            return candidate
    return None


def _run(argv, **kwargs):
    """A tool call through the process boundary, with stdin silenced; stdout
    and stderr go where the caller points them. An absent tool is the call's
    own failure."""
    if "input" not in kwargs:
        kwargs.setdefault("stdin", subprocess.DEVNULL)
    try:
        return subprocess.run(list(argv), **kwargs)
    except (OSError, ValueError):
        return None


def _silenced(argv):
    """A call with stdout and stderr silenced: only its status is asked of
    it."""
    proc = _run(argv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return proc is not None and proc.returncode == 0


def _console(argv):
    """A call with no redirection at all: its output goes to the console, and
    only its status is asked of it."""
    proc = _run(argv)
    return proc is not None and proc.returncode == 0


def _python_ok(python, args):
    """A silenced python call - true when it exits 0."""
    return _silenced([python] + list(args))


def _python_stdout(python, args):
    """The call's stdout, or None when it does not exit 0.

    Only TRAILING newlines come off: a leading space would still be part of the
    answer, and the readers of this go on to split what they are handed on its
    first dot.
    """
    proc = _run([python] + list(args), stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL)
    if proc is None or proc.returncode != 0:
        return None
    return proc.stdout.decode("utf-8", "replace").rstrip("\n")


def _pyenv_root():
    """What ``pyenv root`` printed, whatever it exited with. The status is
    swallowed deliberately - a pyenv that names its root and then fails has
    still named it - so a reader that required success would walk past every
    interpreter that root holds."""
    proc = _run(["pyenv", "root"], stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL)
    if proc is None:
        return ""
    return proc.stdout.decode("utf-8", "replace").rstrip("\n")


# --- the python interpreter the narration runs on -----------------------------


def _version_key(text):
    """A version-sort key: digit runs compared as numbers, text runs as text,
    the way ``sort -V`` orders versions, so 3.12 comes before 3.10."""
    key = []
    for run in re.findall(r"\d+|\D+", text):
        key.append((0, int(run)) if run.isdigit() else (1, run))
    return key


def narration_base_python():
    """A Python interpreter ebook2audiobook can run on (3.10-3.12), newest
    first.

    pyenv's own versions are looked at before PATH, because a machine with pyenv
    usually has its supported interpreters there and only the unsupported system
    one on PATH. Returns the path the first qualifying candidate resolves to, or
    None when nothing qualifies.
    """
    min_minor = int(awk_number(_config("narrationPythonMinMinor")))
    max_minor = int(awk_number(_config("narrationPythonMaxMinor")))
    candidates = []

    if _command_v("pyenv"):
        root = _pyenv_root()
        if root:
            kept = []
            for line in _pyenv_versions_bare():
                if re.match(r"^3\.(1[0-2])\.", line):
                    kept.append(line)
            for version in sorted(kept, key=_version_key, reverse=True):
                candidates.append(os.path.join(root, "versions", version,
                                               "bin", "python3"))

    for minor in range(max_minor, min_minor - 1, -1):
        candidates.append("python3.%d" % minor)
    candidates.append("python3")

    probe = 'import sys; print("%d.%d" % sys.version_info[:2])'
    for candidate in candidates:
        path = _command_v(candidate)
        if not path:
            continue
        version = _python_stdout(path, ["-c", probe])
        if not version:
            continue
        major, sep, minor = version.partition(".")
        if not (major == "3" and sep):
            continue
        try:
            minor_number = int(minor)
        except ValueError:
            continue
        if min_minor <= minor_number <= max_minor:
            return path
    return None


def _pyenv_versions_bare():
    proc = _run(["pyenv", "versions", "--bare"], stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL)
    if proc is None:
        return []
    return proc.stdout.decode("utf-8", "replace").split("\n")


def _made_by_uv(env_dir):
    """True when the venv's pyvenv.cfg carries uv's own line - the test app.py
    applies before it will run at all."""
    try:
        with open(os.path.join(env_dir, "pyvenv.cfg"), encoding="utf-8",
                  errors="replace") as handle:
            return any(line.strip().startswith("uv") for line in handle)
    except OSError:
        return False


def narration_ensure_venv(log=None):
    """The checkout's own interpreter, creating the venv with uv when it is not
    there yet - the engine installs into it with ``uv pip`` and refuses an env
    uv did not make. An env an earlier version made with ``python -m venv`` is
    adopted in place: uv rewrites its pyvenv.cfg around the same base
    interpreter and leaves the installed packages alone. Returns the
    interpreter path, or None having printed the refusal."""
    if log is None:
        log = _noop
    home = runcontext.get("narrationHome", "")
    env_dir = home + "/python_env"
    python_exe = env_dir + "/bin/python"
    built = os.path.isfile(python_exe) and os.access(python_exe, os.X_OK)
    if built and _made_by_uv(env_dir):
        return python_exe

    if shutil.which("uv") is None:
        sys.stderr.write("\n")
        sys.stderr.write("Cannot narrate: uv is not installed.\n\n")
        sys.stderr.write(
            "  uv  what ebook2audiobook builds and fills its environment with  "
            "https://github.com/astral-sh/uv\n")
        sys.stderr.write("\nInstall it and run again. Nothing was changed.\n")
        return None

    if built:
        log("Handing %s over to uv (made by an older python -m venv)" % env_dir)
        if not _console(["uv", "venv", "--quiet", "--allow-existing",
                         "--python", python_exe, env_dir]):
            return None
        return python_exe

    base_python = narration_base_python()
    if base_python is None:
        min_minor = _config("narrationPythonMinMinor")
        max_minor = _config("narrationPythonMaxMinor")
        sys.stderr.write("\n")
        sys.stderr.write(
            "Cannot narrate: no Python 3.%s-3.%s interpreter found on this "
            "machine.\n\n" % (min_minor, max_minor))
        sys.stderr.write(
            "  python3.%s-3.%s  what ebook2audiobook runs on (not older, not "
            "newer)  apt install python3.12-venv  (or: "
            "https://github.com/pyenv/pyenv)\n" % (min_minor, max_minor))
        sys.stderr.write("\nInstall one and run again. Nothing was changed.\n")
        return None

    log("Creating %s from %s (first run only)" % (env_dir, base_python))
    if not _console(["uv", "venv", "--quiet", "--python", base_python,
                     env_dir]):
        return None
    return python_exe


# --- the torchcodec the torchaudio.load() goes through -------------------------


def narration_package_series(distribution):
    """The "<major>.<minor>" of an installed package, from its METADATA rather
    than by importing it. Returns the series, or None when it is not
    installed."""
    python = runcontext.get("narrationPython", "")
    if not python:
        return None
    proc = _run([python, "-", distribution], stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                input=_PACKAGE_SERIES.encode("utf-8"))
    if proc is None or proc.returncode != 0:
        return None
    return proc.stdout.decode("utf-8", "replace").strip()


def narration_wanted_torchcodec(torch_series):
    """The torchcodec series that torch is paired with, or None when it is not
    in the table - the same "not this repo's answer" the language table gives
    for an untabulated engine."""
    for pair in _config("narrationTorchcodecPairs").split():
        torch, sep, torchcodec = pair.partition(":")
        if sep and torch == torch_series:
            return torchcodec
    return None


def narration_ensure_torchcodec(log=None):
    """True when audio can be loaded through torchaudio on this machine, false
    when the caller should install the soundfile shim instead. Corrects a
    torchcodec that does not match the installed torch on the way."""
    if log is None:
        log = _noop
    python = runcontext.get("narrationPython", "")
    if not python:
        return False

    # Importing torchcodec loads its shared libraries, so this probe is the whole
    # question: an import that succeeds is a torchaudio.load() that works.
    if _python_ok(python, ["-c", "import torchcodec"]):
        return True

    # No torchcodec at all - an env app.py has not populated yet.
    installed = narration_package_series("torchcodec")
    if installed is None:
        return False
    torch_series = narration_package_series("torch")
    if torch_series is None:
        return False
    wanted = narration_wanted_torchcodec(torch_series)
    if wanted is None:
        return False
    # Already the paired one and still not loading: not the mismatch this fixes.
    if wanted == installed:
        return False

    log("torchcodec %s cannot load here (typically an FFmpeg newer than the "
        "versions it" % installed)
    log("         shipped libraries for) - installing torchcodec %s, the one "
        "torch %s is paired with." % (wanted, torch_series))
    if not toolcapture.run(["uv", "pip", "install", "--python", python,
                            "--quiet", "--no-cache", "--no-deps",
                            "torchcodec==%s.*" % wanted],
                           tool="uv", warning="torchcodec %s could not be "
                           "installed" % wanted).ok:
        return False
    return _python_ok(python, ["-c", "import torchcodec"])


def _site_dir():
    """The venv's site directory from the venv python itself, or None when it
    cannot be asked."""
    python = runcontext.get("narrationPython", "")
    if not python:
        return None
    return _python_stdout(python, ["-c",
                                   "import sysconfig; "
                                   "print(sysconfig.get_paths()['purelib'])"])


def narration_install_soundfile_fallback():
    """The last resort: torchaudio.load() -> soundfile, as a sitecustomize.py
    the venv auto-imports. A no-op when the site directory cannot be
    determined."""
    site_dir = _site_dir()
    if site_dir is None or not os.path.isdir(site_dir):
        return 0
    try:
        with open(os.path.join(site_dir, "sitecustomize.py"), "w",
                  encoding="utf-8") as handle:
            handle.write(_SITECUSTOMIZE)
    except OSError:
        pass
    return 0


def narration_remove_soundfile_fallback():
    """Remove the shim once torchcodec works - including one an earlier version
    left behind, which is why the whole file is searched for the mark. A
    sitecustomize.py this repo did not write stays."""
    site_dir = _site_dir()
    if site_dir is None:
        return 0
    target = os.path.join(site_dir, "sitecustomize.py")
    if not os.path.isfile(target):
        return 0
    try:
        with open(target, encoding="utf-8", errors="replace") as handle:
            text = handle.read()
    except OSError:
        return 0
    if _config("narrationSoundfileFallbackMark", _SOUNDFILE_MARK) not in text:
        return 0
    try:
        os.remove(target)
    except OSError:
        pass
    return 0


def narration_drop_empty_unidic():
    """Remove an EMPTY unidic/ from the venv, left there by the engine's own
    uninstall of the package. Python imports such a directory as a namespace
    package, so ``import unidic`` succeeds and ``unidic.DICDIR`` then raises
    AttributeError - which the tokeniser behind XTTS never catches, guarding as
    it does against ImportError alone, and the engine loads no model at all.
    Empty is the whole test: a real unidic carries its dictionary."""
    site_dir = _site_dir()
    if site_dir is None:
        return 0
    target = os.path.join(site_dir, "unidic")
    if not os.path.isdir(target):
        return 0
    try:
        if os.listdir(target):
            return 0
        os.rmdir(target)
    except OSError:
        pass
    return 0


def narration_cap_cuda_range(log=None):
    """Cap the engine's CUDA range at 13.0 while its installer takes torchaudio
    from cu130 for every newer torch. torchaudio's last release has no newer
    build, and it refuses at import to load beside a torch built for another
    CUDA - so on a CUDA 13.2+ host the engine pairs cu132 torch with cu130
    torchaudio and loads no model at all. Capped, torch comes from cu130 too.
    Returns 0 whatever happened: a checkout whose installer no longer does this
    is left exactly as it is."""
    if log is None:
        log = _noop
    home = runcontext.get("narrationHome", "")
    if not home:
        return 0
    try:
        with open(os.path.join(home, "lib", "classes", "device_installer.py"),
                  encoding="utf-8") as handle:
            if _TORCHAUDIO_CU130 not in handle.read():
                return 0
    except OSError:
        return 0
    target = os.path.join(home, "lib", "conf.py")
    try:
        with open(target, encoding="utf-8") as handle:
            text = handle.read()
    except OSError:
        return 0
    match = _CUDA_RANGE.search(text)
    if match is None:
        return 0
    if (int(match.group(2)), int(match.group(3))) <= _CUDA_CAP:
        return 0
    log("Patching the engine: capping its CUDA at %d.%d, the newest torchaudio "
        "is built for." % _CUDA_CAP)
    capped = "%s%d,%d%s" % ((match.group(1),) + _CUDA_CAP + (match.group(4),))
    try:
        with open(target, "w", encoding="utf-8") as handle:
            handle.write(text[:match.start()] + capped + text[match.end():])
    except OSError:
        pass
    return 0


def narration_install_ffmpeg_shim():
    """Put the -thread_queue_size-dropping ffmpeg in the venv's bin, which the
    engine's PATH has first. An ffmpeg there that this repo did not write
    stays."""
    python = runcontext.get("narrationPython", "")
    if not python:
        return 0
    target = os.path.join(os.path.dirname(python), "ffmpeg")
    try:
        with open(target, encoding="utf-8", errors="replace") as handle:
            if _FFMPEG_SHIM_MARK not in handle.read():
                return 0
    except FileNotFoundError:
        pass
    except OSError:
        return 0
    try:
        with open(target, "w", encoding="utf-8") as handle:
            handle.write(_FFMPEG_SHIM)
        os.chmod(target, 0o755)
    except OSError:
        pass
    return 0
