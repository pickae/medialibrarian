r"""LaTeX source typeset with the best TeX there is, and what it says is wrong.

TeX comes as TeX Live, MacTeX, MiKTeX, TinyTeX or Tectonic, whole or with the
half of its packages, and a machine often holds more than one installation (for
example a minimal distro TeX in ``/usr/bin`` beside a full upstream TeX Live in
``/usr/local/texlive``). Each engine's local installations are discovered through
a fallback ladder (:mod:`medialib.lib.toolladder`), just as
:mod:`medialib.lib.ffmpegselect` does for ffmpeg, and ranked by completeness
(preferring a full TeX Live / MacTeX with New Computer Modern and modern domain
packages over a partial build).

:func:`engine` gives the first of :data:`ENGINES` that typesets a page with
everything the source needs - or of those the ``latexEngines`` setting names,
in its order:

1. ``lualatex``, the engine LaTeX is developed for, with OpenType fonts and all
   of microtype;
2. ``xelatex``, with the same fonts;
3. ``tectonic``, one program that fetches the packages it needs itself;
4. ``pdflatex``, in Latin Modern's older fonts, for a TeX without the OpenType
   ones. It knows the scripts of Europe only.

The first two are tried with New Computer Modern and then with the fonts
unicode-math brings. ``latexOverride`` pins a single TeX binary outright;
``latexLadder`` replaces the default installation rungs searched after ``PATH``.

The source comes from a model that read it off somebody's document, so what it
may do is held to typesetting: :mod:`medialib.lib.latexsource` takes out the
commands that start a program or read and write a file, and a run here can
start none and write only below its own folder. Reading is not locked here:
LuaLaTeX's font loader reads its tables by their full paths.
"""

from __future__ import annotations

import glob as _glob
import os
import re
import subprocess
import tempfile
import threading
from collections.abc import Iterable, Sequence
from typing import NamedTuple

from medialib.lib import enums, latexsource, runcontext, tooldeps, toolladder

__all__ = ["ENGINES", "ENGINES_VARIABLE", "LADDER_VARIABLE", "OVERRIDE_VARIABLE",
           "Engine", "Fault", "build", "candidates", "engine", "has_language",
           "has_package", "installed_packages", "picture_of", "tex_rungs",
           "typeset"]

# The longest one run may take, in seconds: a loop in a drawing never ends.
_PAGE_SECONDS = 90
_DOCUMENT_SECONDS = 1200
# How many times a document is run at most, for its references and contents
# to settle.
_RUNS = 5

_AGAIN = re.compile(r"Rerun to get|Rerun LaTeX|Label\(s\) may have changed"
                    r"|rerunfilecheck Warning|No file [^\n]*\.(?:toc|out)")
_FAULT = re.compile(r"^! (.+?)$(.*?)(?=^! |\Z)", re.M | re.S)
_AT_LINE = re.compile(r"^l\.(\d+) ?(.*)$", re.M)

# The engines in the order they are tried, each with the fonts it can have.
ENGINES = ("lualatex", "xelatex", "tectonic", "pdflatex")
ENGINES_VARIABLE = "latexEngines"
LADDER_VARIABLE = "latexLadder"
OVERRIDE_VARIABLE = "latexOverride"
_FONTS = {"pdflatex": ("type1",)}
_OPENTYPE = ("newcm", "opentype")
# A fetch of packages is the longest a first try takes.
_TRY_SECONDS = 600
_KPSE_SECONDS = 15

# Representative modern and domain packages used to tell a full TeX Live /
# MacTeX installation from a minimal distro package in one kpsewhich call.
_COMPLETENESS_PROBE = (
    "newcomputermodern.sty",
    "booktabs.sty",
    "microtype.sty",
    "csquotes.sty",
    "xcolor.sty",
    "longtable.sty",
    "mhchem.sty",
    "chemfig.sty",
    "siunitx.sty",
    "listings.sty",
    "algorithm2e.sty",
    "algpseudocode.sty",
    "tikz.sty",
    "pgfplots.sty",
    "circuitikz.sty",
    "tcolorbox.sty",
    "ebproof.sty",
    "linguex.sty",
)

_tried: dict[tuple, str] = {}
_kpse_cache: dict[tuple[str, tuple[str, ...]], frozenset[str]] = {}
_trying = threading.Lock()


class Fault(NamedTuple):
    """What LaTeX stopped at: its message, the line of the source, and what
    stands there."""

    message: str
    line: int
    near: str

    def __str__(self) -> str:
        return "%s (line %d: %s)" % (self.message, self.line, self.near[-120:])


class Engine(NamedTuple):
    """A TeX that works here: its engine name, the fonts it has
    (:func:`medialib.lib.latexsource.preamble`), and the resolved binary path
    (empty when it is simply ``program`` on PATH)."""

    program: str
    fonts: str
    binary: str = ""

    @property
    def executable(self) -> str:
        return self.binary or self.program


def _engine_kind(binary: str) -> str:
    """Which of :data:`ENGINES` a binary path is, or '' if unknown."""
    base = os.path.basename(binary).lower()
    if base.endswith(".exe"):
        base = base[:-4]
    return base if base in ENGINES else ""


def _year_dirs(pattern: str) -> list[str]:
    """Existing directories matching a TeX Live year glob, newest year first."""
    found = [path for path in _glob.glob(pattern) if os.path.isdir(path)]

    def key(path: str) -> tuple[int, str]:
        years = re.findall(r"(?:19|20)\d{2}", path)
        return (int(years[-1]) if years else 0, path)

    return sorted(found, key=key, reverse=True)


def tex_rungs(home: str | None = None, environ=None) -> list[str]:
    """Directories searched for local TeX installations after ``PATH``,
    ordered with full upstream TeX Live and MacTeX ahead of minimal distro
    packages. ``latexLadder`` replaces these rungs when set."""
    environ = os.environ if environ is None else environ
    named = environ.get(LADDER_VARIABLE, "")
    if named:
        return [entry for entry in named.split(os.pathsep) if entry]
    if home is None:
        home = environ.get("HOME") or os.path.expanduser("~")
    rungs: list[str] = []
    if os.name == "nt":
        rungs += _year_dirs(r"C:\texlive\*\bin\windows")
        rungs += _year_dirs(r"C:\texlive\*\bin\win32")
        local_app = environ.get("LOCALAPPDATA", "")
        if local_app:
            rungs.append(os.path.join(local_app, "Programs", "MiKTeX",
                                      "miktex", "bin", "x64"))
        rungs.append(r"C:\Program Files\MiKTeX\miktex\bin\x64")
        app_data = environ.get("APPDATA", "")
        if app_data:
            rungs.append(os.path.join(app_data, "TinyTeX", "bin", "windows"))
        rungs.append(os.path.join(home, ".cargo", "bin"))
    else:
        rungs += _year_dirs("/usr/local/texlive/*/bin/*")
        rungs += _year_dirs("/opt/texlive/*/bin/*")
        rungs += _year_dirs(os.path.join(home, "texlive", "*", "bin", "*"))
        rungs += _year_dirs("/usr/local/texlive/bin/*")
        rungs.append("/Library/TeX/texbin")
        rungs += _year_dirs(os.path.join(home, ".TinyTeX", "bin", "*"))
        rungs += _year_dirs(os.path.join(home, "Library", "TinyTeX", "bin", "*"))
        rungs += [
            os.path.join(home, ".local", "bin"),
            os.path.join(home, ".cargo", "bin"),
            "/opt/homebrew/bin",
            "/usr/local/bin",
            "/usr/bin",
        ]
    seen: list[str] = []
    for entry in rungs:
        if entry and entry not in seen:
            seen.append(entry)
    return seen


def candidates(program: str, environ=None) -> list[str]:
    """Executable builds of ``program`` on this machine: ``PATH`` first, then
    the local TeX installation rungs from :func:`tex_rungs`."""
    environ = os.environ if environ is None else environ
    path = environ.get("PATH", "")
    rungs = tex_rungs(environ=environ)
    names = (program + ".exe", program) if os.name == "nt" else (program,)
    found: list[str] = []
    for name in names:
        for build in toolladder.candidates(name, path, rungs):
            norm = os.path.normpath(build)
            if norm not in found:
                found.append(norm)
    # Fall back to tooldeps.tool_present when PATH lookup was monkeypatched
    # in tests without real executables on disk.
    if not found and tooldeps.tool_present(program):
        found.append(program)
    return found


def _sibling_tool(binary: str, name: str) -> str:
    """Path to a sibling TeX tool (e.g. ``kpsewhich``) beside ``binary``, or
    '' when none exists."""
    folder = os.path.dirname(binary)
    if not folder:
        return ""
    for suffix in (".exe", "") if os.name == "nt" else ("",):
        candidate = os.path.join(folder, name + suffix)
        if os.path.isfile(candidate) and toolladder.executable(candidate):
            return candidate
    return ""


def _kpsewhich_query(binary: str, filenames: Sequence[str]) -> frozenset[str] | None:
    """Which of ``filenames`` are installed in ``binary``'s TeX tree, asked in
    one ``kpsewhich`` call. Returns None when ``kpsewhich`` is unavailable
    (for example Tectonic or a bare program name without a sibling)."""
    kpse = _sibling_tool(binary, "kpsewhich")
    if not kpse:
        return None
    key = (kpse, tuple(filenames))
    with _trying:
        if key in _kpse_cache:
            return _kpse_cache[key]
    try:
        done = subprocess.run(
            [kpse, *filenames],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=_KPSE_SECONDS,
        )
        found = frozenset(
            os.path.basename(line.strip())
            for line in done.stdout.splitlines()
            if line.strip()
        )
    except (OSError, subprocess.TimeoutExpired):
        found = frozenset()
    with _trying:
        _kpse_cache[key] = found
    return found


def _completeness(binary: str) -> tuple[int, int]:
    """Preference rank for a local TeX installation: (has_newcm, pkg_count).
    A full TeX Live or MacTeX installation scores highest; returns (0, 0) when
    no kpsewhich is present so rung order decides."""
    present = _kpsewhich_query(binary, _COMPLETENESS_PROBE)
    if present is None:
        return (0, 0)
    return (1 if "newcomputermodern.sty" in present else 0, len(present))


def installed_packages(found: Engine, packages: Iterable[str]) -> set[str]:
    """Subset of ``packages`` (bare names without ``.sty``) available in
    ``found``. Uses a single ``kpsewhich`` call when possible, assumes
    Tectonic can fetch any package on demand, and falls back to trial
    typesetting otherwise."""
    names = list(dict.fromkeys(packages))
    if not names:
        return set()
    if found.program == "tectonic":
        return set(names)
    stys = [name + ".sty" for name in names]
    present = _kpsewhich_query(found.executable, stys)
    if present is not None:
        return {name for name in names if (name + ".sty") in present}
    return {name for name in names if has_package(found, name)}


def has_package(found: Engine, package: str) -> bool:
    """Whether ``package`` (without ``.sty``) is usable in ``found``."""
    if found.program == "tectonic":
        return True
    present = _kpsewhich_query(found.executable, (package + ".sty",))
    if present is not None:
        return (package + ".sty") in present
    return not _try(
        found,
        "\\documentclass{article}\n\\usepackage{%s}\n" % package,
        "x",
    )


def engine(drawings: bool = False, environ=None,
           packages: Sequence[str] = ()) -> tuple[Engine | None, str]:
    """The best working TeX on this machine, with ``drawings`` one that can
    draw them too and ``packages`` extra packages it must support; None and
    why where there is none."""
    environ = os.environ if environ is None else environ
    override = (environ.get(OVERRIDE_VARIABLE) or "").strip()
    if override:
        if not os.path.isfile(override) or not toolladder.executable(override):
            return None, "%s is not an executable file: %s" % (
                OVERRIDE_VARIABLE, override)
        kind = _engine_kind(override)
        if not kind:
            return None, "%s is not a supported TeX engine (%s): %s" % (
                OVERRIDE_VARIABLE, ", ".join(ENGINES), override)
        for fonts in _FONTS.get(kind, _OPENTYPE):
            found = Engine(kind, fonts, override)
            fault = _try(found, latexsource.preamble(
                book=False, drawings=drawings, fonts=fonts,
                packages=packages), latexsource.SAMPLE)
            if not fault:
                return found, ""
        return None, "%s: %s" % (override, fault)

    named = [enums.shell_lower(name) for name in
             (environ.get(ENGINES_VARIABLE) or "").replace(",", " ").split()]
    order = [name for name in dict.fromkeys(named) if name in ENGINES] or ENGINES
    why = []
    for program in order:
        builds = candidates(program, environ)
        if not builds:
            continue
        fonts_order = _FONTS.get(program, _OPENTYPE)
        resolved: dict[str, tuple[str, str]] = {}

        def probe(build: str, _program: str = program,
                  _fonts_order: Sequence[str] = fonts_order,
                  _resolved: dict[str, tuple[str, str]] = resolved) -> bool:
            last_fault = ""
            for fonts in _fonts_order:
                cand = Engine(_program, fonts, "" if build == _program else build)
                fault = _try(cand, latexsource.preamble(
                    book=False, drawings=drawings, fonts=fonts,
                    packages=packages), latexsource.SAMPLE)
                if not fault:
                    _resolved[build] = (fonts, "")
                    return True
                last_fault = fault
            _resolved[build] = ("", last_fault)
            return False

        def prefer(build: str, _resolved: dict[str, tuple[str, str]] = resolved):
            fonts = _resolved.get(build, ("", ""))[0]
            newcm_rank = 1 if fonts == "newcm" else 0
            comp = _completeness(build)
            rank = (newcm_rank, comp[0], comp[1])
            return rank if any(rank) else False

        climbed = toolladder.climb(builds, probe=probe, prefer=prefer)
        if climbed.fits:
            chosen = climbed.selected
            fonts = resolved[chosen][0]
            return Engine(program, fonts, "" if chosen == program else chosen), ""
        first_fault = resolved.get(climbed.selected, ("", ""))[1]
        if first_fault:
            why.append("%s: %s" % (program, first_fault))
    return None, "; ".join(why) or "none of %s is installed" % ", ".join(order)


def has_language(found: Engine, language: str) -> bool:
    """Whether babel has a file of its own for the language, given by its
    two-letter code, in this TeX."""
    return not _try(found, "\\documentclass{article}\n\\usepackage[%s]{babel}\n"
                    % latexsource.tongue(language), "x")


def _try(found: Engine, preamble: str, body: str) -> str:
    """What is wrong with a page under this engine, "" for nothing. Asked
    once a run."""
    key = found.executable, preamble, body
    with _trying:
        if key not in _tried:
            with tempfile.TemporaryDirectory() as folder:
                fault = typeset(found, preamble, body, folder, _TRY_SECONDS)
            _tried[key] = str(fault) if fault else ""
        return _tried[key]


def _environment(found: Engine | None = None) -> dict[str, str]:
    """TeX writing only to its own folder, with its lines left whole in the
    log. When ``found`` comes from a specific directory, prepend that directory
    to PATH so sibling TeX helpers come from the same installation."""
    env = dict(os.environ, openout_any="p",
               max_print_line="2000", error_line="254", half_error_line="238")
    if found is not None and found.binary:
        folder = os.path.dirname(found.binary)
        if folder:
            current = env.get("PATH", "")
            env["PATH"] = folder + (os.pathsep + current if current else "")
    return env


def _command(program: str, name: str, draft: bool, strict: bool,
             executable: str = "") -> list[str]:
    exe = executable or program
    if program == "tectonic":
        # It stops at a fault by itself, and runs as often as it takes.
        return [exe, "--untrusted", "--keep-logs", name + ".tex"]
    argv = [exe, "-interaction=nonstopmode", "-no-shell-escape"]
    if strict:
        argv.append("-halt-on-error")
    if draft:
        argv.append("-no-pdf" if program == "xelatex" else "-draftmode")
    return [*argv, name + ".tex"]


def _run(found: Engine, folder: str, name: str, seconds: float, *,
         draft: bool = False, strict: bool = False) -> tuple[int, str]:
    """One run over ``name``.tex: its status and its log. ``strict`` stops at
    the first fault."""
    try:
        done = subprocess.run(
            _command(found.program, name, draft, strict, found.executable),
            cwd=folder, timeout=seconds,
            env=_environment(found), stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        status = done.returncode
    except subprocess.TimeoutExpired:
        return 124, "! It did not finish within %d seconds.\nl.0 \n" % seconds
    except OSError as error:
        return 127, "! %s could not be started: %s\nl.0 \n" % (found.executable, error)
    try:
        with open(os.path.join(folder, name + ".log"), encoding="utf-8",
                  errors="replace") as handle:
            return status, handle.read()
    except OSError:
        return status or 1, ""


def _faults(log: str) -> list[Fault]:
    found = []
    for match in _FAULT.finditer(log):
        if match[1].startswith((" ==>", "==>")):
            continue
        at = _AT_LINE.search(match[2])
        near = at[2].strip() if at else ""
        # Within an argument the line is shown whole, and what was being read
        # stands above it.
        inner = re.match(r"\n<argument>(.*\\[A-Za-z@]+) *$", match[2], re.M)
        found.append(Fault(match[1].strip(), int(at[1]) if at else 0,
                           inner[1].strip() if inner else near))
    return found


def typeset(found: Engine, preamble: str, body: str, scratch: str,
            seconds: float = _PAGE_SECONDS) -> Fault | None:
    """What is wrong with ``body`` under ``preamble``, None where it can be
    typeset: the first fault, its line counted in ``body``. References to what
    other pages hold are no fault."""
    with tempfile.TemporaryDirectory(dir=scratch) as folder:
        head = preamble + "\n\\begin{document}\n"
        with open(os.path.join(folder, "page.tex"), "w", encoding="utf-8") as handle:
            handle.write(head + body + "\n\\end{document}\n")
        status, log = _run(found, folder, "page", seconds, draft=True,
                           strict=True)
    faults = _faults(log)
    if faults:
        first = faults[0]
        return first._replace(line=max(0, first.line - head.count("\n")))
    return Fault("LaTeX failed without saying why", 0, "") if status else None


def picture_of(found: Engine, preamble: str, body: str, scratch: str,
               dest: str, dpi: int = 150) -> Fault | None:
    """Draw ``body`` - one drawing - as a PNG of its own size at ``dest``; what
    is wrong with it where it cannot be."""
    head = (preamble + "\\usepackage[active, tightpage]{preview}\n"
            "\\PreviewEnvironment{tikzpicture}\n\\begin{document}\n")
    with tempfile.TemporaryDirectory(dir=scratch) as folder:
        with open(os.path.join(folder, "page.tex"), "w", encoding="utf-8") as handle:
            handle.write(head + body + "\n\\end{document}\n")
        status, log = _run(found, folder, "page", _PAGE_SECONDS, strict=True)
        faults = _faults(log)
        if faults:
            return faults[0]._replace(
                line=max(0, faults[0].line - head.count("\n")))
        if status or not os.path.isfile(os.path.join(folder, "page.pdf")):
            return Fault("LaTeX drew nothing", 0, "")
        stem = dest[:-4] if dest.endswith(".png") else dest
        subprocess.run(["pdftoppm", "-r", str(dpi), "-png", "-singlefile", "--",
                        os.path.join(folder, "page.pdf"), stem],
                       stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)
    return None if os.path.isfile(stem + ".png") \
        else Fault("the drawing could not be shown", 0, "")


def build(found: Engine, folder: str, name: str) -> tuple[bool, list[str]]:
    """Typeset the project's ``name``.tex in ``folder`` as often as its
    references take: whether there is a PDF, and what is worth saying of it.
    What TeX keeps between runs is removed."""
    path = os.path.join(folder, name + ".pdf")
    log, before = "", ""
    for _turn in range(1 if found.program == "tectonic" else _RUNS):
        if runcontext.interrupted():
            break
        _status, log = _run(found, folder, name, _DOCUMENT_SECONDS)
        kept = "".join(_read(os.path.join(folder, name + end))
                       for end in (".aux", ".toc", ".out"))
        if kept == before and not _AGAIN.search(log):
            break
        before = kept
    said = [str(fault) for fault in _faults(log)][:5]
    missing = sorted(set(re.findall(
        r"Missing character: There is no (\S+)(?: \(\S+\))? in font (?!nullfont)",
        log)))
    if missing:
        said.append("its font lacks %d character(s): %s"
                    % (len(missing), " ".join(missing[:20])))
    for end in (".aux", ".log", ".toc", ".out", ".lof", ".lot"):
        try:
            os.remove(os.path.join(folder, name + end))
        except OSError:
            pass
    for part in ("chapters",):
        inner = os.path.join(folder, part)
        for held in os.listdir(inner) if os.path.isdir(inner) else ():
            if held.endswith(".aux"):
                os.remove(os.path.join(inner, held))
    return os.path.isfile(path), said


def _read(path: str) -> str:
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            return handle.read()
    except OSError:
        return ""
