r"""LaTeX source typeset with the best TeX there is, and what it says is wrong.

TeX comes as TeX Live, MacTeX, MiKTeX, TinyTeX or Tectonic, whole or with the
half of its packages, so what is here is found by trying: :func:`engine` gives
the first of :data:`ENGINES` that typesets a page with everything the source
needs - or of those the ``latexEngines`` setting names, in its order:

1. ``lualatex``, the engine LaTeX is developed for, with OpenType fonts and all
   of microtype;
2. ``xelatex``, with the same fonts;
3. ``tectonic``, one program that fetches the packages it needs itself;
4. ``pdflatex``, in Latin Modern's older fonts, for a TeX without the OpenType
   ones. It knows the scripts of Europe only.

The first two are tried with New Computer Modern and then with the fonts
unicode-math brings.

The source comes from a model that read it off somebody's document, so what it
may do is held to typesetting: :mod:`medialib.lib.latexsource` takes out the
commands that start a program or read and write a file, and a run here can
start none and write only below its own folder. Reading is not locked here:
LuaLaTeX's font loader reads its tables by their full paths.
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
import threading
from typing import NamedTuple

from medialib.lib import enums, latexsource, runcontext, tooldeps

__all__ = ["ENGINES", "ENGINES_VARIABLE", "Engine", "Fault", "build", "engine",
           "has_language", "picture_of", "typeset"]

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
_FONTS = {"pdflatex": ("type1",)}
_OPENTYPE = ("newcm", "opentype")
# A fetch of packages is the longest a first try takes.
_TRY_SECONDS = 600

_tried: dict[tuple, str] = {}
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
    """A TeX that works here: its program, and the fonts it has
    (:func:`medialib.lib.latexsource.preamble`)."""

    program: str
    fonts: str


def engine(drawings: bool = False, environ=None) -> tuple[Engine | None, str]:
    """The TeX to typeset with, with ``drawings`` one that can draw them too;
    None, and why, where there is none."""
    environ = os.environ if environ is None else environ
    named = [enums.shell_lower(name) for name in
             (environ.get(ENGINES_VARIABLE) or "").replace(",", " ").split()]
    order = [name for name in dict.fromkeys(named) if name in ENGINES] or ENGINES
    why = []
    for program in order:
        if not tooldeps.tool_present(program):
            continue
        for fonts in _FONTS.get(program, _OPENTYPE):
            found = Engine(program, fonts)
            fault = _try(found, latexsource.preamble(
                book=False, drawings=drawings, fonts=fonts),
                latexsource.SAMPLE)
            if not fault:
                return found, ""
        why.append("%s: %s" % (program, fault))
    return None, "; ".join(why) or "none of %s is installed" % ", ".join(order)


def has_language(found: Engine, language: str) -> bool:
    """Whether babel has a file of its own for the language, given by its
    two-letter code, in this TeX."""
    return not _try(found, "\\documentclass{article}\n\\usepackage[%s]{babel}\n"
                    % latexsource.tongue(language), "x")


def _try(found: Engine, preamble: str, body: str) -> str:
    """What is wrong with a page under this engine, "" for nothing. Asked
    once a run."""
    key = found.program, preamble, body
    with _trying:
        if key not in _tried:
            with tempfile.TemporaryDirectory() as folder:
                fault = typeset(found, preamble, body, folder, _TRY_SECONDS)
            _tried[key] = str(fault) if fault else ""
        return _tried[key]


def _environment() -> dict[str, str]:
    """TeX writing only to its own folder, with its lines left whole in the
    log."""
    return dict(os.environ, openout_any="p",
                max_print_line="2000", error_line="254", half_error_line="238")


def _command(program: str, name: str, draft: bool, strict: bool) -> list[str]:
    if program == "tectonic":
        # It stops at a fault by itself, and runs as often as it takes.
        return [program, "--untrusted", "--keep-logs", name + ".tex"]
    argv = [program, "-interaction=nonstopmode", "-no-shell-escape"]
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
        done = subprocess.run(_command(found.program, name, draft, strict),
                              cwd=folder, timeout=seconds,
                              env=_environment(), stdin=subprocess.DEVNULL,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        status = done.returncode
    except subprocess.TimeoutExpired:
        return 124, "! It did not finish within %d seconds.\nl.0 \n" % seconds
    except OSError as error:
        return 127, "! %s could not be started: %s\nl.0 \n" % (found.program, error)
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
