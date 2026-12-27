"""Which Python a helper script (:mod:`medialib.helpers`) is run by.

A helper declares the packages it needs in its inline metadata, the first of
them the tool it is about. Where that tool is INSTALLED, by pipx, uv or pip, the
helper runs in the tool's own environment, which is there for good. Which
installation is a climb of the tool ladder (:mod:`medialib.lib.toolladder`), as
which ffmpeg is, and what a rung is asked is whether its environment holds
everything the helper declares, in the versions it declares: whisper-ctranslate2
as pip installs it brings a PyAV it cannot open audio with. Below the last rung
is ``pipx run``, which builds an environment of its own and keeps it in a cache
it empties every two weeks.
"""

from __future__ import annotations

import functools
import json
import os
import re
import shutil
import subprocess
import tomllib
from collections.abc import Sequence

from medialib.lib import runlog, toolladder

__all__ = ["command", "installed", "requirements", "script_python",
           "tool_python", "unmet"]

_METADATA = re.compile(r"(?m)^# /// script$\n((?:^#(?: .*)?$\n)+)^# ///$")
_REQUIREMENT = re.compile(r"([A-Za-z0-9._-]+)\s*(.*)$")
_BOUND = re.compile(r"(<=|>=|==|<|>)\s*([0-9]+(?:\.[0-9]+)*)$")

# Asked of the tool's own Python: the version of each package it holds.
_VERSIONS = """
import importlib.metadata as m, json, sys
held = {}
for name in sys.argv[1:]:
    try:
        held[name] = m.version(name)
    except m.PackageNotFoundError:
        pass
print(json.dumps(held))
"""


def requirements(script: str) -> list[str]:
    """The packages a helper's inline metadata declares, in its order."""
    try:
        with open(script, encoding="utf-8") as handle:
            found = _METADATA.search(handle.read())
    except OSError:
        return []
    if not found:
        return []
    text = "\n".join(line[2:] for line in found.group(1).splitlines())
    return list(tomllib.loads(text).get("dependencies", []))


def tool_python(tool: str) -> list | None:
    """The interpreter the ``tool`` on PATH runs under, as the argv that starts
    it, or None when there is none or it cannot be told."""
    script = shutil.which(tool)
    return script_python(script) if script else None


def script_python(script: str) -> list | None:
    """The interpreter an installed tool's ``script`` runs under, as the argv
    that starts it, or None when that cannot be told.

    Its ``#!`` line says, for a pipx or pip install alike; a
    script whose ``#!`` is a shell wrapper (pip writes one for a path too long
    for the kernel) still has its venv's ``python`` beside it.
    """
    try:
        with open(script, "rb") as handle:
            first = handle.readline().decode("utf-8", "replace").strip()
    except OSError:
        return None
    if first.startswith("#!"):
        argv = first[2:].split()
        if argv and "python" in os.path.basename(argv[-1]):
            return argv
    beside = os.path.join(os.path.dirname(os.path.realpath(script)), "python")
    return [beside] if os.access(beside, os.X_OK) else None


def _release(version: str) -> tuple:
    """A version's numbers, for comparing: "18.1.1rc1" is (18, 1, 1), and the
    zeros at its end say nothing."""
    found = re.match(r"[0-9]+(?:\.[0-9]+)*", version)
    numbers = [int(part) for part in found.group().split(".")] if found else []
    while numbers and not numbers[-1]:
        numbers.pop()
    return tuple(numbers)


def unmet(wanted: Sequence[str], held: dict) -> list[str]:
    """The requirements of ``wanted`` that the packages ``held``, name to
    version, do not meet. One written in a way this does not read counts as
    unmet: ``pipx run`` reads it."""
    missing = []
    for requirement in wanted:
        named = _REQUIREMENT.match(requirement)
        name, bounds = named.groups() if named else (requirement, "")
        version = held.get(name)
        if version is None or not all(
                _within(version, bound.strip())
                for bound in bounds.split(",") if bound.strip()):
            missing.append(requirement)
    return missing


def _within(version: str, bound: str) -> bool:
    read = _BOUND.match(bound)
    if not read:
        return False
    have, limit = _release(version), _release(read.group(2))
    return {"<": have < limit, "<=": have <= limit, ">": have > limit,
            ">=": have >= limit, "==": have == limit}[read.group(1)]


def _rungs() -> tuple[str | None, tuple]:
    """The PATH and the directories after it an installed tool is looked for
    in: where pipx, uv, pip and Homebrew put one, for a run whose PATH has none
    of them. ``helperLadder`` stands in for the lot. For PATH too, where
    ``ffmpegLadder`` leaves it alone: what a case stands on PATH is a stub
    pipx, which the host's own WhisperX further along it would be used over."""
    named = os.environ.get("helperLadder", "")
    if named:
        return None, tuple(entry for entry in named.split(os.pathsep) if entry)
    return os.environ.get("PATH", ""), (
        os.environ.get("HOME", "") + "/.local/bin", "/opt/homebrew/bin",
        "/usr/local/bin")


def installed(script: str) -> list | None:
    """The interpreter of the installed tool the helper ``script`` is about,
    as the argv that starts it, or None where there is none that will do."""
    return _installed(script, *_rungs())


@functools.cache
def _installed(script: str, path: str | None, rungs: tuple) -> list | None:
    wanted = requirements(script)
    names = [found.group(1) for found in map(_REQUIREMENT.match, wanted)
             if found]
    if not names:
        return None
    lacking: dict[str, list] = {}

    def holds_it_all(build: str) -> bool:
        lacking[build] = unmet(wanted, _versions(build, names))
        return not lacking[build]

    climbed = toolladder.climb(toolladder.candidates(names[0], path, rungs),
                               holds_it_all)
    if climbed.fits:
        return script_python(climbed.selected)
    if climbed.selected:
        missing = lacking[climbed.selected]
        runlog.detail("%s is not used, pipx's cached environment is: it lacks "
                      "%s" % (climbed.selected, ", ".join(missing)))
    return None


def _versions(build: str, names: Sequence[str]) -> dict:
    """The version of each package of ``names`` in the environment of the
    installed tool ``build``, those it does not hold left out."""
    python = script_python(build)
    if python is None:
        return {}
    try:
        asked = subprocess.run([*python, "-c", _VERSIONS, *names],
                               stdin=subprocess.DEVNULL, capture_output=True,
                               text=True)
        return dict(json.loads(asked.stdout))
    except (OSError, ValueError):
        return {}


def command(pipx_run: Sequence[str]) -> list:
    """The argv that starts a helper: ``pipx_run``, the ``pipx run`` one that
    ends in the helper's path, or the installed tool's Python with that
    helper."""
    python = installed(pipx_run[-1])
    return [*python, pipx_run[-1]] if python else list(pipx_run)
