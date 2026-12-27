"""Which of a tool's builds on this machine a run uses.

A tool can be there several times over - on PATH, in the places a hand-installed
build goes - and be able to do the job in one of them and not another. The
places are the ladder's rungs, and it is climbed the same way for every tool:
ffmpeg's builds (:mod:`medialib.lib.ffmpegselect`), and the installed programs
the helper scripts run in (:mod:`medialib.lib.helperenv`).
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from typing import Any, NamedTuple

__all__ = ["Climbed", "candidates", "climb", "executable", "on_path"]


def executable(path: str) -> bool:
    """The execute bit resolves. A DIRECTORY with the bit set passes - which
    is exactly the shape :func:`on_path` itself refuses, so the two checks are
    not the same check."""
    try:
        return os.access(path, os.X_OK)
    except (OSError, ValueError):
        return False


def on_path(name: str, path: str) -> str:
    """The first PATH entry holding a file by that name - a REGULAR file, a
    link to one, whether or not it is executable; a directory wearing the name
    and a broken link are not commands. An empty entry is the current
    directory, and its answer is the relative ``./`` spelling. ``""`` when
    nothing is found."""
    for entry in path.split(os.pathsep):
        if entry:
            candidate = entry + "/" + name
            if os.path.isfile(candidate):
                return candidate
        elif os.path.isfile(os.path.join(os.getcwd(), name)):
            return "./" + name
    return ""


def candidates(name: str, path: str | None, rungs: Sequence[str]) -> list[str]:
    """The builds of ``name`` to consider: that of ``path`` unless None, then the one in each
    directory of ``rungs`` that has one. A path reachable two ways is offered
    once - a duplicate costs a whole extra probe per repeat."""
    seen: list[str] = []
    first = "" if path is None else on_path(name, path)
    for found in [first] + [rung + "/" + name for rung in rungs]:
        if found and executable(found) and found not in seen:
            seen.append(found)
    return seen


class Climbed(NamedTuple):
    """What a climb came to: the build, "" where there is none; whether it
    passed the probe; and whether it is a preferred one."""

    selected: str
    fits: bool
    preferred: bool


def climb(builds: Sequence[str], probe: Callable[[str], Any] | None = None,
          prefer: Callable[[str], Any] | None = None) -> Climbed:
    """The first of ``builds`` that passes ``probe``, or simply the first
    without one.

    ``prefer`` answers a RANK - true or false, or anything else that compares -
    and among the builds the probe accepts the one ranked highest wins, a tie
    going to the earlier rung. A build whose rank is false is not preferred at
    all, and when none is the climb is the one without a preference.

    Where none passes, the first is answered with ``fits`` false: whether to go
    ahead on it is the caller's to say."""
    # Each answer is kept, so the second walk pays for no probe the first made.
    answers: dict[str, bool] = {}

    def fit(build: str) -> bool:
        if build not in answers:
            answers[build] = probe is None or bool(probe(build))
        return answers[build]

    if prefer is not None:
        best, best_rank = "", None
        for build in builds:
            if not fit(build):
                continue
            rank = prefer(build)
            # Strictly higher, so a tie stays with the earlier rung.
            if rank and (best_rank is None or rank > best_rank):
                best, best_rank = build, rank
        if best:
            return Climbed(best, True, True)
    for build in builds:
        if fit(build):
            return Climbed(build, True, False)
    return Climbed(builds[0] if builds else "", False, False)
