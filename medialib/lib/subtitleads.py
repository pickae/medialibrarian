"""Advertising taken out of a subtitle, by subcleaner - and by a language model
when subcleaner has no word list for the language or is not installed.

A subtitle from a public catalogue often carries cues of its own that are not
the film's: who ripped or synced it, the site it came from, an invitation to
become a member - usually just before the film starts or after it ends.
subcleaner (https://github.com/KBlixt/subcleaner) knows them by the words they
use, per language, and by where they sit, and removes the cues it is sure of.

Where subcleaner has a profile for a language it always runs first and the
model is never asked. When subcleaner refuses the language for want of a word
list, or is absent, :mod:`medialib.lib.aisubtitleads` may ask a language model
to spot advert cues in the first and last 20 cues. Both are optional: without
either a subtitle keeps whatever it came with. Several subtitles cleaned
together (:func:`clean_many`) are asked about in batches, not one request
each.
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Callable, Sequence

from medialib.lib import aisubtitleads, toolcapture, tooldeps

TOOL = "subcleaner"

# What subcleaner says of a language it has no word list for, when its
# configuration asks for one (it does, unless told otherwise): it then leaves
# the subtitle as it was.
_NO_PROFILE = "have no regex profile"

# The languages already said to go uncleaned, so a run says it once each.
_said_unprofiled: set = set()


def available() -> bool:
    return tooldeps.tool_present(TOOL)


def _cues(srt: str) -> int | None:
    try:
        with open(srt, encoding="utf-8", errors="replace") as text:
            return sum(1 for line in text if "-->" in line)
    except OSError:
        return None


def clean(srt: str, language_code: str, log: Callable[[str], None], *,
          meter_file: str = "") -> int:
    """Take the advertising out of ``srt`` in place, and return how many cues
    went: 0 when there was none, or neither subcleaner nor a language model
    cleaned it.

    Deterministic subcleaner always runs first when available; the language
    model (:mod:`medialib.lib.aisubtitleads`) is asked only when subcleaner is
    not installed or reports that it has no profile for ``language_code``. A
    language subcleaner refuses to clean and no model handles is said once a
    run, through ``log``, which puts the language in front."""
    if not available():
        return aisubtitleads.clean(srt, language_code, log,
                                   meter_file=meter_file)
    before = _cues(srt)
    outcome = _subcleaner(srt, language_code)
    if outcome == _FAILED:
        return aisubtitleads.clean(srt, language_code, log,
                                   meter_file=meter_file)
    if outcome == _UNPROFILED:
        result = aisubtitleads.clean_file(srt, language_code, log,
                                          meter_file=meter_file)
        if result.asked:
            return result.removed
        _say_unprofiled(language_code, log)
    return _taken(before, srt)


def clean_many(jobs: Sequence[aisubtitleads.Job], *,
               meter_file: str = "") -> list[int]:
    """:func:`clean` for several subtitles - a film's or an episode's
    languages - how many cues went from each, in order.

    subcleaner runs on each in turn as :func:`clean` runs it; those left for
    the language model are asked about together
    (:func:`aisubtitleads.clean_files`) rather than one request each."""
    removed = [0] * len(jobs)
    for_model: list[int] = []
    unprofiled: dict[int, int | None] = {}
    present = available()
    for index, job in enumerate(jobs):
        if not present:
            for_model.append(index)
            continue
        before = _cues(job.srt)
        outcome = _subcleaner(job.srt, job.language_code)
        if outcome == _FAILED:
            for_model.append(index)
        elif outcome == _UNPROFILED:
            for_model.append(index)
            unprofiled[index] = before
        else:
            removed[index] = _taken(before, job.srt)
    results = aisubtitleads.clean_files([jobs[index] for index in for_model],
                                        meter_file=meter_file)
    for index, result in zip(for_model, results, strict=True):
        if result.asked or index not in unprofiled:
            removed[index] = result.removed
            continue
        job = jobs[index]
        _say_unprofiled(job.language_code, job.log)
        removed[index] = _taken(unprofiled[index], job.srt)
    return removed


# What subcleaner came to on a subtitle: it ran, it has no word list for the
# language, or it could not be started.
_RAN, _UNPROFILED, _FAILED = "ran", "unprofiled", "failed"


def _subcleaner(srt: str, language_code: str) -> str:
    """Run subcleaner on ``srt`` in place, and say what it came to."""
    try:
        done = toolcapture.watched(
            [TOOL, os.path.abspath(srt), "--language", language_code,
             "--silent", "--no-log"], announce=False,
            skipped="the subtitle was not cleaned of adverts",
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, errors="replace")
    except OSError:
        return _FAILED
    if _NO_PROFILE in (done.stdout or ""):
        return _UNPROFILED
    return _RAN


def _say_unprofiled(language_code: str, log: Callable[[str], None]) -> None:
    if language_code not in _said_unprofiled:
        _said_unprofiled.add(language_code)
        log("WARNING: not cleaned of adverts, subcleaner has no word list "
            "for this language - set require_language_profile = false in its "
            "subcleaner.conf to clean it by the words every language shares")


def _taken(before: int | None, srt: str) -> int:
    """How many cues ``srt`` has lost since it had ``before``."""
    after = _cues(srt)
    if before is None or after is None:
        return 0
    return max(0, before - after)
