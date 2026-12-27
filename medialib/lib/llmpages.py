"""Showing pages to a vision model: one loop for every check that asks the same
question of many pages - which are ads, what each starts, which are blank.

The pages are made ready side by side, shown in batches, as many requests at
once as the model takes, and a page one model did not answer is asked of the
next. What to ask, what an answer means and what to say of a page stay with
each check.
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

from medialib.lib import (
    imagecodecs,
    imagemagick,
    llmbatch,
    llmclient,
    modelmeter,
    runlog,
    safety,
)

__all__ = ["LOOK_GEOMETRY", "ALWAYS", "IF_READABLE", "NEVER", "Look", "ask",
           "is_direct_picture", "prepared", "span"]

# Sharp enough to read small lettering, cover thumbnails and web addresses,
# while keeping vision token usage modest.
LOOK_GEOMETRY = "1024x1024"

# How many pages are made ready to look at side by side.
_PREPARE_THREADS = 4

# What :func:`prepared` gives for a picture that could not be converted: the
# picture itself, the picture where vision APIs take its format, or nothing.
ALWAYS, IF_READABLE, NEVER = "always", "if readable", "never"


def is_direct_picture(path: str) -> bool:
    """Whether ``path`` is a non-empty JPEG, PNG, GIF or WebP file, the four
    formats vision APIs take."""
    try:
        with open(path, "rb") as handle:
            head = handle.read(12)
    except OSError:
        return False
    return (
        head.startswith(b"\xff\xd8\xff")
        or head.startswith(b"\x89PNG")
        or head[:4] == b"GIF8"
        or (head[:4] == b"RIFF" and head[8:12] == b"WEBP")
    )


def prepared(path: str, dest: str, *, geometry: str = LOOK_GEOMETRY,
             original: str) -> str:
    """``path`` as a JPEG no larger than ``geometry`` at ``dest``, which every
    vision API takes - an AVIF, an SVG or a huge scan is not. Where it cannot
    be converted, ``path`` or "" as ``original`` says."""
    try:
        subprocess.run(
            imagemagick.convert_argv([
                "-quiet", imagecodecs.coder_prefixed(path) + "[0]",
                "-resize", geometry + ">", "-quality", "85", dest]),
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, timeout=120)
    except (OSError, subprocess.SubprocessError):
        pass
    else:
        if is_direct_picture(dest):
            return dest
    if original == ALWAYS or (original == IF_READABLE
                              and is_direct_picture(path)):
        return path
    return ""


def span(numbers: Sequence[int], singular: str = "page",
         plural: str = "pages") -> str:
    """``page 5`` / ``pages 1-8`` / ``pages 3, 6, 8``."""
    if len(numbers) == 1:
        return "%s %d" % (singular, numbers[0])
    if list(numbers) == list(range(numbers[0], numbers[0] + len(numbers))):
        return "%s %d-%d" % (plural, numbers[0], numbers[-1])
    return "%s %s" % (plural, ", ".join(str(n) for n in numbers))


class Look(NamedTuple):
    """What came of showing pages to the models."""

    # Each page's answer, "" for one that got none.
    answers: list[str]
    # The pages a model was asked about, or was to be when it failed; not one
    # that could not be made ready.
    tried: set[int]


def ask(
    paths: Sequence[str],
    *,
    models: Sequence[llmclient.Llm],
    system: str,
    group: Callable[[Sequence[int]], str],
    alone: Callable[[Sequence[int]], str | Sequence[str]],
    batch: Callable[[llmclient.Llm], int],
    prepare: Callable[[str, str], str],
    purpose: str,
    failed: Callable[[str, Exception, Sequence[int]], None],
    unprepared: Callable[[int], None] | None = None,
    unanswered: Callable[[int, str], None] | None = None,
    unreadable: Callable[[str], bool] | None = None,
    apart: Callable[[str], bool] | None = None,
    suffix: str = ".look.jpg",
    scratch: str = "",
    meter_file: str = "",
    tally: modelmeter.Tally | None = None,
    twice: bool = False,
) -> Look:
    """The vision ``models``' answer about each page of ``paths``.

    ``batch`` pages are shown a request, asked about with ``group`` of their
    page numbers (counted from 1), or with ``alone`` of them, a page at a time
    (:meth:`llmclient.Llm.ask_pictures`), as many requests at once as the
    model takes (:meth:`llmclient.Llm.lanes`). ``prepare`` makes a page ready
    beside it, under its name and ``suffix``, or in the folder ``scratch``.

    An answer ``unreadable`` says yes to is none: that page alone is asked about
    again, and then of the next model. A picture ``apart`` says yes to is shown
    in a request of its own, as a server that refuses one picture refuses the
    whole request. With ``twice``, the pages the models left are asked about once
    more, of the best model that answered others.

    Told as it happens, with pages counted from 0: ``unprepared`` of a page
    that could not be made ready, which is not asked about; ``unanswered`` of
    a page and the model's name; ``failed`` of a model's name, its error and
    the pages still waiting. The requests are counted under ``purpose``, in
    ``meter_file`` for the run and in ``tally``."""
    count = len(paths)
    dests = [os.path.join(scratch, "%d%s" % (at, suffix)) if scratch
             else path + suffix for at, path in enumerate(paths)]
    pictures = [""] * count
    answers = [""] * count
    tried: set[int] = set()
    lost: set[int] = set()
    used = modelmeter.Usage()

    def waiting() -> list[int]:
        return [at for at in range(count) if at not in lost and not answers[at]]

    def make_ready(some: Sequence[int]) -> None:
        with ThreadPoolExecutor(_PREPARE_THREADS) as pool:
            for at, picture in zip(some, pool.map(
                    lambda at: prepare(paths[at], dests[at]), some),
                    strict=True):
                pictures[at] = picture
                if not picture:
                    lost.add(at)
                    if unprepared is not None:
                        unprepared(at)

    ladder = list(models)
    able: list[llmclient.Llm] = []
    try:
        while ladder:
            llm = ladder.pop(0)
            pending = waiting()
            if not pending:
                break
            try:
                with llm.serving(runlog.detail) as bound:
                    # The server may hold another model than the roster says.
                    if not bound.sees_images():
                        runlog.detail("    %s does not see pictures"
                                      % (bound.model or llm.name))
                        continue
                    todo = [at for at in pending if not pictures[at]]
                    if todo:
                        make_ready(todo)

                    def show(some: Sequence[int],
                             bound: llmclient.Llm = bound,
                             model: str = llm.name) -> None:
                        tried.update(some)
                        numbers = [at + 1 for at in some]
                        again: dict = {} if unreadable is None else {
                            "reask": lambda _at, text: unreadable(text)}
                        with used.spans.timing():
                            found = bound.ask_pictures(
                                system, group(numbers), alone(numbers),
                                [pictures[at] for at in some], used.tally,
                                objects=True, **again)
                        for at, text in zip(some, found, strict=True):
                            if text and not (unreadable is not None
                                             and unreadable(text)):
                                answers[at] = text
                            elif unanswered is not None:
                                unanswered(at, model)

                    left = waiting()
                    single = [at for at in left
                              if apart is not None and apart(pictures[at])]
                    llmclient.at_once(
                        [*llmbatch.split([at for at in left if at not in single],
                                         batch(bound)),
                         *([at] for at in single)], show, bound.lanes())
            except llmclient.LlmError as error:
                left = waiting()
                tried.update(left)
                failed(llm.name, error, left)
            if len(waiting()) < len(pending):
                able.append(llm)
            if twice and not ladder and able:
                ladder, twice = able[:1], False
    finally:
        for path, dest, picture in zip(paths, dests, pictures, strict=True):
            if dest != path:
                safety.remove_quietly(dest)
            if picture and picture not in (path, dest):
                safety.remove_quietly(picture)
        if used.requests:
            runlog.detail("    " + used.line(purpose))
            if meter_file:
                modelmeter.record(meter_file, used.spans, used.tally)
            if tally is not None:
                tally.merge(used.tally)
    return Look(answers, tried - lost)
