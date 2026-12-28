"""The runs a film is encoded in: consecutive whole scenes with one amount of
grain and one quality level, each a stretch one encoder is given.

Up to four steps, each a generator over the one before, so that the first runs are
known while the rest of the film is still being measured:

1. :func:`blocks` collects the scenes of a film (:mod:`medialib.lib.scenecuts`)
   until there is enough of them to be worth measuring;
2. :func:`graded` measures the grain of each block (:mod:`medialib.lib.videograin`);
3. :func:`levelled` finds the quality level that brings each block to what the rest of
   the film looks like (:mod:`medialib.lib.scenequality`);
4. :func:`merged` joins neighbours with about the same settings, as every run costs
   an encoder start and a keyframe.

:func:`runs` is those that are asked for together, reading several stretches of the film
at once.

A scene change found where there is none costs nothing, as most of them lie inside
a block; one that was missed makes two scenes share a setting.
"""

from __future__ import annotations

import collections
import concurrent.futures
import itertools
import math
import statistics
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import NamedTuple

from medialib.lib import (
    encodescore,
    pausecontrol,
    runlog,
    safety,
    scenecuts,
    scenequality,
    videograin,
)
from medialib.lib.scenecuts import Frame

__all__ = [
    "SHORTEST",
    "CLOSE_LEVELS",
    "CLOSE_CHANGES",
    "RUNS_PER_WORKER",
    "SAMPLES",
    "ACCEL_LANES",
    "Block",
    "Run",
    "longest_for",
    "blocks",
    "graded",
    "levelled",
    "merged",
    "runs",
]

# The shortest stretch worth settings of its own, in seconds.
SHORTEST = 20.0

# Neighbours whose grain levels are less than this apart are one run.
CLOSE_LEVELS = 3

# The same for their quality levels.
CLOSE_CHANGES = 2

# How many runs each encoder gets at the least, so that all of them stay busy to
# the end of the film.
RUNS_PER_WORKER = 4

# How many moments of a block it is measured at; their median decides.
SAMPLES = 3

# How many stretches are read at once where the hardware decodes. It is one decoder
# however many ask: ten took as long as four and twice the CPU time.
# The disk sets no limit of its own: a spinning one with nothing else to do kept up
# with ten readers of a 2160p film as a solid one did.
ACCEL_LANES = 4

# The cores that go to one encode made to be scored, and how many of those run at once
# at the most: the encoders of the film run beside them, and at 2160p each takes 2 GB.
_SCORE_CORES = 4
_SCORE_LANES = 4

# The flags a moment's grain is measured with: the threads of a span of film, for
# the same reason. The picture itself is decoded in full.
_PROBE_FLAGS = "-threads %d -filter_complex_threads 1" % scenecuts.SPAN_CORES


class Block(NamedTuple):
    """Consecutive whole scenes. ``start`` is when the first frame is shown and
    ``before`` the frame ahead of it, None for the film's first; ``last`` is the
    last frame and ``end`` the first one after it, or the end of the film."""

    before: float | None
    start: float
    last: float
    end: float
    scenes: tuple               # when each scene in it starts
    fixed: bool = False         # it must begin a run
    grain: int | None = None    # None while not measured, or not measurable
    change: int = 0             # of the quality level, in steps of the CRF

    @property
    def seconds(self) -> float:
        return self.end - self.start


class Run(NamedTuple):
    """One stretch to encode, its times as in :class:`Block`."""

    before: float | None
    start: float
    last: float
    end: float
    scenes: tuple
    grain: int
    final: bool                 # the last of the film
    change: int = 0

    @property
    def seek(self) -> float:
        """Where to seek for ``start`` to be the first frame."""
        return self.start if self.before is None \
            else scenecuts.seek_point(self.before, self.start)


def longest_for(seconds: float, workers: int) -> float:
    """The longest run of a film of ``seconds`` that ``workers`` encoders
    share. Never under two of the shortest blocks: a block is only full at
    :data:`SHORTEST`, and the scene it is in then needs room to end."""
    return max(2 * SHORTEST, seconds / (RUNS_PER_WORKER * max(1, workers)))


# --- blocks -------------------------------------------------------------------

def blocks(frames: Iterable[Frame], end: float, longest: float,
           named: Sequence[float] = ()) -> Iterator[Block]:
    """The film as blocks of whole scenes, at least :data:`SHORTEST` and at most
    ``longest`` seconds each.

    A block begins at the frame nearest each time in ``named``, whatever is
    there. What is left over before one, or at the end of the film, joins the
    block ahead of it and may make that one longer than ``longest``; between two
    named times closer than :data:`SHORTEST` it stays a short block. Where a
    scene goes on for longer than ``longest`` it is split, on black if there is
    any.
    """
    held: Block | None = None
    for block in _collected(frames, end, longest, sorted(named)):
        if held is not None and block.seconds < SHORTEST and not block.fixed:
            held = held._replace(last=block.last, end=block.end,
                                 scenes=held.scenes + block.scenes)
            continue
        if held is not None:
            yield held
        held = block
    if held is not None:
        yield held


def _collected(frames: Iterable[Frame], end: float, longest: float,
               named: list) -> Iterator[Block]:
    before: float | None = None     # the frame ahead of the block
    inside: list[Frame] = []        # the frames of the block
    scenes: list[float] = []
    fixed = False
    wanted = collections.deque(named)

    def close(count: int, until: float, begins: bool) -> Block:
        """The first ``count`` frames as a block, and the rest a new one, which
        a scene ``begins`` or not."""
        nonlocal before, inside, scenes, fixed
        block = Block(before, inside[0].time, inside[count - 1].time, until,
                      tuple(at for at in scenes if at < until), fixed)
        before, inside = inside[count - 1].time, inside[count:]
        scenes = [until] * begins + [at for at in scenes if at > until]
        fixed = False
        return block

    for frame, changes in scenecuts.changes(frames):
        if not inside:
            # A time named before the picture starts is the start.
            while wanted and wanted[0] <= frame.time:
                wanted.popleft()
            inside, scenes = [frame], [frame.time]
            continue
        step = frame.time - inside[-1].time
        asked = False
        while wanted and wanted[0] < frame.time + step / 2:
            wanted.popleft()
            asked = True
        length = frame.time - inside[0].time
        if asked or (changes and length >= SHORTEST):
            yield close(len(inside), frame.time, True)
            fixed = asked
        elif changes:
            scenes.append(frame.time)
        elif length > longest:
            at = _split(inside)
            # The frames of the block after a split run on into it.
            yield close(at, inside[at].time if at < len(inside)
                        else frame.time, False)
        inside.append(frame)
    if inside:
        yield close(len(inside), max(end, inside[-1].time), False)


def _split(inside: Sequence[Frame]) -> int:
    """Where to split frames without a scene change: before the last black one
    that leaves a block of its own on either side of nothing shorter than
    :data:`SHORTEST`, or after all of them."""
    for at in range(len(inside) - 1, 0, -1):
        if inside[at].time - inside[0].time < SHORTEST:
            break
        if inside[at].black:
            return at
    return len(inside)


# --- grain --------------------------------------------------------------------

def graded(found: Iterable[Block], measure: Callable[[float], float | None],
           pool: concurrent.futures.Executor, lanes: int) -> Iterator[Block]:
    """Each block with its grain level, in order. ``measure`` gives the sigma of
    one moment, or None. A block with none that can be measured has the level of
    the one before it, and those before the first that can have its level."""
    unknown: list[Block] = []
    level: int | None = None
    for block, sigmas in _looked_at(found, lambda _block, at: measure(at), pool, lanes):
        if sigmas:
            level = videograin.grain_level_of(statistics.median(sigmas))
        unknown.append(block)
        if level is not None:
            for one in unknown:
                yield one._replace(grain=level)
            unknown.clear()
    yield from (block._replace(grain=0) for block in unknown)


def _looked_at(found: Iterable[Block], look: Callable, pool: concurrent.futures.Executor,
               lanes: int) -> Iterator[tuple]:
    """Each block, in order, with what ``look`` says of its moments, those it has
    nothing to say of left out. The blocks after it are worked on meanwhile."""
    waiting: collections.deque = collections.deque()

    def next_one() -> tuple:
        block, futures = waiting.popleft()
        return block, [said for said in (one.result() for one in futures)
                       if said is not None]

    try:
        for block in found:
            waiting.append((block, [pool.submit(look, block, at)
                                    for at in _moments(block)]))
            while waiting and (len(waiting) * SAMPLES > lanes
                               or all(one.done() for one in waiting[0][1])):
                yield next_one()
        while waiting:
            yield next_one()
    finally:
        for _block, futures in waiting:
            for one in futures:
                one.cancel()


def _moments(block: Block) -> list:
    """Where a block is measured: in the middle of each of its equal parts."""
    return [block.start + block.seconds * (at + 0.5) / SAMPLES
            for at in range(SAMPLES)]


# --- quality ------------------------------------------------------------------

def levelled(found: Iterable[Block], look: Callable, film: scenequality.Film,
             pool: concurrent.futures.Executor, lanes: int) -> Iterator[Block]:
    """Each block with its change of quality, in order. ``look`` gives a block's
    :class:`scenequality.Look` at one moment, or None."""
    for block, looks in _looked_at(found, look, pool, lanes):
        yield block._replace(change=film.settle(looks, block.seconds))


def _film(scorer: scenequality.Scorer, seconds: float, level_at: Callable[[float], int],
          pool: concurrent.futures.Executor) -> scenequality.Film | None:
    """What the blocks of a film are held against: moments spread over it."""
    def both(at: float) -> tuple | None:
        grain = level_at(at)
        plain = scorer.look(at, grain)
        harder = scorer.look(at, grain, scenequality.HARDER) if plain else None
        return (plain, harder) if harder else None

    looks = [pair for pair in pool.map(both, (
        stretch.start for stretch in encodescore.samples(
            seconds, scorer.frames / scorer.seconds, length=scorer.seconds)))
        if pair is not None]
    return scenequality.Film(looks) if looks else None


# --- runs ---------------------------------------------------------------------

def merged(found: Iterable[Block], longest: float) -> Iterator[Run]:
    """The runs: neighbouring blocks joined while all of them are less than
    :data:`CLOSE_LEVELS` and :data:`CLOSE_CHANGES` apart, and together no longer
    than ``longest``."""
    held: list[Block] = []
    for block in found:
        levels = [one.grain or 0 for one in (*held, block)]
        changes = [one.change for one in (*held, block)]
        if held and (block.fixed or max(levels) - min(levels) >= CLOSE_LEVELS
                     or max(changes) - min(changes) >= CLOSE_CHANGES
                     or block.end - held[0].start > longest):
            yield _run(held, final=False)
            held = []
        held.append(block)
    if held:
        yield _run(held, final=True)


def _run(held: Sequence[Block], final: bool) -> Run:
    first, last = held[0], held[-1]
    seconds = sum(one.seconds for one in held) or 1
    # By length, and rounded up as a measured level is.
    grain = sum((one.grain or 0) * one.seconds for one in held) / seconds
    change = sum(one.change * one.seconds for one in held) / seconds
    return Run(first.before, first.start, last.last, last.end,
               tuple(at for one in held for at in one.scenes),
               math.ceil(round(grain, 6)), final, round(change))


def runs(source: str, seconds: float, size: tuple, workers: int,
         named: Sequence[float] = (), decode_accel_args: str = "",
         lanes: int = 0, *, grain: bool = True, grainy: bool = True,
         scorer: scenequality.Scorer | None = None) -> Iterator[Run]:
    """The runs of ``source`` in film order, each as soon as it is known.

    ``seconds`` is how long it is, ``size`` the width and height it is coded at,
    ``workers`` how many encoders share it and ``named`` the times a run must
    begin at. ``lanes`` stretches are read at once; where it is 0, as many as the
    cores allow, or :data:`ACCEL_LANES` where the hardware decodes.

    With ``grain`` each run has the level it was measured at, and with a ``scorer`` a
    change of quality; ``grainy`` says whether the encode takes grain out, which the
    scorer then does too. A film of which nothing can be scored keeps one quality
    level, and with no ``grain`` to settle either has no runs. Nothing comes
    back for a film that cannot be read, and nothing more after an interrupt.
    """
    if not lanes:
        lanes = runlog.jobs_per_core(scenecuts.SPAN_CORES)
        if decode_accel_args:
            lanes = min(lanes, ACCEL_LANES)
    cols, rows = (side // videograin.GRAIN_PROBE_BLOCK for side in size)
    longest = longest_for(seconds, workers)

    def sigma(at: float) -> float | None:
        pausecontrol.wait_while_paused()
        if safety.abort_requested() or cols < 4 or rows < 4:
            return None
        said = videograin.grain_probe_sample(
            source, "%.3f" % at, cols, rows,
            ("%s %s" % (decode_accel_args, _PROBE_FLAGS)).strip())
        return float(said) if said else None

    def level_at(at: float) -> int:
        found = sigma(at) if grainy else None
        return videograin.grain_level_of(found) if found is not None else 0

    def look(block: Block, at: float) -> scenequality.Look | None:
        pausecontrol.wait_while_paused()
        if scorer is None or safety.abort_requested():
            return None
        return scorer.look(at, block.grain or 0)

    pool = concurrent.futures.ThreadPoolExecutor(lanes)
    score_lanes = min(_SCORE_LANES, runlog.jobs_per_core(_SCORE_CORES))
    scoring = concurrent.futures.ThreadPoolExecutor(score_lanes)
    try:
        film = None
        if scorer is not None:
            film = _film(scorer, seconds, level_at, scoring)
            if safety.abort_requested():
                return
            if film is None:
                runlog.log("Scenes: none could be scored, so the film keeps one "
                           "quality level: " + source)
                if not grain:
                    return
            else:
                scorer.film = film
        frames = itertools.chain.from_iterable(scenecuts.film_frames(
            source, seconds, pool, lanes, decode_accel_args))
        found: Iterator[Block] = blocks(frames, seconds, longest, named)
        if grain or (grainy and film is not None):
            found = graded(found, sigma, pool, lanes)
        if film is not None:
            found = levelled(found, look, film, scoring, score_lanes)
        if not grain:
            found = (block._replace(grain=None) for block in found)
        for run in merged(found, longest):
            # What was not read any more looks like the end of the film.
            if safety.abort_requested():
                return
            yield run
    finally:
        scoring.shutdown(cancel_futures=True)
        pool.shutdown(cancel_futures=True)
