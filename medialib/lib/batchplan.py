"""Shared upfront batch-regularity and chunking estimation.

Both ``convert-audio`` and ``convert-video`` face the same upfront scheduling
trade: cutting a file into chunks wins tail latency when one long file would
otherwise pin a single worker while the rest of the machine drains, but costs
upfront boundary probing and a final join.

This module holds the lightweight largest-first (LPT) queue simulation used to
tell whether a batch is well-balanced across ``workers`` slots on its own, or
whether individual files should be chunked.
"""

import heapq
from collections.abc import Sequence
from typing import NamedTuple

# Below this duration (20 minutes), NVENC encodes stick to one chunk per GPU
# engine so upfront scene-cut probing does not outweigh tail-latency savings.
# At or above it, subdividing further lets per-chunk grain measurement overlap
# the remaining encode and trims end-of-file tail latency.
VIDEO_SUBDIVIDE_MIN_SECONDS = 1200.0
VIDEO_CHUNKS_PER_ENGINE = 3
VIDEO_SUBDIVIDE_CHUNK_SECONDS = 180.0

# Longest clip duration allowed for whole-file parallelization (no chunking)
# in a regular batch of many clips: up to 20 min on hardware NVENC, and only
# very short clips (up to 5 min) on software SVT-AV1.
NVENC_WHOLE_BATCH_MAX_SECONDS = VIDEO_SUBDIVIDE_MIN_SECONDS
SVT_WHOLE_BATCH_MAX_SECONDS = 300.0

# Floating-point tolerance used when testing whether the longest item finishes
# no earlier than the rest of the queue.
_TAIL_EPSILON = 1e-9


class Schedule(NamedTuple):
    """Outcome of simulating a largest-first queue across ``workers`` slots."""

    makespan: float
    average: float
    longest_end: float
    rest_end: float
    tail_fraction: float
    ends_on_longest: bool


def is_tail_dominated(longest_end: float, rest_end: float) -> bool:
    """True when the longest item finishes no sooner than every other item,
    meaning the wall clock waits on that item alone."""
    return longest_end >= rest_end * (1.0 - _TAIL_EPSILON)


def lpt_schedule(weights: Sequence[float], workers: int) -> Schedule:
    """Simulate a largest-processing-time-first queue of positive ``weights``
    across ``workers`` identical parallel slots."""
    positive = [float(weight) for weight in weights if weight > 0]
    if not positive or workers <= 0:
        return Schedule(0.0, 0.0, 0.0, 0.0, 0.0, False)
    width = max(1, int(workers))
    ordered = sorted(positive, reverse=True)
    slots = [0.0] * min(width, len(ordered))
    heapq.heapify(slots)
    longest_end = 0.0
    rest_end = 0.0
    for index, weight in enumerate(ordered):
        start = heapq.heappop(slots)
        end = start + weight
        heapq.heappush(slots, end)
        if index == 0:
            longest_end = end
        elif end > rest_end:
            rest_end = end
    makespan = max(slots)
    average = sum(ordered) / width
    tail_fraction = max(0.0, (makespan - average) / makespan) if makespan > 0 else 0.0
    return Schedule(
        makespan=makespan,
        average=average,
        longest_end=longest_end,
        rest_end=rest_end,
        tail_fraction=tail_fraction,
        ends_on_longest=is_tail_dominated(longest_end, rest_end),
    )


def is_regular_batch(weights: Sequence[float], workers: int, *,
                     min_per_worker: int = 2,
                     max_tail_fraction: float = 0.20) -> bool:
    """True when ``weights`` has enough roughly uniform items that encoding
    whole files in parallel across ``workers`` keeps every slot busy with
    little tail waste (so cutting individual files into chunks does not pay)."""
    if workers <= 1:
        return False
    positive = [float(weight) for weight in weights if weight > 0]
    if len(positive) < min_per_worker * workers:
        return False
    schedule = lpt_schedule(positive, workers)
    return (not schedule.ends_on_longest
            and schedule.tail_fraction <= max_tail_fraction)


def should_parallelize_whole_files(weights: Sequence[float], workers: int,
                                   longest_duration: float, *,
                                   max_duration: float) -> bool:
    """True when a batch of ``weights`` should encode ``workers`` whole files
    in parallel instead of chunking one file at a time: the batch is regular
    across ``workers`` slots and its longest file is under ``max_duration``."""
    return (0.0 < longest_duration < max_duration
            and is_regular_batch(weights, workers))


def video_chunk_count(engines: int, duration: float, *,
                      whole_batch: bool = False) -> int:
    """How many chunks a hardware video encode of ``duration`` seconds is cut
    into for ``engines`` concurrent GPU encoder sessions.

    - A regular batch of short clips (``whole_batch=True``) is not chunked at
      all: files encode whole in parallel across ``engines``.
    - Shorter files (under :data:`VIDEO_SUBDIVIDE_MIN_SECONDS`, ~20 min) get
      one chunk per engine so upfront boundary probing stays minimal.
    - Longer files (20+ min) subdivide up to ``engines * 3`` chunks so
      per-chunk grain measurement overlaps the encode and cuts tail latency.
    """
    if engines <= 1 or whole_batch:
        return 1
    if duration < VIDEO_SUBDIVIDE_MIN_SECONDS:
        return engines
    target = engines * VIDEO_CHUNKS_PER_ENGINE
    by_length = int(duration // VIDEO_SUBDIVIDE_CHUNK_SECONDS)
    return max(engines, min(target, by_length))
