"""Shared hardware-decode slot pool for parallel video reads.

A mixed machine (for example an NVIDIA card beside an Intel iGPU) has more than
one independent hardware video decoder. Parallel read phases — scene-cut
probing, full-film scene scanning, post-encode grain matching, crop/grain
sampling — can spread concurrent ``ffmpeg`` readers across every available
decoder rung instead of queueing everything on one.

Each rung keeps a soft slot budget (priority order: best rung first, then
secondary rungs, round-robin when every slot is busy). Any rung whose read
comes up empty on a given file/codec can be retired with :meth:`DecodePool.disable`
so later reads for that file do not keep retrying an unsupported decoder.
"""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Iterator, Sequence
from typing import TypeAlias

__all__ = [
    "SLOTS_PER_RUNG",
    "DecodeAccel",
    "DecodePool",
    "as_pool",
    "rungs_for",
]

# Default concurrent readers per hardware decode rung before spilling to the
# next rung: two covers dual-NVDEC NVIDIA cards and Intel Gen12+ QuickSync.
SLOTS_PER_RUNG = 2


def rungs_for(*rungs: str) -> tuple[str, ...]:
    """Distinct non-empty decode flag strings in priority order."""
    seen: list[str] = []
    for flags in rungs:
        if flags and flags not in seen:
            seen.append(flags)
    return tuple(seen)


class DecodePool:
    """Thread-safe allocator spreading parallel reads across hardware decode rungs."""

    def __init__(self, rungs: Sequence[tuple[str, int]] = ()) -> None:
        self._lock = threading.Lock()
        self._rungs: list[tuple[str, int]] = [
            (flags, max(1, int(slots))) for flags, slots in rungs if flags
        ]
        self._in_use: list[int] = [0] * len(self._rungs)
        self._rr = 0

    @property
    def capacity(self) -> int:
        with self._lock:
            return sum(slots for _, slots in self._rungs)

    def active_rungs(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(flags for flags, _ in self._rungs)

    def disable(self, flags: str) -> None:
        """Retire ``flags`` from this pool after a failed decode on this file."""
        if not flags:
            return
        with self._lock:
            for idx, (existing, _) in enumerate(self._rungs):
                if existing == flags:
                    self._rungs.pop(idx)
                    self._in_use.pop(idx)
                    break

    @contextlib.contextmanager
    def slot(self) -> Iterator[str]:
        """Claim a decode rung for one read; yields ``""`` for CPU software decode."""
        chosen = ""
        with self._lock:
            if self._rungs:
                picked = None
                for idx, (_, limit) in enumerate(self._rungs):
                    if self._in_use[idx] < limit:
                        picked = idx
                        break
                if picked is None:
                    picked = self._rr % len(self._rungs)
                    self._rr += 1
                self._in_use[picked] += 1
                chosen = self._rungs[picked][0]
        try:
            yield chosen
        finally:
            if chosen:
                with self._lock:
                    for idx, (existing, _) in enumerate(self._rungs):
                        if existing == chosen:
                            self._in_use[idx] = max(0, self._in_use[idx] - 1)
                            break


DecodeAccel: TypeAlias = str | Sequence[str] | DecodePool


def as_pool(accel: DecodeAccel = "",
            slots: int = SLOTS_PER_RUNG) -> DecodePool:
    """Wrap a single flag string, a sequence of rungs, or an existing pool."""
    if isinstance(accel, DecodePool):
        return accel
    if isinstance(accel, str):
        return DecodePool([(accel, slots)] if accel else [])
    return DecodePool([(flags, slots) for flags in rungs_for(*accel)])
