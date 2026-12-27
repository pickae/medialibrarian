"""What convert-audio's queue holds besides the encodes: the work that has to
wait for some of them.

A split file is put together once its last chunk is done. Nothing else waits
for that, and nothing it does not need holds it up: it goes to the front of the
queue the moment it can start.
"""

from __future__ import annotations

import collections
import threading
from collections.abc import Iterable, Iterator
from typing import NamedTuple

from medialib.lib import safety

__all__ = ["FIRST", "Followers", "Rejoin", "with_followers"]

# The size of a job that goes before every encode. What it frees - chunks in
# RAM - is what the encodes after it need.
FIRST = float("inf")

# How often a wait with nothing to wake it looks at the abort flag.
_POLL_SECONDS = 0.5


class Rejoin(NamedTuple):
    """The chunks of a split file put together."""

    track: str
    pieces: int


class Followers:
    """The jobs that become ready when others are done. The queue's producer
    takes them out on its thread, and its dispatch reports the finished jobs
    on another."""

    def __init__(self, separator: str) -> None:
        # What a chunk's fields are joined with: its track, its number, how
        # many there are.
        self._separator = separator
        self._room = threading.Condition()
        self._ready: collections.deque = collections.deque()
        # The jobs handed to the queue that it has not reported done.
        self._out = 0
        self._missing: dict[str, int] = {}

        self._all_listed = False

    def handed_out(self, job) -> None:
        with self._room:
            self._out += 1

    def listed(self) -> None:
        """The jobs that follow no others have all been handed out."""
        self._all_listed = True

    def expand(self, job) -> Iterator:
        """What a job that has become ready puts in the queue: itself."""
        yield job, FIRST

    def done(self, item) -> None:
        """A job has ended, however it ended: a file with a chunk missing is
        still put together, which is what finds that it is too short."""
        with self._room:
            self._out -= 1
            self._ended(item)
            self._room.notify_all()

    def _ended(self, item) -> None:
        """What becomes ready by it. Called with the room held."""
        if isinstance(item, str) and self._separator in item:
            track, _index, total = item.split(self._separator)[:3]
            left = self._missing.get(track, int(total)) - 1
            self._missing[track] = left
            if not left:
                self._ready.append(Rejoin(track, int(total)))

    def take(self, wait: bool = False):
        """The next job that can start, or None: at once without ``wait``,
        and with it once no job is left that another could follow."""
        with self._room:
            while (wait and not self._ready and self._out
                   and not safety.abort_requested()):
                self._room.wait(_POLL_SECONDS)
            return self._ready.popleft() if self._ready else None


def with_followers(jobs: Iterable, followers: Followers) -> Iterator:
    """``jobs``, a producer of (job, size), and in between them what has become
    ready, first: after the last of ``jobs`` until nothing can follow."""
    def ready(wait: bool = False) -> Iterator:
        while (found := followers.take(wait)) is not None:
            if safety.abort_requested():
                return
            for entry in followers.expand(found):
                followers.handed_out(entry[0])
                yield entry

    yield from ready()
    for job, size in jobs:
        yield from ready()
        followers.handed_out(job)
        yield job, size
    followers.listed()
    yield from ready(wait=True)
