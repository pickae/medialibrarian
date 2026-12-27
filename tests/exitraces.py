"""Two threads after one worker's exit status, made to meet every time.

A forkserver's worker leaves its status in a pipe that can be read once. The
readers check that it is there and then read it. Both are held between the two
here, the one that waits for the worker the longest, so without turns it always
finds the status gone.
"""

import multiprocessing
import multiprocessing.connection
import threading
import time

import pytest

from medialib.lib import workerpool

# Far longer than two threads need to reach the same read.
HELD = 0.3


def exit_with(status: int) -> None:
    raise SystemExit(status)


def hold_reads(monkeypatch) -> None:
    if "forkserver" not in multiprocessing.get_all_start_methods():
        pytest.skip("needs a forkserver")
    from multiprocessing import forkserver
    monkeypatch.setattr(multiprocessing, "Process",
                        multiprocessing.get_context("forkserver").Process)
    read = forkserver.read_signed

    def held(fd):
        time.sleep(HELD if threading.current_thread()
                   is threading.main_thread() else 2 * HELD)
        return read(fd)

    monkeypatch.setattr(forkserver, "read_signed", held)


def while_another_starts(worker, wait):
    """What <wait> returns on a thread of its own, called once <worker> has
    ended and while this thread starts another worker."""
    multiprocessing.connection.wait([worker.sentinel])
    got: list = []
    waiting = threading.Thread(target=lambda: got.append(wait()))
    waiting.start()
    other = workerpool.start_worker(exit_with, (0,), "other")
    waiting.join()
    workerpool.join_all([other])
    return got[0]
