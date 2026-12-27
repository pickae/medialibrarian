"""The jobs of convert-audio's queue that wait for others."""

import os
import threading
import time

import pytest

from medialib.cli import convert_audio_queue as queue
from medialib.lib import safety, workerpool

pytestmark = pytest.mark.pure

_SEPARATOR = "\x1f"


def _chunks(track, total):
    return [(_SEPARATOR.join([track, str(at), str(total), "0", "1"]), 1.0)
            for at in range(total)]


@pytest.fixture(autouse=True)
def _abort(monkeypatch, tmp_path):
    monkeypatch.delenv("ABORT_FLAG", raising=False)
    safety.init_abort_flag(str(tmp_path / "abortRequested"))


def test_a_split_file_is_put_together_before_the_encodes_left():
    """One worker, so the order is the queue's own."""
    jobs = [*_chunks("Alpha.mp3", 2), ("Bravo.mp3", 1.0), ("Charlie.mp3", 1.0)]
    followers = queue.Followers(_SEPARATOR)
    done = []
    workerpool.map(queue.with_followers(jobs, followers), 1, done.append,
                   followers.done, prepared=True)
    assert done == [jobs[0][0], jobs[1][0], queue.Rejoin("Alpha.mp3", 2),
                    "Bravo.mp3", "Charlie.mp3"]


def test_the_last_jobs_followers_are_still_done():
    followers = queue.Followers(_SEPARATOR)
    done = []
    workerpool.map(queue.with_followers(_chunks("Alpha.mp3", 3), followers), 1,
                   done.append, followers.done, prepared=True)
    assert done[-1] == queue.Rejoin("Alpha.mp3", 3)


def _note(folder, job):
    """A worker's job: what it was, and when it started and ended."""
    name = "join" if isinstance(job, queue.Rejoin) else job.split(
        _SEPARATOR)[1 if _SEPARATOR in job else 0]
    began = time.time()
    if name == "3":
        time.sleep(2)
    with open(os.path.join(folder, name), "w") as handle:
        handle.write("%f %f" % (began, time.time()))
    if name == "1":
        os._exit(1)


def test_it_waits_for_no_other_file(tmp_path):
    """Two workers: the file of three chunks is put together while the long
    job goes on - and though one of its chunks was lost, since only putting it
    together shows that it is too short."""
    import functools
    jobs = [("3", 9.0),
            *_chunks("Alpha.mp3", 3)]
    followers = queue.Followers(_SEPARATOR)
    try:
        outcome = workerpool.map(
            queue.with_followers(jobs, followers), 2,
            functools.partial(_note, str(tmp_path)), followers.done,
            prepared=True, start_after=1)
        assert len(outcome.failed) == 1
    finally:
        workerpool.forget_failures()

    def times(name):
        return [float(v) for v in (tmp_path / name).read_text().split()]

    assert times("join")[0] > times("2")[1]
    assert times("join")[0] < times("3")[1]


def test_fewer_jobs_than_workers_do_not_wait_for_each_other(tmp_path):
    """The queue must not wait for a full buffer, which only these jobs could
    fill once they are done."""
    import functools
    followers = queue.Followers(_SEPARATOR)
    outcome = workerpool.map(
        queue.with_followers(_chunks("Alpha.mp3", 1), followers), 8,
        functools.partial(_note, str(tmp_path)), followers.done,
        prepared=True, start_after=1)
    assert outcome.ok
    assert sorted(path.name for path in tmp_path.iterdir()
                  if path.name != "abortRequested") == ["0", "join"]


def test_a_stopped_run_waits_for_nothing():
    followers = queue.Followers(_SEPARATOR)
    producer = queue.with_followers(_chunks("Alpha.mp3", 2), followers)
    next(producer)
    next(producer)
    threading.Timer(0.1, safety.request_abort).start()
    assert list(producer) == []
