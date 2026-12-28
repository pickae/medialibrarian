"""The jobs of convert-audio's queue that wait for others."""

import os
import threading
import time

import pytest

from medialib.cli import convert_audio_books as books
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
        # Until the file is put together, or for as long as it would never be.
        until = time.monotonic() + 30
        while (not os.path.exists(os.path.join(folder, "join"))
               and time.monotonic() < until):
            time.sleep(0.05)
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


class _Run:
    """What the queue asks of the run it belongs to."""

    def __init__(self, output, tracks):
        self.output_dir = str(output)
        self.tracks = tracks
        self.unpacked = {}

    def group_of(self, track):
        return track.replace(os.sep, "/").partition("/")[0]


class _Books:
    def __init__(self, names, unpacked=()):
        self.books = [books.Book(name, name, name) for name in names]
        self.archives = [books.Unpack(name, name + ".zip")
                         for name in unpacked]
        self.stage = "/nowhere"


def _order(jobs, followers):
    """What one worker does, in order: a track by its name, a book or an
    archive by its own."""
    done = []
    workerpool.map(queue.with_followers(jobs, followers), 1, done.append,
                   followers.done, prepared=True, start_after=1)
    return [getattr(job, "group", job) for job in done], done


def test_a_book_is_joined_before_the_encodes_of_others(tmp_path):
    tracks = ["Alpha/1", "Alpha/2", "Bravo/1", "Bravo/2"]
    followers = books.BookFollowers(
        _SEPARATOR, _Books(["Alpha", "Bravo", "Empty"]),
        _Run(tmp_path, tracks), None, str(tmp_path / "total"))
    names, done = _order([(track, 1.0) for track in tracks], followers)
    assert names == ["Empty", "Alpha/1", "Alpha/2", "Alpha", "Bravo/1",
                     "Bravo/2", "Bravo"]
    assert done[3].tracks == ("Alpha/1", "Alpha/2")
    assert (tmp_path / "total").read_text().strip() == "4"


def test_a_book_waits_for_its_split_files_to_be_put_together(tmp_path):
    followers = books.BookFollowers(
        _SEPARATOR, _Books(["Alpha"]), _Run(tmp_path, ["Alpha/1"]), None,
        str(tmp_path / "total"))
    _names, done = _order(_chunks("Alpha/1", 2), followers)
    assert done[2:] == [queue.Rejoin("Alpha/1", 2),
                        books.Book("Alpha", "Alpha", "Alpha", "",
                                   ("Alpha/1",))]


def test_a_file_that_needed_no_job_does_not_hold_up_its_book(tmp_path):
    followers = books.BookFollowers(
        _SEPARATOR, _Books(["Alpha"]), _Run(tmp_path, ["Alpha/1", "Alpha/2"]),
        None, str(tmp_path / "total"))
    names, _done = _order([("Alpha/1", 1.0)], followers)
    assert names == ["Alpha/1", "Alpha"]


def test_an_archives_files_follow_it_into_the_queue(tmp_path, monkeypatch):
    stage = tmp_path / "stage"
    for name in ("Bravo", "Charlie"):
        (stage / name).mkdir(parents=True)
        (stage / name / "1.mp3").write_bytes(b"x")
    monkeypatch.setattr(
        books.rules, "queue_of", lambda state, planner, tracks, total_file:
        ((track.replace(os.sep, "/"), 1.0) for track in tracks))
    # Which needs a tool of its own.
    monkeypatch.setattr(books.rules, "mirror_folders_and_covers",
                        lambda *_args, **_options: None)
    mine = _Books(["Alpha", "Bravo", "Charlie", "Delta"],
                  ["Bravo", "Charlie", "Delta"])
    mine.stage = str(stage)
    run = _Run(tmp_path / "out", ["Alpha/1.mp3"])
    followers = books.BookFollowers(_SEPARATOR, mine, run, None,
                                    str(tmp_path / "total"))
    names, done = _order([("Alpha/1.mp3", 1.0)], followers)
    for name in ("Bravo", "Charlie"):
        first, track, joined = (
            at for at, found in enumerate(names)
            if found in (name, name + "/1.mp3"))
        assert first < track < joined
    # The one that could not be unpacked is a book all the same, with why.
    assert [job.failed for job in done if isinstance(job, books.Book)
            and job.group == "Delta"] == ["its archive could not be unpacked"]
    assert run.unpacked == {"Bravo": str(stage), "Charlie": str(stage)}
    assert (tmp_path / "total").read_text().strip() == "3"
