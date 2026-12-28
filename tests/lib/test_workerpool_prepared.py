"""The white box for medialib/lib/workerpool.py's prepared queue.

The property that matters is the one a queue of items that have to be prepared
cannot have: the preparation runs beside the run, not in front of it. The queue
loads a buffer of prepared items, starts the workers on it, and tops the buffer
up as it is spent - so a freed slot is refilled at once with the longest of
what is left, and a worker that goes idle on an empty buffer is said out loud.

The workers are real processes, because that is what the queue waits on: the
sentinel a fork leaves behind is the whole mechanism, and a thread or a stub
would test something else. The producer is a plain generator in this process,
the way the run that feeds it runs, consumed on the queue's own thread.
"""

import os
import threading
import time

import pytest

from medialib.lib import workerpool

pytestmark = pytest.mark.fs

# Long enough that a loaded machine does not trip it, short enough that a
# broken interleaving fails rather than hangs.
LIMIT = 20.0


def _wait_for(path: str, timeout: float = LIMIT) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if os.path.exists(path):
            return True
        time.sleep(0.01)
    return False


def _mark(directory: str, name: str) -> None:
    open(os.path.join(directory, name), "w").close()


@pytest.fixture(autouse=True)
def _a_fresh_tally():
    """The tally is the RUN's, and a test is not a run: each case starts with an
    empty one and leaves one behind."""
    workerpool.forget_failures()
    yield
    workerpool.forget_failures()


def _run(producer, *args, **kwargs):
    """The queue fed by a producer of ``(item, size)``."""
    return workerpool.run(producer, *args, prepared=True, **kwargs)


# --- the buffer, and what a freed slot is given --------------------------------


def _step(directory: str, kind: str) -> None:
    """One worker. Which of the three it is decides what it does.

    ``slow`` runs until ``late`` releases it, ``quick`` exists only to free a
    slot, and ``late`` records whether it got that slot while ``slow`` was still
    holding the other one.
    """
    if kind == "slow":
        _mark(directory, "slow.start")
        _wait_for(os.path.join(directory, "release"))
        _mark(directory, "slow.end")
    elif kind == "late":
        _wait_for(os.path.join(directory, "slow.start"))
        if not os.path.exists(os.path.join(directory, "slow.end")):
            _mark(directory, "overlapped")
        _mark(directory, "release")
    else:
        _mark(directory, "quick.end")


def test_a_freed_slot_is_refilled_while_the_slow_worker_still_runs(tmp_path):
    directory = str(tmp_path)
    prepared = []

    def producer():
        for kind in ("slow", "quick", "late"):
            prepared.append(kind)
            yield kind, 0

    _run(producer(), 2, _step, lambda kind: (directory, kind))

    assert prepared == ["slow", "quick", "late"]
    assert (tmp_path / "overlapped").exists(), (
        "the third item waited for the first to finish: the queue is batching")
    assert (tmp_path / "slow.end").exists()


def test_the_run_uses_no_cpu_while_the_last_workers_work():
    """Everything is prepared, so only the workers' ends are left to wait for."""
    before = time.process_time()
    _run(iter([("a", 0), ("b", 0)]), 2, time.sleep, lambda _item: (3,))
    assert time.process_time() - before < 1


def _append(directory: str, name: str) -> None:
    with open(os.path.join(directory, "dispatched"), "a") as handle:
        handle.write(name + "\n")


def test_a_freed_slot_is_given_the_longest_item_left(tmp_path):
    """The buffer is kept from the largest of the prepared items to the
    smallest, so the longest of the run is done while the workers are still
    full rather than left to the tail of it."""
    directory = str(tmp_path)
    sizes = {"small": 1, "large": 30, "medium": 10}

    def producer():
        for name in ("small", "large", "medium"):
            yield name, sizes[name]

    _run(producer(), 1, _append, lambda name: (directory, name))

    assert (tmp_path / "dispatched").read_text().split() \
        == ["large", "medium", "small"]


def test_each_item_is_reported_once_its_worker_has_ended(tmp_path):
    """On the dispatch's own thread, after the worker's output is there."""
    directory = str(tmp_path)
    ended = []

    def producer():
        for name in ("a", "b", "c"):
            yield name, 1

    def seen(name):
        assert (tmp_path / "dispatched").read_text().count(name + "\n") == 1
        ended.append((name, threading.current_thread()))

    _run(producer(), 2, _append, lambda name: (directory, name),
                     on_done=seen)
    assert sorted(name for name, _thread in ended) == ["a", "b", "c"]
    assert {thread for _name, thread in ended} == {threading.current_thread()}


def _record_seen(directory: str, name: str) -> None:
    time.sleep(0.05)
    seen = sum(1 for entry in os.listdir(directory)
               if entry.startswith("prepared."))
    with open(os.path.join(directory, "seen.%s" % name), "w") as handle:
        handle.write("%d\n" % seen)


def test_no_worker_starts_before_the_buffer_is_loaded(tmp_path):
    """The start costs the buffer and nothing more of the preparation: no
    worker can find fewer prepared items than the buffer holds, and the item
    prepared while the workers run is the one that finds more."""
    directory = str(tmp_path)
    items = ["w%d" % index for index in range(1, 6)]

    def producer():
        for index, item in enumerate(items):
            if index == 4:
                # the last item is prepared while the workers already run:
                # slow enough that it cannot be ready before they are
                time.sleep(2.0)
            _mark(directory, "prepared.%d" % (index + 1))
            yield item, 0

    _run(producer(), 2, _record_seen,
                     lambda item: (directory, item))

    counts = {}
    for item in items:
        path = tmp_path / ("seen.%s" % item)
        assert path.exists()
        counts[item] = int(path.read_text())
    # the buffer is four: nothing started before the fourth mark was down
    assert min(counts.values()) == 4
    # and the late item was prepared after the first workers had started
    assert counts["w5"] == 5


def _done_after(directory: str, name: str, seconds: float) -> None:
    time.sleep(seconds)
    _mark(directory, "done.%s" % name)


def test_preparation_is_interleaved_with_the_run(tmp_path):
    """The third item is prepared only after the first worker has finished -
    a mark that could not exist if the preparation had run in front of the
    run, where no worker had run yet."""
    directory = str(tmp_path)

    def producer():
        yield "first", 0
        yield "second", 0
        if _wait_for(os.path.join(directory, "done.first"), timeout=5.0):
            _mark(directory, "interleaved")
        yield "third", 0

    _run(producer(), 1, _done_after,
                     lambda name: (directory, name, 0.1))

    assert (tmp_path / "interleaved").exists()


def test_a_slow_preparation_does_not_hold_back_the_buffer(tmp_path):
    """The items already in the buffer run while the producer is stuck on the
    next one - convert-audio planning its chunked files behind its seed - rather
    than waiting for that one pull to return."""
    directory = str(tmp_path)

    def producer():
        yield "first", 0
        yield "second", 0
        if _wait_for(os.path.join(directory, "done.second"), timeout=5.0):
            _mark(directory, "not-held-back")
        yield "third", 0

    _run(producer(), 1, _done_after,
                     lambda name: (directory, name, 0.1))

    assert (tmp_path / "not-held-back").exists(), (
        "the buffered item waited for the producer: the dispatch is blocked "
        "inside the pull")
    assert (tmp_path / "done.third").exists()


def _raise_in_producer():
    yield "a", 0
    raise RuntimeError("the producer's own bug")


def test_what_the_producer_raises_is_raised_by_the_run(tmp_path):
    with pytest.raises(RuntimeError, match="producer's own bug"):
        _run(_raise_in_producer(), 1, _mark,
                         lambda item: (str(tmp_path), item))


# --- what the queue ends with --------------------------------------------------


def test_an_empty_queue_runs_nothing(tmp_path):
    directory = str(tmp_path)
    lines = []
    outcome = _run(iter(()), 2, _mark,
                               lambda item: (directory, item),
                               log=lines.append)

    assert outcome.ok
    assert not outcome.aborted
    assert list(tmp_path.iterdir()) == []
    assert lines == []


def test_a_run_already_aborting_never_pulls_the_producer(tmp_path, monkeypatch):
    flag = tmp_path / "abort"
    flag.write_text("")
    monkeypatch.setenv("ABORT_FLAG", str(flag))
    directory = str(tmp_path)

    def producer():
        _mark(directory, "pulled")
        yield "a", 0

    outcome = _run(producer(), 2, _mark,
                               lambda item: (directory, item))

    assert outcome.aborted
    assert not (tmp_path / "pulled").exists()


def _abort_if(directory: str, name: str, flag: str) -> None:
    _mark(directory, name + ".ran")
    if name == "a":
        # what safety.request_abort() writes in a worker that sees the run's
        # ABORT_FLAG - which the run sets before any worker is forked, and a
        # forkserver started before the test set it would not have inherited
        open(flag, "ab").close()


def test_an_abort_mid_run_stops_the_dispatch_not_the_workers(
        tmp_path, monkeypatch):
    """The interrupt stops the DISPATCH - the preparation included - and the
    item already running is waited for, not killed."""
    flag = tmp_path / "abort"
    monkeypatch.setenv("ABORT_FLAG", str(flag))
    directory = str(tmp_path)

    def producer():
        yield "a", 0
        yield "b", 0

    outcome = _run(producer(), 1, _abort_if,
                               lambda name: (directory, name, str(flag)))

    assert (tmp_path / "a.ran").exists()
    assert not (tmp_path / "b.ran").exists()
    assert outcome.aborted


def _explode(_name: str) -> None:
    raise RuntimeError("the worker's own bug")


def test_a_dead_worker_is_counted_and_named():
    outcome = _run(iter([("boom", 0)]), 1, _explode,
                               lambda item: (item,))

    assert outcome.failed == [("boom", "exited with status 1")]
    assert not outcome.ok
    assert not outcome.aborted


# --- what the queue says -------------------------------------------------------


def _hold_b(directory: str, name: str) -> None:
    # "a" is done at once and frees its slot; "b" holds the other one until the
    # producer is about to hand over "c", so the dry stretch is one slot wide
    # however long the machine takes to start either of them
    if name == "b":
        _wait_for(os.path.join(directory, "c.ready"))


def test_the_queue_says_its_prefill_its_start_and_a_buffer_that_ran_dry(
        tmp_path, monkeypatch):
    """At a buffer of one per worker, one worker finishes before the next item
    is ready, and the empty slot waits on the preparation: the queue says so
    once, beside the pre-fill and the start it already said.

    Nothing here is left to how fast the machine is. A producer that merely
    slept before "c" assumed the workers had started, finished and been reaped
    within that sleep, and a slow runner that spent it forking them saw "c"
    arrive while both slots were still busy - no dry stretch, no line. The
    producer instead holds "c" back until the dispatch has been seen waiting
    on ONE worker: that wait comes only after "a" was reaped with the buffer
    empty, which is the moment the queue counts the idle slot, so "c" is
    certain to arrive into a stretch already counted. "b" holding its slot
    until then is what keeps the count at one - a pool that had reaped both
    would be waiting on none, and count two.
    """
    directory = str(tmp_path)
    lines = []
    waiting_on_one = threading.Event()
    reap_one = workerpool.reap_one

    def watched(running, *rest):
        if len(running) == 1:
            waiting_on_one.set()
        return reap_one(running, *rest)

    monkeypatch.setattr(workerpool, "reap_one", watched)

    def producer():
        yield "a", 0
        yield "b", 0
        # raised in the producer, which the run raises in turn: a dispatch
        # that never got as far as the dry slot fails here, not as a hang
        assert waiting_on_one.wait(LIMIT), (
            "the dispatch never waited on the one worker left")
        _mark(directory, "c.ready")
        # the last item: one more after it could find a second dry stretch
        # if "b" and "c" were both reaped before it was ready
        yield "c", 0

    _run(producer(), 2, _hold_b,
                     lambda name: (directory, name),
                     buffer_factor=1, log=lines.append)

    assert lines == [
        "Queue: pre-filling the buffer of 2 item(s) ...",
        "Queue: buffer loaded, starting 2 worker(s) on 2 item(s)",
        "Queue: buffer ran dry, 1 worker(s) waiting for preparation",
    ]


def test_a_queue_smaller_than_its_buffer_says_it_was_prepared_whole(tmp_path):
    """Two items for a buffer of four: the preparation ends before the buffer
    fills, so the start says the whole queue is ready rather than that a buffer
    was loaded."""
    directory = str(tmp_path)
    lines = []

    _run(iter([("a", 0), ("b", 0)]), 2, _mark,
                     lambda item: (directory, item), log=lines.append)

    assert lines == [
        "Queue: pre-filling the buffer of 4 item(s) ...",
        "Queue: all 2 item(s) prepared, starting 2 worker(s)",
    ]


def test_an_early_start_runs_the_first_item_before_the_rest_is_prepared(
        tmp_path):
    """start_after=1: the first worker is at work while the producer is still
    holding back the second item - which it only yields once the first
    worker has left its mark."""
    directory = str(tmp_path)
    lines = []

    def producer():
        yield "first", 0
        deadline = time.time() + LIMIT
        while not os.path.exists(os.path.join(directory, "first")):
            assert time.time() < deadline, "no worker started on the first"
            time.sleep(0.02)
        yield "second", 0
        yield "third", 0

    _run(producer(), 3, _mark, lambda item: (directory, item),
                     buffer_factor=1, log=lines.append, start_after=1)

    assert sorted(os.listdir(directory)) == ["first", "second", "third"]
    assert lines == [
        "Queue: starting on the first 1 prepared item(s); the buffer of 3 "
        "fills meanwhile"]


# --- ahead: the same queue, worked one item at a time in this process --------


def test_ahead_hands_the_items_out_in_the_order_prepared():
    sizes = [("small", 1), ("large", 9), ("middle", 5)]
    assert list(workerpool.ahead(iter(sizes), 2)) == [
        "small", "large", "middle"]


def test_ahead_prepares_while_the_caller_works_and_no_further_than_its_buffer():
    prepared = []
    more = threading.Event()

    def producer():
        for name in ("a", "b", "c", "d", "e"):
            prepared.append(name)
            more.set()
            yield name, 0

    queue = workerpool.ahead(producer(), 2)
    assert next(queue) == "a"
    # The caller is busy with "a": the buffer fills behind it, and stops full.
    deadline = time.time() + LIMIT
    while len(prepared) < 3 and time.time() < deadline:
        time.sleep(0.01)
    time.sleep(0.2)
    assert prepared == ["a", "b", "c"]

    # Taking one makes room for exactly one more.
    assert next(queue) == "b"
    deadline = time.time() + LIMIT
    while len(prepared) < 4 and time.time() < deadline:
        time.sleep(0.01)
    time.sleep(0.2)
    assert prepared == ["a", "b", "c", "d"]
    assert list(queue) == ["c", "d", "e"]


def test_ahead_gives_what_it_never_handed_out_to_discard():
    pulled = []
    discarded = []

    def producer():
        for name in ("a", "b", "c"):
            pulled.append(name)
            yield name, 0

    queue = workerpool.ahead(producer(), 2, discard=discarded.append)
    assert next(queue) == "a"
    deadline = time.time() + LIMIT
    while len(pulled) < 3 and time.time() < deadline:
        time.sleep(0.01)
    queue.close()
    assert discarded == ["b", "c"]


def test_ahead_raises_what_the_producer_raised_after_what_it_prepared():
    def producer():
        yield "a", 0
        raise RuntimeError("probe failed")

    got = []
    with pytest.raises(RuntimeError, match="probe failed"):
        for item in workerpool.ahead(producer(), 2):
            got.append(item)
    assert got == ["a"]


def test_ahead_says_how_long_the_caller_waited_on_an_empty_buffer():
    lines = []
    go = threading.Event()

    def producer():
        yield "a", 0
        assert go.wait(LIMIT)
        time.sleep(1.1)
        yield "b", 0

    queue = workerpool.ahead(producer(), 2, log=lines.append)
    assert next(queue) == "a"
    assert lines == []
    go.set()
    assert next(queue) == "b"
    assert len(lines) == 1
    assert lines[0].startswith("Queue: buffer ran dry, waited 1 s")


def test_ahead_already_aborting_hands_out_nothing(tmp_path, monkeypatch):
    flag = tmp_path / "abort"
    flag.write_text("")
    monkeypatch.setenv("ABORT_FLAG", str(flag))
    pulled = []

    def producer():
        pulled.append("a")
        yield "a", 0

    assert list(workerpool.ahead(producer(), 2)) == []
    assert pulled == []
