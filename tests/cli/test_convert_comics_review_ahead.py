"""The producer of convert-comics under the lane's crop review: books are
unpacked and measured ahead, each reviewed on a thread of its own, handed to
the queue in the order found, and counted in and out by the lane so that the
model's turn neither starts before they are measured nor ends before they are
reviewed."""

from __future__ import annotations

import threading

import pytest

from medialib.cli import convert_comics as cc

pytestmark = pytest.mark.fs


class _Lane:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.ahead = self.unmeasured = 0
        self.most_ahead = 0
        self.expected: list = []

    def preparing(self) -> None:
        with self.lock:
            self.ahead += 1
            self.unmeasured += 1
            self.most_ahead = max(self.most_ahead, self.ahead)

    def measured(self) -> None:
        with self.lock:
            self.unmeasured -= 1

    def prepared(self) -> None:
        with self.lock:
            self.ahead -= 1

    def has_room(self) -> bool:
        return True

    def wait_for_room(self) -> str:
        return "gpu"

    def folder(self) -> str:
        return "folder"

    def expect(self, folder, item) -> None:
        self.expected.append(item[0])


def _state(tmp_path, books, starved=(), hold_reviews=False):
    events: list = []
    lane = _Lane()
    for name in books:
        (tmp_path / name).write_text(name)

    class State:
        in_path = str(tmp_path)
        read_path = ""
        reviews_ahead = True
        crop_review = True
        keep_pages = False

        def __init__(self) -> None:
            self.lane = lane

        def prepare_book(self, record, staged):
            starve = record in starved
            return (record, 9 if starve else 0, 10), 1

        def measure_book(self, record):
            events.append(("measure", record))
            return [record]

        def review_measured(self, record, pages):
            assert pages == [record]
            if hold_reviews:
                # Until every book is handed over: the unpacking goes on
                # while the reviews wait for the model's turn.
                deadline = threading.Event()
                for _ in range(100):
                    if lane.most_ahead == len(books):
                        break
                    deadline.wait(0.05)
            events.append(("review", record))

    return State(), lane, events


def test_books_are_measured_reviewed_and_handed_over_in_order(tmp_path):
    books = ["a.cbz", "b.cbz", "c.cbz", "d.cbz", "e.cbz"]
    state, lane, events = _state(tmp_path, books, hold_reviews=True)
    records = [book + cc.UNIT + book for book in books]
    handed = [item[0][0] for item in cc._prepared_books(state, records)]
    assert handed == records
    assert sorted(events) == sorted([("measure", r) for r in records]
                                    + [("review", r) for r in records])
    for record in records:
        assert events.index(("measure", record)) \
            < events.index(("review", record))
    assert (lane.ahead, lane.unmeasured) == (0, 0)
    # Not held to PREPARE_BOOKS: the books wait for their review beyond it.
    assert lane.most_ahead == len(books) > cc.PREPARE_BOOKS


def test_a_starved_book_is_neither_measured_nor_reviewed(tmp_path):
    books = ["a.cbz", "b.cbz"]
    records = [book + cc.UNIT + book for book in books]
    state, lane, events = _state(tmp_path, books, starved={records[0]})
    handed = [item[0][0] for item in cc._prepared_books(state, records)]
    assert handed == records
    assert events == [("measure", records[1]), ("review", records[1])]
    assert (lane.ahead, lane.unmeasured) == (0, 0)
    assert lane.expected == [records[1]]


def test_a_book_that_fails_still_leaves_the_lane_s_counts_even(tmp_path):
    books = ["a.cbz", "b.cbz"]
    records = [book + cc.UNIT + book for book in books]
    state, lane, _events = _state(tmp_path, books)

    def broken(record):
        raise RuntimeError("boom")

    state.measure_book = broken
    with pytest.raises(RuntimeError):
        list(cc._prepared_books(state, records))
    assert (lane.ahead, lane.unmeasured) == (0, 0)


def test_a_review_the_run_s_ending_cancels_is_counted_out(tmp_path,
                                                          monkeypatch):
    """A failure ends the run while a later book's review is still queued:
    that review never runs, and the book is counted out all the same."""
    monkeypatch.setattr(cc, "REVIEW_BOOKS", 1)
    books = ["a.cbz", "b.cbz", "c.cbz"]
    records = [book + cc.UNIT + book for book in books]
    state, lane, _events = _state(tmp_path, books)
    reviewed: list = []
    pause = threading.Event()

    def everything_measured():
        for _ in range(200):
            if lane.unmeasured == 0:
                return
            pause.wait(0.02)

    def review(record, pages):
        everything_measured()
        if record == records[0]:
            raise RuntimeError("boom")
        # Holds the one review thread while the run ends, so the other
        # book's review is still queued when it is cancelled - b's or c's,
        # whichever was measured last.
        pause.wait(0.5)
        reviewed.append(record)

    state.review_measured = review
    with pytest.raises(RuntimeError):
        list(cc._prepared_books(state, records))
    assert len(reviewed) <= 1 and all(one in records[1:] for one in reviewed)
    assert (lane.ahead, lane.unmeasured) == (0, 0)
