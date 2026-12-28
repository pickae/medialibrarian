"""The producer of convert-comics where the model takes turns with the card: a book's
crops are settled as it is prepared, and the books are handed over in the order
found."""

from __future__ import annotations

import pytest

from medialib.cli import convert_comics as cc

pytestmark = pytest.mark.fs


@pytest.mark.parametrize("ahead", [True, False])
def test_the_crops_of_the_books_that_are_converted_are_settled_ahead(tmp_path, ahead):
    books = ["a.cbz", "b.cbz", "c.cbz", "d.cbz", "e.cbz"]
    records = [book + cc.UNIT + book for book in books]
    for book in books:
        (tmp_path / book).write_text(book)
    settled = []

    class State:
        in_path, read_path, lane = str(tmp_path), "", None
        crops_ahead = ahead

        def prepare_book(self, record, staged):
            return (record, 9 if record == records[1] else 0, 10), 1

        def settle_crops_ahead(self, record):
            settled.append(record)

    handed = [item[0][0] for item in cc._prepared_books(State(), records)]
    assert handed == records
    assert sorted(settled) == ([records[0], *records[2:]] if ahead else [])
