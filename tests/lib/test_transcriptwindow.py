"""Tests for medialib.lib.transcriptwindow."""

from __future__ import annotations

import pytest

from medialib.lib import transcriptwindow

pytestmark = pytest.mark.pure


def test_a_transcript_is_cut_where_the_next_line_does_not_fit():
    assert transcriptwindow.windows("abcdefg", 6, lambda _line: 2) == [
        ["a", "b", "c"], ["d", "e", "f"], ["g"]]


def test_a_line_too_long_by_itself_is_still_shown():
    assert transcriptwindow.windows([1, 9, 1], 5, lambda line: line) == [[1], [9], [1]]


def test_no_lines():
    assert transcriptwindow.windows([], 5, lambda line: line) == [[]]


def test_the_budget_leaves_room_for_what_is_told():
    assert transcriptwindow.budget(100_000) == 68_500
    assert transcriptwindow.budget(100_000, 500) == 68_000
    assert transcriptwindow.budget(1000) == 1000
