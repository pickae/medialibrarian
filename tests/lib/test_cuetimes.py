"""Tests for medialib.lib.cuetimes - the times in a subtitle or lyrics file."""

import pytest

from medialib.lib import cuetimes

pytestmark = pytest.mark.pure


@pytest.mark.parametrize("line, start, end", [
    ("00:01:02,500 --> 00:01:04,000", 62500, 64000),
    ("01:02.5 --> 01:03.25", 62500, 63250),
    ("1:00:00.000 --> 1:00:01.000 align:start", 3600000, 3601000),
])
def test_a_timing_line_reads_as_milliseconds(line, start, end):
    timing = cuetimes.CUE_TIMING.search(line)
    assert timing is not None
    parts = timing.groups()
    assert (cuetimes.ms(*parts[:4]), cuetimes.ms(*parts[4:])) == (start, end)


def test_a_line_of_words_is_no_timing_line():
    assert cuetimes.CUE_TIMING.search("the words of a cue") is None


@pytest.mark.parametrize("line, minutes, seconds, fraction, words", [
    ("[01:02.50]Words", "01", "02", "50", "Words"),
    ("[3:04]More", "3", "04", None, "More"),
])
def test_an_lrc_line_reads_as_its_time_and_words(line, minutes, seconds, fraction,
                                                   words):
    match = cuetimes.LRC_LINE.match(line)
    assert match is not None
    assert match.groups() == (minutes, seconds, fraction, words)


def test_markup_is_what_is_not_said():
    assert cuetimes.MARKUP.sub("", "<i>said</i> {\\an8}aloud") == "said aloud"


@pytest.mark.parametrize("milliseconds, stamp", [
    (0, "00:00:00,000"),
    (3723004, "01:02:03,004"),
    (-5, "00:00:00,000"),
])
def test_a_time_is_written_as_an_srt_stamp(milliseconds, stamp):
    assert cuetimes.srt_stamp(milliseconds) == stamp
