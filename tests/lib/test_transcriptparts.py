"""Transcribing a recording too long for whisper in parts: how many, and the
parts' transcripts as one."""

import pytest

from medialib.lib import transcriptparts as tp

pytestmark = pytest.mark.pure


@pytest.mark.parametrize("hours, parts", [(0, 1), (11.9, 1), (12, 1), (12.1, 7),
                                          (305.5, 153)])
def test_a_recording_is_cut_only_where_it_is_too_long(hours, parts):
    assert tp.count(hours * 3600, 12 * 3600) == parts


def test_the_parts_fit_a_host_that_holds_less():
    assert tp.count(3 * 3600, 3600) == 3


@pytest.mark.parametrize("free_gb, side_by_side, hours", [
    (100, 2, 12), (6, 1, 5), (6, 2, 3), (0.5, 1, 1), (0, 0, 1)])
def test_the_parts_are_as_long_as_the_memory_allows(free_gb, side_by_side, hours):
    longest = tp.longest_part(int(free_gb * 10 ** 9), side_by_side)
    assert round(longest / 3600) == hours


def test_whether_a_recording_fits_whole():
    assert tp.fits_whole(10 * 3600, 6 * 10 ** 9)
    assert not tp.fits_whole(300 * 3600, 100 * 10 ** 9)


def test_subtitles_are_moved_on_and_numbered_through():
    first = "1\n00:00:01,000 --> 00:00:02,500\nOne\ntwo\n\n2\n00:01:00,000 --> 00:01:01,000\n3\n\n"
    second = "1\n00:00:00,250 --> 00:00:01,000\nThree\n"
    assert tp.joined("srt", [(first, 0.0), ("", 1.0), (second, 360000.5)]) == (
        "1\n00:00:01,000 --> 00:00:02,500\nOne\ntwo\n\n"
        "2\n00:01:00,000 --> 00:01:01,000\n3\n\n"
        "3\n100:00:00,750 --> 100:00:01,500\nThree\n")


def test_webvtt_keeps_one_header_and_its_dots():
    part = "WEBVTT\n\n00:01.000 --> 00:02.000\nOne\n\n"
    assert tp.joined("vtt", [(part, 0.0), (part, 3600.0)]) == (
        "WEBVTT\n\n00:00:01.000 --> 00:00:02.000\nOne\n\n"
        "01:00:01.000 --> 01:00:02.000\nOne\n")


def test_tab_separated_times_are_milliseconds():
    part = "start\tend\ttext\n1000\t2000\tOne\n"
    assert tp.joined("tsv", [(part, 0.0), (part, 43200.0)]) == (
        "start\tend\ttext\n1000\t2000\tOne\n43201000\t43202000\tOne\n")


def test_plain_text_follows_on():
    assert tp.joined("txt", [("One\n", 0.0), ("Two", 5.0)]) == "One\nTwo\n"
