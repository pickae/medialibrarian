"""Tests for medialib.lib.acrosscuts: what one cut of a film has, in the time of
another."""

from __future__ import annotations

import pytest

from medialib.lib import acrosscuts, chapterdb, cutmap
from medialib.lib.acrosscuts import Passage

pytestmark = pytest.mark.pure


def _span(start, stop):
    return cutmap.Span(round(start * 24), round(stop * 24), start, stop)


# The longer cut has 100 to 160, the shorter one 200 to 210 on its own.
SHARED = (cutmap.Shared(_span(0, 100), _span(0, 100)),
          cutmap.Shared(_span(160, 260), _span(100, 200)),
          cutmap.Shared(_span(260, 300), _span(210, 250)))


def _map(own=True):
    shared = SHARED if own else SHARED[:2]
    return cutmap.CutMap("long", "short", shared, (_span(100, 160),),
                         (_span(200, 210),) if own else (), ("sound", "picture"))


OUT = (Passage(0, 100, 0), Passage(160, 260, 100))


def test_the_longer_cut_covers_the_shorter():
    found = acrosscuts.across(_map(own=False), "long")
    assert found.passages == OUT and found.covered


def test_a_scene_only_the_film_has_is_missing():
    assert not acrosscuts.across(_map(), "long").covered
    other = acrosscuts.across(_map(), "short")
    assert other.missing_seconds == 60
    assert other.passages == (Passage(0, 100, 0), Passage(100, 200, 160),
                              Passage(210, 250, 260))


def test_a_passage_that_goes_on_is_one():
    parted = cutmap.CutMap("long", "short", (
        cutmap.Shared(_span(0, 50), _span(0, 50)),
        cutmap.Shared(_span(50, 100), _span(50, 100))), (), (), ("sound",))
    assert acrosscuts.across(parted, "long").passages == (Passage(0, 100, 0),)


@pytest.mark.parametrize("starts,moved", [
    ((0, 50, 200), [0, 50, 140]),
    # In the scene that is not there: where the film goes on.
    ((0, 120, 200), [0, 100, 140]),
    # Over before it does.
    ((0, 110, 150, 200), [0, 100, 140]),
    ((0, 110, 160, 200), [0, 100, 140])])
def test_chapters(starts, moved):
    names = tuple("Part %s" % letter for letter in "ABCD"[:len(starts)])
    found = acrosscuts.chapters(chapterdb.Existing(300, names, starts), OUT, 200)
    assert [start for start, _name in found.chapters] == moved
    # The last one always keeps its own name.
    assert found.chapters[-1][1] == names[-1]


SRT = ("1\n00:00:10,000 --> 00:00:12,000\nkept\n\n"
       "2\n00:01:39,000 --> 00:01:42,000\ncut short\n\n"
       "3\n00:02:00,000 --> 00:02:03,000\ngone\n\n"
       "4\n00:02:50,500 --> 00:02:52,000\nmoved\non two lines\n\n")


def test_a_transcript_moves():
    assert acrosscuts.moved_transcript(SRT, OUT, "srt") == (
        "1\n00:00:10,000 --> 00:00:12,000\nkept\n\n"
        "2\n00:01:39,000 --> 00:01:40,000\ncut short\n\n"
        "3\n00:01:50,500 --> 00:01:52,000\nmoved\non two lines\n\n")


def test_one_with_speakers_keeps_everything_else():
    head = "[Script Info]\nTitle: x\n\n[Events]\nFormat: Layer, Start, End, Style, Text\n"
    text = head + ("Dialogue: 0,0:02:50.50,0:02:52.00,Said,{\\b1}Ann{\\b0} moved, yes\n"
                   "Dialogue: 0,0:02:00.00,0:02:03.00,Said,gone\n")
    assert acrosscuts.moved_transcript(text, OUT, "ass") == head + (
        "Dialogue: 0,0:01:50.50,0:01:52.00,Said,{\\b1}Ann{\\b0} moved, yes\n")


@pytest.mark.parametrize("edition,said", [
    ("Extended", "Extended Cut"), ("Final Cut", "Final Cut"), ("", "other cut")])
def test_the_cut_is_named_and_taken_off_again(edition, said):
    assert acrosscuts.cut_name(edition) == said
    assert acrosscuts.plain_name("With the director (%s)" % said) == "With the director"
    assert acrosscuts.plain_name("With the director (2004)") == "With the director (2004)"
