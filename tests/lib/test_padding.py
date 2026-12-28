"""Tests for medialib.lib.padding: where a track of another cut is filled with the
film's own sound."""

from __future__ import annotations

import pytest

from medialib.lib import audiostitch, audiotracks, padding
from medialib.lib.acrosscuts import Across, Passage
from medialib.lib.cutmap import Span
from medialib.lib.padding import Stretch

pytestmark = pytest.mark.pure

# The film has a scene of its own from 100 to 160 and one at its end; the other cut
# one from 200 to 210.
PASSAGES = (Passage(0, 100, 0), Passage(100, 200, 160), Passage(210, 250, 260))
FILM = 320.0


def test_the_films_own_scenes_are_filled():
    assert padding.layout(PASSAGES, FILM, 0, 250) == [
        Stretch(0, 100, 0), Stretch(100, 160, 100, True), Stretch(100, 200, 160),
        Stretch(210, 250, 260), Stretch(300, 320, 300, True)]


def test_a_frame_more_at_a_join_is_not_a_scene():
    passages = (Passage(0, 100, 0), Passage(150, 200, 100.04))
    assert padding.layout(passages, 150.06, 0, 200) == [
        Stretch(0, 100.04, 0), Stretch(150, 200, 100.04)]


def test_nothing_is_filled_without_being_asked():
    assert not any(one.filled for one in padding.layout(PASSAGES, FILM, 0, 250, False))


@pytest.mark.parametrize("first,last,expected", [
    # A commentary that ends before the film.
    (0, 90, [Stretch(0, 90, 0)]),
    (0, 180, [Stretch(0, 100, 0), Stretch(100, 160, 100, True), Stretch(100, 180, 160)]),
    # One that begins late.
    (120, 250, [Stretch(120, 200, 180), Stretch(210, 250, 260),
                Stretch(300, 320, 300, True)]),
    # A packet short of its film: the film's sound begins where it ends.
    (0, 249.9, [Stretch(0, 100, 0), Stretch(100, 160, 100, True),
                Stretch(100, 200, 160), Stretch(210, 249.9, 260),
                Stretch(299.9, 320, 299.9, True)])])
def test_a_track_shorter_than_its_film(first, last, expected):
    found = padding.layout(PASSAGES, FILM, first, last)
    assert [one.filled for one in found] == [one.filled for one in expected]
    for one, other in zip(found, expected, strict=True):
        assert one[:3] == pytest.approx(other[:3])


@pytest.mark.parametrize("first,last", [(0, 250), (0.02, 249.95), (0, 180), (120, 250)])
def test_the_stretches_follow_each_other_without_a_gap(first, last):
    found = padding.layout(PASSAGES, FILM, first, last)
    for one, after in zip(found, found[1:], strict=False):
        assert one.at + one.seconds == pytest.approx(after.at)


def _piece(path, end, codec="ac3"):
    return audiostitch.Piece(path, 0, codec, "", 2, "stereo", 48000, 0.0, end)


def test_only_the_filling_may_be_encoded_to_fit():
    made, starts = padding.pieces(padding.layout(PASSAGES, FILM, 0, 250),
                                  _piece("other", 250), _piece("film", 319.99))
    assert starts == 0
    assert [(one.path, one.start, one.end, one.loose) for one in made] == [
        ("other", 0, 100, False), ("film", 100, 160, True), ("other", 100, 200, False),
        ("other", 210, 250, False), ("film", 300, 319.99, True)]


def test_a_film_that_opens_with_a_scene_of_its_own():
    found = padding.layout((Passage(0, 100, 30),), 130, 0, 100)
    filling = _piece("film", 130)._replace(start=0.02)
    made, starts = padding.pieces(found, _piece("other", 100), filling)
    assert starts == 0.02
    assert [(one.path, one.start, one.end) for one in made] == [
        ("film", 0.02, 30), ("other", 0, 100)]


def test_a_film_whose_own_sound_stops_early_cannot_fill():
    with pytest.raises(audiostitch.NotJoined, match="does not reach"):
        padding.pieces(padding.layout(PASSAGES, FILM, 0, 250), _piece("other", 250),
                       _piece("film", 120))


def test_the_share_the_other_cut_has():
    assert padding.covers(Across((), (Span(0, 0, 100, 130),)), 100) == pytest.approx(0.7)


@pytest.mark.parametrize("name,edition,said", [
    ("With the director", "Theatrical", "With the director (Theatrical Cut, padded)"),
    ("", "", "(other cut, padded)")])
def test_the_name_says_it(name, edition, said):
    assert padding.padded_name(name, edition) == said
    assert audiotracks.is_padded(said)


@pytest.mark.parametrize("name,tag,padded", [
    ("German (Theatrical Cut)", "", False), ("Padded cell", "", False),
    ("German", "eng 0:01:00.000-0:02:00.000", True)])
def test_the_mark_is_read(name, tag, padded):
    assert audiotracks.is_padded(name, tag) is padded


def test_the_tag_says_where():
    assert padding.said(padding.layout(PASSAGES, FILM, 0, 250), "eng") == (
        "eng 0:01:40.000-0:02:40.000, 0:05:00.000-0:05:20.000")
