"""Tests for medialib.lib.watchsync - what one side of a watch history lacks of
the other, for targets that take more and less of it."""

import pytest

from medialib.lib import watchsync
from medialib.lib.filmmatch import Film
from medialib.lib.watchsync import Can, State

pytestmark = pytest.mark.pure

LANTERN = Film("Lantern", "2007")
SHOWS = frozenset({"movie", "episode"})
DATED = Can(plays="last")
DIARY = Can(plays="all", creates=True)


def _state(film=LANTERN, watched=True, **said):
    return State(film.title, film, watched, **said)


def _one(source, target, can=None):
    found = watchsync.diff([(source, target)], can or Can())
    assert len(found.changes) <= 1
    return found.changes[0] if found.changes else None


# --- gains only ---------------------------------------------------------------

def test_what_both_have_is_no_change():
    state = _state(dates=("2024-01-01",), rating=7, times=2)
    assert _one(state, state, DIARY) is None


def test_nothing_is_unmarked_or_unrated():
    assert _one(_state(watched=False), _state(rating=7)) is None


def test_two_ratings_that_disagree_are_said_and_not_changed():
    found = watchsync.diff([(_state(rating=8), _state(rating=4))], Can())
    assert found.changes == [] and len(found.disagree) == 1


def test_a_target_without_ratings_is_given_none():
    found = watchsync.diff([(_state(rating=8), _state(rating=4)),
                            (_state(rating=8), _state())], Can(ratings=False))
    assert found.changes == [] and found.disagree == []


# --- what a target takes ------------------------------------------------------

def test_a_kind_the_target_does_not_take_is_refused_and_returned():
    episode = _state(kind="episode", at=(1, 2, 2))
    found = watchsync.diff([(episode, None)], DIARY)
    assert found.changes == [] and found.refused == [episode]


def test_a_film_the_target_does_not_list_is_returned():
    found = watchsync.diff([(_state(), None), (_state(watched=False), None)], Can())
    assert found.changes == [] and found.absent == [_state()]


def test_a_diary_takes_a_film_it_does_not_list_and_every_day():
    change = _one(_state(dates=("2023-01-01", "2024-02-02")), None, DIARY)
    assert change.target is None and change.watched
    assert change.dates == ("2023-01-01", "2024-02-02")


def test_a_film_only_rated_is_not_said_to_be_watched():
    assert _one(_state(watched=False, rating=8), None, DIARY) is None


def test_a_target_that_keeps_no_dates_is_given_none():
    change = _one(_state(dates=("2023-01-01",)), _state(watched=False))
    assert change.watched and change.dates == () and change.last == ""


def test_a_target_that_keeps_one_date_is_given_the_last():
    source = _state(dates=("2023-01-01", "2024-02-02"))
    change = _one(source, _state(watched=False), DATED)
    assert (change.dates, change.last) == ((), "2024-02-02")


def test_the_moment_of_the_last_play_goes_with_it_where_it_is_known():
    source = _state(dates=("2024-02-02",), last="2024-02-02T20:15:00+00:00")
    assert _one(source, _state(), DATED).last == "2024-02-02T20:15:00+00:00"
    # A day after the moment is a play the moment says nothing of.
    later = source._replace(dates=("2024-02-02", "2024-03-03"))
    assert _one(later, _state(), DATED).last == "2024-03-03"


def test_an_earlier_play_or_one_of_the_same_day_does_not_move_the_last():
    have = _state(dates=("2024-02-02",))
    for day in ("2023-01-01", "2024-02-02"):
        assert _one(_state(dates=(day,), last=day + "T20:00:00+00:00"), have,
                    DATED) is None


def test_the_number_of_plays_only_grows():
    able = Can(counts=True)
    assert _one(_state(times=3), _state(times=1), able).times == 3
    assert _one(_state(times=1), _state(times=3), able) is None
    assert _one(_state(times=3), _state(times=1)) is None


@pytest.mark.parametrize("source, target, moved", [
    (_state(watched=False, position=90), _state(watched=False), 90),
    (_state(watched=False, position=90), _state(watched=False, position=10), 0),
    (_state(watched=False, position=90), _state(), 0),
    (_state(position=90), _state(watched=False), 0),
])
def test_a_position_goes_only_to_an_item_neither_watched_nor_begun(
        source, target, moved):
    change = _one(source, target, Can(progress=True))
    assert (change.position if change else 0) == moved


# --- copies -------------------------------------------------------------------

def _paired(source, target, source_copies, target_copies, sent=()):
    return watchsync.pairs(watchsync.groups(source, target, source_copies,
                                            target_copies, sent))


def test_every_copy_the_target_lists_is_told_and_one_rating_is_enough():
    copies = [State("1", LANTERN, False, rating=4), State("2", LANTERN, False)]
    found = watchsync.diff(_paired([_state(rating=8)], copies, False, True), Can())
    assert [change.target.item for change in found.changes] == ["1", "2"]
    assert not any(change.rating for change in found.changes)
    assert len(found.disagree) == 1


def test_the_copies_of_the_source_are_one_film():
    copies = [State("1", LANTERN, False, rating=7),
              State("2", LANTERN, True, ("2024-02-02",)),
              State("3", LANTERN, True, ("2023-01-01",))]
    found = watchsync.diff(_paired(copies, [], True, False), DIARY)
    assert len(found.changes) == 1
    assert found.changes[0].dates == ("2023-01-01", "2024-02-02")
    assert found.changes[0].rating == 7


def test_a_film_held_twice_on_both_sides_is_not_ambiguous():
    named = LANTERN._replace(tmdb="3")
    source = [State("a", named, True), State("b", LANTERN, False)]
    target = [State("1", LANTERN, False), State("2", named, False)]
    found = watchsync.diff(_paired(source, target, True, True), Can())
    assert sorted(change.target.item for change in found.changes) == ["1", "2"]


def test_two_films_of_one_title_and_year_with_ids_of_their_own_stay_two():
    source = [State("a", LANTERN._replace(tmdb="3"), True),
              State("b", LANTERN._replace(tmdb="4"), False)]
    target = [State("1", LANTERN._replace(tmdb="3"), False),
              State("2", LANTERN._replace(tmdb="4"), False)]
    found = watchsync.diff(_paired(source, target, True, True), Can())
    assert [change.target.item for change in found.changes] == ["1"]


def test_a_film_that_may_be_either_of_two_is_said_and_never_written():
    tales = [_state(Film("The Harbour Tales", "1977")),
             _state(Film("Harbour Tales, The", "1977"))]
    groups = watchsync.groups([_state(Film("Harbour Tales", "1977"))], tales,
                              True, False)
    assert len(groups[0].ambiguous) == 2
    assert watchsync.pairs(groups) == []


def test_what_was_sent_counts_as_had():
    sent = [_state(dates=("2023-01-01",), rating=8)]
    source = _state(dates=("2023-01-01", "2024-02-02"), rating=6)
    found = watchsync.diff(_paired([source], [], True, False, sent), DIARY)
    assert [(change.dates, change.watched, change.rating)
            for change in found.changes] == [(("2024-02-02",), False, 0)]


# --- the watchlist ------------------------------------------------------------

def test_a_wish_goes_where_it_is_neither_listed_sent_nor_watched():
    films = [Film(title, "2007") for title in
             ("Lantern", "Sandfall", "Hollow Night", "Copper Lamp")]
    source = [_state(film, watched=False) for film in films]
    found = watchsync.wishes(source, [source[1]], [films[2]],
                             Can(watchlist="films"), [source[3]])
    assert found == [source[0]]


def test_a_watchlist_takes_the_kinds_it_says():
    show = _state(watched=False, kind="show")
    for takes, count in (("none", 0), ("films", 0), ("all", 1)):
        assert len(watchsync.wishes([show, show], [], [],
                                    Can(watchlist=takes))) == count
