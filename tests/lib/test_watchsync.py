"""Tests for medialib.lib.watchsync - what one side of a watch history lacks of
the other, for targets that take more and less of it."""

import time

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
    found = watchsync.wishes(source, [source[1]], [_state(films[2])],
                             Can(watchlist="films"), [source[3]])
    assert found == [source[0]]


def test_a_watchlist_takes_the_kinds_it_says():
    show = _state(watched=False, kind="show")
    for takes, count in (("none", 0), ("films", 0), ("all", 1)):
        assert len(watchsync.wishes([show, show], [], [],
                                    Can(watchlist=takes))) == count


def _wish(title, *show_ids, kind="show"):
    return State(title, Film(title, "2011"), False, kind=kind, show_ids=show_ids)


def test_a_show_is_known_by_an_id_and_a_title_alone_leaves_it_be():
    able, tin = Can(watchlist="all"), _wish("Tin Whistle", ("tvdb", "77"))
    for there in (_wish("Zinnpfeife", ("tvdb", "77")), _wish("Tin Whistle")):
        assert watchsync.wishes([tin], [there], [], able) == []
    assert watchsync.wishes([tin], [_wish("Copper Lamp")], [], able) == [tin]
    # A film of the same title is something else.
    assert watchsync.wishes([tin], [_wish("Tin Whistle", kind="movie")], [],
                            able) == [tin]


def test_a_show_is_watched_once_no_episode_of_it_is_left():
    first, second = _episode(1), _episode(2)
    assert [state.kind for state in watchsync.seen([first, second])] == ["show"]
    assert watchsync.seen([first, second._replace(watched=False)]) == []


def test_a_wish_is_the_item_of_the_library_or_missing_from_it():
    tin, lamp = _wish("Tin Whistle", ("tvdb", "77")), _wish("Copper Lamp", kind="movie")
    found, missing = watchsync.listed([tin, lamp], [_episode(1)])
    assert [(wish, item.show) for wish, item in found] == [(tin, "s1")]
    assert missing == [lamp]


# --- files --------------------------------------------------------------------

def _filed(key, *files, film=LANTERN, watched=False, **said):
    return State(key, film, watched, files=files, **said)


def _told(source, target, copies=True):
    found = watchsync.groups(source, target, copies, True)
    return [change.target.item for change in watchsync.diff(
        watchsync.pairs(found), Can()).changes], found


def test_the_same_file_is_the_same_film_whatever_it_is_called():
    source = _filed("a", "/films/Lantern (2007)/Lantern.mkv", watched=True)
    target = _filed("1", r"D:\Media\Lantern (2007)\Lantern.mkv",
                    film=Film("Latarnia", "2008"))
    assert _told([source], [target])[0] == ["1"]
    # The name of the file alone says too little.
    assert _told([source], [target._replace(files=("/x/Other/Lantern.mkv",))])[0] == []


def test_a_name_two_films_have_settles_nothing():
    source = _filed("a", "/a/Lantern/film.mkv", watched=True)
    twins = [_filed("1", "/b/Lantern/film.mkv", film=Film("Sandfall", "2021")),
             _filed("2", "/c/Lantern/film.mkv", film=Film("Copper Lamp", "1992"))]
    assert _told([source], twins)[0] == []


def test_of_several_cuts_the_one_with_the_file_is_told():
    source = _filed("a", "/f/Lantern/Lantern - Long.mkv", watched=True)
    cuts = [_filed("1", "/g/Lantern/Lantern - Long.mkv", edition="Long"),
            _filed("2", "/g/Lantern/Lantern - Short.mkv", edition="Short")]
    assert _told([source], cuts)[0] == ["1"]


def test_which_of_several_cuts_was_watched_is_said_where_no_file_tells():
    cuts = [_filed("1", "/g/Lantern/long.mkv", edition="Long"),
            _filed("2", "/g/Lantern/short.mkv", edition="Short")]
    told, found = _told([_filed("a", "/f/Lantern/other.mkv", watched=True)], cuts)
    assert told == [] and found[0].how == "edition" and len(found[0].ambiguous) == 2
    # A side without files never says which cut, so it is every one.
    assert _told([_state()], cuts, copies=False)[0] == ["1", "2"]


def test_every_cut_of_the_source_is_the_one_film_of_the_target():
    cuts = [_filed("a", "/f/Lantern/long.mkv", edition="Long", position=5),
            _filed("b", "/f/Lantern/short.mkv", edition="Short", watched=True, times=2)]
    target = _filed("1", "/g/Lantern/long.mkv")
    (source, have), = watchsync.pairs(watchsync.groups(cuts, [target], True, True))
    assert have == target and (source.watched, source.times, source.position) == (
        True, 2, 0)


def test_files_are_known_by_their_folders_wherever_they_are():
    names = watchsync.file_names(["/home/x/Films/Lantern (2007)/Lantern.mkv"])
    assert watchsync.is_one_of(_filed("a", "/data/Lantern (2007)/Lantern.mkv"), names)
    assert not watchsync.is_one_of(_filed("a", "/data/Sandfall/Lantern.mkv"), names)


# --- episodes -----------------------------------------------------------------

WHISTLE = Film("Tin Whistle", "2011")


def _episode(number, last=0, season=1, watched=True, files=(), **said):
    return State("e%d" % number, WHISTLE, watched, kind="episode",
                 at=(season, number, last or number),
                 show_ids=(("tvdb", "77"),), files=files, **{"show": "s1", **said})


def _episodes(source, target):
    found = watchsync.diff(watchsync.episodes(source, target),
                           Can(kinds=SHOWS, progress=True, counts=True))
    return [change.target.item for change in found.changes], found


def test_an_episode_is_the_same_number_of_the_same_show():
    there = [_episode(number, watched=False, show="x") for number in (1, 2, 3)]
    assert _episodes([_episode(2), _episode(3, watched=False)], there)[0] == ["e2"]


def test_an_episode_the_target_does_not_list_is_returned():
    assert _episodes([_episode(9)], [_episode(1)])[1].absent == [_episode(9)]


def test_two_shows_of_one_title_without_an_id_are_not_one():
    bare = _episode(1, watched=False)._replace(show_ids=())
    assert _episodes([_episode(1)], [bare])[0] == []


def test_a_file_of_two_episodes_is_watched_once_both_are():
    double = _episode(1, 2, watched=False)
    assert _episodes([_episode(1), _episode(2)], [double])[0] == ["e1"]
    assert _episodes([_episode(1), _episode(2, watched=False)], [double])[0] == []
    assert _episodes([_episode(1)], [double])[0] == []


def test_two_episodes_of_one_file_keep_their_own_days_where_both_sides_list_them():
    path = ("/tv/Tin Whistle/Season 1/ab.mkv",)
    both = [_episode(1, files=path, dates=("2023-01-01",)),
            _episode(2, files=path, dates=("2024-02-02",))]
    assert watchsync.episodes(both, both) == [(state, state) for state in both]


def test_a_watched_file_of_two_episodes_is_both_of_them():
    there = [_episode(1, watched=False), _episode(2, watched=False)]
    assert _episodes([_episode(1, 2)], there)[0] == ["e1", "e2"]


def test_how_far_a_file_of_two_was_played_is_no_place_in_one():
    begun = _episode(1, 2, watched=False, position=90)
    assert _episodes([begun], [_episode(1, watched=False)])[0] == []
    assert _episodes([begun], [begun._replace(position=0)])[0] == ["e1"]


def test_a_show_whose_files_have_other_numbers_is_matched_by_file_alone():
    path = "/tv/Tin Whistle/Season 1/%s.mkv"
    source = [_episode(1, files=(path % "a",)),
              _episode(2, watched=False, files=(path % "b",)),
              _episode(3, files=(path % "gone",))]
    target = [_episode(1, watched=False, files=(path % "b",)),
              _episode(2, watched=False, files=(path % "a",)),
              _episode(3, watched=False, files=(path % "other",))]
    told, found = _episodes(source, target)
    assert told == ["e2"] and [state.item for state in found.absent] == ["e3"]


@pytest.mark.skipif(not hasattr(time, "tzset"), reason="the zone cannot be set")
def test_the_time_and_the_day_of_one_evening_are_one_play(monkeypatch):
    monkeypatch.setenv("TZ", "America/New_York")
    time.tzset()
    try:
        moment = "2024-02-03T02:00:00+00:00"
        assert watchsync.local_day(moment) == "2024-02-02"
        source = _state(dates=("2024-02-02",), last=moment)
        assert _one(source, _state(dates=("2024-02-02",)), DATED) is None
    finally:
        monkeypatch.undo()
        time.tzset()


# --- renamed files ----------------------------------------------------------------

def test_a_renamed_file_is_followed_on_the_server_s_own_path():
    names = watchsync.new_names([
        ("/here/Moss (1999)/a.mkv", "/here/Moss (1999) {tmdb-1}/b.mkv"),
        ("/tv/Whistle [tvdbid-7]/Season 01/e1.mkv",
         "/tv/Whistle {tvdb-7}/Season 01/e1.mkv")])
    for path, now in (
            ("/data/films/Moss (1999)/a.mkv", "/data/films/Moss (1999) {tmdb-1}/b.mkv"),
            ("D:\\films\\Moss (1999)\\a.mkv",
             "D:\\films\\Moss (1999) {tmdb-1}\\b.mkv"),
            ("/data/Whistle [tvdbid-7]/Season 01/e1.mkv",
             "/data/Whistle {tvdb-7}/Season 01/e1.mkv"),
            ("/data/films/Reed (2001)/a.mkv", "/data/films/Reed (2001)/a.mkv")):
        assert watchsync.renamed(_filed("a", path), names).files == (now,)


def test_what_was_known_stands_in_for_what_a_server_forgot():
    path = "/data/Moss (1999)/b.mkv"
    before = _filed("old", path)._replace(watched=True, times=2, rating=8,
                                          dates=("2024-05-01",))
    new = _filed("new", path)._replace(position=9)
    other = _filed("other", "/data/Reed (2001)/a.mkv")
    found = watchsync.standing_in([other, new], [before])
    assert found[0] == other
    assert found[1] == new._replace(watched=True, times=2, rating=8,
                                    dates=("2024-05-01",), position=0)
    # What it was rated since counts, and one it does not list yet is added.
    assert watchsync.standing_in([new._replace(rating=3)], [before])[0].rating == 3
    assert watchsync.standing_in([other], [before]) == [other, before]


def test_an_episode_not_listed_under_its_new_name_is_still_itself():
    old = _filed("e", "/tv/W [tvdbid-7]/S1/e1.mkv")._replace(
        kind="episode", at=(1, 1, 1))
    known = old._replace(files=("/tv/W {tvdb-7}/S1/e1.mkv",), watched=True)
    (one,) = watchsync.standing_in([old], [known])
    assert one.watched and one.files == old.files
