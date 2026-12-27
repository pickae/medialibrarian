"""The planner of `medialib/lib/watchsync.py` against the one of
plex-letterboxd-sync, on seeded random libraries: both are to plan the same in
both directions."""

import random

import pytest

from medialib.cli import plex_letterboxd_sync as sync
from medialib.lib import letterboxd, syncletterboxd, watchsync
from medialib.lib.filmmatch import Film
from medialib.lib.mediaserver import Movie, Wanted
from medialib.lib.syncletterboxd import LetterboxdSync
from medialib.lib.syncmediaserver import _state
from medialib.lib.syncplex import PlexSync
from medialib.lib.watchsync import State

pytestmark = pytest.mark.pure

# Titles that meet, nearly meet and do not: an article, a numeral, an accent, a
# part of a name, a slip of the hand.
TITLES = ("Lantern", "The Lantern", "Lantern, The", "Lantern II", "Lantern 2",
          "Hollow", "HOLLOW", "Hollov", "Harbour Tales", "The Harbour Tales",
          "Sandfall", "Sandfall: Part One", "Café Meridian", "Cafe Meridian",
          "Moss Company's Life of a Lantern", "Life of a Lantern", "Copper Rain",
          "After the Copper Rain", "Twelve Lamps", "12 Lamps", "灯", "灯台 2")
YEARS = ("2019", "2020", "2021", "")
DAYS = tuple("2024-0%d-1%d" % (month, day) for month in range(1, 5)
             for day in range(3))
LIBRARIES = 3000


# Films as a catalogue has them: a number each, and the ways its title is
# written. Two share a title a year apart, and two are the same but for a part.
CATALOGUE = (
    ("1", "2019", ("Lantern", "The Lantern", "Lantern, The")),
    ("2", "2020", ("Lantern",)),
    ("3", "2020", ("Lantern II", "Lantern 2")),
    ("4", "2021", ("Hollow", "HOLLOW", "Hollov")),
    ("5", "2020", ("Harbour Tales", "The Harbour Tales")),
    ("6", "2021", ("Sandfall", "Sandfall: Part One")),
    ("7", "2021", ("Café Meridian", "Cafe Meridian")),
    ("8", "2020", ("Moss Company's Life of a Lantern", "Life of a Lantern")),
    ("9", "2019", ("Copper Rain",)),
    ("10", "2019", ("After the Copper Rain",)),
    ("11", "2020", ("Twelve Lamps", "12 Lamps")),
    ("12", "2021", ("灯",)),
    ("13", "2021", ("灯台 2",)),
)


def _watched(rng, film, logged):
    return film._replace(
        rating=rng.choice((0, 0, 4, 7, 10)),
        dates=tuple(sorted(rng.sample(DAYS, rng.choice((0, 0, 1, 2, 3))))),
        logged=rng.choice(("", *DAYS[:4])) if logged else "")


def _any_film(rng):
    """A film whose id says nothing about its title, so ids contradict each
    other."""
    return Film(rng.choice(TITLES), rng.choice(YEARS),
                tmdb=rng.choice(("", "", "", "1", "2", "3")))


def _real_film(rng):
    """A film of the catalogue, as somebody wrote it down."""
    number, year, titles = rng.choice(CATALOGUE)
    return Film(rng.choice(titles), rng.choice((year,) * 9 + ("",)),
                tmdb=rng.choice(("", number)))


def _world(rng, film):
    movies = []
    for key in range(rng.randrange(1, 8)):
        one = _watched(rng, film(rng), False)
        movies.append(Movie(str(key), one, bool(one.dates) or rng.random() < 0.4,
                            "Films"))
    return movies, [_watched(rng, film(rng), True)
                    for _ in range(rng.randrange(0, 7))]


def _sent(rng, movies):
    """Rows sent earlier, from what this library held then."""
    earlier = [movie for movie in movies if rng.random() < 0.3]
    return [row._replace(sent="2026-01-01")
            for row in sync.plan(earlier, [], []).rows]


def _planned(movies, films, pending):
    """What the generic planner makes of the same world, in the same terms."""
    plex = [_state(movie) for movie in movies]
    boxd = [syncletterboxd._state(film) for film in films]
    there = watchsync.diff(watchsync.pairs(watchsync.groups(
        boxd, plex, False, True)), PlexSync.can)
    found = watchsync.groups(plex, boxd, True, False,
                             syncletterboxd._sent(pending))
    back = watchsync.diff(watchsync.pairs(found), LetterboxdSync.can)
    return {
        "mark": sorted(change.target.item.key for change in there.changes
                       if change.watched),
        "rate": sorted((change.target.item.key, change.rating)
                       for change in there.changes if change.rating),
        "rows": sorted(row for change in back.changes
                       for row in syncletterboxd._rows(change)),
        "disagree": sorted((source.film.title, source.film.year, source.rating)
                           for source, _target in back.disagree),
        "ambiguous": sorted(group.source[0].film for group in found
                            if group.ambiguous
                            and not any(one.watched for one in group.source)),
    }


def _today(movies, films, pending):
    plan = sync.plan(movies, films, pending)
    by_film = {}
    for group in sync._groups(movies, films, pending):
        for movie in group.movies:
            by_film[id(movie.film)] = max(one.film.rating for one in group.movies)
    return {
        "mark": sorted(movie.key for movie, _found in plan.mark),
        "rate": sorted((movie.key, rating) for movie, rating in plan.rate),
        "rows": sorted(plan.rows),
        "disagree": sorted((film.title, film.year, by_film[id(film)])
                           for film, _theirs in plan.disagree),
        "ambiguous": sorted(film for film, _found in plan.ambiguous),
    }


@pytest.mark.parametrize("film, sends", [(_any_film, False), (_real_film, True)])
def test_both_planners_plan_the_same(film, sends):
    seen = dict.fromkeys(("mark", "rate", "rows", "disagree", "ambiguous"), 0)
    for seed in range(LIBRARIES):
        rng = random.Random(seed)
        movies, films = _world(rng, film)
        pending = _sent(rng, movies) if sends else []
        today = _today(movies, films, pending)
        assert _planned(movies, films, pending) == today, "seed %d" % seed
        for what, entries in today.items():
            seen[what] += bool(entries)
    # A comparison of nothing with nothing proves nothing.
    assert min(seen.values()) > 20, seen


def _wishes(rng):
    movies, films = _world(rng, _real_film)
    wanted = [Wanted(str(at), _real_film(rng)) for at in range(rng.randrange(5))]
    return (movies, films, wanted, [_real_film(rng) for _ in range(rng.randrange(5))],
            [letterboxd.Row(entry.film) for entry in wanted if rng.random() < 0.2])


def test_both_planners_wish_for_the_same():
    seen = 0
    for seed in range(LIBRARIES):
        movies, films, wanted, listed, waiting = _wishes(random.Random(seed))
        today = sync.plan_watchlist(wanted, listed, films, movies, waiting)
        plex = [State(entry, entry.film) for entry in wanted]
        boxd = [State(film, film) for film in listed]
        out = watchsync.wishes(
            plex, boxd, films, LetterboxdSync.can,
            [State(None, row.film) for row in waiting])
        back = watchsync.wishes(
            boxd, plex, [movie.film for movie in movies if movie.played],
            PlexSync.can)
        assert [watchsync.plain(state.film) for state in out] \
            == today.to_letterboxd, "seed %d" % seed
        assert [state.film for state in back] \
            == list(dict.fromkeys(today.to_plex)), "seed %d" % seed
        seen += bool(out) and bool(back)
    assert seen > 20
