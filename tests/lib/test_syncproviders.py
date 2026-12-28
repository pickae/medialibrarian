"""Tests for medialib.lib.syncproviders and the providers beside it: what each
gives and takes, and that all of them together settle without inventing a day."""

import csv
import datetime
import random

import pytest

from medialib.lib import (
    clioptions,
    jellyfinserver,
    letterboxd,
    mediaserver,
    plexserver,
    syncletterboxd,
    syncproviders,
    watchsync,
    webqueue,
)
from medialib.lib.filmmatch import Film
from medialib.lib.mediaserver import Library, MediaServerError, Movie, Wanted
from medialib.lib.syncjellyfin import JellyfinSync
from medialib.lib.syncletterboxd import LetterboxdSync
from medialib.lib.syncplex import PlexSync
from medialib.lib.syncproviders import ProviderError
from medialib.lib.watchsync import Change, State

pytestmark = pytest.mark.pure

LANTERN = Film("Lantern", "2007", tmdb="3")
TODAY = datetime.date.today().isoformat()


class _Plex:
    """A Plex server's client: it dates nothing it is told."""

    url = "http://plex"
    account = plexserver.OWNER

    def __init__(self, *movies, wanted=()):
        self.movies = {movie.key: movie for movie in movies}
        self.wanted = list(wanted)
        self.fails = set()
        self.catalogue = {}

    def library(self, kept, whole=False):
        movies = list(self.movies.values())
        return Library(movies, mediaserver.cache("plex", self.url, [], 0, 0, movies,
                                                 self.wanted), True, self.wanted)

    def _known(self, movie):
        if movie.key in self.fails:
            raise MediaServerError("gone")
        return self.movies[movie.key]

    def mark_played(self, movie, day=""):
        self.movies[movie.key] = self._known(movie)._replace(played=True)
        return ""

    def rate(self, movie, rating):
        one = self._known(movie)
        self.movies[movie.key] = one._replace(film=one.film._replace(rating=rating))

    def catalogue_key(self, film):
        return self.catalogue.get(film.tmdb, "")

    def add_to_watchlist(self, key):
        self.wanted.append(Wanted(key, LANTERN))


class _Jellyfin(jellyfinserver.Server):
    """The real client, asked over a table in place of the network."""

    def __init__(self, *items):
        super().__init__("http://jellyfin", "k", "0" * 32)
        self.items = {item["Id"]: item for item in items}

    def _ask(self, path, params=(), method="GET", body=None):
        said = dict(params)
        if path == "/UserViews":
            return {"Items": [{"Name": "Films", "Id": "lib",
                               "CollectionType": "movies"}]}
        if path == "/Items":
            return {"Items": list(self.items.values())}
        data = self.items[path.split("/")[2]]["UserData"]
        if path.startswith("/UserPlayedItems/"):
            data.update(Played=True, LastPlayedDate=said["datePlayed"])
        else:
            data.update(body)
        return None


def _item(key, film, played=False, day="", rating=0):
    return {"Id": key, "Name": film.title, "ProductionYear": film.year,
            "ProviderIds": {"Tmdb": film.tmdb},
            "UserData": {"Played": played, "Rating": rating,
                         "LastPlayedDate": day and day + "T12:00:00Z"}}


def _export(monkeypatch, films, made="2026-10-01", watchlist=()):
    monkeypatch.setattr(syncletterboxd.letterboxd, "read_export",
                        lambda _path: letterboxd.Export(list(films), made,
                                                        list(watchlist)))


# --- the registry -------------------------------------------------------------

def test_every_provider_s_module_opens_one():
    for provider in syncproviders.PROVIDERS.values():
        module = __import__(provider.module, fromlist=["open_provider"])
        assert callable(module.open_provider)


def test_a_provider_is_named_with_or_without_its_which():
    assert syncproviders.named("Plex")[0].name == "plex"
    provider, which = syncproviders.named("letterboxd=a=b.zip")
    assert (provider.name, which) == ("letterboxd", "a=b.zip")
    with pytest.raises(clioptions.UsageError, match="plex, jellyfin, letterboxd"):
        syncproviders.named("kodi")


def test_a_server_that_is_not_set_up_says_which_settings_it_needs(monkeypatch):
    for name in ("plexUrl", "plexToken", "jellyfinApiKey"):
        monkeypatch.delenv(name, raising=False)
    for name, setting in (("plex", "plexToken"), ("jellyfin", "jellyfinApiKey")):
        with pytest.raises(ProviderError, match=setting):
            syncproviders.PROVIDERS[name].open()
    with pytest.raises(ProviderError, match="number"):
        syncproviders.PROVIDERS["plex"].open("someone")


# --- the servers --------------------------------------------------------------

def test_a_change_the_server_refuses_is_said_and_the_rest_are_made():
    server = _Plex(Movie("1", LANTERN, False, "Films"),
                   Movie("2", Film("Sandfall", "2021"), False, "Films"))
    server.fails = {"1"}
    plex = PlexSync(server)
    items = plex.read(None).items
    came = plex.write([Change(item, item, watched=True, rating=8)
                       for item in items], [])
    assert came.done == 1 and [state.film for state, _why in came.failed] == [LANTERN]
    assert server.movies["2"].played and server.movies["2"].film.rating == 8


def test_what_was_changed_is_in_what_the_next_read_is_given():
    plex = PlexSync(_Plex(Movie("1", LANTERN, False, "Films")))
    side = plex.read(None)
    plex.write([Change(side.items[0], side.items[0], watched=True, rating=8)], [])
    kept = mediaserver.unpacked(side.keep["movies"][0])
    assert kept.played and kept.film.rating == 8 and kept.film.dates == ()


def test_a_real_day_told_to_jellyfin_is_passed_on_and_a_stamp_is_not():
    server = _Jellyfin(_item("1", LANTERN), _item("2", Film("Sandfall", "2021")))
    jellyfin = JellyfinSync(server)
    side = jellyfin.read(None)
    jellyfin.write([
        Change(side.items[0], side.items[0], watched=True, last="2024-02-02"),
        Change(side.items[1], side.items[1], watched=True)], [])
    assert server.items["2"]["UserData"]["LastPlayedDate"].startswith(TODAY)
    again = JellyfinSync(server).read(side.keep)
    assert [(state.watched, state.dates) for state in again.items] == [
        (True, ("2024-02-02",)), (True, ())]


def test_a_stamp_stays_one_when_a_library_is_added():
    server = _Jellyfin(_item("1", LANTERN))
    jellyfin = JellyfinSync(server)
    side = jellyfin.read(None)
    jellyfin.write([Change(side.items[0], side.items[0], watched=True)], [])
    side.keep["sections"] = [["another", "Kids"]]
    assert JellyfinSync(server).read(side.keep).items[0].dates == ()


def test_a_stamp_that_turns_out_to_be_a_real_day_is_one():
    server = _Jellyfin(_item("1", LANTERN))
    jellyfin = JellyfinSync(server)
    side = jellyfin.read(None)
    jellyfin.write([Change(side.items[0], side.items[0], watched=True)], [])
    again = JellyfinSync(server)
    side = again.read(side.keep)
    again.write([Change(side.items[0], side.items[0], last=TODAY)], [])
    assert JellyfinSync(server).read(side.keep).items[0].dates == (TODAY,)


def test_a_wish_is_added_by_plex_s_own_catalogue():
    class Match:
        tmdb, imdb = "3", ""

    server = _Plex()
    server.catalogue = {"3": "c3"}
    plex = PlexSync(server, lambda title, year: Match)
    side = plex.read(None)
    came = plex.write([], [State(None, Film("Lantern", "2007")),
                           State(None, Film("Unknown", "1990", tmdb="9"))])
    assert came.done == 1 and len(came.left) == 1
    assert server.wanted[0].key == "c3"
    assert [entry["key"] for entry in side.keep["watchlist"]] == ["c3"]


def test_a_wish_tmdb_did_not_answer_about_has_failed():
    def identify(_title, _year):
        raise webqueue.NoAnswer("TMDb did not answer")

    plex = PlexSync(_Plex(), identify)
    plex.read(None)
    came = plex.write([], [State(None, Film("Lantern", "2007"))])
    assert len(came.failed) == 1 and came.done == 0


def test_a_server_that_cannot_be_read_is_a_provider_that_cannot():
    class Down(_Plex):
        def library(self, kept, whole=False):
            raise plexserver.PlexError("no answer")

    with pytest.raises(ProviderError, match="no answer"):
        PlexSync(Down()).read(None)


# --- Letterboxd ---------------------------------------------------------------

def test_a_change_waits_until_an_export_shows_it(monkeypatch, tmp_path):
    out = tmp_path / "import.csv"
    _export(monkeypatch, [])
    boxd = LetterboxdSync("export.zip", str(out), "2026-10-05")
    side = boxd.read(None)
    source = State(None, LANTERN, True, ("2023-01-01", "2024-02-02"), 8)
    came = boxd.write([Change(source, None, watched=True, dates=source.dates,
                              rating=8)], [State(None, Film("Sandfall", "2021"))])
    assert (came.done, came.waiting) == (0, 2)
    assert [path for path, _what in came.files] == [
        str(out), str(tmp_path / "import-watchlist.csv")]
    with out.open(encoding="utf-8") as handle:
        rows = [row[4:] for row in csv.reader(handle)][1:]
    assert rows == [["2023-01-01", "", ""], ["2024-02-02", "4", "true"]]

    again = LetterboxdSync("export.zip", str(out)).read(side.keep)
    assert again.items == [] and again.sent[0].dates == source.dates
    assert again.sent[0].rating == 8
    assert [state.film.title for state in again.wanted_sent] == ["Sandfall"]

    # An export made later that still lacks them: they were never uploaded.
    _export(monkeypatch, [], made="2026-10-07")
    late = LetterboxdSync("export.zip", str(out)).read(side.keep)
    assert late.sent == [] and late.wanted_sent == []


def test_the_day_a_film_was_logged_is_no_day_it_was_watched(monkeypatch):
    _export(monkeypatch, [Film("Lantern", "2007", logged="2020-07-08")])
    state = LetterboxdSync("export.zip").read(None).items[0]
    assert state.watched and state.dates == () and state.last == ""


def test_a_film_logged_before_the_play_makes_it_a_rewatch(monkeypatch, tmp_path):
    out = tmp_path / "import.csv"
    _export(monkeypatch, [Film("Lantern", "2007", logged="2020-07-08")])
    boxd = LetterboxdSync("export.zip", str(out))
    target = boxd.read(None).items[0]
    boxd.write([Change(State(None, LANTERN, True, ("2023-01-01",)), target,
                       dates=("2023-01-01",))], [])
    assert out.read_text(encoding="utf-8").splitlines()[1].endswith(",true")


def test_nothing_known_and_no_export_is_refused():
    for which in ("", "someaccount"):
        with pytest.raises(ProviderError, match="data export"):
            LetterboxdSync(which).read(None)


def test_a_file_that_is_no_export_is_refused(tmp_path):
    path = tmp_path / "export.zip"
    path.write_text("not a zip")
    for which in (str(path), str(tmp_path / "missing.zip")):
        with pytest.raises(ProviderError):
            LetterboxdSync(which).read(None)


# --- all of them together -----------------------------------------------------

class _World:
    """Three providers of one viewer, who watched each film where they did, on
    days that are known."""

    FILMS = tuple(Film(title, "2007", tmdb=str(number)) for number, title in
                  enumerate(("Lantern", "Sandfall", "Hollow Night", "Copper Lamp"), 1))

    def __init__(self, rng, monkeypatch, path):
        self.watched = {film.tmdb: set() for film in self.FILMS}
        self.path = str(path)
        self.monkeypatch = monkeypatch
        plex, jellyfin, self.site = [], [], []
        for film in self.FILMS:
            days = tuple(sorted(rng.sample(("2023-01-01", "2023-05-05", "2024-02-02"),
                                           rng.randrange(3))))
            plex.append(Movie(film.tmdb, film._replace(dates=days),
                              bool(days) or rng.random() < 0.3, "Films"))
            day = rng.choice(("", "2022-02-02", "2024-06-06"))
            jellyfin.append(_item(film.tmdb, film, bool(day), day))
            logged = rng.random() < 0.4
            diary = ("2021-03-03",) if logged and rng.random() < 0.5 else ()
            if logged:
                self.site.append(film._replace(dates=diary, logged="2025-09-09"))
            self.watched[film.tmdb].update(days, diary, filter(None, (day,)))
        self.plex, self.jellyfin = _Plex(*plex), _Jellyfin(*jellyfin)
        self.kept = {"plex": None, "jellyfin": None, "letterboxd": None}

    def _open(self, name):
        if name == "plex":
            return PlexSync(self.plex)
        if name == "jellyfin":
            return JellyfinSync(self.jellyfin)
        _export(self.monkeypatch, self.site, made=TODAY)
        return LetterboxdSync("export.zip", self.path)

    def sync(self, source, target):
        """One run, and what it changed."""
        one, other = self._open(source), self._open(target)
        here, there = one.read(self.kept[source]), other.read(self.kept[target])
        found = watchsync.diff(watchsync.pairs(watchsync.groups(
            here.items, there.items, one.can.copies, other.can.copies,
            there.sent)), other.can)
        came = other.write(found.changes, [])
        assert not came.failed
        self.kept[source], self.kept[target] = here.keep, there.keep
        return found.changes

    def upload(self):
        """What the user does with the file: every row waiting goes on the
        site."""
        if self.kept["letterboxd"]:
            state = letterboxd.unpacked(self.kept["letterboxd"])
            self.site = letterboxd.merge(self.site, [
                row.film._replace(dates=(row.date,) if row.date else ())
                for row in state.pending])


@pytest.mark.parametrize("seed", range(60))
def test_three_providers_settle_and_invent_no_day(seed, monkeypatch, tmp_path):
    rng = random.Random(seed)
    world = _World(rng, monkeypatch, tmp_path / "import.csv")
    names = sorted(world.kept)
    routes = [(one, other) for one in names for other in names if one != other]
    for _ in range(12):
        world.sync(*rng.choice(routes))
        if rng.random() < 0.4:
            world.upload()
    for _ in range(3):
        for route in routes:
            world.sync(*route)
        world.upload()
    assert not any(world.sync(*route) for route in routes)
    for film in world.site:
        assert set(film.dates) <= world.watched[film.tmdb]
    for name in ("plex", "jellyfin"):
        for state in world._open(name).read(world.kept[name]).items:
            assert set(state.dates) <= world.watched[state.film.tmdb]
