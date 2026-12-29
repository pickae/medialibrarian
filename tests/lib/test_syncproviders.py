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
    traktapi,
    watchsync,
    webqueue,
)
from medialib.lib.filmmatch import Film
from medialib.lib.mediaserver import Library, MediaServerError, Movie, Wanted
from medialib.lib.syncjellyfin import JellyfinSync
from medialib.lib.syncletterboxd import LetterboxdSync
from medialib.lib.syncplex import PlexSync
from medialib.lib.syncproviders import ProviderError
from medialib.lib.synctrakt import TraktSync
from medialib.lib.watchsync import Change, State

pytestmark = pytest.mark.pure

LANTERN = Film("Lantern", "2007", tmdb="3")
WHISTLE = Film("Tin Whistle", "2011")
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

    def tell(self, movie, told):
        one = self._known(movie)
        if told.played:
            one = one._replace(played=True, times=one.times + 1, position=0)
        if told.position:
            one = one._replace(position=told.position)
        if told.rating:
            one = one._replace(film=one.film._replace(rating=told.rating))
        self.movies[movie.key] = one
        return ""

    def catalogue_key(self, film, kind="movie", show_ids=()):
        return self.catalogue.get(film.tmdb, "")

    def add_to_watchlist(self, key):
        self.wanted.append(Wanted(key, LANTERN))


class _Jellyfin(jellyfinserver.Server):
    """The real client, asked over a table in place of the network. Told that an
    item was played and not when, it dates it itself."""

    def __init__(self, *items):
        super().__init__("http://jellyfin", "k", "0" * 32)
        self.items = {item["Id"]: dict(item, UserData=dict(item["UserData"]))
                      for item in items}
        self.sent = []

    def _ask(self, path, params=(), method="GET", body=None):
        said = dict(params)
        if path == "/UserViews":
            return {"Items": [
                {"Name": "Films", "Id": "lib", "CollectionType": "movies"},
                {"Name": "Series", "Id": "tv", "CollectionType": "tvshows"}]}
        if path == "/Items":
            kinds = said["IncludeItemTypes"].split(",")
            return {"Items": [item for item in self.items.values()
                              if item.get("Type", "Movie") in kinds
                              and ("isFavorite" not in said
                                   or item["UserData"].get("IsFavorite"))]}
        data = self.items[path.split("/")[2]]["UserData"]
        self.sent.append((method, path, body))
        if path.startswith("/UserFavoriteItems/"):
            data["IsFavorite"] = True
        else:
            data.update(body)
            if data.get("Played") and not data.get("LastPlayedDate"):
                data["LastPlayedDate"] = TODAY + "T12:00:00.0000000Z"
        return data


class _Trakt(traktapi.Client):
    """The real client, asked over a table in place of the network. It keeps
    every play it is sent, one it has already too."""

    IDS = {("movie", str(number)): 100 + number for number in range(1, 10)}
    SHOW = {"title": "Tin Whistle", "year": 2011, "ids": {"trakt": 500, "tvdb": 77}}

    def __init__(self, name="ann"):
        super().__init__("app", "")
        self.name = name
        self.plays, self.rated, self.wished = [], {}, []
        self.films = {}
        self.stamp = 0
        self.asked, self.sent = [], []
        self.fails = {}

    def _token(self):
        return "t"

    def _send(self, address, params=(), method="GET", body=None, token=""):
        path = address.removeprefix("https://api.trakt.tv")
        if path in self.fails:
            raise traktapi.TraktError("HTTP %d" % self.fails[path], self.fails[path])
        if method == "POST":
            self.sent.append((path, body))
            self.stamp += 1
            return {"not_found": self._take(path, body)}
        if path == "/users/settings":
            return {"user": {"username": self.name.title(), "ids": {"slug": self.name}}}
        if path == "/sync/last_activities":
            stamp = "2026-10-05T00:00:%02d.000Z" % self.stamp
            return {name: {"watched_at": stamp, "rated_at": stamp, "updated_at": stamp}
                    for name in ("movies", "episodes", "watchlist")}
        self.asked.append(path)
        number = dict(params)["page"]
        # Two to a page, however many are asked for.
        return self._listed(path)[2 * (number - 1):2 * number]

    def _listed(self, path):
        kind = "episode" if "episodes" in path else "show" if "shows" in path else "movie"
        if "watchlist" in path:
            return [{"type": kind, kind: thing} for one, thing in self.wished
                    if one == kind]
        if "ratings" in path:
            return [{"rating": rating, **self._entry(key)}
                    for key, rating in self.rated.items() if key[0] == kind]
        return [{"id": number, "watched_at": when, **self._entry(key)}
                for number, (key, when) in enumerate(self.plays) if key[0] == kind]

    def _entry(self, key):
        if key[0] == "movie":
            return {"type": "movie", "movie": self.films[key[1]]}
        return {"type": "episode", "show": self.SHOW,
                "episode": {"season": key[1], "number": key[2]}}

    def _known(self, ids):
        """The number of the film the ids are of, None for one it has not."""
        number = ids.get("trakt") or self.IDS.get(("movie", str(ids.get("tmdb"))))
        if number in self.IDS.values():
            self.films.setdefault(number, {
                "title": "Film %d" % number, "year": 2007,
                "ids": {"trakt": number, "tmdb": number - 100}})
            return number
        return None

    def _take(self, path, body):
        missing = {"movies": [], "shows": [], "seasons": [], "episodes": []}
        for film in body.get("movies", ()):
            number = self._known(film["ids"])
            if number is None:
                missing["movies"].append({**film, "title": None})
            else:
                self._keep_one(path, ("movie", number), film, self.films[number])
        for show in body.get("shows", ()):
            if not (show["ids"].get("tvdb") == 77 or show["ids"].get("trakt") == 500):
                missing["shows"].append(show)
                continue
            if "seasons" not in show:
                self.wished.append(("show", self.SHOW))
            for season in show.get("seasons", ()):
                numbers = [one["number"] for one in season["episodes"]]
                assert len(numbers) == len(set(numbers))
                for one in season["episodes"]:
                    if one["number"] > 50:
                        missing["episodes"].append({"ids": show["ids"], "seasons": [
                            {"number": season["number"], "episodes": [one]}]})
                    else:
                        self._keep_one(path, ("episode", season["number"], one["number"]),
                                       one, None)
        return missing

    def _keep_one(self, path, key, said, thing):
        if path == "/sync/history":
            when = said["watched_at"]
            self.plays.append((key, None if when == "unknown" else when))
        elif path == "/sync/ratings":
            self.rated[key] = said["rating"]
        else:
            self.wished.append(("movie", thing))


def _jellyfin_episode(number, played=False, day="", **data):
    return {"Type": "Episode", "Id": "e%d" % number, "SeriesId": "s1", "Name": "x",
            "ParentIndexNumber": 1, "IndexNumber": number, "ProviderIds": {},
            "UserData": {"Played": played,
                         "LastPlayedDate": day and day + "T12:00:00Z", **data}}


def _plex_episode(number, played=False, days=(), **said):
    return Movie("p%d" % number, WHISTLE._replace(dates=tuple(days)), played, "Series",
                 "episode", (1, number, number), "50", (("tvdb", "77"),),
                 **said)


SERIES = {"Type": "Series", "Id": "s1", "Name": "Tin Whistle", "ProductionYear": 2011,
          "ProviderIds": {"Tvdb": "77"}, "UserData": {}}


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
    with pytest.raises(clioptions.UsageError, match="plex, jellyfin, letterboxd, trakt"):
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


def _between(source, target):
    """What a run from one opened provider to another writes."""
    here, there = source.read(None), target.read(None)
    films = [[state for state in side.items if state.kind == "movie"]
             for side in (here, there)]
    episodes = [[state for state in side.items if state.kind == "episode"]
                for side in (here, there)]
    found = watchsync.diff([
        *watchsync.pairs(watchsync.groups(*films, True, target.can.copies)),
        *watchsync.episodes(*episodes)], target.can)
    return target.write(found.changes, []), found


def test_an_episode_goes_to_jellyfin_with_its_plays_and_how_often():
    server = _Jellyfin(SERIES, _jellyfin_episode(1), _jellyfin_episode(2),
                       _jellyfin_episode(3))
    came, _found = _between(PlexSync(_Plex(
        _plex_episode(1, True, ("2023-01-01", "2024-02-02"), times=3),
        _plex_episode(2, position=90000), _plex_episode(3))), JellyfinSync(server))
    assert came.done == 2
    data = {key: item["UserData"] for key, item in server.items.items()}
    assert (data["e1"]["Played"], data["e1"]["PlayCount"]) == (True, 3)
    assert data["e1"]["LastPlayedDate"].startswith("2024-02-02")
    assert data["e2"]["PlaybackPositionTicks"] == 900000000
    assert not data["e2"]["Played"] and not data["e3"]["Played"]


def test_an_episode_goes_to_plex_marked_once_or_where_it_was_left():
    server = _Plex(_plex_episode(1), _plex_episode(2))
    came, _found = _between(JellyfinSync(_Jellyfin(
        SERIES, _jellyfin_episode(1, True, "2024-02-02", PlayCount=5),
        _jellyfin_episode(2, PlaybackPositionTicks=900000000))), PlexSync(server))
    assert came.done == 2
    assert (server.movies["p1"].played, server.movies["p1"].times) == (True, 1)
    assert server.movies["p2"].position == 90000


def test_no_episode_reaches_a_diary_s_file(monkeypatch, tmp_path):
    _export(monkeypatch, [])
    out = tmp_path / "import.csv"
    _came, found = _between(
        PlexSync(_Plex(_plex_episode(1, True, ("2024-02-02",)),
                       Movie("1", LANTERN, True, "Films"))),
        LetterboxdSync("export.zip", str(out)))
    assert [state.kind for state in found.refused] == ["episode"]
    text = out.read_text(encoding="utf-8")
    assert "Lantern" in text and "Whistle" not in text


def test_a_like_is_never_sent():
    server = _Jellyfin(SERIES, _item("1", LANTERN), _jellyfin_episode(1))
    _between(PlexSync(_Plex(
        Movie("1", LANTERN._replace(rating=9), True, "Films", times=2),
        _plex_episode(1, True))), JellyfinSync(server))
    bodies = [body for _method, _path, body in server.sent if body]
    assert len(bodies) == 2 and not any("Likes" in body for body in bodies)


def test_a_wish_becomes_a_favourite_where_the_library_holds_it():
    server = _Jellyfin(SERIES, _item("1", LANTERN), _jellyfin_episode(1))
    jellyfin = JellyfinSync(server)
    jellyfin.read(None)
    came = jellyfin.write([], [
        State(None, LANTERN), State(None, WHISTLE, kind="show",
                                    show_ids=(("tvdb", "77"),)),
        State(None, Film("Sandfall", "2021"))])
    assert came.done == 2 and [state.film.title for state, _why in came.left] == [
        "Sandfall"]
    assert [path for _method, path, _body in server.sent] == [
        "/UserFavoriteItems/1", "/UserFavoriteItems/s1"]
    side = JellyfinSync(server).read(None)
    assert [(state.film.title, state.kind) for state in side.wanted] == [
        ("Tin Whistle", "show"), ("Lantern", "movie")]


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


# --- Trakt -----------------------------------------------------------------------

def test_every_play_goes_to_trakt_on_its_day_and_none_twice():
    server = _Trakt()
    plex = _Plex(
        Movie("1", LANTERN._replace(rating=9, dates=("2023-01-01", "2024-02-02")), True,
              "Films", last="2024-02-02T20:15:30+00:00"),
        Movie("2", Film("Sandfall", "2021", tmdb="4"), True, "Films"),
        _plex_episode(1, True, ("2023-01-01", "2024-02-02")), _plex_episode(2, True))
    came, _found = _between(PlexSync(plex), TraktSync(server))
    assert came.done == 4 and not came.left and not came.failed
    plays = {}
    for key, when in server.plays:
        plays.setdefault(key, []).append(when)
    assert plays["movie", 103][1] == "2024-02-02T20:15:30.000Z"
    assert plays["movie", 104] == plays["episode", 1, 2] == [None]
    assert len(plays["episode", 1, 1]) == 2
    assert server.rated == {("movie", 103): 9}
    items = {state.film.tmdb or state.at: state
             for state in TraktSync(server).read(None).items}
    assert items["3"].dates == ("2023-01-01", "2024-02-02") and items["3"].rating == 9
    assert items["4"].watched and items["4"].dates == () and items["4"].last == ""
    # And nothing is left to say.
    came, found = _between(PlexSync(plex), TraktSync(server))
    assert found.changes == [] and came.done == 0


def test_trakt_gives_a_server_the_last_play_and_how_many():
    trakt = _Trakt()
    _between(PlexSync(_Plex(_plex_episode(1, True, ("2023-01-01", "2024-02-02")))),
             TraktSync(trakt))
    server = _Jellyfin(SERIES, _jellyfin_episode(1))
    _between(TraktSync(trakt), JellyfinSync(server))
    data = server.items["e1"]["UserData"]
    assert data["PlayCount"] == 2 and data["LastPlayedDate"].startswith("2024-02-02")


def test_a_play_trakt_dates_to_the_epoch_has_no_day():
    server = _Trakt()
    server._known({"tmdb": 3})
    server.plays = [(("movie", 103), "1970-01-01T00:00:00.000Z")]
    (state,) = TraktSync(server).read(None).items
    assert state.watched and state.dates == () and state.last == ""


def test_what_trakt_does_not_know_is_said_and_the_rest_arrives():
    trakt = TraktSync(_Trakt())
    trakt.read(None)
    states = [State(None, LANTERN, True), State(None, Film("Unknown", "1990", tmdb="99"), True),
              State(None, Film("Nameless", "1990"), True),
              State(None, WHISTLE, True, kind="episode", at=(1, 3, 4),
                    show_ids=(("tvdb", "77"),)),
              State(None, WHISTLE, True, kind="episode", at=(1, 60, 60),
                    show_ids=(("tvdb", "77"),)),
              State(None, Film("Other", "1990"), True, kind="episode", at=(1, 1, 1),
                    show_ids=(("tvdb", "78"),))]
    came = trakt.write([Change(state, None, watched=True) for state in states], [])
    assert came.done == 2 and not came.failed
    assert [state.film.title for state, _why in came.left] == [
        "Nameless", "Unknown", "Tin Whistle", "Other"]
    assert [key for key, _when in trakt._client.plays] == [
        ("movie", 103), ("episode", 1, 3), ("episode", 1, 4)]


def test_a_request_trakt_fails_is_not_made_twice():
    server = _Trakt()
    trakt = TraktSync(server)
    trakt.read(None)
    server.fails = {"/sync/history": 502}
    came = trakt.write([Change(State(None, LANTERN, True, rating=8), None, watched=True,
                               rating=8)], [])
    assert came.done == 0 and len(came.failed) == 1
    assert [path for path, _body in server.sent] == ["/sync/ratings"]


def test_a_full_watchlist_is_said():
    server = _Trakt()
    trakt = TraktSync(server)
    trakt.read(None)
    server.fails = {"/sync/watchlist": 420}
    ((_state, why),) = trakt.write([], [State(None, LANTERN)]).failed
    assert "as long as the account may" in why


def test_wishes_go_to_trakt_and_back():
    server = _Trakt()
    trakt = TraktSync(server)
    trakt.read(None)
    came = trakt.write([], [State(None, LANTERN), State(
        None, WHISTLE, kind="show", show_ids=(("tvdb", "77"),))])
    assert came.done == 2
    wanted = TraktSync(server).read(None).wanted
    assert [(state.kind, state.film.tmdb, state.show_ids) for state in wanted] == [
        ("movie", "3", ()), ("show", "", (("tvdb", "77"),))]


def test_only_a_list_that_changed_is_read_again():
    server = _Trakt()
    side = TraktSync(server).read(None)
    server.asked.clear()
    again = TraktSync(server).read(side.keep)
    assert server.asked == [] and again.items == side.items
    TraktSync(server).read(side.keep, whole=True)
    assert len(set(server.asked)) == 6
    server.asked.clear()
    server.stamp += 1
    TraktSync(server).read(side.keep)
    assert len(set(server.asked)) == 6


def test_another_account_than_the_one_named_is_refused(monkeypatch):
    server = _Trakt("ann")
    forgotten = []
    monkeypatch.setattr(server, "forget", lambda: forgotten.append(True))
    assert TraktSync(server, "Ann").account() == "ann" and not forgotten
    with pytest.raises(ProviderError, match="signed in as Ann and not as ben"):
        TraktSync(server, "ben").account()
    assert forgotten


# --- all of them together -----------------------------------------------------

class _World:
    """Every provider of one viewer, who watched each film where they did, on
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
        # And a show, which only the servers have.
        jellyfin.append(SERIES)
        for number in range(1, 5):
            days = tuple(sorted(rng.sample(("2023-01-01", "2024-02-02"),
                                           rng.randrange(3))))
            played = bool(days) or rng.random() < 0.3
            plex.append(_plex_episode(
                number, played, days, times=played * rng.randrange(1, 4),
                position=0 if played else rng.choice((0, 60000))))
            day = rng.choice(("", "2022-02-02", "2024-06-06"))
            jellyfin.append(_jellyfin_episode(
                number, bool(day), day, PlayCount=bool(day) * rng.randrange(1, 4),
                PlaybackPositionTicks=0 if day else rng.choice((0, 300000000))))
            self.watched["", number] = {*days, *filter(None, (day,))}
        self.plex, self.jellyfin = _Plex(*plex), _Jellyfin(*jellyfin)
        self.trakt = _Trakt()
        for film in self.FILMS:
            if rng.random() < 0.4:
                day = rng.choice(("", "2020-04-04", "2023-05-05"))
                self.trakt.plays.append(
                    (("movie", self.trakt._known({"tmdb": film.tmdb})),
                     day + "T12:00:00.000Z" if day else None))
                self.watched[film.tmdb].update(filter(None, (day,)))
        self.kept = {"plex": None, "jellyfin": None, "letterboxd": None, "trakt": None}

    def _open(self, name):
        if name == "plex":
            return PlexSync(self.plex)
        if name == "jellyfin":
            return JellyfinSync(self.jellyfin)
        if name == "trakt":
            return TraktSync(self.trakt)
        _export(self.monkeypatch, self.site, made=TODAY)
        return LetterboxdSync("export.zip", self.path)

    def sync(self, source, target):
        """One run, and what it changed."""
        one, other = self._open(source), self._open(target)
        here, there = one.read(self.kept[source]), other.read(self.kept[target])
        films, episodes = ([[state for state in side.items if state.kind == kind]
                            for side in (here, there)]
                           for kind in ("movie", "episode"))
        found = watchsync.diff([*watchsync.pairs(watchsync.groups(
            *films, one.can.copies, other.can.copies, there.sent)),
            *watchsync.episodes(*episodes)], other.can)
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
def test_every_provider_settles_and_invent_no_day(seed, monkeypatch, tmp_path):
    rng = random.Random(seed)
    world = _World(rng, monkeypatch, tmp_path / "import.csv")
    names = sorted(world.kept)
    routes = [(one, other) for one in names for other in names if one != other]
    for _ in range(20):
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
    for name in ("plex", "jellyfin", "trakt"):
        for state in world._open(name).read(world.kept[name]).items:
            key = ("", state.at[1]) if state.at else state.film.tmdb
            assert set(state.dates) <= world.watched[key]
    assert not any(film.title == WHISTLE.title for film in world.site)
