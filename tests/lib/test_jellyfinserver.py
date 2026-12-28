"""Tests for medialib.lib.jellyfinserver - a Jellyfin library read as films,
and what is sent to curl to ask and to change it.

The server is not asked: curl is stood in for, answering each path with JSON
shaped the way a Jellyfin 12 server answered it."""

import datetime
import json
import urllib.parse

import pytest

from medialib.lib import jellyfinserver, mediaserver, webfetch
from medialib.lib.mediaserver import Movie, Told

pytestmark = pytest.mark.pure

_USER = "0123456789abcdef0123456789abcdef"

_ANSWERS = {
    "/Users": [{"Name": "someone", "Id": _USER}],
    "/UserViews": {"Items": [
        {"Name": "Films", "Id": "lib1", "CollectionType": "movies"},
        {"Name": "Series", "Id": "lib2", "CollectionType": "tvshows"}]},
    "/Items": {"Items": [
        {"Type": "Series", "Name": "Tin Whistle", "Id": "s1", "ProductionYear": 2011,
         "ProviderIds": {"Tmdb": "7", "Tvdb": "77"}, "UserData": {"Played": False}},
        {"Type": "Episode", "Name": "Reeds", "Id": "e2", "SeriesId": "s1",
         "ParentIndexNumber": 1, "IndexNumber": 2, "ProviderIds": {},
         "UserData": {"Played": True, "PlayCount": 3,
                      "LastPlayedDate": "2024-05-01T12:00:00.0000000Z"},
         "MediaSources": [{"Path": "/tv/Tin Whistle/Season 01/e02.mkv"}]},
        {"Type": "Episode", "Name": "Keys", "Id": "e3", "SeriesId": "s1",
         "ParentIndexNumber": 1, "IndexNumber": 3, "IndexNumberEnd": 4,
         "ProviderIds": {}, "UserData": {
             "Played": False, "PlaybackPositionTicks": 900000000,
             "LastPlayedDate": "2024-05-02T12:00:00.0000000Z"}},
        {"Name": "Watch Out, the Boss Is Back!", "OriginalTitle": "Achtung, der Chef",
         "Id": "a1", "ProductionYear": 1991,
         "ProviderIds": {"Imdb": "tt0101000", "Tmdb": "4242"},
         "UserData": {"Rating": 7.0, "Played": True, "PlayCount": 2,
                      "LastPlayedDate": "2024-05-01T12:00:00.0000000Z"},
         "MediaSources": [
             {"Name": "Watch Out (1991) [imdbid-tt0101000]",
              "Path": "/films/Watch Out (1991) [imdbid-tt0101000]/"
                      "Watch Out (1991) [imdbid-tt0101000].mkv"},
             {"Name": "AV1",
              "Path": "/films/Watch Out (1991) [imdbid-tt0101000]/"
                      "Watch Out (1991) [imdbid-tt0101000] - AV1.mkv"}]},
        {"Name": "Lantern", "Id": "b2", "ProductionYear": 2007, "PartCount": 2,
         "ProviderIds": {},
         "UserData": {"Played": False, "PlayCount": 0},
         "MediaSources": [{"Name": "Lantern (2007) Part1",
                           "Path": "/films/Lantern (2007)/Lantern (2007) Part1.mkv"}]},
    ]},
    "/Videos/b2/AdditionalParts": {"Items": [
        {"Path": "/films/Lantern (2007)/Lantern (2007) Part2.mkv"}]},
}


@pytest.fixture
def curl(monkeypatch):
    """The configs curl was handed, one per call, answered from _ANSWERS."""
    sent = []

    class Done:
        returncode = 0
        stderr = b""

        def __init__(self, stdout):
            self.stdout = stdout

    def run(argv, input=b"", **_kwargs):
        config = input.decode()
        sent.append(config)
        address = config.split("\n", 1)[0].split('"')[1]
        path = urllib.parse.urlsplit(address).path
        answer = _ANSWERS.get(path)
        kinds = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(address).query)
                     ).get("IncludeItemTypes", "").split(",")
        if path == "/Items":
            answer = {"Items": [item for item in answer["Items"]
                                if item.get("Type", "Movie") in kinds]}
        return Done(json.dumps(answer).encode() if answer is not None else b"")

    monkeypatch.setattr(webfetch.subprocess, "run", run)
    return sent


def _server(user="someone"):
    return jellyfinserver.Server("http://jelly:8096", "k", user)


def _query(config):
    address = config.split("\n", 1)[0].split('"')[1]
    return dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(address).query))


def test_the_films_carry_their_ids_rating_and_last_play(curl):
    played, unplayed = _server().movies()
    assert played.key == "a1" and played.played and played.section == "Films"
    film = played.film
    assert (film.title, film.year, film.tmdb, film.imdb, film.rating) == (
        "Watch Out, the Boss Is Back!", "1991", "4242", "tt0101000", 7)
    assert film.aliases == ("Achtung, der Chef",)
    assert film.dates == (jellyfinserver._day("2024-05-01T12:00:00.0000000Z"),)
    assert not unplayed.played and unplayed.film.dates == ()


def test_only_the_movie_libraries_of_the_user_named(curl):
    assert _server().movie_sections() == [("lib1", "Films")]
    assert _query(curl[-1])["userId"] == _USER


def test_a_user_named_nowhere_is_refused(curl):
    with pytest.raises(jellyfinserver.JellyfinError, match="someone"):
        _server("nobody").movie_sections()


def test_with_no_user_named_the_only_one_is_taken(curl):
    assert _server("").user_id() == _USER


def test_the_key_goes_to_curl_on_stdin_and_not_in_the_address(curl):
    _server().movie_sections()
    assert 'Authorization: MediaBrowser Token=\\"k\\"' in curl[0]
    assert "k" not in _query(curl[0]).values()


def test_every_version_with_its_label_and_every_part(curl):
    plain, converted, split = _server().copies()
    assert plain.edition == "" and converted.edition == "AV1"
    assert split.files == ("/films/Lantern (2007)/Lantern (2007) Part1.mkv",
                           "/films/Lantern (2007)/Lantern (2007) Part2.mkv")


_LANTERN = Movie("a1", None, False, "Films")


def _body(config):
    line = next(line for line in config.splitlines() if line.startswith("data-binary"))
    return json.loads(json.loads(line.partition(" = ")[2]))


def test_everything_is_told_in_one_call(curl):
    server = _server()
    server.user_id()
    curl.clear()
    assert server.tell(_LANTERN, Told(True, "2020-07-08", 3, 0, 8)) == ""
    assert len(curl) == 1 and 'request = "POST"' in curl[0]
    assert "/UserItems/a1/UserData" in curl[0] and _query(curl[0])["userId"] == _USER
    assert _body(curl[0]) == {"Played": True, "PlayCount": 3, "Rating": 8,
                              "LastPlayedDate": "2020-07-08T12:00:00.000Z"}


@pytest.mark.parametrize("told, body", [
    (Told(rating=8), {"Rating": 8}),
    (Told(position=90000), {"PlaybackPositionTicks": 900000000}),
    (Told(times=4), {"PlayCount": 4}),
    (Told(True), {"Played": True, "PlayCount": 1}),
    (Told(True, "2024-02-02T20:15:00+00:00"), {
        "Played": True, "PlayCount": 1, "LastPlayedDate": "2024-02-02T20:15:00.000Z"}),
])
def test_only_what_changes_is_told_and_never_a_like(curl, told, body):
    _server().tell(_LANTERN, told)
    assert _body(curl[-1]) == body


def test_what_was_begun_is_begun_no_more_once_it_is_played(curl):
    _server().tell(_LANTERN._replace(position=90000, times=2), Told(True))
    assert _body(curl[-1]) == {"Played": True, "PlayCount": 2,
                               "PlaybackPositionTicks": 0}


def test_the_day_the_server_gives_a_mark_itself_is_answered(curl, monkeypatch):
    monkeypatch.setitem(_ANSWERS, "/UserItems/a1/UserData",
                        {"LastPlayedDate": "2024-05-01T12:00:00.0000000Z"})
    assert _server().tell(_LANTERN, Told(True)) == "2024-05-01"
    monkeypatch.setitem(_ANSWERS, "/UserItems/a1/UserData", {"Played": True})
    assert _server().tell(_LANTERN, Told(True)) == ""
    # Of a server that says nothing, the day has to be taken for one.
    monkeypatch.delitem(_ANSWERS, "/UserItems/a1/UserData")
    assert _server().tell(_LANTERN, Told(True)) == datetime.date.today().isoformat()


def test_an_episode_carries_its_show_and_a_file_of_two_both_numbers(curl):
    one, two = _server().episodes()
    assert (one.kind, one.at, one.show, one.section) == ("episode", (1, 2, 2), "s1",
                                                         "Series")
    assert (one.film.title, one.film.year, one.film.tmdb) == ("Tin Whistle", "2011", "7")
    assert one.show_ids == (("tmdb", "7"), ("tvdb", "77"))
    assert (one.played, one.times, one.position) == (True, 3, 0)
    assert two.at == (1, 3, 4) and two.position == 90000
    # When a thing was put down is no day it was played.
    assert two.last == "" and two.film.dates == ()


def test_the_favourites_still_to_be_watched_are_the_watchlist(curl):
    server = _server()
    assert [(one.key, one.kind) for one in server.watchlist()] == [
        ("s1", "show"), ("b2", "movie")]
    assert _query(curl[-1])["isFavorite"] == "true"
    server.add_to_watchlist("b2")
    assert "/UserFavoriteItems/b2" in curl[-1] and 'request = "POST"' in curl[-1]


def test_the_library_keeps_every_day_a_film_was_seen_played(curl):
    server = _server()
    first = server.library(None)
    entry = next(e for e in first.cache["movies"] if e["key"] == "a1")
    entry["dates"] = ["2019-01-01"]
    again = server.library(first.cache)
    film = next(m for m in again.movies if m.key == "a1").film
    assert "2019-01-01" in film.dates and len(film.dates) == 2
    assert again.cache["provider"] == "jellyfin" and again.whole


def test_a_day_the_run_stamped_is_no_day_watched(curl):
    server = _server()
    first = server.library(None)
    stamped = jellyfinserver._day("2024-05-01T12:00:00.0000000Z")
    movie = next(m for m in first.movies if m.key == "a1")
    mediaserver.updated(first.cache, movie, stamped)
    again = server.library(first.cache)
    assert next(m for m in again.movies if m.key == "a1").film.dates == ()
    assert stamped in next(e for e in again.cache["movies"]
                           if e["key"] == "a1")["marked"]


def test_a_cache_from_another_server_is_not_read(curl):
    server = _server()
    other = server.library(None).cache
    other["movies"][0]["dates"] = ["2019-01-01"]
    other["provider"] = "plex"
    film = next(m for m in server.library(other).movies if m.key == "a1").film
    assert "2019-01-01" not in film.dates


def test_a_folder_is_scanned_again_by_its_path(curl):
    _server().rescan("/films/Lantern (2007)")
    assert "/Library/Media/Updated" in curl[0] and 'request = "POST"' in curl[0]
    assert _body(curl[0]) == {"Updates": [
        {"Path": "/films/Lantern (2007)", "UpdateType": "Modified"}]}


def test_the_server_says_its_version(curl, monkeypatch):
    assert _server().version() == ""
    monkeypatch.setitem(_ANSWERS, "/System/Info/Public", {"Version": "12.4.0"})
    assert _server().version() == "12.4.0"


def test_a_moment_is_read_as_its_local_day():
    assert jellyfinserver._day("") == ""
    assert jellyfinserver._day("not a date") == ""
    assert jellyfinserver._day("2024-05-01T12:00:00.0000000Z").startswith("2024-05-0")


def test_no_server_until_the_key_is_set(monkeypatch):
    monkeypatch.delenv("jellyfinApiKey", raising=False)
    assert jellyfinserver.from_environment() is None
    monkeypatch.setenv("jellyfinApiKey", "k")
    monkeypatch.delenv("jellyfinUrl", raising=False)
    monkeypatch.setenv("jellyfinUser", "someone")
    server = jellyfinserver.from_environment()
    assert server.url == jellyfinserver.LOCAL and server.user == "someone"
    assert jellyfinserver.from_environment("other").user == "other"
