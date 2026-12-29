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


# --- the reading a census counts with --------------------------------------------
# The views, the items of a view and the extras of an item, answered with
# JSON shaped the way the server's own API documents it (12.4): the field
# groups the census asks for, the per-version streams, the box sets behind
# the collections facet, the pages of a large library, and the special
# features and local trailers shelves. A hermetic stub of its own, because
# these asks carry parameters the sync ones never send.

_CENSUS_USER = "0123456789abcdef0123456789abcdef"

_HEVC = {"Type": "Video", "Codec": "hevc", "Width": 1920, "Height": 1080,
         "AverageFrameRate": 23.976, "BitRate": 8000000,
         "VideoRangeType": "DOVIWithHDR10"}
_DTS = {"Type": "Audio", "Codec": "dts", "Channels": 6, "BitRate": 640000}
_AAC = {"Type": "Audio", "Codec": "aac", "Channels": 2, "BitRate": 192000}

# One rich film: facets, a Dolby Vision stream, two audio tracks, two
# subtitle tracks, three chapter marks, ids and a production location.
_M1 = {"Id": "m1", "Type": "Movie", "Name": "Lantern",
       "OriginalTitle": "The Lantern", "ProductionYear": 2007,
       "OfficialRating": "PG", "Genres": ["Drama"],
       "Studios": [{"Name": "Harbour Pictures", "Id": "st1"}],
       "ProductionLocations": ["USA"],
       "ProviderIds": {"Tmdb": "42", "Imdb": "tt4242424"},
       "RunTimeTicks": 75600000000, "Chapters": [{}, {}, {}],
       "PartCount": 1, "Width": 1920, "Height": 1080,
       "MediaSources": [{
           "Path": "/mnt/one/Lantern.mkv", "Size": 7516446712,
           "RunTimeTicks": 75600000000, "Container": "matroska",
           "Name": "Lantern",
           "MediaStreams": [_HEVC, _DTS, _AAC,
                            {"Type": "Subtitle", "Codec": "subrip"},
                            {"Type": "Subtitle", "Codec": "pgs"}]}]}

# A film split over two files: the second lives in AdditionalParts.
_M3 = {"Id": "m3", "Type": "Movie", "Name": "Cop", "ProductionYear": 2001,
       "PartCount": 2,
       "MediaSources": [{"Path": "/mnt/three/Cop cd1.mkv",
                         "Size": 2700000000, "RunTimeTicks": 27000000000,
                         "Container": "mkv",
                         "MediaStreams": [dict(_HEVC, Width=1280, Height=720,
                                               BitRate=4000000)]}]}
_M3_PART = {"Path": "/mnt/three/Cop cd2.mkv", "RunTimeTicks": 27000000000,
            "Container": "mkv"}

# Two versions of one film, each with its own streams - and chapter marks
# the census may NOT attribute to either version.
_M5 = {"Id": "m5", "Type": "Movie", "Name": "Twice", "ProductionYear": 2010,
       "PartCount": 1, "Chapters": [{}, {}],
       "MediaSources": [
           {"Path": "/mnt/five/Twice.mkv", "Size": 5000000000,
            "RunTimeTicks": 60000000000, "Container": "matroska",
            "MediaStreams": [dict(_HEVC, Codec="hevc", BitRate=9000000), _DTS]},
           {"Path": "/mnt/five/Twice - AV1.mkv", "Size": 3000000000,
            "RunTimeTicks": 60000000000, "Container": "mp4",
            "MediaStreams": [dict(_HEVC, Codec="av1", Width=1280, Height=720,
                                  BitRate=3000000),
                             dict(_AAC, Channels=2)]}]}

# An extra the listing carries anyway belongs to the shelf, not the library.
_M2 = {"Id": "m2", "Type": "Movie", "Name": "Lantern - trailer",
       "ExtraType": "Trailer",
       "MediaSources": [{"Path": "/mnt/one/trailers/x.mkv", "Size": 1}]}

_CENSUS_ANSWERS = {
    ("/Users", "", "", ""): [{"Name": "someone", "Id": _CENSUS_USER}],
    ("/UserViews", "", "", ""): {
        "Items": [{"Name": "Films", "Id": "vf", "CollectionType": "movies"},
                  {"Name": "Series", "Id": "vs", "CollectionType": "tvshows"},
                  {"Name": "Tunes", "Id": "vm",
                   "CollectionType": "music"}],
        "TotalRecordCount": 3},
    # The films view, page by page: a first page of three whose total says
    # there is a fourth, then the fourth.
    ("/Items", "Movie", "vf", "0"): {"Items": [_M1, _M3, _M2],
                                    "TotalRecordCount": 4},
    ("/Items", "Movie", "vf", "3"): {"Items": [_M5],
                                     "TotalRecordCount": 4},
    # The collections facet: one box set of the view, holding one member.
    ("/Items", "BoxSet", "vf", "0"): {
        "Items": [{"Id": "bs1", "Type": "BoxSet", "Name": "Classics"}],
        "TotalRecordCount": 1},
    ("/Items", "", "bs1", "0"): {"Items": [{"Id": "m1"}],
                                "TotalRecordCount": 1},
    ("/Videos/m3/AdditionalParts", "", "", ""): {
        "Items": [_M3_PART], "TotalRecordCount": 1},
    # The extras shelves of the rich film: one special feature, and the
    # same trailer offered twice.
    ("/Items/m1/SpecialFeatures", "", "", ""): [{
        "Id": "x1", "Type": "Movie", "Name": "Deleted reeds",
        "ExtraType": "DeletedScene", "RunTimeTicks": 450000000,
        "MediaSources": [{"Path": "/mnt/one/extras/deleted.mkv",
                          "Size": 45000000, "RunTimeTicks": 450000000,
                          "Container": "matroska",
                          "MediaStreams": [{"Type": "Video", "Codec": "avc",
                                            "Width": 1280, "Height": 720,
                                            "BitRate": 4000000}]}]}],
    ("/Items/m1/LocalTrailers", "", "", ""): [
        {"Id": "x2", "Type": "Movie", "Name": "Trailer",
         "ExtraType": "Trailer", "RunTimeTicks": 900000000,
         "MediaSources": [{"Path": "/mnt/one/extras/trailer.mkv",
                           "Size": 12000000, "RunTimeTicks": 900000000,
                           "Container": "mp4",
                           "MediaStreams": [{"Type": "Video", "Codec": "h264",
                                             "Width": 1280, "Height": 720,
                                             "BitRate": 2500000}]}]},
        {"Id": "x2", "Type": "Movie", "Name": "Trailer",
         "ExtraType": "Trailer"}],
    # The shows view: one series, and its episodes - a lone one, one split
    # over two files, a copy of the split one, and a special of season 0.
    ("/Items", "BoxSet", "vs", "0"): {"Items": [], "TotalRecordCount": 0},
    ("/Items", "Series", "vs", "0"): {
        "Items": [{"Id": "s1", "Type": "Series", "Name": "Tin Whistle",
                   "ProductionYear": 2011, "OfficialRating": "TV-G",
                   "Genres": ["Comedy"], "ProductionLocations": ["UK"],
                   "Studios": [{"Name": "Quay Studios"}],
                   "ProviderIds": {"Tvdb": "77", "Tmdb": "7"}}],
        "TotalRecordCount": 1},
    ("/Items", "Episode", "vs", "0"): {
        "Items": [
            {"Id": "e1", "Type": "Episode", "Name": "Reeds", "SeriesId": "s1",
             "SeriesName": "Tin Whistle", "ParentIndexNumber": 1,
             "IndexNumber": 2, "RunTimeTicks": 15000000000,
             "MediaSources": [{"Path": "/tv/tw/s01e02.mkv",
                               "Size": 700000000,
                               "RunTimeTicks": 15000000000,
                               "Container": "mkv",
                               "MediaStreams": [dict(_HEVC, Width=1280,
                                                     Height=720)]}]},
            {"Id": "e2", "Type": "Episode", "Name": "Keys", "SeriesId": "s1",
             "SeriesName": "Tin Whistle", "ParentIndexNumber": 1,
             "IndexNumber": 3, "PartCount": 2,
             "MediaSources": [{"Path": "/tv/tw/s01e03a.mkv",
                               "Size": 1400000000,
                               "RunTimeTicks": 15000000000,
                               "Container": "mkv", "MediaStreams": []}]},
            {"Id": "e3", "Type": "Episode", "Name": "Keys", "SeriesId": "s1",
             "SeriesName": "Tin Whistle", "ParentIndexNumber": 1,
             "IndexNumber": 3,
             "MediaSources": [{"Path": "/tv/tw/s01e03-copy.mkv",
                               "Size": 1400000000,
                               "RunTimeTicks": 30000000000,
                               "Container": "mkv", "MediaStreams": []}]},
            {"Id": "e4", "Type": "Episode", "Name": "Special",
             "SeriesId": "s1", "SeriesName": "Tin Whistle",
             "ParentIndexNumber": 0, "IndexNumber": 1,
             "MediaSources": [{"Path": "/tv/tw/s00e01.mkv",
                               "Size": 500000000,
                               "RunTimeTicks": 10000000000,
                               "Container": "mkv", "MediaStreams": []}]}],
        "TotalRecordCount": 4},
    ("/Videos/e2/AdditionalParts", "", "", ""): {
        "Items": [{"Path": "/tv/tw/s01e03b.mkv", "RunTimeTicks": 15000000000,
                   "Container": "mkv"}], "TotalRecordCount": 1},
}


@pytest.fixture
def census_curl(monkeypatch):
    """curl stood in for the census's asks, keyed by path and the
    parameters that tell the queries apart."""
    asked = []

    class Done:
        returncode = 0
        stderr = b""

        def __init__(self, stdout):
            self.stdout = stdout

    def run(argv, input=b"", **_kwargs):
        config = input.decode()
        sent = config
        asked.append(sent)
        address = config.split("\n", 1)[0].split('"')[1]
        split = urllib.parse.urlsplit(address)
        query = dict(urllib.parse.parse_qsl(split.query))
        key = (split.path, query.get("IncludeItemTypes", ""),
               query.get("ParentId", ""), query.get("StartIndex", ""))
        answer = _CENSUS_ANSWERS.get(key)
        assert answer is not None, "unexpected ask: %r" % (key,)
        return Done(json.dumps(answer).encode())

    monkeypatch.setattr(webfetch.subprocess, "run", run)
    return asked


def _census_server(user="someone"):
    return jellyfinserver.Server("http://jelly:8096", "k", user)


def test_libraries_answer_with_the_census_kinds_and_the_rest_in_their_own(
        census_curl):
    assert _census_server().libraries() == [("vf", "Films", "movie"),
                                            ("vs", "Series", "show"),
                                            ("vm", "Tunes", "music")]


def test_a_film_is_read_with_its_facets_its_streams_and_its_chapters(
        census_curl):
    films = _census_server().library_items("vf", "movie")
    # Page two reached, and the extra the listing carried dropped: three
    # films remain of the four asked for.
    assert [film.rating_key for film in films] == ["m1", "m3", "m5"]
    lantern = films[0]
    assert (lantern.kind, lantern.title, lantern.year) == ("movie", "Lantern",
                                                           "2007")
    assert lantern.original_title == "The Lantern"
    assert lantern.content_rating == "PG"
    assert lantern.studios == ("Harbour Pictures",)
    assert lantern.genres == ("Drama",)
    assert lantern.countries == ("USA",)
    assert lantern.ids == {"tmdb": "42", "imdb": "tt4242424"}
    assert lantern.collections == ("Classics",)
    media = lantern.media[0]
    assert media.parts[0].file == "/mnt/one/Lantern.mkv"
    assert media.parts[0].size == 7516446712
    assert media.duration == 7560000
    assert (media.width, media.height, media.video_codec) == (1920, 1080,
                                                              "hevc")
    assert media.frame_rate == "23.976"
    assert media.bitrate == 8000          # the video stream's, in kbit
    assert media.audio_channels == 6 and media.audio_codec == "dts"
    assert media.audio_bitrate == 640
    assert media.audio_tracks == 2 and media.subtitles == 2
    assert media.chapters == 3
    assert media.dynamic_range == "DolbyVision+HDR10"


def test_a_split_film_gains_its_parts_after_the_first(census_curl):
    cop = [film for film in _census_server().library_items("vf", "movie")
           if film.rating_key == "m3"][0]
    parts = cop.media[0].parts
    assert [piece.file for piece in parts] == ["/mnt/three/Cop cd1.mkv",
                                               "/mnt/three/Cop cd2.mkv"]
    assert parts[1].duration == 2700000


def test_versions_keep_their_own_streams_and_share_no_chapter_marks(
        census_curl):
    twice = [film for film in _census_server().library_items("vf", "movie")
             if film.rating_key == "m5"][0]
    assert len(twice.media) == 2
    first, second = twice.media
    assert first.container == "matroska" and first.video_codec == "hevc"
    assert second.container == "mp4" and second.video_codec == "av1"
    assert (first.audio_channels, second.audio_channels) == (6, 2)
    # Chapter marks belong to an item, and an item of two versions has no
    # one version to mean them for: none is stated, rather than one being
    # labelled onto both.
    assert first.chapters is None and second.chapters is None


def test_an_episode_carries_its_numbers_even_a_specials_zero(census_curl):
    items = _census_server().library_items("vs", "show")
    series, episodes = items[0], items[1:]
    assert (series.kind, series.title, series.year) == ("show",
                                                        "Tin Whistle", "2011")
    assert series.ids == {"tvdb": "77", "tmdb": "7"}
    assert (series.content_rating, series.studios) == ("TV-G",
                                                       ("Quay Studios",))
    numbers = [(episode.season, episode.episode, episode.episode_end)
               for episode in episodes]
    assert numbers == [("1", "2", ""), ("1", "3", ""), ("1", "3", ""),
                       ("0", "1", "")]
    assert all(episode.parent == "s1" and episode.parent_title ==
               "Tin Whistle" for episode in episodes)
    split = episodes[1]
    assert [piece.file for piece in split.media[0].parts] == [
        "/tv/tw/s01e03a.mkv", "/tv/tw/s01e03b.mkv"]


def test_extras_come_from_both_shelves_and_are_listed_once(census_curl):
    extras = _census_server().item_extras("m1")
    assert [extra.rating_key for extra in extras] == ["x1", "x2"]
    deleted, trailer = extras
    assert (deleted.title, deleted.extra_type) == ("Deleted reeds",
                                                   "DeletedScene")
    assert deleted.file == "/mnt/one/extras/deleted.mkv"
    assert deleted.size == 45000000 and deleted.duration == 45000
    assert (deleted.width, deleted.video_codec, deleted.container) == (
        1280, "avc", "matroska")
    assert (trailer.title, trailer.extra_type) == ("Trailer", "Trailer")
    assert trailer.duration == 90000


def test_an_online_extra_has_no_file_and_says_what_it_has(census_curl,
                                                          monkeypatch):
    online = {"Id": "x9", "Name": "Trailer online", "ExtraType": "Trailer",
              "RunTimeTicks": 1900000000,
              "MediaSources": [{"Container": "mp4"}]}
    monkeypatch.setitem(_CENSUS_ANSWERS,
                        ("/Items/m1/LocalTrailers", "", "", ""), [online])
    found = [extra for extra in _census_server().item_extras("m1")
             if extra.rating_key == "x9"]
    assert len(found) == 1
    extra = found[0]
    assert extra.file == "" and extra.size == 0
    assert extra.duration == 190000
    assert extra.extra_type == "Trailer"


def test_a_collections_failure_costs_the_facet_nothing(census_curl,
                                                       monkeypatch):
    """A box set read the server cannot answer leaves the films counted,
    with no collections on them - a facet is never worth losing a library
    over."""
    def refuse(self, view):
        raise jellyfinserver.JellyfinError("no box sets here")

    monkeypatch.setattr(jellyfinserver.Server, "_collections_of", refuse)
    films = _census_server().library_items("vf", "movie")
    assert [film.rating_key for film in films] == ["m1", "m3", "m5"]
    assert all(film.collections == () for film in films)
