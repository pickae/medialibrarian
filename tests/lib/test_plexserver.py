"""Tests for medialib.lib.plexserver - a Plex library and its play history
read as films, and what is sent to curl to ask and to change them.

The server is not asked: curl is stood in for, answering each path with the
XML a real server answered it with."""

import pytest

from medialib.lib import mediaserver, plexserver, webfetch
from medialib.lib.filmmatch import Film
from medialib.lib.mediaserver import Told

pytestmark = pytest.mark.pure

_ANSWERS = {
    "/library/sections": """<MediaContainer>
<Directory key="2" type="movie" title="Films"/>
<Directory key="3" type="show" title="Series"/></MediaContainer>""",
    "/library/sections/2/all": """<MediaContainer>
<Video ratingKey="11" title="Watch Out, the Boss Is Back!" originalTitle="Achtung, der Chef"
       year="1991" viewCount="2" userRating="7.0" lastViewedAt="1791921616">
  <Guid id="imdb://tt0101000"/><Guid id="tmdb://4242"/><Guid id="tvdb://9"/>
</Video>
<Video ratingKey="12" title="Lantern" year="2007"/>
</MediaContainer>""",
    "/library/sections/3/all": """<MediaContainer>
<Directory ratingKey="50" title="Tin Whistle" year="2011">
  <Guid id="tvdb://77"/><Guid id="tmdb://7"/></Directory>
<Video ratingKey="99" type="episode" title="Reeds" grandparentRatingKey="50"
       grandparentTitle="Tin Whistle" parentIndex="1" index="2" viewCount="3"
       lastViewedAt="1791921616" userRating="9.0">
  <Media><Part file="/tv/Tin Whistle/Season 01/e02.mkv"/></Media></Video>
<Video ratingKey="98" type="episode" title="Keys" grandparentRatingKey="50"
       grandparentTitle="Tin Whistle" parentIndex="1" index="3" viewOffset="90000"
       lastViewedAt="1791921616"/>
</MediaContainer>""",
    # Two plays of one film on one day are one diary day; somebody else's
    # play is not this account's.
    "/status/sessions/history/all": """<MediaContainer>
<Video ratingKey="11" type="movie" viewedAt="1700000000" accountID="1"/>
<Video ratingKey="11" type="movie" viewedAt="1700000100" accountID="1"/>
<Video ratingKey="11" type="movie" viewedAt="1600000000" accountID="1"/>
<Video ratingKey="12" type="movie" viewedAt="1700000000" accountID="2"/>
<Video ratingKey="99" type="episode" viewedAt="1700000000" accountID="1"/>
</MediaContainer>""",
}


# Three films and a show, newest first, over two pages.
_WATCHLIST = {
    0: """<MediaContainer totalSize="4">
<Video type="movie" ratingKey="c3" title="Lantern" year="2007"><Guid id="tmdb://3"/></Video>
<Directory type="show" ratingKey="s1" title="Harbour Tales">
  <Guid id="tvdb://5"/></Directory>
</MediaContainer>""",
    2: """<MediaContainer totalSize="4">
<Video type="movie" ratingKey="c2" title="Sandfall" year="2021"/>
<Video type="movie" ratingKey="c1" title="Hollow Night" year="2018"/>
</MediaContainer>""",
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
        path = address.split("32400", 1)[1] if "32400" in address else address
        if "Container-Start=" in config and "watchlist" in path:
            start = int(config.split("X-Plex-Container-Start=", 1)[1].split('"')[0])
            return Done(_WATCHLIST[start].encode())
        return Done(_ANSWERS.get(path, "").encode())

    monkeypatch.setattr(webfetch.subprocess, "run", run)
    return sent


def test_the_films_carry_their_ids_rating_and_play_days(curl):
    played, unplayed = plexserver.Server("http://plex:32400", "t").movies()
    assert played.key == "11" and played.played and played.section == "Films"
    assert played.film == Film(
        "Watch Out, the Boss Is Back!", "1991", tmdb="4242", imdb="tt0101000",
        aliases=("Achtung, der Chef",), rating=7,
        dates=(mediaserver.day_of("1600000000"), mediaserver.day_of("1700000000")))
    assert unplayed == plexserver.Movie("12", Film("Lantern", "2007"), False, "Films")


def test_only_the_libraries_named(curl):
    assert plexserver.Server("http://plex:32400", "t").movies(("Other",)) == []


def test_the_token_goes_to_curl_on_stdin(monkeypatch, curl):
    argv_seen = []
    real = webfetch.subprocess.run
    monkeypatch.setattr(webfetch.subprocess, "run",
                        lambda argv, **kw: argv_seen.append(argv) or real(argv, **kw))
    plexserver.Server("http://plex:32400/", "s3cret").movie_sections()
    assert all("s3cret" not in " ".join(argv) for argv in argv_seen)
    assert 'header = "X-Plex-Token: s3cret"' in curl[0]
    assert 'url = "http://plex:32400/library/sections"' in curl[0]


def _tell(**told):
    return plexserver.Server("http://plex:32400", "t").tell(
        plexserver.Movie("12", Film("Lantern"), False, "Films"), Told(**told))


def test_an_episode_carries_its_show_its_number_and_its_plays(curl):
    library = plexserver.Server("http://plex:32400", "t").library(None)
    seen, begun = (one for one in library.movies if one.kind == "episode")
    assert seen.film == Film("Tin Whistle", "2011", tmdb="7", rating=9,
                             dates=(mediaserver.day_of("1700000000"),))
    assert (seen.key, seen.at, seen.show, seen.times, seen.section) == (
        "99", (1, 2, 2), "50", 3, "Series")
    assert seen.show_ids == (("tmdb", "7"), ("tvdb", "77"))
    assert seen.files == ("/tv/Tin Whistle/Season 01/e02.mkv",)
    assert seen.last == "2023-11-14T22:13:20+00:00"
    assert (begun.played, begun.position) == (False, 90000)


def test_when_it_was_last_looked_at_is_no_play(curl):
    # Plex sets it on whatever was begun or marked, so only the history counts.
    moment = mediaserver.day_of("1791921616")
    library = plexserver.Server("http://plex:32400", "t").library(None)
    assert not any(moment in one.film.dates or one.last.startswith(moment)
                   for one in library.movies)


def test_a_mark_is_made_once_whatever_the_number_of_plays(curl):
    assert _tell(played=True, times=5, last="2020-01-01") == ""
    assert len(curl) == 1 and "/:/scrobble" in curl[0]
    assert "2020" not in curl[0]


def test_how_far_it_was_played_is_told_as_a_player_that_stopped(curl):
    _tell(position=90000)
    assert len(curl) == 1 and "/:/progress" in curl[0]
    assert "time=90000" in curl[0] and "state=stopped" in curl[0]


def test_a_rating_is_put(curl):
    _tell(rating=8)
    assert len(curl) == 1 and 'request = "PUT"' in curl[0]
    assert 'data-urlencode = "rating=8"' in curl[0]
    assert 'data-urlencode = "key=12"' in curl[0]


def test_no_server_until_both_are_set(monkeypatch):
    monkeypatch.delenv("plexToken", raising=False)
    monkeypatch.setenv("plexUrl", "http://plex:32400")
    assert plexserver.from_environment() is None


def test_the_watchlist_is_read_page_by_page_with_its_shows(curl):
    wanted = plexserver.Server("http://plex:32400", "t").watchlist()
    assert [(entry.key, entry.film.title, entry.kind) for entry in wanted] == [
        ("c3", "Lantern", "movie"), ("s1", "Harbour Tales", "show"),
        ("c2", "Sandfall", "movie"), ("c1", "Hollow Night", "movie")]
    assert wanted[1].show_ids == (("tvdb", "5"),)


def test_a_known_watchlist_is_read_only_up_to_what_it_knows(curl):
    known = [plexserver.Wanted("c2", Film("Sandfall", "2021")),
             plexserver.Wanted("c1", Film("Hollow Night", "2018"))]
    wanted = plexserver.Server("http://plex:32400", "t").watchlist(known)
    assert [entry.key for entry in wanted] == ["c3", "s1", "c2", "c1"]
    assert len(curl) == 2       # both pages, stopping at the first known film


def test_a_cached_library_reads_only_what_changed(curl):
    server = plexserver.Server("http://plex:32400", "t")
    whole = server.library(None)
    assert whole.whole and len(whole.movies) == 4
    curl.clear()
    again = server.library(whole.cache)
    assert not again.whole
    assert {movie.key: movie for movie in again.movies} == \
        {movie.key: movie for movie in whole.movies}
    asked = " ".join(curl)
    assert all(field + ">>=" in asked for field in plexserver._CHANGED)
    assert "viewedAt>=" in asked


def test_a_cache_from_elsewhere_or_too_old_is_read_whole(curl):
    server = plexserver.Server("http://plex:32400", "t")
    cache = server.library(None).cache
    assert server.library(dict(cache, server="http://other:32400")).whole
    assert server.library(dict(cache, full=0)).whole
    assert server.library(cache, whole=True).whole


def test_a_film_is_found_in_plex_s_catalogue_by_its_tmdb_id(curl, monkeypatch):
    monkeypatch.setitem(_ANSWERS,
                        "https://metadata.provider.plex.tv/library/metadata/matches",
                        '<MediaContainer><Video ratingKey="c9"/></MediaContainer>')
    server = plexserver.Server("http://plex:32400", "t")
    assert server.catalogue_key(Film("Lantern", "2007", tmdb="3")) == "c9"
    assert 'guid=tmdb://3' in curl[-1]
    assert server.catalogue_key(Film("Lantern", "2007")) == ""
    server.add_to_watchlist("c9")
    assert 'request = "PUT"' in curl[-1] and "ratingKey=c9" in curl[-1]


def test_a_show_is_found_in_plex_s_catalogue_by_thetvdb_s_id(curl, monkeypatch):
    monkeypatch.setitem(_ANSWERS,
                        "https://metadata.provider.plex.tv/library/metadata/matches",
                        '<MediaContainer><Directory ratingKey="s9"/></MediaContainer>')
    server = plexserver.Server("http://plex:32400", "t")
    assert server.catalogue_key(Film("Tin Whistle"), "show", (("tvdb", "77"),)) == "s9"
    assert "guid=tvdb://77" in curl[-1] and "type=2" in curl[-1]


def test_another_account_s_plays_when_asked(curl):
    server = plexserver.Server("http://plex:32400", "t", account="2")
    lantern = [movie for movie in server.movies() if movie.key == "12"][0]
    assert lantern.film.dates == (mediaserver.day_of("1700000000"),)
    assert 'accountID=2' in " ".join(curl)


def test_every_version_with_its_files(monkeypatch):
    answers = {
        "/library/sections": '<MediaContainer><Directory key="2" type="movie" '
                             'title="Films"/></MediaContainer>',
        "/library/sections/2/all": """<MediaContainer>
<Video ratingKey="11" title="Lantern" year="2007" editionTitle="Director's Cut">
  <Media><Part file="/films/a/Lantern.mkv"/></Media>
  <Media><Part file="/films/b/Lantern cd1.mkv"/><Part file="/films/b/Lantern cd2.mkv"/></Media>
  <Guid id="imdb://tt0101000"/>
</Video></MediaContainer>"""}

    class Done:
        returncode = 0
        stderr = b""

        def __init__(self, stdout):
            self.stdout = stdout

    monkeypatch.setattr(webfetch.subprocess, "run", lambda argv, input=b"", **_kw:
                        Done(answers[input.decode().split('"')[1]
                                     .split("32400")[1]].encode()))
    one, split = plexserver.Server("http://plex:32400", "t").copies()
    assert one == plexserver.Copy("11", Film("Lantern", "2007", imdb="tt0101000"),
                                  "Films", "Director's Cut", ("/films/a/Lantern.mkv",))
    assert split.files == ("/films/b/Lantern cd1.mkv", "/films/b/Lantern cd2.mkv")


def test_the_local_server_without_a_url(monkeypatch, curl):
    monkeypatch.delenv("plexUrl", raising=False)
    monkeypatch.delenv("plexToken", raising=False)
    server = plexserver.local()
    assert server.url == plexserver.LOCAL
    server.movie_sections()
    assert "X-Plex-Token" not in curl[0]


def test_a_moved_folder_is_scanned_in_the_library_that_holds_it(monkeypatch):
    server = plexserver.Server("http://plex:32400", "t")
    asked = []

    def ask(path, params=(), method="GET"):
        asked.append((path, tuple(params)))
        return plexserver.ET.fromstring(
            '<MediaContainer><Directory key="3" type="show">'
            '<Location path="/tv/a"/></Directory><Directory key="4" '
            'type="show"><Location path="/tv/b"/></Directory></MediaContainer>')

    monkeypatch.setattr(server, "_ask", ask)
    server.rescan("/tv/b/Moss Harbour (2005)")
    assert asked[-1] == ("/library/sections/4/refresh",
                         (("path", "/tv/b/Moss Harbour (2005)"),))
    with pytest.raises(plexserver.PlexError):
        server.rescan("/elsewhere/Moss Harbour")


def test_rescan_matches_windows_paths_with_backslashes(monkeypatch):
    server = plexserver.Server("http://plex:32400", "t")
    asked = []

    def ask(path, params=(), method="GET"):
        asked.append((path, tuple(params)))
        return plexserver.ET.fromstring(
            r'<MediaContainer><Directory key="7" type="movie">'
            r'<Location path="D:\Media\Films"/></Directory></MediaContainer>')

    monkeypatch.setattr(server, "_ask", ask)
    server.rescan(r"D:\Media\Films\Lantern (2007)")
    assert asked[-1] == ("/library/sections/7/refresh",
                         (("path", r"D:\Media\Films\Lantern (2007)"),))
