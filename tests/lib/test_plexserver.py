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


# --- the reading a census counts with --------------------------------------------
# The section listing and the extras shelf as the census reads them: every
# facet, every file, every extra by its type - and no viewing statistic
# anywhere, because none of these readers asks for one.

_CENSUS_XML = {
    ("/library/sections", ()): """<MediaContainer>
<Directory key="2" type="movie" title="Films"/>
<Directory key="3" type="show" title="Series"/>
<Directory key="4" type="music" title="Tunes"/></MediaContainer>""",
    ("/library/sections/2/all", (("type", "1"), ("includeGuids", "1"))): """\
<MediaContainer>
<Video ratingKey="11" title="Lantern" originalTitle="The Lantern" year="2007"
       contentRating="PG" studio="Harbour Pictures; Quay Films">
  <Guid id="tmdb://42"/><Guid id="imdb://tt0101000"/>
  <Genre tag="Drama"/><Genre tag="Crime"/><Country tag="USA"/>
  <Collection tag="Classics"/>
  <Media duration="7560000" bitrate="8000" width="1920" height="1080"
         videoFrameRate="24p" videoCodec="hevc" audioChannels="6"
         audioCodec="dts" audioBitrate="640" container="matroska">
    <Part file="/mnt/one/Lantern.mkv" size="7516446712" duration="7560000"
          container="matroska"/>
  </Media>
</Video>
<Video ratingKey="12" title="Lantern" year="2007" editionTitle="Extended">
  <Guid id="tmdb://42"/>
  <Media duration="8100000" bitrate="6000" width="1920" height="1080"
         videoFrameRate="23.976" videoCodec="x264" audioChannels="2"
         audioCodec="aac" container="mp4">
    <Part file="/mnt/two/Lantern Extended.mkv" size="4000000000"
          duration="8100000"/>
  </Media>
</Video>
</MediaContainer>""",
    ("/library/sections/3/all", (("type", "2"), ("includeGuids", "1"))): """\
<MediaContainer>
<Directory ratingKey="50" title="Tin Whistle" year="2011"
           contentRating="TV-G" studio="Quay Studios">
  <Guid id="tvdb://77"/><Genre tag="Comedy"/><Country tag="UK"/></Directory>
</MediaContainer>""",
    ("/library/sections/3/all", (("type", "4"), ("includeGuids", "1"))): """\
<MediaContainer>
<Video ratingKey="99" type="episode" title="Reeds"
       grandparentRatingKey="50" grandparentTitle="Tin Whistle"
       parentIndex="1" index="2" viewCount="3" lastViewedAt="1791921616">
  <Media duration="1500000" bitrate="4000" width="1280" height="720"
         videoFrameRate="25p" videoCodec="avc" audioChannels="2"
         audioCodec="aac" container="mkv">
    <Part file="/tv/Tin Whistle/Season 01/e02.mkv" size="700000000"
          duration="1500000"/>
  </Media>
</Video>
</MediaContainer>""",
    ("/library/metadata/11/extras", ()): """<MediaContainer>
<Video ratingKey="900" type="clip" subtype="trailer" extraType="1"
       title="Trailer" duration="90000">
  <Media duration="90000" bitrate="2500" width="1280" height="720"
         videoCodec="h264" container="mp4">
    <Part file="/mnt/one/trailers/lantern.mkv" size="12000000"
          duration="90000"/>
  </Media>
</Video>
<Video ratingKey="901" type="clip" extraType="10" title="Making of">
  <Media duration="600000" bitrate="1500" width="720" height="480"
         videoCodec="h264" container="mp4">
    <Part key="/library/metadata/901/parts/mp4-1500" container="mp4"/>
  </Media>
</Video>
<Video ratingKey="902" type="clip" extraType="99" title="Odd one"/>
<Video ratingKey="900" type="clip" subtype="trailer" extraType="1"
       title="Trailer"/>
</MediaContainer>""",
}


@pytest.fixture
def census_server(monkeypatch):
    """A server whose every ask is answered from _CENSUS_XML, recording what
    was asked: an ask no fixture answers is a test failure, not an empty
    answer."""
    asked = []

    def ask(path, params=(), method="GET"):
        asked.append((path, tuple(params)))
        xml = _CENSUS_XML.get((path, tuple(params)))
        assert xml is not None, "unexpected ask: %s %s" % (path, params)
        return plexserver.ET.fromstring(xml)

    server = plexserver.Server("http://plex:32400", "t")
    monkeypatch.setattr(server, "_ask", ask)
    return server, asked


def test_libraries_lists_every_kind_including_what_the_census_will_not_count(
        census_server):
    server, _asked = census_server
    assert server.libraries() == [("2", "Films", "movie"),
                                  ("3", "Series", "show"),
                                  ("4", "Tunes", "music")]


def test_section_named_answers_to_a_title_in_any_case_or_to_the_key(
        census_server):
    server, _asked = census_server
    assert server.section_named("films") == ("2", "Films", "movie")
    assert server.section_named("FILMS ") == ("2", "Films", "movie")
    assert server.section_named("3") == ("3", "Series", "show")
    assert server.section_named("Tunes") == ("4", "Tunes", "music")
    assert server.section_named("Nope") is None


def test_an_empty_name_is_no_search_at_all(census_server):
    server, asked = census_server
    assert server.section_named("  ") is None
    assert asked == []


def test_the_films_are_read_with_their_facets_ids_and_files(census_server):
    server, asked = census_server
    films = server.library_items("2", "movie")
    lantern, extended = films
    assert (lantern.rating_key, lantern.kind, lantern.title) == ("11", "movie",
                                                                "Lantern")
    assert lantern.original_title == "The Lantern"
    assert lantern.year == "2007" and lantern.edition == ""
    assert lantern.content_rating == "PG"
    assert lantern.studios == ("Harbour Pictures", "Quay Films")
    assert lantern.ids == {"tmdb": "42", "imdb": "tt0101000"}
    assert lantern.genres == ("Drama", "Crime")
    assert lantern.countries == ("USA",)
    assert lantern.collections == ("Classics",)
    media = lantern.media[0]
    assert media.parts[0] == plexserver.ItemPart(
        "/mnt/one/Lantern.mkv", 7516446712, 7560000, "matroska")
    assert (media.frame_rate, media.video_codec, media.audio_channels,
            media.audio_codec, media.audio_bitrate) == ("24p", "hevc", 6,
                                                        "dts", 640)
    assert extended.edition == "Extended"
    # One request for the whole section, with the ids it needs to tell one
    # film from another same-named one.
    assert asked == [("/library/sections/2/all",
                      (("type", "1"), ("includeGuids", "1")))]


def test_a_show_library_reads_its_shows_then_its_episodes(census_server):
    server, asked = census_server
    shows = server.library_items("3", "show")
    tin, reeds = shows
    assert (tin.rating_key, tin.kind) == ("50", "show")
    assert (tin.year, tin.content_rating, tin.studios) == ("2011", "TV-G",
                                                           ("Quay Studios",))
    assert tin.ids == {"tvdb": "77"} and tin.genres == ("Comedy",)
    assert (reeds.kind, reeds.season, reeds.episode) == ("episode", "1", "2")
    assert (reeds.parent, reeds.parent_title) == ("50", "Tin Whistle")
    assert reeds.media[0].parts[0].file == "/tv/Tin Whistle/Season 01/e02.mkv"
    assert asked == [("/library/sections/3/all",
                      (("type", "2"), ("includeGuids", "1"))),
                     ("/library/sections/3/all",
                      (("type", "4"), ("includeGuids", "1")))]


def test_no_field_of_a_census_record_is_a_viewing_statistic():
    """The episode fixture above carries viewCount and lastViewedAt, and the
    record built from it holds neither: there is no field for a play
    statistic to land in. Nor an account's own stars - content_rating is the
    film's classification, not anybody's opinion of it."""
    for record in (plexserver.LibraryItem, plexserver.LibraryExtra,
                   plexserver.ItemMedia, plexserver.ItemPart):
        names = record._fields
        assert not any("view" in name for name in names), record
        assert "userrating" not in names and "rating" not in names, record


def test_extras_are_typed_by_plex_s_own_word_and_listed_once(census_server):
    server, asked = census_server
    extras = server.item_extras("11")
    trailer, making, odd = extras
    assert [e.rating_key for e in extras] == ["900", "901", "902"]
    assert trailer.extra_type == "trailer"          # the subtype, preferred
    assert trailer.file == "/mnt/one/trailers/lantern.mkv"
    assert trailer.size == 12000000 and trailer.duration == 90000
    assert (trailer.width, trailer.video_codec, trailer.container) == (1280,
                                                                       "h264",
                                                                       "mp4")
    assert making.extra_type == "featurette"       # else the number's name
    assert making.file == ""                       # kept only online
    assert making.duration == 600000
    assert odd.extra_type == ""                    # a number nothing names
    assert asked == [("/library/metadata/11/extras", ())]


def test_the_census_readers_never_ask_for_a_play(census_server):
    server, asked = census_server
    server.libraries()
    server.library_items("2", "movie")
    server.library_items("3", "show")
    server.item_extras("11")
    joined = " ".join(path + " " + repr(params) for path, params in asked)
    assert "history" not in joined
    assert "lastViewedAt" not in joined and "viewCount" not in joined
