"""`content-census -p` as a run: the reports a Plex library is counted into,
and the refusals that stop it before anything is read.

The server is not asked: curl is stood in for, answering each path with the
XML a real server answered it with - the same stand-in the plexserver tests
use, driven far enough to parse the parameters too, because WHICH listing a
section was asked for is half of what a show library's reading is.
"""

import csv
import io
import json
import os
import re
import shutil
import subprocess
import urllib.parse

import pytest

from medialib import commands
from medialib.cli import census_server, content_census
from medialib.lib import census, runcontext, safety, tooldeps, webfetch

pytestmark = pytest.mark.fs

_SECTIONS = """<MediaContainer>
<Directory key="2" type="movie" title="Films"/>
<Directory key="3" type="show" title="Series"/>
<Directory key="4" type="music" title="Tunes"/>
<Directory key="6" type="movie" title="films"/></MediaContainer>"""

# One title held in two items (one of them an edition), another held in three
# copies with the first split over two files.
_FILMS = """<MediaContainer>
<Video ratingKey="11" title="Lantern" year="2007" contentRating="PG"
       studio="Harbour Pictures">
  <Guid id="tmdb://42"/><Genre tag="Drama"/><Country tag="USA"/>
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
<Video ratingKey="13" title="Cop" year="2001">
  <Media duration="5400000" bitrate="4000" width="1280" height="720"
         videoFrameRate="25p" videoCodec="avc" audioChannels="2"
         audioCodec="aac" container="mkv">
    <Part file="/mnt/three/Cop cd1.mkv" size="2700000000" duration="2700000"/>
    <Part file="/mnt/three/Cop cd2.mkv" size="2700000000" duration="2700000"/>
  </Media>
</Video>
<Video ratingKey="14" title="Cop" year="2001">
  <Media duration="5400000" bitrate="4000" width="1280" height="720"
         videoFrameRate="25p" videoCodec="avc" audioChannels="2"
         audioCodec="aac" container="mkv">
    <Part file="/mnt/four/Cop.mkv" size="2700000000" duration="5400000"/>
  </Media>
</Video>
</MediaContainer>"""

_SHOWS = """<MediaContainer>
<Directory ratingKey="50" title="Tin Whistle" year="2011"
           contentRating="TV-G" studio="Quay Studios">
  <Guid id="tvdb://77"/><Genre tag="Comedy"/><Country tag="UK"/></Directory>
</MediaContainer>"""

_EPISODES = """<MediaContainer>
<Video ratingKey="99" type="episode" title="Reeds" grandparentRatingKey="50"
       grandparentTitle="Tin Whistle" parentIndex="1" index="2"
       viewCount="3" lastViewedAt="1791921616">
  <Media duration="1500000" bitrate="4000" width="1280" height="720"
         videoFrameRate="25p" videoCodec="avc" audioChannels="2"
         audioCodec="aac" container="mkv">
    <Part file="/tv/Tin Whistle/Season 01/e02.mkv" size="700000000"
          duration="1500000"/>
  </Media>
</Video>
<Video ratingKey="98" type="episode" title="Keys" grandparentRatingKey="50"
       grandparentTitle="Tin Whistle" parentIndex="1" index="3">
  <Media duration="3000000" bitrate="4000" width="1280" height="720"
         videoFrameRate="25p" videoCodec="avc" audioChannels="2"
         audioCodec="aac" container="mkv">
    <Part file="/tv/Tin Whistle/Season 01/e03a.mkv" size="1400000000"
          duration="1500000"/>
    <Part file="/tv/Tin Whistle/Season 01/e03b.mkv" size="1400000000"
          duration="1500000"/>
  </Media>
</Video>
<Video ratingKey="97" type="episode" title="Keys" grandparentRatingKey="50"
       grandparentTitle="Tin Whistle" parentIndex="1" index="3">
  <Media duration="3000000" bitrate="4000" width="1280" height="720"
         videoFrameRate="25p" videoCodec="avc" audioChannels="2"
         audioCodec="aac" container="mkv">
    <Part file="/tv/Tin Whistle/Season 01/e03-copy.mkv" size="1400000000"
          duration="3000000"/>
  </Media>
</Video>
</MediaContainer>"""

_EXTRA_TRAILER = """<MediaContainer>
<Video ratingKey="900" type="clip" subtype="trailer" extraType="1"
       title="Trailer" duration="90000">
  <Media duration="90000" bitrate="2500" width="1280" height="720"
         videoCodec="h264" container="mp4">
    <Part file="/mnt/one/trailers/lantern.mkv" size="12000000"
          duration="90000"/>
  </Media>
</Video>
</MediaContainer>"""

_EXTRA_ONLINE = """<MediaContainer>
<Video ratingKey="901" type="clip" extraType="10" title="Making of">
  <Media duration="600000" bitrate="1500" width="720" height="480"
         videoCodec="h264" container="mp4">
    <Part key="/library/metadata/901/parts/mp4-1500" container="mp4"/>
  </Media>
</Video>
</MediaContainer>"""

_EXTRA_DELETED = """<MediaContainer>
<Video ratingKey="903" type="clip" subtype="deletedScene" extraType="2"
       title="Deleted reeds" duration="45000">
  <Media duration="45000" bitrate="4000" width="1280" height="720"
         videoCodec="avc" container="mkv">
    <Part file="/tv/Tin Whistle/extras/deleted.mkv" size="45000000"
          duration="45000"/>
  </Media>
</Video>
</MediaContainer>"""

_EMPTY = "<MediaContainer></MediaContainer>"

_FILMS_ASK = ("/library/sections/2/all",
              (("type", "1"), ("includeGuids", "1")))

_ANSWERS = {
    ("/library/sections", ()): _SECTIONS,
    _FILMS_ASK: _FILMS,
    ("/library/sections/3/all", (("type", "2"), ("includeGuids", "1"))):
        _SHOWS,
    ("/library/sections/3/all", (("type", "4"), ("includeGuids", "1"))):
        _EPISODES,
    ("/library/metadata/11/extras", ()): _EXTRA_TRAILER,
    ("/library/metadata/12/extras", ()): _EXTRA_ONLINE,
    ("/library/metadata/13/extras", ()): _EMPTY,
    ("/library/metadata/14/extras", ()): _EMPTY,
    ("/library/metadata/50/extras", ()): _EXTRA_DELETED,
    ("/library/metadata/99/extras", ()): _EMPTY,
    ("/library/metadata/98/extras", ()): _EMPTY,
    ("/library/metadata/97/extras", ()): _EMPTY,
}


class _Done:
    def __init__(self, stdout=b"", returncode=0, stderr=b""):
        self.stdout = stdout
        self.returncode = returncode
        self.stderr = stderr


@pytest.fixture
def server(monkeypatch):
    """curl stood in for: every ask answered from _ANSWERS, every ask that
    is not there a failure rather than a quiet empty. Anything that is not
    curl - a cube build's DuckDB, say - goes to the real subprocess with
    whatever it was asked with."""
    asked = []
    real_run = subprocess.run

    def run(argv, **kwargs):
        if not argv or argv[0] != "curl":
            return real_run(argv, **kwargs)
        config = kwargs.pop("input", b"").decode()
        url = config.split('url = "', 1)[1].split('"', 1)[0]
        path = url.replace("http://plex:32400", "")
        params = tuple(tuple(pair.split("=", 1))
                       for pair in re.findall(r'data-urlencode = "([^"]*)"',
                                              config))
        asked.append((path, params))
        xml = _ANSWERS.get((path, params))
        assert xml is not None, "unexpected ask: %s %s" % (path, params)
        return _Done(xml.encode())

    monkeypatch.setenv("plexUrl", "http://plex:32400")
    monkeypatch.setenv("plexToken", "t")
    monkeypatch.setattr(webfetch.subprocess, "run", run)
    # A hermetic preflight: curl is "there" whatever this host has, because
    # the stand-in above IS the request.
    monkeypatch.setattr(tooldeps, "tool_present", lambda spec: True)
    return asked


def _said(report):
    """Every row of a report as a dict by column name - the reader a
    spreadsheet is not, and the one that does not care what order the rows
    came out in."""
    text = report.read_text(encoding="utf-8")
    lines = text.splitlines()
    names = next(csv.reader(io.StringIO(lines[0])))
    return [dict(zip(names, next(csv.reader(io.StringIO(line))),
                     strict=True))
            for line in lines[1:]]


def _row_where(rows, **wanted):
    matching = [row for row in rows
                if all(row[key] == value for key, value in wanted.items())]
    assert len(matching) == 1, (wanted, rows)
    return matching[0]


def _run(tmp_path, *arguments, **over):
    options = dict(depth=0, update=False, out_dir=str(tmp_path / "reports"),
                   run_bi=False, separator=",", extension="csv",
                   script_dir="", program="content-census", adequacy=False)
    options.update(over)
    return census_server.run(list(arguments), **options)


class TestAMovieLibrary:
    def test_it_is_counted_as_unique_films_beside_its_files(self, server,
                                                            tmp_path):
        assert _run(tmp_path, "Films") == 0
        reports = tmp_path / "reports"
        video = reports / "videoFilms.csv"
        movies = reports / "moviesFilms.csv"
        extras = reports / "extrasFilms.csv"
        assert video.is_file() and movies.is_file() and extras.is_file()

        # Every file the server lists, under the header the video report of
        # a disk census is written with.
        assert video.read_text().startswith(
            census.columns("video", ",") + "\n")
        assert len(_said(video)) == 5

        # And the films themselves: one title held in two items is ONE film
        # with one edition; the other is two copies, one of them split.
        lantern = _row_where(_said(movies), title="Lantern")
        assert (lantern["year"], lantern["decade"]) == ("2007", "2000")
        assert (lantern["items"], lantern["editions"],
                lantern["duplicates"], lantern["fileCount"]) == ("2", "1",
                                                                 "0", "2")
        assert lantern["genres"] == "Drama"
        assert lantern["countries"] == "USA"
        assert lantern["collections"] == "Classics"
        assert lantern["studios"] == "Harbour Pictures"
        assert lantern["contentRating"] == "PG"
        assert lantern["tmdb"] == "42"
        assert lantern["originalTitle"] == ""
        assert lantern["extras"] == "2"
        cop = _row_where(_said(movies), title="Cop")
        assert (cop["items"], cop["editions"], cop["duplicates"],
                cop["splitItems"], cop["fileCount"]) == ("2", "0", "1", "1",
                                                         "3")
        assert cop["sizeBytes"] == str(2700000000 * 3)
        # What the library HOLDS of Cop: 45 + 45 minutes in the split copy,
        # 90 in the other - every file counted, as the library holds them.
        assert cop["durationSeconds"] == "10800.000"

    def test_the_work_is_named_after_the_library(self, server, tmp_path):
        _run(tmp_path, "Films")
        names = sorted(path.name for path in (tmp_path / "reports").iterdir())
        assert names == ["extrasFilms.csv", "moviesFilms.csv",
                         "videoFilms.csv"]

    def test_a_key_names_a_library_too(self, server, tmp_path):
        assert _run(tmp_path, "2") == 0
        assert (tmp_path / "reports" / "videoFilms.csv").is_file()

    def test_the_same_library_named_twice_is_censused_once(self, server,
                                                           tmp_path,
                                                           capsys):
        assert _run(tmp_path, "Films", "2") == 0
        assert "already being censused" in capsys.readouterr().err

    def test_an_unknown_name_is_refused_listing_what_the_server_holds(
            self, server, tmp_path):
        with pytest.raises(census_server.Refusal) as refusal:
            _run(tmp_path, "Nope")
        text = refusal.value.text
        assert "Nope" in text
        for held in ("Films", "Series", "Tunes"):
            assert held in text
        assert "Nothing was changed." in text
        assert not (tmp_path / "reports").exists()

    def test_a_music_library_is_refused_by_its_kind(self, server, tmp_path):
        with pytest.raises(census_server.Refusal) as refusal:
            _run(tmp_path, "Tunes")
        assert "music library" in refusal.value.text

    def test_two_libraries_whose_reports_would_share_a_name_are_refused(
            self, server, tmp_path):
        with pytest.raises(census_server.Refusal) as refusal:
            _run(tmp_path, "2", "6")
        assert "would both be reported as" in refusal.value.text

    def test_the_verdict_column_follows_a(self, server, tmp_path):
        _run(tmp_path, "Films", adequacy=True)
        for row in _said(tmp_path / "reports" / "videoFilms.csv"):
            assert row["bitrateAdequacy"] in ("starved", "adequate",
                                              "generous", "unknown")

    def test_without_a_the_verdict_column_is_empty(self, server, tmp_path):
        _run(tmp_path, "Films")
        for row in _said(tmp_path / "reports" / "videoFilms.csv"):
            assert row["bitrateAdequacy"] == ""

    def test_tabs_write_tabs(self, server, tmp_path):
        _run(tmp_path, "Films", separator="\t", extension="tsv")
        report = tmp_path / "reports" / "videoFilms.tsv"
        assert report.read_text().splitlines()[0] == \
            census.columns("video", "\t")


class TestAShowLibrary:
    def test_its_shows_and_episodes_are_counted(self, server, tmp_path):
        assert _run(tmp_path, "Series") == 0
        reports = tmp_path / "reports"
        assert (reports / "videoSeries.csv").is_file()
        assert (reports / "showsSeries.csv").is_file()
        assert (reports / "extrasSeries.csv").is_file()

        assert len(_said(reports / "videoSeries.csv")) == 4
        show = _row_where(_said(reports / "showsSeries.csv"),
                          title="Tin Whistle")
        assert (show["year"], show["decade"]) == ("2011", "2010")
        assert (show["episodes"], show["seasons"], show["duplicates"],
                show["splitItems"], show["fileCount"]) == ("3", "1", "1", "1",
                                                           "4")
        assert show["genres"] == "Comedy"
        assert show["countries"] == "UK"
        assert show["contentRating"] == "TV-G"
        assert show["studios"] == "Quay Studios"
        assert show["tvdb"] == "77"
        assert show["extras"] == "1"

        deleted = _row_where(_said(reports / "extrasSeries.csv"),
                             title="Deleted reeds")
        assert (deleted["extraType"], deleted["parentTitle"],
                deleted["parentKind"]) == ("deletedScene", "Tin Whistle",
                                           "show")
        assert deleted["file"] == "/tv/Tin Whistle/extras/deleted.mkv"

    def test_an_episode_s_plays_are_nowhere_in_it(self, server, tmp_path):
        """The episode fixture carries viewCount and lastViewedAt; no column
        of any report holds a play statistic."""
        _run(tmp_path, "Series")
        reports = tmp_path / "reports"
        for name in ("videoSeries.csv", "showsSeries.csv",
                     "extrasSeries.csv"):
            head = reports.joinpath(name).read_text().splitlines()[0]
            assert "view" not in head.casefold(), name
            assert "userrating" not in head.casefold(), name


class TestWhereTheReportsGo:
    def test_without_o_they_land_in_the_working_directory(self, server,
                                                          tmp_path,
                                                          monkeypatch):
        monkeypatch.chdir(tmp_path)
        assert _run(tmp_path, "Films", out_dir="") == 0
        assert (tmp_path / "videoFilms.csv").is_file()
        assert (tmp_path / "moviesFilms.csv").is_file()

    def test_a_folder_made_for_reports_no_library_holds_is_given_back(
            self, server, tmp_path, monkeypatch, capsys):
        monkeypatch.setitem(_ANSWERS, _FILMS_ASK, _EMPTY)
        made = tmp_path / "made" / "for"
        assert _run(tmp_path, "Films", out_dir=str(made)) == 1
        assert "holds nothing to count" in capsys.readouterr().err
        assert not made.exists()
        assert not (tmp_path / "made").exists()


class TestHandingOver:
    def test_b_hands_the_reports_to_content_census_bi(self, server, tmp_path,
                                                      monkeypatch):
        handed = []
        monkeypatch.setattr(commands, "run_command",
                            lambda command, argv, **kw:
                            handed.append((command, list(argv))))
        _run(tmp_path, "Films", run_bi=True)
        assert len(handed) == 1
        command, reports = handed[0]
        assert command == "content-census-bi"
        assert len(reports) == 3
        assert all(os.path.isfile(report) for report in reports)

    def test_an_interrupted_run_builds_no_cubes(self, server, tmp_path,
                                               monkeypatch):
        handed = []
        monkeypatch.setattr(commands, "run_command",
                            lambda command, argv, **kw:
                            handed.append((command, list(argv))))

        stood_in = webfetch.subprocess.run

        def interrupting(argv, **kwargs):
            if argv and argv[0] == "curl" \
                    and b"/library/metadata/13/extras" in kwargs.get(
                        "input", b""):
                # The interrupt lands mid-pass: what was read before it is
                # kept, and the run ends 130 without building anything.
                open(runcontext.get("ABORT_FLAG", "/nonexistent"), "w").close()
            return stood_in(argv, **kwargs)

        monkeypatch.setattr(webfetch.subprocess, "run", interrupting)
        assert _run(tmp_path, "Films", run_bi=True) == \
            safety.INTERRUPTED_EXIT_STATUS
        assert handed == []
        # The reports hold what was read: both of Lantern's extras were read
        # before the stop.
        lantern = _row_where(_said(tmp_path / "reports" / "moviesFilms.csv"),
                             title="Lantern")
        assert lantern["extras"] == "2"


class TestTheCommandLine:
    """The wiring from content-census's own command line into this mode."""

    def test_p_sends_the_run_to_the_plex_half(self, server, tmp_path,
                                              monkeypatch):
        monkeypatch.chdir(tmp_path)
        status = content_census.main(["-p", "Films"], script_dir="")
        assert status == 0
        assert (tmp_path / "videoFilms.csv").is_file()

    @pytest.mark.skipif(shutil.which("duckdb") is None,
                        reason="the cubes need the DuckDB CLI")
    def test_the_reports_build_into_real_cubes(self, server, tmp_path):
        """The whole promise of -b over a Plex run: the three reports become
        a database whose movies cube counts UNIQUE FILMS, and the page is
        written beside it."""
        from medialib.cli import content_census_bi
        assert _run(tmp_path, "Films") == 0
        db = tmp_path / "cube.duckdb"
        status = content_census_bi.main(
            [str(tmp_path / "reports"), "-o", str(db)],
            program="content-census-bi")
        assert status == 0
        assert db.is_file()

        def scalar(sql):
            done = subprocess.run(["duckdb", "-noheader", "-list", str(db),
                                   "-c", sql], capture_output=True, text=True)
            assert done.returncode == 0, done.stderr
            return done.stdout.strip()

        # Two unique films, held in five files, with two extras between
        # them - each the cube's own count of its own rows.
        assert scalar("SELECT titles FROM moviesCube WHERE depth = 0") == "2"
        assert scalar("SELECT COUNT(*) FROM moviesFiles") == "2"
        assert scalar("SELECT files FROM videoCube WHERE depth = 0") == "5"
        assert scalar("SELECT extras FROM extrasCube WHERE depth = 0") == "2"
        # The facets are axes: a genre bucket rolls the film up under it.
        assert scalar("SELECT title FROM moviesFacts WHERE genre = 'drama'") \
            == "Lantern"

    def test_d_is_refused_under_p_before_anything_is_read(self, capsys):
        status = content_census.main(["-p", "-d", "1", "Films"],
                                     script_dir="")
        assert status == 1
        assert "-d" in capsys.readouterr().err

    def test_u_is_refused_under_p(self, capsys):
        status = content_census.main(["-p", "-u", "Films"], script_dir="")
        assert status == 1
        err = capsys.readouterr().err
        assert "-u" in err and "never reads the disks" in err

    def test_a_server_that_cannot_be_asked_is_refused_with_the_settings_it_needs(
            self, monkeypatch, tmp_path):
        monkeypatch.setenv("plexUrl", "http://nowhere:32400")
        monkeypatch.setenv("plexToken", "t")

        def refused(argv, input=b"", **_kwargs):
            return _Done(b"", 1, b"Failed to connect (1)")

        monkeypatch.setattr(webfetch.subprocess, "run", refused)
        monkeypatch.setattr(tooldeps, "tool_present", lambda spec: True)
        with pytest.raises(census_server.Refusal) as refusal:
            census_server.run(["Films"], depth=0, update=False,
                            out_dir=str(tmp_path / "reports"), run_bi=False,
                            separator=",", extension="csv", script_dir="",
                            program="content-census")
        text = refusal.value.text
        assert "could not be asked" in text
        assert "set plexUrl and plexToken" in text
        assert "Nothing was changed." in text

# --- the same run against a Jellyfin server ---------------------------------------
# The same three readers over JSON instead of XML, answered from a shelf
# shaped the way the server's own API documents them - and a server that
# states more per file than a Plex listing does: the streams of every
# version, the chapter marks, the collections held in box sets.

_JELLY_USER = "0123456789abcdef0123456789abcdef"

_RICH_SOURCE = {
    "Path": "/mnt/one/Lantern.mkv", "Size": 7516446712,
    "RunTimeTicks": 75600000000, "Container": "matroska",
    "MediaStreams": [
        {"Type": "Video", "Codec": "hevc", "Width": 1920, "Height": 1080,
         "AverageFrameRate": 23.976, "BitRate": 8000000,
         "VideoRangeType": "DOVIWithHDR10"},
        {"Type": "Audio", "Codec": "dts", "Channels": 6, "BitRate": 640000},
        {"Type": "Subtitle", "Codec": "subrip"}]}

_JELLY_ANSWERS = {
    ("/Users", "", "", ""): [{"Name": "someone", "Id": _JELLY_USER}],
    ("/UserViews", "", "", ""): {
        "Items": [{"Name": "Films", "Id": "vf", "CollectionType": "movies"},
                  {"Name": "Series", "Id": "vs", "CollectionType": "tvshows"},
                  {"Name": "Tunes", "Id": "vm",
                   "CollectionType": "music"}],
        "TotalRecordCount": 3},
    # One film, held twice: a rich entry with every stream stated, and a
    # plain second entry of the same catalogue id beside it.
    ("/Items", "Movie", "vf", "0"): {
        "Items": [
            {"Id": "m1", "Type": "Movie", "Name": "Lantern",
             "ProductionYear": 2007, "OfficialRating": "PG",
             "Genres": ["Drama"],
             "Studios": [{"Name": "Harbour Pictures"}],
             "ProductionLocations": ["USA"],
             "ProviderIds": {"Tmdb": "42"},
             "RunTimeTicks": 75600000000, "Chapters": [{}, {}],
             "PartCount": 1, "MediaSources": [_RICH_SOURCE]},
            {"Id": "m2", "Type": "Movie", "Name": "Lantern",
             "ProductionYear": 2007, "ProviderIds": {"Tmdb": "42"},
             "PartCount": 1,
             "MediaSources": [{"Path": "/mnt/two/Lantern alt.mkv",
                               "Size": 4000000000,
                               "RunTimeTicks": 75600000000,
                               "Container": "mp4"}]}],
        "TotalRecordCount": 2},
    ("/Items", "BoxSet", "vf", "0"): {
        "Items": [{"Id": "bs1", "Type": "BoxSet", "Name": "Classics"}],
        "TotalRecordCount": 1},
    ("/Items", "", "bs1", "0"): {"Items": [{"Id": "m1"}],
                                 "TotalRecordCount": 1},
    ("/Items/m1/SpecialFeatures", "", "", ""): [],
    ("/Items/m1/LocalTrailers", "", "", ""): [{
        "Id": "x5", "Name": "Trailer", "ExtraType": "Trailer",
        "RunTimeTicks": 900000000,
        "MediaSources": [{"Path": "/mnt/one/trailers/t.mkv",
                          "Size": 12000000, "RunTimeTicks": 900000000,
                          "Container": "mp4"}]}],
    ("/Items/m2/SpecialFeatures", "", "", ""): [],
    ("/Items/m2/LocalTrailers", "", "", ""): [],
    # A show view: one series, two episodes, one special feature on the
    # series itself.
    ("/Items", "Series", "vs", "0"): {
        "Items": [{"Id": "s1", "Type": "Series", "Name": "Tin Whistle",
                   "ProductionYear": 2011, "Genres": ["Comedy"],
                   "ProductionLocations": ["UK"],
                   "ProviderIds": {"Tvdb": "77"}}],
        "TotalRecordCount": 1},
    ("/Items", "Episode", "vs", "0"): {
        "Items": [
            {"Id": "e1", "Type": "Episode", "Name": "Reeds",
             "SeriesId": "s1", "SeriesName": "Tin Whistle",
             "ParentIndexNumber": 1, "IndexNumber": 1,
             "MediaSources": [{"Path": "/tv/tw/s01e01.mkv",
                               "Size": 700000000,
                               "RunTimeTicks": 15000000000,
                               "Container": "mkv",
                               "MediaStreams": [{"Type": "Video",
                                                 "Codec": "avc",
                                                 "Width": 1280,
                                                 "Height": 720}]}]},
            {"Id": "e2", "Type": "Episode", "Name": "Keys",
             "SeriesId": "s1", "SeriesName": "Tin Whistle",
             "ParentIndexNumber": 1, "IndexNumber": 2,
             "MediaSources": [{"Path": "/tv/tw/s01e02.mkv",
                               "Size": 700000000,
                               "RunTimeTicks": 15000000000,
                               "Container": "mkv"}]}],
        "TotalRecordCount": 2},
    ("/Items", "BoxSet", "vs", "0"): {"Items": [], "TotalRecordCount": 0},
    ("/Items/s1/SpecialFeatures", "", "", ""): [{
        "Id": "x6", "Name": "Deleted reeds", "ExtraType": "DeletedScene",
        "RunTimeTicks": 450000000,
        "MediaSources": [{"Path": "/tv/tw/extras/deleted.mkv",
                          "Size": 45000000, "RunTimeTicks": 450000000,
                          "Container": "matroska"}]}],
    ("/Items/s1/LocalTrailers", "", "", ""): [],
    ("/Items/e1/SpecialFeatures", "", "", ""): [],
    ("/Items/e1/LocalTrailers", "", "", ""): [],
    ("/Items/e2/SpecialFeatures", "", "", ""): [],
    ("/Items/e2/LocalTrailers", "", "", ""): [],
}


@pytest.fixture
def jelly(monkeypatch):
    """A Jellyfin server stood in for: the settings naming it, and curl
    answering its JSON. The answers come back copyable, because one test
    needs a server whose users are ambiguous."""
    asked = []
    answers = dict(_JELLY_ANSWERS)

    class Done:
        returncode = 0
        stderr = b""

        def __init__(self, stdout):
            self.stdout = stdout

    def run(argv, input=b"", **_kwargs):
        if argv and argv[0] != "curl":
            return subprocess.run(argv, input=input, **_kwargs)
        config = input.decode()
        asked.append(config)
        address = config.split("\n", 1)[0].split('"')[1]
        split = urllib.parse.urlsplit(address)
        query = dict(urllib.parse.parse_qsl(split.query))
        if split.path.startswith("/Items/"):
            key = (split.path, "", "", "")
        else:
            key = (split.path, query.get("IncludeItemTypes", ""),
                   query.get("ParentId", ""), query.get("StartIndex", ""))
        answer = answers.get(key)
        assert answer is not None, "unexpected ask: %r" % (key,)
        return Done(json.dumps(answer).encode())

    monkeypatch.setenv("mediaServer", "jellyfin")
    monkeypatch.setenv("jellyfinUrl", "http://jelly:8096")
    monkeypatch.setenv("jellyfinApiKey", "k")
    monkeypatch.setenv("jellyfinUser", "someone")
    monkeypatch.setattr(webfetch.subprocess, "run", run)
    monkeypatch.setattr(tooldeps, "tool_present", lambda spec: True)
    return asked, answers


class TestJellyfinMode:
    def test_a_jellyfin_library_is_counted_with_its_facets_and_every_stream(
            self, jelly, tmp_path):
        asked, _answers = jelly
        assert _run(tmp_path, "Films") == 0
        reports = tmp_path / "reports"

        films = _row_where(_said(reports / "moviesFilms.csv"),
                           title="Lantern")
        assert (films["items"], films["duplicates"],
                films["fileCount"]) == ("2", "1", "2")
        assert (films["year"], films["decade"], films["tmdb"]) == (
            "2007", "2000", "42")
        assert films["genres"] == "Drama"
        assert films["countries"] == "USA"
        assert films["studios"] == "Harbour Pictures"
        assert films["contentRating"] == "PG"
        assert films["collections"] == "Classics"
        assert films["extras"] == "1"

        rows = _said(reports / "videoFilms.csv")
        assert len(rows) == 2
        rich = _row_where(rows, path="/mnt/one/Lantern.mkv")
        plain = _row_where(rows, path="/mnt/two/Lantern alt.mkv")
        assert rich["dynamicRange"] == "DolbyVision+HDR10"
        assert rich["audioTracks"] == "1" and rich["subtitleTracks"] == "1"
        assert rich["chapters"] == "2"
        assert rich["firstAudioChannels"] == "6"
        assert rich["firstAudioCodec"] == "dts"
        assert rich["firstAudioBitrateBitsPerSecond"] == "640000"
        assert rich["videoBitrateBitsPerSecond"] == "8000000"
        assert rich["frameRateFps"] == "23.976"
        assert rich["resolution"] == "1920x1080"
        # The second entry states no streams: those columns are empty on
        # its row, and not zero.
        assert plain["audioTracks"] == ""
        assert plain["subtitleTracks"] == ""
        assert plain["chapters"] == ""
        assert plain["dynamicRange"] == ""

        trailer = _row_where(_said(reports / "extrasFilms.csv"),
                             title="Trailer")
        assert trailer["extraType"] == "Trailer"
        assert trailer["parentTitle"] == "Lantern"
        assert trailer["parentKind"] == "movie"
        assert trailer["durationSeconds"] == "90.000"

        # No user data was asked for anywhere: the census counts what the
        # library holds, and this is where that promise is checked.
        for config in asked:
            assert "userdata" not in config.casefold(), config

    def test_the_shows_counts_arrive_from_a_jellyfin_view(self, jelly,
                                                          tmp_path):
        assert _run(tmp_path, "Series") == 0
        reports = tmp_path / "reports"
        show = _row_where(_said(reports / "showsSeries.csv"),
                          title="Tin Whistle")
        assert (show["episodes"], show["seasons"], show["duplicates"],
                show["fileCount"], show["extras"]) == ("2", "1", "0", "2",
                                                       "1")
        assert show["genres"] == "Comedy"
        assert show["countries"] == "UK"
        assert show["tvdb"] == "77"
        assert len(_said(reports / "videoSeries.csv")) == 2
        deleted = _row_where(_said(reports / "extrasSeries.csv"),
                             title="Deleted reeds")
        assert deleted["extraType"] == "DeletedScene"
        assert deleted["parentKind"] == "show"

    def test_a_music_view_is_refused_by_its_kind(self, jelly, tmp_path):
        with pytest.raises(census_server.Refusal) as refusal:
            _run(tmp_path, "Tunes")
        assert 'Jellyfin library "Tunes" is a music library' in \
            refusal.value.text

    def test_an_unknown_name_lists_the_jellyfin_libraries(self, jelly,
                                                         tmp_path):
        with pytest.raises(census_server.Refusal) as refusal:
            _run(tmp_path, "Nope")
        text = refusal.value.text
        assert "no Jellyfin library on the server" in text
        for held in ("Films", "Series", "Tunes"):
            assert held in text

    def test_a_server_whose_users_are_ambiguous_is_refused_with_the_settings(
            self, jelly, tmp_path, monkeypatch):
        _asked, answers = jelly
        answers[("/Users", "", "", "")] = [
            {"Name": "one", "Id": _JELLY_USER},
            {"Name": "two", "Id": _JELLY_USER}]
        monkeypatch.setenv("jellyfinUser", "")
        with pytest.raises(census_server.Refusal) as refusal:
            _run(tmp_path, "Films")
        text = refusal.value.text
        assert "could not be asked" in text
        assert "set jellyfinUrl and jellyfinUser and jellyfinApiKey" in text

    def test_the_long_flag_names_the_same_run(self, jelly, tmp_path,
                                              monkeypatch):
        monkeypatch.chdir(tmp_path)
        status = content_census.main(["--server", "Films"], script_dir="")
        assert status == 0
        assert (tmp_path / "videoFilms.csv").is_file()

    def test_b_hands_the_jellyfin_reports_to_the_cube_builder(self, jelly,
                                                              tmp_path,
                                                              monkeypatch):
        handed = []
        monkeypatch.setattr(commands, "run_command",
                            lambda command, argv, **kw:
                            handed.append((command, list(argv))))
        _run(tmp_path, "Films", run_bi=True)
        assert len(handed) == 1
        command, reports = handed[0]
        assert command == "content-census-bi"
        assert len(reports) == 3
        assert all(os.path.isfile(report) for report in reports)
