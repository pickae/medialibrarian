"""Tests for videoserver-sync: what a run plans, says and writes between the
providers there are, and with one more that only this file knows."""

import csv
import json
import sys
import types
import zipfile

import pytest

from medialib.cli import videoserver_sync as sync
from medialib.lib import jellyfinserver, mediaserver, plexserver, syncproviders, syncstate
from medialib.lib.filmmatch import Film
from medialib.lib.mediaserver import Library, MediaServerError, Movie, Wanted
from medialib.lib.syncproviders import Outcome, Provider, ProviderError, Side
from medialib.lib.watchsync import Can, State

pytestmark = pytest.mark.pure

SERVER = Can(plays="none", watchlist="films", copies=True)
DIARY = Can(plays="all", creates=True, watchlist="films")
ALL = frozenset(sync.PARTS)


# --- the plan -------------------------------------------------------------------

def _movie(title, year="2007", watched=False, rating=0, dates=(), library="Films", **ids):
    return State(title, Film(title, year, **ids), watched, tuple(dates), rating,
                 library=library)


def _logged(title, year="2007", rating=0, dates=(), **ids):
    return State(title, Film(title, year, **ids), True, tuple(dates), rating)


def _end(items, can, sent=(), wanted=(), wanted_sent=()):
    stub = types.SimpleNamespace(can=can, read_only="")
    return sync.End("Side", syncproviders.PROVIDERS["plex"], stub,
                    syncstate.Kept("", None, {}),
                    Side(items, list(wanted), {}, True, sent=sent,
                         wanted_sent=wanted_sent))


def _to_server(movies, films, **kwargs):
    return sync.plan(_end(films, DIARY), _end(movies, SERVER), ALL, **kwargs)


def _to_diary(movies, films, sent=()):
    return sync.plan(_end(movies, SERVER), _end(films, DIARY, sent=sent), ALL)


def _marked(plan):
    return [change.target.item for change in plan.changes if change.watched]


def test_a_film_written_differently_is_marked_watched():
    plan = _to_server([_movie("12 Lanterns", "1995"), _movie("Copper Lamp", "1992")],
                      [_logged("Twelve Lanterns", "1995")])
    assert _marked(plan) == ["12 Lanterns"]


def test_a_film_a_year_apart_is_not_the_film_when_the_server_holds_the_film_itself():
    plan = _to_server([_movie("Hollow", "2020"),
                       _movie("HOLLOW", "2021", watched=True)],
                      [_logged("HOLLOW", "2021")])
    assert plan.changes == []


def test_every_copy_of_a_film_is_marked_and_rated():
    plan = _to_server([_movie("Lantern"), _movie("Lantern", library="Kids")],
                      [_logged("Lantern", rating=7)])
    assert [(change.watched, change.rating) for change in plan.changes] == [
        (True, 7), (True, 7)]


def test_a_film_that_may_be_either_of_two_is_said_and_left_alone():
    twins = [_logged("The Harbour Tales", "1977"), _logged("Harbour Tales, The", "1977")]
    plan = _to_server([_movie("Harbour Tales", "1977")], twins)
    assert plan.changes == [] and len(plan.ambiguous) == 1
    assert len(plan.ambiguous[0][1].ambiguous) == 2
    # Nothing to say where it would have changed nothing.
    assert _to_server([_movie("Harbour Tales", "1977", watched=True)],
                      twins).ambiguous == []
    # The watched one is not told to the diary either, and that is said.
    assert len(_to_diary([_movie("Harbour Tales", "1977", watched=True)],
                         twins).ambiguous) == 1


def test_every_play_the_diary_lacks_goes_to_it():
    plan = _to_diary([_movie("Lantern", watched=True, rating=8,
                             dates=("2023-01-01", "2024-02-02"))],
                     [_logged("Lantern", dates=("2023-01-01",))])
    (change,) = plan.changes
    assert (change.dates, change.rating) == (("2024-02-02",), 8)


def test_a_film_watched_with_no_play_on_record_goes_undated():
    (change,) = _to_diary([_movie("Lantern", watched=True)], []).changes
    assert change.watched and change.dates == ()


def test_what_was_sent_for_one_copy_is_not_sent_again_for_another():
    sent = [State(None, Film("Lantern", "2007"), True, ("2023-01-01",))]
    movies = [_movie("Lantern", watched=True, dates=("2023-01-01",)),
              _movie("Lantern", watched=True, dates=("2023-01-01",), library="Kids")]
    assert _to_diary(movies, [], sent).changes == []


def test_two_ratings_that_disagree_change_neither():
    plan = _to_server([_movie("Lantern", watched=True, rating=4)],
                      [_logged("Lantern", rating=8)])
    assert plan.changes == [] and len(plan.disagree) == 1


@pytest.mark.parametrize("parts, change", [
    ({"watched"}, (True, 0)), ({"ratings"}, (False, 8)),
    ({"watched", "ratings"}, (True, 8)), ({"watchlist"}, None)])
def test_only_the_parts_asked_for_are_carried(parts, change):
    plan = sync.plan(_end([_logged("Lantern", rating=8)], DIARY,
                          wanted=[_movie("Sandfall")]),
                     _end([_movie("Lantern")], SERVER), frozenset(parts))
    assert [(one.watched, one.rating) for one in plan.changes] == (
        [change] if change else [])
    assert len(plan.wanted) == ("watchlist" in parts)


def test_a_rating_alone_adds_no_film_to_a_diary():
    plan = sync.plan(_end([_movie("Lantern", watched=True, rating=8)], SERVER),
                     _end([], DIARY), frozenset({"ratings"}))
    assert plan.changes == [] and plan.absent == []


def test_only_the_libraries_asked_for_are_changed():
    plan = _to_server([_movie("Lantern"), _movie("Lantern", library="Kids")],
                      [_logged("Lantern")], sections=("Kids",))
    assert [change.target.library for change in plan.changes] == ["Kids"]


def test_a_wish_goes_nowhere_it_is_listed_sent_or_watched_by_either():
    wanted = [_movie(name) for name in ("Lantern", "Sandfall", "Hollow Night",
                                        "Copper Lamp", "Tin Whistle")]
    plan = sync.plan(
        _end([_movie("Tin Whistle", watched=True, library="Kids")], SERVER,
             wanted=wanted),
        _end([_logged("Hollow Night")], DIARY, wanted=[_logged("Sandfall")],
             wanted_sent=[_logged("Copper Lamp")]), ALL, sections=("Films",))
    assert [state.film.title for state in plan.wanted] == ["Lantern"]


# --- a whole run ----------------------------------------------------------------

class _Plex:
    url = "http://plex"

    def __init__(self):
        self.account = plexserver.OWNER
        self.movies = {"1": Movie("1", Film("12 Lanterns", "1995"), False, "Films"),
                       "2": Movie("2", Film("Hollow Night", "2018",
                                            dates=("2023-01-01",)), True, "Films")}
        self.wanted, self.fails, self.whole = [], set(), None

    def library(self, kept, whole=False):
        self.kept, self.whole = kept, whole
        movies = list(self.movies.values())
        return Library(movies, mediaserver.cache("plex", self.url, [], 0, 0, movies,
                                                 self.wanted), whole or not kept,
                       self.wanted)

    def tell(self, movie, told):
        if movie.key in self.fails:
            raise MediaServerError("gone")
        one = self.movies[movie.key]
        self.movies[movie.key] = one._replace(
            played=one.played or told.played, times=one.times + told.played,
            position=0 if told.played else told.position or one.position,
            film=one.film._replace(rating=told.rating or one.film.rating))
        return ""

    def catalogue_key(self, film, kind="movie", show_ids=()):
        return "c-" + film.title

    def add_to_watchlist(self, key):
        self.wanted.append(Wanted(key, Film(key[2:], "2021")))


class _Jellyfin(jellyfinserver.Server):
    """The real client, asked over a table in place of the network."""

    USERS = {"ann": "a" * 32, "ben": "b" * 32}

    def __init__(self, seen, user):
        super().__init__("http://jellyfin", "k", user or "ann")
        self.seen = seen

    def _ask(self, path, params=(), method="GET", body=None):
        said = dict(params)
        if path == "/Users":
            return [{"Name": name, "Id": key} for name, key in self.USERS.items()]
        if path == "/UserViews":
            return {"Items": [{"Name": "Films", "Id": "lib",
                               "CollectionType": "movies"}]}
        data = self.seen.setdefault(self.user_id(), {
            key: {"Played": False, "Rating": 0} for key in ("12 Lanterns", "Hollow Night")})
        if path == "/Items":
            return {"Items": [{
                "Id": key, "Name": key, "UserData": dict(found), "ProviderIds": {},
                "ProductionYear": 1995 if key == "12 Lanterns" else 2018}
                for key, found in data.items()
                if "isFavorite" not in said or found.get("IsFavorite")]}
        found = data[path.split("/")[2]]
        if path.startswith("/UserFavoriteItems/"):
            found["IsFavorite"] = True
            return found
        found.update(body)
        if found.get("Played") and not found.get("LastPlayedDate"):
            found["LastPlayedDate"] = "2026-02-02T12:00:00Z"
        return found


class _World:
    def __init__(self, tmp_path):
        self.dir = tmp_path
        self.plex = _Plex()
        self.jellyfin = {}
        self.out, self.state = tmp_path / "import.csv", tmp_path / "state"
        self.export = tmp_path / "export.zip"
        self.write_export(("Twelve Lanterns", "1995", "2020-07-08", "3"),
                          wanted=("Sandfall",))

    def write_export(self, *films, wanted=(), diary=()):
        with zipfile.ZipFile(self.export, "w") as handle:
            for name, head, rows in (
                    ("watched.csv", "Date,Name,Year,Letterboxd URI",
                     ["%s,%s,%s,https://boxd.it/%s" % (day, title, year, title)
                      for title, year, day, _stars in films]),
                    ("ratings.csv", "Date,Name,Year,Letterboxd URI,Rating",
                     ["%s,%s,%s,https://boxd.it/%s,%s" % (day, title, year, title, stars)
                      for title, year, day, stars in films if stars]),
                    ("diary.csv", "Date,Name,Year,Letterboxd URI,Watched Date",
                     ["%s,%s,%s,https://boxd.it/%s,%s" % (day, title, year, title, day)
                      for title, year, day in diary]),
                    ("watchlist.csv", "Date,Name,Year,Letterboxd URI",
                     ["2020-01-01,%s,2021,https://boxd.it/w%s" % (title, title)
                      for title in wanted])):
                handle.writestr(name, "\n".join([head, *rows]) + "\n")

    def run(self, source, target, *options):
        ends = [end.replace("EXPORT", "letterboxd=%s" % self.export)
                for end in (source, target)]
        return sync.main(["--from", ends[0], "--to", ends[1], "-o", str(self.out),
                          "-S", str(self.state), *options])

    def kept(self, name):
        return json.loads((self.state / (name + ".json")).read_text())


@pytest.fixture
def world(monkeypatch, tmp_path):
    made = _World(tmp_path)

    def plex(account):
        made.plex.account = account or plexserver.OWNER
        return made.plex
    monkeypatch.setattr(plexserver, "from_environment", plex)
    monkeypatch.setattr(jellyfinserver, "from_environment",
                        lambda account: _Jellyfin(made.jellyfin, account))
    monkeypatch.setattr(sync.tooldeps, "require_tools", lambda *a, **k: 0)
    monkeypatch.delenv("tmdbApiKey", raising=False)
    return made


def _rows(path):
    with path.open(encoding="utf-8") as handle:
        return [row[2:] for row in csv.reader(handle)][1:]


def test_a_run_both_ways_changes_both_and_a_second_changes_nothing(world, capsys):
    assert world.run("EXPORT", "plex", "-bw") == 0
    assert world.plex.movies["1"].played and world.plex.movies["1"].film.rating == 6
    assert [entry.key for entry in world.plex.wanted] == ["c-Sandfall"]
    assert _rows(world.out) == [["Hollow Night", "2018", "2023-01-01", "", ""]]
    assert 'https://letterboxd.com/import/' in capsys.readouterr().err

    world.out.unlink()
    before = dict(world.plex.movies)
    assert world.run("EXPORT", "plex", "-bw") == 0
    assert not world.out.exists() and world.plex.movies == before
    assert len(world.plex.wanted) == 1


def test_one_way_changes_only_the_target(world):
    assert world.run("EXPORT", "plex", "-w") == 0
    assert world.plex.movies["1"].played and not world.out.exists()
    world.plex = _Plex()
    assert world.run("plex", "letterboxd", "-w") == 0
    assert not world.plex.movies["1"].played
    assert _rows(world.out)[0][0] == "Hollow Night"


def test_without_w_nothing_changes_but_the_kept_copy_of_a_library(world, capsys):
    before = dict(world.plex.movies)
    assert world.run("EXPORT", "plex", "-b") == 0
    assert world.plex.movies == before and world.plex.wanted == []
    assert not world.out.exists()
    said = capsys.readouterr().err
    assert "12 Lanterns (1995): watched, rated 6/10" in said
    assert "Hollow Night (2018): watched 2023-01-01" in said and "Add -w" in said
    assert len(world.kept("plex")["read"]["movies"]) == 2
    assert world.kept("letterboxd")["read"] is None


def test_the_next_run_is_given_the_kept_library_and_F_reads_it_whole(world):
    world.run("EXPORT", "plex")
    assert world.plex.kept is None
    world.run("EXPORT", "plex")
    assert world.plex.kept == world.kept("plex")["read"] and not world.plex.whole
    world.run("EXPORT", "plex", "-F")
    assert world.plex.whole


def test_files_go_to_the_data_directory_unless_told_otherwise(world, monkeypatch):
    monkeypatch.setenv("CLI_SCRIPT_DIR", str(world.dir))
    monkeypatch.setattr("medialib.launch.settings.load", lambda: None)
    assert sync.cli(["-b", "-w", "-f", "letterboxd=%s" % world.export,
                     "-t", "plex"]) == 0
    assert (world.dir / "data" / "videoserver-sync" / "plex.json").is_file()
    assert len(list((world.dir / "logs").glob("letterboxd-import-*.csv"))) == 1


def test_nothing_known_of_the_diary_is_refused(world, capsys):
    for source, target in (("letterboxd=someaccount", "plex"), ("plex", "letterboxd")):
        assert world.run(source, target, "-w") == 1
        assert "data export" in capsys.readouterr().err
    assert not world.plex.movies["1"].played and not world.out.exists()


def test_what_the_diary_was_last_seen_to_have_will_do_as_the_target(world):
    assert world.run("EXPORT", "plex", "-w") == 0
    assert world.run("plex", "letterboxd", "-w") == 0
    assert [row[0] for row in _rows(world.out)] == ["Hollow Night"]


def test_a_file_waiting_to_be_uploaded_is_not_written_over(world):
    world.run("EXPORT", "plex", "-bw")
    world.plex.movies["3"] = Movie("3", Film("Copper Lamp", "1992"), True, "Films")
    assert world.run("plex", "letterboxd", "-w") == 0
    assert [row[0] for row in _rows(world.out)] == ["Hollow Night"]
    assert [row[0] for row in _rows(world.dir / "import-2.csv")] == ["Copper Lamp"]


def test_the_day_of_the_diary_reaches_jellyfin_and_the_day_of_logging_does_not(world):
    world.write_export(("Twelve Lanterns", "1995", "2020-07-08", ""),
                       ("Hollow Night", "2018", "2021-01-02", ""),
                       diary=(("Hollow Night", "2018", "2021-01-02"),))
    assert world.run("EXPORT", "jellyfin", "-w") == 0
    seen = world.jellyfin["a" * 32]
    assert seen["Hollow Night"]["LastPlayedDate"].startswith("2021-01-02")
    assert seen["12 Lanterns"]["Played"]
    assert not seen["12 Lanterns"]["LastPlayedDate"].startswith("2020")
    # The day Jellyfin gave the other one itself is nobody's.
    world.write_export(("Hollow Night", "2018", "2021-01-02", ""),
                       diary=(("Hollow Night", "2018", "2021-01-02"),))
    assert world.run("jellyfin", "EXPORT", "-w") == 0
    assert _rows(world.out) == [["12 Lanterns", "1995", "", "", ""]]


def test_two_users_of_one_server_are_synced_and_kept_apart(world):
    world.jellyfin["a" * 32] = {"Hollow Night": {
        "Played": True, "LastPlayedDate": "2022-03-04T12:00:00Z", "Rating": 9}}
    assert world.run("jellyfin", "jellyfin=ben", "-w") == 0
    assert world.jellyfin["b" * 32]["Hollow Night"]["Played"]
    assert world.jellyfin["b" * 32]["Hollow Night"]["Rating"] == 9
    assert sorted(path.name for path in world.state.iterdir()) == [
        "jellyfin-%s.json" % (letter * 32) for letter in "ab"]


def test_one_user_named_twice_is_refused(world, capsys):
    assert world.run("jellyfin", "jellyfin=ann", "-w") == 1
    assert "same account" in capsys.readouterr().err


def test_another_plex_account_gives_its_plays_and_takes_nothing(world, capsys):
    world.plex.movies["1"] = world.plex.movies["1"]._replace(played=True)
    world.write_export()
    assert world.run("plex=3", "EXPORT", "-w") == 0
    # What is marked and rated is the owner's.
    assert _rows(world.out) == [["Hollow Night", "2018", "2023-01-01", "", ""]]
    assert (world.state / "plex-3.json").is_file()
    for source, target, *more in (("EXPORT", "plex=3"), ("plex=3", "EXPORT", "-b")):
        assert world.run(source, target, *more) == 1
        assert "only be read" in capsys.readouterr().err


def test_a_change_that_fails_makes_the_run_fail_and_is_planned_again(world, capsys):
    world.plex.fails = {"1"}
    assert world.run("EXPORT", "plex", "-w") == 1
    assert "12 Lanterns" in capsys.readouterr().err
    world.plex.fails = set()
    assert world.run("EXPORT", "plex", "-w") == 0
    assert world.plex.movies["1"].played


def test_a_run_stopped_half_way_remembers_the_days_it_caused(world, monkeypatch):
    world.write_export(("Twelve Lanterns", "1995", "2020-07-08", ""),
                       ("Hollow Night", "2018", "2021-01-02", ""))
    tell, told = _Jellyfin.tell, []

    def stopped(server, movie, what):
        if told:
            raise KeyboardInterrupt
        told.append(movie.key)
        return tell(server, movie, what)
    monkeypatch.setattr(_Jellyfin, "tell", stopped)
    with pytest.raises(KeyboardInterrupt):
        world.run("EXPORT", "jellyfin", "-w")
    kept = world.kept("jellyfin-" + "a" * 32)["read"]["movies"]
    assert [entry["key"] for entry in kept if entry.get("marked")] == told


def test_a_state_that_cannot_be_read_stops_the_run(world, capsys):
    world.state.mkdir()
    (world.state / "plex.json").write_text("{")
    assert world.run("EXPORT", "plex", "-w") == 1
    assert "plex.json" in capsys.readouterr().err
    assert not world.plex.movies["1"].played


def test_a_library_nobody_has_is_refused(world, capsys):
    assert world.run("EXPORT", "plex", "-w", "-s", "Films,Flims") == 1
    assert '"Flims"' in capsys.readouterr().err
    assert not world.plex.movies["1"].played


@pytest.mark.parametrize("argv, message", [
    (["--from", "plex"], "plex, jellyfin, letterboxd"),
    (["--to", "plex"], "both needed"),
    (["-f", "kodi", "-t", "plex"], "kodi"),
    (["-f", "plex", "-t", "plex=2"], "itself"),
    (["-f", "letterboxd", "-t", "plex"], "data export"),
    (["-f", "plex", "-t", "jellyfin", "-O", "plays"], "watchlist"),
])
def test_a_command_line_that_cannot_be_run_is_refused(world, capsys, argv, message):
    assert sync.main(argv) == 1
    assert message in capsys.readouterr().err


# --- episodes, files and what was begun ------------------------------------------

WHISTLE = Film("Tin Whistle", "2011", tmdb="7")


def _plex_episode(number, **said):
    return Movie("e%d" % number, WHISTLE, said.pop("played", False), "Series",
                 "episode", (1, number, number), "50", (("tmdb", "7"),), **said)


@pytest.fixture
def shows(world, monkeypatch, tmp_path):
    """A show on both servers, whose files are on this computer as well, and a
    film."""
    folder = tmp_path / "tv" / "Tin Whistle" / "Season 01"
    folder.mkdir(parents=True)
    for number in (1, 2, 3):
        (folder / ("e%d.mkv" % number)).write_text("")
    world.folder = folder
    for number, said in ((1, {"played": True, "times": 2}), (2, {"position": 3723000}),
                         (3, {"played": True})):
        world.plex.movies["e%d" % number] = _plex_episode(
            number, files=("/data/Tin Whistle/Season 01/e%d.mkv" % number,), **said)
    items = [{"Type": "Series", "Id": "s1", "Name": "Tin Whistle",
              "ProductionYear": 2011, "ProviderIds": {"Tmdb": "7"}, "UserData": {}}]
    items += [{"Type": "Episode", "Id": "j%d" % number, "SeriesId": "s1",
               "ParentIndexNumber": 1, "IndexNumber": number, "UserData": {},
               "MediaSources": [{"Path": "/media/Tin Whistle/Season 01/e%d.mkv"
                                 % number}]} for number in (1, 2, 3)]
    world.told = {}
    ask = _Jellyfin._ask

    def asked(server, path, params=(), method="GET", body=None):
        if path == "/UserViews":
            return {"Items": [
                {"Name": "Films", "Id": "lib", "CollectionType": "movies"},
                {"Name": "Series", "Id": "tv", "CollectionType": "tvshows"}]}
        kinds = dict(params).get("IncludeItemTypes", "")
        if path == "/Items" and kinds in ("Series", "Episode"):
            return {"Items": [item for item in items if item["Type"] == kinds]}
        if path.startswith("/UserItems/j"):
            world.told[path.split("/")[2]] = body
            return body
        return ask(server, path, params, method, body)
    monkeypatch.setattr(_Jellyfin, "_ask", asked)
    return world


def test_the_episodes_of_a_show_are_carried_and_said_in_a_line(shows, capsys):
    assert shows.run("plex", "jellyfin", "-w") == 0
    assert {key: (body.get("Played"), body.get("PlayCount"),
                  body.get("PlaybackPositionTicks"))
            for key, body in shows.told.items()} == {
        "j1": (True, 2, None), "j2": (None, None, 37230000000), "j3": (True, 1, None)}
    said = capsys.readouterr().err
    assert "1 film(s), 3 episode(s) to bring up to date" in said
    assert "Tin Whistle (2011): 3 episode(s): 2 watched, 1 begun" in said
    assert "S01E01" not in said


def test_each_episode_is_said_with_v(shows, capsys):
    assert shows.run("plex", "jellyfin", "-v") == 0
    said = capsys.readouterr().err
    assert "Tin Whistle (2011) S01E01: watched, played 2 times" in said
    assert "Tin Whistle (2011) S01E02: begun, 1:02:03 in" in said


@pytest.mark.parametrize("parts, told", [
    ("progress", {"j2"}), ("watched", {"j1", "j3"}), ("ratings,watchlist", set())])
def test_what_was_begun_is_a_part_of_its_own(shows, parts, told):
    assert shows.run("plex", "jellyfin", "-w", "-O", parts) == 0
    assert set(shows.told) == told


def test_a_path_limits_a_run_to_what_is_in_it(shows):
    one = str(shows.folder / "e3.mkv")
    assert shows.run("plex", "jellyfin", "-w", one) == 0
    assert set(shows.told) == {"j3"}
    assert not shows.jellyfin["a" * 32]["Hollow Night"]["Played"]
    shows.told.clear()
    assert shows.run("plex", "jellyfin", "-w", str(shows.folder.parent)) == 0
    assert set(shows.told) == {"j1", "j2", "j3"}


def test_the_watchlist_is_not_limited_by_a_path_and_that_is_said(shows, capsys):
    shows.plex.wanted = [Wanted("c", Film("12 Lanterns", "1995"))]
    assert shows.run("plex", "jellyfin", str(shows.folder)) == 0
    said = capsys.readouterr().err
    assert "1 film(s) for the watchlist" in said and "belongs to the account" in said


def test_only_what_the_library_holds_becomes_a_favourite(shows, capsys):
    shows.plex.wanted = [Wanted("c", Film("12 Lanterns", "1995")),
                         Wanted("d", Film("Sandfall", "2021"))]
    assert shows.run("plex", "jellyfin", "-w", "-O", "watchlist") == 0
    data = shows.jellyfin["a" * 32]
    assert [key for key in data if data[key].get("IsFavorite")] == ["12 Lanterns"]
    assert "not in the library of Jellyfin" in capsys.readouterr().err


def _uploads(world):
    return "".join(path.read_text(encoding="utf-8")
                   for path in world.dir.glob("import*.csv"))


def test_what_letterboxd_does_not_take_is_counted(shows, capsys):
    shows.plex.wanted = [Wanted("s", WHISTLE, "show")]
    assert shows.run("plex", "EXPORT", "-w") == 0
    said = capsys.readouterr().err
    assert "3 episode(s) left out: Letterboxd takes none" in said
    assert "1 show(s) on the watchlist left out: Letterboxd takes none" in said
    assert "Whistle" not in _uploads(shows)


def test_a_path_that_cannot_limit_a_run_is_refused(shows, capsys, tmp_path):
    (tmp_path / "elsewhere").mkdir()
    for source, target, path, message in (
            ("plex", "EXPORT", shows.folder, "Letterboxd keeps no files"),
            ("plex", "jellyfin", tmp_path / "none", "does not exist"),
            ("plex", "jellyfin", tmp_path / "elsewhere", "has a file in")):
        assert shows.run(source, target, "-w", str(path)) == 1
        assert message in capsys.readouterr().err
    assert shows.told == {}


def test_a_copy_outside_the_path_is_left_out_where_one_is_inside():
    names = {("Lantern", "a.mkv")}
    inside = _movie("Lantern")._replace(files=("/x/Lantern/a.mkv",))
    outside = _movie("Lantern", library="Kids")._replace(files=("/y/Lantern/b.mkv",))
    source = _movie("Lantern", watched=True)
    for copies, count in (((inside, outside), 1), ((outside,), 0)):
        made = sync.plan(_end([source], SERVER), _end(copies, SERVER), ALL, names=names)
        assert len(made.changes) == count


# --- renaming ---------------------------------------------------------------------

MOSS = Film("Moss", "1999", imdb="tt0000001")
MOSS_NAME = "Moss (1999) {imdb-tt0000001}"
AS_PLEX = (MOSS_NAME, MOSS_NAME + " {edition-DC}")
AS_JELLYFIN = (MOSS_NAME, MOSS_NAME + " - DC")


@pytest.fixture
def cuts(world, monkeypatch, tmp_path):
    """A film in two cuts, on this computer and on both servers: Plex has both
    watched, the second twice. Each server lists what it saw at its last scan."""
    folder = tmp_path / "films" / MOSS_NAME
    folder.mkdir(parents=True)
    for name in AS_PLEX:
        (folder / (name + ".mkv")).write_text(name)
    world.folder = folder
    world.version, world.scanned = "12.4.0", []
    world.played = {}

    def listed(root):
        return [("%s/%s/%s" % (root, MOSS_NAME, path.name), path.stem)
                for path in sorted(folder.glob("*.mkv"))]

    def scan_plex():
        """What was renamed is a new film to Plex, which nobody has watched."""
        old = {movie.files: movie for movie in world.plex.movies.values()}
        world.plex.movies = {
            path: old.get((path,)) or Movie(path, MOSS, False, "Films",
                                            edition=stem[len(MOSS_NAME):], files=(path,))
            for path, stem in listed("/data")}

    def scan_jellyfin():
        world.items = [{"Id": "j%d" % number, "Type": "Movie", "Name": "Moss",
                        "ProductionYear": 1999, "ProviderIds": {"Imdb": "tt0000001"},
                        "UserData": {}, "MediaSources": [{"Path": path}]}
                       for number, (path, _stem) in enumerate(listed("/media"))]
    scan_plex()
    scan_jellyfin()
    world.scan_plex, world.scan_jellyfin = scan_plex, scan_jellyfin
    world.plex.movies = {
        key: movie._replace(played=True, times=1 + bool(movie.edition))
        for key, movie in world.plex.movies.items()}
    world.plex.rescan = lambda path: world.scanned.append(("plex", path))
    ask = _Jellyfin._ask

    def asked(server, path, params=(), method="GET", body=None):
        if path == "/System/Info/Public":
            return {"Version": world.version}
        if path == "/Library/Media/Updated":
            world.scanned.append(("jellyfin", body["Updates"][0]["Path"]))
            return None
        if path == "/Items":
            return {"Items": [] if "isFavorite" in dict(params) else world.items}
        if path.startswith("/UserItems/"):
            name = path.split("/")[2]
            (item,) = [item for item in world.items if item["Id"] == name]
            item["UserData"] = {**item["UserData"], **body}
            world.played[item["MediaSources"][0]["Path"].rsplit("/", 1)[1]] = body
            return item["UserData"]
        return ask(server, path, params, method, body)
    monkeypatch.setattr(_Jellyfin, "_ask", asked)
    monkeypatch.setattr(sync.commands, "logs_file",
                        lambda _script_dir, name: str(tmp_path / name))
    return world


def _names(world):
    return tuple(sorted((path.stem for path in world.folder.glob("*.mkv")), key=len))


def _renames_said(world):
    return [line for path in world.dir.glob("videoserver-sync-renames-*.tsv")
            for line in path.read_text().splitlines()]


def test_a_dry_run_says_the_new_names_and_changes_nothing(cuts, capsys):
    assert cuts.run("plex", "jellyfin", "-r", str(cuts.folder)) == 0
    said = capsys.readouterr().err
    assert '-> "%s.mkv"' % AS_JELLYFIN[1] in said and "Add -w" in said
    assert _names(cuts) == AS_PLEX and not cuts.scanned and not cuts.played
    assert not _renames_said(cuts) and not cuts.kept("plex")["moved"]


def test_what_plex_forgets_of_a_renamed_film_reaches_jellyfin(cuts, capsys):
    path = str(cuts.dir / "films")
    assert cuts.run("plex", "jellyfin", "-wr", path) == 0
    assert _names(cuts) == AS_JELLYFIN and len(_renames_said(cuts)) == 1
    assert cuts.scanned == [("plex", "/data/" + MOSS_NAME),
                            ("jellyfin", "/media/" + MOSS_NAME)]
    # The one that kept its name is told at once, the other once it is scanned.
    assert set(cuts.played) == {AS_PLEX[0] + ".mkv"}
    said = capsys.readouterr().err
    assert "1 renamed item(s) wait" in said and "Set mediaServer to jellyfin" in said

    cuts.scan_plex()
    assert not cuts.plex.movies["/data/%s/%s.mkv" % (MOSS_NAME, AS_JELLYFIN[1])].played
    assert cuts.run("plex", "jellyfin", "-w") == 0
    assert "1 renamed item(s) wait" in capsys.readouterr().err

    cuts.scan_jellyfin()
    assert cuts.run("plex", "jellyfin", "-wr", path) == 0
    assert cuts.played[AS_JELLYFIN[1] + ".mkv"]["Played"]
    assert cuts.played[AS_JELLYFIN[1] + ".mkv"]["PlayCount"] == 2
    said = capsys.readouterr().err
    assert "Nothing to rename" in said and "wait" not in said
    assert len(_renames_said(cuts)) == 1 and cuts.kept("plex")["moved"] == []

    # What Plex says of it counts again from now on.
    cuts.played.clear()
    assert cuts.run("plex", "jellyfin", "-w") == 0
    assert cuts.played == {}


def test_what_the_target_forgets_of_a_renamed_film_is_told_to_it_again(cuts):
    cuts.run("plex", "jellyfin", "-wr", str(cuts.folder))
    cuts.scan_jellyfin()
    cuts.run("plex", "jellyfin", "-w")
    # And back, to a Plex that has to see it as another cut.
    assert cuts.run("jellyfin", "plex", "-wrE", str(cuts.folder)) == 0
    assert _names(cuts) == AS_PLEX
    cuts.scan_plex()
    cuts.items = []
    assert cuts.run("jellyfin", "plex", "-w") == 0
    assert cuts.plex.movies["/data/%s/%s.mkv" % (MOSS_NAME, AS_PLEX[1])].played


def test_names_for_both_servers(cuts, capsys, monkeypatch):
    assert cuts.run("plex", "jellyfin", "-wrk", str(cuts.dir / "films")) == 0
    assert _names(cuts) == (MOSS_NAME, MOSS_NAME + " - {edition-DC}")
    said = capsys.readouterr().err
    assert "Set mediaServerNaming to both" in said and "Set mediaServer to" not in said
    monkeypatch.setenv("mediaServerNaming", "both")
    assert cuts.run("plex", "jellyfin", "-wrk", str(cuts.dir / "films")) == 0
    said = capsys.readouterr().err
    assert "Nothing to rename" in said and "Set media" not in said


def test_a_part_not_carried_yet_keeps_what_is_known(cuts):
    cuts.run("plex", "jellyfin", "-wr", str(cuts.folder))
    cuts.scan_plex()
    cuts.scan_jellyfin()
    assert cuts.run("plex", "jellyfin", "-w", "-O", "ratings") == 0
    assert len(cuts.kept("plex")["moved"]) == 1
    assert cuts.run("plex", "jellyfin", "-w") == 0
    assert cuts.played[AS_JELLYFIN[1] + ".mkv"]["Played"]
    assert cuts.kept("plex")["moved"] == []


@pytest.mark.parametrize("broken", ["plex", "jellyfin"])
def test_a_server_that_cannot_be_read_leaves_every_name(cuts, monkeypatch, capsys,
                                                        broken):
    def library(*_args):
        raise MediaServerError("no answer")
    monkeypatch.setattr({"plex": _Plex, "jellyfin": _Jellyfin}[broken], "library",
                        library)
    assert cuts.run("plex", "jellyfin", "-wr", str(cuts.folder)) == 1
    assert _names(cuts) == AS_PLEX and "no answer" in capsys.readouterr().err


def test_what_is_known_is_kept_before_anything_is_renamed(cuts, monkeypatch):
    def stopped(*_args):
        raise KeyboardInterrupt
    monkeypatch.setattr(sync.serverrename, "carry_out", stopped)
    with pytest.raises(KeyboardInterrupt):
        cuts.run("plex", "jellyfin", "-wr", str(cuts.folder))
    (kept,) = cuts.kept("plex")["moved"]
    assert kept["watched"] and kept["files"] == [
        "/data/%s/%s.mkv" % (MOSS_NAME, AS_JELLYFIN[1])]


def test_a_rename_that_is_refused_fails_the_run_and_the_rest_goes_on(cuts, monkeypatch,
                                                                     capsys):
    monkeypatch.setattr(sync.serverrename.safety, "safe_rename",
                        lambda *_args: False)
    assert cuts.run("plex", "jellyfin", "-wr", str(cuts.folder)) == 1
    assert "could not be renamed" in capsys.readouterr().err
    assert len(cuts.played) == 2 and cuts.kept("plex")["moved"] == []


def test_a_jellyfin_that_does_not_read_the_names_is_refused(cuts, capsys):
    cuts.version = "10.11.0"
    assert cuts.run("plex", "jellyfin", "-wr", str(cuts.folder)) == 1
    assert "10.11.0" in capsys.readouterr().err and _names(cuts) == AS_PLEX
    # Without renaming, any version will do.
    assert cuts.run("plex", "jellyfin", "-w", str(cuts.folder)) == 0


@pytest.mark.parametrize("source, target, options, message", [
    ("plex", "jellyfin", ["-r"], "needs the <path>"),
    ("plex", "EXPORT", ["-r"], "Letterboxd keeps none"),
    ("plex", "jellyfin", ["-E"], "-E needs -r"),
    ("plex", "jellyfin", ["-k"], "-k needs -r"),
    ("plex", "jellyfin", ["-rE", "PATH"], "Jellyfin does not have")])
def test_a_renaming_that_cannot_be_done_is_refused(cuts, capsys, source, target,
                                                   options, message):
    options = [str(cuts.folder) if option == "PATH" else option for option in options]
    assert cuts.run(source, target, "-w", *options) == 1
    assert message in capsys.readouterr().err and _names(cuts) == AS_PLEX


# --- a provider nobody knows ----------------------------------------------------

class _Shelf:
    """A made-up site that lists films and episodes, takes a film's last day, and
    keeps no ratings."""

    can = Can(plays="last", creates=True, ratings=False)
    read_only = ""
    films: dict = {}

    def account(self):
        return ""

    def read(self, kept, whole=False):
        items = [State(title, Film(title, year), True, (day,) if day else ())
                 for (title, year), day in self.films.items()]
        episode = State("e", Film("Tin Whistle", "2011"), True, kind="episode",
                        at=(1, 2, 2))
        return Side([*items, episode], [], {"runs": (kept or {}).get("runs", 0) + 1},
                    True)

    def write(self, changes, wanted):
        for change in changes:
            film = change.source.film
            self.films[(film.title, film.year)] = change.last
        return Outcome(len(changes))


@pytest.fixture
def shelf(monkeypatch):
    module = types.ModuleType("shelf_provider")
    module.open_provider = lambda which="", out="": _Shelf()
    monkeypatch.setitem(sys.modules, "shelf_provider", module)
    monkeypatch.setitem(syncproviders.PROVIDERS, "shelf",
                        Provider("shelf", "Shelf", "shelf_provider", "nothing"))
    monkeypatch.setattr(_Shelf, "films", {("Hollow Night", "2018"): "2024-05-05"})
    return _Shelf


@pytest.mark.parametrize("other", ["plex", "jellyfin", "EXPORT"])
def test_a_new_provider_syncs_with_every_other(world, shelf, capsys, other):
    world.plex.movies = {key: movie._replace(played=key == "1", film=movie.film._replace(
        dates=())) for key, movie in world.plex.movies.items()}
    assert world.run("shelf", other, "-bw") == 0
    said = capsys.readouterr().err
    assert ("1 episode(s) left out" if other == "EXPORT"
            else "1 episode(s) watched on Shelf are not on") in said
    if other == "plex":
        assert world.plex.movies["2"].played
        assert shelf.films[("12 Lanterns", "1995")] == ""
    elif other == "jellyfin":
        assert world.jellyfin["a" * 32]["Hollow Night"]["LastPlayedDate"].startswith(
            "2024-05-05")
    else:
        assert _rows(world.out) == [["Hollow Night", "2018", "2024-05-05", "", ""]]
        assert ("Twelve Lanterns", "1995") in shelf.films
        world.out.unlink()
    before = dict(shelf.films), dict(world.plex.movies), json.dumps(world.jellyfin)
    assert world.run("shelf", other, "-bw") == 0
    assert "0 film(s) to bring" in capsys.readouterr().err
    assert (dict(shelf.films), dict(world.plex.movies),
            json.dumps(world.jellyfin)) == before
    assert not world.out.exists() and world.kept("shelf")["read"] == {"runs": 2}


def test_a_provider_that_cannot_be_read_ends_the_run(world, shelf, monkeypatch, capsys):
    def read(_self, _kept, _whole=False):
        raise ProviderError("the shelf fell")
    monkeypatch.setattr(shelf, "read", read)
    assert world.run("shelf", "plex", "-w") == 1
    assert "the shelf fell" in capsys.readouterr().err
