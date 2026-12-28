"""ingest-series' counted episodes: bare numbers made episode tokens, season
folders known by what they hold, and the shows kept inside another folder.
Every show here is invented."""

import os

import pytest

from medialib.cli import ingest_movies_layout, ingest_series_run
from medialib.cli import ingest_series as rules
from medialib.cli import ingest_series_counted as counted
from medialib.lib import seriesidentify
from medialib.lib.safety import SkipLog

pytestmark = pytest.mark.fs


def _touch(root, *paths):
    for path in paths:
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"x")


def _files(root):
    return sorted(os.path.relpath(os.path.join(parent, name), root)
                  for parent, _dirs, names in os.walk(root) for name in names)


def _named(tmp_path, *paths):
    _touch(tmp_path, *paths)
    counted.name_counted(str(tmp_path), SkipLog())
    return _files(tmp_path)


class TestCountedEpisodes:
    def test_a_season_of_bare_numbers_with_its_sidecars(self, tmp_path):
        assert _named(tmp_path, "Moss Harbour/2/01 - Fog.mkv",
                      "Moss Harbour/2/01 - Fog.en.srt",
                      "Moss Harbour/2/02 - Tide.mkv",
                      "Moss Harbour/2/03 - Calm.mkv") == [
            "Moss Harbour/Season 02/s02e01 - Fog.en.srt",
            "Moss Harbour/Season 02/s02e01 - Fog.mkv",
            "Moss Harbour/Season 02/s02e02 - Tide.mkv",
            "Moss Harbour/Season 02/s02e03 - Calm.mkv"]

    def test_a_count_loose_in_the_show_is_its_first_season(self, tmp_path):
        assert _named(tmp_path, *("Moss Harbour/[Grp] Moss Harbour - %02d [x].mkv"
                                  % n for n in (1, 2, 3))) == [
            "Moss Harbour/[Grp] Moss Harbour - s01e%02d [x].mkv" % n
            for n in (1, 2, 3)]

    def test_numbers_written_with_their_season(self, tmp_path):
        assert _named(tmp_path, *("Moss Harbour/3 Winter/%d Fog.mkv" % n
                                  for n in (301, 302, 303))) == [
            "Moss Harbour/Season 03/s03e%02d Fog.mkv" % n for n in (1, 2, 3)]

    def test_a_show_counted_straight_through_its_seasons(self, tmp_path):
        assert _named(tmp_path, *(
            "Moss Harbour/%d/%02d.mkv" % (1 + (n > 3), n)
            for n in range(1, 7))) == [
            "Moss Harbour/Season %02d/s%02de%02d.mkv" % (s, s, n)
            for s in (1, 2) for n in (1, 2, 3)]

    @pytest.mark.parametrize("names", [
        ("22 a.mkv", "23 b.mkv", "24 c.mkv"),
        ("1. a.mkv", "1. b.mkv", "2. a.mkv", "2. b.mkv"),
        ("01 a.mkv", "02 b.mkv"),
        ("4h50 a.mkv", "1987 b.mkv", "c.mkv", "d.mkv"),
        ("Series 1.mkv", "Series 2.mkv", "Series 3.mkv"),
    ])
    def test_what_is_no_clear_count_stays(self, tmp_path, names):
        files = sorted("Moss Harbour/" + name for name in names)
        assert _named(tmp_path, *files) == files

    def test_specials_are_not_counted(self, tmp_path):
        files = ["Moss Harbour/Specials/%02d.mkv" % n for n in (1, 2, 3)]
        assert [os.path.basename(path) for path in _named(tmp_path, *files)] \
            == ["01.mkv", "02.mkv", "03.mkv"]

    def test_a_folder_all_of_one_season_is_that_season(self, tmp_path):
        assert _named(tmp_path, "Moss Harbour/K/Moss Harbour XL S11E01.mkv",
                      "Moss Harbour/K/Moss Harbour XL S11E02.mkv") == [
            "Moss Harbour/Season 11/Moss Harbour XL S11E01.mkv",
            "Moss Harbour/Season 11/Moss Harbour XL S11E02.mkv"]


class TestShowsInsideAFolder:
    def _shows(self, root):
        return [os.path.relpath(path, root) for path in rules.shows_in(str(root))]

    def test_a_collection_s_shows_are_each_a_show(self, tmp_path):
        _touch(tmp_path, "Presenter/Moss Harbour/Season 1/S01E01.mkv",
               "Presenter/Glass Hill (2010)/Glass Hill S01E01.mkv")
        assert self._shows(tmp_path) == ["Presenter/Glass Hill (2010)",
                                         "Presenter/Moss Harbour"]
        assert rules.not_shows_in(str(tmp_path)) == []

    def test_a_spin_off_comes_before_the_show_it_is_kept_in(self, tmp_path):
        _touch(tmp_path, "Moss Harbour/Season 01/Moss Harbour S01E01.mkv",
               "Moss Harbour/Glass Hill/Glass Hill S01E01.mkv",
               "Moss Harbour/Recut/Moss Harbour S01E01.mkv")
        assert self._shows(tmp_path) == ["Moss Harbour/Glass Hill",
                                         "Moss Harbour"]


class TestNaming:
    SHOW = seriesidentify.Show("tmdb", "7", "Moss Harbour", "2005",
                               titles=("Moss Harbour",), tmdb="7",
                               seasons={1: 2}, episodes={1: [
                                   seriesidentify.Episode(1, "The Tide", 40, ""),
                                   seriesidentify.Episode(2, "Fog", 40, "")]})

    def test_a_season_counted_otherwise_gets_no_wrong_titles(self, tmp_path):
        _touch(tmp_path, "Moss Harbour/Season 01/S01E01 The Tide.mkv",
               "Moss Harbour/Season 01/S01E02 The Tide, part 2.mkv",
               "Moss Harbour/Season 01/S01E03 Fog.mkv")
        renames = rules.plan_renames(str(tmp_path / "Moss Harbour"), self.SHOW)
        assert [os.path.basename(rename.target) for rename in renames] == [
            "Moss Harbour (2005) - s01e01 - The Tide.mkv",
            "Moss Harbour (2005) {tmdb-7}"]

    def test_the_files_title_is_asked_where_the_folder_s_finds_nothing(
            self, tmp_path, monkeypatch):
        monkeypatch.setenv("tmdbApiKey", "k")
        _touch(tmp_path, "MH/Season 01/Moss Harbour (2005) S01E01.mkv")
        asked = []

        def identify(title, year, _on_disk):
            asked.append((title, year))
            return seriesidentify.Result(
                self.SHOW if title == "Moss Harbour" else None, ())

        monkeypatch.setattr(seriesidentify, "identify", identify)
        assert ingest_series_run._show_for(str(tmp_path / "MH")) == self.SHOW
        assert asked == [("MH", ""), ("Moss Harbour", "2005")]

    def test_a_show_a_model_named_is_kept_in_the_id_list(self, tmp_path):
        path = str(tmp_path / "ids.tsv")
        rules.write_id_list(path, ["Glass Hill"], modelled={
            "MH": (("tmdb", "7"), 'read as "Moss Harbour"')})
        blank = []
        assert rules.read_id_list(path, blank) == {"MH": ("tmdb", "7")}
        assert blank == ["Glass Hill"]


def test_a_short_extra_is_no_sample(tmp_path):
    _touch(tmp_path, "Moss Harbour/Season 01/clip.mkv",
           "Moss Harbour/Season 01/Moss Harbour S01E01-deleted2.mkv",
           "Moss Harbour/Clips/Trail.mkv",
           "Moss Harbour/Extras/Deleted/Scene 3.mkv")
    ingest_movies_layout.cleanup(str(tmp_path))
    assert _files(tmp_path) == [
        "Moss Harbour/Clips/Trail.mkv",
        "Moss Harbour/Extras/Deleted/Scene 3.mkv",
        "Moss Harbour/Season 01/Moss Harbour S01E01-deleted2.mkv"]
