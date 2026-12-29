"""ingest-series' layout: loose episodes and season packs into their shows,
seasons into Season NN, extras where the servers read them, subtitles beside
their episode - and the film a show folder must not be mistaken for. Every
show here is invented."""

import os

import pytest

from medialib.cli import ingest_series as rules
from medialib.lib.safety import SkipLog

pytestmark = pytest.mark.fs


def _touch(root, *paths):
    for path in paths:
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"x")


def _files(root):
    return sorted(os.path.relpath(os.path.join(parent, name), root)
                  .replace(os.sep, "/")
                  for parent, _dirs, names in os.walk(root) for name in names)


class TestReadingARelease:
    @pytest.mark.parametrize("name,title,year", [
        ("Moss.Harbour.S01E02.1080p.WEB.mkv", "Moss Harbour", ""),
        ("Moss Harbour (2005) - S01E02 - The Tide.mkv", "Moss Harbour", "2005"),
        ("Moss Harbour Season 24 Episode 6.mkv", "Moss Harbour", ""),
        ("Moss.Harbour.2005.S02.1080p.BluRay-GRP", "Moss Harbour", "2005"),
        ("Moss.Harbour.2099.S01.2160p.WEB-DL", "Moss Harbour 2099", ""),
        ("Moss Harbour (2099) - S01E02.mkv", "Moss Harbour 2099", ""),
    ])
    def test_the_show_is_what_stands_before_the_token(self, name, title, year):
        assert rules.show_title_of(name) == (title, year)


class TestShowsAndSeasons:
    def test_a_loose_episode_gets_a_folder_for_its_show(self, tmp_path):
        _touch(tmp_path, "Moss.Harbour.S01E02.mkv")
        rules.loose_episodes_into_shows(str(tmp_path), SkipLog())
        assert _files(tmp_path) == ["Moss Harbour/Moss.Harbour.S01E02.mkv"]

    def test_an_episode_written_out_in_words_is_laid_out_too(self, tmp_path):
        _touch(tmp_path, "Moss Harbour Season 24 Episode 6.mkv",
               "Moss Harbour Season 24 Episode 6.en.srt")
        rules.loose_episodes_into_shows(str(tmp_path), SkipLog())
        rules.episodes_into_seasons(str(tmp_path / "Moss Harbour"), SkipLog())
        assert _files(tmp_path) == [
            "Moss Harbour/Season 24/Moss Harbour Season 24 Episode 6.en.srt",
            "Moss Harbour/Season 24/Moss Harbour Season 24 Episode 6.mkv"]

    def test_a_loose_episode_that_names_no_show_stays(self, tmp_path):
        _touch(tmp_path, "Season 1 Episode 2.mkv")
        assert rules.loose_episodes_into_shows(str(tmp_path), SkipLog()) == 0
        assert _files(tmp_path) == ["Season 1 Episode 2.mkv"]

    def test_one_show_spelled_several_ways_is_one_folder(self, tmp_path):
        _touch(tmp_path, "moss.harbour.S01E01.mkv",
               "Moss Harbour (2005) - S01E02.mkv", "Other Pier S01E01.mkv")
        rules.loose_episodes_into_shows(str(tmp_path), SkipLog())
        assert _files(tmp_path) == [
            "Moss Harbour (2005)/Moss Harbour (2005) - S01E02.mkv",
            "Moss Harbour (2005)/moss.harbour.S01E01.mkv",
            "Other Pier/Other Pier S01E01.mkv"]

    def test_an_undated_name_of_two_dated_shows_joins_neither(self, tmp_path):
        _touch(tmp_path, "Moss Harbour (1978) S01E01.mkv",
               "Moss Harbour (2005) S01E01.mkv", "Moss Harbour S01E02.mkv")
        rules.loose_episodes_into_shows(str(tmp_path), SkipLog())
        assert "Moss Harbour/Moss Harbour S01E02.mkv" in _files(tmp_path)

    def test_an_episode_naming_no_show_joins_the_only_one(self, tmp_path):
        _touch(tmp_path, "Moss Harbour S01E01.mkv", "S01E02.mkv",
               "S01E02.en.srt")
        rules.loose_episodes_into_shows(str(tmp_path), SkipLog())
        assert _files(tmp_path) == [
            "Moss Harbour/Moss Harbour S01E01.mkv",
            "Moss Harbour/S01E02.en.srt", "Moss Harbour/S01E02.mkv"]

    def test_and_joins_none_of_two(self, tmp_path):
        _touch(tmp_path, "Moss Harbour S01E01.mkv", "Other Pier S01E01.mkv",
               "S01E02.mkv")
        rules.loose_episodes_into_shows(str(tmp_path), SkipLog())
        assert "S01E02.mkv" in _files(tmp_path)

    def test_a_loose_episodes_sidecars_go_with_it(self, tmp_path):
        _touch(tmp_path, "Moss Harbour - S01E02 - The Tide.mkv",
               "Moss Harbour - S01E02 - The Tide.en.ass",
               "Moss Harbour - S01E02 - The Tide.en.srt",
               "Moss Harbour - S01E02 - The Tide.1 Commentary.en.srt",
               "Moss Harbour - S01E02 - The Tide Extended.en.srt")
        rules.loose_episodes_into_shows(str(tmp_path), SkipLog())
        assert _files(tmp_path) == [
            "Moss Harbour - S01E02 - The Tide Extended.en.srt",
            "Moss Harbour/Moss Harbour - S01E02 - The Tide.1 Commentary.en.srt",
            "Moss Harbour/Moss Harbour - S01E02 - The Tide.en.ass",
            "Moss Harbour/Moss Harbour - S01E02 - The Tide.en.srt",
            "Moss Harbour/Moss Harbour - S01E02 - The Tide.mkv"]

    def test_a_season_pack_becomes_its_shows_season(self, tmp_path):
        _touch(tmp_path, "Moss.Harbour.S02.1080p/Moss.Harbour.S02E01.mkv",
               "Moss Harbour/Season 01/Moss.Harbour.S01E01.mkv")
        rules.season_packs_into_shows(str(tmp_path), SkipLog())
        assert _files(tmp_path) == [
            "Moss Harbour/Season 01/Moss.Harbour.S01E01.mkv",
            "Moss Harbour/Season 02/Moss.Harbour.S02E01.mkv"]

    def test_a_number_no_show_can_be_dated_stays_in_its_name(self, tmp_path):
        _touch(tmp_path, "Moss.Harbour.2099.S01.2160p/Moss.Harbour.2099.S01E01.mkv")
        rules.season_packs_into_shows(str(tmp_path), SkipLog())
        assert _files(tmp_path) == [
            "Moss Harbour 2099/Season 01/Moss.Harbour.2099.S01E01.mkv"]

    def test_season_folders_are_named_and_merged(self, tmp_path):
        show = tmp_path / "Moss Harbour"
        _touch(show, "S1/a S01E01.mkv", "Season 1/b S01E02.mkv",
               "Staffel 2/c S02E01.mkv", "Specials/d S00E01.mkv")
        rules.season_folders_named(str(show), SkipLog())
        assert _files(show) == ["Season 00/d S00E01.mkv",
                                "Season 01/a S01E01.mkv",
                                "Season 01/b S01E02.mkv",
                                "Season 02/c S02E01.mkv"]

    def test_bare_number_season_folders_are_named(self, tmp_path):
        _touch(tmp_path, "Moss Harbour/1/Moss.Harbour.1x01.mkv",
               "Moss Harbour/4/Moss.Harbour.4x01.mkv")
        assert [os.path.basename(path) for path in rules.shows_in(str(tmp_path))] \
            == ["Moss Harbour"]
        rules.season_folders_named(str(tmp_path / "Moss Harbour"), SkipLog())
        assert _files(tmp_path) == [
            "Moss Harbour/Season 01/Moss.Harbour.1x01.mkv",
            "Moss Harbour/Season 04/Moss.Harbour.4x01.mkv"]

    def test_a_season_written_se01_is_read_in_a_bare_number_folder(
            self, tmp_path):
        show = tmp_path / "Moss Harbour"
        _touch(show, "1/Moss Harbour - SE01-E01 - Pilot.mkv",
               "1/Moss Harbour - SE01-E02 - The Tide.mkv")
        assert rules.shows_in(str(tmp_path)) == [str(show)]
        rules.season_folders_named(str(show), SkipLog())
        assert _files(show) == [
            "Season 01/Moss Harbour - SE01-E01 - Pilot.mkv",
            "Season 01/Moss Harbour - SE01-E02 - The Tide.mkv"]

    def test_loose_episodes_go_into_their_season_with_their_sidecars(
            self, tmp_path):
        show = tmp_path / "Moss Harbour"
        _touch(show, "Moss Harbour S01E02.mkv", "Moss Harbour S01E02.en.srt",
               "Moss Harbour S00E01.mkv", "Moss Harbour S01E02-E03.mkv")
        rules.episodes_into_seasons(str(show), SkipLog())
        assert _files(show) == ["Season 00/Moss Harbour S00E01.mkv",
                                "Season 01/Moss Harbour S01E02-E03.mkv",
                                "Season 01/Moss Harbour S01E02.en.srt",
                                "Season 01/Moss Harbour S01E02.mkv"]

    def test_a_target_already_there_is_left_and_recorded(self, tmp_path):
        show = tmp_path / "Moss Harbour"
        _touch(show, "Moss Harbour S01E02.mkv",
               "Season 01/Moss Harbour S01E02.mkv")
        skips = SkipLog()
        rules.episodes_into_seasons(str(show), skips)
        assert len(skips.skips) == 1
        assert (show / "Moss Harbour S01E02.mkv").exists()


class TestExtras:
    def test_extras_are_sorted_and_an_episodes_own_goes_beside_it(
            self, tmp_path):
        show = tmp_path / "Moss Harbour"
        _touch(show, "Season 01/Moss Harbour S01E02.mkv",
               "Extras/Making of the Harbour.mkv",
               "Extras/Photo Gallery.mkv",
               "Extras/S01E02 Deleted Scene.mkv")
        rules.extras_sorted(str(show), SkipLog())
        assert _files(show) == [
            "Behind The Scenes/Making of the Harbour.mkv",
            "Featurettes/Photo Gallery.mkv",
            "Season 01/Moss Harbour S01E02-deleted.mkv",
            "Season 01/Moss Harbour S01E02.mkv"]

    @pytest.mark.parametrize("before,after", [
        ("Featurettes/Season 2/Interviews/The Writer.mkv",
         "Interviews/The Writer.mkv"),
        ("Featurettes/Season 1/Deleted Scenes/The Second Letter.mkv",
         "Season 01/Deleted Scenes/The Second Letter.mkv"),
        ("Extras/interviews/Season 1/The Writer.mkv",
         "Season 01/Interviews/The Writer.mkv"),
        ("Extras/Bloopers/Take One.mkv", "Scenes/Take One.mkv"),
        # The innermost of two, over what the file's own name says.
        ("Extras/Trailers/Interviews/Making of the Pier.mkv",
         "Interviews/Making of the Pier.mkv"),
        # A folder for anything leaves it to the file's name.
        ("Interviews/Featurettes/Making of the Pier.mkv",
         "Behind The Scenes/Making of the Pier.mkv"),
        ("Other/Harbour Trailer.mkv", "Trailers/Harbour Trailer.mkv"),
        ("Other/Photo Gallery.mkv", "Other/Photo Gallery.mkv"),
        # The show's own title is no category.
        ("Short Pier Extras/Photo Gallery.mkv",
         "Featurettes/Photo Gallery.mkv"),
        ("Short.Pier.Bonus/Photo Gallery.mkv",
         "Featurettes/Photo Gallery.mkv"),
    ])
    def test_the_innermost_folder_naming_a_category_decides(
            self, tmp_path, before, after):
        show = tmp_path / "Short Pier (2005)"
        _touch(show, "Season 01/Short Pier S01E02.mkv", before)
        for _run in range(2):
            rules.extras_sorted(str(show), SkipLog())
            assert _files(show) == sorted(
                [after, "Season 01/Short Pier S01E02.mkv"])

    def test_extras_kept_by_season_go_into_their_seasons_folder(
            self, tmp_path):
        show = tmp_path / "Moss Harbour"
        episodes = ["Season 01/Moss Harbour S01E01.mkv",
                    "Season 02/Moss Harbour S02E01.mkv"]
        _touch(show, *episodes, "Featurettes/Season 1/Gag Reel.mkv",
               "Featurettes/Season 2/Gag Reel.mkv",
               "Moss Harbour S02 Bonus/Photo Gallery.mkv",
               # No such season here, and more than one season.
               "Featurettes/Season 3/Gag Reel.mkv",
               "Featurettes/Seasons 1-2/Looking Back.mkv")
        for _run in range(2):
            rules.extras_sorted(str(show), SkipLog())
            assert _files(show) == sorted([
                *episodes, "Season 01/Scenes/Gag Reel.mkv",
                "Season 02/Scenes/Gag Reel.mkv",
                "Season 02/Featurettes/Photo Gallery.mkv",
                "Scenes/Gag Reel.mkv", "Featurettes/Looking Back.mkv"])

    def test_an_episodes_own_extra_is_named_after_its_category_folder(
            self, tmp_path):
        show = tmp_path / "Moss Harbour"
        _touch(show, "Season 01/Moss Harbour S01E02.mkv",
               "Extras/Interviews/S01E02 The Writer.mkv")
        rules.extras_sorted(str(show), SkipLog())
        assert _files(show) == ["Season 01/Moss Harbour S01E02-interview.mkv",
                                "Season 01/Moss Harbour S01E02.mkv"]

    def test_an_extra_in_the_season_folder_beside_its_episode(self, tmp_path):
        show = tmp_path / "Moss Harbour"
        _touch(show, "Season 01/Moss Harbour S01E02.mkv",
               "Season 01/Moss Harbour S01E02 Deleted Scene.mkv")
        rules.extras_sorted(str(show), SkipLog())
        assert _files(show) == ["Season 01/Moss Harbour S01E02-deleted.mkv",
                                "Season 01/Moss Harbour S01E02.mkv"]


class TestSubtitles:
    def test_a_subs_folders_subtitle_goes_beside_its_episode(self, tmp_path):
        show = tmp_path / "Moss Harbour"
        _touch(show, "Season 01/Moss Harbour S01E02.mkv",
               "Season 01/Subs/Moss Harbour S01E02/2_English.srt",
               "Subs/Moss.Harbour.S01E02.fr.srt")
        rules.subtitles_beside(str(show), SkipLog())
        assert _files(show) == ["Season 01/Moss Harbour S01E02.en.srt",
                                "Season 01/Moss Harbour S01E02.fr.srt",
                                "Season 01/Moss Harbour S01E02.mkv"]


class TestTheWalk:
    def test_the_episodes_and_not_the_extras_or_copies(self, tmp_path):
        show = tmp_path / "Moss Harbour (2005)"
        _touch(show, "Season 01/a - s01e01.mkv", "Season 01/a - s01e01 - old.mkv",
               "Season 01/a - s01e02 [AV1].mkv", "Season 01/a - s01e01-deleted.mkv",
               "Featurettes/f.mkv")
        found = [os.path.basename(path)
                 for path in rules.all_episode_files(str(tmp_path))]
        assert found == ["a - s01e01.mkv"]

    def test_a_film_beside_the_shows_is_held_out(self, tmp_path):
        _touch(tmp_path, "Moss Harbour/Season 01/a S01E01.mkv",
               "Copper Lantern (1999)/Copper Lantern (1999).mkv")
        assert [os.path.basename(path) for path in
                rules.films_in(str(tmp_path), lambda path: 6000)] \
            == ["Copper Lantern (1999)"]
        assert [os.path.basename(path) for path in rules.shows_in(str(tmp_path))] \
            == ["Moss Harbour"]

    def test_a_folder_neither_show_nor_film_is_named(self, tmp_path):
        _touch(tmp_path, "Moss Harbour/Season 01/a S01E01.mkv",
               "Odd Lot/Disc A/clip.mkv", "Odd Lot/Disc A/other.mkv",
               "Empty/readme.txt")
        assert [os.path.basename(path) for path in
                rules.not_shows_in(str(tmp_path))] == ["Odd Lot"]
