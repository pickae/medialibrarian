"""The white box for medialib/cli/find_gaps.py: how each kind of run is read,
what is called missing in it, and the tree the report draws.

test_find_gaps_cli.py runs the command as a process; what is pinned here is the
reading of the names, one decision at a time.
"""

import datetime

import pytest

from medialib.cli import find_gaps

pytestmark = pytest.mark.fs


def _touch(root, *paths):
    for path in paths:
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.touch()


def _tree(root):
    return find_gaps.render(find_gaps.analyse(str(root), "lib"))


class TestEpisodes:
    @pytest.mark.parametrize("name,expected", [
        ("Show S01E02 Title.mkv", [(1, 2)]),
        ("show.s1e14.mkv", [(1, 14)]),
        ("Show S02,E13.mkv", [(2, 13)]),
        ("Show S02 E03.mkv", [(2, 3)]),
        ("Show S01E01E02.mkv", [(1, 1), (1, 2)]),
        ("Show S01E01-E03.mkv", [(1, 1), (1, 2), (1, 3)]),
        ("Show 1x05.mkv", [(1, 5)]),
        ("Jobs01e02.mkv", []),
        ("Chapter 01.mp3", []),
    ])
    def test_every_spelling_is_read(self, name, expected):
        assert find_gaps.episodes_of(name) == expected

    def test_every_episode_below_the_highest_is_expected(self):
        entries, count = find_gaps.episode_gaps(
            ["S01E01.mkv", "S01E02.mkv", "S01E05.mkv", "S01E07.mkv"])
        assert entries == ["S01E03-E04", "S01E06"]
        assert count == 3

    def test_with_two_seasons_a_whole_season_between_is_missing(self):
        entries, _count = find_gaps.episode_gaps(
            ["S01E01.mkv", "S01E02.mkv", "S03E01.mkv", "S03E03.mkv"])
        assert entries == ["S02 (the whole season)", "S03E02"]

    def test_the_first_episodes_of_a_season_are_missing(self):
        entries, count = find_gaps.episode_gaps(["S01E03.mkv", "S01E04.mkv"])
        assert entries == ["S01E01-E02"]
        assert count == 2

    def test_the_seasons_before_the_lowest_are_missing(self):
        entries, count = find_gaps.episode_gaps(["S03E01.mkv", "S03E02.mkv"])
        assert entries == ["S01 (the whole season)", "S02 (the whole season)"]
        assert count == 2

    @pytest.mark.parametrize("folder", ["Season 4", "S04", "Show S04 1080p"])
    def test_a_folder_named_for_its_season_is_not_missing_the_others(
            self, folder):
        entries, _count = find_gaps.episode_gaps(["S04E01.mkv", "S04E02.mkv"],
                                                 folder)
        assert entries == []

    @pytest.mark.parametrize("folder", ["4", "04"])
    def test_a_bare_number_that_is_the_files_season_names_it(self, folder):
        entries, _count = find_gaps.episode_gaps(
            ["Moss S04E01.mkv", "Moss S04E03.mkv", "Trailer.mkv"], folder)
        assert entries == ["S04E02"]

    @pytest.mark.parametrize("folder,names", [
        ("2", ["Moss S03E01.mkv", "Moss S03E02.mkv"]),
        ("3", ["Moss S02E01.mkv", "Moss S03E01.mkv"]),
        ("3 Discs", ["Moss S03E01.mkv", "Moss S03E02.mkv"]),
        ("Moss", ["Moss S03E01.mkv", "Moss S03E02.mkv"]),
    ])
    def test_a_folder_not_named_for_the_files_season_is_missing_the_others(
            self, folder, names):
        entries, _count = find_gaps.episode_gaps(names, folder)
        assert "S01 (the whole season)" in entries

    def test_one_episode_on_its_own_is_a_run(self):
        entries, _count = find_gaps.episode_gaps(["S01E03.mkv"], "Season 1")
        assert entries == ["S01E01-E02"]

    def test_names_that_are_mostly_not_episodes_are_not_a_season(self):
        assert find_gaps.episode_gaps(["S01E01.mkv", "a.mkv", "b.mkv"]) is None


class TestNumbers:
    @pytest.mark.parametrize("names", [
        ["1.mp3", "2.mp3", "4.mp3"],
        ["01.mp3", "02.mp3", "04.mp3"],
        ["001 a.mp3", "002 b.mp3", "004 c.mp3"],
        ["Chapter 1.mp3", "Chapter 2.mp3", "Chapter 4.mp3"],
        ["(01) a.mp3", "(02) b.mp3", "(04) c.mp3"],
        ["1 a.mp3", "02 b.mp3", "004 c.mp3"],
    ])
    def test_every_padding_reads_as_the_same_numbers(self, names):
        values, _width = find_gaps.numbers_of(names, "files")
        assert values == {1, 2, 4}
        assert find_gaps.missing_numbers(values) == [3]

    def test_a_missing_number_is_written_as_wide_as_the_run(self, tmp_path):
        _touch(tmp_path, "Book/001.mp3", "Book/002.mp3", "Book/005.mp3")
        assert _tree(tmp_path) == ["lib", "`-- Book/", "    `-- 003-004"]

    def test_a_range_prefix_is_every_number_in_it(self):
        values, _width = find_gaps.numbers_of(["01-03 a.mp3", "05 b.mp3"],
                                              "files")
        assert values == {1, 2, 3, 5}

    def test_years_are_not_a_run(self):
        assert find_gaps.missing_numbers({1994, 1999, 2011}) == []

    def test_a_run_that_starts_high_is_missing_its_start(self):
        assert find_gaps.missing_numbers({51, 52, 54, 55}) == [
            *range(1, 51), 53]

    @pytest.mark.parametrize("values,expected", [
        ({1994, 1995, 1997}, [1996]),
        ({101, 102, 104, 105}, [103]),
    ])
    def test_years_and_one_disc_of_tracks_report_only_inner_gaps(
            self, values, expected):
        assert find_gaps.missing_numbers(values) == expected

    def test_a_complete_run_has_nothing_missing(self):
        assert find_gaps.missing_numbers({1, 2, 3}) == []


class TestTheRunIsTheCommonestKind:
    def test_a_cover_and_the_subtitles_are_not_part_of_the_run(self, tmp_path):
        _touch(tmp_path, "Book/01.mp3", "Book/02.m4a", "Book/04.mp3",
               "Book/03 cover.jpg", "Show/S01E01.mkv", "Show/S01E02.srt",
               "Show/S01E03.mkv")
        assert _tree(tmp_path) == [
            "lib", "|-- Book/", "|   `-- 03", "`-- Show/", "    `-- S01E02"]


class TestDates:
    def _dates(self, start, step, count, skip=()):
        return [start + datetime.timedelta(days=step * i)
                for i in range(count) if i not in skip]

    def test_a_week_without_a_daily_run_is_a_gap(self):
        days = self._dates(datetime.date(2024, 1, 1), 1, 40, skip=range(10, 18))
        assert find_gaps.date_gaps(days) == [
            "20240111-20240118 (nothing for 8 days, otherwise daily)"]

    def test_a_weekend_off_a_daily_run_is_not(self):
        days = [d for d in self._dates(datetime.date(2024, 1, 1), 1, 60)
                if d.weekday() < 5]
        assert find_gaps.date_gaps(days) == []

    def test_a_month_without_a_weekly_run_is_a_gap_and_a_week_is_not(self):
        days = self._dates(datetime.date(2024, 1, 1), 7, 30,
                           skip={5} | set(range(12, 17)))
        assert find_gaps.date_gaps(days) == [
            "20240319-20240428 (nothing for 41 days, otherwise weekly)"]

    def test_two_months_without_a_monthly_run_is_a_gap(self):
        days = [datetime.date(2023, month, 1) for month in (1, 2, 3, 4, 8, 9)]
        assert find_gaps.date_gaps(days) == [
            "20230402-20230731 (nothing for 121 days, otherwise monthly)"]

    def test_one_month_off_a_monthly_run_is_not(self):
        days = [datetime.date(2023, month, 1) for month in (1, 2, 3, 5, 6, 7)]
        assert find_gaps.date_gaps(days) == []

    def test_too_few_dates_say_nothing(self):
        assert find_gaps.date_gaps([datetime.date(2024, 1, 1),
                                    datetime.date(2024, 6, 1)]) is None

    @pytest.mark.parametrize("name,expected", [
        ("20240105 Episode.mp3", datetime.date(2024, 1, 5)),
        ("2024-01-05 Episode.mp3", datetime.date(2024, 1, 5)),
        ("20241341 Episode.mp3", None),
        ("Episode 20240105.mp3", None),
    ])
    def test_a_leading_date_is_read(self, name, expected):
        assert find_gaps.date_of(name) == expected

    def test_year_folders_are_one_run_with_their_parent(self, tmp_path):
        day = datetime.date(2023, 10, 2)
        while day < datetime.date(2024, 3, 1):
            if not datetime.date(2023, 12, 1) <= day < datetime.date(2024, 1, 15):
                _touch(tmp_path, "Pod/%d/%s Ep.mp3"
                       % (day.year, day.strftime("%Y%m%d")))
            day += datetime.timedelta(days=7)
        assert _tree(tmp_path) == [
            "lib", "`-- Pod/",
            "    `-- 20231128-20240114 (nothing for 48 days, otherwise weekly)"]


class TestFolders:
    def test_a_missing_season_folder_is_named_like_the_others(self, tmp_path):
        _touch(tmp_path, "Show/Season 1/a.mkv", "Show/Season 3/a.mkv")
        assert _tree(tmp_path) == ["lib", "`-- Show/",
                                   "    `-- Season 2 (folder)"]

    def test_a_lone_season_folder_is_missing_the_seasons_before(self, tmp_path):
        _touch(tmp_path, "Show/Season 3/S03E01.mkv", "Show/Season 3/S03E02.mkv")
        assert _tree(tmp_path) == ["lib", "`-- Show/",
                                   "    |-- Season 1 (folder)",
                                   "    `-- Season 2 (folder)"]

    @staticmethod
    def _seasons(root, folders):
        """A show "Moss" of three episodes a folder, {folder: its season}."""
        _touch(root, *("Moss/%s/Moss S%02dE%02d.mkv" % (folder, season, episode)
                       for folder, season in folders.items()
                       for episode in (1, 2, 3)))

    @pytest.mark.parametrize("folders", [
        {"1": 1, "2": 2, "3": 3},
        {"01": 1, "02": 2, "03": 3},
        {"0": 0, "1": 1, "2": 2},
        {"Season 1": 1, "2": 2, "Season 3": 3},
    ])
    def test_bare_season_folders_with_nothing_missing(self, tmp_path, folders):
        self._seasons(tmp_path, folders)
        assert _tree(tmp_path) == ["lib"]

    @pytest.mark.parametrize("folders,missing", [
        ({"1": 1, "3": 3}, ["2 (folder)"]),
        ({"3": 3}, ["1-2 (folder)"]),
        # Too thin to be a run of plain numbers, but seasons all the same.
        ({"2": 2, "9": 9}, ["1 (folder)", "3-8 (folder)"]),
        ({"Season 1": 1, "2": 2, "Season 4": 4}, ["Season 3 (folder)"]),
        # Discs of one season: a run of numbers, not of seasons.
        ({"1": 1, "3": 1}, ["2 (folder)"]),
    ])
    def test_the_parent_reports_a_missing_bare_folder_once(
            self, tmp_path, folders, missing):
        self._seasons(tmp_path, folders)
        assert _tree(tmp_path) == ["lib", "`-- Moss/"] + [
            "    %s-- %s" % ("`" if entry == missing[-1] else "|", entry)
            for entry in missing]

    def test_extras_beside_a_bare_season_folder_hide_nothing(self, tmp_path):
        self._seasons(tmp_path, {"3": 3})
        _touch(tmp_path, "Moss/Extras/a.mkv", "Moss/Interviews/a.mkv",
               "Moss/Trailers/a.mkv")
        assert _tree(tmp_path) == ["lib", "`-- Moss/",
                                   "    `-- 1-2 (folder)"]

    def test_a_lone_numbered_folder_of_something_else_is_no_season(
            self, tmp_path):
        _touch(tmp_path, "Moss/3/01.mp3", "Moss/3/02.mp3")
        assert _tree(tmp_path) == ["lib"]

    def test_numbered_folders_are_a_run(self, tmp_path):
        _touch(tmp_path, "Books/01 One/a.mp3", "Books/02 Two/a.mp3",
               "Books/04 Four/a.mp3")
        assert _tree(tmp_path) == ["lib", "`-- Books/", "    `-- 03 (folder)"]

    def test_a_folder_with_nothing_missing_is_left_out(self, tmp_path):
        _touch(tmp_path, "Whole/1.mp3", "Whole/2.mp3", "Gappy/1.mp3",
               "Gappy/3.mp3")
        assert _tree(tmp_path) == ["lib", "`-- Gappy/", "    `-- 2"]

    def test_hidden_entries_are_not_looked_at(self, tmp_path):
        _touch(tmp_path, ".cache/1.mp3", ".cache/3.mp3")
        assert _tree(tmp_path) == ["lib"]


class TestModelRunCollectionAndReport:
    def test_analyse_collects_complete_and_gappy_runs(self, tmp_path):
        _touch(
            tmp_path,
            "Show/Season 1/Show S01E01.mkv",
            "Show/Season 1/Show S01E02.mkv",
            "Book/01.mp3",
            "Book/03.mp3",
        )
        runs = []
        tree = find_gaps.analyse(str(tmp_path), "lib", runs=runs)
        assert find_gaps.render(tree) == ["lib", "`-- Book/", "    `-- 02"]
        by_folder = {(r.folder, r.shape): r for r in runs}
        assert ("Show/Season 1", "episodes") in by_folder
        assert by_folder[("Show/Season 1", "episodes")].gaps == ()
        assert "S01E01-E02" in by_folder[("Show/Season 1", "episodes")].present
        assert ("Show", "seasons") in by_folder
        assert ("Book", "numbers") in by_folder
        assert by_folder[("Book", "numbers")].gaps == ("02",)

    def test_main_appends_model_notes_without_removing_deterministic_gaps(
            self, tmp_path, monkeypatch, capsys):
        library = tmp_path / "Library"
        _touch(
            library,
            "Show/Season 1/Show S01E01.mkv",
            "Show/Season 1/Show S01E02.mkv",
            "Book/01.mp3",
            "Book/03.mp3",
        )
        from medialib.lib import aigaps

        monkeypatch.setattr(
            aigaps, "check_gaps",
            lambda root_name, runs: [
                aigaps.Finding("Show/Season 1", "missing_final",
                               "Season 1 has 10 episodes", target="S01E03-E10",
                               source="https://tvdb.test/show"),
            ],
        )
        script_dir = tmp_path / "script"
        rc = find_gaps.main([str(library)], script_dir=str(script_dir))
        assert rc == 0
        report = (script_dir / "logs" / "find-gaps" / "find-gaps-Library.tree").read_text(
            encoding="utf-8")
        # Deterministic gap is untouched above the model notes.
        assert (
            "`-- Book/\n    `-- 02\n\n"
            "1 folder(s) with gaps, 1 missing, 0 date gap(s)\n"
        ) in report
        assert "Model notes (web-checked; deterministic gaps above are unchanged):" in report
        assert (
            "Show/Season 1/\n  [missing final] S01E03-E10: "
            "Season 1 has 10 episodes (source: https://tvdb.test/show)"
        ) in report
        assert "1 model note(s)" in capsys.readouterr().out
