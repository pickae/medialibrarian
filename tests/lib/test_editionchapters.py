"""medialib.lib.editionchapters: which cuts a Matroska file holds, and what the
default one of them is."""

import pytest

from medialib.lib import editionchapters
from tests import multicut


@pytest.mark.pure
class TestAnEdition:

    def test_an_ordered_edition_plays_its_chapters_one_after_the_other(self):
        edition = editionchapters.Edition("Theatrical", False, True, (
            editionchapters.Chapter(0, 4, "Harbour"),
            editionchapters.Chapter(12, 15, "Short Crossing"),
            editionchapters.Chapter(8, 12, "Landfall")))
        assert edition.seconds == 11
        assert edition.played_marks() == (
            (0, "Harbour"), (4, "Short Crossing"), (7, "Landfall"))
        assert edition.file_marks() == (
            (0, "Harbour"), (8, "Landfall"), (12, "Short Crossing"))

    def test_a_hidden_chapter_is_played_and_not_listed(self):
        edition = editionchapters.Edition("", False, True, (
            editionchapters.Chapter(0, 4, "Harbour"),
            editionchapters.Chapter(6, 8, "", hidden=True),
            editionchapters.Chapter(8, 12, "Landfall")))
        assert edition.seconds == 10
        assert edition.played_marks() == ((0, "Harbour"), (6, "Landfall"))

    def test_a_chapter_that_is_not_enabled_is_neither(self):
        edition = editionchapters.Edition("", False, True, (
            editionchapters.Chapter(0, 4, "Harbour", enabled=False),
            editionchapters.Chapter(8, 12, "Landfall")))
        assert edition.seconds == 4
        assert edition.played_marks() == ((0, "Landfall"),)

    def test_an_edition_that_is_not_ordered_plays_the_file(self):
        edition = editionchapters.Edition("", False, False, (
            editionchapters.Chapter(2, 4, "Harbour"),
            editionchapters.Chapter(8, 12, "Landfall")))
        assert edition.seconds == 0
        assert edition.played_marks() == ((2, "Harbour"), (8, "Landfall"))

    def test_the_default_is_the_one_flagged_so_else_the_first(self):
        first, second = (editionchapters.Edition(name, False, True, ())
                         for name in ("one", "two"))
        assert editionchapters.default_edition((first, second)) is first
        flagged = second._replace(default=True)
        assert editionchapters.default_edition((first, flagged)) is flagged


@pytest.mark.fs
class TestReadingAFile:

    @pytest.mark.parametrize("layout", [
        {"at_the_end": False}, {"at_the_end": True}, {"second_index": True}])
    def test_the_cuts_are_found_wherever_the_chapters_are(self, tmp_path,
                                                          layout):
        path = multicut.write_skeleton(tmp_path / "film.mkv", **layout)
        found = editionchapters.several(path)
        assert [(cut.name, cut.default, cut.ordered) for cut in found] == [
            ("Extended", True, True), ("Theatrical", False, True)]
        assert [cut.seconds for cut in found] == [12, 11]
        assert editionchapters.running_time(path, 15.0) == 12

    @pytest.mark.parametrize("cuts", [(), multicut.CUTS[:1]])
    def test_a_file_with_one_edition_or_none_does_not_hold_several(
            self, tmp_path, cuts):
        path = multicut.write_skeleton(tmp_path / "film.mkv", cuts)
        assert len(editionchapters.editions(path)) == len(cuts)
        assert editionchapters.several(path) == ()
        assert editionchapters.running_time(path, 15.0) == 15.0

    def test_unordered_editions_run_as_long_as_the_file(self, tmp_path):
        cuts = [(name, default, False, chapters)
                for name, default, _ordered, chapters in multicut.CUTS]
        path = multicut.write_skeleton(tmp_path / "film.mkv", cuts)
        assert len(editionchapters.several(path)) == 2
        assert editionchapters.running_time(path, 15.0) == 15.0

    @pytest.mark.parametrize("content", [
        b"", b"\0" * 64, b"RIFF....AVI LIST", b"\x1a\x45\xdf\xa3",
        b"\x1a\x45\xdf\xa3matroska"])
    def test_anything_else_holds_none(self, tmp_path, content):
        path = tmp_path / "film.mkv"
        path.write_bytes(content)
        assert editionchapters.editions(str(path)) == ()

    def test_a_file_that_is_not_there_holds_none(self, tmp_path):
        assert editionchapters.editions(str(tmp_path / "film.mkv")) == ()

    def test_no_cut_short_file_raises(self, tmp_path):
        whole = multicut.write_skeleton(tmp_path / "film.mkv")
        with open(whole, "rb") as handle:
            raw = handle.read()
        short = tmp_path / "short.mkv"
        for length in range(len(raw)):
            short.write_bytes(raw[:length])
            assert editionchapters.several(str(short)) == ()
