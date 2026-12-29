"""medialib.lib.editionchapters: which cuts a Matroska file holds, and what the
default one of them is."""

import pytest

from medialib.lib import editionchapters
from tests import multicut

CHAPTERS = 0x1043A770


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

    def test_unordered_editions_are_not_cuts(self, tmp_path):
        """Each plays the file from end to end: lists of chapters, no more."""
        path = multicut.write_skeleton(tmp_path / "film.mkv",
                                       multicut.UNORDERED)
        assert len(editionchapters.editions(path)) == 2
        assert editionchapters.several(path) == ()
        assert editionchapters.running_time(path, 15.0) == 15.0

    def test_one_ordered_edition_among_them_makes_cuts(self, tmp_path):
        cuts = [multicut.UNORDERED[0], multicut.CUTS[1]]
        path = multicut.write_skeleton(tmp_path / "film.mkv", cuts)
        assert len(editionchapters.several(path)) == 2
        assert editionchapters.running_time(path, 15.0) == 15.0

    @pytest.mark.parametrize("parts", [
        [multicut.index(CHAPTERS, 1 << 40), multicut.chapters_element(),
         multicut.cluster()],
        [multicut.index(CHAPTERS, 3), multicut.chapters_element(),
         multicut.cluster()],
        [multicut.chapters_element(()), multicut.chapters_element(),
         multicut.cluster()],
        [multicut.chapters_element(multicut.CUTS[:1]),
         multicut.chapters_element(multicut.CUTS[1:]), multicut.cluster()],
    ], ids=["index past the end", "index to the wrong place",
            "an empty element first", "an element each"])
    def test_chapters_before_the_footage_are_found_whatever_the_index_says(
            self, tmp_path, parts):
        path = tmp_path / "film.mkv"
        path.write_bytes(multicut.container(*parts))
        assert [cut.name for cut in editionchapters.several(str(path))] == [
            "Extended", "Theatrical"]

    @pytest.mark.parametrize("parts", [
        [multicut.index(CHAPTERS, (1 << 64) - 1), multicut.cluster()],
        [multicut.index(0x114D9B74, (1 << 64) - 1), multicut.cluster()],
        [multicut._element(CHAPTERS, 2 * multicut._element(
            0x45B9, multicut._element(0xB6, multicut._element(
                0x91, b"\xff" * 200)))), multicut.cluster()],
    ], ids=["a position of all ones", "an index at all ones",
            "a time of 200 bytes"])
    def test_a_damaged_number_does_not_raise(self, tmp_path, parts):
        path = tmp_path / "film.mkv"
        path.write_bytes(multicut.container(*parts))
        assert editionchapters.editions(str(path)) == ()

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


@pytest.mark.fs
class TestAskedBeforeWriting:
    """holds_several, which has mkvextract confirm that there is one cut."""

    def _asked(self, monkeypatch, answer):
        asked = []
        monkeypatch.setattr(editionchapters.toolcapture, "stdout_of",
                            lambda argv, **_k: asked.append(argv) or answer)
        return asked

    def _unindexed(self, tmp_path):
        path = tmp_path / "film.mkv"
        path.write_bytes(multicut.container(multicut.cluster(),
                                            multicut.chapters_element()))
        return str(path)

    def test_cuts_the_index_does_not_name_are_found(self, tmp_path,
                                                    monkeypatch):
        path = self._unindexed(tmp_path)
        asked = self._asked(monkeypatch, "\ufeff" + multicut.editions_xml())
        assert editionchapters.several(path) == ()
        assert editionchapters.holds_several(path)
        assert asked == [["mkvextract", path, "chapters",
                          "--output-charset", "UTF-8", "-"]]

    @pytest.mark.parametrize("answer", [
        "", "not XML", multicut.editions_xml(multicut.CUTS[:1]),
        multicut.editions_xml(multicut.UNORDERED)])
    def test_no_answer_or_one_cut_is_not_several(self, tmp_path, monkeypatch,
                                                 answer):
        self._asked(monkeypatch, answer)
        assert not editionchapters.holds_several(self._unindexed(tmp_path))

    def test_it_is_not_asked_about_cuts_already_seen(self, tmp_path,
                                                     monkeypatch):
        asked = self._asked(monkeypatch, "")
        assert editionchapters.holds_several(
            multicut.write_skeleton(tmp_path / "film.mkv"))
        assert asked == []

    @pytest.mark.parametrize("content", [b"", b"ID3 a song"])
    def test_nor_about_what_is_not_matroska(self, tmp_path, monkeypatch,
                                            content):
        asked = self._asked(monkeypatch, multicut.editions_xml())
        path = tmp_path / "song.mp3"
        path.write_bytes(content)
        assert not editionchapters.holds_several(str(path))
        assert asked == []


@pytest.mark.stubbed
class TestWhatMkvextractMaySay:
    """holds_several, with a stand-in for the tool itself."""

    def _said(self, tmp_path, monkeypatch, script):
        path = tmp_path / "film.mkv"
        path.write_bytes(multicut.container(multicut.cluster(),
                                            multicut.chapters_element()))
        tools = tmp_path / "bin"
        tools.mkdir()
        (tools / "answer").write_bytes(
            multicut.editions_xml().encode().replace(b"Harbour",
                                                     b"\xff\x01"))
        tool = tools / "mkvextract"
        tool.write_text("#!/bin/sh\n" + script + "\n")
        tool.chmod(0o755)
        monkeypatch.setenv("PATH", "%s:/usr/bin:/bin" % tools)
        return editionchapters.holds_several(str(path))

    def test_an_odd_title_does_not_hide_the_cuts(self, tmp_path, monkeypatch):
        assert self._said(tmp_path, monkeypatch, 'cat "${0%/*}/answer"')

    @pytest.mark.parametrize("script", [
        "echo 'Error: no'; exit 2", "echo '<Chapters><Edition'; exit 1",
        "kill -9 $$", "printf '\\377\\376\\000'"])
    def test_a_failing_tool_is_no_answer(self, tmp_path, monkeypatch, script):
        assert not self._said(tmp_path, monkeypatch, script)

    def test_one_that_hangs_is_given_up_on(self, tmp_path, monkeypatch):
        monkeypatch.setattr(editionchapters, "_LONGEST_LOOK", 0.2)
        assert not self._said(tmp_path, monkeypatch, "exec sleep 20")


def test_where_a_player_jumps_to(tmp_path):
    found = editionchapters.editions(multicut.write_skeleton(tmp_path / "film.mkv"))
    assert editionchapters.joins(found) == [8.0, 12.0]
    assert editionchapters.joins(
        [edition._replace(ordered=False) for edition in found]) == []


def test_a_cut_that_starts_later_is_jumped_to():
    chapters = (editionchapters.Chapter(5.0, 9.0, ""), editionchapters.Chapter(9.0, 12.0, ""))
    assert editionchapters.joins(
        [editionchapters.Edition("Theatrical", True, True, chapters)]) == [5.0]
