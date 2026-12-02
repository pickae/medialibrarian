"""A main movie that is not Matroska yet, between the layout and the improve
remux: read as the copy the remux will write of it will read, its in-place
edits held for that copy rather than refused by mkvpropedit, and written into
the copy when the remux makes it.

The layout leaves such a film as it arrived so that it is copied out once, by
the remux, rather than twice - and every phase before the remux has to work
on it as it is.
"""

import json
import os

import pytest

from medialib.cli import ingest_movies as rules
from medialib.cli import ingest_movies_mux as muxphase
from medialib.cli import ingest_movies_run as run_module
from medialib.cli import ingest_movies_tracks as trackmodel
from medialib.lib import chapterdb, pendingedits, subtitleocr

MP4 = b"\x00\x00\x00\x20ftypisom the rest of a film"


@pytest.fixture
def film(tmp_path, monkeypatch):
    """An MP4 main movie whose mkvmerge -J says what mkvmerge says of one: a
    codec name and no id, no default or forced flag."""
    path = tmp_path / "Film (2020).mp4"
    path.write_bytes(MP4)
    document = {
        "container": {"type": "MP4/QuickTime"},
        "tracks": [
            {"id": 0, "type": "video", "codec": "AVC/H.264/MPEG-4p10",
             "properties": {"language": "und"}},
            {"id": 1, "type": "audio", "codec": "E-AC-3",
             "properties": {"language": "eng", "audio_channels": 6}},
            {"id": 2, "type": "audio", "codec": "AAC",
             "properties": {"language": "eng", "audio_channels": 2}},
            {"id": 3, "type": "subtitles", "codec": "VobSub",
             "properties": {"language": "eng"}}]}

    class Done:
        stdout = json.dumps(document).encode()

    monkeypatch.setattr(rules.filmrecord, "output", lambda *a: Done())
    yield str(path)
    pendingedits.forget(str(path))


@pytest.mark.fs
class TestItsTracks:
    def test_each_codec_reads_as_the_id_its_copy_is_written_under(self, film):
        assert [track.codec for track in rules._identify(film)] == [
            "V_MPEG4/ISO/AVC", "A_EAC3", "A_AAC", "S_VOBSUB"]

    def test_every_track_reads_default_and_none_forced_as_in_its_copy(
            self, film):
        tracks = rules._identify(film)
        assert {track.default for track in tracks} == {"true"}
        assert {track.forced for track in tracks} == {"false"}

    @pytest.mark.parametrize("name,codec_id", [
        ("TrueHD Atmos", "A_TRUEHD"), ("DTS-HD Master Audio", "A_DTS"),
        ("AC-3", "A_AC3"), ("HDMV PGS", "S_HDMV/PGS"),
        ("Something New", "Something New"), ("", "null")])
    def test_a_codec_is_matched_on_the_start_of_its_name(self, name,
                                                          codec_id):
        assert trackmodel.codec_id_for(name) == codec_id


@pytest.mark.fs
class TestAnEditInPlace:
    """mkvpropedit refuses anything but Matroska; the edit is held instead,
    and every read of the film sees it."""

    def test_a_track_edit_is_held_rather_than_run(self, film, monkeypatch):
        ran = []
        monkeypatch.setattr(rules, "_run_capture",
                            lambda argv: ran.append(argv) or "")
        assert rules.propedit_tracks(film, [
            "--edit", "track:3", "--set", "name=Commentary",
            "--set", "flag-commentary=1"]) == ""
        assert ran == []
        track = rules._identify(film)[2]
        assert (track.name, track.commentary) == ("Commentary", "true")
        assert track.is_commentary

    def test_one_it_cannot_hold_goes_to_mkvpropedit(self, film, monkeypatch):
        ran = []
        monkeypatch.setattr(rules, "_run_capture",
                            lambda argv: ran.append(argv) or "refused")
        assert rules.propedit_tracks(
            film, ["--edit", "info", "--set", "title=x"]) == "refused"
        assert ran and pendingedits.track_edits(film) == {}

    def test_a_matroska_film_is_edited_as_ever(self, tmp_path, monkeypatch):
        movie = tmp_path / "Film (2020).mkv"
        movie.write_bytes(rules.MATROSKA_MAGIC + b"a film")
        ran = []
        monkeypatch.setattr(rules, "_run_capture",
                            lambda argv: ran.append(argv) or "")
        rules.propedit_tracks(str(movie), ["--edit", "track:1", "--set",
                                           "name=x"])
        assert ran == [["mkvpropedit", str(movie), "--edit", "track:1",
                        "--set", "name=x"]]

    def test_chapters_are_held_too(self, film, monkeypatch):
        monkeypatch.setattr(chapterdb.toolcapture, "watched",
                            lambda *a, **k: pytest.fail("mkvpropedit ran"))
        chapters = chapterdb.ChapterSet("1", "", "", "eng", 0, 0.0,
                                        ((0.0, "Opening"),))
        assert chapterdb.write_chapters(film, chapters) is True
        assert pendingedits.chapters(film) == chapterdb.chapters_xml(chapters)


@pytest.mark.fs
class TestTheCopy:
    """The remux writes what was held into the copy it makes."""

    def test_each_held_track_edit_is_set_on_the_track(self, film):
        pendingedits.hold_track_edits(film, [
            "--edit", "track:3", "--set", "name=Commentary",
            "--set", "flag-commentary=1"])
        tracks = rules._identify(film)
        argv = run_module._with_held_edits(film, tracks, ["-a", "1,2", film],
                                           "")
        assert argv == ["-a", "1,2", "--commentary-flag", "2:1",
                        "--track-name", "2:Commentary", film]

    def test_a_dropped_track_is_given_none(self, film):
        pendingedits.hold_track_edits(film, [
            "--edit", "track:3", "--set", "name=Commentary"])
        tracks = rules._identify(film)
        tracks[2].action = "drop"
        assert run_module._with_held_edits(film, tracks, [film], "") == [film]

    def test_held_chapters_replace_the_film_s(self, film, tmp_path):
        pendingedits.hold_chapters(film, "<Chapters/>")
        argv = run_module._with_held_edits(film, rules._identify(film),
                                           [film], str(tmp_path))
        path = str(tmp_path / "chapters.xml")
        assert argv == ["--chapters", path, "--no-chapters", film]
        with open(path, encoding="utf-8") as handle:
            assert handle.read() == "<Chapters/>"


@pytest.mark.fs
class TestItsPictureSubtitles:
    """mkvextract reads Matroska alone, so the subtitles are muxed out of
    the film into a small file of their own first."""

    def test_they_are_taken_out_through_a_subtitle_only_mux(
            self, film, tmp_path, monkeypatch):
        calls = []

        def watched(argv, **_k):
            calls.append(argv)
            if argv[0] == "mkvextract":
                for target in argv[3:]:
                    path = target.split(":", 1)[1]
                    with open(path.replace(".sub", ".idx"), "w") as out:
                        out.write("idx")
                    with open(path, "w") as out:
                        out.write("sub")

        monkeypatch.setattr(subtitleocr.toolcapture, "watched", watched)
        found = subtitleocr.extract(film, [("3", "S_VOBSUB")], str(tmp_path))
        mux, pull = calls
        assert mux[0] == "mkvmerge" and mux[mux.index("-s") + 1] == "3"
        assert pull[:2] == ["mkvextract", str(tmp_path / "subtitles.mks")]
        assert pull[3].startswith("0:")
        assert list(found) == ["3"]


@pytest.mark.fs
class TestWhichCopyIsItsFirstMatroska:
    @pytest.mark.parametrize("name,content,expected", [
        ("Film.mp4", MP4, True),
        ("Film.mkv", MP4, True),
        ("Film.webm", rules.MATROSKA_MAGIC, True),
        ("Film.mkv", rules.MATROSKA_MAGIC, False)])
    def test_it(self, tmp_path, name, content, expected):
        path = tmp_path / name
        path.write_bytes(content)
        assert rules.needs_matroska_copy(str(path)) is expected


@pytest.mark.fs
def test_a_kept_original_is_never_muxed(tmp_path, monkeypatch):
    """The MP4 the remux kept is the film as it arrived; muxing it would
    rewrite the whole original on every run."""
    folder = tmp_path / "Film (2020)"
    folder.mkdir()
    (folder / "Film (2020) - old.mp4").write_bytes(MP4)
    monkeypatch.setattr(rules, "_run",
                        lambda argv: pytest.fail("mkvmerge ran"))
    muxphase.mkv_mux(str(tmp_path))
    assert os.listdir(folder) == ["Film (2020) - old.mp4"]
