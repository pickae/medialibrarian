"""One film file holding several cuts, put through the commands: each reads it
by its default cut, and none writes over the chapters that make the cuts, joins
it, splits it, or drops the original it was made from.

The cases without real tools use a container written by hand, which holds the
editions and nothing a probe could read; the media ones a playable film.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys

import pytest

from medialib.cli import convert_video as rules
from medialib.cli import convert_video_encode as encode
from medialib.cli import convert_video_run as convert_run
from medialib.cli import find_covers, ingest_extras, ingest_only
from medialib.cli import ingest_movies as movies
from medialib.cli import ingest_movies_convert as convertphase
from medialib.cli import ingest_movies_join as joinphase
from medialib.cli import ingest_series_run as series_run
from medialib.lib import (
    censusmedia,
    chapterdb,
    chapters,
    durationcheck,
    editionchapters,
    mediaprobe,
    plexcompare,
    toolcapture,
)
from tests import multicut

FILM = "Nordwind (1998) {tmdb-1}"


@pytest.fixture
def skeleton(tmp_path):
    folder = tmp_path / FILM
    folder.mkdir()
    return multicut.write_skeleton(folder / (FILM + ".mkv"))


def _probed(monkeypatch, **more):
    """ffprobe as it answers for such a file: all the footage, and the
    chapters of both cuts as one list."""
    document = {"format": {"duration": "15.0", "size": "3000",
                           "bit_rate": "1600", "format_name": "matroska"},
                "chapters": [{"start_time": str(start),
                              "tags": {"title": "mixed"}}
                             for start in (0, 4, 8, 12)], **more}
    monkeypatch.setattr(mediaprobe, "output",
                        lambda *_a, **_k: json.dumps(document))


@pytest.mark.fs
class TestTheChapterLookup:

    def test_the_film_is_not_looked_up_and_is_counted(self, skeleton,
                                                      monkeypatch):
        _probed(monkeypatch)
        asked, said = [], []
        root = os.path.dirname(os.path.dirname(skeleton))
        outcome = chapterdb.add_chapters(
            root, said.append, lambda *a, **_k: asked.append(a))
        assert asked == []
        assert outcome["cuts"] == [skeleton]
        assert sum(map(len, outcome.values())) == 1
        assert "holds several cuts" in said[-1]

    def test_the_closing_count_names_it(self):
        said = []
        ingest_only.report_chapters({"cuts": 1, "kept": 2}, log=said.append)
        assert said == ["Chapters: 2 film(s) already named, 1 holding several "
                        "cuts"]

    @pytest.mark.parametrize("cuts", [multicut.CUTS[:1], multicut.UNORDERED])
    def test_a_film_of_one_cut_is_looked_up_as_ever(self, tmp_path,
                                                    monkeypatch, cuts):
        folder = tmp_path / FILM
        folder.mkdir()
        path = multicut.write_skeleton(folder / (FILM + ".mkv"),
                                       cuts)
        _probed(monkeypatch, chapters=[])
        assert chapterdb.examine(path) == (
            "", "Nordwind", chapterdb.Existing(15.0, ()))


@pytest.mark.fs
class TestWhatDescribesAFile:

    def test_the_census_reports_the_default_cut(self, skeleton, monkeypatch):
        _probed(monkeypatch, streams=[
            {"codec_type": "video", "codec_name": "h264", "width": 1920,
             "height": 1080, "avg_frame_rate": "24/1", "r_frame_rate": "24/1"},
            {"codec_type": "audio", "codec_name": "flac", "channels": 2}])
        row, _why = censusmedia.census_video_row(skeleton, "|")
        fields = row.split("|")
        assert fields[2] == "12.000"
        assert fields[-1] == "3"

    def test_an_extra_is_described_by_the_default_cut(self, skeleton,
                                                      monkeypatch):
        answer = json.dumps({
            "container": {"properties": {"duration": 15_000_000_000}},
            "chapters": [{"num_entries": 6}]}).encode()
        monkeypatch.setattr(
            ingest_extras.filmrecord, "output",
            lambda *_a: ingest_extras.filmrecord.Answer(0, answer))
        item = ingest_extras.probe(skeleton)
        assert (item.seconds, item.chapters) == (12, 3)

    def test_a_length_and_chapter_count_are_the_default_cuts(self, skeleton,
                                                            monkeypatch):
        _probed(monkeypatch)
        assert find_covers.length_and_chapters(skeleton) == (12.0, 3)

    def test_a_runtime_is_the_default_cuts(self, skeleton, monkeypatch):
        monkeypatch.setattr(movies, "_duration_of", lambda _path: 15)
        assert movies._running_time_of(skeleton) == 12


@pytest.mark.fs
class TestWhatIsRefused:

    def test_a_part_holding_several_cuts_is_not_joined(self, tmp_path,
                                                       monkeypatch):
        plain = multicut.write_skeleton(tmp_path / "Part1.mkv", ())
        cuts = multicut.write_skeleton(tmp_path / "Part2.mkv")
        document = json.dumps({
            "container": {"properties": {"duration": 15_000_000_000}},
            "tracks": [{"type": "video"}], "chapters": []}).encode()
        monkeypatch.setattr(joinphase.filmrecord, "output",
                            lambda *_a: joinphase.filmrecord.Answer(0, document))
        assert joinphase.mismatch([plain, plain])[0] == ""
        assert joinphase.mismatch([plain, cuts])[0] == \
            "part 2 holds several cuts"

    def test_two_plain_lists_of_chapters_are_refused_nothing(self, tmp_path,
                                                             monkeypatch):
        """Whether joined, split or checked as an improved copy, the file goes
        on to what every other file is asked."""
        path = multicut.write_skeleton(tmp_path / "Harbour s01e02-e03.mkv",
                                       multicut.UNORDERED)
        document = json.dumps({
            "container": {"properties": {"duration": 15_000_000_000}},
            "tracks": [{"type": "video"}], "chapters": []}).encode()
        monkeypatch.setattr(joinphase.filmrecord, "output",
                            lambda *_a: joinphase.filmrecord.Answer(0, document))
        assert joinphase.mismatch([path, path])[0] == ""
        assert "length" in convertphase.backup_is_whole(path, path)
        monkeypatch.setattr(series_run, "_show_for", lambda _folder: None)
        assert "its show is not identified" in series_run.split_file(
            path, str(tmp_path), lambda _line: None)

    def test_cuts_only_mkvextract_finds_are_refused_as_well(self, tmp_path,
                                                            monkeypatch):
        path = tmp_path / "Harbour s01e02-e03.mkv"
        path.write_bytes(multicut.container(multicut.cluster(),
                                            multicut.chapters_element()))
        path = str(path)
        monkeypatch.setattr(editionchapters.toolcapture, "stdout_of",
                            lambda *_a, **_k: multicut.editions_xml())
        document = json.dumps({
            "container": {"properties": {"duration": 15_000_000_000}},
            "tracks": [{"type": "video"}], "chapters": []}).encode()
        monkeypatch.setattr(joinphase.filmrecord, "output",
                            lambda *_a: joinphase.filmrecord.Answer(0, document))
        assert "holds several cuts" in joinphase.mismatch([path, path])[0]
        assert "holds several cuts" in convertphase.backup_is_whole(path, path)
        assert "holds several cuts" in series_run.split_file(
            path, str(tmp_path), lambda _line: None)
        assert not chapterdb.write_chapters(path, chapterdb.ChapterSet(
            "", "", "", "", 0, 0.0, ((0.0, "One"),)))
        assert chapters.write_chapters(path, [], str(tmp_path)) == \
            chapters.SEVERAL_EDITIONS

    def test_an_original_is_kept_whichever_file_holds_the_cuts(self, tmp_path):
        plain = multicut.write_skeleton(tmp_path / "plain.mkv", ())
        cuts = multicut.write_skeleton(tmp_path / "cuts.mkv")
        assert convertphase.backup_is_whole(cuts, plain).startswith(
            "the copy holds several cuts")
        assert convertphase.backup_is_whole(plain, cuts).startswith(
            "the original holds several cuts")

    def test_a_file_of_several_cuts_is_not_split_into_episodes(self, tmp_path):
        path = multicut.write_skeleton(tmp_path / "Harbour s01e02-e03.mkv")
        why = series_run.split_file(path, str(tmp_path), lambda _line: None)
        assert why.startswith("it holds several cuts")
        assert os.path.isfile(path)


@pytest.fixture
def conversion(tmp_path, monkeypatch):
    """convert-video's mux with the encodes done, and the command it runs."""
    source = tmp_path / "in" / "film.mkv"
    source.parent.mkdir()
    (tmp_path / "out").mkdir()
    chunks = tmp_path / "chunks"
    chunks.mkdir()
    for name in ("video.mkv", "audio00.mka", "audio01.mka"):
        (chunks / name).write_text("encoded")
    asked: list = []

    def run(argv, *_a, **_k):
        asked.append(argv)
        return toolcapture.ToolRun(argv, 0, toolcapture.ToolOutput())

    monkeypatch.setattr(toolcapture, "run", run)
    monkeypatch.setattr(encode, "log", lambda *_a, **_k: None)

    def mux(cuts, audio_profile="opus"):
        multicut.write_skeleton(source, cuts)
        settings = rules.Settings(
            input_dir=str(source.parent), output_dir=str(tmp_path / "out"),
            script_dir="", audio_profile=audio_profile)
        assert encode.mux_final("film.mkv", str(chunks), settings,
                                str(tmp_path / "out" / "film.mkv")) == 0
        return asked.pop(), str(chunks), str(source)

    return mux


@pytest.mark.fs
class TestTheConversionsMux:

    def test_the_encoded_audio_stands_in_for_the_sources(self, conversion):
        argv, chunks, source = conversion(multicut.CUTS)
        assert argv[0] == "mkvmerge"
        video = argv.index(os.path.join(chunks, "video.mkv"))
        assert "--no-chapters" in argv[:video]
        assert argv[video + 1:] == [
            "--no-chapters", "--no-global-tags",
            os.path.join(chunks, "audio00.mka"),
            "--no-chapters", "--no-global-tags",
            os.path.join(chunks, "audio01.mka"),
            "--no-audio", "--no-video", source]

    def test_audio_passed_through_comes_from_the_source(self, conversion):
        argv, chunks, source = conversion(multicut.CUTS, "passthrough")
        video = argv.index(os.path.join(chunks, "video.mkv"))
        assert argv[video + 1:] == ["--no-video", source]

    @pytest.mark.parametrize("cuts", [
        (), multicut.CUTS[:1], multicut.UNORDERED])
    def test_any_other_file_is_muxed_by_ffmpeg(self, conversion, cuts):
        assert conversion(cuts)[0][0] == "ffmpeg"

    @pytest.mark.parametrize("cuts, failed", [
        (multicut.CUTS, 1), (multicut.UNORDERED, 0)])
    def test_only_several_cuts_are_refused_without_mkvmerge(
            self, tmp_path, monkeypatch, cuts, failed):
        multicut.write_skeleton(tmp_path / "film.mkv", cuts)
        run = convert_run.Run(rules.Settings(
            input_dir=str(tmp_path), output_dir=str(tmp_path / "out"),
            script_dir="", chunk_root=str(tmp_path / "chunks")))
        monkeypatch.setattr(convert_run.probes, "_has_tool",
                            lambda name: name != "mkvmerge")
        monkeypatch.setattr(convert_run.videosource, "_media_duration",
                            lambda _path: 15.0)
        monkeypatch.setattr(convert_run.videosource, "_video_duration",
                            lambda *_a: 15.0)

        class Reached(Exception):
            """Past the refusal, on to what every file is asked."""

        def on(*_a):
            raise Reached
        monkeypatch.setattr(convert_run.videosource, "video_dimensions", on)
        if failed:
            assert run.prepare("film.mkv") is None
        else:
            with pytest.raises(Reached):
                run.prepare("film.mkv")
        assert run.failed == failed


def _has_svt():
    if shutil.which("ffmpeg") is None:
        return False
    return " libsvtav1 " in subprocess.run(
        ["ffmpeg", "-hide_banner", "-encoders"], capture_output=True,
        text=True).stdout


@pytest.mark.media
@pytest.mark.skipif(not _has_svt() or shutil.which("mkvmerge") is None,
                    reason="needs ffmpeg with libsvtav1, and mkvmerge")
@pytest.mark.parametrize("options", [(), ("-k",)])
def test_a_converted_film_keeps_its_cuts(tmp_path, options):
    source = multicut.build(tmp_path / "in" / "film.mkv")
    done = subprocess.run(
        [sys.executable, "-m", "medialib.cli.convert_video_run", *options,
         "-p", "av1Fast", "-g", "off", str(tmp_path / "in"),
         str(tmp_path / "out")],
        capture_output=True, text=True, stdin=subprocess.DEVNULL,
        cwd=os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(rules.__file__)))))
    assert done.returncode == 0, done.stderr
    output = str(tmp_path / "out" / "film.mkv")
    assert editionchapters.several(output) == editionchapters.several(source)
    assert b"<EditionUID>2</EditionUID>" in subprocess.run(
        ["mkvextract", output, "tags", "-"], check=True,
        capture_output=True).stdout

    def tracks(path):
        return [(track["type"], track["properties"].get("language"),
                 track["properties"].get("track_name"))
                for track in json.loads(subprocess.run(
                    ["mkvmerge", "-J", path], check=True,
                    capture_output=True).stdout)["tracks"]]

    assert tracks(output) == tracks(source)


@pytest.mark.media
@pytest.mark.skipif(any(shutil.which(tool) is None for tool in
                        ("ffmpeg", "ffprobe", "mkvmerge", "mkvextract",
                         "mkvpropedit", "mediainfo")),
                    reason="needs ffmpeg, mkvtoolnix and mediainfo")
def test_two_plain_lists_of_chapters_make_an_ordinary_film(tmp_path,
                                                           monkeypatch):
    """What mkvmerge makes of two files that both have chapters is measured by
    its whole length and every chapter ffprobe reports, and may be written
    to."""
    film = multicut.build(tmp_path / "in" / "film.mkv", multicut.UNORDERED)
    assert len(editionchapters.editions(film)) == 2

    def read():
        out = tmp_path / "rows.txt"
        chapters.extract_chapters(film, str(out))
        return (find_covers.length_and_chapters(film),
                vars(ingest_extras.probe(film)),
                censusmedia.census_video_row(film),
                chapterdb.existing_chapters(film),
                plexcompare.read_profile(film),
                durationcheck.running_time([film]),
                out.read_text())

    found = read()
    assert found[0] == (pytest.approx(15.0, abs=0.1), 4)
    with monkeypatch.context() as patched:
        patched.setattr(editionchapters, "editions", lambda _path: ())
        assert read() == found

    one = chapterdb.ChapterSet("1", "Nordwind", "Blu-Ray", "eng", 5, 15.0,
                               ((0.0, "One"), (5.0, "Two")))
    again = str(shutil.copy(film, tmp_path / "again.mkv"))
    assert chapterdb.write_chapters(film, one)
    assert chapterdb.existing_chapters(film).names == ("One", "Two")
    assert chapters.write_chapters(
        again, ["CHAPTER01=00:00:00.000", "CHAPTER01NAME=One",
                "CHAPTER02=00:00:05.000", "CHAPTER02NAME=Two"],
        str(tmp_path)) == 0
    assert chapterdb.existing_chapters(again).names == ("One", "Two")


@pytest.mark.media
@pytest.mark.skipif(any(shutil.which(tool) is None for tool in
                        ("ffmpeg", "ffprobe", "mkvmerge", "mkvextract",
                         "mkvpropedit")),
                    reason="needs ffmpeg and mkvtoolnix")
@pytest.mark.parametrize("odd", [b"Har\xffour", b"Har\x01our"],
                         ids=["not UTF-8", "a control character"])
def test_an_odd_chapter_title_stops_no_command(tmp_path, odd):
    """mkvextract prints such a title as it is, which is not XML."""
    film = multicut.build(tmp_path / "in" / "film.mkv", multicut.CUTS[:1])
    with open(film, "rb") as handle:
        content = handle.read()
    assert b"Harbour" in content
    with open(film, "wb") as handle:
        handle.write(content.replace(b"Harbour", odd))

    assert joinphase.mismatch([film, film])[0] == ""
    assert convertphase.backup_is_whole(film, film) == ""
    again = str(shutil.copy(film, tmp_path / "again.mkv"))
    assert chapterdb.write_chapters(film, chapterdb.ChapterSet(
        "1", "Nordwind", "Blu-Ray", "eng", 5, 15.0,
        ((0.0, "One"), (5.0, "Two"))))
    assert chapters.write_chapters(
        again, ["CHAPTER01=00:00:00.000", "CHAPTER01NAME=One",
                "CHAPTER02=00:00:05.000", "CHAPTER02NAME=Two"],
        str(tmp_path)) == 0
