"""-wO multicut where the shorter cut has scenes of its own: they are put behind the
film, copied where they fit it and encoded where they do not, and both cuts play."""

from __future__ import annotations

import json
import os
import shutil
import subprocess

import pytest

from medialib.cli import ingest_movies_multicut as phase
from medialib.lib import editionchapters, ownscenes
from tests.cli.test_convert_video_chunks_media import _convert
from tests.cli.test_ingest_movies_multicut_media import FILM, FPS, RATE, A, B, C, _encoded, _scene
from tests.cli.test_ingest_movies_multicut_write_media import _run, _state

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

pytestmark = [pytest.mark.media, pytest.mark.skipif(
    np is None or not all(map(shutil.which, (
        "ffmpeg", "mkvmerge", "mkvextract", "mkvpropedit", "mediainfo"))),
    reason="needs numpy, ffmpeg, mkvtoolnix and mediainfo")]

LONG, SHORT = FILM + " {edition-Extended}.mkv", FILM + ".mkv"
MADE = FILM + " {edition-Multi-Cut}.mkv"
OWN, LAST = (_scene(number, seconds) if np else None for number, seconds in ((21, 6), (22, 5)))

H264 = ("-vf", "scale=640:360:flags=neighbor", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-preset", "veryfast")
HEVC = ("-vf", "scale=640:360:flags=neighbor", "-c:v", "libx265", "-pix_fmt",
        "yuv420p10le", "-preset", "ultrafast", "-x265-params", "log-level=error")
AV1 = ("-vf", "scale=640:360:flags=neighbor", "-c:v", "libsvtav1", "-pix_fmt",
       "yuv420p10le", "-preset", "11")
BARRED = ("-vf", "scale=720:404:flags=neighbor,pad=720:480:0:38:black", "-c:v",
          "mpeg2video", "-q:v", "3", "-pix_fmt", "yuv420p")


def _titled(path, lines):
    """Text subtitles put into the file: (second, words)."""
    said = "".join("%d\n00:%02d:%02d,000 --> 00:%02d:%02d,000\n%s\n\n" % (
        number, at // 60, at % 60, (at + 2) // 60, (at + 2) % 60, words)
        for number, (at, words) in enumerate(lines, 1))
    written, whole = str(path) + ".srt", str(path) + ".whole.mkv"
    with open(written, "w", encoding="utf-8") as out:
        out.write(said)
    subprocess.run(["mkvmerge", "-q", "-o", whole, str(path), "--language", "0:eng",
                    written], check=True)
    os.replace(whole, path)
    os.remove(written)


def _made_folder(tmp_path, long_video, short_video):
    """The shorter cut lacks one scene, and has one of its own in the middle and
    another at the end."""
    film = tmp_path / "films" / FILM
    film.mkdir(parents=True)
    _encoded(film / LONG, (A, B, C), *long_video)
    _encoded(film / SHORT, (A, OWN, C, LAST), *short_video)
    _titled(film / LONG, ((5, "Harbour"), (70, "Storm")))
    _titled(film / SHORT, ((5, "Harbour"), (47, "Only here")))
    return tmp_path / "films"


def _frames(path):
    return ownscenes._grey(["-i", str(path)])


@pytest.mark.parametrize("long_video,short_video,way", [
    (H264, (*H264, "-crf", "18", "-g", "60", "-refs", "2"), "copied as it is"),
    (HEVC, (*HEVC, "-crf", "20"), "copied as it is"),
    (AV1, H264, "encoded anew: codec and bit depth differ"),
    (H264, BARRED, "encoded anew: codec and size differ"),
    (HEVC, BARRED, "encoded anew: codec and size and bit depth differ")],
    ids=["h264", "hevc", "av1", "h264-barred", "hevc-barred"])
def test_both_cuts_play(tmp_path, long_video, short_video, way):
    folder = _made_folder(tmp_path, long_video, short_video)
    before = _state(folder)
    status, said = _run(folder, tmp_path)
    assert status == 0, said
    assert said.count(way) == 2 and "written: " + MADE in said, said
    after = _state(folder)
    assert {name: after[name] for name in before} == before
    assert set(after) == {*before, MADE}

    made = folder / FILM / MADE
    extended, shorter = editionchapters.editions(str(made))
    assert extended.seconds == pytest.approx(110, abs=0.1)
    assert shorter.seconds == pytest.approx(106, abs=0.1)
    # The film's own frames are the ones it had. Read straight through, which no player
    # does, its last ones can come out between the first of the scene behind them.
    film = _frames(folder / FILM / LONG)[:-4]
    assert np.abs(_frames(made)[:len(film)] - film).max() == 0

    tracks = json.loads(subprocess.run(
        ["mkvmerge", "-J", str(made)], capture_output=True, text=True,
        check=True).stdout)["tracks"]
    assert [track["type"] for track in tracks][:3] == ["video", "audio", "subtitles"]
    assert tracks[1]["properties"]["codec_id"] == "A_AC3"
    assert tracks[1]["properties"]["language"] == "eng"
    # What is said in the added scene is where that is in the file.
    text = tmp_path / "said.srt"
    subprocess.run(["mkvextract", "-q", str(made), "tracks", "2:%s" % text], check=True)
    assert text.read_text(encoding="utf-8").count("Only here") == 1
    own = [atom for atom in shorter.chapters if atom.start > 110 - 0.1]
    assert len(own) == 2


def test_only_a_scene_left_out_is_written_where_the_setting_says_insert(tmp_path):
    folder = _made_folder(tmp_path, H264, H264)
    before = _state(folder)
    said: list[str] = []
    phase.report(str(folder), "films", str(tmp_path), said.append, library=False,
                 write=True, own_scenes=False)
    assert _state(folder) == before
    assert any("own scenes added after the end" in line for line in said)


def test_a_scene_that_cannot_be_encoded_leaves_everything_as_it_was(tmp_path, monkeypatch):
    folder = _made_folder(tmp_path, H264, BARRED)
    before = _state(folder)
    monkeypatch.setitem(ownscenes.CODECS, "h264", ("-c:v", "no-such-encoder"))
    said: list[str] = []
    phase.report(str(folder), "films", str(tmp_path), said.append, library=False,
                 write=True)
    assert any("not written: the shorter cut's own scenes could not be added" in line
               for line in said), said
    assert _state(folder) == before
    assert RATE and FPS


def test_a_converted_copy_takes_the_place_of_an_interlaced_cut(tmp_path):
    folder = _made_folder(tmp_path, H264, H264)
    film = folder / FILM
    copy = film / (FILM + " {edition-Extended AV1}.mkv")
    os.replace(film / LONG, copy)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-i", str(copy), "-map", "0", "-c", "copy",
         "-c:v", "mpeg2video", "-q:v", "3", "-flags", "+ildct+ilme", "-vf", "setfield=tff",
         str(film / LONG)], check=True)
    before = _state(folder)
    said = _run(folder, tmp_path)[1]
    assert "its converted copy takes its place" in said, said
    assert "written: " + MADE in said, said
    assert {name: kept for name, kept in _state(folder).items() if name != MADE} == before
    assert [edition.name for edition in editionchapters.several(str(film / MADE))] \
        == ["Extended", "Shorter cut"]


@pytest.mark.parametrize("profile", ["x265Fast", "av1Fast"])
def test_a_converted_file_still_plays_both_cuts(tmp_path, monkeypatch, profile):
    folder = _made_folder(tmp_path, H264, H264)
    film = folder / FILM
    asked = []
    wrong = phase._wrong
    monkeypatch.setattr(phase, "_wrong", lambda *given: asked.append(given) or wrong(*given))
    monkeypatch.setattr(phase.commands, "logs_file",
                        lambda _dir, name: str(tmp_path / os.path.basename(name)))
    said = []
    phase.report(str(folder), "films", str(tmp_path), said.append, library=False, write=True)
    assert asked, said
    (tmp_path / "in").mkdir()
    os.replace(film / MADE, tmp_path / "in" / "film.mkv")
    _code, printed = _convert(tmp_path, "-k", "-p", profile)
    assert "Files converted: 1" in " ".join(printed.split()), printed
    assert wrong(str(tmp_path / "out" / "film.mkv"), *asked[0][1:]) == []
