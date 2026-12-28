"""Tier D for what a film takes from another cut of itself in the library: that the
tracks real tools cut and join are in sync all along the film, that the chapters and
the transcript moved with them, and that the library's file is not touched.

The library has the extended cut, with one scene more in the middle. Only the media
server is stood in for."""

from __future__ import annotations

import shutil
from types import SimpleNamespace

import pytest

from medialib.cli import ingest_movies_carry as carryphase
from medialib.cli import ingest_movies_run as run
from medialib.lib import chapterdb, plexcompare
from tests.cli.test_ingest_movies_better_sound_media import (
    _audio_tracks,
    _run,
)
from tests.cli.test_ingest_movies_multicut_media import _scene

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

pytestmark = [
    pytest.mark.media,
    pytest.mark.skipif(np is None, reason="numpy measures the films"),
    pytest.mark.skipif(
        any(shutil.which(tool) is None for tool in
            ("ffmpeg", "ffprobe", "mediainfo", "mkvmerge", "mkvpropedit", "mkvextract")),
        reason="tier D needs the real remux pipeline end to end")]

RATE = 48000
A, B, C = (_scene(number, seconds) if np else None
           for number, seconds in ((1, 45), (2, 15), (3, 50)))
# What the library's other tracks hold, as long as its cut.
SPOKEN = [_scene(10 + at, 110)[1] for at in range(3)] if np else []
SRT = ("1\n00:00:20,000 --> 00:00:22,000\nBefore the scene\n\n"
       "2\n00:00:50,000 --> 00:00:52,000\nAbout the scene\n\n"
       "3\n00:01:20,000 --> 00:01:22,000\nAfter the scene\n\n")
CHAPTERS = (";FFMETADATA1\n" + "".join(
    "[CHAPTER]\nTIMEBASE=1/1\nSTART=%d\nEND=%d\ntitle=%s\n" % part for part in (
        (0, 30, "The harbour"), (30, 60, "The storm"), (60, 110, "The way home"))))


def _film(dest, scenes, others=(), chapters=""):
    """A film of ``scenes`` with its own English sound and ``others``: (samples,
    codec, language, name)."""
    dest.parent.mkdir(parents=True)
    picture = dest.with_suffix(".gray")
    np.concatenate([scene[0] for scene in scenes]).tofile(picture)
    argv = ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s", "16x9",
            "-r", 24, "-i", picture]
    maps = ["-map", "0:v", "-vf", "scale=320:180:flags=neighbor", "-c:v", "libx264",
            "-pix_fmt", "yuv420p"]
    own = (np.concatenate([scene[1] for scene in scenes]), "ac3", "eng", "")
    for at, (samples, codec, language, name) in enumerate((own, *others)):
        raw = dest.with_suffix(".%d.raw" % at)
        samples.tofile(raw)
        argv += ["-f", "f32le", "-ar", RATE, "-ac", 1, "-i", raw]
        maps += ["-map", "%d:a" % (at + 1), "-c:a:%d" % at, codec, "-ac:a:%d" % at, 2,
                 "-metadata:s:a:%d" % at, "language=" + language,
                 "-metadata:s:a:%d" % at, "title=" + name,
                 "-disposition:a:%d" % at, "0" if at else "default"]
    if chapters:
        listed = dest.with_suffix(".txt")
        listed.write_text(chapters)
        argv += ["-f", "ffmetadata", "-i", listed]
        maps += ["-map_chapters", len(others) + 2]
    _run([*argv, *maps, dest])
    for made in (*dest.parent.glob("*.raw"), *dest.parent.glob("*.gray"),
                 *dest.parent.glob("*.txt")):
        made.unlink()
    return dest


def _heard(movie, stream, start, seconds):
    """A stretch of an audio track, at 8 kHz."""
    return np.frombuffer(_run(
        ["ffmpeg", "-v", "error", "-i", movie, "-ss", start, "-t", seconds, "-map",
         "0:a:%d" % stream, "-ac", 1, "-ar", 8000, "-f", "f32le", "-"]), np.float32)


@pytest.fixture(scope="module")
def improved(tmp_path_factory):
    work = tmp_path_factory.mktemp("acrosscuts")
    movie = _film(work / "in" / "Film (2006)" / "Film (2006).mkv", (A, C))
    name = "Film (2006) {edition-Extended}"
    library = _film(work / "lib" / "Film (2006)" / (name + ".mkv"), (A, B, C), [
        (SPOKEN[0], "ac3", "eng", "Commentary with the director"),
        (SPOKEN[1], "flac", "ger", "German"), (SPOKEN[2], "aac", "fre", "French")],
        CHAPTERS)
    beside = library.with_name(name + " 2 Commentary with the director.en.srt")
    beside.write_text(SRT)
    before = {path: path.read_bytes() for path in library.parent.iterdir()}
    (work / "ram").mkdir()
    said: list = []
    state = run.Run(ram_root=str(work / "ram"), keep_languages=("en", "fr", "de"))
    copy = SimpleNamespace(files=(str(library),), edition="Extended")
    state.carry = carry = carryphase.LibraryCarry(
        str(work / "in"), lambda: [str(movie)], None, said.append, str(work / "ram"),
        read_library=lambda _server: (), found_in=lambda *_asked: [copy],
        across_cuts="cutonly")
    carry.start()
    carry.settle(state.carry_keeps, state.carry_names, whisper=False)
    carry.finish()
    state.improve_main_movie(str(movie))
    assert {path: path.read_bytes() for path in library.parent.iterdir()} == before
    left = [path for path in (work / "ram").rglob("*.mka")]
    return SimpleNamespace(movie=movie, said=said, left=left)


def test_the_tracks_are_there_and_named_after_their_cut(improved):
    tracks = _audio_tracks(improved.movie)
    assert [(track.get("track_name", ""), track["language"], track["default_track"])
            for track in tracks] == [
        ("", "eng", True), ("French (Extended Cut)", "fre", False),
        ("German (Extended Cut)", "ger", False),
        ("Commentary with the director (Extended Cut)", "eng", False)], improved.said
    assert [track["codec_id"] for track in tracks] == [
        "A_AC3", "A_AAC", "A_OPUS", "A_AC3"]
    assert improved.left == []


@pytest.mark.parametrize("stream,source", [(1, 2), (2, 1), (3, 0)])
def test_each_is_in_sync_on_both_sides_of_the_cut(improved, stream, source):
    for at in (5, 42, 46, 80):
        there = at if at < 45 else at + 15
        needle = SPOKEN[source][there * RATE:(there + 2) * RATE].reshape(-1, 6).mean(1)
        lag, score = plexcompare.best_lag(
            needle, _heard(improved.movie, stream, at - 0.5, 3))
        assert score > 0.4 and abs(lag / 8000 - 0.5) < 0.03, at


def test_the_chapters_moved(improved):
    found = chapterdb.existing_chapters(str(improved.movie))
    assert found.names == ("The harbour", "The storm", "The way home")
    assert found.starts == pytest.approx((0, 30, 45), abs=0.01)


def test_the_transcript_moved(improved):
    written, = improved.movie.parent.glob("*.en.srt")
    assert "Extended Cut" in written.name
    text = written.read_text()
    assert "00:01:05,000 --> 00:01:07,000\nAfter the scene" in text
    assert "00:00:20,000" in text and "About the scene" not in text
