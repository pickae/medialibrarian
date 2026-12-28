"""Tier D for a better soundtrack taken from the library's copy of a film: that
in the improved copy, as real tools write it, the added track is in sync, named
and flagged as it should be, and that a second look finds nothing left to add.

The two copies hold one recording, the library's with a longer logo in front of
the film. Only the media server is stood in for."""

from __future__ import annotations

import json
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from medialib.cli import ingest_movies_carry as carryphase
from medialib.cli import ingest_movies_convert as convertphase
from medialib.cli import ingest_movies_plex as plexphase
from medialib.cli import ingest_movies_run as run
from medialib.lib import bettersound, plexcompare

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

pytestmark = [
    pytest.mark.media,
    pytest.mark.skipif(
        any(shutil.which(tool) is None for tool in
            ("ffmpeg", "ffprobe", "mediainfo", "mkvmerge")),
        reason="tier D needs the real remux pipeline end to end"),
    pytest.mark.skipif(np is None, reason="numpy measures the offset"),
]

SECONDS, LOGO, RATE = 240, 2.52, 48000


def _run(argv, **kwargs):
    return subprocess.run([str(word) for word in argv], check=True,
                          capture_output=True, **kwargs).stdout


def _recording(seed):
    """Noise that swells and fades at random, as speech does."""
    dice = np.random.default_rng(seed)
    count = SECONDS * RATE
    level = np.interp(np.arange(count) / RATE, np.arange(0, SECONDS + 1, 0.2),
                      dice.uniform(0, 0.4, (SECONDS + 1) * 5))
    return (dice.normal(0, 0.5, count) * level).clip(-1, 1).astype(np.float32)


def _film(dest, sounds):
    """A film with a picture and ``sounds``: (samples, silence in front in
    seconds, codec, channels, language, name). The German one is the default
    and flagged original."""
    dest.parent.mkdir(parents=True)
    argv = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
            "color=size=64x36:rate=5:duration=%d" % SECONDS]
    maps = ["-map", "0:v", "-c:v", "ffv1"]
    for index, (samples, silence, codec, channels, language, name) in \
            enumerate(sounds):
        raw = dest.parent / ("%d.raw" % index)
        front = np.zeros(round(silence * RATE), np.float32)
        np.concatenate((front, samples)).tofile(raw)
        argv += ["-f", "f32le", "-ar", RATE, "-ac", 1, "-i", raw]
        maps += ["-map", "%d:a" % (index + 1), "-c:a:%d" % index, codec,
                 "-ac:a:%d" % index, channels,
                 "-metadata:s:a:%d" % index, "language=" + language,
                 "-metadata:s:a:%d" % index, "title=" + name,
                 "-disposition:a:%d" % index,
                 "default+original" if language == "ger" else "0"]
    _run(argv + maps + [dest])
    for raw in dest.parent.glob("*.raw"):
        raw.unlink()
    return dest


@pytest.fixture(scope="module")
def improved(tmp_path_factory):
    work = tmp_path_factory.mktemp("bettersound")
    english, french, german = _recording(1), _recording(2), _recording(4)
    movie = _film(work / "in" / "Film (2006)" / "Film (2006).mkv", [
        (english, 0, "aac", 2, "eng", "Stereo"),
        (german, 0, "ac3", 6, "ger", "German"),
        (french, 0, "ac3", 6, "fre", "French"),
        (_recording(3), 0, "ac3", 2, "eng", "Commentary with the director")])
    library = _film(work / "lib" / "Film (2006)" / "Film (2006).mkv", [
        (english, LOGO, "eac3", 6, "eng", "Surround"),
        (german, LOGO, "eac3", 6, "ger", "German, better"),
        # Behind the rest of its own file.
        (french, LOGO + 0.3, "aac", 6, "fre", "French 5.1")])
    # As some files do, the library's starts later than at zero.
    shifted = library.with_name("shifted.mkv")
    _run(["mkvmerge", "-q", "-o", shifted, "--sync", "-1:83", library])
    shifted.replace(library)
    before = library.read_bytes()
    (work / "ram").mkdir()
    said: list = []
    state = run.Run(ram_root=str(work / "ram"), keep_languages=("en", "fr", "de"))
    copy = SimpleNamespace(files=(str(library),), edition="")
    state.carry = carry = carryphase.LibraryCarry(
        str(work / "in"), lambda: [str(movie)], None, said.append,
        str(work / "ram"), read_library=lambda _server: (),
        found_in=lambda *_asked: [copy])
    carry.start()
    carry.settle(state.carry_keeps, state.carry_names, whisper=False)
    carry.finish()
    state.improve_main_movie(str(movie))
    assert library.read_bytes() == before
    return SimpleNamespace(movie=str(movie), library=str(library), said=said)


def _audio_tracks(path):
    found = json.loads(_run(["mkvmerge", "-J", path]))["tracks"]
    return [track["properties"] for track in found if track["type"] == "audio"]


def test_the_better_tracks_are_beside_the_films_own(improved):
    tracks = _audio_tracks(improved.movie)
    assert [(track["track_name"], track["language"]) for track in tracks] == [
        ("Stereo", "eng"), ("German, better", "ger"), ("French", "fre"),
        ("Surround", "eng"), ("French 5.1", "fre"),
        ("Commentary with the director", "eng")], improved.said
    assert [track["default_track"] for track in tracks] == [
        False, True, False, False, False, False]
    assert [bool(track.get("flag_original")) for track in tracks] == [
        False, True, False, False, False, False]
    assert tracks[1]["codec_id"] == "A_EAC3"


def test_the_replaced_track_is_named_before_the_original_goes(improved):
    assert convertphase.replaced_soundtracks(
        improved.movie, improved.movie.replace(".mkv", " - old.mkv"),
        ("en", "fr", "de")) == ['the ger soundtrack "German" (AC3, 6 channels)']


def test_the_track_in_its_place_is_in_sync_with_the_one_it_replaced(improved):
    old, new = (plexcompare.read_profile(improved.movie.replace(".mkv", end))
                for end in (" - old.mkv", ".mkv"))
    assert old is not None and new is not None
    offset = plexcompare.measure_offset(old, new, (old.audio[1], new.audio[1]))
    assert offset.same_recording
    assert max(abs(ms) for ms in offset.measured) < 30


@pytest.mark.parametrize("own, added", [(0, 3), (2, 4)])
def test_an_added_track_is_in_sync_with_the_films_own(improved, own, added):
    """By its own language's soundtracks: the French one is further behind than
    the English one the two files are put in step by."""
    for start in (20, 120, 200):
        needle, haystack = (
            np.frombuffer(_run(
                ["ffmpeg", "-v", "error", "-i", improved.movie, "-ss", at, "-t",
                 length, "-map", "0:a:%d" % stream, "-ac", 1, "-ar", 8000,
                 "-f", "f32le", "-"]), np.float32).astype(float)
            for stream, at, length in ((own, start, 4), (added, start - 1, 6)))
        lag, score = plexcompare.best_lag(needle, haystack)
        assert score > 0.5
        assert abs(lag / 8000 - 1) < 0.03


def test_nothing_is_left_to_add(improved):
    new, old = (plexcompare.read_profile(path)
                for path in (improved.movie, improved.library))
    assert new is not None and old is not None
    sound = plexphase.Soundtracks(new, old, plexphase.timing_of(new, old))
    assert bettersound.decide(new.audio, old.audio, sound.same) == []
