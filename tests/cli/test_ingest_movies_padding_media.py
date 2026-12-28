"""Tier D for a film that has scenes the library's cut lacks: that the tracks taken from
it are filled there with the film's own sound, in sync and marked, that the mark and the
name outlive a tag refresh, and that a complete track replaces a filled one.

The film has a scene of its own in the middle and lacks one the library's cut has.
Only the media server is stood in for."""

from __future__ import annotations

import json
import shutil
from types import SimpleNamespace

import pytest

from medialib.cli import ingest_movies_carry as carryphase
from medialib.cli import ingest_movies_mux as mux
from medialib.cli import ingest_movies_run as run
from medialib.lib import audiotracks, plexcompare
from tests.cli.test_ingest_movies_across_cuts_media import RATE, _film, _heard
from tests.cli.test_ingest_movies_better_sound_media import _audio_tracks, _run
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

# The film is A, OWN, C, D; the library's cut A, C, B, D.
A, OWN, B, C, D = (_scene(number, seconds) if np else None for number, seconds in
                   ((1, 40), (2, 15), (3, 12), (4, 45), (5, 30)))
SPOKEN = [_scene(20 + at, 127)[1] for at in range(3)] if np else []


def _improve(work, movie, library, edition, across_cuts):
    (work / "ram").mkdir(exist_ok=True)
    said: list = []
    state = run.Run(ram_root=str(work / "ram"), keep_languages=("en", "fr", "de"))
    copy = SimpleNamespace(files=(str(library),), edition=edition)
    state.carry = carry = carryphase.LibraryCarry(
        str(movie.parent.parent), lambda: [str(movie)], None, said.append,
        str(work / "ram"), read_library=lambda _server: (),
        found_in=lambda *_asked: [copy], across_cuts=across_cuts)
    carry.start()
    carry.settle(state.carry_keeps, state.carry_names, whisper=False)
    carry.finish()
    state.improve_main_movie(str(movie))
    return said


@pytest.fixture(scope="module")
def filled(tmp_path_factory):
    work = tmp_path_factory.mktemp("padding")
    movie = _film(work / "in" / "Film (2006)" / "Film (2006).mkv", (A, OWN, C, D))
    library = _film(
        work / "lib" / "Film (2006)" / "Film (2006) {edition-Theatrical}.mkv",
        (A, C, B, D), [(SPOKEN[0], "ac3", "eng", "Commentary with the director"),
                       (SPOKEN[1], "flac", "ger", "German"),
                       (SPOKEN[2], "aac", "fre", "French")])
    before = library.read_bytes()
    said = _improve(work, movie, library, "Theatrical", "padding")
    assert library.read_bytes() == before
    return SimpleNamespace(work=work, movie=movie, said=said)


NAMES = [("", "eng", True), ("French (Theatrical Cut, padded)", "fre", False),
         ("German (Theatrical Cut, padded)", "ger", False),
         ("Commentary with the director (Theatrical Cut, padded)", "eng", False)]


def _named(movie):
    return [(track.get("track_name", ""), track["language"], track["default_track"])
            for track in _audio_tracks(movie)]


def test_the_tracks_say_they_are_filled(filled):
    assert _named(filled.movie) == NAMES, filled.said
    streams = json.loads(_run(["ffprobe", "-v", "error", "-of", "json", "-show_streams",
                               "-select_streams", "a", filled.movie]))["streams"]
    assert audiotracks.PADDED_TAG not in streams[0]["tags"]
    for stream in streams[1:]:
        assert stream["tags"][audiotracks.PADDED_TAG].startswith("eng 0:00:40.")
    profile = plexcompare.read_profile(str(filled.movie))
    assert profile is not None
    assert [track.padded for track in (*profile.audio, *profile.commentaries)] == [
        False, True, True, True]


@pytest.mark.parametrize("stream,source", [(1, 2), (2, 1), (3, 0)])
def test_each_has_its_own_sound_and_in_the_gap_the_films(filled, stream, source):
    own = np.concatenate([scene[1] for scene in (A, OWN, C, D)])
    for at, samples, there in (
            (5, SPOKEN[source], 5), (37, SPOKEN[source], 37), (41, own, 41),
            (52, own, 52), (56, SPOKEN[source], 41), (97, SPOKEN[source], 82),
            (101, SPOKEN[source], 98), (125, SPOKEN[source], 122)):
        needle = samples[there * RATE:(there + 2) * RATE].reshape(-1, 6).mean(1)
        lag, score = plexcompare.best_lag(needle, _heard(filled.movie, stream, at - 0.5, 3))
        assert score > 0.4 and abs(lag / 8000 - 0.5) < 0.03, at


def test_the_mark_outlives_a_tag_refresh_and_a_new_name(filled, tmp_path):
    copy = tmp_path / "Film (2006).mkv"
    shutil.copy(filled.movie, copy)
    mux.refresh_tags(str(copy))
    assert _named(copy) == NAMES
    _run(["mkvpropedit", "-q", copy, "--edit", "track:a3", "--set", "name=German"])
    profile = plexcompare.read_profile(str(copy))
    assert profile is not None and profile.audio[2].padded


def test_a_complete_track_replaces_the_filled_one(filled, tmp_path):
    folder = tmp_path / "in" / "Film (2006)"
    folder.mkdir(parents=True)
    movie = folder / "Film (2006).mkv"
    shutil.copy(filled.movie, movie)
    library = _film(tmp_path / "lib" / "Film (2006)" / "Film (2006).mkv", (A, OWN, C, D),
                    [(_scene(30, 130)[1], "ac3", "ger", "German, complete")])
    said = _improve(tmp_path, movie, library, "", "")
    assert _named(movie) == [NAMES[0], NAMES[1], ("German, complete", "ger", False),
                             NAMES[3]], said
