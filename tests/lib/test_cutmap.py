"""Tests for medialib.lib.cutmap: the map of two cuts, from films made up of
random shots, so every frame's place is known."""

from __future__ import annotations

import pytest

from medialib.lib import cutmap

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

pytestmark = pytest.mark.skipif(np is None, reason="numpy measures the films")

FPS = 24000 / 1001


def _scene(number, seconds, sound=None):
    """Shots of about three seconds, each a random picture that drifts, and a
    loudness of its own."""
    rng = np.random.default_rng(number)
    count = round(seconds * FPS)
    size = cutmap.WIDTH * cutmap.HEIGHT
    frames = np.empty((count, size), np.float32)
    at = 0
    while at < count:
        length = min(count - at, int(rng.integers(40, 100)))
        start, drift = rng.normal(110, 40, size), rng.normal(0, 25, size)
        frames[at:at + length] = start + drift * np.linspace(0, 1, length)[:, None]
        at += length
    loud = np.random.default_rng(number if sound is None else sound)
    steps = round(count / FPS * cutmap.SOUND_RATE)
    return frames, np.repeat(loud.normal(0, 1.5, steps // 20 + 1), 20)[:steps]


def _film(name, *scenes, noise=0, dim=1.0, fps=FPS, sound=True):
    frames = np.concatenate([scene[0] for scene in scenes])
    frames = frames * dim + np.random.default_rng(99).normal(0, noise, frames.shape)
    loudness = np.concatenate([scene[1] for scene in scenes]).astype(np.float32)
    # Matroska keeps whole milliseconds.
    times = np.round(np.arange(len(frames)) / fps, 3)
    return cutmap.Film(name, frames.clip(0, 255).astype(np.uint8), times,
                       loudness if sound else None)


A, B, C, D = (_scene(number, seconds) if np else None for number, seconds in
              ((1, 80), (2, 25), (3, 90), (4, 60)))


def _frames(spans):
    return [(span.first, span.end) for span in spans]


def _n(*scenes):
    return sum(len(scene[0]) for scene in scenes)


def test_a_scene_left_out():
    found = cutmap.mapped(_film("short", A, C), _film("long", A, B, C))
    assert (found.backbone, found.other) == ("long", "short")
    assert _frames(found.only_backbone) == [(_n(A), _n(A, B))]
    assert found.only_other == () and found.insert
    assert _frames(part.other for part in found.shared) == [(0, _n(A)), (_n(A), _n(A, C))]
    assert found.evidence == ("sound", "picture")
    assert found.only_backbone[0].start == pytest.approx(_n(A) / FPS, abs=0.001)


def test_each_with_a_scene_of_its_own():
    own = _scene(5, 12)
    found = cutmap.mapped(_film("long", A, B, C, D), _film("short", A, C, own, D))
    assert _frames(found.only_backbone) == [(_n(A), _n(A, B))]
    assert _frames(found.only_other) == [(_n(A, C), _n(A, C, own))]
    assert not found.insert


@pytest.mark.parametrize("sound", [None, 2])
def test_a_scene_swapped_for_one_as_long(sound):
    """With a sound of its own, and with the same sound under another picture."""
    found = cutmap.mapped(_film("one", A, B, C), _film("two", A, _scene(6, 25, sound), C))
    assert _frames(found.only_backbone) == _frames(found.only_other) \
        == [(_n(A), _n(A, B))]


def test_another_master_of_the_same_film():
    found = cutmap.mapped(_film("long", A, B, C, noise=6),
                          _film("short", A, C, noise=9, dim=0.7))
    assert _frames(found.only_backbone) == [(_n(A), _n(A, B))] and found.insert


def test_other_logos_and_credits():
    logo, credits_, theirs = _scene(7, 6), _scene(8, 30), _scene(9, 22)
    found = cutmap.mapped(_film("long", logo, A, C, D, credits_), _film("short", A, C, D, theirs))
    assert _frames(found.only_backbone) == [
        (0, _n(logo)), (_n(logo, A, C, D), _n(logo, A, C, D, credits_))]
    assert _frames(found.only_other) == [(_n(A, C, D), _n(A, C, D, theirs))]


@pytest.mark.parametrize("sound", ["none", "another language"])
def test_the_picture_does_alone(sound):
    dubbed = [(scene[0], _scene(20 + at, len(scene[0]) / FPS)[1])
              for at, scene in enumerate((A, C))]
    found = cutmap.mapped(_film("long", A, B, C),
                          _film("short", *dubbed, sound=sound != "none"))
    assert _frames(found.only_backbone) == [(_n(A), _n(A, B))]
    assert found.evidence == ("picture",)


def test_a_join_in_black_goes_where_the_picture_changes():
    """Black before and after the scene left out: any of its frames fits."""
    black = (np.full((20, cutmap.WIDTH * cutmap.HEIGHT), 16, np.float32),
             np.full(83, -8.0))
    found = cutmap.mapped(_film("long", A, black, B, black, C), _film("short", A, black, C))
    assert found.insert and found.only_backbone[0].frames == _n(black, B)
    assert _n(A) <= found.only_backbone[0].first <= _n(A, black)


def test_another_speed_is_no_map():
    film = _film("one", A, B, C)
    faster = film._replace(
        times=np.round(np.arange(len(film.frames)) / 25, 3),
        loudness=np.interp(np.arange(0, len(film.loudness) - 1, 25 / FPS),
                           np.arange(len(film.loudness)), film.loudness))
    with pytest.raises(cutmap.NoMapError, match="different speeds"):
        cutmap.mapped(film, faster)


def test_another_film_is_no_map():
    with pytest.raises(cutmap.NoMapError, match="only .* shorter"):
        cutmap.mapped(_film("one", A, B, C), _film("two", A, D, _scene(10, 50)))


@pytest.mark.pure
def test_a_dark_scene_treated_otherwise_is_no_other_scene():
    """Alike enough for a dark scene between two cuts, and not for a bright one."""
    np = pytest.importorskip("numpy")
    alike = np.full(300, 0.95, np.float32)
    alike[100:200] = 0.7
    change = np.zeros(300, np.float32)
    change[[100, 200]] = 0.9
    apart = [(0, 100), (200, 300)]
    for dark, stretches in ((True, [(0, 300)]), (False, apart)):
        assert cutmap._without_dips(apart, alike, change, change,
                                    np.full(300, dark), cutmap.FLOOR) == stretches
