"""-O multicut on real files: two cuts of an invented film, encoded apart, with
another codec, size and black bars, and mapped to the frame."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

import pytest

from medialib.lib import cutmap

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

pytestmark = [pytest.mark.media, pytest.mark.skipif(
    np is None or not shutil.which("ffmpeg") or not shutil.which("mkvmerge")
    or not shutil.which("mediainfo"), reason="needs numpy, ffmpeg, mkvmerge and mediainfo")]

RATE = 48000
FPS = 24
FILM = "Harbour Tales (2020) {imdb-tt0000000}"


def _scene(number, seconds):
    """Shots of one to three seconds in blocks of grey, and noise that comes and
    goes."""
    rng = np.random.default_rng(number)
    count = seconds * FPS
    frames = np.empty((count, 9, 16), np.uint8)
    at = 0
    while at < count:
        length = min(count - at, int(rng.integers(FPS, 3 * FPS)))
        frames[at:at + length] = rng.integers(40, 230, (9, 16))
        at += length
    loud = np.repeat(rng.uniform(0.02, 0.9, seconds * 5), RATE // 5)
    return frames, (loud * rng.uniform(-1, 1, len(loud))).astype(np.float32)


def _encoded(path, scenes, *video):
    picture, sound = str(path) + ".gray", str(path) + ".f32"
    np.concatenate([scene[0] for scene in scenes]).tofile(picture)
    np.concatenate([scene[1] for scene in scenes]).tofile(sound)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-f", "rawvideo", "-pix_fmt", "gray",
         "-s", "16x9", "-r", str(FPS), "-i", picture, "-f", "f32le", "-ar", str(RATE),
         "-ac", "1", "-i", sound, *video, "-c:a", "ac3", "-b:a", "192k",
         "-metadata:s:a:0", "language=eng", str(path)], check=True)
    os.remove(picture)
    os.remove(sound)


A, B, C, OWN = (_scene(number, seconds) if np else None for number, seconds in
                ((1, 45), (2, 15), (3, 50), (4, 12)))


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    root = tmp_path_factory.mktemp("films")
    film = root / FILM
    film.mkdir()
    _encoded(film / (FILM + " {edition-Extended}.mkv"), (A, B, C), "-vf",
             "scale=640:360:flags=neighbor", "-c:v", "libx264", "-pix_fmt", "yuv420p")
    # Another master: darker, smaller, letterboxed and in another codec.
    _encoded(film / (FILM + ".mkv"), (A, OWN, C), "-vf",
             "scale=480:270:flags=neighbor,lutyuv=y=val*0.8+5,pad=480:360:0:45:black",
             "-c:v", "mpeg2video", "-q:v", "4", "-pix_fmt", "yuv420p")
    return root


def test_the_map_is_exact(folder):
    film = folder / FILM
    found = cutmap.cut_map(str(film / (FILM + ".mkv")),
                           str(film / (FILM + " {edition-Extended}.mkv")))
    assert found.backbone.endswith("{edition-Extended}.mkv")
    assert [(span.first, span.end) for span in found.only_backbone] == [(45 * FPS, 60 * FPS)]
    assert [(span.first, span.end) for span in found.only_other] == [(45 * FPS, 57 * FPS)]
    assert found.evidence == ("sound", "picture")


@pytest.mark.parametrize("shape,size", [
    # The wide picture cut out of the full one, and a narrow one that lost its sides.
    ("crop=640:272", (640, 272)), ("crop=480:360", (480, 360))])
def test_pictures_of_other_shapes(folder, tmp_path, shape, size):
    whole, part = str(tmp_path / "whole.mkv"), str(tmp_path / "part.mkv")
    for path, scenes, chain in ((whole, (A, B, C), ""), (part, (A, C), "," + shape)):
        _encoded(path, scenes, "-vf", "scale=640:360:flags=bilinear" + chain,
                 "-c:v", "libx264", "-pix_fmt", "yuv420p")
    assert cutmap.shapes(whole, part) == pytest.approx((size[0] / size[1], 640 / 360))
    found = cutmap.cut_map(whole, part)
    assert [(span.first, span.end) for span in found.only_backbone] == [(45 * FPS, 60 * FPS)]
    assert found.insert


def test_the_command_reports_and_changes_nothing(folder, tmp_path):
    before = {path: (path.stat().st_mtime_ns, path.stat().st_size)
              for path in folder.rglob("*")}
    done = subprocess.run(
        [sys.executable, "-m", "medialib.cli.ingest_movies", "-O", "multicut", str(folder)],
        capture_output=True, text=True, stdin=subprocess.DEVNULL,
        env=dict(os.environ, XDG_DATA_HOME=str(tmp_path), HOME=str(tmp_path)))
    said = done.stdout + done.stderr
    assert done.returncode == 0, said
    assert "only in the longer cut: 1 scene, 0:00:15.000" in said
    assert "0:00:45.000 - 0:00:57.000  (288 frames)" in said
    assert "encoded anew, as their codec and size differ" in said
    assert {path: (path.stat().st_mtime_ns, path.stat().st_size)
            for path in folder.rglob("*")} == before
