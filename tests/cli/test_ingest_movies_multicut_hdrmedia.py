"""-wO multicut where the film is HDR and the shorter cut's own scene is an untagged
SDR picture of near-white content: the scene has to be encoded into the film's dynamic
range, which lands it in other code values however well it renders, so it is held to
its order, length and sound rather than to a frame-for-frame likeness."""

from __future__ import annotations

import shutil

import pytest

from medialib.cli import ingest_movies_multicut as phase
from medialib.lib import editionchapters
from tests.cli.test_ingest_movies_multicut_media import FILM, FPS, RATE, A, B, C, _encoded

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

pytestmark = [pytest.mark.media, pytest.mark.skipif(
    np is None or not all(map(shutil.which, (
        "ffmpeg", "mkvmerge", "mkvpropedit", "mediainfo"))),
    reason="needs numpy, ffmpeg, mkvtoolnix and mediainfo")]

LONG, SHORT = FILM + " {edition-Extended}.mkv", FILM + ".mkv"
MADE = FILM + " {edition-Multi-Cut}.mkv"

HDR = ("-vf", "scale=640:360:flags=neighbor", "-c:v", "libx265", "-pix_fmt",
       "yuv420p10le", "-preset", "ultrafast", "-x265-params", "log-level=error",
       "-color_primaries", "bt2020", "-color_trc", "smpte2084",
       "-colorspace", "bt2020nc")
SDR = ("-vf", "scale=640:360:flags=neighbor", "-c:v", "libx264", "-pix_fmt",
       "yuv420p", "-preset", "veryfast")


def _bright(seconds):
    """Blocks of near-white: the content an encode into another dynamic range
    flattens past any likeness threshold, and so proves what is being held to."""
    rng = np.random.default_rng(31)
    count = seconds * FPS
    frames = np.empty((count, 9, 16), np.uint8)
    at = 0
    while at < count:
        length = min(count - at, int(rng.integers(FPS, 3 * FPS)))
        frames[at:at + length] = rng.integers(225, 251, (9, 16))
        at += length
    loud = np.repeat(rng.uniform(0.02, 0.9, seconds * 5), RATE // 5)
    return frames, (loud * rng.uniform(-1, 1, len(loud))).astype(np.float32)


def _folder(tmp_path):
    """The longer cut in HDR10, the shorter one untagged SDR with a near-white
    scene of its own in place of the second stretch."""
    film = tmp_path / "films" / FILM
    film.mkdir(parents=True)
    _encoded(film / LONG, (A, B, C), *HDR)
    _encoded(film / SHORT, (A, _bright(6), C), *SDR)
    return tmp_path / "films"


def test_an_untagged_bright_scene_is_written_and_says_what_it_was_read_as(tmp_path):
    folder = _folder(tmp_path)
    said: list[str] = []
    phase.report(str(folder), "films", str(tmp_path), said.append,
                 library=False, write=True)
    joined = "\n".join(said)
    assert "encoded anew" in joined and "read as bt709" in joined, joined
    assert any("written: " + MADE in line for line in said), joined
    assert any("not to a frame-for-frame likeness" in line for line in said), joined
    made = folder / FILM / MADE
    assert len(editionchapters.editions(str(made))) == 2