"""Tier D for medialib.lib.stereoimage: the measure against real audio.

tests/lib/test_stereoimage.py settles the thresholds and window placement with
levels handed straight in. What only ffmpeg can answer is whether the mid/side
filter and the level it prints are read right: that two identical channels come
out dual mono, two independent ones wide stereo, and one channel mono.
"""

import shutil
import subprocess

import pytest

from medialib.lib import stereoimage

pytestmark = [
    pytest.mark.media,
    pytest.mark.skipif(shutil.which("ffmpeg") is None
                       or shutil.which("ffprobe") is None,
                       reason="tier D needs a real ffmpeg and ffprobe"),
]

SECONDS = 40


def _make(path, graph, channels):
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", graph,
         "-ac", str(channels), "-c:a", "libmp3lame", "-b:a", "128k", str(path)],
        check=True, stdin=subprocess.DEVNULL)
    return str(path)


def test_identical_channels_are_dual_mono(tmp_path):
    track = _make(tmp_path / "narrator.mp3",
                  "anoisesrc=d=%d:c=pink:a=0.3,pan=stereo|c0=c0|c1=c0"
                  % SECONDS, 2)
    assert stereoimage.measure([track]).kind == "dual mono"


def test_independent_channels_are_wide_stereo(tmp_path):
    track = _make(tmp_path / "drama.mp3",
                  "anoisesrc=d=%d:c=pink:a=0.3:seed=1[l];"
                  "anoisesrc=d=%d:c=pink:a=0.3:seed=2[r];"
                  "[l][r]join=inputs=2:channel_layout=stereo"
                  % (SECONDS, SECONDS), 2)
    assert stereoimage.measure([track]).kind == "wide stereo"


def test_one_channel_is_mono(tmp_path):
    track = _make(tmp_path / "talk.mp3",
                  "anoisesrc=d=%d:c=pink:a=0.3" % SECONDS, 1)
    assert stereoimage.measure([track]) == stereoimage.StereoImage(1)
