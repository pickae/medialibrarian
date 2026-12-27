"""Every speaker of a source, heard again after ffmpeg has encoded it with the
options medialib.lib.channellayout names."""

import math
import shutil
import struct
import subprocess

import pytest

from medialib.lib import channellayout

pytestmark = [pytest.mark.media,
              pytest.mark.skipif(shutil.which("ffmpeg") is None,
                                 reason="needs ffmpeg")]

RATE = 48000
# Low enough that a bass channel carries every one of them.
TONES = [40 + 8 * position for position in range(8)]

SOURCES = {
    "2.1": 3, "3.0": 3, "3.0(back)": 3, "3.1": 4, "4.0": 4, "quad": 4,
    "quad(side)": 4, "4.1": 5, "5.0": 5, "5.0(side)": 5, "5.1": 6,
    "5.1(side)": 6, "6.0": 6, "6.1": 7, "6.1(back)": 7, "7.0": 7, "7.1": 8}


def _source(path, layout, channels):
    """One second and a half with a tone of its own in every speaker."""
    tones = "|".join("0.1*sin(2*PI*%d*t)" % tone for tone in TONES[:channels])
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                    "aevalsrc=%s:s=%d:d=1.5:c=%s" % (tones, RATE, layout),
                    str(path)], check=True)


def _heard(path, channels):
    """What each output channel carries: the tones in it, by position."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f",
                          "f32le", "-"], capture_output=True, check=True).stdout
    samples = struct.unpack("<%df" % (len(raw) // 4), raw)
    width = int(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=channels", "-of",
         "csv=p=0", str(path)], capture_output=True, check=True).stdout)
    # A whole second, so every tone fits a whole number of times.
    start = RATE // 4 * width
    found = []
    for channel in range(width):
        part = samples[start + channel:start + RATE * width:width]
        carried = set()
        for position, tone in enumerate(TONES[:channels]):
            turn = 2 * math.cos(2 * math.pi * tone / RATE)
            before = last = 0.0
            for sample in part:
                before, last = sample + turn * before - last, before
            power = before * before + last * last - turn * before * last
            if 2 * math.sqrt(max(power, 0)) / len(part) > 0.015:
                carried.add(position)
        found.append(carried)
    return found


@pytest.mark.parametrize("layout", SOURCES)
def test_opus_keeps_every_speaker_apart(tmp_path, layout):
    channels = SOURCES[layout]
    _source(tmp_path / "in.wav", layout, channels)
    held = channellayout.opus_within(channels, layout, 8)
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(tmp_path / "in.wav"),
                    *held.args, "-c:a", "libopus", "-b:a", "400k",
                    str(tmp_path / "out.opus")], check=True)
    heard = _heard(tmp_path / "out.opus", channels)
    assert len(heard) == held.channels
    assert set().union(*heard) == set(range(channels)), heard
    assert all(len(carried) <= 1 for carried in heard), heard


@pytest.mark.parametrize("layout", ["6.0", "6.1(back)", "7.0", "7.1"])
def test_a_fold_to_five_one_loses_no_speaker(tmp_path, layout):
    channels = SOURCES[layout]
    _source(tmp_path / "in.wav", layout, channels)
    held = channellayout.opus_within(channels, layout, 6)
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(tmp_path / "in.wav"),
                    *held.args, "-c:a", "libopus", "-b:a", "400k",
                    str(tmp_path / "out.opus")], check=True)
    heard = _heard(tmp_path / "out.opus", channels)
    assert len(heard) == 6
    assert set().union(*heard) == set(range(channels)), heard
