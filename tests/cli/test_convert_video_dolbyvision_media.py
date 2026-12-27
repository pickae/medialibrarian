"""Tier D for a Dolby Vision only source: what a real encode of one shows.

The clip is one flat colour in IPT under a generated profile 5 RPU, so the
BT.2020 PQ value it stands for can be worked out from BT.2100 and the RPU's own
matrices, and an output whose tags are right over a picture that is not is
caught as well.
"""

import json
import os
import shutil
import struct
import subprocess

import pytest

from medialib.cli import convert_video as rules
from medialib.cli import convert_video_source as videosource
from tests import blackbox

pytestmark = [
    pytest.mark.media,
    pytest.mark.skipif(any(shutil.which(tool) is None for tool in
                           ("ffmpeg", "ffprobe", "dovi_tool", "mkvmerge")),
                       reason="needs ffmpeg, ffprobe, dovi_tool and mkvmerge"),
]

SIZE = (256, 144)
FRAMES = 48
IPT = (502, 560, 440)
HDR10 = (478, 545, 527)
# Codes of 10 bits: the lossy encode's, on top of the conversion's rounding.
TOLERANCE = 4


def _run(argv, **kwargs):
    return subprocess.run(argv, check=True, capture_output=True, **kwargs)


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    work = tmp_path_factory.mktemp("profile5")
    config = work / "rpu.json"
    config.write_text(json.dumps({
        "cm_version": "V29", "profile": "5", "length": FRAMES,
        "level6": {"max_display_mastering_luminance": 1000,
                   "min_display_mastering_luminance": 1,
                   "max_content_light_level": 1000,
                   "max_frame_average_light_level": 400}}))
    pixels = SIZE[0] * SIZE[1]
    frame = b"".join(struct.pack("<H", code) * count for code, count in
                     zip(IPT, (pixels, pixels // 4, pixels // 4), strict=True))
    base, rpu, film = work / "bl.hevc", work / "rpu.bin", work / "dv.hevc"
    try:
        _run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt",
              "yuv420p10le", "-s", "%dx%d" % SIZE, "-r", "24", "-i", "-",
              "-c:v", "libx265", "-crf", "10", "-x265-params",
              "log-level=error", "-f", "hevc", str(base)],
             input=frame * FRAMES)
        _run(["dovi_tool", "generate", "-j", str(config), "-o", str(rpu)])
        _run(["dovi_tool", "inject-rpu", "-i", str(base), "--rpu-in", str(rpu),
              "-o", str(film)])
    except subprocess.CalledProcessError as failed:
        pytest.skip("no profile 5 clip could be made: %s" % failed.stderr)
    folder = work / "in"
    folder.mkdir()
    _run(["mkvmerge", "-q", "-o", str(folder / "film.mkv"),
          "--default-duration", "0:24fps", str(film)])
    return folder


def _colours(path):
    done = _run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                 "-show_entries", "stream=color_space,color_transfer,"
                 "color_primaries,color_range", "-of", "json", str(path)])
    return json.loads(done.stdout)["streams"][0]


def _middle(path):
    """The (Y, U, V) codes in the middle of the first frame."""
    raw = _run(["ffmpeg", "-v", "error", "-i", str(path), "-frames:v", "1",
                "-pix_fmt", "yuv420p10le", "-f", "rawvideo", "-"]).stdout
    codes = struct.unpack("<%dH" % (len(raw) // 2), raw)
    width, height = SIZE
    luma, chroma = width * height, width * height // 4
    centre = (height // 4) * (width // 2) + width // 4
    return (codes[(height // 2) * width + width // 2], codes[luma + centre],
            codes[luma + chroma + centre])


def _converts():
    """Whether this machine's ffmpeg has libplacebo and a Vulkan device."""
    return subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=64x64",
         "-frames:v", "1", "-vf", rules.DOLBY_VISION_TO_HDR10, "-f", "null",
         "-"], capture_output=True).returncode == 0


@pytest.fixture
def convert(source, tmp_path):
    """convert-video over the clip, with no settings of this machine's: a run
    that names no model server cannot unload one to make room on the GPU."""
    def run(**env):
        out = tmp_path / "out"
        done = blackbox.run(
            "convert-video", "-p", "av1Fast", "-g", "off", str(source),
            str(out), cwd=tmp_path,
            env={**os.environ, "XDG_CONFIG_HOME": str(tmp_path / "config"),
                 **env})
        assert done.returncode == 0, done.stderr
        return out / "film.mkv", done.stderr
    return run


def test_the_clip_is_recognised(source):
    assert videosource.dolby_vision_only(str(source / "film.mkv"))


def test_the_default_encoder_writes_correct_hdr10(convert):
    if not _converts():
        pytest.skip("needs an ffmpeg with libplacebo and a Vulkan device")
    film, said = convert()
    assert "converting its picture to HDR10" in said
    assert _colours(film) == {
        "color_range": "tv", "color_space": "bt2020nc",
        "color_transfer": "smpte2084", "color_primaries": "bt2020"}
    assert videosource.dolby_vision_profile(str(film)) == ("", "")
    seen = _middle(film)
    assert all(abs(code - wanted) <= TOLERANCE
               for code, wanted in zip(seen, HDR10, strict=True)), seen


def test_without_a_vulkan_device_no_file_is_written(convert):
    film, said = convert(VK_DRIVER_FILES="/nonexistent",
                         VK_ICD_FILENAMES="/nonexistent")
    assert "not converted" in said
    assert not film.exists()
