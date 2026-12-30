"""A scene encoded anew, held against what it was to be."""

from __future__ import annotations

import shutil
import subprocess

import pytest

from medialib.lib import cutmap, ownscenes

pytestmark = [pytest.mark.media, pytest.mark.skipif(
    not shutil.which("ffmpeg"), reason="needs ffmpeg")]


def test_a_scene_encoded_wrong_is_found(tmp_path):
    np = pytest.importorskip("numpy")
    path = str(tmp_path / "cut.mkv")
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-f", "lavfi", "-i",
                    "testsrc2=size=640x360:rate=24:duration=4,scroll=h=0.01", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", path], check=True)
    cut = cutmap.read(path)
    film = ownscenes.look(path)._replace(
        codec="hevc", width=1280, height=720, pixels="yuv420p10le", transfer="smpte2084",
        primaries="bt2020", space="bt2020nc")
    scene = ownscenes._encoded(ownscenes.Wanted(path, 24, 72, cut.times), film,
                               ownscenes.look(path), ("", ""), "dynamic range",
                               str(tmp_path / "scene.mkv"))
    made = cutmap.read(scene.file)
    picture = ownscenes.Picture(scene.file, made.times, ((0, 48),), (scene,))
    assert ownscenes.encoded_wrong(picture, made) == ""
    for frames in (np.zeros_like(made.frames), made.frames[::-1]):
        assert "not its own" in ownscenes.encoded_wrong(
            picture, made._replace(frames=frames))
    assert "has 40 frames, not 48" in ownscenes.encoded_wrong(
        picture._replace(places=((0, 40),)), made)
