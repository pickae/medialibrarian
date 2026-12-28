"""convert-video -S grain on real video: a film of which one half has little
grain and the other much, encoded by the command."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys

import pytest

from medialib.cli import convert_video_probes as probes
from medialib.cli import convert_video_scenes as scenes
from tests import grainfilm

pytestmark = [
    pytest.mark.media,
    pytest.mark.skipif(shutil.which("ffmpeg") is None
                       or shutil.which("ffprobe") is None,
                       reason="tier D needs a real ffmpeg and ffprobe"),
]


def _out(argv):
    return subprocess.run(argv, check=True, capture_output=True, text=True,
                          stdin=subprocess.DEVNULL).stdout


@pytest.fixture(scope="module")
def film(tmp_path_factory):
    """The film with sound, the picture 0.5 s after it."""
    if not probes.ffmpeg_takes_profile(
            "ffmpeg", "-c:v libsvtav1 -crf 40 -preset 12")[0]:
        pytest.skip("needs an ffmpeg with libsvtav1")
    folder = tmp_path_factory.mktemp("film")
    path = folder / "film.mkv"
    _out(["ffmpeg", "-v", "error", "-y", "-itsoffset", "0.5", "-i",
          grainfilm.build(folder / "plain.mkv"), "-f", "lavfi", "-t", "48", "-i",
          "sine", "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "flac",
          str(path)])
    return path


def _convert(root, film, *options, spoil=""):
    """The command on ``film``: its exit status, what it said and its output."""
    (root / "in").mkdir()
    shutil.copy(film, root / "in" / "film.mkv")
    config = root / "config" / "medialib"
    config.mkdir(parents=True)
    (config / "video-profiles").write_text(
        "quick|-c:v libsvtav1 -crf 45 -preset 12 -svtav1-params tune=0\n")
    env = dict(os.environ, ramScratchBase=str(root), HOME=str(root),
               XDG_CONFIG_HOME=str(root / "config"))
    if spoil:
        stub = root / "bin" / "ffmpeg"
        stub.parent.mkdir()
        stub.write_text('#!/usr/bin/env bash\ncase "${@: -1}" in */%s.mkv) exit 1'
                        ' ;; esac\nexec %s "$@"\n'
                        % (spoil, shutil.which("ffmpeg")))
        stub.chmod(0o755)
        env["PATH"] = "%s:%s" % (stub.parent, env["PATH"])
    done = subprocess.run(
        [sys.executable, "-m", "medialib.cli.convert_video_run", "-v",
         "-p", "quick", "-g", "0", *options, str(root / "in"),
         str(root / "out")], env=env, capture_output=True, text=True,
        stdin=subprocess.DEVNULL, cwd=os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.abspath(__file__)))))
    return done.returncode, done.stdout + done.stderr, root / "out" / "film.mkv"


def _frames(path):
    """When each frame is shown, on the file's own clock."""
    return sorted(float(line.strip(",")) for line in _out(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "packet=pts_time", "-of", "csv=p=0", str(path)]).split())


def test_each_part_gets_its_own_grain_and_no_frame_moves(film, tmp_path):
    status, said, output = _convert(tmp_path, film, "-S", "grain")
    assert status == 0, said
    runs = [(int(at), int(level)) for at, level in re.findall(
        r"run (\d+) from .* grain (\d+)", said)]
    levels = [level for _at, level in runs]
    assert len(set(levels)) > 1 and levels == sorted(levels), said
    assert "Scenes: %d runs, grain %d-%d" % (len(runs), levels[0], levels[-1]) \
        in said
    assert "source measured" not in said
    before, after = _frames(film), _frames(output)
    assert len(after) == len(before) > 1000
    assert after == pytest.approx(before, abs=0.002)


def test_a_run_whose_encoder_fails_fails_the_file(film, tmp_path):
    status, said, output = _convert(tmp_path, film, "-S", "grain", spoil="0001")
    assert status != 0
    assert "video chunk 2 of" in said and "its encode failed" in said
    assert not output.exists()


def test_off_encodes_the_film_with_one_level(film, tmp_path):
    status, said, output = _convert(tmp_path, film, "-S", "off")
    assert status == 0, said
    assert "source measured" in said and "Scenes:" not in said
    assert len(_frames(output)) == len(_frames(film))


def test_a_quality_level_for_each_part_keeps_every_frame(film, tmp_path):
    ffmpeg = shutil.which("ffmpeg")
    if not scenes.can_score(ffmpeg, str(tmp_path)):
        pytest.skip("needs an ffmpeg with xpsnr and an AV1 decoder")
    status, said, output = _convert(tmp_path, film, "-S", "grain,quality")
    assert status == 0, said
    assert re.search(r"Scenes: \d+ runs, grain \d+-\d+, quality [\d-]+", said), said
    assert _frames(output) == pytest.approx(_frames(film), abs=0.002)


def test_an_ffmpeg_that_cannot_score_is_refused_first(film, tmp_path):
    (tmp_path / "bin").mkdir()
    stub = tmp_path / "bin" / "ffmpeg"
    stub.write_text('#!/usr/bin/env bash\ncase "$*" in *xpsnr*) exit 1 ;; esac\n'
                    'exec %s "$@"\n' % shutil.which("ffmpeg"))
    stub.chmod(0o755)
    assert not scenes.can_score(str(stub), str(tmp_path))
