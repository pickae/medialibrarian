"""`concat-audio` on real files that differ from each other."""

import subprocess
import sys

import pytest

pytestmark = pytest.mark.media

_ENCODERS = {"mp3": ["libmp3lame"], "m4a": ["aac"], "opus": ["libopus"],
             "flac": ["flac"], "wav": ["pcm_s16le"], "aac": ["aac"]}
_SECONDS = 4


def _track(folder, name, channels=2, rate=48000, codec=()):
    """Four seconds of noise, a tone apart for each name."""
    folder.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i",
         "anoisesrc=r=%d:a=0.3:seed=%d" % (rate, sum(map(ord, name))),
         "-t", str(_SECONDS), "-af",
         "pan=%dc|%s" % (channels, "|".join(
             "c%d=c0" % at for at in range(channels))),
         "-c:a", *(codec or _ENCODERS[name.rpartition(".")[2]]),
         str(folder / name)], check=True)


def _joined(tmp_path, *options):
    done = subprocess.run(
        [sys.executable, "-m", "medialib.cli.concat_audio", *options,
         str(tmp_path / "in"), str(tmp_path / "out")],
        capture_output=True, text=True)
    return done.returncode, done.stdout + done.stderr


@pytest.mark.parametrize("odd, said", [
    (("02.mp3", 1), 'channel layout: 2 stereo, 1 mono ("02.mp3")'),
    (("02.opus", 1), 'channel layout: 2 stereo, 1 mono ("02.opus")'),
    (("02.flac", 1), 'channel layout: 2 stereo, 1 mono ("02.flac")'),
    (("02.wav", 1), "channel layout: 2 "),
    (("02.aac", 1), 'channel layout: 2 stereo, 1 mono ("02.aac")'),
    (("02.mp3", 2, 44100),
     'sample rate: 2 48000 Hz, 1 44100 Hz ("02.mp3")'),
    (("02.m4a", 2, 48000, ("alac",)),
     'format: 2 aac LC, 1 alac ("02.m4a")'),
])
def test_files_that_differ_are_refused(tmp_path, odd, said):
    extension = odd[0].rpartition(".")[2]
    for number in (1, 3):
        _track(tmp_path / "in" / "Alpha", "%02d.%s" % (number, extension))
    _track(tmp_path / "in" / "Alpha", *odd)
    for number in (1, 2):
        _track(tmp_path / "in" / "Bravo", "%02d.mp3" % number)
    status, log = _joined(tmp_path)
    assert status == 1, log
    assert said in log
    assert "1 subfolder(s) produced no file:\n  Alpha - " + said in log
    assert [path.name for path in (tmp_path / "out").iterdir()] == [
        "Bravo.mp3"]
