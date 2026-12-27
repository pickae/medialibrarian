"""`concat-audio` on real files that differ from each other."""

import array
import hashlib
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


def _shape(path):
    said = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
         "stream=codec_name,channels,sample_rate", "-of", "csv=p=0",
         str(path)], check=True, capture_output=True, text=True).stdout
    codec, rate, channels = said.strip().split(",")
    return codec, int(channels), int(rate)


def _levels(path, channels):
    """How loud each channel is in the middle of every track."""
    raw = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:a",
         "-f", "s16le", "-ar", "8000", "-"], check=True,
        capture_output=True).stdout
    samples = array.array("h", raw)
    seconds = len(samples) / channels / 8000
    # A bare .aac file does not say what its encoder put around the sound.
    assert abs(seconds - round(seconds)) < 0.2, seconds
    found = []
    for track in range(round(seconds / _SECONDS)):
        start = (track * _SECONDS + 1) * 8000 * channels
        piece = samples[start:start + 2 * 8000 * channels]
        found.append([(sum(v * v for v in piece[at::channels]) / 16000) ** 0.5
                      for at in range(channels)])
    return found


def _packets(path):
    """What is inside each packet, wherever it lies."""
    said = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
         "packet=data_hash", "-show_data_hash", "md5", "-of", "csv=p=0",
         str(path)], check=True, capture_output=True, text=True).stdout
    return [row.strip(",") for row in said.split()]


@pytest.mark.parametrize("mono_first", [True, False])
@pytest.mark.parametrize("extension, codec, made", [
    ("mp3", (), ("Alpha.mp3", "mp3")), ("opus", (), ("Alpha.opus", "opus")),
    ("m4a", (), ("Alpha.m4b", "aac")), ("aac", (), ("Alpha.m4b", "aac")),
    ("flac", (), ("Alpha.flac", "flac")), ("wav", (), ("Alpha.flac", "flac")),
    ("m4a", ("alac",), ("Alpha.flac", "flac")),
    ("wav", ("pcm_f32le",), ("Alpha.flac", "flac")),
])
def test_mono_and_stereo_make_a_stereo_book(tmp_path, extension, codec, made,
                                            mono_first):
    folder = tmp_path / "in" / "Alpha"
    for number, channels in enumerate(
            (1, 2, 2) if mono_first else (2, 2, 1), start=1):
        _track(folder, "%02d.%s" % (number, extension), channels, codec=codec)
    status, log = _joined(tmp_path, "-u", "-v")
    assert status == 0, log
    book = tmp_path / "out" / made[0]
    assert _shape(book) == (made[1], 2, 48000), log
    levels = _levels(book, 2)
    assert len(levels) == 3
    for left, right in levels:
        assert left == pytest.approx(right, rel=0.1)
        assert left == pytest.approx(levels[1][0], rel=0.1)
    if made[1] in ("mp3", "opus") or extension == "m4a" and not codec:
        assert "0 encoded" in log if extension == "opus" else (
            "2 file(s) copied, 0 widened, 1 encoded" in log)
        # Only a packet at each end of a copied file is not in the book.
        kept = _packets(folder / ("02." + extension))
        assert len(set(kept) - set(_packets(book))) <= 3


def test_the_rate_is_evened_out_too(tmp_path):
    folder = tmp_path / "in" / "Alpha"
    _track(folder, "01.mp3", 2, 44100)
    _track(folder, "02.mp3", 2, 48000)
    status, log = _joined(tmp_path, "-u")
    assert status == 0, log
    assert _shape(tmp_path / "out" / "Alpha.mp3") == ("mp3", 2, 48000)
    assert len(_levels(tmp_path / "out" / "Alpha.mp3", 2)) == 2


def test_opus_keeps_every_sample_and_the_tags(tmp_path):
    folder = tmp_path / "in" / "Alpha"
    _track(folder, "01.opus", 1)
    _track(folder, "02.opus", 2)
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(folder / "01.opus"),
                    "-c", "copy", "-metadata:s:a:0", "artist=Nobody",
                    str(folder / "01b.opus")], check=True)
    (folder / "01b.opus").replace(folder / "01.opus")
    status, log = _joined(tmp_path, "-u")
    assert status == 0, log
    book = tmp_path / "out" / "Alpha.opus"

    def sound(path, *options):
        return subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(path), *options, "-map",
             "0:a", "-ac", "2", "-f", "f32le", "-"], check=True,
            capture_output=True).stdout

    first = sound(folder / "02.opus")
    whole = sound(book)
    assert abs(len(whole) - 2 * len(first)) <= 8 * 960
    assert "Nobody" in subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream_tags=artist",
         str(book)], check=True, capture_output=True, text=True).stdout


def test_mixed_formats_are_refused_all_the_same(tmp_path):
    _track(tmp_path / "in" / "Alpha", "01.m4a", 1)
    _track(tmp_path / "in" / "Alpha", "02.m4a", 2, codec=("alac",))
    _track(tmp_path / "in" / "Bravo", "01.m4a")
    _track(tmp_path / "in" / "Bravo", "02.opus")
    status, log = _joined(tmp_path, "-u")
    assert status == 1
    assert "2 subfolder(s) produced no file" in log
    assert "convert-and-concat" in log


def test_a_second_run_leaves_the_book_alone(tmp_path):
    for number, channels in ((1, 1), (2, 2)):
        _track(tmp_path / "in" / "Alpha", "%02d.m4a" % number, channels,
               codec=("alac",))
    assert _joined(tmp_path, "-u")[0] == 0
    book = tmp_path / "out" / "Alpha.flac"
    before = hashlib.md5(book.read_bytes()).hexdigest()
    status, log = _joined(tmp_path, "-u")
    assert status == 0, log
    assert "Already in the output" in log
    assert hashlib.md5(book.read_bytes()).hexdigest() == before
