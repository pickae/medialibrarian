"""Books really converted and joined: whatever their files are, one book comes
out, in one format and layout from its first packet to its last."""

import array
import shutil
import subprocess
import sys

import pytest

pytestmark = pytest.mark.media

_ENCODERS = {"mp3": "libmp3lame", "m4a": "aac", "opus": "libopus",
             "flac": "flac", "mkv": "libopus"}
_SECONDS = 4


def _track(folder, name, kbits, channels=2, rate=48000):
    """Four seconds of noise."""
    extension = name.rpartition(".")[2]
    video = (["-f", "lavfi", "-i", "color=s=64x64:r=5", "-c:v", "ffv1"]
             if extension == "mkv" else [])
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i",
         "anoisesrc=r=%d:a=0.3:seed=%d" % (rate, kbits), *video, "-t",
         str(_SECONDS), "-af", "pan=%s|%s" % (
             {1: "mono", 2: "stereo", 6: "5.1"}[channels],
             "|".join("c%d=c0" % at for at in range(channels))),
         "-c:a", _ENCODERS[extension], "-b:a", "%dk" % kbits,
         "-metadata", "title=" + name, str(folder / name)], check=True)


def _shapes(path):
    said = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
         "stream=codec_name,channels,sample_rate", "-of", "csv=p=0",
         str(path)], check=True, capture_output=True, text=True).stdout
    codec, rate, channels = said.strip().split(",")
    return codec, int(channels), int(rate)


def _joined(tmp_path, tracks, *options):
    book = tmp_path / "in" / "Book"
    book.mkdir(parents=True)
    for number, track in enumerate(tracks, start=1):
        name, *rest = track
        _track(book, "%02d.%s" % (number, name), *rest)
    done = subprocess.run(
        [sys.executable, "-m", "medialib.cli.convert_and_concat", *options,
         str(tmp_path / "in"), str(tmp_path / "out")],
        capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    made = [path for path in (tmp_path / "out").iterdir()
            if path.suffix in (".opus", ".mp3", ".m4b", ".m4a")]
    assert len(made) == 1, done.stdout + done.stderr
    return made[0], done.stdout + done.stderr


def _levels(path, channels):
    """How loud each channel is in the middle of every track."""
    raw = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-f", "s16le",
         "-ar", "8000", "-"], check=True, capture_output=True).stdout
    samples = array.array("h", raw)
    count = len(samples) // channels
    # Joining the pieces of a split file adds some milliseconds a piece.
    assert abs(count / 8000 / _SECONDS - round(count / 8000 / _SECONDS)) < .2
    found = []
    for track in range(round(count / 8000 / _SECONDS)):
        start = (track * _SECONDS + 1) * 8000 * channels
        piece = samples[start:start + 2 * 8000 * channels]
        found.append([
            (sum(v * v for v in piece[at::channels]) / 16000) ** 0.5
            for at in range(channels)])
    return found


@pytest.mark.parametrize("tracks, options, expected", [
    # Two formats, over the threshold and under it.
    ([("mp3", 192), ("m4a", 160)], (), ("opus", 2, 48000)),
    ([("mp3", 64), ("m4a", 65)], (), ("opus", 2, 48000)),
    ([("mp3", 48, 1), ("mp3", 65)], (), ("opus", 2, 48000)),
    ([("mp3", 65), ("mp3", 48, 1)], (), ("opus", 2, 48000)),
    ([("mp3", 128), ("mp3", 64), ("mp3", 48)], (), ("mp3", 2, 48000)),
    ([("mp3", 64), ("mp3", 192), ("mp3", 193)], (), ("opus", 2, 48000)),
    ([("opus", 32, 1), ("opus", 48)], (), ("opus", 2, 48000)),
    ([("opus", 48), ("opus", 32, 1)], (), ("opus", 2, 48000)),
    # Beyond the plan's table: rates, a ceiling, the other codec, a video.
    ([("mp3", 64), ("mp3", 65, 2, 44100)], (), ("opus", 2, 48000)),
    ([("mp3", 48, 1, 44100), ("m4a", 65)], ("-e", "aac"), ("aac", 2, 48000)),
    ([("opus", 80, 6), ("opus", 32, 1), ("opus", 48)], ("-d", "5.1"),
     ("opus", 6, 48000)),
    ([("opus", 80, 6), ("opus", 32, 1), ("opus", 48)], (),
     ("opus", 2, 48000)),
    ([("opus", 32, 1), ("opus", 48)], ("-d", "mono"), ("opus", 1, 48000)),
    pytest.param([("mp3", 48, 1, 44100), ("m4a", 65)], ("-e", "xheaac"),
                 ("aac", 2, 48000), marks=pytest.mark.skipif(
                     shutil.which("exhale") is None,
                     reason="exhale not installed")),
    ([("mkv", 32, 1), ("opus", 49)], (), ("opus", 2, 48000)),
])
def test_every_book_comes_out_whole(tmp_path, tracks, options, expected):
    book, said = _joined(tmp_path, tracks, *options)
    codec, channels, _rate = expected
    assert _shapes(book) == expected, said
    levels = _levels(book, channels)
    assert len(levels) == len(tracks)
    front = [track[2] if channels == 6 and tracks[at][2:3] == (1,)
             else track[0] for at, track in enumerate(levels)]
    assert min(front) > 300, levels
    if channels == 2:
        for left, right in levels:
            assert left == pytest.approx(right, rel=0.1)


def test_a_mono_file_keeps_its_level_beside_stereo(tmp_path):
    book, _said = _joined(tmp_path, [("opus", 32, 1), ("opus", 33, 2)])
    mono, stereo = _levels(book, 2)
    assert mono[0] == pytest.approx(stereo[0], rel=0.15)


def test_opus_files_are_widened_and_not_encoded(tmp_path):
    book, said = _joined(tmp_path, [("opus", 32, 1), ("opus", 48)])
    # The stereo file is there already.
    assert said.count("Widening without encoding") == 1

    def packets(path):
        rows = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a:0",
             "-show_entries", "packet=size", "-of", "csv=p=0", str(path)],
            check=True, capture_output=True, text=True).stdout.split()
        return [row.strip(",") for row in rows]

    first = packets(tmp_path / "in" / "Book" / "01.opus")
    assert packets(book)[:len(first)] == first


def test_videos_that_are_alike_come_out_alike(tmp_path):
    """One soundtrack is small enough to be taken out as it is, the other is
    encoded, which folds it."""
    books = [tmp_path / "in" / name for name in ("Audio", "Videos")]
    for book in books:
        book.mkdir(parents=True)
    _track(books[0], "01.mp3", 64)
    _track(books[1], "01.mkv", 64, 6)
    _track(books[1], "02.mkv", 256, 6)
    out = tmp_path / "tracks"
    done = subprocess.run(
        [sys.executable, "-m", "medialib.cli.convert_audio", "-c", "-g", "1",
         "-u", str(tmp_path / "in"), str(out)], capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    assert {_shapes(path) for path in (out / "Videos").glob("*.opus")} == {
        ("opus", 2, 48000)}, done.stdout + done.stderr


def test_a_long_file_cut_in_pieces_is_made_like_the_rest(tmp_path,
                                                         monkeypatch):
    monkeypatch.setenv("audioChunkMinSeconds", "1")
    monkeypatch.setenv("audioChunkMinSavingSeconds", "0")
    book = tmp_path / "in" / "Book"
    book.mkdir(parents=True)
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i",
         "anoisesrc=r=48000:a=0.3", "-af", "volume=0:enable='lt(mod(t,5),1)'",
         "-t", "2400", "-ac", "1", "-b:a", "192k", str(book / "01.mp3")],
        check=True)
    _track(book, "02.m4a", 65)
    done = subprocess.run(
        [sys.executable, "-m", "medialib.cli.convert_and_concat",
         str(tmp_path / "in"), str(tmp_path / "out")],
        capture_output=True, text=True)
    said = done.stdout + done.stderr
    assert done.returncode == 0, said
    assert "Joining" in said, said
    made = tmp_path / "out" / "Book.opus"
    assert _shapes(made) == ("opus", 2, 48000)
    left, right = _levels(made, 2)[250]
    assert left == pytest.approx(right, rel=0.1)
    assert left > 300
