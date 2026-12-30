"""Grain given back to a real AV1 encode, as decoders see it: the picture under it is the
one that was encoded, and with it there is as much grain as the source had."""

import shutil
import subprocess

import pytest

np = pytest.importorskip("numpy")

from medialib.lib import grainmatch, mkvpackets  # noqa: E402

pytestmark = [
    pytest.mark.media,
    pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="a real ffmpeg encodes"),
]

WIDTH, HEIGHT = 640, 384


def _run(*argv, **options):
    return subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", *map(str, argv)],
                          check=True, stdout=subprocess.PIPE, **options).stdout


def _luma(path, *before):
    raw = np.frombuffer(_run(*before, "-i", path, "-pix_fmt", "gray10le", "-f", "rawvideo", "-"),
                        "<u2")
    return raw.reshape(-1, HEIGHT, WIDTH).astype(np.float32)


def _strength(frames):
    """How strong the grain of flat pictures is."""
    return float(np.mean([np.std(grainmatch._fine(one)[8:-8, 8:-8]) for one in frames[4:-4]]))


@pytest.fixture(scope="module")
def film(tmp_path_factory):
    """Two seconds of a slope of light under grain, and an encode that lost most of it."""
    folder = tmp_path_factory.mktemp("grain")
    draw = np.random.default_rng(1)
    slope = np.linspace(80, 160, WIDTH)[None, :] * np.ones((HEIGHT, 1))
    frames = b"".join(np.clip(slope + draw.normal(0, 4, slope.shape), 0, 255)
                      .astype(np.uint8).tobytes() for _ in range(48))
    source, encode = folder / "source.mkv", folder / "encode.mkv"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s",
                    "%dx%d" % (WIDTH, HEIGHT), "-r", "24", "-i", "-", "-pix_fmt", "yuv420p",
                    "-c:v", "ffv1", str(source)], input=frames, check=True)
    _run("-i", source, "-pix_fmt", "yuv420p10le", "-c:v", "libsvtav1", "-crf", "40", "-preset",
         "8", "-g", "24", "-svtav1-params", "film-grain=8:film-grain-denoise=1", encode)
    return source, encode, folder


def test_the_grain_is_as_strong_as_the_sources_and_the_picture_is_untouched(film):
    source, encode, folder = film
    dest = folder / "matched.mkv"
    found = grainmatch.match(str(source), str(encode), str(dest))
    assert found.share > 0.7 and found.places > 1
    assert 0.95 < _strength(_luma(dest)) / _strength(_luma(source)) < 1.35
    without = ("-export_side_data", "film_grain")
    assert np.array_equal(_luma(dest, *without), _luma(encode, *without))
    assert ([one.time for one in mkvpackets.read(str(dest))]
            == [one.time for one in mkvpackets.read(str(encode))])
    again = folder / "again.mkv"
    grainmatch.match(str(source), str(encode), str(again))
    assert again.read_bytes() == dest.read_bytes()


def test_another_film_is_refused(film):
    _source, encode, folder = film
    other = folder / "other.mkv"
    _run("-f", "lavfi", "-i", "testsrc2=s=%dx%d:r=24:d=2" % (WIDTH, HEIGHT), "-c:v", "ffv1", other)
    with pytest.raises(grainmatch.Failed, match="no frame"):
        grainmatch.match(str(other), str(encode), str(folder / "none.mkv"))
    assert not (folder / "none.mkv").exists()


def test_the_whole_film_mode_describes_once_and_still_gives_it_back(film):
    """-g film: one description for the whole film, and as much grain back as
    the scene-by-scene measure gives - on a film whose scenes share their
    grain, the two come to the same picture."""
    source, encode, folder = film
    dest = folder / "matched-film.mkv"
    found = grainmatch.match(str(source), str(encode), str(dest),
                             whole_film=True)
    assert found.scenes == 1
    assert found.share > 0.7 and found.places > 1
    # The picture under the grain is the encoded one, untouched as always.
    without = ("-export_side_data", "film_grain")
    assert np.array_equal(_luma(dest, *without), _luma(encode, *without))
    # And its grain is there: as strong as the source's, within the band the
    # scene-by-scene mode is held to.
    assert 0.95 < _strength(_luma(dest)) / _strength(_luma(source)) < 1.35


def test_a_source_that_is_deinterlaced_first(film, tmp_path):
    source, _encode, _folder = film
    woven, encode, dest = (tmp_path / name for name in ("woven.mkv", "encode.mkv", "dest.mkv"))
    _run("-i", source, "-vf", "tinterlace=interleave_top", "-c:v", "ffv1", woven)
    whole = "bwdif=mode=send_frame:parity=tff:deint=all"
    _run("-i", woven, "-vf", whole, "-pix_fmt", "yuv420p10le", "-c:v", "libsvtav1", "-crf",
         "40", "-preset", "8", "-g", "12", encode)
    found = grainmatch.match(str(woven), str(encode), str(dest), filters=whole)
    assert found.share > 0.5
    before = _run("-i", woven, "-vf", whole, "-pix_fmt", "gray10le", "-f", "rawvideo", "-")
    was = np.frombuffer(before, "<u2").reshape(-1, HEIGHT, WIDTH).astype(np.float32)
    assert 0.9 < _strength(_luma(dest)) / _strength(was) < 1.35
