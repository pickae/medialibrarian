"""Tests of medialib/lib/encodescore.py. The media ones encode and score a small
generated film with the real tools."""

from __future__ import annotations

import shutil
import statistics
import subprocess

import pytest

from medialib.lib import encodescore
from medialib.lib.encodescore import Stretch


@pytest.mark.pure
class TestSamples:
    def test_they_are_spread_and_stop_short_of_the_ends(self):
        found = encodescore.samples(6000, 24)
        assert len(found) == 20 and {one.frames for one in found} == {96}
        assert found[0].start == 240 and found[-1].start == 5756
        gaps = [b.start - a.start for a, b in zip(found, found[1:], strict=False)]
        assert max(gaps) - min(gaps) < 0.01

    def test_a_short_film_has_fewer_that_do_not_overlap(self):
        found = encodescore.samples(30, 25)
        assert len(found) == 6
        assert all(b.start - a.start >= 4 for a, b in
                   zip(found, found[1:], strict=False))

    @pytest.mark.parametrize("seconds, expected", [
        (3, [Stretch(0.0, 72)]), (5, [Stretch(0.5, 96)]), (0, []), (0.01, [])])
    def test_a_clip(self, seconds, expected):
        assert encodescore.samples(seconds, 24) == expected


@pytest.mark.pure
def test_the_low_end_is_not_one_bad_frame():
    assert encodescore.low_end([10, *[40] * 40, *[50] * 59]) == 40
    assert encodescore.low_end([31]) == 31


@pytest.mark.pure
class TestReading:
    def test_the_planes_count_by_their_samples(self):
        text = ("n:    1  XPSNR y: 40.0000  XPSNR u: 40.0000  XPSNR v: 40.0000\n"
                "n:    2  XPSNR y: 40.0000  XPSNR u: inf  XPSNR v: inf\n"
                "n:    3  XPSNR y: inf  XPSNR u: inf  XPSNR v: inf\n"
                "XPSNR average, 3 frames  y: 1.0  u: 1.0  v: 1.0\n")
        assert encodescore.per_frame(text) == [
            pytest.approx(40), pytest.approx(41.76, abs=0.01), 100]

    @pytest.mark.parametrize("args, stream", [
        ("-c:v libsvtav1 -crf 24", "obu"), ("-c:v av1_nvenc -cq 28", "obu"),
        ("-c:v libx265 -crf 20", "hevc"), ("-c:v hevc_nvenc", "hevc")])
    def test_the_stream_of_an_encoder(self, args, stream):
        assert encodescore.bitstream(args) == stream

    def test_an_encoder_that_is_not_known(self):
        with pytest.raises(ValueError):
            encodescore.bitstream("-c:v ffv1")


@pytest.mark.media
class TestARealEncode:
    @pytest.fixture(scope="class")
    def film(self, tmp_path_factory):
        path = str(tmp_path_factory.mktemp("film") / "film.mkv")
        subprocess.run(
            ["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
             "mandelbrot=s=320x180:r=24", "-t", "4", "-pix_fmt", "yuv420p",
             "-c:v", "ffv1", path], check=True)
        return path

    def _scored(self, film, tmp_path, crf, stretch, scored=None, **sides):
        made = encodescore.encode(
            film, stretch, "-c:v libsvtav1 -preset 10 -crf %d -pix_fmt yuv420p10le%s"
            % (crf, " -vf scale=160:90" if sides else ""),
            str(tmp_path / ("%d.obu" % crf)))
        assert made and made.bits > 0
        return made, encodescore.score(film, scored or stretch, made.path, **sides)

    def test_a_lower_level_is_larger_and_scores_better(self, film, tmp_path):
        stretch = Stretch(1.5, 24)
        good, fine = self._scored(film, tmp_path, 20, stretch)
        poor, rough = self._scored(film, tmp_path, 50, stretch)
        assert len(fine) == len(rough) == 24 and good.bits > poor.bits
        assert statistics.median(fine) > statistics.median(rough) + 5

    @pytest.mark.parametrize("size", ["320:180", "426:240", "854:480"])
    def test_at_any_width(self, film, tmp_path, size):
        """XPSNR lies within a few dB of PSNR, which is right at every size."""
        stretch = Stretch(1.5, 6)
        made = encodescore.encode(
            film, stretch, "-c:v libsvtav1 -preset 10 -crf 24 -pix_fmt yuv420p10le"
            " -vf scale=" + size, str(tmp_path / "wide.obu"))
        assert made
        found = encodescore.score(film, stretch, made.path, before="scale=" + size)
        assert len(found) == 6 and min(found) > 30

    def test_another_moment_scores_worse(self, film, tmp_path):
        """The frames are held against the ones they were made from."""
        stretch = Stretch(1.5, 24)
        _made, right = self._scored(film, tmp_path, 20, stretch)
        _made, late = self._scored(film, tmp_path, 20, stretch, Stretch(1.7, 24))
        assert min(right) > max(late)

    def test_a_smaller_one_is_scored_at_the_film_s_size(self, film, tmp_path):
        _made, found = self._scored(
            film, tmp_path, 20, Stretch(1.0, 12),
            before="scale=160:90,scale=320:180", after="scale=320:180")
        assert len(found) == 12

    def test_bands_show_under_grain_and_grain_does_not(self, tmp_path):
        """A slow ramp in grain: once with other grain, once in steps under the same."""
        def made(name, picture, seed):
            path = str(tmp_path / (name + ".mkv"))
            subprocess.run(
                ["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                 "color=gray:s=640x360:r=24", "-t", "0.5", "-vf",
                 "format=gray,geq=lum='%s',noise=alls=16:all_seed=%d:allf=t,"
                 "format=yuv420p10le" % (picture, seed), "-c:v", "ffv1", path], check=True)
            return path
        film = made("film", "80+X/16", 1)
        stretch = Stretch(0.0, 12)
        scored = {name: [encodescore.low_end(measure(film, stretch, path))
                         for measure in (encodescore.score, encodescore.blurred)]
                  for name, path in (
                      ("grain", made("grain", "80+X/16", 2)),
                      ("bands", made("bands", "80+10*floor(X/160)", 1)))}
        # XPSNR takes the bands for the better picture of the two.
        assert scored["bands"][0] > scored["grain"][0]
        assert scored["bands"][1] < scored["grain"][1] - 3

    def test_one_that_lacks_a_frame_has_no_score(self, film, tmp_path):
        _made, found = self._scored(film, tmp_path, 20, Stretch(1.0, 12),
                                    Stretch(1.0, 13))
        assert found == []

    def test_what_cannot_be_encoded(self, film, tmp_path):
        assert encodescore.encode(film, Stretch(99.0, 12), "-c:v libsvtav1",
                                  str(tmp_path / "none.obu")) is None

    @pytest.mark.skipif(not shutil.which(encodescore.SCORER),
                        reason="needs " + encodescore.SCORER)
    def test_the_second_opinion_agrees(self, film, tmp_path):
        stretch = Stretch(1.5, 24)
        told = []
        for crf in (20, 50):
            made, _frames = self._scored(film, tmp_path, crf, stretch)
            told.append(encodescore.second_opinion(
                film, stretch, made.path, str(tmp_path)))
        assert None not in told and told[0] > told[1]
        assert not list(tmp_path.glob("*.png"))
