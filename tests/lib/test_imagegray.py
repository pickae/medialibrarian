"""Greyscale detection: GPU identify verdicts, CPU ImageMagick probe, and modes."""

from __future__ import annotations

import shutil
import subprocess

import pytest

from medialib.lib import imagegray, imagemagick

_HAS_IMAGEMAGICK = bool(shutil.which("magick") or shutil.which("convert"))


class TestFromIdentify:
    @pytest.mark.parametrize("p99,expected", [
        (0, True),
        (imagegray.CHROMA_THRESHOLD, True),
        (imagegray.CHROMA_THRESHOLD + 1, False),
        (255, False),
    ])
    def test_threshold_boundary(self, p99, expected):
        verdict = imagegray.from_identify({"chroma_p99": p99})
        assert verdict is not None and verdict.gray is expected

    def test_the_reason_is_the_chroma_it_was_judged_on(self):
        said = [str(imagegray.from_identify({"chroma_p99": p99}))
                for p99 in (6, 36.4)]
        assert said == ["greys (chroma 6)", "colour (chroma 36)"]

    @pytest.mark.parametrize("p99, said", [
        (16, "greys (chroma 16)"), (15.6, "greys (chroma 16)"),
        (16.3, "colour (chroma 16.3)"), (16.04, "colour (chroma 16.04)"),
        (16.7, "colour (chroma 17)")])
    def test_the_figure_is_on_the_side_of_the_limit_it_was_judged(self, p99,
                                                                  said):
        assert str(imagegray.from_identify({"chroma_p99": p99})) == said

    @pytest.mark.parametrize("entry", [
        None,
        {},
        {"width": 1000},
        {"chroma_p99": None},
        {"chroma_p99": True},
        {"chroma_p99": "0"},
        {"chroma_p99": float("nan")},
    ])
    def test_missing_or_invalid_returns_none(self, entry):
        assert imagegray.from_identify(entry) is None


class TestIsGrayscaleModes:
    def test_off_always_returns_false(self, monkeypatch):
        monkeypatch.setattr(imagegray, "judge_on_cpu",
                            lambda _p: pytest.fail("should not probe"))
        assert imagegray.judge("page.jpg", "off", {"chroma_p99": 0}).gray is False

    def test_always_returns_true_without_probing(self, monkeypatch):
        monkeypatch.setattr(imagegray, "judge_on_cpu",
                            lambda _p: pytest.fail("should not probe"))
        assert imagegray.judge("page.jpg", "always", {"chroma_p99": 200}).gray is True

    def test_auto_prefers_identify_when_present(self, monkeypatch):
        monkeypatch.setattr(imagegray, "judge_on_cpu",
                            lambda _p: pytest.fail("should not fall back"))
        assert imagegray.judge("page.jpg", "auto", {
            "chroma_p99": 5, "chroma_max": 48}).gray is True
        assert imagegray.judge("page.jpg", "auto", {"chroma_p99": 40}).gray is False

    def test_auto_falls_back_to_cpu_without_chroma_field(self, monkeypatch):
        seen = []
        monkeypatch.setattr(imagegray, "judge_on_cpu",
                            lambda p: seen.append(p) or imagegray.STORED_SO)
        assert imagegray.judge("page.jpg", "auto", {"width": 1000}).gray is True
        assert seen == ["page.jpg"]


@pytest.mark.skipif(not _HAS_IMAGEMAGICK, reason="ImageMagick not installed")
class TestIsGrayscaleCpu:
    @pytest.fixture(autouse=True)
    def _prefer_magick_on_windows(self, monkeypatch):
        """Windows ships System32\\convert.exe (NTFS), so prefer magick when present."""
        if shutil.which("magick"):
            monkeypatch.setattr(imagemagick, "convert_argv",
                                lambda args: ["magick", *args])
            monkeypatch.setattr(imagemagick, "identify_argv",
                                lambda args: ["magick", "identify", *args])

    def _make(self, path, *args):
        subprocess.run(imagemagick.convert_argv([*args, str(path)]), check=True)
        return str(path)

    def test_true_gray_png_is_grayscale(self, tmp_path):
        p = self._make(tmp_path / "gray.png",
                       "-size", "200x200", "xc:gray(128)", "-colorspace", "Gray")
        assert imagegray.judge_on_cpu(p).gray is True

    def test_noisy_rgb_gray_scan_is_grayscale(self, tmp_path):
        p = self._make(tmp_path / "noisy.jpg",
                       "-size", "200x200", "xc:rgb(132,128,125)")
        assert imagegray.judge_on_cpu(p).gray is True

    def test_colour_cover_is_not_grayscale(self, tmp_path):
        p = self._make(tmp_path / "cover.jpg",
                       "-size", "200x200", "xc:rgb(220,40,40)")
        assert imagegray.judge_on_cpu(p).gray is False

    def test_small_colour_logo_stays_in_colour(self, tmp_path):
        p = self._make(tmp_path / "logo.png",
                       "-size", "200x200", "xc:white",
                       "-fill", "red", "-draw", "rectangle 0,0 24,24")
        assert imagegray.judge_on_cpu(p).gray is False

    def test_tiny_colour_speck_is_ignored_as_noise(self, tmp_path):
        p = self._make(tmp_path / "speck.png",
                       "-size", "200x200", "xc:white",
                       "-fill", "red", "-draw", "rectangle 0,0 2,2")
        assert imagegray.judge_on_cpu(p).gray is True

    @pytest.mark.parametrize("identified", [
        None, {"chroma_p99": 0, "chroma_max": 254}, {"chroma_p99": 0},
        {"chroma_p99": 0, "chroma_max": 254, "width": 2000, "height": 2830}])
    @pytest.mark.parametrize("kind", ["png", "jpg"])
    @pytest.mark.parametrize("colour, side, said", [
        ("red", 200, "colour (a coloured area)"),
        ("yellow", 24, "colour (a coloured area)"),
        ("red", 8, "greys"),
        ("rgb(150,128,120)", 200, "greys")])
    def test_a_page_with_a_coloured_area_stays_in_colour(
            self, tmp_path, identified, kind, colour, side, said):
        """Under 1% of the page, so neither share nor percentile sees it."""
        p = self._make(tmp_path / ("page." + kind), "-size", "2000x2830",
                       "xc:rgb(250,250,250)", "-fill", "black",
                       "-draw", "rectangle 100,100 1800,1200",
                       "-fill", colour, "-draw",
                       "rectangle 400,1600 %d,%d" % (399 + side, 1599 + side))
        assert str(imagegray.judge(p, "auto", identified)).startswith(said)

    def test_colour_too_weak_for_an_area_needs_no_look(self, monkeypatch):
        monkeypatch.setattr(imagegray.pageink, "has_coloured_area",
                            lambda *_a: pytest.fail("looked"))
        assert imagegray.judge("page.jpg", "auto", {
            "chroma_p99": 3, "chroma_max": 48}).gray
        assert not imagegray.judge("page.jpg", "auto", {
            "chroma_p99": 17, "chroma_max": 255}).gray

    def test_an_image_that_cannot_be_looked_over_stays_in_colour(
            self, tmp_path):
        assert str(imagegray.judge(str(tmp_path / "missing.jpg"), "auto", {
            "chroma_p99": 3, "chroma_max": 200})) == str(imagegray._UNMEASURED)

    def test_missing_file_conservatively_returns_false(self, tmp_path):
        assert imagegray.judge_on_cpu(str(tmp_path / "missing.jpg")).gray is False

    @pytest.mark.parametrize("draw, said", [
        ((), "greys (0.0% of it coloured)"),
        (("-fill", "red", "-draw", "rectangle 0,0 49,199"),
         "colour (25.0% of it coloured)"),
    ])
    def test_the_reason_is_the_share_that_has_colour(self, tmp_path, draw, said):
        p = self._make(tmp_path / "page.png", "-size", "200x200",
                       "xc:rgb(128,130,128)", *draw)
        assert str(imagegray.judge_on_cpu(p)) == said

    @pytest.mark.parametrize("share, said", [
        ("0.01", "greys (1.0% of it coloured)"),
        ("0.0104", "colour (1.04% of it coloured)"),
        ("0.0124", "colour (1.2% of it coloured)")])
    def test_the_share_is_on_the_side_of_the_limit_it_was_judged(
            self, monkeypatch, share, said):
        answers = iter((b"sRGB", share.encode()))
        monkeypatch.setattr(imagegray.pageink, "has_coloured_area",
                            lambda *_a: False)
        monkeypatch.setattr(
            imagegray.subprocess, "run",
            lambda *_a, **_k: subprocess.CompletedProcess((), 0, next(answers)))
        assert str(imagegray.judge_on_cpu("page.jpg")) == said

    def test_a_page_stored_in_one_channel_says_so(self, tmp_path):
        p = self._make(tmp_path / "gray.png", "-size", "200x200",
                       "xc:gray(128)", "-colorspace", "Gray")
        assert str(imagegray.judge_on_cpu(p)) == "greys (stored so)"


def _avif(*configurations):
    """The head of an AVIF with one item per av1C <configurations> byte."""
    return b"\0\0\0\x1cftypavif" + b"".join(
        b"\0\0\0\x0cav1C\x81\x08" + bytes([flags]) + b"\0"
        for flags in configurations)


class TestIsMonochrome:
    """0x10 is the monochrome flag of the AV1 configuration."""

    @pytest.mark.parametrize("configurations, expected", [
        ((0x5C,), True),            # 10 bits, monochrome
        ((0x40,), False),           # 10 bits, 4:4:4
        ((0x4C,), False),           # 10 bits, 4:2:0
        ((0x4C, 0x1C), False),      # a colour picture with an alpha plane
        ((0x1C, 0x1C), True),       # a grey one with an alpha plane
        ((), None),
    ])
    def test_it_is_read_from_the_header(self, tmp_path, configurations,
                                        expected):
        page = tmp_path / "page.avif"
        page.write_bytes(_avif(*configurations))
        assert imagegray.is_monochrome(str(page)) is expected

    def test_a_file_that_cannot_be_read_is_neither(self, tmp_path):
        assert imagegray.is_monochrome(str(tmp_path / "missing.avif")) is None


class TestWhatAPageWentOutAs:
    @pytest.mark.parametrize("verdict, flags, said", [
        (imagegray.STORED_SO, 0x5C, "greys (stored so)"),
        (imagegray.STORED_SO, 0x4C, "colour, though judged greys (stored so)"),
        (imagegray.Verdict(False, "chroma 36"), 0x40, "colour (chroma 36)"),
    ])
    def test_the_file_has_the_last_word(self, tmp_path, verdict, flags, said):
        page = tmp_path / "page.avif"
        page.write_bytes(_avif(flags))
        assert imagegray.went_out(verdict, str(page)) == said

    def test_a_file_that_does_not_tell_leaves_the_verdict(self, tmp_path):
        assert imagegray.went_out(imagegray.STORED_SO,
                                  str(tmp_path / "page.jxl")) == (
            "greys (stored so)")
