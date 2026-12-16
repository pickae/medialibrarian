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
        assert imagegray.from_identify({"chroma_p99": p99}) is expected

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
        monkeypatch.setattr(imagegray, "is_grayscale_cpu",
                            lambda _p: pytest.fail("should not probe"))
        assert imagegray.is_grayscale("page.jpg", "off", {"chroma_p99": 0}) is False

    def test_always_returns_true_without_probing(self, monkeypatch):
        monkeypatch.setattr(imagegray, "is_grayscale_cpu",
                            lambda _p: pytest.fail("should not probe"))
        assert imagegray.is_grayscale("page.jpg", "always", {"chroma_p99": 200}) is True

    def test_auto_prefers_identify_when_present(self, monkeypatch):
        monkeypatch.setattr(imagegray, "is_grayscale_cpu",
                            lambda _p: pytest.fail("should not fall back"))
        assert imagegray.is_grayscale("page.jpg", "auto", {"chroma_p99": 5}) is True
        assert imagegray.is_grayscale("page.jpg", "auto", {"chroma_p99": 40}) is False

    def test_auto_falls_back_to_cpu_without_chroma_field(self, monkeypatch):
        seen = []
        monkeypatch.setattr(imagegray, "is_grayscale_cpu",
                            lambda p: seen.append(p) or True)
        assert imagegray.is_grayscale("page.jpg", "auto", {"width": 1000}) is True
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
        assert imagegray.is_grayscale_cpu(p) is True

    def test_noisy_rgb_gray_scan_is_grayscale(self, tmp_path):
        p = self._make(tmp_path / "noisy.jpg",
                       "-size", "200x200", "xc:rgb(132,128,125)")
        assert imagegray.is_grayscale_cpu(p) is True

    def test_colour_cover_is_not_grayscale(self, tmp_path):
        p = self._make(tmp_path / "cover.jpg",
                       "-size", "200x200", "xc:rgb(220,40,40)")
        assert imagegray.is_grayscale_cpu(p) is False

    def test_small_colour_logo_stays_in_colour(self, tmp_path):
        p = self._make(tmp_path / "logo.png",
                       "-size", "200x200", "xc:white",
                       "-fill", "red", "-draw", "rectangle 0,0 24,24")
        assert imagegray.is_grayscale_cpu(p) is False

    def test_tiny_colour_speck_is_ignored_as_noise(self, tmp_path):
        p = self._make(tmp_path / "speck.png",
                       "-size", "200x200", "xc:white",
                       "-fill", "red", "-draw", "rectangle 0,0 2,2")
        assert imagegray.is_grayscale_cpu(p) is True

    def test_missing_file_conservatively_returns_false(self, tmp_path):
        assert imagegray.is_grayscale_cpu(str(tmp_path / "missing.jpg")) is False
