"""Tests for medialib.lib.stereoimage: the stereo image the content classifier
is told about.

What is pinned:
- the side-below-mid thresholds that name an image mono, dual mono, narrow or
  wide stereo, and the line a prompt gets;
- where the windows go: the middle of tracks spread over a long list, spread
  through each track of a short one;
- measure: one channel is mono without decoding, the median window decides,
  silent or unreadable windows are left out.
"""

from __future__ import annotations

import pytest

from medialib.lib import onlinecover, stereoimage
from medialib.lib.stereoimage import StereoImage

pytestmark = pytest.mark.pure


class TestKind:
    @pytest.mark.parametrize("image, kind", [
        (StereoImage(1), "mono"),
        (StereoImage(2), "stereo"),
        (StereoImage(2, float("-inf"), 6), "dual mono"),
        (StereoImage(2, -55.0, 6), "dual mono"),
        (StereoImage(2, -40.0, 6), "narrow stereo"),
        (StereoImage(2, -25.0, 6), "narrow stereo"),
        (StereoImage(2, -24.9, 6), "wide stereo"),
        (StereoImage(6, -10.0, 6), "wide stereo"),
    ])
    def test_thresholds(self, image, kind):
        assert image.kind == kind

    def test_describe_says_the_figure(self):
        assert StereoImage(2, -33.4, 5).describe() == (
            "narrow stereo - the two channels differ only a little "
            "(side 33 dB below mid, median of 5 windows of 15 s)")
        assert "no side signal at all" in StereoImage(
            2, float("-inf"), 6).describe()
        assert "not measured" in StereoImage(2).describe()


class TestWindows:
    def test_many_tracks_give_the_middle_of_tracks_spread_over_them(self):
        tracks = ["%02d.mp3" % n for n in range(1, 25)]
        found = stereoimage.windows(tracks, lambda _t: 100.0)
        assert [t for t, _ in found] == [
            "03.mp3", "07.mp3", "11.mp3", "15.mp3", "19.mp3", "23.mp3"]
        assert {start for _, start in found} == {50.0 - 7.5}

    def test_one_track_is_spread_through(self):
        found = stereoimage.windows(["book.m4b"], lambda _t: 600.0)
        assert [start for _, start in found] == [
            42.5, 142.5, 242.5, 342.5, 442.5, 542.5]

    def test_a_few_tracks_share_the_windows(self):
        found = stereoimage.windows(["a", "b", "c"], lambda _t: 40.0)
        assert [t for t, _ in found] == ["a", "a", "b", "b", "c", "c"]
        assert [start for _, start in found][:2] == [2.5, 22.5]

    def test_a_short_track_starts_at_zero(self):
        assert stereoimage.windows(["jingle"], lambda _t: 4.0)[0] == (
            "jingle", 0.0)

    def test_no_tracks_no_windows(self):
        assert stereoimage.windows([], lambda _t: 1.0) == []


class TestMeasure:
    def test_one_channel_is_mono_without_decoding(self, monkeypatch):
        monkeypatch.setattr(onlinecover, "media_channels", lambda _p: 1)
        monkeypatch.setattr(stereoimage, "_window_db", pytest.fail)
        assert stereoimage.measure(["a.mp3"]) == StereoImage(1)

    def test_unreadable_is_none(self, monkeypatch):
        monkeypatch.setattr(onlinecover, "media_channels", lambda _p: 0)
        assert stereoimage.measure(["a.mp3"]) is None
        assert stereoimage.measure([]) is None

    def test_median_of_the_measured_windows(self, monkeypatch):
        monkeypatch.setattr(onlinecover, "media_channels", lambda _p: 2)
        monkeypatch.setattr(onlinecover, "media_seconds", lambda _p: 100.0)
        levels = iter([-10.0, None, -50.0, -12.0, None, -14.0])
        monkeypatch.setattr(stereoimage, "_window_db",
                            lambda _t, _s: next(levels))
        tracks = ["%02d.mp3" % n for n in range(12)]
        assert stereoimage.measure(tracks) == StereoImage(2, -13.0, 4)

    def test_no_window_measured_is_stereo_unmeasured(self, monkeypatch):
        monkeypatch.setattr(onlinecover, "media_channels", lambda _p: 2)
        monkeypatch.setattr(onlinecover, "media_seconds", lambda _p: 100.0)
        monkeypatch.setattr(stereoimage, "_window_db", lambda _t, _s: None)
        assert stereoimage.measure(["a.mp3"]) == StereoImage(2)
