"""Tests of medialib/lib/packetgaps.py: what the packets of a film show to be
missing or out of place, and what of that its source has as well."""

from __future__ import annotations

import subprocess

import pytest

from medialib.lib import packetgaps
from medialib.lib.packetgaps import Gap

KINDS = {0: ("video", 0), 1: ("audio", 0), 2: ("audio", 1)}


def _rows(seconds=60, start=0.0, without=lambda index, at: False, ahead=0.0):
    """Packets ten times a second of a picture and two sound tracks, the sound
    written ``ahead`` seconds early."""
    found = []
    for tick in range(int(seconds * 10)):
        for index in KINDS:
            at = tick / 10
            if not without(index, at):
                found.append((at - (ahead if index else 0), index, start + at))
    return ["%d,%.3f,N/A\n" % (index, at) for _place, index, at in sorted(found)]


@pytest.mark.pure
class TestMeasure:
    def test_a_whole_film(self):
        assert packetgaps.measure(_rows(), KINDS) == []
        assert packetgaps.measure(_rows(start=600.0, ahead=1.5), KINDS) == []

    def test_a_stretch_without_sound(self):
        (gap,) = packetgaps.measure(_rows(
            start=100.0, without=lambda index, at: index == 2 and 20 < at < 23), KINDS)
        assert (gap.what, gap.kind, gap.track) == ("missing", "audio", 1)
        assert gap.at == pytest.approx(20) and gap.seconds == pytest.approx(3)
        assert str(gap) == "audio track 2 has nothing for 3.0 s at 0:00:20"

    def test_the_picture_may_stand_still_for_longer(self):
        for length, gaps in ((1.5, 0), (2.5, 1)):
            assert len(packetgaps.measure(_rows(
                without=lambda index, at, to=20 + length: not index and 20 < at < to),
                KINDS)) == gaps

    def test_sound_that_starts_late_and_stops_early(self):
        found = packetgaps.measure(_rows(
            without=lambda index, at: index == 1 and not 8 <= at <= 40), KINDS)
        assert [(gap.at, round(gap.seconds)) for gap in found] == [
            (0, 8), (pytest.approx(40), 20)]

    def test_a_picture_that_stops_before_the_sound(self):
        found = packetgaps.measure(_rows(
            without=lambda index, at: not index and at > 50), KINDS)
        assert found == [Gap("missing", "video", 0, 50.0, pytest.approx(9.9))]

    def test_an_empty_track(self):
        (gap,) = packetgaps.measure(_rows(without=lambda index, at: index == 1), KINDS)
        assert str(gap) == "audio track 1 is empty"

    def test_sound_written_ahead_of_the_picture(self):
        found = packetgaps.measure(_rows(ahead=30.0), KINDS)
        assert [(gap.what, gap.track) for gap in found] == [("ahead", 0), ("ahead", 1)]
        assert found[0].seconds == pytest.approx(30, abs=0.2)

    def test_frames_in_decoding_order(self):
        """A frame shown later is stored before the ones it is made from."""
        rows = ["0,%.1f,N/A" % at for at in (0, 1.6, 0.4, 0.8, 1.2, 3.2, 2.0)]
        assert packetgaps.measure(rows, {0: ("video", 0)}) == []

    def test_rows_that_say_nothing(self):
        assert packetgaps.measure(["", "0,N/A,N/A", "9,1.0,1.0", "0,N/A,1.0"],
                                  {0: ("video", 0)}) == []


@pytest.mark.pure
class TestAdded:
    def _added(self, monkeypatch, ours, theirs):
        monkeypatch.setattr(packetgaps, "read", {"out": ours, "in": theirs}.get)
        return packetgaps.added("out", "in")

    def test_what_the_source_has_as_well(self, monkeypatch):
        ours = Gap("missing", "audio", 0, 100.0, 3.0)
        for theirs, left in (
                (Gap("missing", "audio", 0, 99.5, 3.2), 0),
                (Gap("missing", "audio", 0, 90.0, 60.0), 0),
                (Gap("missing", "audio", 0, 100.0, 1.2), 1),
                (Gap("missing", "audio", 0, 500.0, 3.0), 1),
                (Gap("missing", "audio", 1, 100.0, 3.0), 1)):
            assert len(self._added(monkeypatch, [ours], [theirs])) == left

    def test_sound_ahead_is_worse_only_by_how_far(self, monkeypatch):
        ours = [Gap("ahead", "audio", 0, 900.0, 40.0)]
        assert not self._added(monkeypatch, ours, [Gap("ahead", "audio", 0, 10.0, 45.0)])
        assert self._added(monkeypatch, ours, [Gap("ahead", "audio", 0, 900.0, 4.0)])

    def test_a_whole_file_does_not_need_its_source(self, monkeypatch):
        read = []
        monkeypatch.setattr(packetgaps, "read", lambda path: read.append(path) or [])
        assert packetgaps.added("out", "in") == [] and read == ["out"]


@pytest.mark.media
class TestARealFilm:
    def _film(self, path, *options):
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=s=128x72:r=24",
             "-f", "lavfi", "-i", "sine", "-t", "12", "-c:v", "libx264", "-g", "24",
             "-c:a", "flac", *options, str(path)], check=True)
        return str(path)

    def test_a_hole_in_the_sound(self, tmp_path):
        source = self._film(tmp_path / "source.mkv")
        broken = self._film(tmp_path / "broken.mkv", "-bsf:a",
                            r"noise=drop=between(pts*tb\,4\,7)")
        assert packetgaps.read(source) == []
        (gap,) = packetgaps.added(broken, source)
        assert (gap.what, gap.kind) == ("missing", "audio")
        assert gap.at == pytest.approx(4, abs=0.2)
        assert gap.seconds == pytest.approx(3, abs=0.3)
        assert packetgaps.added(broken, broken) == []

    def test_what_cannot_be_read(self, tmp_path):
        text = tmp_path / "no film.mkv"
        text.write_text("words")
        assert packetgaps.read(str(text)) is None
        assert packetgaps.added(str(text), str(text)) == []
