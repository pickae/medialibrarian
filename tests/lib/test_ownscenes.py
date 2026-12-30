"""Scenes put behind a film: what can be copied, what has to be encoded, and how the
sound goes on through them."""

from __future__ import annotations

import pytest

from medialib.lib import audiostitch, ownscenes, padding

pytestmark = pytest.mark.pure

FILM = ownscenes.Look("hevc", 1920, 1080, "yuv420p10le", "bt709", "bt709", "bt709", "1:1", "a")


@pytest.mark.parametrize("change,said", [
    ({}, []), ({"headers": "b", "primaries": "", "space": ""}, []),
    ({"transfer": ""}, []), ({"codec": "h264"}, ["codec"]),
    ({"width": 1280, "height": 720, "pixels": "yuv420p"}, ["size", "bit depth"]),
    ({"pixel": "4:3"}, ["size"]), ({"transfer": "smpte2084"}, ["dynamic range"])])
def test_what_keeps_a_scene_from_being_copied(change, said):
    assert ownscenes.differences(FILM, FILM._replace(**change)) == said


def test_a_scene_that_fits_is_not_changed():
    assert ownscenes._fitted(FILM, FILM, ("", "")) == ""
    assert ownscenes._light(FILM, FILM._replace(transfer="")) == ""


def test_a_scene_is_laid_into_the_picture_without_its_bars():
    said = ownscenes._fitted(FILM, FILM._replace(width=3840, height=2160),
                             ("1920:800:0:140", "3840:1600:0:280"))
    assert said.startswith("crop=3840:1600:0:280,")
    assert "min(1920,800*dar" in said and "pad=1920:1080:-1:-1:black" in said


def test_the_dynamic_range_becomes_the_films():
    hdr = FILM._replace(transfer="smpte2084")
    assert "t=smpte2084" in ownscenes._light(hdr, FILM)
    assert "tonemap" not in ownscenes._light(hdr, FILM)
    assert "tonemap" in ownscenes._light(FILM, hdr)


def test_an_untagged_scene_is_read_as_bt709_into_an_hdr_film():
    hdr = FILM._replace(transfer="smpte2084", primaries="bt2020", space="bt2020nc")
    bare = FILM._replace(transfer="", primaries="", space="")
    assert ownscenes._light(hdr, bare).startswith(
        "setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709,zscale=t=linear")


def test_only_what_a_scene_does_not_say_is_forced():
    hdr = FILM._replace(transfer="smpte2084")
    assert ownscenes._light(hdr, FILM._replace(primaries="", space="")).startswith(
        "setparams=colorspace=bt709:color_primaries=bt709,zscale")


def test_a_tagged_scene_and_an_hdr_scene_are_left_alone():
    hdr = FILM._replace(transfer="smpte2084")
    assert ownscenes._light(hdr, FILM).startswith("zscale=t=linear")
    hlg = FILM._replace(transfer="arib-std-b67", primaries="", space="")
    assert ownscenes._light(hdr, hlg).startswith("zscale=t=linear")


def _packets(*times):
    return [ownscenes._Packet(at, not number) for number, at in enumerate(times)]


def test_a_copy_ends_where_no_frame_is_left_out():
    # Stored as a decoder needs them: 4 comes before 1, 2 and 3.
    packets = _packets(0, 4, 2, 1, 3, 8, 6, 5, 7)
    assert ownscenes._complete(packets, 4) == 4
    assert ownscenes._complete(packets, 2) == 4
    assert ownscenes._complete(packets, 5) == 8


class TestTheSoundGoesOn:
    FILM = audiostitch.Piece("/f/long.mkv", 0, "ac3", "", 6, "5.1", 48000, 0.0, 100.0)
    OTHER = FILM._replace(path="/f/short.mkv", end=80.0)

    def _made(self, track, *scenes):
        return [(one.path[3:-4], one.start, one.end, one.loose) for one in padding.continued(
            track, self.FILM, 100.0, scenes)]

    def test_with_the_other_cuts_sound(self):
        assert self._made(self.FILM, padding.Added(self.OTHER, 40, 45, 100.0)) == [
            ("long", 0, 100, False), ("short", 40, 45, True)]

    def test_what_is_between_two_scenes_is_filled(self):
        assert self._made(self.FILM, padding.Added(self.OTHER, 40, 45, 102.0),
                          padding.Added(self.OTHER, 1, 4, 110.0)) == [
            ("long", 0, 100, False), ("short", 38, 45, True),
            ("long", 0, 2, True), ("short", 0, 4, True)]

    def test_a_commentary_that_ends_early(self):
        assert self._made(self.FILM._replace(track=1, end=60.0),
                          padding.Added(self.OTHER, 40, 45, 100.0)) == [
            ("long", 0, 60, False), ("long", 60, 100, True), ("short", 40, 45, True)]
