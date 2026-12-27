"""Tracks really joined: in sync at every join, without a hole, in one format
from the first packet to the last."""

import array
import re
import subprocess

import pytest

from medialib.lib import audiostitch
from medialib.lib.audiostitch import COPY, ENCODE, WIDEN

pytestmark = pytest.mark.media

_ENCODERS = {"opus": ("libopus", "mka"), "ac3": ("ac3", "mka"),
             "eac3": ("eac3", "mka"), "aac": ("aac", "m4a"),
             "mp3": ("libmp3lame", "mp3"), "flac": ("flac", "flac"),
             "dts": ("dca", "mka")}


@pytest.fixture(scope="module")
def sounds(tmp_path_factory):
    """Twelve seconds of noise nowhere like itself, in the formats asked
    for. Two stand for the two cuts of a film; they differ."""
    folder = tmp_path_factory.mktemp("sounds")
    made = {}

    def sound(codec, layout="stereo", film=1, rate=48000, suffix=""):
        key = (codec, layout, film, rate, suffix)
        if key not in made:
            encoder, ending = _ENCODERS[codec]
            path = folder / ("%s-%s-%d-%d.%s" % (codec, layout, film, rate,
                                                 suffix or ending))
            subprocess.run(
                ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi",
                 "-i", "anoisesrc=r=%d:d=12:seed=%d:a=0.3" % (rate, film),
                 "-af", "lowpass=f=900,aformat=channel_layouts=mono,"
                 "pan=%s|%s" % (layout, "|".join(
                     "c%d=c0" % at for at in range(
                         {"mono": 1, "stereo": 2, "5.1": 6, "7.1": 8,
                          "2.1": 3}[layout]))),
                 "-c:a", encoder, "-strict", "-2", str(path)], check=True)
            made[key] = str(path)
        return made[key]

    return sound


def _join(pieces, dest, tmp_path):
    made = audiostitch.plan(pieces)
    audiostitch.build(made, str(dest), str(tmp_path))
    assert audiostitch.verify(made, str(dest)) == []
    decoded = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(dest), "-f", "null",
         "-"], capture_output=True, text=True)
    # ffmpeg 8.0 says this of every Opus stream it copied itself.
    assert [line for line in decoded.stderr.splitlines()
            if "Error parsing Opus packet header" not in line] == []
    assert sorted(path.name for path in tmp_path.iterdir()) == [dest.name]
    return made


_O2, _O6 = ("opus", "stereo"), ("opus", "5.1")


@pytest.mark.parametrize("track, padding, codec, ways", [
    (_O2, _O6, "opus", (WIDEN, COPY)),
    (("opus", "mono"), _O6, "opus", (WIDEN, COPY)),
    (("opus", "mono"), _O2, "opus", (WIDEN, COPY)),
    (_O6, ("opus", "7.1"), "opus", (WIDEN, COPY)),
    (_O2, ("eac3", "5.1"), "opus", (WIDEN, ENCODE)),
    (("eac3", "5.1"), ("ac3", "5.1"), "eac3", (COPY, COPY)),
    (("ac3", "5.1"), _O6, "ac3", (COPY, ENCODE)),
    (("ac3", "5.1"), _O2, "ac3", (COPY, ENCODE)),
    (("eac3", "5.1"), _O2, "eac3", (COPY, ENCODE)),
    (("ac3", "stereo"), ("ac3", "5.1"), "opus", (ENCODE, ENCODE)),
    (("dts", "5.1"), _O6, "opus", (ENCODE, COPY)),
    (("flac", "stereo"), ("ac3", "5.1"), "flac", (ENCODE, ENCODE)),
    (("aac", "stereo"), ("opus", "mono"), "aac", (COPY, ENCODE)),
])
def test_a_track_with_padding_in_two_places(sounds, tmp_path, track, padding,
                                            codec, ways):
    """The other cut's sound goes in at 3.217 s and again at 7.9 s."""
    own, other = sounds(*track), sounds(*padding, film=2)
    made = _join([
        audiostitch.piece(own, 0, 0, 3.217),
        audiostitch.piece(other, 0, 5.003, 7.111, loose=True),
        audiostitch.piece(own, 0, 3.217, 7.9),
        audiostitch.piece(other, 0, 0, 1.501, loose=True),
        audiostitch.piece(own, 0, 7.9, 11.5)], tmp_path / "out.mka", tmp_path)
    assert made.codec == codec
    assert [step.way for step in made.steps] == [
        ways[0], ways[1], ways[0], ways[1], ways[0]]


def test_the_error_does_not_add_up_over_many_joins(sounds, tmp_path):
    own, other = sounds("ac3", "5.1"), sounds("ac3", "5.1", film=2)
    # 0.113 s is three and a half packets.
    pieces = [audiostitch.piece((own, other)[at % 2], 0, at * 0.113,
                                at * 0.113 + 0.113) for at in range(80)]
    pieces.append(audiostitch.piece(own, 0, 5, 7))
    _join(pieces, tmp_path / "out.mka", tmp_path)


@pytest.mark.parametrize("codec, suffix, layouts", [
    ("opus", "opus", ("mono", "stereo")),
    ("mp3", "mp3", ("mono", "stereo")),
    ("aac", "m4a", ("mono", "stereo")),
    ("flac", "flac", ("mono", "stereo")),
])
def test_whole_files_of_a_book(sounds, tmp_path, codec, suffix, layouts):
    pieces = [audiostitch.piece(sounds(codec, layout, film, suffix=suffix),
                                loose=layout == "mono")
              for film, layout in enumerate((*layouts, *layouts), start=1)]
    made = _join(pieces, tmp_path / ("book." + suffix), tmp_path)
    assert (made.codec, made.channels) == (codec, 2)


def test_a_track_copied_by_ffmpeg_is_read(sounds, tmp_path_factory, tmp_path):
    copied = tmp_path_factory.mktemp("copied") / "copied.mka"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i",
                    sounds("opus", suffix="opus"), "-c", "copy", str(copied)],
                   check=True)
    made = _join([audiostitch.piece(str(copied)),
                  audiostitch.piece(sounds("opus", "5.1"))],
                 tmp_path / "out.mka", tmp_path)
    assert [step.way for step in made.steps] == [WIDEN, COPY]


def test_a_hole_in_the_track_is_filled_with_silence(sounds, tmp_path):
    own = sounds("ac3", "5.1")
    made = _join([audiostitch.piece(own, 0, 0, 14),
                  audiostitch.piece(own, 0, 2, 6)], tmp_path / "out.mka",
                 tmp_path)
    assert [step.way for step in made.steps] == [COPY, COPY]


def _samples(path, start, seconds):
    raw = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-af",
         "atrim=start_sample=%d:end_sample=%d"
         % (start * 48000, (start + seconds) * 48000), "-f", "s16le", "-"],
        check=True, capture_output=True).stdout
    return array.array("h", raw)


def test_flac_keeps_every_sample(sounds, tmp_path):
    own, other = sounds("flac"), sounds("ac3", "stereo", film=2)
    out = tmp_path / "out.flac"
    _join([audiostitch.piece(own, 0, 0, 4),
           audiostitch.piece(other, 0, 0, 2, loose=True),
           audiostitch.piece(own, 0, 4, 12)], out, tmp_path)
    assert _samples(str(out), 0, 4) == _samples(own, 0, 4)
    assert _samples(str(out), 6, 8) == _samples(own, 4, 8)


def test_a_track_out_of_place_is_found(sounds, tmp_path):
    first, second = sounds("ac3", "5.1"), sounds("ac3", "5.1", film=2)
    one, two = (audiostitch.piece(first, 0, 0, 3),
                audiostitch.piece(second, 0, 0, 3))
    out = str(tmp_path / "out.mka")
    audiostitch.build(audiostitch.plan([one, two]), out, str(tmp_path))
    moved = two._replace(start=0.08, end=3.08)
    found, = audiostitch.verify(audiostitch.plan([one, moved]), out)
    # The 80 ms and at most half a packet.
    assert re.fullmatch(r"the piece at 3\.000 s is (6[4-9]|[78]\d|9[0-6]) ms "
                        "off", found)
    assert audiostitch.verify(audiostitch.plan([two, one]), out) == [
        "the piece at 0.000 s is not in its place",
        "the piece at 3.000 s is not in its place"]
    assert audiostitch.verify(audiostitch.plan([one, two, one]), out)
