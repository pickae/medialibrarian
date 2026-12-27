"""Tests for medialib.lib.audiostitch: what is done with each piece."""

import pytest

from medialib.lib import audiostitch
from medialib.lib.audiostitch import COPY, ENCODE, WIDEN

pytestmark = pytest.mark.pure

_LAYOUTS = {1: "mono", 2: "stereo", 4: "quad", 6: "5.1(side)", 7: "6.1",
            8: "7.1"}


def _piece(codec, channels, loose=False, **more):
    more = {"profile": "LC" if codec == "aac" else "", "rate": 48000,
            "layout": _LAYOUTS[channels], "start": 0.0, "end": 9.0, **more}
    return audiostitch.Piece(path="x", track=0, codec=codec,
                             channels=channels, loose=loose, **more)


def _planned(*pieces):
    made = audiostitch.plan(pieces)
    return made.codec, made.channels, [step.way for step in made.steps]


@pytest.mark.parametrize("track, padding, expected", [
    (("opus", 2), ("opus", 6), ("opus", 6, [WIDEN, COPY])),
    (("opus", 2), ("eac3", 6), ("opus", 6, [WIDEN, ENCODE])),
    (("eac3", 6), ("ac3", 6), ("eac3", 6, [COPY, COPY])),
    (("ac3", 6), ("eac3", 6), ("eac3", 6, [COPY, COPY])),
    (("ac3", 6), ("opus", 6), ("ac3", 6, [COPY, ENCODE])),
    (("ac3", 6), ("opus", 2), ("ac3", 6, [COPY, ENCODE])),
    (("ac3", 2), ("ac3", 6), ("opus", 6, [ENCODE, ENCODE])),
    (("dts", 6), ("opus", 6), ("opus", 6, [ENCODE, COPY])),
    (("dts", 6), ("ac3", 6), ("opus", 6, [ENCODE, ENCODE])),
    (("flac", 2), ("opus", 6), ("flac", 6, [ENCODE, ENCODE])),
    (("flac", 6), ("ac3", 2), ("flac", 6, [ENCODE, ENCODE])),
    # A surround format ffmpeg cannot make wide enough.
    (("eac3", 8), ("ac3", 6), ("opus", 8, [ENCODE, ENCODE])),
    (("eac3", 8), ("eac3", 8), ("eac3", 8, [COPY, COPY])),
    (("ac3", 6), ("opus", 8), ("opus", 8, [ENCODE, COPY])),
    (("aac", 2), ("opus", 1), ("aac", 2, [COPY, ENCODE])),
])
def test_a_track_and_its_padding(track, padding, expected):
    assert _planned(_piece(*track), _piece(*padding, loose=True)) == expected
    codec, channels, ways = expected
    assert _planned(_piece(*padding, loose=True), _piece(*track)) == (
        codec, channels, ways[::-1])


@pytest.mark.parametrize("codec", ["mp3", "aac"])
def test_the_odd_file_of_a_book_is_encoded_like_the_rest(codec):
    assert _planned(_piece(codec, 2), _piece(codec, 1, loose=True),
                    _piece(codec, 2, rate=44100, loose=True)) == (
        codec, 2, [COPY, ENCODE, ENCODE])


def test_mono_opus_in_a_stereo_book_is_not_encoded():
    assert _planned(_piece("opus", 1), _piece("opus", 2)) == (
        "opus", 2, [WIDEN, COPY])


def test_an_aac_ffmpeg_does_not_make_is_not_joined_with_plain_aac():
    odd = _piece("aac", 2, profile="HE-AAC")
    assert _planned(odd, odd) == ("aac", 2, [COPY, COPY])
    assert _planned(odd, _piece("aac", 2, loose=True)) == (
        "opus", 2, [ENCODE, ENCODE])


def test_sounds_at_two_rates_are_not_copied_together():
    assert _planned(_piece("ac3", 2), _piece("ac3", 2, rate=44100)) == (
        "opus", 2, [ENCODE, ENCODE])


def test_flac_keeps_the_rate_of_the_track_itself():
    made = audiostitch.plan([_piece("flac", 2, rate=44100),
                             _piece("ac3", 2, loose=True)])
    assert (made.codec, made.rate) == ("flac", 44100)


def test_nothing_to_join_is_said():
    with pytest.raises(audiostitch.NotJoined):
        audiostitch.plan([])
