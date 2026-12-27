"""Tests for medialib.lib.channellayout: which layout Opus holds a sound in."""

import re

import pytest

from medialib.lib import channellayout

# What ffmpeg calls the speakers of each layout the tables name.
SPEAKERS = {
    "2.1": "FL FR LFE", "3.0": "FL FR FC", "3.0(back)": "FL FR BC",
    "4.0": "FL FR FC BC", "quad": "FL FR BL BR", "quad(side)": "FL FR SL SR",
    "3.1": "FL FR FC LFE", "5.0": "FL FR FC BL BR",
    "5.0(side)": "FL FR FC SL SR", "4.1": "FL FR FC LFE BC",
    "5.1": "FL FR FC LFE BL BR", "5.1(side)": "FL FR FC LFE SL SR",
    "6.0": "FL FR FC BC SL SR", "6.1": "FL FR FC LFE BC SL SR",
    "6.1(back)": "FL FR FC LFE BL BR BC", "7.0": "FL FR FC BL BR SL SR",
    "7.1": "FL FR FC LFE BL BR SL SR",
}


@pytest.mark.parametrize("layout", SPEAKERS)
def test_every_speaker_of_a_named_layout_is_kept(layout):
    speakers = SPEAKERS[layout].split()
    held = channellayout.opus(len(speakers), layout)
    assert held is not None
    if held.args[0] != "-af":
        assert held.channels == len(speakers)
        return
    wide, *moves = held.args[1].removeprefix("pan=").split("|")
    into = [move.split("=")[0] for move in moves]
    assert len(SPEAKERS[wide].split()) == held.channels > len(speakers)
    assert set(into) <= set(SPEAKERS[wide].split())
    assert len(into) == len(set(into))
    read = [re.sub(r".*[=*]", "", move) for move in moves]
    assert set(read) == set(speakers)


@pytest.mark.parametrize("channels", [1, 2])
def test_mono_and_stereo_are_taken_as_they_are(channels):
    assert channellayout.opus(channels, "") == (channels,
                                                ("-ac", str(channels)))


@pytest.mark.parametrize("layout", ["", "6 channels"])
def test_a_layout_without_a_name_is_left_to_the_count(layout):
    assert not channellayout.is_named(layout)
    assert channellayout.opus(6, layout) == (6, ("-ac", "6"))


@pytest.mark.parametrize("channels,layout", [
    (3, ""), (4, "4 channels"),     # ffmpeg's default is one Opus refuses
    (6, "6.0(front)"), (8, "5.1.2"), (8, "7.1(wide)"),
    (6, "2.1"),                     # the count and the name disagree
    (12, "7.1.4")])
def test_a_layout_with_no_place_for_a_speaker_has_no_answer(channels, layout):
    assert channellayout.opus(channels, layout) is None
