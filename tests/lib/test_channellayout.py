"""Tests for medialib.lib.channellayout: which layout Opus holds a sound in."""

import re

import pytest

from medialib.lib import channellayout, enums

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


# (source layout, its channels) -> the channels Opus comes out with under each
# -d, and whether the sound is padded there. The rows of the help page.
OPUS_TABLE = {
    ("mono", 1): (1, 1, 1, 1),
    ("stereo", 2): (1, 2, 2, 2),
    ("2.1", 3): (1, 2, "6 padded", "6 padded"),
    ("3.1", 4): (1, 2, "6 padded", "6 padded"),
    ("4.0", 4): (1, 2, "6 padded", "6 padded"),
    ("4.1", 5): (1, 2, "6 padded", "6 padded"),
    ("3.0", 3): (1, 2, 3, 3),
    ("quad", 4): (1, 2, 4, 4),
    ("quad(side)", 4): (1, 2, 4, 4),
    ("5.0", 5): (1, 2, 5, 5),
    ("5.0(side)", 5): (1, 2, 5, 5),
    ("5.1", 6): (1, 2, 6, 6),
    ("5.1(side)", 6): (1, 2, 6, 6),
    ("6.0", 6): (1, 2, 6, "8 padded"),
    ("6.1(back)", 7): (1, 2, 6, "8 padded"),
    ("7.0", 7): (1, 2, 6, "8 padded"),
    ("6.1", 7): (1, 2, 6, 7),
    ("7.1", 8): (1, 2, 6, 8),
    ("7.1.4", 12): (1, 2, 6, 8),
    ("22.2", 24): (1, 2, 6, 8),
}


@pytest.mark.parametrize("source", OPUS_TABLE, ids=lambda key: key[0])
@pytest.mark.parametrize("column, downmix", enumerate(enums.AUDIO_DOWNMIXES))
def test_every_cell_of_the_downmix_table(source, column, downmix):
    layout, channels = source
    held = channellayout.opus_within(channels, layout,
                                     enums.AUDIO_DOWNMIXES[downmix])
    expected = OPUS_TABLE[source][column]
    padded = " padded" if held.args[:1] == ("-af",) else ""
    assert "%d%s" % (held.channels, padded) == str(expected)
    assert held.channels <= enums.AUDIO_DOWNMIXES[downmix]


@pytest.mark.parametrize("channels, layout, folded", [
    (3, "", 2), (4, "4 channels", 2), (6, "", 6), (6, "6.0(front)", 6),
    (8, "5.1.2", 8)])
def test_a_layout_opus_cannot_hold_is_folded(channels, layout, folded):
    held = channellayout.opus_within(channels, layout, 8)
    assert held == (folded, ("-ac", str(folded)))


@pytest.mark.parametrize("channels, layout, ceiling, expected", [
    (1, "mono", 8, (1, ())), (2, "stereo", 1, (1, ("-ac", "1"))),
    (3, "2.1", 8, (3, ())), (7, "7.0", 8, (7, ())),
    (8, "7.1", 6, (6, ("-ac", "6"))), (12, "7.1.4", 8, (8, ("-ac", "8"))),
    (6, "3.1.2", 8, (6, ("-ac", "6"))), (8, "5.1.2", 8, (8, ("-ac", "8"))),
    (8, "5.1.2", 6, (6, ("-ac", "6")))])
def test_aac_keeps_a_layout_it_takes_and_folds_the_rest(channels, layout,
                                                        ceiling, expected):
    assert channellayout.aac_within(channels, layout, ceiling) == expected


class TestOneLayoutForSeveral:
    @pytest.mark.parametrize("sounds, expected", [
        ([(1, "mono"), (1, "mono")], 1),
        ([(1, "mono"), (2, "stereo")], 2),
        ([(2, "stereo"), (6, "5.1(side)")], 6),
        ([(1, "mono"), (4, "quad")], 5),
        ([(2, "stereo"), (3, "2.1")], 6),
        ([(6, "5.1"), (7, "6.1")], 8),
        ([(2, "stereo"), (12, "7.1.4")], 8),
    ])
    def test_it_holds_every_speaker(self, sounds, expected):
        assert channellayout.common(sounds) == expected
        assert channellayout.common(sounds[::-1]) == expected

    @pytest.mark.parametrize("channels, layout, target, expected", [
        (2, "stereo", 2, "aformat=channel_layouts=stereo"),
        (1, "mono", 2, "aformat=channel_layouts=mono,pan=stereo|FL=FC|FR=FC"),
        (1, "mono", 6, "aformat=channel_layouts=mono,pan=5.1|FC=FC"),
        (2, "stereo", 6,
         "aformat=channel_layouts=stereo,pan=5.1|FL=FL|FR=FR"),
        (3, "2.1", 6, "pan=5.1|FL=FL|FR=FR|LFE=LFE"),
        (3, "2.1", 8, "pan=5.1|FL=FL|FR=FR|LFE=LFE,"
                      "pan=7.1|FL=FL|FR=FR|FC=FC|LFE=LFE|BL=BL|BR=BR"),
        (7, "6.1", 8, "aformat=channel_layouts=6.1,pan=7.1|FL=FL|FR=FR|FC=FC"
                      "|LFE=LFE|BL=0.7071*BC|BR=0.7071*BC|SL=SL|SR=SR"),
    ])
    def test_where_each_channel_goes(self, channels, layout, target,
                                     expected):
        assert channellayout.fitting(channels, layout, target) == expected

    def test_a_layout_without_room_is_refused(self):
        with pytest.raises(ValueError, match="no room"):
            channellayout.fitting(1, "mono", 4)
