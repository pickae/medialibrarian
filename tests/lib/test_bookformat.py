"""Tests for medialib.lib.bookformat."""

import pytest

from medialib.lib import bookformat

pytestmark = pytest.mark.pure


def _shapes(*described):
    layouts = {1: "mono", 2: "stereo", 6: "5.1"}
    return {str(at): bookformat.Shape(
        extension, codec, profile, channels,
        layouts.get(channels, more[0] if more else ""), rate)
        for at, (extension, codec, profile, channels, rate, *more)
        in enumerate(described)}


_MP3 = ("mp3", "mp3", "", 2, 44100)
_MONO = ("opus", "opus", "", 1, 48000)
_STEREO = ("opus", "opus", "", 2, 48000)


@pytest.mark.parametrize("files, expected", [
    ([_MP3, _MP3], []),
    ([_MP3, ("m4a", "aac", "LC", 2, 44100)], ["format"]),
    ([("m4a", "aac", "LC", 2, 44100), ("m4a", "aac", "HE-AAC", 2, 44100)],
     ["format"]),
    ([("m4a", "aac", "LC", 2, 44100), ("m4a", "alac", "", 2, 44100)],
     ["format"]),
    ([_MP3, ("mp3", "mp3", "", 1, 48000)], ["channel layout", "sample rate"]),
    ([_MONO, _STEREO], ["channel layout"]),
])
def test_in_what_files_differ(files, expected):
    assert bookformat.differences(_shapes(*files)) == expected


def test_two_names_of_one_layout_do_not_differ():
    shapes = _shapes(("opus", "opus", "", 6, 48000), _STEREO)
    one = shapes["0"]
    assert bookformat.differences(
        {"a": one, "b": one._replace(layout="5.1(side)")}) == []


@pytest.mark.parametrize("files, expected", [
    ([_MONO, _STEREO], True), ([_MONO, _MP3], False),
    ([_MONO, ("ogg", "opus", "", 2, 48000)], False),
    ([("mka", "opus", "", 1, 48000), ("mka", "opus", "", 2, 48000)], False),
])
def test_only_opus_in_ogg_is_widened(files, expected):
    assert bookformat.all_opus(_shapes(*files)) is expected


@pytest.mark.parametrize("ceiling, channels, filters", [
    (1, 1, ["aformat=channel_layouts=mono",
            "aformat=channel_layouts=mono", "aformat=channel_layouts=mono"]),
    (2, 2, ["aformat=channel_layouts=mono,pan=stereo|FL=FC|FR=FC",
            "aformat=channel_layouts=stereo",
            "aformat=channel_layouts=stereo"]),
    (6, 6, ["aformat=channel_layouts=mono,pan=5.1|FC=FC",
            "aformat=channel_layouts=stereo,pan=5.1|FL=FL|FR=FR",
            "aformat=channel_layouts=5.1"]),
])
def test_what_each_file_is_made_to(ceiling, channels, filters):
    found = bookformat.fits(
        _shapes(("mp3", "mp3", "", 1, 22050), _MP3,
                ("flac", "flac", "", 6, 192000)), ceiling)
    assert [fit.filter for fit in found.values()] == filters
    assert {fit.channels for fit in found.values()} == {channels}
    # No encoder here takes more.
    assert {fit.rate for fit in found.values()} == {96000}


def test_a_folded_file_is_then_put_beside_a_wider_one():
    """Three channels nobody named are folded to stereo first."""
    found = bookformat.fits(_shapes(
        ("flac", "flac", "", 3, 48000), ("flac", "flac", "", 6, 48000)), 6)
    assert found["0"].filter == (
        "aformat=channel_layouts=stereo,"
        "aformat=channel_layouts=stereo,pan=5.1|FL=FL|FR=FR")


def test_the_account_names_the_files_most_are_not_like():
    shapes = {"/in/%02d.mp3" % at: bookformat.Shape(
        "mp3", "mp3", "", 1 if at < 5 else 2, "mono" if at < 5 else "stereo",
        44100) for at in range(12)}
    shapes["/in/11.mp3"] = shapes["/in/11.mp3"]._replace(rate=48000)
    assert bookformat.account(shapes) == (
        'channel layout: 7 stereo, 5 mono ("00.mp3", "01.mp3", "02.mp3" and '
        '2 more); sample rate: 11 44100 Hz, 1 48000 Hz ("11.mp3")')


def test_the_account_tells_two_codecs_of_one_extension_apart():
    assert bookformat.account(_shapes(
        ("m4a", "aac", "LC", 2, 44100), ("m4a", "alac", "", 2, 44100))) == (
        'format: 1 aac LC, 1 alac ("1")')
