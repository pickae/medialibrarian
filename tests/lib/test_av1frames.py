"""Tests for medialib.lib.av1frames and mkvpackets - grain written into an encoded stream.

The stream is a real one, of 48 frames with some stored hidden, by an encoder that
describes grain of its own. What a decoder makes of it is
tests/lib/test_grainmatch_media.py's to say.
"""

import os
import random
from pathlib import Path

import pytest

from medialib.lib import av1frames, mkvpackets

pytestmark = pytest.mark.pure

FILM = os.path.join(os.path.dirname(__file__), "..", "data", "av1", "grainy.mkv")
GRAIN = av1frames.Grain(((0, 20), (128, 40), (255, 10)), ((0, 9),), ((64, 5), (200, 7)), 10,
                        tuple(range(-12, 12)), (3,) * 24, (-128, *[0] * 22, 127))


def _packets(path=FILM):
    return list(mkvpackets.read(str(path)))


def _frames(packets):
    stream = av1frames.Stream()
    return stream, [stream.packet(packet.data) for packet in packets]


def _written(grain_of, dest):
    stream, frames = _frames(_packets())
    writer, read = av1frames.Writer(), iter(frames)
    mkvpackets.rewrite(
        FILM, str(dest),
        lambda packet: writer.packet(packet, next(read), stream.sequence.mono, grain_of),
        lambda kept: kept[:4] + writer.packet(kept[4:], [], False, grain_of))
    return _packets(dest)


def test_every_frame_of_the_stream_is_found():
    stream, frames = _frames(_packets())
    assert (stream.sequence.width, stream.sequence.height) == (192, 128)
    assert stream.count == 48
    shown = [one.shown[0] for coded in frames for one in coded if one.shown]
    assert sorted(shown) == list(range(48))
    assert any(len(coded) > 1 for coded in frames), "no frame is stored hidden"
    assert [at for at, coded in enumerate(frames) if any(one.key for one in coded)] == [0, 24]


def test_the_grain_is_written_and_read_again(tmp_path):
    packets = _written(lambda shown: (GRAIN, 1000 + shown), tmp_path / "out.mkv")
    before = _packets()
    assert [one.time for one in packets] == [one.time for one in before]
    stream, frames = _frames(packets)
    assert stream.count == 48
    # The same grain once more changes nothing: what was written is read to its end.
    again = av1frames.Writer()
    for packet, coded in zip(packets, frames, strict=True):
        assert again.packet(packet.data, coded, False,
                            lambda shown: (GRAIN, 1000 + shown)) == packet.data


def test_only_the_grain_changes(tmp_path):
    """Taking the grain out of the stream that got some and out of the one it was made
    from leaves the same."""
    _written(lambda shown: (GRAIN, random.Random(shown).randrange(1 << 16)),
             tmp_path / "out.mkv")

    def bare(path):
        packets = _packets(path)
        stream, frames = _frames(packets)
        writer = av1frames.Writer()
        return [writer.packet(packet.data, coded, stream.sequence.mono, lambda shown: None)
                for packet, coded in zip(packets, frames, strict=True)]
    assert bare(tmp_path / "out.mkv") == bare(FILM)


def test_what_is_no_av1_is_refused():
    with pytest.raises(av1frames.Unreadable):
        # A frame before any sequence header.
        av1frames.Stream().packet(bytes([6 << 3 | 2, 3, 0x10, 0, 0]))


def test_what_is_no_matroska_is_refused(tmp_path):
    (tmp_path / "film.mkv").write_bytes(b"not a film at all")
    with pytest.raises(mkvpackets.Unreadable):
        _packets(tmp_path / "film.mkv")


def test_a_film_cut_short_is_read_to_where_it_ends_or_refused(tmp_path):
    whole = Path(FILM).read_bytes()
    (tmp_path / "film.mkv").write_bytes(whole[:len(whole) // 2])
    try:
        assert len(_packets(tmp_path / "film.mkv")) < 48
    except mkvpackets.Unreadable:
        pass
