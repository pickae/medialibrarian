"""Giving an Opus sound more channels without encoding it again.

An Opus sound of more than two channels is a bundle of small mono and stereo
streams, and its header says which speaker each feeds. A narrower sound's
streams can take their places in a wider bundle as they are, beside silent
ones: every sample stays what it was. Mono in stereo needs only a header that
says two channels.

The packets are those of RFC 6716, the bundles and the header those of
RFC 7845.
"""

from __future__ import annotations

import struct
from collections.abc import Callable
from typing import NamedTuple

from medialib.lib import oggopus

__all__ = ["BadPacket", "Head", "head_for", "packet_samples", "parse_head",
           "silence", "widen_file", "widener"]


class BadPacket(ValueError):
    """The bytes are no Opus packet, or no Opus header."""


class Head(NamedTuple):
    """An Opus header: how many channels there are, which stream feeds each,
    what is cut off the start (in samples at 48 kHz) and the output gain."""

    channels: int
    streams: int
    # How many of the streams are stereo; those come first.
    coupled: int
    # The decoded channel each speaker gets, in Vorbis speaker order.
    mapping: tuple[int, ...]
    skip: int = 0
    # Q7.8 dB, applied by every player.
    gain: int = 0
    rate: int = 48000

    def packed(self) -> bytes:
        plain = self.channels <= 2 and self.streams == 1
        head = b"OpusHead" + struct.pack(
            "<BBHIhB", 1, self.channels, self.skip, self.rate, self.gain,
            0 if plain else 1)
        if plain:
            return head
        return head + bytes([self.streams, self.coupled, *self.mapping])

    def same_layout(self, other: Head) -> bool:
        """Whether a decoder set up for this takes the other's packets."""
        return self[:4] == other[:4]


# The speakers of each channel count, in the order the header maps them.
_SPEAKERS = {
    1: ("FC",),
    2: ("FL", "FR"),
    3: ("FL", "FC", "FR"),
    4: ("FL", "FR", "BL", "BR"),
    5: ("FL", "FC", "FR", "BL", "BR"),
    6: ("FL", "FC", "FR", "BL", "BR", "LFE"),
    7: ("FL", "FC", "FR", "SL", "SR", "BC", "LFE"),
    8: ("FL", "FC", "FR", "SL", "SR", "BL", "BR", "LFE"),
}

# channels -> (streams, coupled, mapping), as ffmpeg's libopus writes them.
_BUNDLES = {
    1: (1, 0, (0,)),
    2: (1, 1, (0, 1)),
    3: (2, 1, (0, 2, 1)),
    4: (2, 2, (0, 1, 2, 3)),
    5: (3, 2, (0, 4, 1, 2, 3)),
    6: (4, 2, (0, 4, 1, 2, 3, 5)),
    7: (5, 2, (0, 4, 1, 2, 3, 5, 6)),
    8: (5, 3, (0, 6, 1, 2, 3, 4, 5, 7)),
}


def head_for(channels: int, skip: int = 0) -> Head:
    """The header of a sound of ``channels``, bundled as ffmpeg does it."""
    return Head(channels, *_BUNDLES[channels], skip)


def parse_head(packet: bytes) -> Head:
    """The header in a stream's first packet."""
    if len(packet) < 19 or packet[:8] != b"OpusHead" or packet[8] >> 4:
        raise BadPacket("no Opus header")
    _, channels, skip, rate, gain, family = struct.unpack("<BBHIhB",
                                                          packet[8:19])
    if family == 0:
        if channels not in (1, 2):
            raise BadPacket("an Opus header of %d channels" % channels)
        return Head(channels, *_BUNDLES[channels], skip, gain, rate)
    mapping = tuple(packet[21:21 + channels])
    if family != 1 or channels not in _BUNDLES or len(mapping) < channels:
        raise BadPacket("an Opus header of an unknown kind")
    return Head(channels, packet[19], packet[20], mapping, skip, gain, rate)


# The samples a frame holds at 48 kHz, by the packet's first byte.
_SILK = (480, 960, 1920, 2880)
_CELT = (120, 240, 480, 960)


def _frame_samples(toc: int) -> int:
    config = toc >> 3
    if config < 12:
        return _SILK[config & 3]
    if config < 16:
        return _SILK[config & 1]
    return _CELT[config & 3]


def packet_samples(packet: bytes) -> int:
    """How long a packet plays, in samples at 48 kHz. That of a bundle too:
    its streams are all of one length, and the first one's start is its own."""
    if not packet:
        raise BadPacket("an empty packet")
    code = packet[0] & 3
    if code == 3 and len(packet) < 2:
        raise BadPacket("a packet without its count of frames")
    count = packet[1] & 63 if code == 3 else (1, 2, 2)[code]
    return count * _frame_samples(packet[0])


def _length_at(data: bytes, at: int) -> tuple[int, int]:
    """The length written at ``at``, and where what follows it starts."""
    first = data[at]
    if first < 252:
        return first, at + 1
    return first + 4 * data[at + 1], at + 2


def _length(size: int) -> bytes:
    if size < 252:
        return bytes([size])
    low = 252 + (size & 3)
    return bytes([low, (size - low) >> 2])


class _Parsed(NamedTuple):
    toc: int
    frames: tuple[bytes, ...]


def _parse(data: bytes, at: int, delimited: bool) -> tuple[_Parsed, int]:
    """The packet at ``at`` and where the next one starts. One that is not
    ``delimited`` runs to the end. Its padding is left out."""
    toc = data[at]
    code = toc & 3
    at += 1
    count, padding, varied = (1, 2, 2, 0)[code], 0, code == 2
    if code == 3:
        said = data[at]
        at += 1
        count, varied = said & 63, bool(said & 128)
        if said & 64:
            while True:
                more = data[at]
                at += 1
                padding += min(more, 254)
                if more < 255:
                    break
        if not count:
            raise BadPacket("a packet of no frames")
    sizes = []
    for _ in range(count - 1 if varied else 0):
        size, at = _length_at(data, at)
        sizes.append(size)
    if delimited:
        size, at = _length_at(data, at)
        sizes = [*sizes, size] if varied else [size] * count
    else:
        left = len(data) - padding - at
        if varied:
            sizes.append(left - sum(sizes))
        else:
            if left % count:
                raise BadPacket("frames that do not fill their packet")
            sizes = [left // count] * count
    if min(sizes) < 0 or at + sum(sizes) + padding > len(data):
        raise BadPacket("a packet that is cut off")
    frames = []
    for size in sizes:
        frames.append(data[at:at + size])
        at += size
    return _Parsed(toc, tuple(frames)), at + padding


def _packed(packet: _Parsed, delimited: bool) -> bytes:
    toc, frames = packet.toc & ~3, packet.frames
    sizes = [len(frame) for frame in frames]
    varied = len(set(sizes)) > 1
    if len(frames) == 1:
        head = bytes([toc])
    elif len(frames) == 2:
        head = bytes([toc | (2 if varied else 1)])
    else:
        head = bytes([toc | 3, len(frames) | (128 if varied else 0)])
    if varied:
        head += b"".join(map(_length, sizes[:-1]))
    if delimited:
        head += _length(sizes[-1])
    return head + b"".join(frames)


def _split(packet: bytes, streams: int) -> list[_Parsed]:
    """The packets a bundle's packet is made of."""
    found = []
    at = 0
    try:
        for number in range(streams):
            one, at = _parse(packet, at, number < streams - 1)
            found.append(one)
    except IndexError:
        raise BadPacket("a packet that is cut off") from None
    return found


def _bundled(packets: list[_Parsed]) -> bytes:
    return b"".join([_packed(one, True) for one in packets[:-1]]
                    + [_packed(packets[-1], False)])


# A frame that says it is silent. An empty one would not do: a decoder takes
# it for a lost one and goes on with the sound that came before it.
_SILENT_FRAME = b"\xff\xfe"


def _silent(samples: int, stereo: bool) -> _Parsed:
    for kind in (3, 2, 1, 0):
        if samples % _CELT[kind] == 0:
            return _Parsed(((28 + kind) << 3) | (4 if stereo else 0),
                           (_SILENT_FRAME,) * (samples // _CELT[kind]))
    raise BadPacket("no packet lasts %d samples" % samples)


def silence(head: Head, samples: int) -> bytes:
    """A packet of ``samples`` that is silent on every channel."""
    return _bundled([_silent(samples, number < head.coupled)
                     for number in range(head.streams)])


def _places(source: Head, target: Head) -> list[int | None] | None:
    """Which of the source's streams each of the target's is, None for a
    silent one. None where a stream of the source has no place."""
    def fed(head: Head) -> dict[int, str]:
        return dict(zip(head.mapping, _SPEAKERS[head.channels], strict=True))

    def speakers(head: Head) -> list[tuple[str | None, ...]]:
        by_channel = fed(head)
        return [((by_channel.get(2 * number), by_channel.get(2 * number + 1))
                 if number < head.coupled
                 else (by_channel.get(head.coupled + number),))
                for number in range(head.streams)]

    if source.channels == 1 and target.channels == 2:
        # A decoder set up for stereo plays a mono packet on both sides.
        return [0] if target.streams == source.streams == 1 else None
    wanted, given = speakers(target), speakers(source)
    if any(one not in wanted for one in given):
        return None
    return [given.index(one) if one in given else None for one in wanted]


def widener(source: Head, target: Head) -> Callable[[bytes], bytes] | None:
    """What makes a packet of a ``source`` stream one of a ``target`` stream,
    or None where a speaker of it has no stream of its own there. The gain is
    not looked at. A packet it cannot take raises BadPacket."""
    if source.same_layout(target):
        return bytes
    places = _places(source, target)
    if places is None:
        return None
    if target.streams == 1:
        return bytes

    def widen(packet: bytes) -> bytes:
        given = _split(packet, source.streams)
        if any(one.toc >> 3 < 16 and _frame_samples(one.toc) == 480
               for one in given):
            raise BadPacket("speech in frames of 10 ms, which ffmpeg decodes "
                            "wrongly beside another stream")
        samples = packet_samples(packet)
        return _bundled([
            _silent(samples, number < target.coupled) if place is None
            else given[place] for number, place in enumerate(places)])

    return widen


def widen_file(source: str, dest: str, channels: int) -> bool:
    """An Ogg Opus file with ``channels``, its tags, cover and length kept.
    False, and nothing written, where it cannot be had without encoding."""
    try:
        with open(source, "rb") as handle:
            first, tags, *audio = oggopus.packets(handle)
            handle.seek(0)
            position = oggopus.last_position(handle)
        head = parse_head(first)
        target = head_for(channels)._replace(skip=head.skip, gain=head.gain,
                                             rate=head.rate)
        widen = widener(head, target)
        if widen is None:
            return False
        made = [(widen(packet), packet_samples(packet)) for packet in audio]
    except (BadPacket, oggopus.NotOggOpus, ValueError):
        return False
    whole = sum(samples for _, samples in made)
    # Less than the packets hold, by up to the longest one: the end is trimmed.
    end = position if 0 < whole - position <= 5760 else None
    with open(dest, "wb") as handle:
        oggopus.write(handle, target.packed(), tags, made, end)
    return True
