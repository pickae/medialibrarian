"""Whether the files of one book can follow each other in one track, and what
each needs to be encoded to where they cannot.

A track keeps one format, one channel layout and one sample rate from end to
end. A book whose files differ in any of them is evened out: to the one layout
that holds every speaker of its files, and to the highest rate among them.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import NamedTuple

from medialib.lib import channellayout, enums, formatting, mediaprobe

__all__ = ["Fit", "Shape", "all_opus", "differences", "fits", "shape_of"]

# The most any of the encoders here takes.
_HIGHEST_RATE = 96000


class Shape(NamedTuple):
    """What a file's first audio track is."""

    extension: str
    codec: str
    profile: str
    channels: int
    layout: str
    rate: int


class Fit(NamedTuple):
    """What a file is encoded to so that it can follow the others."""

    channels: int
    # The ffmpeg filter that puts it into the book's layout.
    filter: str
    rate: int


def shape_of(path: str) -> Shape | None:
    """What ffprobe says of a file, None where it finds no audio in it."""
    streams = mediaprobe.document(
        path, "-select_streams", "a:0", "-show_entries",
        "stream=codec_name,profile,channels,channel_layout,sample_rate"
    ).get("streams") or []
    channels = int(formatting.awk_number(
        str(streams[0].get("channels") or ""))) if streams else 0
    if channels < 1:
        return None
    about = streams[0]
    return Shape(enums.lower_extension_of(os.path.basename(path)),
                 str(about.get("codec_name") or ""),
                 str(about.get("profile") or ""), channels,
                 str(about.get("channel_layout") or ""),
                 int(formatting.awk_number(
                     str(about.get("sample_rate") or ""))))


def _speakers(shape: Shape) -> tuple[int, int]:
    """The same for 5.1 and 5.1(side), which players do not tell apart."""
    return (shape.channels,
            channellayout.settled(shape.channels, shape.layout))


def differences(shapes: Mapping[str, Shape]) -> list[str]:
    """In what the files differ, in words; nothing for a book that can be
    joined as it is."""
    found = shapes.values()
    said = []
    if len({(one.extension, one.codec, one.profile) for one in found}) > 1:
        said.append("format")
    if len({_speakers(one) for one in found}) > 1:
        said.append("channel layout")
    if len({one.rate for one in found}) > 1:
        said.append("sample rate")
    return said


def all_opus(shapes: Mapping[str, Shape]) -> bool:
    """Whether every file is Opus in Ogg under one extension, so that nothing
    has to be encoded for them to have one layout."""
    return (all(one.codec == "opus" for one in shapes.values())
            and len({one.extension for one in shapes.values()}) == 1
            and {one.extension for one in shapes.values()} <= {"opus", "ogg"})


def fits(shapes: Mapping[str, Shape], ceiling: int) -> dict[str, Fit]:
    """What each file is encoded to, with at most ``ceiling`` channels."""
    held = {name: channellayout.opus_within(one.channels, one.layout, ceiling)
            for name, one in shapes.items()}
    target = channellayout.common(
        (one.channels, channellayout.NATIVE[one.channels])
        for one in held.values())
    rate = min(max(one.rate for one in shapes.values()), _HIGHEST_RATE)
    found = {}
    for name, one in shapes.items():
        count = held[name].channels
        if count < one.channels:
            native = channellayout.NATIVE[count]
            steps = "aformat=channel_layouts=%s" % native
            if count != target:
                steps += "," + channellayout.fitting(count, native, target)
        else:
            steps = channellayout.fitting(one.channels, one.layout, target)
        found[name] = Fit(target, steps, rate)
    return found
