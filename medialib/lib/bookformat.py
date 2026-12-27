"""Whether the files of one book can follow each other in one track, and what
each needs to be encoded to where they cannot.

A track keeps one format, one channel layout and one sample rate from end to
end. A book whose files differ in any of them is evened out: to the one layout
that holds every speaker of its files, and to the highest rate among them.
"""

from __future__ import annotations

import concurrent.futures
import os
from collections.abc import Callable, Iterable, Mapping
from typing import NamedTuple

from medialib.lib import audiostitch, channellayout, enums, formatting, mediaprobe

__all__ = ["Fit", "Shape", "account", "all_opus", "differences", "evened", "fits",
           "shape_of", "shapes_of"]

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


def shapes_of(paths: Iterable[str]) -> dict[str, Shape]:
    """The shape of each file, without those ffprobe finds no audio in."""
    paths = list(paths)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        found = zip(paths, pool.map(shape_of, paths), strict=True)
        return {path: shape for path, shape in found if shape is not None}


def _speakers(shape: Shape) -> tuple[int, int]:
    """The same for 5.1 and 5.1(side), which players do not tell apart."""
    return (shape.channels,
            channellayout.settled(shape.channels, shape.layout))


# What has to be the same for files to follow each other: its name, what is
# compared, and how a file's own is said.
_KINDS: tuple[tuple[str, Callable[[Shape], object],
                    Callable[[Shape], str]], ...] = (
    ("format", lambda one: (one.extension, one.codec, one.profile),
     lambda one: " ".join(filter(None, (one.codec, one.profile)))),
    ("channel layout", _speakers,
     lambda one: one.layout or "%d channels" % one.channels),
    ("sample rate", lambda one: one.rate, lambda one: "%d Hz" % one.rate),
)
# How many files are named before the rest is only counted.
_NAMED = 3


def differences(shapes: Mapping[str, Shape]) -> list[str]:
    """In what the files differ, in words; nothing for a book that can be
    joined as it is."""
    return [name for name, key, _ in _KINDS
            if len({key(one) for one in shapes.values()}) > 1]


def account(shapes: Mapping[str, Shape]) -> str:
    """In what the files differ, and which of them: what most are, then the
    others by name."""
    said = []
    for name, key, tell in _KINDS:
        sorts: dict[object, list[str]] = {}
        for path, one in shapes.items():
            sorts.setdefault(key(one), []).append(path)
        if len(sorts) < 2:
            continue
        most, *others = sorted(sorts.values(), key=len, reverse=True)
        parts = ["%d %s" % (len(most), tell(shapes[most[0]]))]
        for paths in others:
            names = ", ".join('"%s"' % os.path.basename(path)
                              for path in paths[:_NAMED])
            if len(paths) > _NAMED:
                names += " and %d more" % (len(paths) - _NAMED)
            parts.append("%d %s (%s)" % (len(paths), tell(shapes[paths[0]]),
                                         names))
        said.append("%s: %s" % (name, ", ".join(parts)))
    return "; ".join(said)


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


def evened(shapes: Mapping[str, Shape]) -> audiostitch.Plan | None:
    """How files of one format that differ become one track, encoding as few
    as possible: those that have the most channels, and the highest rate among
    these, stay as they are where the format allows it. None for files of
    different formats, except for the kinds of PCM, which are encoded anyway.
    """
    pcm = all(one.codec.startswith("pcm_") for one in shapes.values())
    if "format" in differences(shapes) and not pcm:
        return None
    channels, rate = max((one.channels, one.rate) for one in shapes.values())
    pieces = []
    for path, one in shapes.items():
        found = audiostitch.piece(
            path, loose=(one.channels, one.rate) != (channels, rate))
        if pcm:
            # FLAC takes it, as it does in a book of files that are alike.
            found = found._replace(
                loose=False, codec="pcm_s16le" if found.bits <= 16
                else "pcm_s24le")
        elif one.codec in ("flac", "alac"):
            found = found._replace(loose=False)
        pieces.append(found)
    return audiostitch.plan(pieces)
