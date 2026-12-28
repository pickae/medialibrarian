"""A recording too long for whisper to hold, transcribed in parts.

Both whisper engines decode their whole input into memory before they start, as
16-bit and as 32-bit samples side by side: about 0.6 GB for every hour. A film
fits nearly anywhere; a collected-works audiobook of 300 hours fits nowhere. A
recording too long for the host's memory is cut at pauses into parts that fit, and
the transcripts of the parts are joined into the one it would have had.
"""

from __future__ import annotations

import math
import os
import re
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor

from medialib.lib import cuetimes, runlog, segments, toolcapture

__all__ = ["MOST_SECONDS", "count", "cut", "fits_whole", "joined", "longest_part"]

# What whisper holds of a recording, in bytes for a second of it: 16000 samples, as
# 16-bit ones, as 32-bit ones, and as 32-bit ones again while they are scaled.
_BYTES_A_SECOND = 16000 * (2 + 4 + 4)

# The longest recording transcribed whole on a host with memory to spare, in
# seconds, and the least any host is asked to hold.
MOST_SECONDS = 12 * 3600
_LEAST_SECONDS = 3600

# The longest part of one that is cut. Whisper works on the CPU through the whole of
# what it is handed before the GPU gets any of it, about as long as the GPU then
# needs: the GPU waits a minute for a part of this length, and most of ten for one
# of 12 hours.
_PART_SECONDS = 2 * 3600

# How far either side of a cut a pause is looked for, in seconds.
_LOOK_SECONDS = 60

# The parts' formats: the recording's own audio as it is, which costs no time and
# no quality, and for a codec Matroska does not take, what whisper hears of it.
_PART_CODECS = (("-c:a", "copy"),
                ("-ac", "1", "-ar", "16000", "-c:a", "flac"))


def longest_part(free_bytes: int, side_by_side: int = 1) -> int:
    """The longest recording handed to whisper whole on a host with ``free_bytes``
    of memory to spare, in seconds: what ``side_by_side`` of them hold is at most
    half of that, the rest being the model's and everyone else's."""
    held = free_bytes // 2 // max(side_by_side, 1) // _BYTES_A_SECOND
    return min(max(held, _LEAST_SECONDS), MOST_SECONDS)


def fits_whole(seconds: float, free_bytes: int) -> bool:
    """Whether whisper can hold a recording of ``seconds`` at all."""
    return seconds * _BYTES_A_SECOND < free_bytes


def count(seconds: float, longest: int) -> int:
    """How many parts a recording of ``seconds`` is transcribed in: 1 for one of at
    most ``longest``, which is short enough whole."""
    if seconds <= longest:
        return 1
    return math.ceil(seconds / min(longest, _PART_SECONDS))


def _cut_points(source: str, seconds: float, parts: int) -> list[float]:
    """Where the parts begin after the first, in seconds: in a pause near each
    even share, or at the share itself where none is heard."""
    def point(index: int) -> float:
        share = seconds * index / parts
        heard = toolcapture.run(
            ["ffmpeg", "-nostdin", "-hide_banner", "-copyts",
             "-ss", "%.3f" % (share - _LOOK_SECONDS),
             "-t", "%d" % (2 * _LOOK_SECONDS), "-i", source, "-map", "0:a:0",
             "-af", "silencedetect=noise=-30dB:d=0.3", "-f", "null", "-"],
            report=False)
        pauses = segments.silence_midpoints("\n".join(heard.output.lines()))
        return min((pause for pause in pauses if abs(pause - share) <= _LOOK_SECONDS),
                   key=lambda pause: abs(pause - share), default=share)

    # Opening a file of hundreds of hours takes seconds, most of them on one core.
    with ThreadPoolExecutor(min(8, runlog.cpu_count())) as pool:
        return list(pool.map(point, range(1, parts)))


def cut(source: str, seconds: float, parts: int, folder: str) -> list[tuple[str, float]]:
    """``source`` cut into ``parts`` in ``folder``, as (file, where it starts in
    seconds). Empty when it could not be cut."""
    points = _cut_points(source, seconds, parts)
    pattern = os.path.join(folder, "part%04d.mka")
    files = [pattern % index for index in range(parts)]
    for codec in _PART_CODECS:
        done = toolcapture.run(
            ["ffmpeg", "-nostdin", "-hide_banner", *toolcapture.ffmpeg_loglevel(),
             "-y", "-i", source, "-map", "0:a:0", "-map_chapters", "-1", *codec,
             "-f", "segment", "-segment_format", "matroska",
             "-segment_times", ",".join("%.3f" % point for point in points),
             "-reset_timestamps", "1", pattern], report=False)
        if done.ok and all(os.path.isfile(name) for name in files):
            return list(zip(files, [0.0, *points], strict=True))
    return []


_SRT_NUMBER = re.compile(r"^\d+$")


def joined(fmt: str, parts: Sequence[tuple[str, float]]) -> str:
    """The transcripts of the parts as one, ``parts`` being (text, where the part
    starts in seconds). ``fmt`` is txt, srt, vtt or tsv."""
    make: Callable[[str, int], str] = {
        "srt": _timed, "vtt": _timed, "tsv": _tabbed}.get(fmt, _plain)
    texts = [make(text, round(start * 1000)) for text, start in parts]
    if fmt == "srt":
        return _numbered(texts)
    if fmt == "vtt":
        bodies = [re.sub(r"\AWEBVTT[^\n]*\n+", "", text).strip("\n") for text in texts]
        return "WEBVTT\n\n" + "\n\n".join(filter(None, bodies)) + "\n"
    if fmt == "tsv":
        return "start\tend\ttext\n" + "".join(texts)
    return "".join(texts)


def _plain(text: str, _later: int) -> str:
    return text if not text or text.endswith("\n") else text + "\n"


def _timed(text: str, later: int) -> str:
    """Every cue's times moved on by ``later`` milliseconds."""
    comma = "," in text.partition("-->")[2].partition("\n")[0]

    def moved(found: re.Match) -> str:
        times = [cuetimes.srt_stamp(cuetimes.ms(*found.groups()[at:at + 4]) + later)
                 for at in (0, 4)]
        line = " --> ".join(times)
        return line if comma else line.replace(",", ".")

    return "\n".join(cuetimes.CUE_TIMING.sub(moved, line) if "-->" in line else line
                     for line in text.replace("\r", "").split("\n"))


def _numbered(texts: Sequence[str]) -> str:
    """The SRT cues of every part, numbered through."""
    cues: list[str] = []
    for text in texts:
        for block in re.split(r"\n{2,}", text.strip("\n")):
            lines = block.split("\n")
            if len(lines) > 1 and _SRT_NUMBER.match(lines[0].strip()):
                lines = lines[1:]
            if "-->" in lines[0]:
                cues.append("%d\n%s\n" % (len(cues) + 1, "\n".join(lines)))
    return "\n".join(cues)


def _tabbed(text: str, later: int) -> str:
    """Every row's start and end, in milliseconds, moved on by ``later``."""
    rows = []
    for line in text.replace("\r", "").split("\n"):
        start, _, rest = line.partition("\t")
        end, _, words = rest.partition("\t")
        if start.isdigit() and end.isdigit():
            rows.append("%d\t%d\t%s\n" % (int(start) + later, int(end) + later, words))
    return "".join(rows)
