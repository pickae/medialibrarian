"""How good and how large an encode of a stretch of film comes out: samples of it,
encoded for the purpose and scored against the source.

A :class:`Stretch` is read twice, with the same seek and for the same number of
frames: once by the encode (:func:`encode`) and once by the scoring
(:func:`score`). Both take the frames as they come, by their number and not by
their time, so a source whose times jump cannot put a frame against its
neighbour.

The score is XPSNR, which ffmpeg measures. It forgives blocks and bands of colour
where there is grain, so :func:`blurred` holds the two against each other with the
grain blurred away. A second opinion on single frames is
SSIMULACRA2 (:func:`second_opinion`). None of them knows film grain that a decoder adds from
grain that was kept, so encodes to be scored are made without synthesis.
"""

from __future__ import annotations

import math
import os
import re
import shlex
import statistics
import subprocess
from collections.abc import Sequence
from typing import NamedTuple

from medialib.lib import safety, toolcapture

__all__ = ["SAMPLES", "SAMPLE_SECONDS", "SCORER", "Encoded", "Stretch", "bitstream",
           "blurred", "encode", "low_end", "per_frame", "samples", "score", "second_opinion"]

# How many samples speak for a film, and how long each is.
SAMPLES = 20
SAMPLE_SECONDS = 4.0

SCORER = "ssimulacra2_rs"

# What a frame that came back unchanged scores, where XPSNR says infinite.
_PERFECT = 100.0

# The raw stream each encoder writes. A container would add bytes that are not
# the encoder's, and its own times.
_STREAMS = {"av1": "obu", "x265": "hevc", "hevc": "hevc", "x264": "h264",
            "h264": "h264"}

_FRAME = re.compile(r"^n:\s*\d+\s+XPSNR y:\s*(\S+)\s+XPSNR u:\s*(\S+)\s+"
                    r"XPSNR v:\s*(\S+)", re.MULTILINE)
_BLURRED_FRAME = re.compile(r"^n:\d+\s.*\bpsnr_avg:(\S+)", re.MULTILINE)


class Stretch(NamedTuple):
    """Where a stretch of a film starts, in seconds, and how many frames it has."""

    start: float
    frames: int


class Encoded(NamedTuple):
    """One encode of a stretch: its file, and the bits it takes."""

    path: str
    bits: int


def samples(seconds: float, rate: float, count: int = SAMPLES,
            length: float = SAMPLE_SECONDS) -> list[Stretch]:
    """``count`` stretches of ``length`` seconds spread over a film of
    ``seconds`` at ``rate`` frames a second: fewer where they would overlap.

    They stop short of both ends, which are logos, fades and credits."""
    frames = round(length * rate)
    if frames < 1 or seconds * rate < 1:
        return []
    room = 0.92 * seconds - length
    if room <= 0:
        return [Stretch(0.0, min(frames, math.floor(seconds * rate)))]
    count = min(count, 1 + math.floor(room / length))
    if count == 1:
        return [Stretch(round(0.04 * seconds + room / 2, 3), frames)]
    return [Stretch(round(0.04 * seconds + room * at / (count - 1), 3), frames)
            for at in range(count)]


def bitstream(args: str) -> str:
    """ffmpeg's name of the raw stream that the encoder named in ``args`` writes."""
    found = re.search(r"-c:v\s+(\S+)", args)
    for part, stream in _STREAMS.items():
        if found and part in found[1]:
            return stream
    raise ValueError("no raw stream is known for: " + args)


def _reading(source: str, stretch: Stretch) -> list[str]:
    return ["-ss", "%.3f" % stretch.start, "-i", source]


def encode(source: str, stretch: Stretch, args: str, dest: str,
           ffmpeg: str = "ffmpeg") -> Encoded | None:
    """The ``stretch`` of ``source`` encoded with ffmpeg's output arguments
    ``args``, filters included, as the raw stream ``dest``. None where it
    failed."""
    done = toolcapture.watched(
        [ffmpeg, "-nostdin", "-hide_banner", "-v", "error", "-y",
         *_reading(source, stretch), "-map", "0:v:0", *shlex.split(args),
         "-frames:v", str(stretch.frames), "-fps_mode", "passthrough",
         "-an", "-sn", "-dn", "-f", bitstream(args), dest],
        announce=False, stdin=subprocess.DEVNULL)
    try:
        size = os.path.getsize(dest)
    except OSError:
        return None
    if done.returncode != 0 or not size:
        safety.remove_quietly(dest)
        return None
    return Encoded(dest, 8 * size)


# ffmpeg's xpsnr reads rows as if they lay end to end in memory. Where they do
# not, which depends on the width and on the decoder, it takes 30 dB off. Black
# columns up to a whole number of rows' alignment, copied, make them do so.
_PACKED = "pad=ceil(iw/64)*64:ih,copy"


# What takes grain away and leaves whatever is eight pixels or larger.
_BLUR = "gblur=sigma=2"


def _side(number: int, filters: str, name: str) -> str:
    chain = ",".join(filter(None, (
        filters, "format=yuv420p10le", _PACKED, "settb=1/1000", "setpts=N")))
    return "[%d:v:0]%s[%s]" % (number, chain, name)


def per_frame(text: str) -> list[float]:
    """One score for each frame that XPSNR's statistics ``text`` lists: its
    three planes together, each by how many samples it has."""
    def error(value: str) -> float:
        return 0.0 if value == "inf" else 10 ** (-float(value) / 10)
    found = []
    for y, u, v in _FRAME.findall(text):
        lost = (4 * error(y) + error(u) + error(v)) / 6
        found.append(min(_PERFECT, -10 * math.log10(lost)) if lost else _PERFECT)
    return found


def score(source: str, stretch: Stretch, encoded: str, *, before: str = "",
          after: str = "", ffmpeg: str = "ffmpeg") -> list[float]:
    """How close each frame of ``encoded`` comes to the ``stretch`` of
    ``source`` it was made from, in dB. Empty where that cannot be told, which
    includes an encode with a frame too few.

    The two are compared as the filters ``before`` leave the source and
    ``after`` the encode: they have to come out the same size."""
    found = per_frame(_measured("xpsnr", source, stretch, encoded, before, after, ffmpeg))
    return found if len(found) == stretch.frames else []


def blurred(source: str, stretch: Stretch, encoded: str, *, before: str = "",
            after: str = "", ffmpeg: str = "ffmpeg") -> list[float]:
    """The same in PSNR with both pictures blurred: what is left is blocks, bands of
    colour and lost shapes, however much grain lies over them."""
    before, after = (",".join(filter(None, (filters, "format=yuv420p10le", _BLUR)))
                     for filters in (before, after))
    text = _measured("psnr", source, stretch, encoded, before, after, ffmpeg)
    found = [_PERFECT if value == "inf" else min(_PERFECT, float(value))
             for value in _BLURRED_FRAME.findall(text)]
    return found if len(found) == stretch.frames else []


def low_end(scores: Sequence[float]) -> float:
    """The 5th percentile: how bad the bad frames are, whatever one of them does."""
    return sorted(scores)[round(0.05 * (len(scores) - 1))]


def _measured(measure: str, source: str, stretch: Stretch, encoded: str, before: str,
              after: str, ffmpeg: str) -> str:
    """What ffmpeg's filter ``measure`` writes for each frame, "" where it failed."""
    done = toolcapture.watched(
        [ffmpeg, "-nostdin", "-hide_banner", "-v", "error",
         *_reading(source, stretch), "-i", encoded,
         "-filter_complex", ";".join((
             _side(0, before, "a"), _side(1, after, "b"),
             "[a][b]%s=stats_file=-:eof_action=endall[out]" % measure)),
         "-map", "[out]", "-frames:v", str(stretch.frames),
         "-fps_mode", "passthrough", "-f", "null", os.devnull],
        announce=False, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)
    return (done.stdout or b"").decode("ascii", "replace") if done.returncode == 0 else ""


def second_opinion(source: str, stretch: Stretch, encoded: str, folder: str, *,
                   before: str = "", after: str = "", frames: int = 2,
                   ffmpeg: str = "ffmpeg") -> float | None:
    """The mean SSIMULACRA2 of ``frames`` frames spread over the stretch, whose
    pictures go through ``folder``. None where it cannot be told."""
    numbers = sorted({stretch.frames * (at + 1) // (frames + 1)
                      for at in range(frames)})
    chosen = "select='%s'" % "+".join("eq(n,%d)" % one for one in numbers)
    pictures = []
    for side, reading, filters in (
            ("a", _reading(source, stretch), before), ("b", ["-i", encoded], after)):
        pattern = os.path.join(folder, side + "%d.png")
        done = toolcapture.watched(
            [ffmpeg, "-nostdin", "-hide_banner", "-v", "error", "-y", *reading,
             "-map", "0:v:0", "-vf", ",".join(filter(None, (chosen, filters))),
             "-frames:v", str(len(numbers)), "-fps_mode", "passthrough",
             "-pix_fmt", "rgb48be", pattern],
            announce=False, stdin=subprocess.DEVNULL)
        if done.returncode != 0:
            return None
        pictures.append([pattern % at for at in range(1, len(numbers) + 1)])
    told = [_compared(*pair) for pair in zip(*pictures, strict=True)]
    for path in (*pictures[0], *pictures[1]):
        safety.remove_quietly(path)
    sure = [one for one in told if one is not None]
    return statistics.fmean(sure) if len(sure) == len(numbers) else None


def _compared(source: str, result: str) -> float | None:
    done = toolcapture.watched([SCORER, "image", source, result], announce=False,
                               stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)
    found = re.search(r"Score:\s*(-?[\d.]+)",
                      (done.stdout or b"").decode("utf-8", "replace"))
    return float(found[1]) if done.returncode == 0 and found else None
