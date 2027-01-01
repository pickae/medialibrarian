"""How much of a film's noise to take out before it is encoded.

The encoder's noise removal cannot tell weave, wool or skin from grain. In a film
with real grain that is a price worth paying: the grain costs most of the file and
is given back afterwards. In a clean one it takes the fabric and saves little.

What separates the two is what the noise costs, so that is measured: a second of
picture at a few places is encoded very small with nothing removed. Grain stays
expensive even there, and fine texture does not.
"""

from __future__ import annotations

import statistics
import subprocess
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

from medialib.lib import safety

__all__ = ["PLACES", "WEAK_LEVEL", "Removal", "cost", "removal"]

# Where the film is looked at, as shares of its length. A grainy film has quiet scenes
# and a clean one busy ones, up to three times apart: it takes this many for the median
# to come out alike wherever they fall.
PLACES = tuple(0.08 + 0.06 * step for step in range(15))

# A second of film at 24 fps.
_FRAMES = 24
_EXCERPT_TIMEOUT = 60.0

# The level is far above any used for real, and the settings are spelled out
# because the SVT-AV1 builds have defaults of their own.
_LEVEL = 38
_PRESET = 8
_PARAMS = ("tune=0:enable-variance-boost=1:variance-boost-strength=2:"
           "variance-octile=6:qp-scale-compress-strength=1:enable-dlf=2:"
           "sharpness=1:enable-qm=1:qm-max=15:keyint=10s:irefresh-type=2")

# The size those levels are given for.
_REFERENCE = 3840 * 2160

# Megabits for a second: up to the first the film is treated as clean, from the
# second on as grainy, and in between by degrees.
_CLEAN = 7.0
_GRAINY = 13.0

# What a clean film gets: the film-grain level its noise is removed at, and how
# many quality levels softer it is encoded, since what is no longer removed has to
# be paid for. That is all of them from _WORTH_IT levels of removal saved on, and
# fewer where there was little to save.
WEAK_LEVEL = 4
_SOFTER = 4
_WORTH_IT = 10


class Removal(NamedTuple):
    """The film-grain ``level`` to remove noise at, and how many quality levels
    ``softer`` to encode."""

    level: int
    softer: int


def removal(level: int, megabits: float) -> Removal:
    """What a film measured at grain ``level`` gets, whose noise costs
    ``megabits``."""
    if level <= WEAK_LEVEL or megabits >= _GRAINY:
        return Removal(level, 0)
    clean = min(1.0, (_GRAINY - megabits) / (_GRAINY - _CLEAN))
    # By ratio: the step from 4 to 8 takes about as much as the one from 8 to 16.
    return Removal(round(level * (WEAK_LEVEL / level) ** clean),
                   round(_SOFTER * clean
                         * min(1.0, (level - WEAK_LEVEL) / _WORTH_IT)))


def cost(source: str, duration: float, width: int, height: int,
         binary: str = "ffmpeg", decode: Sequence[str] = (), first: str = "",
         lanes: int = 1, fps: float = float(_FRAMES)) -> float | None:
    """What a second of ``source`` takes with nothing removed, in megabits at
    2160p, or None where half the places or more could not be measured. ``first``
    is a filter the encode puts the picture through as well."""
    if duration <= 0 or width <= 0 or height <= 0:
        return None
    effective_fps = fps if fps > 0 else float(_FRAMES)

    def one(place: float) -> float:
        if safety.abort_requested():
            return 0.0
        return _bits(source, duration * place, binary, decode, first,
                     fps=effective_fps)

    with ThreadPoolExecutor(max(1, min(lanes, len(PLACES)))) as pool:
        found = [bits for bits in pool.map(one, PLACES) if bits]
    if len(found) * 2 <= len(PLACES) or safety.abort_requested():
        return None
    return statistics.median(found) * _REFERENCE / (width * height) / 1e6


def _ivf_frame_count(data: bytes) -> int:
    """Count encoded frames in an IVF bitstream, or 0 for non-IVF data."""
    if len(data) < 32 or data[:4] != b"DKIF":
        return 0
    pos = int.from_bytes(data[6:8], "little")
    if pos < 32:
        pos = 32
    count = 0
    total = len(data)
    while pos + 12 <= total:
        size = int.from_bytes(data[pos:pos + 4], "little")
        pos += 12 + size
        if pos > total:
            break
        count += 1
    return count


def _bits(source: str, start: float, binary: str, decode: Sequence[str],
          first: str, fps: float = float(_FRAMES),
          timeout: float = _EXCERPT_TIMEOUT) -> float:
    filters = ",".join(part for part in (first, "format=yuv420p10le") if part)
    effective_fps = fps if fps > 0 else float(_FRAMES)

    def encode(flags: Sequence[str]) -> float:
        try:
            ran = subprocess.run(
                [binary, "-nostdin", "-hide_banner", "-v", "error", *flags,
                 "-ss", "%.3f" % start, "-i", source, "-map", "0:v:0",
                 "-vf", filters, "-frames:v", "%d" % _FRAMES,
                 "-c:v", "libsvtav1", "-preset", "%d" % _PRESET,
                 "-crf", "%d" % _LEVEL, "-svtav1-params", _PARAMS,
                 "-f", "ivf", "-"],
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, check=False, timeout=timeout)
        except (OSError, subprocess.TimeoutExpired):
            return 0.0
        if ran.returncode or not ran.stdout:
            return 0.0
        frames = _ivf_frame_count(ran.stdout) or _FRAMES
        return (8.0 * len(ran.stdout)) / (frames / effective_fps)

    got = encode(decode)
    if decode and not got:
        got = encode(())
    return got
