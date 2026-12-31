"""The grain a film lost in its AV1 encode, measured and given back as AV1's own.

An encoder keeps little of a film's grain. AV1 can describe grain in the frame headers
instead, for every decoder to draw, which costs next to nothing. This measures how much
grain the encode has lost, scene by scene and by brightness, and writes a description of
just that much, in place of any the encoder wrote. The picture data stays as it is.

How it is measured. The same frames of the source and of the encode, without the grain
a decoder would add, are compared in the flat blocks of the picture, where what varies
is grain and not detail. Only what a blur a few pixels wide takes away is looked at, so
that neither a shift in brightness nor the shading of a wall is taken for grain. What the
source's variance has over the encode's is what was lost. It is the variances that are
compared, and not one picture subtracted from the other: that difference also holds what
the encode drew wrongly, and counted 15 to 60 % too much.

How it is drawn. AV1 makes a pixel's grain follow that of the ones before it, by a filter.
The filter is the one whose grain has the texture of the lost grain: how alike two pixels
are by how far they are apart, along rows and along columns, which differ where the film
was shot through a lens that squeezed it.

A few frames speak for a scene, so its measure is pulled towards that of the film, the more
the less there was to measure in it.
"""

from __future__ import annotations

import bisect
import concurrent.futures
import itertools
import math
import os
import random
import shlex
import subprocess
from collections.abc import Sequence
from typing import TYPE_CHECKING, NamedTuple

from medialib.lib import (
    av1frames,
    decodepool,
    mkvpackets,
    pausecontrol,
    safety,
    scenecuts,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

    import numpy as np

__all__ = ["Failed", "Matched", "match"]

# Grain is added until there is this much of it for every bit of the source's: a little
# more, as the encode's own remainder is softer than grain and does not look like any.
STRENGTH = 1.2

# How many places of a film are measured, and how many frames at each. They are the
# first after a keyframe of the encode, which are read at once; the keyframe itself
# keeps more of the grain than the frames around it. Two frames at a place rather
# than three: a third less reading and computing per place - measured on real
# films as 6 to 14 % off the phase's wall time and a third off its CPU - while
# the grain that comes back out renders within a few percent of what three frames
# describe.
_PLACES = 400
_FRAMES = 2

_BLOCK = 32
# The share of a frame's blocks that is measured in any case, in each of the bands of
# brightness it has, and the spread, in 10 bits, above which a block is never flat.
# Grain differs from place to place, most in old film, and the flattest blocks are the
# ones with the least of it. So a block is measured as well when the encode's spread in
# it is within the source's grain: what little detail it can have lost there does not
# count beside the grain.
_FLAT = 0.25
_FLAT_LIMIT = 24.0
_BANDS = 8
# Brightness, in steps of 16 of 10 bits. Below black and above white there is no grain.
_LEVELS = 64
_DARKEST, _LIGHTEST = 4, 58
# How far a step's measure reaches into its neighbours', in steps, and how many blocks
# of the film's own measure each scene starts with.
_REACH = 0.8
_PRIOR = 64
# How much stronger or weaker than the film's a scene's grain can come out.
_FARTHEST = 3.0
# Chroma that lost less than this, in 10 bits, lost none: it is the measure's own noise,
# and coloured specks in a film without colour are seen.
_LEAST_CHROMA = 0.5

# The pixels that a grain filter can follow, as rows and columns away, in AV1's order.
_FOLLOWED = [(row, col) for row in range(-3, 1) for col in range(-3, 4)
             if row < 0 or col < 0]
# The strength of AV1's grain before any filter, in 10 bits.
_DRAWN = 128.0
# The most points AV1 takes for the strength by brightness.
_LUMA_POINTS, _CHROMA_POINTS = 14, 10


class Failed(Exception):
    """The grain could not be matched, and why."""


class Matched(NamedTuple):
    """What was done: the grain that the encode lost, luma's and as a share of the
    source's (None where the source has none), the scenes, and how many of the places
    were measured."""

    lost: float
    share: float | None
    scenes: int
    places: int


# --- measuring ----------------------------------------------------------------

def _detrended(blocks: np.ndarray) -> np.ndarray:
    """(blocks, n, n) less each block's mean and slope."""
    import numpy as np

    side = blocks.shape[-1]
    ramp = np.arange(side, dtype=np.float32) - (side - 1) / 2
    norm = float((ramp ** 2).sum() * side)
    rest = blocks - blocks.mean(axis=(1, 2), keepdims=True)
    across = np.einsum("bij,j->b", rest, ramp) / norm
    down = np.einsum("bij,i->b", rest, ramp) / norm
    return rest - across[:, None, None] * ramp - down[:, None, None] * ramp[:, None]


def _blocks(plane: np.ndarray, side: int) -> np.ndarray:
    import numpy as np

    rows, cols = plane.shape[0] // side, plane.shape[1] // side
    return (plane[:rows * side, :cols * side].reshape(rows, side, cols, side)
            .swapaxes(1, 2).reshape(-1, side, side).astype(np.float32))


# The blur is the mean of this many pixels, along rows and along columns, twice.
_WIDE = 5


def _fine(plane: np.ndarray) -> np.ndarray:
    """What the blur takes away of a picture."""
    import numpy as np

    picture = plane.astype(np.float32)
    left: np.ndarray = picture
    for axis in (0, 1, 0, 1):
        padded = np.pad(left, [(_WIDE // 2, _WIDE // 2) if one == axis else (0, 0)
                               for one in (0, 1)], mode="edge")
        size = left.shape[axis]
        left = np.sum([padded[at:at + size] if axis == 0 else padded[:, at:at + size]
                       for at in range(_WIDE)], axis=0) / _WIDE
    return picture - left


def _flat(luma: np.ndarray, had: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Which blocks of an encode are flat, and how bright each is. ``had`` is the
    variance of the source's grain in each."""
    import numpy as np

    mean = luma.mean(axis=(1, 2))
    spread = np.sqrt((_detrended(luma) ** 2).mean(axis=(1, 2)))
    usable = (mean >= 16 * _DARKEST) & (mean < 16 * _LIGHTEST) & (spread <= _FLAT_LIMIT)
    chosen = np.zeros(len(mean), dtype=bool)
    band = (mean * _BANDS / 1024).astype(int)
    for one in range(_BANDS):
        among = usable & (band == one)
        if among.any():
            flattest = among & (spread <= np.quantile(spread[among], _FLAT))
            chosen |= flattest | (among & (spread <= np.sqrt(had[flattest].mean())))
    return np.flatnonzero(chosen), mean


# What is summed for each step of brightness.
_BLOCKS, _LOST, _HAD = range(3)
# The farthest apart that two pixels a filter follows are, in rows or in columns.
_APART = 6


class _Sums(NamedTuple):
    """What was measured, summed over flat blocks: ``light`` by plane, by what it is, and
    by brightness; ``alike`` by plane and by the rows and the columns two pixels are
    apart: what they share of the variance that was lost."""

    light: np.ndarray
    alike: np.ndarray


def _none() -> _Sums:
    import numpy as np

    return _Sums(np.zeros((3, 3, _LEVELS)), np.zeros((3, _APART + 1, _APART + 1)))


def _added(several: Iterable[_Sums]) -> _Sums:
    total = _none()
    for one in several:
        total = _Sums(total.light + one.light, total.alike + one.alike)
    return total


def _alike(blocks: np.ndarray) -> np.ndarray:
    """What two pixels of a block share, by the rows and the columns they are apart, to
    whichever side, summed over the blocks."""
    import numpy as np

    side = blocks.shape[-1]
    power = (np.abs(np.fft.rfft2(blocks, (2 * side, 2 * side))) ** 2).sum(axis=0)
    shared = np.fft.irfft2(power, (2 * side, 2 * side))
    near = np.arange(_APART + 1)
    pairs = (side - near)[:, None] * (side - near)[None, :]
    return (shared[np.ix_(near, near)] + shared[np.ix_(near, -near)]) / (2 * pairs)


def _sums(source: list, encode: list) -> _Sums:
    """What the source has over the encode in the flat blocks of a frame."""
    import numpy as np

    out = _none()
    chosen, mean = _flat(_blocks(encode[0], _BLOCK),
                         (_blocks(_fine(source[0]), _BLOCK) ** 2).mean(axis=(1, 2)))
    if not len(chosen):
        return out
    step = np.clip(mean[chosen] / 16, 0, _LEVELS - 1).astype(int)
    for plane in range(3):
        side = _BLOCK if plane == 0 else _BLOCK // 2
        theirs, ours = (_blocks(_fine(picture), side)[chosen]
                        for picture in (source[plane], encode[plane]))
        had, kept = ((rest ** 2).mean(axis=(1, 2)) for rest in (theirs, ours))
        for what, value in ((_BLOCKS, None), (_LOST, had - kept), (_HAD, had)):
            out.light[plane, what] = np.bincount(step, value, _LEVELS)
        out.alike[plane] = _alike(theirs) - _alike(ours)
    return out


def _low(picture: np.ndarray) -> np.ndarray:
    """The picture with its grain averaged away."""
    import numpy as np

    return _blocks(picture, 8).mean(axis=(1, 2)).astype(np.float32)


def _decoded(argv: list[str], width: int, height: int, count: int) -> list:
    """The first ``count`` frames that ffmpeg gives, plane by plane."""
    import numpy as np

    done = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-threads", "4", *argv, "-an", "-sn", "-dn",
         "-frames:v", str(count), "-fps_mode", "passthrough", "-f", "rawvideo", "-"],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    luma, chroma = width * height, ((width + 1) // 2) * ((height + 1) // 2)
    size = luma + 2 * chroma
    raw = np.frombuffer(done.stdout[:len(done.stdout) // (2 * size) * 2 * size], "<u2")
    half = ((height + 1) // 2, (width + 1) // 2)
    return [[frame[:luma].reshape(height, width),
             frame[luma:luma + chroma].reshape(half), frame[luma + chroma:].reshape(half)]
            for frame in raw.reshape(-1, size)]


class _Film(NamedTuple):
    """What a place is read from: the source and the filters its encode went
    through, the encode, its size, the times of its frames, and the decoder
    flags or slot pools this file settled on. ``source_offset`` is set when
    measuring a chunk whose timestamps start from zero rather than from the
    source's own clock."""

    source: str
    filters: str
    encode: str
    width: int
    height: int
    times: list
    accel: decodepool.DecodeAccel = ""
    encode_accel: decodepool.DecodeAccel | None = None
    source_offset: float | None = None


class ChunkMeasurement(NamedTuple):
    """Grain statistics and scene-cut timestamps measured from one encoded
    chunk, in source-timeline seconds, ready to merge into :func:`match`."""

    scene_times: tuple[float, ...]
    measured: tuple[tuple[float, _Sums], ...]


def _read(argv: list, film: _Film, count: int,
          accel: decodepool.DecodeAccel | None = None) -> list:
    """:func:`_decoded` of ``count`` frames, on the decoder the file settled
    on where there is one, and on the CPU's wherever that read comes up
    short: the ladder decides which decoder is preferred, never whether the
    measurement is right."""
    chosen = film.accel if accel is None else accel
    if isinstance(chosen, decodepool.DecodePool):
        with chosen.slot() as flags:
            if flags:
                at = argv.index("-i")
                got = _decoded(argv[:at] + shlex.split(flags) + argv[at:],
                               film.width, film.height, count)
                if len(got) >= count:
                    return got
                chosen.disable(flags)
    elif isinstance(chosen, str) and chosen:
        at = argv.index("-i")
        got = _decoded(argv[:at] + shlex.split(chosen) + argv[at:],
                       film.width, film.height, count)
        if len(got) >= count:
            return got
    return _decoded(argv, film.width, film.height, count)


def _measure(film: _Film, first: int) -> _Sums | None:
    """:func:`_sums` of the frames from ``first``, or None where the two do not show
    the same picture."""
    import numpy as np

    pausecontrol.wait_while_paused()
    if safety.abort_requested():
        return None
    # Between two frames, so that neither file's rounding of the time matters. The
    # source is read from a frame earlier to a frame later, to tell which are the same.
    before = (film.times[first - 1] + film.times[first]) / 2
    source_prev = (film.times[first - 1] if film.source_offset is None
                   else film.source_offset + (film.times[first - 1] - film.times[0]))
    earlier = source_prev - (film.times[first] - film.times[first - 1]) / 2
    chain = ",".join(filter(None, (film.filters, "format=yuv420p10le")))
    source = _read(["-ss", "%.4f" % max(0.0, earlier), "-i", film.source,
                    "-map", "0:v:0", "-vf", chain],
                   film, _FRAMES + 2, film.accel)
    encode = _read(["-export_side_data", "film_grain", "-seek_timestamp", "1",
                    "-ss", "%.4f" % before, "-i", film.encode,
                    "-map", "0:v:0", "-pix_fmt", "yuv420p10le"],
                   film, _FRAMES,
                   film.accel if film.encode_accel is None else film.encode_accel)
    if len(encode) < _FRAMES or len(source) < _FRAMES + 2:
        return None
    theirs, ours = [_low(one[0]) for one in source], [_low(one[0]) for one in encode]
    apart = [sum(float(np.mean((theirs[at + shift] - ours[at]) ** 2))
                 for at in range(_FRAMES)) for shift in range(3)]
    shift = min(range(3), key=lambda at: (apart[at] > 1.05 * min(apart), abs(at - 1)))
    # A picture that is the same but for its grain is within a level or two of 1023.
    if apart[shift] / _FRAMES > 100:
        return None
    return _added(_sums(source[at + shift], encode[at]) for at in range(_FRAMES))


def _places(keys: list[int], count: int) -> list[int]:
    """The frames to measure from: after keyframes, spread evenly over them, or
    spread over the film where it has few."""
    after = [key + 1 for key in keys if key + 1 + _FRAMES < count]
    if len(after) < 8:
        step = max(_FRAMES + 1, count // 8)
        after = sorted({*after, *range(1, max(2, count - _FRAMES - 1), step)})
        after = [first for first in after if first + _FRAMES < count]
    if len(after) <= _PLACES:
        return after
    return [after[at * len(after) // _PLACES] for at in range(_PLACES)]


# --- describing ---------------------------------------------------------------

def _near() -> np.ndarray:
    import numpy as np

    at = np.arange(_LEVELS)
    return np.exp(-0.5 * ((at[:, None] - at[None, :]) / _REACH) ** 2)


def _film_curve(sums: np.ndarray, what: int = _LOST) -> np.ndarray:
    """The variance lost (or had) at each step of brightness, over the whole film: what
    was measured there and just beside it, and between the steps where nothing was,
    a straight line."""
    import numpy as np

    near = _near()
    blocks, lost = near @ sums[_BLOCKS], near @ sums[what]
    seen = blocks >= 1
    if not seen.any():
        return np.zeros(_LEVELS)
    at = np.arange(_LEVELS)
    return np.maximum(np.interp(at, at[seen], (lost[seen] / blocks[seen])), 0)


def _scene_curve(sums: np.ndarray, film: np.ndarray, what: int = _LOST) -> np.ndarray:
    """The same of one scene, pulled towards the film's."""
    import numpy as np

    near = _near()
    curve = (near @ sums[what] + _PRIOR * film) / (near @ sums[_BLOCKS] + _PRIOR)
    return np.clip(curve, film / _FARTHEST ** 2, film * _FARTHEST ** 2)


def _points(curve: np.ndarray, most: int) -> tuple[tuple[int, int], ...]:
    """The strengths by brightness as few points with straight lines between them:
    the ones that are missed least are left out until ``most`` are left, and
    after that for as long as none is missed by a step."""
    import numpy as np

    at = np.minimum(np.arange(_LEVELS) * 4 + 2, 255)
    at[0], at[-1] = 0, 255
    kept = list(range(_LEVELS))
    while len(kept) > 2:
        missed = [max(abs(np.interp(at[left:right + 1], at[[left, right]],
                                    curve[[left, right]]) - curve[left:right + 1]))
                  for left, right in zip(kept, kept[2:], strict=False)]
        least = int(np.argmin(missed))
        if len(kept) <= most and missed[least] >= 1:
            break
        del kept[least + 1]
    return tuple((int(at[one]), int(round(float(curve[one])))) for one in kept)


def _filter(alike: np.ndarray) -> tuple[tuple[int, ...], float]:
    """The filter that draws grain whose pixels are as ``alike`` as these, and how strong
    the grain comes out of it, less what :func:`_fine` leaves out."""
    import numpy as np

    line = np.convolve(np.ones(_WIDE) / _WIDE, np.ones(_WIDE) / _WIDE)
    blur = -np.outer(line, line)
    blur[_WIDE - 1, _WIDE - 1] += 1
    size = 128
    seen = np.abs(np.fft.fft2(blur, (size, size))) ** 2
    taps = np.zeros(len(_FOLLOWED))
    if alike[0, 0] > 0:
        away = np.abs(np.array(_FOLLOWED))
        apart = np.abs(np.array(_FOLLOWED)[:, None] - np.array(_FOLLOWED)[None, :])
        beside = alike[away[:, 0], away[:, 1]] / alike[0, 0]
        among = alike[apart[..., 0], apart[..., 1]] / alike[0, 0]
        # What was measured can be the texture of no grain at all, or need more than AV1
        # can write: it is then taken for a mix with grain that has none.
        for plain in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0):
            mixed = among + plain * np.eye(len(among))
            if np.linalg.eigvalsh(mixed)[0] > 0.001:
                taps = np.round(128 * np.linalg.solve(mixed, beside))
                if np.abs(taps).max() <= 127:
                    break
        else:
            taps = np.zeros(len(_FOLLOWED))
    follows = np.zeros((size, size))
    follows[0, 0] = 1
    for (row, col), tap in zip(_FOLLOWED, taps, strict=True):
        follows[row, col] -= tap / 128
    drawn = seen / np.abs(np.fft.fft2(follows)) ** 2
    return tuple(int(tap) for tap in taps), math.sqrt(float(drawn.mean()))


def _described(sums: _Sums, film: _Sums, colour: bool) -> av1frames.Grain | None:
    """The grain for a scene that was measured as ``sums`` in a film measured as
    ``film``. None for none."""
    import numpy as np

    curves, filters = [], []
    for plane in range(3 if colour else 1):
        whole = _film_curve(film.light[plane])
        lost = _scene_curve(sums.light[plane], whole)
        had = _scene_curve(sums.light[plane], _film_curve(film.light[plane], _HAD), _HAD)
        # The source's grain and a little more, less what the encode kept of it.
        wanted = np.where(lost > 0, lost + (STRENGTH ** 2 - 1) * had, 0)
        blocks = max(1.0, float(film.light[plane, _BLOCKS].sum()))
        taps, stronger = _filter(sums.alike[plane] + film.alike[plane] * _PRIOR / blocks)
        curves.append(np.sqrt(wanted) / (_DRAWN * stronger))
        filters.append(taps)
    peak = max(float(curve.max()) for curve in curves)
    shift = 11
    while shift > 8 and peak * 2 ** shift > 255:
        shift -= 1
    scaled = [np.clip(curve * 2 ** shift, 0, 255) for curve in curves]
    if max(float(curve.max()) for curve in scaled) < 0.5:
        return None
    luma = _points(scaled[0], _LUMA_POINTS)
    if not colour:
        return av1frames.Grain(luma, (), (), shift, filters[0], (), ())
    return av1frames.Grain(luma, _points(scaled[1], _CHROMA_POINTS),
                           _points(scaled[2], _CHROMA_POINTS), shift, *filters)


# --- the whole ----------------------------------------------------------------

# How much of a film one ffmpeg scores when the whole of it is read. The
# standing share (scenecuts.FILM_SPAN) leaves a SHORT film reading as one or
# two spans on three threads each, most of the machine idle beside it - a
# minute of 2160p took longer to look for its cuts than the measurement beside
# it (quarter-minute spans found the same cuts in well under half the time,
# fifth-minute ones in rather more than that, and every one described the same
# grain). But once a film is long enough that the standing share alone fills
# the lanes, shrinking only multiplies the reads' starting costs: measured at
# 600 s, every span finer than the standing one came out level or slower. So
# the span shrinks toward a quarter of the film - never finer than a quarter
# of a minute - ONLY where the standing share would leave the lanes unfilled.
_MIN_SCENE_SPAN = 15.0


def _scene_span(duration: float, lanes: int) -> float:
    """How much of a ``duration``-second film one reader scores: the standing
    share whenever that alone fills the lanes, otherwise down toward a quarter
    of the film and no finer than :data:`_MIN_SCENE_SPAN`."""
    if duration >= lanes * scenecuts.FILM_SPAN:
        return scenecuts.FILM_SPAN
    return min(scenecuts.FILM_SPAN, max(_MIN_SCENE_SPAN, duration / 4))


def _scene_starts(encode: str, times: list, lanes: int,
                  decode_accel: decodepool.DecodeAccel = "") -> list[int]:
    """The first frame of each scene."""
    end = times[-1] + 1
    with concurrent.futures.ThreadPoolExecutor(lanes) as pool:
        frames = itertools.chain.from_iterable(scenecuts.film_frames(
            encode, end, pool, lanes, decode_accel_args=decode_accel,
            span=_scene_span(end, lanes)))
        cuts = [frame.time for frame, new in scenecuts.changes(frames) if new]
    # The scorer's times are rounded to the millisecond.
    return sorted({0, *(bisect.bisect_left(times, cut - 0.005) for cut in cuts
                        if cut < times[-1])})


def _of_scenes(starts: list[int], measured: dict) -> list:
    """The sums for each scene: of the places in it or, where there is none, of the
    nearest on either side."""
    firsts = sorted(measured)
    found = []
    for start, end in zip(starts, [*starts[1:], math.inf], strict=True):
        low, high = bisect.bisect_left(firsts, start), bisect.bisect_left(firsts, end)
        if low == high:
            low, high = max(0, low - 1), min(len(firsts), high + 1)
        found.append(_added(measured[first] for first in firsts[low:high]))
    return found


def measure_chunk(source: str, encode: str, *, source_offset: float = 0.0,
                  filters: str = "", lanes: int = 0,
                  decode_accel: decodepool.DecodeAccel = "",
                  whole_film: bool = False) -> ChunkMeasurement:
    """Measure the grain lost in one encoded chunk ``encode`` (whose timestamps
    run from zero, starting at ``source_offset`` seconds in ``source``).

    Designed to run as soon as a chunk finishes encoding so the heavy decoding
    and scene-cut detection overlap the remaining chunks, while :func:`match`
    still combines every chunk's statistics into one whole-film grain model.
    """
    lanes = lanes or max(2, (os.cpu_count() or 4) // 4)
    stream, times, frames = av1frames.Stream(), [], []
    try:
        for packet in mkvpackets.read(encode):
            frames.append(stream.packet(packet.data))
            times.append(packet.time)
    except (av1frames.Unreadable, mkvpackets.Unreadable, OSError) as failed:
        raise Failed("the chunk cannot be read: %s" % failed) from failed
    if not times:
        return ChunkMeasurement((), ())
    sequence = stream.sequence
    if sequence is None or stream.count != len(times):
        raise Failed("the chunk does not hold one frame in each packet")
    if sequence.sub_x != 1 or sequence.sub_y != 1:
        raise Failed("only 4:2:0 pictures can be measured")
    source_pool = decodepool.as_pool(decode_accel)
    encode_pool = decodepool.as_pool(decode_accel)
    film = _Film(source, filters, encode, sequence.width, sequence.height, times,
                 source_pool, encode_pool, source_offset)
    keys = [at for at, coded in enumerate(frames) if any(one.key for one in coded)]
    starts = ([0] if whole_film else
              _scene_starts(encode, times, lanes, encode_pool))
    places = _places(keys, len(times))
    with concurrent.futures.ThreadPoolExecutor(lanes) as pool:
        got = pool.map(lambda first: _measure(film, first), places)
        measured = {first: sums for first, sums in zip(places, got, strict=True)
                    if sums is not None}
    if safety.abort_requested():
        raise Failed("the run is being stopped")
    origin = times[0]
    scene_times = tuple(source_offset + (times[at] - origin) for at in starts)
    measured_times = tuple(
        (source_offset + (times[first] - origin), sums)
        for first, sums in sorted(measured.items()))
    return ChunkMeasurement(scene_times, measured_times)


def _merge_premeasured(premeasured: Sequence[ChunkMeasurement],
                       times: list[float],
                       whole_film: bool) -> tuple[list[int], dict[int, _Sums]]:
    """Map chunk-level :class:`ChunkMeasurement` results onto the frame indices
    of the re-joined whole-file encode ``times``."""
    measured: dict[int, _Sums] = {}
    scene_indices: set[int] = {0}
    last_time = times[-1] if times else 0.0
    for chunk in premeasured:
        if not whole_film:
            for when in chunk.scene_times:
                if when < last_time:
                    scene_indices.add(bisect.bisect_left(times, when - 0.005))
        for when, sums in chunk.measured:
            at = bisect.bisect_left(times, when - 0.005)
            if 0 <= at < len(times):
                measured[at] = (_added((measured[at], sums))
                                if at in measured else sums)
    starts = [0] if whole_film else sorted(scene_indices)
    return starts, measured


def match(source: str, encode: str, dest: str, *, filters: str = "",
          lanes: int = 0, decode_accel: decodepool.DecodeAccel = "",
          whole_film: bool = False,
          premeasured: Sequence[ChunkMeasurement] = ()) -> Matched:
    """``encode``, a Matroska file with an AV1 picture alone, written as ``dest`` with
    the grain that it lost of ``source``. ``filters`` are those the encode put the source
    through. ``decode_accel`` are the hardware decode flags (or sequence of rungs) this
    file settled on: the reads spread across available hardware decoders, retiring any
    rung that fails on a file and falling back to the CPU. ``whole_film`` (``-g film``)
    describes what is measured once for the whole film instead of scene by scene, and the
    reading that finds where the scenes begin is not done at all. ``premeasured`` holds
    per-chunk measurements taken while the file was encoding; when present, the decoding
    and scene-cut passes are skipped while the whole-film grain model is still computed
    across the entire movie. :class:`Failed` where that cannot be done, or where the run
    is being stopped."""
    lanes = lanes or max(2, (os.cpu_count() or 4) // 4)
    stream, times, frames = av1frames.Stream(), [], []
    try:
        for packet in mkvpackets.read(encode):
            frames.append(stream.packet(packet.data))
            times.append(packet.time)
    except (av1frames.Unreadable, mkvpackets.Unreadable, OSError) as failed:
        raise Failed("the encode cannot be read: %s" % failed) from failed
    sequence = stream.sequence
    if sequence is None or stream.count != len(times):
        raise Failed("the encode does not hold one frame in each packet")
    if sequence.sub_x != 1 or sequence.sub_y != 1:
        raise Failed("only 4:2:0 pictures can be measured")
    starts: list[int] = []
    measured: dict[int, _Sums] = {}
    if premeasured:
        starts, measured = _merge_premeasured(premeasured, times, whole_film)
    if not measured:
        source_pool = decodepool.as_pool(decode_accel)
        encode_pool = decodepool.as_pool(decode_accel)
        film = _Film(source, filters, encode, sequence.width, sequence.height, times,
                     source_pool, encode_pool)
        keys = [at for at, coded in enumerate(frames) if any(one.key for one in coded)]
        # -g film: no scene boundaries are sought at all - the whole film's
        # measure is the description of every scene it covers.
        starts = ([0] if whole_film else
                  _scene_starts(encode, times, lanes, encode_pool))
        places = _places(keys, len(times))
        with concurrent.futures.ThreadPoolExecutor(lanes) as pool:
            got = pool.map(lambda first: _measure(film, first), places)
            measured = {first: sums for first, sums in zip(places, got, strict=True)
                        if sums is not None}
    if safety.abort_requested():
        raise Failed("the run is being stopped")
    if not measured:
        raise Failed("no frame of the source could be matched to one of the encode")
    whole = _added(measured.values())
    blocks = whole.light[0, _BLOCKS].sum()
    if not blocks:
        raise Failed("there is no flat area to measure grain in")
    colour = not sequence.mono and max(
        whole.light[plane, _LOST].sum() for plane in (1, 2)) > _LEAST_CHROMA ** 2 * blocks
    grains = [_described(sums, whole, colour) for sums in _of_scenes(starts, measured)]

    def grain_of(shown: int):
        grain = grains[bisect.bisect_right(starts, shown) - 1]
        # New grain in every frame, and the same in every run.
        return grain and (grain, random.Random(shown).randrange(1 << 16))

    writer, read = av1frames.Writer(), iter(frames)
    try:
        mkvpackets.rewrite(
            encode, dest,
            lambda packet: writer.packet(packet, next(read), bool(sequence.mono), grain_of),
            lambda kept: kept[:4] + writer.packet(kept[4:], [], False, grain_of))
    except (av1frames.Unreadable, mkvpackets.Unreadable, OSError) as failed:
        safety.remove_quietly(dest)
        raise Failed("the grain cannot be written: %s" % failed) from failed
    had = whole.light[0, _HAD].sum()
    lost = max(0.0, whole.light[0, _LOST].sum())
    return Matched(math.sqrt(lost / blocks), math.sqrt(lost / had) if had > 0 else None,
                   len(starts), len(measured))
