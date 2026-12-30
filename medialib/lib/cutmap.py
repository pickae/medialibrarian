"""Which stretches two cuts of one film share, to the frame.

The two files are measured against each other in two steps:

  sound     how loud each is, a hundred times a second. Stretches of the one are
            found again in the other, and how far apart the two positions are - the
            shift - stays the same for as long as both cuts run together. A scene
            that only one has makes it jump. What the sound says nothing about,
            such as a film dubbed in another language, is found the same way from
            how much the picture changes from frame to frame.
  picture   every frame of both, as a tiny grey copy. For each shift the sound
            found, the frames that lie on it are compared, which gives the first
            and the last frame of each shared stretch, and finds the shot that was
            swapped for another under the same sound.

Bars are taken off and brightness and contrast levelled before two frames are
compared, and how alike two copies of one frame are is learned from the film: two
masters differ more than two encodes of one. Where the two show the film in different
shapes, a wide picture and a full one, they are compared by the part both show.

Frames are told apart by the time they are shown at, never by their number divided
by the frame rate, which is off by a frame here and there.
"""

from __future__ import annotations

import os
import subprocess
import threading
from collections.abc import Sequence
from typing import Any, NamedTuple

from medialib.lib import plexcompare, videocrop

__all__ = ["CutMap", "Film", "NoMapError", "Shared", "Span", "check_rates",
           "cut_map", "mapped", "read", "shapes", "shifts"]

# The grey copy of a frame: small enough to hold a whole film, large enough to tell
# two shots apart.
WIDTH, HEIGHT = 32, 18

# How many times a second the loudness is measured.
SOUND_RATE = 100

# How many times a second a stretch is looked for in a whole film.
COARSE_RATE = 10

# The stretch looked for, and how far apart the stretches start, in seconds.
WINDOW = 10
STEP = 2

# How alike two stretches of a signal have to be, as a correlation, and how many in
# a row have to lie at one shift, before it is one.
ALIKE = 0.6
IN_A_ROW = 3

# How far two shifts may differ and be the same, in seconds.
SAME_SHIFT = 0.03

# How much of the shorter cut has to be shared for the two to be mapped.
LEAST_SHARED = 0.7

# The shortest shared stretch and the shortest swapped one, in frames. A flash or a
# damaged frame does not end a shared stretch.
SHORTEST = 24
SWAPPED = 6

# A frame with less contrast than this, in grey levels, shows nothing to compare: it
# is like any other as dark or bright, to within LEVEL.
FLAT = 2.5
LEVEL = 24

# With less than this it is a dark one: two masters, or an encode, treat what is nearly
# black so differently that the same frame is less alike than elsewhere.
DARK = 6.0

# How different a frame is from the one before where the picture changes, and how many
# frames the sound and the picture of a file may be apart.
CHANGE = 0.05
REACH = 8

# How alike two copies of one frame have to be at the least, however different the
# masters are, and how close to the usual of this film.
FLOOR = 0.8

# The same for pictures of two shapes: the narrower one was framed shot by shot, so
# the middle of the other is not quite what it shows.
FLOOR_RESHAPED = 0.55
MARGIN = 4.0

# How far below the usual a whole stretch may lie, as a share of what is left above
# the least: rolling credits and other blurred
# text look alike whatever they say.
WHOLE = 0.45

# How alike the frames of a dip within a shot are, as a share of the least: a title
# over the picture, another framing or an effect made anew, but the same footage.
# And how many frames it lasts at most.
DIP = 0.75

LONGEST_DIP = 240

# How far the brightness of a washed-out or nearly black frame may be from what the
# film's other frames of that brightness have in the other master, in grey levels. The
# grading goes from scene to scene, so this only tells a white frame from a black one.
REGRADED = 64

# How far apart in time, in frames, text that rolls is compared with itself: the same
# credits are most alike at their own place, others are as alike anywhere.
ROLLED = (6, 12, 24, 48)

# How different two frames are where one shot ends and another begins.
SHOT = 0.3

# How different the shapes of two pictures are before only one part is in both.
SHAPES = 0.03

# The speeds beside its own that a cut is tried at where the two do not match.
SPEEDS = (25 / (24000 / 1001), 25 / 24)


class NoMapError(Exception):
    """Two files that cannot be mapped, and why."""


class Span(NamedTuple):
    """Frames ``first`` to ``end``, which is past the last, and the times they are
    shown from and to, in seconds."""

    first: int
    end: int
    start: float
    stop: float

    @property
    def frames(self) -> int:
        return self.end - self.first

    @property
    def seconds(self) -> float:
        return self.stop - self.start


class Shared(NamedTuple):
    """The same footage in both cuts."""

    backbone: Span
    other: Span


class CutMap(NamedTuple):
    """How two cuts of a film differ. ``backbone`` is the longer one, and
    ``evidence`` names what the map rests on."""

    backbone: str
    other: str
    shared: tuple[Shared, ...]
    only_backbone: tuple[Span, ...]
    only_other: tuple[Span, ...]
    evidence: tuple[str, ...]

    @property
    def insert(self) -> bool:
        """Whether the shorter cut is the longer one with scenes left out, and
        nothing of its own."""
        return not self.only_other


class Film(NamedTuple):
    """A film as it is compared: ``frames`` grey copies, the ``times`` they are
    shown at, in seconds, and the ``loudness`` of its sound, None without one.
    ``middle`` is the same frames cut to the shape of the other film's picture, where
    that is another."""

    path: str
    frames: Any
    times: Any
    loudness: Any
    middle: Any = None


# --- reading a film -----------------------------------------------------------


def _number(argv: list[str]) -> str:
    return subprocess.run(["ffprobe", "-v", "error", *argv], capture_output=True,
                          text=True, stdin=subprocess.DEVNULL).stdout.strip()


def _dimensions(path: str) -> str:
    said = _number(["-select_streams", "v:0", "-show_entries", "stream=width,height",
                    "-of", "csv=p=0:s=x", path])
    return " ".join(said.splitlines()[0].split("x")[:2]) if said else ""


def _duration(path: str) -> str:
    return _number(["-show_entries", "format=duration", "-of", "csv=p=0", path])


def _sound(path: str, index: int):
    import numpy as np

    done = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-map", "0:a:%d" % index,
         "-af", "aresample=async=1:first_pts=0", "-ac", "1",
         "-ar", str(plexcompare._RATE), "-f", "f32le", "-"],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    samples = np.frombuffer(done.stdout, dtype=np.float32)
    return plexcompare._envelope(samples).astype(np.float32) \
        if len(samples) > plexcompare._RATE else None


class _Shape(NamedTuple):
    """The picture of a file without its bars, ``crop`` in ffmpeg's words, and how
    many times as wide as high it is shown."""

    crop: str
    width: int
    height: int
    aspect: float


def _shape(path: str) -> _Shape:
    crop, _measured, size = videocrop.crop_probe(
        path, _duration, _dimensions, lambda _threads: 4)
    width, height = (crop.width, crop.height) if crop else size
    said = _number(["-select_streams", "v:0", "-show_entries",
                    "stream=sample_aspect_ratio", "-of", "csv=p=0", path])
    wide, _colon, high = (said.splitlines() or [""])[0].rstrip(",").partition(":")
    pixel = int(wide) / int(high) if wide.isdigit() and high.isdigit() \
        and int(wide) and int(high) else 1.0
    return _Shape(crop.spec if crop else "", width, height,
                  width * pixel / height if height else 0.0)


def shapes(one: str, other: str) -> tuple[float, float]:
    """The aspect each of two files has to be cut to as well to show what the other
    shows, for :func:`read`; 0 where both have the same."""
    mine, theirs = _shape(one).aspect, _shape(other).aspect
    if not mine or not theirs or abs(mine / theirs - 1) <= SHAPES:
        return 0.0, 0.0
    return theirs, mine


def _middle(own: _Shape, aspect: float) -> str:
    """The crop to the middle of a picture that has ``aspect``; "" where the picture
    has it as it is."""
    if not own.aspect or not aspect or abs(own.aspect / aspect - 1) <= SHAPES:
        return ""
    if own.aspect < aspect:
        return "crop=iw:%d" % round(own.height * own.aspect / aspect)
    return "crop=%d:ih" % round(own.width * aspect / own.aspect)


def _picture(path: str, accel: Sequence[str], aspect: float):
    """Every frame's grey copy, the same of its middle at ``aspect`` or None, and the
    times they are shown at, in one read."""
    import numpy as np

    shape = _shape(path)
    small = "scale=%d:%d:flags=area,format=gray" % (WIDTH, HEIGHT)
    chain = "crop=%s," % shape.crop if shape.crop else ""
    middle = _middle(shape, aspect)
    chain += "split[a][b];[a]%s[c];[b]%s,%s[d];[c][d]vstack" % (small, middle, small) \
        if middle else small
    reading, writing = os.pipe()
    with subprocess.Popen(
            ["ffmpeg", "-nostdin", "-v", "error", *accel, "-i", path,
             "-map", "0:v:0", "-vf", chain, "-fps_mode", "passthrough",
             "-f", "rawvideo", "pipe:1",
             "-map", "0:v:0", "-c", "copy", "-f", "mkvtimestamp_v2",
             "pipe:%d" % writing],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, pass_fds=(writing,)) as run:
        os.close(writing)
        said: list[str] = []

        def listen() -> None:
            with os.fdopen(reading, encoding="ascii") as times:
                said.extend(times)

        listener = threading.Thread(target=listen)
        listener.start()
        assert run.stdout is not None
        raw = run.stdout.read()
        listener.join()
    size = WIDTH * HEIGHT * (2 if middle else 1)
    frames = np.frombuffer(raw[:len(raw) // size * size], np.uint8).reshape(-1, size)
    times = np.sort(np.array([float(line) for line in said
                              if line.strip() and not line.startswith("#")])) / 1000
    size = WIDTH * HEIGHT
    return frames[:, :size], frames[:, size:] if middle else None, times


def read(path: str, audio: int = 0, accel: Sequence[str] = (),
         aspect: float = 0.0) -> Film:
    """The film at ``path`` as it is compared, by the sound of its soundtrack
    ``audio``, with a film whose picture is ``aspect`` times as wide as high.
    ``accel`` is ffmpeg's flags for a hardware decoder."""
    heard: list = [None]

    def listen() -> None:
        heard[0] = _sound(path, audio)

    listener = threading.Thread(target=listen)
    listener.start()
    frames, middle, times = _picture(path, accel, aspect)
    listener.join()
    # A damaged file can hold frames nothing decodes.
    if abs(len(frames) - len(times)) > max(2, len(times) // 1000):
        raise NoMapError("only %d of its %d frames could be read: %s"
                         % (len(frames), len(times), os.path.basename(path)))
    count = min(len(frames), len(times))
    if count < SHORTEST:
        raise NoMapError("no picture could be read: " + os.path.basename(path))
    return Film(path, frames[:count], times[:count], heard[0],
                None if middle is None else middle[:count])


# --- where the two run together -------------------------------------------------


def _alike(one, other) -> float:
    import numpy as np

    one, other = one - one.mean(), other - other.mean()
    size = float(np.linalg.norm(one) * np.linalg.norm(other))
    return float(one @ other) / size if size > 1e-6 else 0.0


class Found(NamedTuple):
    """What has to be added to a time in one cut to be there in the other, in
    seconds, and the stretches of the first, (start, stop) in seconds, where."""

    shift: float
    where: tuple[tuple[float, float], ...]

    @property
    def held(self) -> float:
        return sum(stop - start for start, stop in self.where)


def shifts(one, other, rate: float, least: float = ALIKE) -> list[Found]:
    """The shifts at which stretches of the signal ``one`` are found again in
    ``other``, each measured ``rate`` times a second, the longest first."""
    import numpy as np

    window, step = int(WINDOW * rate), max(1, int(STEP * rate))
    if len(one) < window or len(other) < window:
        return []
    # Looked for in the whole film on a coarse copy, then placed on the fine one.
    grain = max(1, int(rate / COARSE_RATE))
    rough = other[:len(other) // grain * grain].reshape(-1, grain).mean(1)
    length = window // grain
    size = 1 << (len(rough) + length).bit_length()
    whole = np.fft.rfft(rough, size)
    sums = np.concatenate(([0.0], np.cumsum(rough, dtype=np.float64)))
    squares = np.concatenate(([0.0], np.cumsum(np.square(rough, dtype=np.float64))))
    spread = np.sqrt(np.maximum(
        squares[length:] - squares[:-length]
        - (sums[length:] - sums[:-length]) ** 2 / length, 1e-6))
    # Quiet throughout: every such stretch is like every other.
    quiet = 0.3 * float(np.median(spread))

    def close(needle, middle: int, reach: int) -> tuple[float, int]:
        """The best place for ``needle`` within ``reach`` of ``middle``."""
        return max(((_alike(needle, other[at:at + window]), at)
                    for at in range(max(0, middle - reach),
                                    min(len(other) - window, middle + reach) + 1)),
                   default=(0.0, 0))

    def anywhere(needle) -> tuple[float, int]:
        level = needle[:length * grain].reshape(-1, grain).mean(1)
        level = level - level.mean()
        norm = float(np.linalg.norm(level))
        if norm < quiet:
            return 0.0, 0
        product = np.fft.irfft(whole * np.conj(np.fft.rfft(level, size)), size)
        scores = product[:len(spread)] / (spread * norm)
        scores[spread < quiet] = 0.0
        at = int(np.argmax(scores))
        if scores[at] < least - 0.15:
            return 0.0, 0
        return close(needle, at * grain, grain)

    held: dict[int, list[tuple[float, float]]] = {}
    run: list[int] = []

    def ended(stop: int) -> None:
        """Keeps the run that ends before the window at ``stop``."""
        if len(run) >= IN_A_ROW:
            held.setdefault(int(np.median(run)), []).append(
                ((stop - len(run) * step) / rate, (stop - step + window) / rate))

    current: int | None = None
    slack = max(1, int(SAME_SHIFT * rate))
    for start in range(0, len(one) - window + 1, step):
        needle = one[start:start + window]
        found = None
        if current is not None:
            score, at = close(needle, start + current, slack)
            found = at - start if score >= least else None
        if found is None:
            score, at = anywhere(needle)
            found = at - start if score >= least else None
        if found is None or (run and abs(found - run[-1]) > slack):
            ended(start)
            run = []
        current = found
        if found is not None:
            run.append(found)
    ended((len(one) - window) // step * step + step)
    merged: dict[int, list[tuple[float, float]]] = {}
    for shift, where in sorted(held.items(), key=lambda item: -len(item[1])):
        same = next((kept for kept in merged if abs(kept - shift) <= slack), shift)
        merged.setdefault(same, []).extend(where)
    return sorted((Found(shift / rate, tuple(sorted(where)))
                   for shift, where in merged.items()), key=lambda found: -found.held)


# --- which frames are the same ----------------------------------------------------


class _Seen(NamedTuple):
    """A film's frames, levelled: ``unit`` has no brightness and a contrast of one,
    ``flat`` says which have none to level."""

    unit: Any
    level: Any
    flat: Any
    dark: Any
    change: Any
    times: Any
    floor: float = FLOOR


def _levelled(frames, times, floor: float = FLOOR) -> _Seen:
    import numpy as np

    count = len(frames)
    unit = np.empty((count, WIDTH * HEIGHT), np.float32)
    level, contrast = np.empty(count, np.float32), np.empty(count, np.float32)
    change = np.zeros(count, np.float32)
    for at in range(0, count, 8192):
        part = frames[at:at + 8192].astype(np.float32)
        level[at:at + 8192] = part.mean(1)
        part -= part.mean(1, keepdims=True)
        size = np.linalg.norm(part, axis=1)
        contrast[at:at + 8192] = size / (WIDTH * HEIGHT) ** 0.5
        unit[at:at + 8192] = part / np.maximum(size, 1e-6)[:, None]
    # How different each frame is from the one before: 0 is the same, 1 another
    # shot altogether.
    change[1:] = 1 - np.einsum("ij,ij->i", unit[1:], unit[:-1])
    return _Seen(unit, level, contrast < FLAT, contrast < DARK, change, times, floor)


def _partners(one: _Seen, other: _Seen, shift: float, which=None):
    """The frame of ``other`` shown nearest to each frame of ``one`` at ``shift``, or
    to each of ``which``; -1 where it has none."""
    import numpy as np

    wanted = (one.times if which is None else one.times[which]) + shift
    after = np.clip(np.searchsorted(other.times, wanted), 1, len(other.times) - 1)
    nearest = np.where(wanted - other.times[after - 1] <= other.times[after] - wanted,
                       after - 1, after)
    return np.where(np.abs(other.times[nearest] - wanted)
                    <= _middle_step(other.times) * 0.75, nearest, -1)


def _likeness(one: _Seen, other: _Seen, partners, which=None):
    """How alike each frame of ``one``, or each of ``which``, and its partner are:
    NaN where the two have nothing to compare, and -1 without a partner."""
    import numpy as np

    mine = np.arange(len(partners)) if which is None else which
    alike = np.full(len(partners), -1.0, np.float32)
    have = np.flatnonzero(partners >= 0)
    for at in range(0, len(have), 16384):
        part = have[at:at + 16384]
        alike[part] = np.einsum("ij,ij->i", one.unit[mine[part]],
                                other.unit[partners[part]])
    ours, theirs = mine[have], partners[have]
    both = one.flat[ours] & other.flat[theirs]
    near = np.abs(one.level[ours] - other.level[theirs]) <= LEVEL
    alike[have[both & near]] = np.nan
    alike[have[both & ~near]] = -1.0
    return alike


def _settled_shift(one: _Seen, other: _Seen, found: Found) -> float | None:
    """The shift of ``found``, which the sound measured to a few hundredths of a
    second, to the frame: the one of the few around it at which most changes of
    picture where it was found fall together, since the frames within a shot can be
    alike at any. None where the pictures are alike at none."""
    import numpy as np

    frame = _middle_step(other.times)
    shift = found.shift
    changes = np.concatenate([
        at + np.flatnonzero(one.change[at:end] > CHANGE)
        for at, end in np.searchsorted(one.times, found.where)])
    # The frame before a change and the one after it both have to fit.
    around = np.concatenate((changes - 1, changes))
    best, chosen, fits = 0.0, None, around
    # From the middle outwards, so that of several as good the nearest is taken.
    for off in sorted(range(-REACH, REACH + 1), key=abs):
        partners = _partners(one, other, shift + off * frame, around)
        alike = np.nan_to_num(_likeness(one, other, partners, around), nan=-1.0)
        both = np.minimum(*alike.reshape(2, -1))
        score = float(np.maximum(both - one.floor, 0).sum())
        if score > best * 1.001:
            best, chosen = score, shift + off * frame
            fits = changes[both > one.floor]
    if chosen is None:
        return None
    partners = _partners(one, other, chosen, fits)
    return float(np.median(other.times[partners] - one.times[fits]))


def _usual(likeness: Sequence, floor: float) -> tuple[float, float]:
    """How alike two copies of one frame are in this film, and are at the least,
    learned from the frames that are most alike at each shift."""
    import numpy as np

    good = np.concatenate([alike[np.nan_to_num(alike, nan=-1) > floor]
                           for alike in likeness] or [np.zeros(0)])
    if len(good) < SHORTEST:
        return floor, floor
    middle = float(np.median(good))
    spread = middle - float(np.quantile(good, 0.1))
    return middle, max(floor, middle - MARGIN * max(spread, 0.005))


def _stretches(alike, least: float) -> list[tuple[int, int]]:
    """The stretches of frames that are the same, as (first, end): a few frames that
    are not do not end one, SWAPPED of them more than are do. Frames with nothing to
    compare belong to the stretch they lie at."""
    import numpy as np

    vote = np.where(np.isnan(alike), 0, np.where(alike >= least, 1, -1))
    # Taken by the run: (vote, first, end) of the frames that say something.
    marks = np.flatnonzero(vote)
    edges = np.flatnonzero(np.diff(vote[marks])) + 1
    runs = [(int(vote[part[0]]), int(part[0]), int(part[-1]) + 1, len(part))
            for part in np.split(marks, edges) if len(part)]
    found = []
    k = 0
    while k < len(runs):
        if runs[k][0] < 0:
            k += 1
            continue
        first, last, total, best, same, kept, after = runs[k][1], 0, 0, 0, 0, 0, k + 1
        for at in range(k, len(runs)):
            sign, _start, end, size = runs[at]
            total += sign * size
            if sign < 0 and total <= best - SWAPPED:
                break
            if sign > 0:
                same += size
                if total >= best:
                    best, last, kept, after = total, end, same, at + 1
        if kept >= SHORTEST:
            found.append((first, last))
        k = after
    wide = []
    for first, end in found:
        while first > 0 and vote[first - 1] == 0:
            first -= 1
        while end < len(vote) and vote[end] == 0:
            end += 1
        wide.append((first, end))
    return wide


def _without_dips(stretches: Sequence[tuple[int, int]], alike, change, others,
                  dark, least: float, same=None) -> list[tuple[int, int]]:
    """``stretches``, those joined that only a dip within a shot parts, or a ``dark``
    scene: another shot begins and ends where the picture changes, in one of the two at
    least, and in the dark that alone does not make it another. So are those between
    which ``same(first, end)`` finds nothing else shown."""
    import numpy as np

    done: list[tuple[int, int]] = []
    for first, end in stretches:
        if done:
            start = done[-1][1]
            cuts = max(change[start], others[start]) > SHOT \
                and max(change[first], others[first]) > SHOT
            if (dark[start:first].mean() > 0.5
                    or not cuts and first - start <= LONGEST_DIP) \
                    and np.nanmedian(np.append(alike[start:first], -1)) >= DIP * least:
                done[-1] = (done[-1][0], end)
                continue
            if same is not None and same(start, first):
                done[-1] = (done[-1][0], end)
                continue
        done.append((first, end))
    return done


def _as_bright(one: _Seen, other: _Seen, partners, alike, which=None):
    """Which frames of ``one``, or of ``which``, are about as bright in the other
    master as the film's other frames of their brightness, learned from those that are
    alike. Past the darkest and the brightest of them, a frame only has to be as dark
    or as bright as they are: a flash is brighter than anything there is to learn from."""
    import numpy as np

    level = one.level if which is None else one.level[which]
    theirs = other.level[partners]
    good = np.flatnonzero(np.nan_to_num(alike, nan=-1.0) >= one.floor)
    steps = (level[good] // 8).astype(int)
    known = [(float(np.median(level[good][steps == step])),
              float(np.median(theirs[good][steps == step])))
             for step in np.unique(steps) if (steps == step).sum() >= SHORTEST]
    if len(known) < 2:
        return np.zeros(len(level), bool)
    mine, usual = (np.array(part) for part in zip(*known, strict=True))
    off = theirs - np.interp(level, mine, usual)
    return ((off <= REGRADED) | (level > mine[-1])) & (
        (off >= -REGRADED) | (level < mine[0]))


def _unlike(one: _Seen, other: _Seen, partners, alike, which=None):
    """Which frames of ``one``, or of ``which``, show something else than their
    partners. One master can wash out a flash, or sink a fade into black, that the
    other still shows: with next to no contrast in one of the two, what is left to
    compare is noise, and the frame is another only where its brightness is not the
    one it should have there."""
    import numpy as np

    mine = np.arange(len(partners)) if which is None else which
    faint = (one.dark[mine] | other.dark[partners]) & (partners >= 0)
    return (np.nan_to_num(alike, nan=1.0) < DIP * one.floor) & ~(
        faint & _as_bright(one, other, partners, alike, which))


def _longest_run(marks) -> int:
    import numpy as np

    edges = np.flatnonzero(np.diff(np.concatenate([[0], marks.astype(np.int8), [0]])))
    return int(np.diff(edges.reshape(-1, 2), axis=1).max(initial=0))


def _same_footage(one: _Seen, other: _Seen, partners, alike, unlike,
                  first: int, end: int) -> bool:
    """Whether frames ``first`` to ``end``, which lie between two shared stretches at
    one shift, show the same in another grading. Rolling credits look alike whatever
    they say, and are the same where they are most alike at their own place."""
    import numpy as np

    if (partners[first:end] < 0).any() or _longest_run(unlike[first:end]) >= SWAPPED:
        return False
    here = float(np.median(np.nan_to_num(alike[first:end], nan=-1.0)))
    reach = max(ROLLED)
    if here < one.floor or end - first < 4 * reach:
        return True
    inner = np.arange(first + reach, end - reach)
    return all(here > float(np.median(np.einsum(
        "ij,ij->i", one.unit[inner], other.unit[partners[inner] + off])))
        for by in ROLLED for off in (-by, by))


class _Piece(NamedTuple):
    """Frames ``a`` to ``a_end`` of the backbone, which are ``b`` to ``b_end`` of the
    other cut."""

    a: int
    a_end: int
    b: int
    b_end: int


def _pieces(one: _Seen, other: _Seen, found: Sequence[Found]) -> list[_Piece]:
    """The shared stretches at the shifts ``found``, in the order of the film: of
    those that contradict each other, the ones that share the most."""
    import numpy as np

    settled: list[float] = []
    frame = _middle_step(one.times)
    for each in found:
        exact = _settled_shift(one, other, each)
        if exact is not None and all(abs(exact - kept) > frame / 2 for kept in settled):
            settled.append(exact)
    partners = [_partners(one, other, shift) for shift in settled]
    likeness = [_likeness(one, other, those) for those in partners]
    usual, least = _usual(likeness, one.floor)
    pieces = []
    for those, alike in zip(partners, likeness, strict=True):
        whole = [(first, end) for first, end in _stretches(alike, least)
                 if not np.nanmedian(np.append(alike[first:end], np.nan)) 
                 < usual - WHOLE * (1 - one.floor)]
        unlike = _unlike(one, other, those, alike)

        def same(first: int, end: int, those=those, alike=alike, unlike=unlike) -> bool:
            return _same_footage(one, other, those, alike, unlike, first, end)

        for first, end in _without_dips(whole, alike, one.change, other.change[those],
                                         one.dark & other.dark[those], one.floor, same):
            pieces.append(_Piece(first, end, int(those[first]), int(those[end - 1]) + 1))
    return _in_order(pieces)


def _in_order(pieces: Sequence[_Piece]) -> list[_Piece]:
    """The chain of ``pieces`` that goes forward in both cuts and shares the most."""
    ranked = sorted(set(pieces))
    best: list[int] = []
    before: list[int] = []
    for index, piece in enumerate(ranked):
        most, link = piece.a_end - piece.a, -1
        for earlier in range(index):
            last = ranked[earlier]
            if piece.a <= last.a or piece.b <= last.b \
                    or piece.a_end <= last.a_end or piece.b_end <= last.b_end:
                continue
            over = max(last.a_end - piece.a, last.b_end - piece.b, 0)
            if over >= piece.a_end - piece.a:
                continue
            total = best[earlier] + piece.a_end - piece.a - over
            if total > most:
                most, link = total, earlier
        best.append(most)
        before.append(link)
    chain: list[_Piece] = []
    at = max(range(len(ranked)), key=best.__getitem__, default=-1)
    while at >= 0:
        chain.append(ranked[at])
        at = before[at]
    return chain[::-1]


def _parted(pieces: Sequence[_Piece], one: _Seen, other: _Seen,
            loudness=None) -> list[_Piece]:
    """``pieces`` without the frames two neighbours both claim. Where a scene was
    taken out, the frames around the join are often alike, black or still, and fit
    either side: the join is then put where the picture changes most, and of
    several such places where the sound is quietest."""
    done: list[_Piece] = []
    for piece in pieces:
        if done:
            last = done[-1]
            over = max(last.a_end - piece.a, last.b_end - piece.b, 0)

            def worth(kept: int, last=last, piece=piece, over=over):
                left, right = last.a_end - over + kept, piece.a + kept
                join = piece.b + kept
                changes = sum(float(seen.change[at]) for seen, at in (
                    (one, left), (one, right), (other, join)) if 0 < at < len(seen.change))
                loud = 0.0
                if loudness is not None:
                    at = int(one.times[min(right, len(one.times) - 1)] * SOUND_RATE)
                    loud = float(loudness[min(at, len(loudness) - 1)])
                return round(changes, 1), -loud

            if over:
                kept = max(range(over + 1), key=worth)
                done[-1] = last._replace(a_end=last.a_end - over + kept,
                                         b_end=last.b_end - over + kept)
                piece = piece._replace(a=piece.a + kept, b=piece.b + kept)
        done.append(piece)
    return [piece for piece in done if piece.a_end > piece.a and piece.b_end > piece.b]


def _middle_step(times) -> float:
    import numpy as np

    return float(np.median(np.diff(times)))


def _rate(times) -> float:
    """Frames a second, from far enough apart that rounded times do not matter."""
    import numpy as np

    far = min(240, len(times) - 1)
    return far / float(np.median(times[far:] - times[:-far]))


def _gaps(pieces: Sequence[_Piece], count: int, others: int) -> list[_Piece]:
    """What lies between the pieces, before the first and after the last."""
    edges = [_Piece(0, 0, 0, 0), *pieces, _Piece(count, count, others, others)]
    return [_Piece(left.a_end, right.a, left.b_end, right.b)
            for left, right in zip(edges, edges[1:], strict=False)
            if right.a > left.a_end or right.b > left.b_end]


def _rates_apart(one: float, other: float, speed: bool) -> str:
    return ("the cuts run at different speeds, %.3f and %.3f frames a second" if speed
            else "the cuts have different frame rates, %.3f and %.3f") % (one, other)


def _speed_apart(one, other) -> bool:
    """Whether two loudnesses are of one sound, played faster in one of them."""
    import numpy as np

    if one is None or other is None:
        return False
    # Twenty minutes from the middle say it.
    half = 10 * 60 * SOUND_RATE
    middle = len(one) // 2
    part = one[max(0, middle - half):middle + half]
    for speed in (*SPEEDS, *(1 / speed for speed in SPEEDS)):
        squeezed = np.interp(np.arange(0, len(other) - 1, speed),
                             np.arange(len(other)), other)
        if sum(found.held for found in shifts(part, squeezed, SOUND_RATE)) \
                > len(part) / SOUND_RATE / 4:
            return True
    return False


def _by_change(mine: _Seen, theirs: _Seen, gap: _Piece, rate: float) -> list[Found]:
    """The shifts at which the picture changes alike in ``gap``."""
    import numpy as np

    start, there = float(mine.times[gap.a]), float(theirs.times[gap.b])
    return [Found(each.shift + there - start,
                  tuple((at + start, stop + start) for at, stop in each.where))
            for each in shifts(np.sqrt(np.maximum(mine.change[gap.a:gap.a_end], 0)),
                               np.sqrt(np.maximum(theirs.change[gap.b:gap.b_end], 0)),
                               rate)]


def _in_one_shape(one: Film, other: Film, found: Sequence[Found]) -> tuple[_Seen, _Seen]:
    """The frames of both, levelled, by the part of the picture both show: of a wide
    and a full picture, the full one has either more above and below, or less at the
    sides, and which it is shows where the two are laid on each other."""
    import numpy as np

    whole = one.frames, other.frames
    if one.middle is None or other.middle is None:
        return _levelled(whole[0], one.times), _levelled(whole[1], other.times)
    best, chosen = -1.0, None
    for ours, others in ((one.middle, whole[1]), (whole[0], other.middle)):
        mine = _levelled(ours, one.times, FLOOR_RESHAPED)
        theirs = _levelled(others, other.times, FLOOR_RESHAPED)
        places = found or _by_change(
            mine, theirs, _Piece(0, len(ours), 0, len(others)), _rate(one.times))
        fits = 0.0
        for place in places[:5]:
            shift = _settled_shift(mine, theirs, place)
            if shift is None:
                continue
            which = np.concatenate([
                np.arange(*ends) for ends in np.searchsorted(mine.times, place.where)])
            alike = _likeness(mine, theirs, _partners(mine, theirs, shift, which), which)
            fits += float(np.maximum(np.nan_to_num(alike) - mine.floor, 0).sum())
        if fits > best:
            best, chosen = fits, (mine, theirs)
    assert chosen is not None
    return chosen


def mapped(one: Film, other: Film) -> CutMap:
    """The map of two films that were read; the longer one is its backbone.
    :class:`NoMapError` where there is none to make."""
    if len(other.frames) > len(one.frames):
        one, other = other, one
    if abs(_rate(one.times) / _rate(other.times) - 1) > 0.0003:
        raise NoMapError(_rates_apart(_rate(one.times), _rate(other.times),
                                      _speed_apart(one.loudness, other.loudness)))
    evidence = ["picture"]
    pieces: list[_Piece] = []
    found: list[Found] = []
    if one.loudness is not None and other.loudness is not None:
        found = shifts(one.loudness, other.loudness, SOUND_RATE)
    mine, theirs = _in_one_shape(one, other, found)
    if found:
        pieces = _pieces(mine, theirs, found)
        if pieces:
            evidence.insert(0, "sound")
    # Where the sound says nothing, from how much the picture changes.
    rate = _rate(one.times)
    long = int(2 * WINDOW * rate)
    more = []
    for gap in _gaps(pieces, len(mine.times), len(theirs.times)):
        if gap.a_end - gap.a >= long and gap.b_end - gap.b >= long:
            more += _by_change(mine, theirs, gap, rate)
    if more:
        pieces = _pieces(mine, theirs, found + more)
    pieces = _parted(pieces, mine, theirs, one.loudness)
    share = sum(piece.b_end - piece.b for piece in pieces) / len(theirs.times)
    if share < LEAST_SHARED:
        raise NoMapError("only %d %% of the shorter cut is in the longer one"
                         % int(share * 100))

    def span(times, first: int, end: int) -> Span:
        step = _middle_step(times)
        return Span(first, end, float(times[first]) if first < len(times)
                    else float(times[-1]) + step,
                    float(times[end]) if end < len(times) else float(times[-1]) + step)

    gaps = _gaps(pieces, len(mine.times), len(theirs.times))
    return CutMap(
        one.path, other.path,
        tuple(Shared(span(mine.times, piece.a, piece.a_end),
                     span(theirs.times, piece.b, piece.b_end)) for piece in pieces),
        tuple(span(mine.times, gap.a, gap.a_end) for gap in gaps if gap.a_end > gap.a),
        tuple(span(theirs.times, gap.b, gap.b_end) for gap in gaps if gap.b_end > gap.b),
        tuple(evidence))


def check_rates(one: str, other: str, audio: tuple[int, int] = (0, 0)) -> None:
    """:class:`NoMapError` for two files that are shown at quite different frame
    rates, by what they say of themselves: known before any film is read whole."""
    rates = []
    for path in (one, other):
        said = _number(["-select_streams", "v:0", "-show_entries", "stream=avg_frame_rate",
                        "-of", "csv=p=0", path]).splitlines()
        above, _slash, below = (said[0] if said else "").rstrip(",").partition("/")
        try:
            rates.append(float(above) / float(below or 1))
        except (ValueError, ZeroDivisionError):
            return
    if not rates[0] or not rates[1] or abs(rates[0] / rates[1] - 1) < 0.01:
        return
    sounds = [_sound(path, index) for path, index in zip((one, other), audio, strict=True)]
    raise NoMapError(_rates_apart(rates[0], rates[1], _speed_apart(*sounds)))


def cut_map(one: str, other: str, audio: tuple[int, int] = (0, 0),
            accel: Sequence[str] = ()) -> CutMap:
    """The map of the two files, by the sound of their soundtracks ``audio``."""
    check_rates(one, other, audio)
    shown = shapes(one, other)
    films = [read(path, index, accel, aspect)
             for path, index, aspect in zip((one, other), audio, shown, strict=True)]
    return mapped(*films)
