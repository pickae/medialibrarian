"""Where a chunked video encode is cut: on a change of picture, not wherever the
arithmetic lands.

Every chunk opens with a keyframe and is rate-controlled on its own. Cut in the
middle of a shot, that keyframe is spent on a picture the frame before it already
described - the most expensive frame of the chunk, bought for nothing - and the
two encoders each see half of one shot, so a step in quality between them lands
where the eye is following something. Cut on a hard scene change, the keyframe is
the one the encoder would have placed there anyway; cut on black, it costs next to
nothing. Either way a change between the two chunks hides behind a change of
picture.

For a handful of chunks only the neighbourhood of each even cut is looked at: a
film averages a shot change every few seconds, so a window of seconds either side
nearly always holds one, and the chunks come out a few seconds uneven at most,
which is nothing against lengths measured in minutes. What needs every change of a
film reads the whole of it (:func:`film_frames`). Either way the decode is of a
small grey copy of the picture, which is all a scene-change score and a black test
need.

A cut with nothing near it goes to the nearest frame, and every cut of a source
this cannot read stays where the arithmetic put it.
"""

import collections
import concurrent.futures
import itertools
import math
import shlex
import subprocess
from collections.abc import Iterable, Iterator
from typing import NamedTuple

from medialib.lib import decodepool, formatting, pausecontrol, safety

__all__ = [
    "SCENE_WINDOW",
    "SCENE_SCORE",
    "BLACK_AMOUNT",
    "BLACK_PIXEL",
    "SEEK_LEAD",
    "CHANGE_SCORE",
    "CHANGE_CONTRAST",
    "FILM_SPAN",
    "SPAN_LEAD",
    "SPAN_CORES",
    "Frame",
    "Cut",
    "Aligned",
    "seek_args",
    "window_frames",
    "film_frames",
    "changes",
    "pick_cut",
    "seek_point",
    "first_frame",
    "aligned_bounds",
    "describe",
]

# How far either side of an even cut is searched, in seconds - and never more than
# a quarter of a chunk, so two searches cannot overlap and no chunk shrinks below
# half its share.
SCENE_WINDOW = 10.0

# The scdet score that counts as a hard cut: the filter's own default, on its
# 0-100 scale. A cut between shots scores well above it; motion, even fast
# motion, stays below.
SCENE_SCORE = 10.0

# A black frame: this percentage of its pixels at or under this 8-bit luma value -
# blackframe's own defaults. Limited-range black is 16, so the test holds for 8-
# and 10-bit sources alike once the picture is reduced to 8-bit grey.
BLACK_AMOUNT = 98
BLACK_PIXEL = 32

# How far before its first frame a chunk is cut, as a share of the time since the
# frame before. An encoder counts time from the cut in ticks of one frame, so a
# cut exactly halfway puts every frame of the chunk on the edge between two ticks,
# and the source's millisecond rounding tips stretches of them a frame late. A
# quarter is clear of that edge and, at 60 fps, still 4 ms clear of the frame.
SEEK_LEAD = 0.25

# What makes a change of picture where every one of a film is wanted: a score this
# high, and this many times that of each of the three frames before. A cut in HDR
# scores far lower than one in SDR - 4 to 15 in two films, where SCENE_SCORE would
# have found one in five - but still stands out, while motion scores alike from
# frame to frame.
CHANGE_SCORE = 3.0
CHANGE_CONTRAST = 2.5
_CHANGE_FRAMES = 3

# How much of a film one ffmpeg scores when the whole of it is read. Nothing is known
# of a span before all of it is read, so a short one is what lets the first answers
# come soon. It has to stay well under the 1000 seconds from which on ffmpeg's six
# digits no longer tell one frame from the next.
FILM_SPAN = 60.0

# How much earlier than its own start a span is read: its first frame has nothing
# before it to be compared with.
SPAN_LEAD = 0.5

# The cores one of the spans read side by side keeps busy. Left to itself ffmpeg
# starts a thread for every core in each decoder and each filter, which for the
# same scores took up to twice the CPU time with ten of them running.
SPAN_CORES = 3

# The flags a span is read with. Deblocking is left out: it moved no score by more
# than 0.2 on real films, and is a tenth of the decoding.
_SPAN_FLAGS = "-threads %d -filter_threads 1 -skip_loop_filter all" % SPAN_CORES

# How wide the copy that is analysed is. A scene change is a change of the whole
# picture, and it shows at any size.
_ANALYSIS_WIDTH = 320


class Frame(NamedTuple):
    """One decoded frame of a window: when it is shown, in the source's -ss
    seconds, how different it is from the frame before, and whether it is
    black."""

    time: float
    score: float
    black: bool


class Cut(NamedTuple):
    """A picture change: the time of the frame it starts with, of the frame
    before that one, and whether it is a "scene" or "black"."""

    before: float
    time: float
    kind: str


class Aligned(NamedTuple):
    """The chunks of a file: the ``bounds`` they are cut at, start to end, what
    each interior cut landed on (``kinds``), and the times of each chunk's first
    (``starts``) and last (``lasts``) frame, None where they were not read."""

    bounds: list
    kinds: list
    starts: list
    lasts: list


def _parse(text: str, start: float) -> list:
    """The frames the metadata filter printed, placed at ``start`` onwards."""
    frames: list = []
    time = score = None
    black = False

    def flush():
        if time is not None:
            frames.append(Frame(start + time, score or 0.0, black))

    for line in text.splitlines():
        if line.startswith("frame:"):
            flush()
            time, score, black = None, None, False
            for field in line.split():
                if field.startswith("pts_time:"):
                    time = formatting.awk_number(field[len("pts_time:"):])
        elif line.startswith("lavfi.scd.score="):
            score = formatting.awk_number(line.partition("=")[2])
        elif line.startswith("lavfi.blackframe.pblack="):
            black = True
    flush()
    return frames


def seek_args(start: float) -> list:
    """What makes ffmpeg read a file from ``start``: nothing for its start, as
    a seek to 0 can still land on a later keyframe and lose what is before it."""
    said = "%.3f" % start
    return ["-ss", said] if float(said) else []


def window_frames(source: str, start: float, span: float,
                  decode_accel_args: decodepool.DecodeAccel = "",
                  extra_flags: str = "") -> list:
    """Every frame of ``span`` seconds of ``source`` from ``start``, scored.

    The times the filter prints are measured from the seek point, which is the
    same zero a chunk's own -ss counts from, so ``start`` plus that time is the
    position a chunk would be cut at. Measured from the seek rather than read as
    absolute timestamps also keeps them small, where the six significant digits
    ffmpeg prints them with still resolve a single frame.

    Nothing comes back from a decode that failed, which leaves every cut in the
    window where it was. A window read on a hardware decoder that comes back
    empty is read again on the CPU's: an empty span would quietly leave every
    cut in it unfound, and a cut missed costs more than a cut read slowly.
    """
    # The value the seek is written with, so the times are measured from the
    # point the seek really went to.
    start = round(start, 3)
    chain = ",".join([
        # The default scaler, not fast_bilinear: on a source already this
        # width that one leaves scdet with no scores to print at all.
        "scale=%d:-2" % _ANALYSIS_WIDTH,
        "format=gray",
        # A threshold no score reaches: scdet is only asked for its scores,
        # not to drop frames or log its own verdicts.
        "scdet=threshold=100",
        "blackframe=amount=%d:threshold=%d" % (BLACK_AMOUNT, BLACK_PIXEL),
        "metadata=mode=print:file=-",
    ])
    extra = shlex.split(extra_flags)

    def score(flags: list) -> list:
        argv = ["ffmpeg", "-nostdin", "-hide_banner", "-v", "error", "-nostats",
                *flags, *extra,
                *seek_args(start), "-t", "%.3f" % span, "-i", source,
                "-map", "0:v:0", "-an", "-sn", "-dn", "-vf", chain,
                "-f", "null", "-"]
        try:
            ran = subprocess.run(argv, stdin=subprocess.DEVNULL,
                                 stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        except OSError:
            return []
        # -t counts from the first frame there is, so a window the picture has not
        # started in yet comes back with what follows it.
        return [frame for frame in
                _parse(ran.stdout.decode("utf-8", "surrogateescape"), start)
                if frame.time <= start + span]

    if not isinstance(decode_accel_args, str):
        pool = decodepool.as_pool(decode_accel_args)
        with pool.slot() as chosen:
            flags = shlex.split(chosen)
            frames = score(flags)
            if flags and not frames:
                pool.disable(chosen)
                frames = score([])
            return frames
    flags = shlex.split(decode_accel_args)
    frames = score(flags)
    if flags and not frames:
        frames = score([])
    return frames


def film_frames(source: str, end: float, pool: concurrent.futures.Executor,
                lanes: int, decode_accel_args: decodepool.DecodeAccel = "",
                span: float = FILM_SPAN,
                frames_of=window_frames) -> Iterator[list]:
    """Every frame of ``source`` up to ``end``, scored: a list for each span, in
    film order, with each frame in one of them.

    ``lanes`` spans are read at once in ``pool``, and no more are begun than
    that ahead of the one that is asked for. A span that cannot be read comes
    back empty, and after an interrupt nothing more does.
    """
    decoders = (decodepool.as_pool(decode_accel_args)
                if not isinstance(decode_accel_args, str) else None)

    def read(start: float) -> list:
        pausecontrol.wait_while_paused()
        if safety.abort_requested():
            return []
        early = max(0.0, start - SPAN_LEAD)
        length = min(start + span, end) - early
        if decoders is None:
            return frames_of(source, early, length, decode_accel_args,
                             _SPAN_FLAGS)
        if frames_of is window_frames:
            return frames_of(source, early, length, decoders, _SPAN_FLAGS)
        with decoders.slot() as chosen:
            return frames_of(source, early, length, chosen, _SPAN_FLAGS)

    starts = iter(range(max(1, math.ceil(end / span))))
    waiting = collections.deque(pool.submit(read, at * span)
                                for at in itertools.islice(starts, max(1, lanes)))
    last = float("-inf")
    try:
        while waiting:
            frames = waiting.popleft().result()
            waiting.extend(pool.submit(read, at * span)
                           for at in itertools.islice(starts, 1))
            if safety.abort_requested():
                return
            # Two spans read the frame they meet at a rounding apart, so it is
            # told by the time between frames and not by where the span starts.
            step = min((after.time - frame.time for frame, after
                        in itertools.pairwise(frames)), default=0.0)
            frames = [frame for frame in frames if frame.time > last + step / 2]
            if frames:
                last = frames[-1].time
            yield frames
    finally:
        for one in waiting:
            one.cancel()


def changes(frames: Iterable[Frame]) -> Iterator[tuple]:
    """Each frame with whether the picture changes there (:data:`CHANGE_SCORE`)."""
    before: collections.deque = collections.deque(maxlen=_CHANGE_FRAMES)
    for frame in frames:
        yield frame, frame.score >= max(
            CHANGE_SCORE, CHANGE_CONTRAST * max(before, default=0.0))
        before.append(frame.score)


def pick_cut(frames: list, target: float) -> Cut | None:
    """The picture change in ``frames`` nearest ``target``, or None when there
    is none.

    A hard cut and a black frame are equally good places for a chunk to start,
    so the nearer one wins, which keeps the chunks as even as the picture
    allows. The first frame of the window is never chosen - it has nothing
    before it to have changed from.
    """
    best: Cut | None = None
    for before, frame in itertools.pairwise(frames):
        if frame.black:
            kind = "black"
        elif frame.score >= SCENE_SCORE:
            kind = "scene"
        else:
            continue
        if best is None or abs(frame.time - target) < abs(best.time - target):
            best = Cut(before.time, frame.time, kind)
    return best


def _nearest_frame(frames: list, target: float) -> Cut | None:
    """The frame nearest ``target`` as an "even" cut, or None when ``frames``
    does not hold two."""
    pairs = list(itertools.pairwise(frames))
    if not pairs:
        return None
    before, frame = min(pairs, key=lambda pair: abs(pair[1].time - target))
    return Cut(before.time, frame.time, "even")


def seek_point(before: float, time: float) -> float:
    """Where to seek for the frame at ``time`` to be the first one, ``before``
    being the time of the frame ahead of it (:data:`SEEK_LEAD`)."""
    return time - (time - before) * SEEK_LEAD


def first_frame(source: str, span: float, decode_accel_args: str = "",
                frames_of=window_frames) -> float | None:
    """When the video of ``source`` shows its first frame, which can be after
    the sound starts; None when none could be read in its first ``span``
    seconds."""
    frames = frames_of(source, 0.0, span, decode_accel_args)
    return frames[0].time if frames else None


def aligned_bounds(source: str, bounds: list,
                   decode_accel_args: decodepool.DecodeAccel = "",
                   late: float = 0.0, frames_of=window_frames) -> Aligned:
    """The even chunk ``bounds``, "0" to the end, with each interior cut moved
    to the nearest picture change ("scene" or "black"), or to the nearest frame
    ("even") where nothing was near. ``late`` is how long after the container
    the picture is said to start.

    ``frames_of`` is :func:`window_frames`, taken as a parameter so the choice
    can be tested without a decoder.
    """
    if len(bounds) < 3:
        return Aligned(list(bounds), [], [], [])
    values = [formatting.awk_number(bound) for bound in bounds]
    shortest = min(b - a for a, b in itertools.pairwise(values))
    window = min(SCENE_WINDOW, shortest / 4)
    decoders = (decodepool.as_pool(decode_accel_args)
                if not isinstance(decode_accel_args, str) else None)

    def read(start: float, span: float) -> list:
        # An interrupted run keeps the even cuts it has not looked at yet
        # rather than decoding one more window.
        if safety.abort_requested():
            return []
        if decoders is None:
            return frames_of(source, start, span, decode_accel_args)
        if frames_of is window_frames:
            return frames_of(source, start, span, decoders)
        with decoders.slot() as chosen:
            return frames_of(source, start, span, chosen)

    # A damaged first shot can leave the first frame well into the chunk.
    windows = ([(values[0], late + min(SCENE_WINDOW, values[1]))]
               + [(target - window, 2 * window) for target in values[1:-1]])
    if frames_of is window_frames and len(windows) > 1:
        slots = max(4, decoders.capacity if decoders is not None else 0)
        with concurrent.futures.ThreadPoolExecutor(
                max_workers=min(len(windows), slots)) as pool:
            probed = list(pool.map(lambda w: read(*w), windows))
    else:
        probed = [read(*w) for w in windows]
    opening, interior = probed[0], probed[1:]
    out = [bounds[0]]
    kinds = []
    starts: list = [None]
    lasts: list = []
    for target, frames in zip(values[1:-1], interior, strict=True):
        cut = pick_cut(frames, target) or _nearest_frame(frames, target)
        if cut is None:
            out.append("%.3f" % target)
            kinds.append("even")
            starts.append(None)
            lasts.append(None)
        else:
            out.append("%.3f" % seek_point(cut.before, cut.time))
            kinds.append(cut.kind)
            starts.append(cut.time)
            lasts.append(cut.before)
    if opening:
        # Usually the first chunk; a picture that starts after a cut leaves
        # the chunks before it empty.
        holder = max(index for index, cut in enumerate(out)
                     if formatting.awk_number(cut) <= opening[0].time)
        starts[holder] = opening[0].time
    out.append(bounds[-1])
    lasts.append(None)
    return Aligned(out, kinds, starts, lasts)


def describe(kinds: list) -> str:
    """What the cuts landed on, as the chunking line says it: "2 on a scene
    change, 1 on black". Empty for a file with no cuts."""
    names = (("scene", "on a scene change"), ("black", "on black"),
             ("even", "with no change nearby"))
    return ", ".join("%d %s" % (kinds.count(kind), text)
                     for kind, text in names if kind in kinds)
