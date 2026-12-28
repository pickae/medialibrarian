"""convert-video's scene by scene encode (-S): which files get it, the measuring
of a film beside whatever else is running, and its runs as the chunks one
encoder each is given.

What a run is, and how a film is measured for it, is `medialib/lib/encoderuns.py`.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Iterable, Iterator

from medialib.cli import convert_video as rules
from medialib.cli import convert_video_source as videosource
from medialib.lib import (
    encoderuns,
    formatting,
    pausecontrol,
    runlog,
    scenecuts,
    videograin,
)

_GRAIN = re.compile(r"film-grain=(\d+)")


def refusal(settings, video_args: str) -> str:
    """Why ``-S grain`` cannot be done with the run's other options, or ""."""
    if "grain" not in (settings.per_scene or ()):
        return ""
    encoder = rules.encoder_of(video_args)
    if encoder != "libsvtav1":
        return ("-S grain only applies to the AV1 software profiles (got -p %s, "
                "which encodes with %s)." % (settings.video_profile, encoder))
    if settings.grain_option not in ("", "0"):
        return ("-S grain finds a grain level for each scene, and -g %s names one "
                "for the whole film: give one or the other."
                % settings.grain_option)
    if settings.upscale_resolution:
        return "-S grain does not go with -u, which encodes a film in one go."
    if (not settings.auto_video_profile and not settings.grain_option
            and videograin.grain_default_for(settings.video_profile) != "probe"):
        return ("-p %s synthesises no grain, so there is none to set per scene "
                "with -S grain; -g 0 with it has the grain measured."
                % settings.video_profile)
    return ""


def grain_wanted(settings) -> bool:
    """Whether a file with ``settings``, its profile and SVT-AV1 build settled,
    gets a grain level per scene."""
    if not (settings.grain_auto or settings.grain_probe_wanted) \
            or settings.upscale_resolution:
        return False
    if settings.per_scene is not None:
        return "grain" in settings.per_scene
    return rules.GRAIN_PER_SCENE[settings.svt_av1_auto_grain]


class Measuring:
    """The runs of a film, measured on a thread of their own. Each can be read
    as soon as it is known, and again later."""

    def __init__(self, runs: Iterable[encoderuns.Run]) -> None:
        self._known: list[encoderuns.Run] = []
        self._failure: BaseException | None = None
        self._ended = False
        self._more = threading.Condition()
        threading.Thread(target=self._measure, args=(runs,), daemon=True,
                         name="convert-video-scenes").start()

    def _measure(self, runs: Iterable[encoderuns.Run]) -> None:
        try:
            for run in runs:
                with self._more:
                    self._known.append(run)
                    self._more.notify_all()
        except BaseException as raised:  # noqa: BLE001 - re-raised by __iter__
            self._failure = raised
        finally:
            with self._more:
                self._ended = True
                self._more.notify_all()

    def __iter__(self) -> Iterator[encoderuns.Run]:
        at = 0
        while True:
            with self._more:
                while not self._ended and len(self._known) <= at:
                    self._more.wait()
                if len(self._known) <= at:
                    break
                run = self._known[at]
            yield run
            at += 1
        if self._failure is not None:
            raise self._failure

    def first(self) -> encoderuns.Run | None:
        """The film's first run, waited for; None when there is none."""
        return next(iter(self), None)


def measure(video: str, duration: float, size: tuple, settings) -> Measuring:
    """The measuring of ``video`` started, for ``settings.encoders`` encoders."""
    return Measuring(encoderuns.runs(
        video, duration, size, settings.encoders,
        decode_accel_args=settings.decode_accel))


class Cuts:
    """Where the runs of a film are cut, filled in as they are handed out: what
    the join wants to know of them."""

    def __init__(self) -> None:
        self.bounds: list = ["0"]
        self.starts: list = []
        self.lasts: list = []
        self.finals: list = []
        self.args: list = []
        self.levels: list = []
        # The cut and the first frame of what no run was handed out for.
        self.rest: tuple | None = ("0", None)

    def add(self, first, last, final: bool, args: str, end: str, after) -> None:
        """Note one run: its first and last frame, its arguments, where it ends, and
        the first frame ``after`` it."""
        self.bounds.append(end)
        self.starts.append(first)
        self.lasts.append(last)
        self.finals.append(final)
        self.args.append(args)
        self.rest = None if final else (end, after)

    def described(self) -> str:
        """The runs and their grain, for the log."""
        low, high = min(self.levels), max(self.levels)
        return "%d run%s, grain %s" % (
            len(self.levels), "" if len(self.levels) == 1 else "s",
            low if low == high else "%d-%d" % (low, high))


def remaining(relative: str, saved, cuts: Cuts) -> list:
    """The parts an earlier run divided the film into, all noted in ``cuts`` at once, and
    of those the ones it did not encode as ``(chunk, seconds)``. ``saved`` is what it
    left (:class:`encoderesume.State`)."""
    left = []
    ends = [part.cut for part in saved.parts[1:]] + [saved.end]
    for index, (part, end) in enumerate(zip(saved.parts, ends, strict=True)):
        cuts.add(part.first, part.last, part.final, part.args, end,
                 saved.rest[1] if saved.rest else None)
        level = _GRAIN.search(part.args)
        cuts.levels.append(int(level[1]) if level else 0)
        if not part.file:
            span = formatting.awk_number(end) - formatting.awk_number(part.cut)
            left.append((rules.Chunk(relative, index, part.cut, "%.3f" % span,
                                     part.final, args=part.args), span))
    return left


def runs_after(runs: Iterable, first: float) -> Iterator:
    """The ``runs`` from the frame at ``first`` on, the one it is in from there."""
    for run in runs:
        if run.end > first + 0.0005:
            yield run._replace(start=max(run.start, first),
                               scenes=tuple(at for at in run.scenes if at >= first))


def chunks(relative: str, video: str, duration: float, runs: Iterable, settings,
           cuts: Cuts) -> Iterator[tuple]:
    """Each run of ``video`` as ``(chunk, seconds)``, for the queue, and noted in
    ``cuts``."""
    # Everything but the grain is the same for all of them, and is worked out
    # from the source, which one look at it is enough for.
    shared = rules.shared_video_args(video, settings)
    for index, run in enumerate(runs, len(cuts.starts)):
        if pausecontrol.save_requested():
            return
        start = cuts.bounds[-1]
        end = "%.3f" % (duration if run.final
                        else scenecuts.seek_point(run.last, run.end))
        args = rules.with_grain(shared, run.grain, settings)
        cuts.add(run.start if index
                 else run.start + videosource.start_shift(video),
                 None if run.final else run.last, run.final, args, end, run.end)
        cuts.levels.append(run.grain)
        runlog.detail("%s: run %d from %s, %.1f s, %d scene(s), grain %d"
                      % (relative, index + 1, formatting.fmt_clock(
                          "%d" % run.start), run.end - run.start,
                         len(run.scenes), run.grain))
        span = "%.3f" % (formatting.awk_number(end)
                         - formatting.awk_number(start))
        yield (rules.Chunk(relative, index, start, span, run.final, args=args),
               run.end - run.start)
