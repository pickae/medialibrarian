"""convert-video's scene by scene encode (-S): which files get it, the measuring
of a film beside whatever else is running, and its runs as the chunks one
encoder each is given.

What a run is, and how a film is measured for it, is `medialib/lib/encoderuns.py`.
"""

from __future__ import annotations

import functools
import os
import subprocess
import threading
from collections.abc import Iterable, Iterator
from fractions import Fraction

from medialib.cli import convert_video as rules
from medialib.cli import convert_video_source as videosource
from medialib.lib import (
    encoderuns,
    encodescore,
    formatting,
    runlog,
    safety,
    scenecuts,
    scenequality,
    toolcapture,
    videograin,
)


def refusal(settings, video_args: str) -> str:
    """Why ``-S`` cannot be done with the run's other options, or ""."""
    parts = sorted((settings.per_scene or frozenset()) - {"off"})
    if not parts:
        return ""
    asked = "-S " + ",".join(parts)
    encoder = rules.encoder_of(video_args)
    if encoder != "libsvtav1":
        return ("%s only applies to the AV1 software profiles (got -p %s, "
                "which encodes with %s)." % (asked, settings.video_profile, encoder))
    if settings.upscale_resolution:
        return "%s does not go with -u, which encodes a film in one go." % asked
    if "quality" in parts and rules.video_quality_flag(video_args) != "-crf":
        return ("-S quality moves the quality level of each scene, and -p %s names a "
                "bitrate." % settings.video_profile)
    if "grain" not in parts:
        return ""
    if settings.grain_option not in ("", "0"):
        return ("-S grain finds a grain level for each scene, and -g %s names one "
                "for the whole film: give one or the other."
                % settings.grain_option)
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


def quality_wanted(settings) -> bool:
    """Whether a file with ``settings`` gets a quality level per scene."""
    return "quality" in (settings.per_scene or ()) \
        and not settings.upscale_resolution


def can_score(ffmpeg: str, folder: str) -> bool:
    """Whether that ffmpeg can score an encode against its source: it needs the xpsnr
    filter and an AV1 decoder."""
    stretch = encodescore.Stretch(0.0, 2)
    picture = os.path.join(folder, "scoring.mkv")
    encoded = os.path.join(folder, "scoring.obu")
    try:
        made = toolcapture.watched(
            [ffmpeg, "-nostdin", "-v", "quiet", "-y", "-f", "lavfi", "-i",
             "testsrc2=size=128x128:rate=5:duration=1", "-frames:v", "2", "-c:v",
             "ffv1", picture], announce=False, stdin=subprocess.DEVNULL)
        return (made.returncode == 0
                and encodescore.encode(picture, stretch, _TRIAL_ARGS, encoded,
                                       ffmpeg) is not None
                and bool(encodescore.score(picture, stretch, encoded, ffmpeg=ffmpeg)))
    finally:
        safety.remove_quietly(picture)
        safety.remove_quietly(encoded)


_TRIAL_ARGS = "-c:v libsvtav1 -crf 40 -preset 12 -pix_fmt yuv420p10le"


class Measuring:
    """The runs of a film, measured on a thread of their own. Each can be read
    as soon as it is known, and again later."""

    def __init__(self, runs: Iterable[encoderuns.Run],
                 scorer: scenequality.Scorer | None = None) -> None:
        self._scorer = scorer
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

    @property
    def step(self) -> int:
        """The steps the whole film's quality level moved up by to keep its size."""
        film = self._scorer.film if self._scorer else None
        return film.step if film else 0

    def first(self) -> encoderuns.Run | None:
        """The film's first run, waited for; None when there is none."""
        return next(iter(self), None)


def measure(video: str, duration: float, size: tuple, settings) -> Measuring:
    """The measuring of ``video`` started, for ``settings.encoders`` encoders."""
    scorer = None
    if settings.scene_quality:
        args, filters = rules.scoring_args(_plain_args(video, settings,
                                                       dolby_vision_mode=""))
        os.makedirs(settings.chunk_root, exist_ok=True)
        scorer = scenequality.Scorer(
            video, float(Fraction(videosource.video_frame_rate(video))),
            functools.partial(rules.with_quality, args), filters,
            settings.chunk_root, rules.video_ffmpeg(settings))
    return Measuring(encoderuns.runs(
        video, duration, size, settings.encoders,
        decode_accel_args=settings.decode_accel, grain=settings.scene_grain,
        grainy=settings.scene_grain or settings.grain_auto
        or settings.grain_level not in ("", "0"),
        scorer=scorer), scorer)


def _plain_args(video: str, settings, **changed) -> str:
    """The video arguments every run of ``video`` shares, without grain."""
    return rules.build_video_args(
        rules.profile_args(rules.video_profiles(), settings.video_profile), video,
        rules.Settings(**{**settings.__dict__, "grain_auto": False,
                          "grain_level": "0", **changed}))


class Cuts:
    """Where the runs of a film are cut, filled in as they are handed out: what
    the join wants to know of them."""

    def __init__(self) -> None:
        self.bounds: list = ["0"]
        self.starts: list = []
        self.lasts: list = []
        self.grains: list = []
        self.qualities: list = []

    def described(self, step: int = 0) -> str:
        """The runs, their grain and their quality levels, for the log, with the
        ``step`` the whole film moved up by."""
        runs = len(self.starts)
        said = ["%d run%s" % (runs, "" if runs == 1 else "s")]
        for name, levels in (("grain", self.grains), ("quality", self.qualities)):
            if levels:
                low, high = min(levels), max(levels)
                said.append("%s %s" % (name, low if low == high
                                       else "%d-%d" % (low, high)))
        if step:
            said.append("%+d for size" % step)
        return ", ".join(said)


def chunks(relative: str, video: str, duration: float, runs: Iterable, settings,
           cuts: Cuts) -> Iterator[tuple]:
    """Each run of ``video`` as ``(chunk, seconds)``, for the queue, and noted in
    ``cuts``."""
    # The rest is the same for all of them, and is worked out from the source, which
    # one look at it is enough for.
    shared = _plain_args(video, settings) if settings.scene_grain \
        else rules.build_video_args(rules.profile_args(
            rules.video_profiles(), settings.video_profile), video, settings)
    for index, run in enumerate(runs):
        start = cuts.bounds[-1]
        end = "%.3f" % (duration if run.final
                        else scenecuts.seek_point(run.last, run.end))
        cuts.bounds.append(end)
        cuts.starts.append(run.start if index
                           else run.start + videosource.start_shift(video))
        cuts.lasts.append(None if run.final else run.last)
        args, said = shared, ""
        if settings.scene_grain:
            args = rules.with_grain(args, run.grain, settings)
            cuts.grains.append(run.grain)
            said += ", grain %d" % run.grain
        if settings.scene_quality:
            args = rules.with_quality(args, run.change)
            cuts.qualities.append(rules.quality_level(args))
            said += ", quality %d" % cuts.qualities[-1]
        runlog.detail("%s: run %d from %s, %.1f s, %d scene(s)%s"
                      % (relative, index + 1, formatting.fmt_clock(
                          "%d" % run.start), run.end - run.start,
                         len(run.scenes), said))
        span = "%.3f" % (formatting.awk_number(end)
                         - formatting.awk_number(start))
        yield (rules.Chunk(relative, index, start, span, run.final, args=args),
               run.end - run.start)
