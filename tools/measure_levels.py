#!/usr/bin/env python3
"""Measure which quality level of convert-video looks as good as which.

convert-video moves its quality level by fixed figures: for the resolution, the
speed, the encoder. This encodes samples of your own films at six levels around
today's, scores them against the film and says which level would have come out
as good as the one it is compared with:

    tools/measure_levels.py resolution -o scores/ films/*.mkv
    tools/measure_levels.py profiles -o scores/ -p av1Fast,x265BluRay films/*.mkv
    tools/measure_levels.py builds -o scores/ -f ~/a/ffmpeg,~/b/ffmpeg films/*.mkv
    tools/measure_levels.py hdr -o scores/ films-in-hdr10/*.mkv

  * **resolution**: one film scaled to each size below its own. All are scaled
    back up to the film's size before they are scored, the source with them, so
    that the loss from encoding counts and the loss from scaling does not.
    Compared with 1080p. A film smaller than 1080p tells nothing here.
  * **profiles**: other profiles against av1BluRay.
  * **builds**: av1BluRay on other ffmpeg builds against the one on PATH.
  * **hdr**: an HDR10 film against its own SDR version, both seen in SDR.

Give the films of one kind at a time: a table is about the films it was given.
They are only read, and called by number in what is printed and kept.

Samples are encoded without film grain synthesis, which no score can judge.
Where the level that would be as good lies past the six, three more are tried on that
side, up to three times; a result past those is not worked out but marked. The second
column of levels is by SSIMULACRA2 instead of XPSNR: where the two point different
ways, the measurement decides nothing. The third is by the worst frames with the
grain blurred away, which shows the blocks and bands of colour that XPSNR forgives.

A run that was stopped goes on where it was: every result is in
<output>/measured.jsonl. It takes the whole machine, so run nothing beside it.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from medialib.cli import convert_video as rules
from medialib.cli import convert_video_probes as probes
from medialib.cli import convert_video_source as videosource
from medialib.cli import convert_video_startup as startup
from medialib.lib import encodescore, hostmem, ratecurves, resolutions

REFERENCE = "av1BluRay"

# How far from today's level the samples are encoded.
STEPS = (-7, -4, -1, 2, 5, 8)

# How far apart they are, how many more are tried at a time where the level looked for
# lies past them, and how many times.
APART, MORE, TIMES = 3, 3, 3

# The sizes a film is scaled to, as the 16:9 frame it has to fit.
SIZES = (("4320p", 7680, 4320), ("2160p", 3840, 2160), ("1440p", 2560, 1440),
         ("1080p", 1920, 1080), ("720p", 1280, 720), ("SD", 854, 480))

# HDR10 as an SDR screen shows it.
TO_SDR = ("setparams=color_primaries=bt2020:color_trc=smpte2084:colorspace=bt2020nc,"
          "zscale=t=linear:npl=203,format=gbrpf32le,zscale=p=bt709,"
          "tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv,format=yuv420p10le")
SDR_COLOURS = " -color_primaries bt709 -color_trc bt709 -colorspace bt709"

_LEVEL = re.compile(r"(-crf|-cq) [0-9]+")
_COLOURS = re.compile(r" -(?:color_primaries|color_trc|colorspace) \S+")
_HDR_KEYS = re.compile(r":(?:mastering-display|content-light)=[^:\s]+")


class Film(NamedTuple):
    """What is known of a film. ``number`` is all that is ever said of it."""

    number: int
    path: str
    width: int
    height: int
    seconds: float
    rate: float


class Variant(NamedTuple):
    """One way to encode a film: ffmpeg's output arguments at ``today``'s level,
    and the filters that make the source and the result comparable."""

    name: str
    today: int
    args: str
    size: tuple[int, int]
    before: str = ""
    after: str = ""
    ffmpeg: str = "ffmpeg"
    steps: tuple[int, ...] = STEPS

    def at(self, level: int) -> str:
        return _LEVEL.sub(lambda found: "%s %d" % (found[1], level), self.args, 1)

    def levels(self) -> list[int]:
        return sorted({max(1, self.today + step) for step in self.steps})

    def further(self, past: int) -> Variant:
        """The same with more levels tried, below the lowest or above the highest."""
        end = min(self.steps) if past < 0 else max(self.steps)
        return self._replace(steps=tuple(sorted((*self.steps, *(
            end + past * APART * more for more in range(1, MORE + 1))))))


class Scored(NamedTuple):
    """One sample at one level."""

    level: int
    bits: int
    pixels: int
    xpsnr: float
    ssimulacra2: float | None
    blurred: float | None = None


class Found(NamedTuple):
    """What one film says of a variant: the level as good as the reference by
    either score, and how much larger or smaller than today it makes the file.
    A level past those that were tried is None, and ``past`` says on which side:
    -1 below them, 1 above."""

    today: int
    level: float | None
    second: float | None
    size: float | None
    past: int = 0
    blurred: float | None = None


def film_of(number: int, path: str) -> Film | None:
    width, height, _order, _aspect = videosource.video_dimensions(path)
    rate = videosource.video_frame_rate(path)
    seconds = videosource._media_duration(path)
    if not (str(width).isdigit() and str(height).isdigit() and rate and seconds):
        return None
    top, _slash, bottom = rate.partition("/")
    return Film(number, path, int(width), int(height), float(seconds),
                int(top) / int(bottom))


_facts = probes.SvtBuildRank(hdr=False).facts


def variant(name: str, film: Film, profile: str = REFERENCE, *,
            ffmpeg: str = "ffmpeg", size: tuple[int, int] | None = None) -> Variant:
    """``profile`` for the film as convert-video would encode it, without grain
    synthesis, at ``size``."""
    base = rules.profile_args(rules.VIDEO_PROFILES, profile)
    settings = rules.Settings(video_profile=profile, encoder=rules.encoder_of(base),
                              grain_option="off")
    if settings.encoder == "libsvtav1":
        startup.apply_svt_build(settings, _facts(shutil.which(ffmpeg) or ffmpeg))
    args = rules.build_video_args(base, film.path, settings)
    whole = (film.width, film.height)
    size = size or whole
    level = _LEVEL.search(base)
    if not level:
        raise ValueError("%s has no quality level" % profile)
    today = int(level[0].split()[1]) + rules.quality_bias_for(*size)
    before = after = ""
    if size != whole:
        args += " -vf scale=%d:%d" % size
        after = "scale=%d:%d" % whole
        before = "scale=%d:%d,%s" % (*size, after)
    return Variant(name, today, args, size, before, after, ffmpeg)


def by_resolution(film: Film) -> tuple[Variant | None, list[Variant]]:
    """1080p, and every other size up to the film's own."""
    made = {}
    for name, width, height in SIZES:
        part = min(1.0, width / film.width, height / film.height)
        size = (2 * round(film.width * part / 2), 2 * round(film.height * part / 2))
        if resolutions.tier_of(*size) == name and name not in made:
            made[name] = variant(name, film, size=size)
    reference = made.pop("1080p", None)
    return reference, list(made.values())


def by_dynamic_range(film: Film) -> tuple[Variant | None, list[Variant]]:
    """The film in SDR, and as it is. None where it is not HDR10."""
    hdr = variant("HDR10", film)
    if " -color_trc smpte2084" not in hdr.args:
        return None, []
    sdr = _HDR_KEYS.sub("", _COLOURS.sub("", hdr.args)) + SDR_COLOURS
    return (hdr._replace(name="SDR", args="%s -vf %s" % (sdr, TO_SDR), before=TO_SDR),
            [hdr._replace(before=TO_SDR, after=TO_SDR)])


def points(scored: Sequence[Scored], by: str = "xpsnr") -> list[ratecurves.Point]:
    """The curve of one variant over its samples, by one of their scores."""
    rows = []
    for one in scored:
        value = getattr(one, by)
        if value is None:
            return []
        rows.append(("", "", one.level, one.bits, one.pixels, value))
    return ratecurves.curves(rows).get(("", ""), [])


def level_as_good(curve: Sequence[ratecurves.Point],
                  score: float) -> tuple[float | None, int]:
    """The level at which ``curve`` reaches ``score``; where that is more than
    half a step past the levels that were tried, None and on which side."""
    level = ratecurves.level_for_score(curve, score)
    slack = 1.5
    if level < curve[0].quality - slack:
        return None, -1
    return (None, 1) if level > curve[-1].quality + slack else (level, 0)


def compared(reference: Sequence[Scored], wanted: int, other: Sequence[Scored],
             today: int) -> Found:
    """What ``other``, whose level is ``today``, says next to the ``reference``
    at the level ``wanted``."""
    def told(by: str) -> tuple[float | None, int]:
        base, curve = points(reference, by), points(other, by)
        if not base or not curve:
            return None, 0
        return level_as_good(curve, ratecurves.interpolate(
            [one.quality for one in base], [one.score for one in base], wanted))

    level, past = told("xpsnr")
    size = None
    if level is not None:
        curve = points(other)
        levels = [one.quality for one in curve]
        sizes = [math.log(one.bpp) for one in curve]
        size = math.exp(ratecurves.interpolate(levels, sizes, level)
                        - ratecurves.interpolate(levels, sizes, today)) - 1
    return Found(today, level, told("ssimulacra2")[0], size, past, told("blurred")[0])


def table(name: str, found: Sequence[Found]) -> list[str]:
    """What the films say of one variant, as lines."""
    told = [one.level - one.today for one in found if one.level is not None]
    lines = []
    if told:
        lines.append(_middle(found, told))
    for past, where in ((-1, "lower than any tried"), (1, "higher than any tried")):
        films = sum(one.past == past for one in found)
        if films:
            lines.append("%s on %d film(s)" % (where, films))
    second = [one.second - one.today for one in found if one.second is not None]
    if told and second and statistics.median(told) * statistics.median(second) < 0 \
            and min(abs(statistics.median(told)), abs(statistics.median(second))) >= 0.5:
        lines.append("the two scores point different ways: decides nothing")
    return ["  %-14s%s" % (name if not at else "", line)
            for at, line in enumerate(lines)]


def _middle(found: Sequence[Found], told: Sequence[float]) -> str:
    def by(levels: Sequence[float | None]) -> str:
        moves = [level - one.today for one, level in zip(found, levels, strict=True)
                 if level is not None]
        return "%+5.1f" % statistics.median(moves) if moves else "  -  "

    return ("%+5.1f  (%+.1f to %+.1f, %d film(s))   by SSIMULACRA2 %s   blurred %s"
            "   size %+.0f %%") % (
        statistics.median(told), min(told), max(told), len(told),
        by([one.second for one in found]), by([one.blurred for one in found]),
        100 * statistics.median(one.size for one in found if one.size is not None))


class Store:
    """What was measured, by a digest of everything the result depends on, so
    that a change measures again and no name is kept."""

    def __init__(self, path: str) -> None:
        self.path = path
        self.held: dict[str, Scored] = {}
        self.lock = threading.Lock()
        try:
            with open(path, encoding="utf-8") as lines:
                for line in lines:
                    try:
                        key, *value = json.loads(line)
                        self.held[key] = Scored(*value)
                    except (ValueError, TypeError):
                        continue  # a line cut off when a run was stopped
        except OSError:
            pass

    def add(self, key: str, value: Scored) -> None:
        with self.lock:
            self.held[key] = value
            with open(self.path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps([key, *value]) + "\n")


def digest(film: Film, stretch: encodescore.Stretch, one: Variant, level: int,
           build: tuple) -> str:
    held = os.stat(film.path)
    return hashlib.sha256(repr((
        held.st_size, held.st_mtime_ns, tuple(stretch), one.at(level), one.before,
        one.after, build)).encode()).hexdigest()[:24]


class Measuring:
    """The samples of all films, several at a time."""

    def __init__(self, store: Store, scratch: str, jobs: int, count: int) -> None:
        self.store, self.scratch = store, scratch
        self.jobs, self.count = jobs, count
        self.opinions = bool(shutil.which(encodescore.SCORER))
        self.stopped = False
        self.made = 0

    def at_once(self, size: tuple[int, int]) -> int:
        """How many encoders of this size the memory holds."""
        needed = rules.SVT_AV1_WORKER_GIB.get(
            resolutions.tier_of(*size), max(rules.SVT_AV1_WORKER_GIB.values()))
        free = hostmem.available_ram_bytes() / 1024 ** 3
        room = int(free * rules.SVT_AV1_RAM_HEADROOM / needed) if free else 1
        return max(1, min(self.jobs, room))

    def film(self, film: Film, variants: Sequence[Variant]) -> dict[str, list[Scored]]:
        """Every variant's samples: only those that worked at every level of all
        of them, as one that is missing somewhere would tilt the comparison."""
        stretches = encodescore.samples(film.seconds, film.rate, self.count)
        found: dict[str, list[list[Scored | None]]] = {}
        for one in variants:
            build = _facts(shutil.which(one.ffmpeg) or one.ffmpeg)[:2]
            wanted = [(stretch, level) for stretch in stretches
                      for level in one.levels()]

            def measure(job: tuple[encodescore.Stretch, int], one: Variant = one,
                        build: tuple = build) -> Scored | None:
                return self._sample(film, *job, one, build)

            pool = concurrent.futures.ThreadPoolExecutor(self.at_once(one.size))
            try:
                told = list(pool.map(measure, wanted))
            except BaseException:
                self.stopped = True
                raise
            finally:
                pool.shutdown(cancel_futures=True)
            each = len(one.levels())
            found[one.name] = [told[at:at + each] for at in range(0, len(told), each)]
        whole = [at for at in range(len(stretches))
                 if all(None not in held[at] for held in found.values())]
        return {name: [value for at in whole for value in held[at] if value]
                for name, held in found.items()}

    def _sample(self, film: Film, stretch: encodescore.Stretch, level: int,
                one: Variant, build: tuple) -> Scored | None:
        if self.stopped:
            return None
        key = digest(film, stretch, one, level, build)
        if key in self.store.held:
            return self.store.held[key]
        with tempfile.TemporaryDirectory(dir=self.scratch) as folder:
            made = encodescore.encode(film.path, stretch, one.at(level),
                                      os.path.join(folder, "sample"), one.ffmpeg)
            if made is None or self.stopped:
                return None
            frames = encodescore.score(film.path, stretch, made.path,
                                       before=one.before, after=one.after)
            if not frames:
                return None
            coarse = encodescore.blurred(film.path, stretch, made.path,
                                         before=one.before, after=one.after)
            second = encodescore.second_opinion(
                film.path, stretch, made.path, folder, before=one.before,
                after=one.after) \
                if self.opinions else None
        if self.stopped:
            return None
        value = Scored(level, made.bits, one.size[0] * one.size[1] * stretch.frames,
                       statistics.median(frames), second,
                       encodescore.low_end(coarse) if coarse else None)
        self.store.add(key, value)
        self.made += 1
        return value


def answer(measuring: Measuring, film: Film, reference: Variant, one: Variant,
           found: dict[str, list[Scored]]) -> Found | None:
    """What ``one`` says next to the ``reference``, both measured already as
    ``found``, with more levels tried where the one looked for lies past them."""
    told = None
    for tried in range(TIMES + 1):
        if not found[reference.name] or not found[one.name]:
            return told
        told = compared(found[reference.name], reference.today, found[one.name], one.today)
        wider = one.further(told.past) if told.past else one
        if tried == TIMES or wider.levels() == one.levels():
            return told
        one = wider
        found = measuring.film(film, [reference, one])
    return told


def plan(args: argparse.Namespace) -> Callable[
        [Film], tuple[Variant | None, list[Variant]]]:
    """What is compared with what, for a film."""
    if args.what == "resolution":
        return by_resolution
    if args.what == "hdr":
        return by_dynamic_range
    if args.what == "profiles":
        names = [name for name in args.profiles.split(",") if name != REFERENCE]
        return lambda film: (variant(REFERENCE, film),
                             [variant(name, film, name) for name in names])
    builds = [os.path.expanduser(path) for path in args.builds.split(",") if path]

    def called(path: str) -> str:
        kind, release = _facts(path)
        return "%s %s" % (kind, ".".join(map(str, release)))
    return lambda film: (variant("on PATH", film), [
        variant(called(path), film, ffmpeg=path) for path in builds])


def parsed(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(__doc__ or "").partition("\n\n")[0],
        epilog="The top of this file says how it measures.")
    parser.add_argument("what", choices=("resolution", "profiles", "builds", "hdr"))
    parser.add_argument("films", nargs="+", help="films of one kind")
    parser.add_argument("-o", "--output", required=True,
                        help="folder for the results, which a later run goes on from")
    parser.add_argument("-p", "--profiles", default="av1Fast,x265BluRay,x265Fast",
                        help="with profiles: which (default: %(default)s)")
    parser.add_argument("-f", "--builds", default="",
                        help="with builds: the other ffmpeg binaries")
    parser.add_argument("-n", "--samples", type=int, default=encodescore.SAMPLES,
                        help="samples per film (default: %(default)s)")
    parser.add_argument("-j", "--jobs", type=int,
                        default=max(1, (os.cpu_count() or 1) // 6),
                        help="samples at once, fewer where memory is short "
                        "(default: %(default)s)")
    args = parser.parse_args(argv)
    if args.what == "builds" and not args.builds:
        parser.error("builds needs -f")
    if args.samples < 1 or args.jobs < 1:
        parser.error("-n and -j are at least 1")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parsed(argv)
    os.makedirs(args.output, exist_ok=True)
    variants_of = plan(args)
    results: dict[str, list[Found]] = {}
    with tempfile.TemporaryDirectory(dir=args.output, prefix="samples.") as scratch:
        measuring = Measuring(Store(os.path.join(args.output, "measured.jsonl")),
                              scratch, args.jobs, args.samples)
        started = time.monotonic()
        for number, path in enumerate(args.films, 1):
            film = film_of(number, path)
            reference, others = variants_of(film) if film else (None, [])
            if film is None or reference is None or not others:
                print("film %d: nothing to compare" % number, flush=True)
                continue
            found = measuring.film(film, [reference, *others])
            base = found[reference.name]
            if not base:
                print("film %d: no sample could be scored" % number, flush=True)
                continue
            middle = statistics.fmean(one.score for one in points(base)
                                      if one.quality == min(
                reference.levels(), key=lambda level: abs(level - reference.today)))
            print("film %d: %dx%d, %s scores %.1f dB near today's level" % (
                number, film.width, film.height, reference.name, middle), flush=True)
            for one in others:
                told = answer(measuring, film, reference, one, found)
                if told:
                    results.setdefault(one.name, []).append(told)
                else:
                    print("  %s: no sample could be scored" % one.name, flush=True)
            left = len(args.films) - number
            if left and measuring.made:
                print("  about %.0f minutes for the rest" % (
                    (time.monotonic() - started) / number * left / 60), flush=True)
    print("\nHow far to move today's level, middle film (lowest to highest):")
    for name, found_of in results.items():
        print("\n".join(table(name, found_of)))
    return 0 if results else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nStopped. The same command goes on from here.", file=sys.stderr)
        sys.exit(130)
