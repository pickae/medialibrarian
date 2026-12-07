"""How different a recording's two channels are: the stereo image the content
classifier (:mod:`medialib.lib.aicontentkind`) is told about.

A full-cast audio drama is produced in real stereo, with voices panned and
effects and music placed across the field. A narrated audiobook is one voice in
the middle: mono, or two channels carrying the same sound (dual mono), which is
how most shops sell narration. Channel count cannot tell dual mono from real
stereo, so this measures how far apart the channels are.

The measure is the energy of the side signal (L - R) / 2 against the mid
signal (L + R) / 2, in dB, over a few short windows spread across the
recording. Each window sits in the middle of a track, away from the jingles and
music at its start and end. The median window is the answer, so one scene of
narration in a drama or one music bed in an audiobook does not decide it.

On a sample of a labelled library, narrated books measured from about -34 dB
down to no side signal at all, and stereo audio dramas mostly -8 to -20 dB:
hence :data:`WIDE_ABOVE_DB` and :data:`DUAL_MONO_BELOW_DB`. A talk podcast can
be either, so the image weighs between drama and audiobook, not on podcasts.
"""

from __future__ import annotations

import re
import statistics
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from medialib.lib import onlinecover

__all__ = [
    "WINDOWS",
    "WINDOW_SECONDS",
    "WIDE_ABOVE_DB",
    "DUAL_MONO_BELOW_DB",
    "StereoImage",
    "windows",
    "measure",
]

# How many windows are measured, and how long each is.
WINDOWS = 6
WINDOW_SECONDS = 15.0

# Side below mid, in dB: above WIDE_ABOVE_DB the channels clearly differ, below
# DUAL_MONO_BELOW_DB they carry the same sound, in between they differ a little.
WIDE_ABOVE_DB = -25.0
DUAL_MONO_BELOW_DB = -40.0

# A window whose mid signal is quieter than this is silence, and says nothing.
SILENT_DB = -60.0

# Mid on the first channel, side on the second; astats then gives each's level.
_MID_SIDE = ("pan=stereo|c0=0.5*c0+0.5*c1|c1=0.5*c0-0.5*c1,"
             "astats=measure_perchannel=RMS_level:measure_overall=none")
_RMS = re.compile(r"RMS level dB:\s*(\S+)")


@dataclass(frozen=True)
class StereoImage:
    """The channel count and, for two or more channels, the median window's
    side level against its mid level in dB (``-inf`` when the channels are
    identical) over ``windows`` measured windows."""

    channels: int
    side_db: float | None = None
    windows: int = 0

    @property
    def kind(self) -> str:
        """"mono", "dual mono", "narrow stereo" or "wide stereo"; "stereo"
        for two channels none of whose windows could be measured."""
        if self.channels < 2:
            return "mono"
        if self.side_db is None:
            return "stereo"
        if self.side_db < DUAL_MONO_BELOW_DB:
            return "dual mono"
        if self.side_db <= WIDE_ABOVE_DB:
            return "narrow stereo"
        return "wide stereo"

    def describe(self) -> str:
        """One line for a prompt: what the image is, and the figure it is."""
        if self.channels < 2:
            return "mono (one channel)"
        if self.side_db is None:
            return "%d channels (how different they are was not measured)" \
                % self.channels
        level = ("no side signal at all" if self.side_db == float("-inf")
                 else "side %.0f dB below mid" % -self.side_db)
        meaning = {
            "dual mono": "two channels carrying the same sound (left = right)",
            "narrow stereo": "the two channels differ only a little",
            "wide stereo": "the two channels clearly differ",
        }[self.kind]
        return "%s - %s (%s, median of %d windows of %d s)" % (
            self.kind, meaning, level, self.windows, WINDOW_SECONDS)


def windows(tracks: Sequence[str],
            seconds_of: Callable[[str], float]) -> list[tuple[str, float]]:
    """Where the windows are: (track, start in seconds), :data:`WINDOWS` of
    them at most. With that many tracks or more, the middle of tracks spread
    evenly over the list; with fewer, windows spread evenly through each."""
    if not tracks:
        return []
    if len(tracks) >= WINDOWS:
        step = len(tracks) / WINDOWS
        picked = [tracks[int(step * (i + 0.5))] for i in range(WINDOWS)]
        per_track = 1
    else:
        picked = list(tracks)
        per_track = WINDOWS // len(tracks)
    found = []
    for track in picked:
        seconds = seconds_of(track)
        for i in range(per_track):
            centre = seconds * (i + 0.5) / per_track
            found.append((track, max(0.0, centre - WINDOW_SECONDS / 2)))
    return found


def _window_db(track: str, start: float) -> float | None:
    """Side against mid in dB for the window of ``track`` at ``start``, or
    None when it could not be measured or is silent."""
    try:
        done = subprocess.run(
            ["ffmpeg", "-nostdin", "-hide_banner", "-nostats",
             "-ss", "%.3f" % start, "-t", "%.3f" % WINDOW_SECONDS,
             "-i", track, "-map", "0:a:0", "-af", _MID_SIDE, "-f", "null", "-"],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return None
    levels = _RMS.findall(done.stderr.decode(errors="replace"))
    if len(levels) < 2:
        return None
    try:
        mid, side = float(levels[0]), float(levels[1])
    except ValueError:
        return None
    if mid < SILENT_DB:
        return None
    return side - mid


def measure(tracks: Sequence[str]) -> StereoImage | None:
    """The stereo image of the recording made of ``tracks``, in order; None
    when not even its channel count can be read."""
    if not tracks:
        return None
    channels = onlinecover.media_channels(tracks[0])
    if channels < 1:
        return None
    if channels == 1:
        return StereoImage(channels)
    levels = [db for track, start in windows(tracks, onlinecover.media_seconds)
              if (db := _window_db(track, start)) is not None]
    if not levels:
        return StereoImage(channels)
    return StereoImage(channels, statistics.median(levels), len(levels))
