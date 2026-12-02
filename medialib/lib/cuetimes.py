"""The times in a subtitle or lyrics file: reading an SRT, WebVTT or LRC one, and
writing an SRT one.

Its own module because chapters, podcast ads, feed transcripts and lyrics tags
all read and write these, and one definition of the format beats several that
agree today.
"""

from __future__ import annotations

import re

__all__ = ["CUE_TIMING", "LRC_LINE", "MARKUP", "ms", "srt_stamp"]

# An SRT or WebVTT cue's timing line: start and end, the hours optional, a comma
# or a dot before the fraction. Each time is four groups, for :func:`ms`.
CUE_TIMING = re.compile(
    r"(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{1,3})\s*-->\s*"
    r"(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{1,3})")

# A timed LRC line: minutes, seconds, an optional fraction, then the words.
LRC_LINE = re.compile(r"^\[(\d+):(\d{1,2})(?:[.:](\d{1,3}))?\](.*)$")

# What a cue's text carries that is not said: HTML-style tags and ASS overrides.
MARKUP = re.compile(r"<[^>]*>|\{\\[^}]*\}")


def ms(hours, minutes, seconds, fraction) -> int:
    """One time of :data:`CUE_TIMING` in milliseconds; ``hours`` may be None
    and ``fraction`` has one to three digits."""
    return ((int(hours or 0) * 60 + int(minutes)) * 60 + int(seconds)) * 1000 \
        + int(fraction.ljust(3, "0")[:3])


def srt_stamp(milliseconds: int) -> str:
    """``HH:MM:SS,mmm``, as an SRT cue's timing line writes it; a negative time
    is written as nought."""
    milliseconds = max(milliseconds, 0)
    return "%02d:%02d:%02d,%03d" % (milliseconds // 3600000, milliseconds // 60000 % 60,
                                    milliseconds // 1000 % 60, milliseconds % 1000)
