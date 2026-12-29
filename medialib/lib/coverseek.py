"""Reading a long recording that has a cover from the middle.

ffmpeg from 9.1 on also times the packets of streams nothing reads. The clock
of an Ogg file's embedded cover is 33 bits wide at 90 kHz, and past half its
range (13 hours 15 minutes) ffmpeg takes the cover for 26 hours early, moves the
sound to match, and plays from the start of the page it landed on: up to a
second before the place asked for. Earlier releases skip those packets.
"""

from __future__ import annotations

import functools
import os
import re
import shutil

from medialib.lib import ffmpegselect, mediaprobe

__all__ = ["input_options"]

# The first release that times unread streams.
_FIRST_AFFECTED = (9, 1)

# Half the range of the cover's clock, in seconds.
_HALF_RANGE = 2 ** 32 / 90000

# A jump in time longer than this many seconds is corrected; the cover's false
# one is the whole range of its clock, 95444.
_LONGEST_JUMP = "100000"


def input_options(path: str, start: float) -> list[str]:
    """What ffmpeg has to be told ahead of ``-i path`` to begin exactly at
    ``start`` seconds: nothing, unless this build, this file and this place
    together go wrong."""
    if start < _HALF_RANGE:
        return []
    if not _affected(shutil.which("ffmpeg") or "ffmpeg") or not _has_cover(path):
        return []
    return ["-dts_delta_threshold", _LONGEST_JUMP]


@functools.cache
def _affected(binary: str) -> bool:
    """Whether the build times unread streams. A build from git names no
    release and counts as one that does: the option changes nothing there if
    it does not."""
    release = re.match(r"n?(\d+)\.(\d+)", ffmpegselect.ffmpeg_version(binary))
    return (release is None
            or (int(release[1]), int(release[2])) >= _FIRST_AFFECTED)


def _has_cover(path: str) -> bool:
    try:
        found = os.stat(path)
    except OSError:
        return False
    return _probed(path, found.st_size, found.st_mtime_ns)


@functools.lru_cache(maxsize=64)
def _probed(path: str, _size: int, _changed: int) -> bool:
    """Asked once per file as it stands: a book is read at every chapter."""
    return "1" in mediaprobe.output(
        path, "-show_entries", "stream_disposition=attached_pic",
        "-of", "default=nk=1:nw=1").split()
