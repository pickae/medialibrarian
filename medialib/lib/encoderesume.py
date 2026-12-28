"""A film's half-finished video encode, kept in a folder beside where the film will be,
for a later run to carry on with.

The folder holds pieces of encoded video and ``resume.json``, which says what each piece
holds, what is still to be encoded, and what the encode was made of: the source and the
options. The file is written last and under another name first, so a folder it is in is a
whole one.

The film is a list of consecutive :class:`Part`, encoded or not. Every time is that of a
frame in the source. A part whose encoder was stopped is two: the frames there are, and
the rest, which begins at the next frame.
"""

from __future__ import annotations

import bisect
import json
import os
import shutil
import statistics
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field

from medialib.lib import safety, scenecuts

__all__ = ["SHORTEST", "Part", "Source", "State", "differing", "drop", "folder_for",
           "header", "is_folder", "kept_packets", "load", "packet_times", "room_missing", "save",
           "source_of", "split", "take"]

NAME = "resume.json"
VERSION = 1

# A piece shorter than this many seconds is encoded again.
SHORTEST = 2.0


@dataclass(frozen=True)
class Source:
    """What tells one source from another."""

    name: str
    size: int
    modified: int
    seconds: float


@dataclass
class Part:
    """A stretch of the film: ``cut`` is where the source is sought to for it, as it is
    written, and ``first`` and ``last`` the times of its frames, None where they are
    not known. ``args`` are its encoder arguments where they are its own. ``file`` is
    its piece in the folder, "" for one still to be encoded."""

    cut: str
    first: float | None
    last: float | None
    final: bool
    args: str = ""
    file: str = ""
    frames: int = 0
    seconds: float = 0.0


@dataclass
class State:
    """What ``resume.json`` holds. ``end`` is where the last part ends. ``rest`` is the
    cut and the first frame of what was not divided into parts yet."""

    source: Source
    options: dict
    args: str
    profile: str
    end: str
    parts: list[Part] = field(default_factory=list)
    rest: tuple | None = None

    def share(self) -> float:
        """How much of the film is encoded, from 0 to 1."""
        encoded = sum(part.seconds for part in self.parts if part.file)
        return min(1.0, encoded / self.source.seconds) if self.source.seconds else 0.0


def folder_for(output: str) -> str:
    """The folder of the film that will be ``output``. Hidden, and with no name a media
    server or a later run would take for a film."""
    parent, name = os.path.split(output)
    return os.path.join(parent, ".%s.resume" % os.path.splitext(name)[0])


def is_folder(name: str) -> bool:
    """Whether a folder of this name is one of :func:`folder_for`."""
    return name.startswith(".") and name.endswith(".resume")


def source_of(path: str, seconds: float) -> Source:
    said = os.stat(path)
    return Source(os.path.basename(path), said.st_size, said.st_mtime_ns,
                  round(seconds, 3))


def load(folder: str) -> State | None:
    """What is in ``folder``; None where there is nothing whole."""
    try:
        with open(os.path.join(folder, NAME), encoding="utf-8") as handle:
            said = json.load(handle)
        if said.pop("version") != VERSION:
            return None
        state = State(**{**said, "source": Source(**said["source"]),
                         "parts": [Part(**part) for part in said["parts"]]})
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return None
    if not all(os.path.isfile(os.path.join(folder, part.file))
               for part in state.parts if part.file):
        return None
    return state


def differing(saved: Mapping, now: Mapping) -> list[str]:
    """The options that are not the same in both."""
    return sorted(name for name in {*saved, *now} if saved.get(name) != now.get(name))


# --- what an encoder left -----------------------------------------------------

def packet_times(path: str) -> list[float]:
    """When each frame of an encode is shown, in the order they are stored."""
    try:
        done = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
             "packet=pts_time", "-of", "csv=p=0", path],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False)
    except OSError:
        return []
    found = []
    for line in done.stdout.split():
        try:
            found.append(float(line.strip(",")))
        except ValueError:
            break
    return found


def kept_packets(times: Sequence[float], before: float = float("inf")) -> int:
    """How many of the packets of a stopped encode, from the first, are sure to be a
    stretch without a hole that ends ahead of ``before``. A frame can be stored ahead of
    others shown before it, which may never have been written, and the last one may be
    cut off: what counts is what is followed by nothing shown earlier."""
    after = [float("inf")] * (len(times) + 1)
    for at in range(len(times) - 1, -1, -1):
        after[at] = min(after[at + 1], times[at])
    highest, sure = float("-inf"), 0
    for at, time in enumerate(times):
        if at and highest < min(after[at], before):
            sure = at
        highest = max(highest, time)
    return sure


def split(part: Part, zero: float, times: Sequence[float],
          frames_at: Callable[[float], Sequence[float]]) -> tuple[Part, Part | None] | None:
    """``part`` as what is kept of a stopped encode of it and what is still to be
    encoded: the second is None where nothing is. The whole is None where too little is
    there, or where it or the part ends in the source cannot be told.

    ``times`` are those of the frames there are, from ``zero`` in the source on, and
    ``frames_at`` gives the times of the source's frames for some seconds before one and
    the next after it. An encoder that is asked to stop leaves out single frames just
    ahead of its last ones, so what is there is held against them."""
    if not times or (part.last is None and not part.final):
        return None
    around = sorted(frames_at(zero + max(times)))
    if len(around) < 2:
        return None
    step = statistics.median(b - a for a, b in zip(around, around[1:], strict=False))
    there = sorted(zero + time for time in times)

    def has(time: float) -> bool:
        at = bisect.bisect(there, time - step / 2)
        return at < len(there) and there[at] <= time + step / 2

    # A frame the source has and no encode shows, in a damaged one, is not a hole.
    begun = next((at for at, time in enumerate(around) if has(time)), len(around))
    hole = next((time for time in around[begun:] if not has(time)), float("inf"))
    frames = kept_packets(times, hole - zero - step / 2)
    if not frames:
        return None
    reached = zero + max(times[:frames])
    seconds = max(times[:frames]) - min(times[:frames])
    last = min(around, key=lambda time: abs(time - reached))
    if seconds < SHORTEST or abs(last - reached) > step / 2:
        return None
    after = next((time for time in around if time > last), None)
    if after is None:
        return None
    done = Part(part.cut, part.first, last, False, part.args, "kept", frames,
                seconds + step)
    if part.last is not None and after > part.last + step / 2:
        done.last, done.final = part.last, part.final
        return done, None
    return done, Part("%.3f" % scenecuts.seek_point(last, after), after, part.last,
                      part.final, part.args)


def take(path: str, dest: str, frames: int, shift: bool) -> bool:
    """The first ``frames`` frames of an encode copied to ``dest``, on its own clock, or
    from 0 where ``shift``."""
    done = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", *([] if shift else ["-copyts"]),
         "-i", path, "-map", "0:v:0", "-c", "copy", "-frames:v", str(frames),
         "-f", "matroska", dest],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL, check=False)
    return done.returncode == 0 and len(packet_times(dest)) == frames


def header(path: str) -> str:
    """A digest of what an encode says of itself ahead of its frames: two with the same
    can be joined."""
    try:
        done = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_data_hash",
             "SHA256", "-show_entries", "stream=codec_name,extradata_hash", "-of",
             "csv=p=0", path],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False)
    except OSError:
        return ""
    return done.stdout.strip()


# --- the folder ---------------------------------------------------------------

def room_missing(folder: str, size: int) -> int:
    """How many bytes are missing where ``folder`` is, or will be, for ``size`` more."""
    there = os.path.abspath(folder)
    while not os.path.isdir(there):
        there = os.path.dirname(there)
    return max(0, size - shutil.disk_usage(there).free)


def save(folder: str, state: State,
         bring: Mapping[int, Callable[[str], bool]]) -> bool:
    """``state`` written into ``folder``, once ``bring`` has put each new piece there:
    by the number of its part, what writes it to the path it is given. False where that
    failed, with what was there before left as it was."""
    os.makedirs(folder, exist_ok=True)
    numbers = [int(name[:-5]) for name in os.listdir(folder)
               if name.endswith(".part") and name[:-5].isdigit()]
    free = max(numbers, default=-1) + 1
    written = []
    path = os.path.join(folder, NAME)
    try:
        for at, write in sorted(bring.items()):
            name = "%04d.part" % free
            free += 1
            written.append(os.path.join(folder, name))
            if not write(written[-1]):
                raise OSError("a piece could not be written")
            state.parts[at].file = name
        with open(path + ".new", "w", encoding="utf-8") as handle:
            json.dump({"version": VERSION, **asdict(state)}, handle, indent=1)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(path + ".new", path)
    except OSError:
        for one in (*written, path + ".new"):
            safety.remove_quietly(one)
        _remove_if_empty(folder)
        return False
    _clean(folder, {part.file for part in state.parts})
    return True


def drop(folder: str) -> None:
    """The folder and what this module put in it removed, ``resume.json`` first."""
    safety.remove_quietly(os.path.join(folder, NAME))
    _clean(folder, set())
    _remove_if_empty(folder)


def _clean(folder: str, wanted: set) -> None:
    try:
        names = os.listdir(folder)
    except OSError:
        return
    for name in names:
        if name.endswith((".part", ".new")) and name not in wanted:
            safety.remove_quietly(os.path.join(folder, name))


def _remove_if_empty(folder: str) -> None:
    try:
        os.rmdir(folder)
    except OSError:
        pass
