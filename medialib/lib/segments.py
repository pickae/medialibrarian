"""Planning where a long file is cut into pieces that encode in parallel.

Everything except the silence detection itself, which is an ffmpeg decode rather
than a calculation.

What is here is the arithmetic either side of it: the per-source scratch paths
that let the planner, the parallel encoders and the stitcher agree on a location
with no shared state, and the two passes that turn a duration into a chunk
count and a list of silence-nudged cut points.

Both passes read their inputs with the same coercion - a duration of "" or
"later" is zero, not an error - so a missing probe result plans a file of
length zero rather than stopping the run. That is a deliberate property, and
the one coercion rule in ``formatting.awk_number`` keeps it, including where
that rule departs from gawk on values too large for a double.
"""

import hashlib
import os
from collections.abc import Iterable

from medialib.lib.formatting import awk_number

__all__ = [
    "MIN_CHUNK_VARIABLE",
    "MOST_NUDGE_SECONDS",
    "SEEK_COPY_JOBS",
    "chunk_count",
    "chunk_dir_for",
    "plan_file_for",
    "seg_plan",
    "select_boundaries",
    "silence_midpoints",
]

# How many candidates' seek copies the planner makes at once. A copy is its
# own demux, one core's worth at most. Beside a full encode queue it slows to
# several times its idle pace, so running a handful at once adds up nearly
# one-for-one: four take about as long as one. Past a handful the disk becomes
# the limit. A long book is most of a GB, and an HDD reading a few files at
# once seeks between them instead of streaming.
SEEK_COPY_JOBS = 4

# The setting naming the shortest chunk worth cutting, in seconds of audio. A
# file is cut into one chunk per core only while each would be at least this
# long, and into fewer once it is not: a three-minute song cut thirty-two ways
# is a join of six-second slivers for no gain.
MIN_CHUNK_VARIABLE = "audioChunkMinSeconds"

# The furthest a cut is moved to a silence, in seconds, however long the chunks
# are. Speech pauses every few seconds, so a wider search only decodes more: with
# half a chunk either side it would decode the whole file, which for a book of
# 300 hours is minutes on every core before the first chunk is encoded.
MOST_NUDGE_SECONDS = 300.0


def _md5(text: str) -> str:
    return hashlib.md5(os.fsencode(text)).hexdigest()


def chunk_dir_for(chunk_root: str, relative_path: str) -> str:
    """The chunk directory for one source, under ``chunk_root``."""
    return f"{chunk_root}/{_md5(relative_path)}"


def plan_file_for(plan_root: str, relative_path: str) -> str:
    """The planning base path for one source, under ``plan_root``.

    The same hash as :func:`chunk_dir_for`, on purpose: the two are read by
    different processes that never talk to each other.
    """
    return f"{plan_root}/{_md5(relative_path)}"


def seg_plan(duration: object, jobs: object) -> str | None:
    """``"<n> <segment> <window>"`` for a file of ``duration`` seconds.

    None when there are fewer than two cores, which leaves the file whole.

    ``jobs`` is used twice and not the same way each time: the count is printed
    truncated, while the segment length divides by the value itself. A fractional
    core count is not a thing a machine reports, but the two readings have to
    stay two: rounding once would change the segment length the moment anything
    passed a fraction through.

    Anything that is not a whole number is refused outright, because a word
    compared as text gets past a numeric guard and then divides by zero.
    """
    count = awk_number(jobs)
    if count < 2:
        return None
    segment = awk_number(duration) / count
    return f"{int(count)} {segment:.6f} {_nudge(segment):.6f}"


def _nudge(segment: float) -> float:
    """How far from where the arithmetic put it a cut may be moved: half a
    segment, and never more than :data:`MOST_NUDGE_SECONDS`."""
    return min(segment / 2, MOST_NUDGE_SECONDS)


def chunk_count(duration: object, jobs: object, least: float) -> str:
    """How many chunks a file of ``duration`` seconds is cut into, as the
    ``jobs`` the two passes below read: one per core, ``jobs`` itself while
    every chunk would be at least ``least`` seconds long, and otherwise as many
    as fit that long, which below two leaves the file whole. A ``least`` of
    zero sets no floor.
    """
    count = awk_number(jobs)
    if least > 0:
        count = min(count, float(int(awk_number(duration) // least)))
    return "%g" % count


def _first_field(line: str) -> str:
    """The first whitespace-separated field, or "" for a blank line.

    Reading the whole line would give the same number - the numeric prefix
    cannot cross a blank, which is also what separates the fields.
    """
    fields = line.split()
    return fields[0] if fields else ""


def silence_midpoints(text: str) -> list[float]:
    """The middle of every silence silencedetect printed, in seconds.

    ffmpeg prints a silence's start and its end on two separate lines, so the
    start is carried from one line to the next. A start with no end after it -
    a silence still running when the window closed - gives nothing.
    """
    midpoints = []
    start: float | None = None
    for line in text.split("\n"):
        fields = line.split()
        for index, field in enumerate(fields):
            if field == "silence_start:" and index + 1 < len(fields):
                start = awk_number(fields[index + 1])
            elif field == "silence_end:" and index + 1 < len(fields) \
                    and start is not None:
                end = awk_number(fields[index + 1])
                midpoints.append((start + end) / 2)
                start = None
    return midpoints


def select_boundaries(
    midpoints: Iterable[str], duration: object, jobs: object
) -> list[str]:
    """The interior cut points, ascending, for candidate silence ``midpoints``.

    One boundary is wanted every ``duration / jobs`` seconds. Each is moved to
    the nearest candidate within half a segment of it, at most
    :data:`MOST_NUDGE_SECONDS` away, and stays where the
    arithmetic put it when no candidate is near enough - so a file with no
    detected silence is still cut, just not at a quiet moment.

    Two guards keep the pieces from collapsing. A candidate is not eligible
    within a fifth of a segment of the previous cut - which starts out as the
    beginning of the file - or of the end. And a chosen boundary within one
    second of the previous one is dropped rather than moved: the mark does not
    advance with it, so the piece before simply runs on and there is one piece
    fewer, never a one-second one.
    """
    lines = list(midpoints)
    # A numeric sort, whose tie-break between equal numbers is the whole
    # line's bytes. The tie-break cannot change the answer (equal numbers
    # are interchangeable once read).
    lines.sort(key=lambda line: (awk_number(line), os.fsencode(line)))
    mids = [awk_number(_first_field(line)) for line in lines]

    count = awk_number(jobs)
    if count < 2:
        return []
    total = awk_number(duration)
    segment = total / count
    window = _nudge(segment)

    out: list[str] = []
    previous = 0.0
    k = 1
    while k < count:
        target = k * segment
        best = target
        best_distance = window + 1
        for mid in mids:
            distance = abs(mid - target)
            if (
                distance <= window
                and distance < best_distance
                and mid > previous + segment * 0.2
                and mid < total - segment * 0.2
            ):
                best_distance = distance
                best = mid
        k += 1
        if best <= previous + 1:
            continue
        out.append(f"{best:.3f}")
        previous = best
    return out
