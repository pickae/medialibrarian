"""ingest-movies's join: a split film's parts appended into one Matroska file.

A film that spans several discs arrives as stacked parts - "<film> Part1.mkv",
"<film> Part2.mkv", or cd1/cd2, pt1/pt2 - which the server plays one after
the other. Joined, the film is one file: one entry, one resume point, one set
of chapters, and every phase after the layout works on it as on any film.

The parts of one cut are the files of a folder that read as the same film and
edition with their stacking token taken off (:func:`plexnames.film_key` and
the edition, read by :func:`plexnames._markers`), numbered 1..N without a gap.
They are joined only when mkvmerge can append them cleanly: the same tracks in
the same order - type, codec and language - and the same picture. Anything
else is left stacked, and the run says why.

mkvmerge's append runs the timestamps on, chapters included, and keeps every
track - the subtitles too. What it wrote is checked before anything is moved:
its length is the parts' together, and its chapters are the parts', each
part's shifted by the length of the parts before it. Only then does the joined
film take its name, and each part is kept as "<part> - old.mkv", the name the
improve remux keeps an original under. Nothing is ever overwritten; a folder
whose parts have been joined holds no stacked parts any more, so a rerun finds
nothing to do.

On by default; ``joinFilmParts=off`` leaves split films stacked.
"""

from __future__ import annotations

import json
import os
import re

from medialib.cli import ingest_movies as rules
from medialib.lib import (
    editionchapters,
    filmrecord,
    phaselog,
    plexnames,
    ramscratch,
    safety,
    settings,
    toolcapture,
)
from medialib.lib.runlog import log

# The on/off setting that turns the join off.
JOIN_VARIABLE = "joinFilmParts"

PHASE = "joining split films' parts"

# How far the joined film's length may stray from the parts' together, per
# part: mkvmerge runs each part on from the last timestamp of the one before,
# which can differ from the length the part's header states by a frame or a
# trailing audio packet.
LENGTH_SLACK_SECONDS = 2.0

# The number a stacking token ends in.
_NUMBER = re.compile(r"([0-9]+)$")

# What separates a name from a stacking token that was written after a dash.
_TRAILING_SEPARATORS = " -._"


def enabled() -> bool:
    """Whether the run joins split films: unless ``joinFilmParts`` says off."""
    return settings.switched_on(JOIN_VARIABLE)


def joined_stem(stem: str) -> tuple:
    """(the stem the parts join under, the keyword, the part number) for one
    part's ``stem``, or ("", "", 0) where it is not a numbered part.

    The joined stem is the part's stem with its stacking token taken off, and
    nothing else: the film, its id and its edition stay as the part writes
    them. The token has to be the last thing in the name - where the server
    reads it - so a name with anything written after its token is not read as
    a part here.
    """
    _edition, part, eaten = plexnames._markers(stem)
    if not part:
        return "", "", 0
    words = stem.split()
    tail = "".join(words[len(words) - eaten:])
    squeezed = re.sub(r"[\s._-]", "", tail)
    if squeezed.lower() != part.lower():
        return "", "", 0
    number = _NUMBER.search(part)
    if number is None:
        return "", "", 0
    head = " ".join(words[:len(words) - eaten]).rstrip(_TRAILING_SEPARATORS)
    if not head:
        return "", "", 0
    return head, part[:number.start()].lower(), int(number.group(1))


def split_films_in(directory: str) -> list:
    """(joined stem, [part paths in order], why not) for every split film in
    one folder: ``why not`` is "" for a set of parts that can be joined by
    name, else the reason it is left stacked. A lone "Part1" is no split film
    and is not answered at all."""
    groups: dict = {}
    for name in sorted(rules._names_in(directory)):
        path = os.path.join(directory, name)
        if not (plexnames.is_video_name(name) and os.path.isfile(path)):
            continue
        if plexnames.is_kept_copy(name):
            continue
        stem, keyword, number = joined_stem(plexnames.video_stem(name))
        if not stem:
            continue
        groups.setdefault(stem, []).append((number, keyword, path))
    found = []
    for stem in sorted(groups):
        parts = sorted(groups[stem])
        numbers = [number for number, _keyword, _path in parts]
        paths = [path for _number, _keyword, path in parts]
        if len(parts) < 2:
            continue
        why = ""
        if len({keyword for _number, keyword, _path in parts}) > 1:
            why = "its parts are numbered with different words"
        elif len(set(numbers)) != len(numbers):
            why = "part %d is there more than once" % next(
                number for number in numbers if numbers.count(number) > 1)
        elif numbers != list(range(1, len(numbers) + 1)):
            missing = sorted(set(range(1, max(numbers) + 1)) - set(numbers))
            why = ("part %s is missing" % ", ".join(map(str, missing))
                   if missing else "its parts do not start at 1")
        found.append((stem, paths, why))
    return found


def _identify(path: str) -> dict:
    """``mkvmerge -J`` of one file, {} where it could not be read."""
    try:
        done = filmrecord.output(["mkvmerge", "-J", path], path)
        document = json.loads(done.stdout.decode("utf-8", "surrogateescape"))
    except (OSError, ValueError):
        return {}
    return document if isinstance(document, dict) else {}


def _duration(document: dict) -> float | None:
    """The length mkvmerge reads off a file, in seconds."""
    container = document.get("container")
    properties = (container.get("properties")
                  if isinstance(container, dict) else None)
    value = properties.get("duration") if isinstance(properties, dict) else None
    if isinstance(value, (int, float)) and value > 0:
        return value / 1e9
    return None


def _layout(document: dict) -> list:
    """Each track as what an append has to find the same in every part: its
    type, codec and language, and for video its picture, for audio its
    channels and rate."""
    tracks = []
    for entry in document.get("tracks") or []:
        if not isinstance(entry, dict):
            continue
        properties = entry.get("properties") or {}
        kind = entry.get("type", "")
        row = [kind, entry.get("codec", ""), properties.get("codec_id", ""),
               properties.get("language_ietf") or properties.get("language", "")]
        if kind == "video":
            row += [properties.get("pixel_dimensions", ""),
                    properties.get("default_duration", "")]
        elif kind == "audio":
            row += [properties.get("audio_channels", ""),
                    properties.get("audio_sampling_frequency", "")]
        tracks.append(tuple(row))
    return tracks


_WHAT = ("type", "codec", "codec", "language", "", "")
_VIDEO = ("resolution", "frame rate")
_AUDIO = ("channels", "sample rate")


def _difference(first: list, other: list, number: int) -> str:
    """Why part ``number``'s tracks cannot be appended to part 1's, "" when
    they can."""
    if len(first) != len(other):
        return "part %d has %d tracks where part 1 has %d" % (
            number, len(other), len(first))
    for index, (mine, theirs) in enumerate(zip(first, other, strict=True)):
        if mine == theirs:
            continue
        for field, (a, b) in enumerate(zip(mine, theirs, strict=False)):
            if a == b:
                continue
            if field < 4:
                what = _WHAT[field]
            else:
                what = (_VIDEO if mine[0] == "video" else _AUDIO)[field - 4]
            return "track %d of part %d differs in its %s (%s, part 1 %s)" % (
                index + 1, number, what, b or "none", a or "none")
        return "track %d of part %d differs" % (index + 1, number)
    return ""


def _chapters(path: str) -> list | None:
    """The chapter starts ffprobe reads off a file, in seconds; None where it
    could not be read."""
    try:
        done = filmrecord.output(["ffprobe", "-v", "error", "-show_chapters",
                                  "-of", "json", path], path)
        document = json.loads(done.stdout.decode("utf-8", "surrogateescape"))
    except (OSError, ValueError):
        return None
    if not isinstance(document, dict):
        return None
    starts = []
    for chapter in document.get("chapters") or []:
        try:
            starts.append(float(chapter.get("start_time")))
        except (TypeError, ValueError, AttributeError):
            return None
    return starts


def mismatch(parts: list) -> tuple:
    """(why the parts cannot be appended - "" when they can, their lengths,
    their chapter starts) for a split film's ``parts``."""
    documents = [_identify(path) for path in parts]
    lengths = []
    for number, document in enumerate(documents, 1):
        if not document.get("tracks"):
            return "part %d could not be read" % number, [], []
        length = _duration(document)
        if length is None:
            return "the length of part %d could not be read" % number, [], []
        lengths.append(length)
    first = _layout(documents[0])
    if not any(track[0] == "video" for track in first):
        return "part 1 has no video", [], []
    for number, document in enumerate(documents[1:], 2):
        why = _difference(first, _layout(document), number)
        if why:
            return why, [], []
    chapters = []
    for number, path in enumerate(parts, 1):
        # An append would run each cut of one part into those of the next.
        if editionchapters.holds_several(path):
            return "part %d holds several cuts" % number, [], []
        starts = _chapters(path)
        if starts is None:
            return "the chapters of part %d could not be read" % number, [], []
        chapters.append(starts)
    return "", lengths, chapters


def check_joined(joined: str, lengths: list, chapters: list,
                 track_count: int) -> str:
    """"" when ``joined`` is the parts appended, else why it is not: the
    parts' length together, their tracks, and their chapters run on."""
    document = _identify(joined)
    if len(document.get("tracks") or []) != track_count:
        return "the joined film does not have the parts' %d tracks" % track_count
    length = _duration(document)
    slack = LENGTH_SLACK_SECONDS * len(lengths)
    if length is None:
        return "the joined film's length could not be read"
    if abs(length - sum(lengths)) > slack:
        return ("the joined film runs %.1f s where the parts run %.1f s "
                "together" % (length, sum(lengths)))
    expected: list[float] = []
    offset = 0.0
    for length_of_part, starts in zip(lengths, chapters, strict=True):
        expected.extend(start + offset for start in starts)
        offset += length_of_part
    found = _chapters(joined)
    if found is None:
        return "the joined film's chapters could not be read"
    if len(found) != len(expected):
        return ("the joined film has %d chapters where the parts have %d"
                % (len(found), len(expected)))
    for index, (got, wanted) in enumerate(zip(found, expected, strict=True)):
        if abs(got - wanted) > slack:
            return ("chapter %d of the joined film starts at %.1f s, not at "
                    "%.1f s where it runs on from the parts before it"
                    % (index + 1, got, wanted))
    return ""


def _blocked(directory: str, stem: str, parts: list) -> str:
    """Why a join would overwrite something, "" where it would not."""
    target = os.path.join(directory, stem + ".mkv")
    if os.path.lexists(target):
        return "%s is already there" % os.path.basename(target)
    for name in rules._names_in(directory):
        if plexnames.is_video_name(name) and \
                plexnames.video_stem(name) == stem and \
                not plexnames.is_kept_copy(name):
            return "%s is already there" % name
    for path in parts:
        old = plexnames.old_name_for(path)
        if os.path.lexists(old):
            return "%s is already there" % os.path.basename(old)
    return ""


def join_parts(directory: str, stem: str, parts: list, root: str) -> bool:
    """One split film's parts joined into "<stem>.mkv" beside them, and each
    part kept as "<part> - old.<ext>". Whether it was; a part set left as it
    was is said why."""
    target = os.path.join(directory, stem + ".mkv")
    place = "./" + os.path.relpath(target, root).replace(os.sep, "/")

    def leave(why: str) -> bool:
        log("WARNING: %s, its %d parts left stacked: %s"
            % (why, len(parts), place))
        return False

    blocked = _blocked(directory, stem, parts)
    if blocked:
        return leave(blocked)
    why, lengths, chapters = mismatch(parts)
    if why:
        return leave(why)
    track_count = len(_identify(parts[0]).get("tracks") or [])

    log("Joining the %d parts of %s" % (len(parts), place))
    total = sum(rules._size_of(path) for path in parts)
    scratch, on_disk, status = ramscratch.ram_scratch_dir_for(
        str(total) if total else "", "joinParts", directory)
    if status != 0:
        return leave("no scratch directory could be made")
    ramscratch.add_exit_cleanup([scratch])
    if on_disk:
        log("  Too large for the RAM scratch, working on disk instead")
    try:
        joined = os.path.join(scratch, "joined.mkv")
        argv = ["mkvmerge", "-q", "-o", joined, parts[0]]
        for path in parts[1:]:
            argv += ["+", path]
        status = rules._run(argv)
        if not toolcapture.warnings_at_most(status) \
                or rules._is_matroska(joined) is not True:
            return leave("mkvmerge could not append them")
        why = check_joined(joined, lengths, chapters, track_count)
        if why:
            return leave(why)
        # Checked again, right before: nothing that appeared while the join
        # ran is overwritten.
        blocked = _blocked(directory, stem, parts)
        if blocked:
            return leave(blocked)
        if not safety.safe_rename(joined, target):
            return leave("the joined film could not be put in place")
        filmrecord.forget(target)
    finally:
        ramscratch.release_exit_cleanup([scratch])

    for path in parts:
        old = plexnames.old_name_for(path)
        if not safety.safe_rename(path, old):
            log("WARNING: could not be kept as %s, so the joined film and "
                "this part both stand: ./%s" % (
                    os.path.basename(old),
                    os.path.relpath(path, root).replace(os.sep, "/")))
    log("  Joined: %s, each part kept as \"<part>%s\""
        % (place, plexnames.OLD_LABEL))
    return True


def join_split_films(root: str) -> int:
    """Every split film's parts under ``root`` joined into one file, where
    they can be appended cleanly. How many films were joined."""
    if not enabled():
        phaselog.omitted(PHASE, JOIN_VARIABLE + "=off", log)
        return 0
    # Found before the phase is said, so a library with no split film in it
    # hears that there was nothing to join rather than that it is joining.
    found = [(directory, film)
             for directory in [root] + rules._folders_below(root)
             if not rules.is_bonus_folder(directory)
             for film in split_films_in(directory)]
    joined = 0
    with phaselog.Phase(PHASE, found, log):
        for directory, (stem, parts, why) in found:
            if why:
                place = "./" + os.path.relpath(
                    os.path.join(directory, stem + ".mkv"),
                    root).replace(os.sep, "/")
                log("WARNING: %s, its parts left stacked: %s" % (why, place))
                continue
            if join_parts(directory, stem, parts, root):
                joined += 1
            safety.exit_if_aborted()
    return joined

