"""How the cuts of one film differ, and whether they could be one file: the films
kept in several cuts, in one folder or as one here and one in the library, mapped
against each other (:mod:`medialib.lib.cutmap`) and reported, and written as one file
that plays each of them (:mod:`medialib.lib.multicut`) where the shorter ones are the
longest with scenes left out.

It runs on ``-O multicut``, which writes only with ``-w``, or in a full ingest where
the ``multiCut`` setting says ``report`` or ``insert``.

The films' own files are opened for reading and nothing else, whatever happens: not
deleted, renamed, or marked as replaced. The new file is made in a scratch folder,
checked frame by frame, and only then given its name.
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Callable, Iterable, Sequence
from typing import NamedTuple

from medialib import commands
from medialib.cli import ingest_movies_plex as plexphase
from medialib.cli.ingest_discs import Clips, DoneRecord
from medialib.cli.ingest_movies_discs import DONE_RECORD
from medialib.lib import (
    acrosscuts,
    audiostitch,
    chapterdb,
    clioptions,
    cutmap,
    diskturn,
    editionchapters,
    filmrecord,
    mediaprobe,
    mediaserver,
    multicut,
    padding,
    phaselog,
    plexcarry,
    plexcompare,
    plexnames,
    ramscratch,
    safety,
    settings,
    toolcapture,
)

__all__ = ["LIST", "PHASE", "Cut", "groups", "how_joined", "lines", "report", "wanted",
           "writes"]

CHOICES = ("off", "report", "insert")

PHASE = "comparing the cuts of one film"

# What was found, one file for each folder given.
LIST = os.path.join("ingest-movies", "ingest-movies-multicut-%s.txt")

# How far a file's length may be from what its disc says, in seconds.
SAME_LENGTH = 1.5

# The most differences listed one by one.
LISTED = 60


def wanted() -> bool:
    """Whether a full ingest reports the cuts: only where ``multiCut`` says so."""
    value = (settings.value("multiCut") or "off").casefold()
    if value not in CHOICES:
        raise clioptions.UsageError(
            'The multiCut setting says "%s". It is off, report or insert.' % value)
    return value != "off"


def writes() -> bool:
    """Whether a full ingest writes the multi-cut files too."""
    return wanted() and settings.value("multiCut").casefold() == "insert"


class Cut(NamedTuple):
    """One file of a film, and what its picture is, as far as joining goes."""

    path: str
    edition: str
    codec: str = ""
    width: int = 0
    height: int = 0
    pixels: str = ""
    transfer: str = ""
    interlaced: bool = False
    dolby_vision: bool = False

    @property
    def name(self) -> str:
        return self.edition or "no edition name"


def read_cut(path: str, edition: str = "") -> Cut:
    """The cut at ``path``, its picture probed."""
    found = mediaprobe.document(
        path, "-select_streams", "v:0", "-show_entries",
        "stream=codec_name,width,height,pix_fmt,color_transfer,field_order"
        ":stream_side_data=side_data_type").get("streams") or [{}]
    video = found[0]
    return Cut(
        path, edition, str(video.get("codec_name") or ""),
        int(video.get("width") or 0), int(video.get("height") or 0),
        str(video.get("pix_fmt") or ""), str(video.get("color_transfer") or ""),
        str(video.get("field_order") or "progressive") not in ("progressive", "unknown"),
        any("DOVI" in str(side.get("side_data_type"))
            for side in video.get("side_data_list") or ()))


# --- which files are cuts of one film --------------------------------------------


def _edition(path: str) -> tuple[str, str]:
    base, _tag = plexnames.untagged_base(os.path.basename(os.path.dirname(path)))
    return plexnames.read_stem(base, os.path.splitext(os.path.basename(path))[0])


def groups(movies: Iterable[str], in_library: Callable[[str], list] = lambda _movie: []
           ) -> list[list[str]]:
    """The films of ``movies`` there are several files of, each as its files: those
    in one folder that are one film by their names, and the copies ``in_library``
    names. The converted copies ``-r`` writes, the multi-cut files and the parts of a
    split film are no cuts."""
    found: dict[tuple[str, str], list[str]] = {}
    for movie in movies:
        edition, part = _edition(movie)
        if part or plexnames.is_multi_cut(movie) \
                or plexnames.CONVERTED_EDITION.casefold() in edition.casefold().split():
            continue
        stem = os.path.splitext(os.path.basename(movie))[0]
        found.setdefault((os.path.dirname(movie), plexnames.film_key(stem)), []).append(movie)
    several = []
    for files in found.values():
        every = list(files)
        for copy in (copy for movie in files for copy in in_library(movie)):
            if not plexnames.is_kept_copy(copy) and all(
                    os.path.realpath(copy) != os.path.realpath(kept) for kept in every):
                every.append(copy)
        if len(every) > 1:
            several.append(every)
    return several


def _library(log: Callable[[str], None]) -> Callable[[str], list]:
    """What names a film's files in the media server's library that can be read from
    here; nothing for any film where there is no server to ask."""
    provider = mediaserver.provider()
    try:
        copies = provider.local().copies()
    except mediaserver.MediaServerError as error:
        log("%s could not be asked for the library's cuts: %s" % (provider.display, error))
        return lambda _movie: []
    index = plexphase._index(copies)

    def named(movie: str) -> list:
        found, _how = plexphase._found(movie, index, copies)
        return [copy.files[0] for copy in found
                if len(copy.files) == 1 and os.path.isfile(copy.files[0])]
    return named


# --- the report ------------------------------------------------------------------


def _clock(seconds: float) -> str:
    whole, part = divmod(round(seconds * 1000), 1000)
    return "%d:%02d:%02d.%03d" % (whole // 3600, whole % 3600 // 60, whole % 60, part)


def _count(number: int, what: str, several: str = "") -> str:
    return "%d %s" % (number, what if number == 1 else several or what + "s")


def _barred(backbone: Cut) -> str:
    """Why a longest cut cannot be the one file, "" where it can."""
    if backbone.interlaced:
        return "is interlaced"
    if backbone.codec == "vc1":
        return "is VC-1, which nothing encodes"
    return ""


def how_joined(found: cutmap.CutMap, backbone: Cut, other: Cut) -> list[str]:
    """Whether one file could play both cuts, and what would have to be done to the
    scenes only the shorter one has."""
    if not found.only_backbone and not found.only_other:
        return ["the same cut twice: nothing to join"]
    why = _barred(backbone)
    if why:
        return ["could not be one file: the longer cut " + why]
    if found.insert:
        said = ["could be one file: the shorter cut is the longer one with scenes left "
                "out, so no picture has to be added"]
    elif backbone.dolby_vision:
        said = ["could not be one file: the longer cut is Dolby Vision, and the shorter "
                "one has scenes of its own"]
    else:
        differs = [what for what, mine, theirs in (
            ("codec", backbone.codec, other.codec),
            ("size", (backbone.width, backbone.height), (other.width, other.height)),
            ("bit depth", backbone.pixels, other.pixels),
            ("dynamic range", backbone.transfer, other.transfer),
            ("scan", backbone.interlaced, other.interlaced)) if mine != theirs]
        said = ["could be one file, with the shorter cut's own scenes added after the "
                "end: " + ("encoded anew, as their %s differ%s" % (
                    " and ".join(differs), "s" if len(differs) == 1 else "")
                    if differs else "copied as they are")]
    if plexcompare.tier(other.width, other.height) \
            > plexcompare.tier(backbone.width, backbone.height):
        said.append("the shorter cut would play at the longer one's %dx%d; its own file "
                    "has %dx%d" % (backbone.width, backbone.height,
                                   other.width, other.height))
    return said


def lines(found: cutmap.CutMap, backbone: Cut, other: Cut) -> list[str]:
    """The map of two cuts in words."""
    said = ["longer:  %s (%s)" % (os.path.basename(backbone.path), backbone.name),
            "shorter: %s (%s)" % (os.path.basename(other.path), other.name)]
    together = sum(part.backbone.seconds for part in found.shared)
    said.append("shared: %s in %s, by %s" % (
        _clock(together), _count(len(found.shared), "stretch", "stretches"),
        " and ".join(found.evidence)))
    for spans, whose in ((found.only_backbone, "the longer cut"),
                         (found.only_other, "the shorter cut")):
        if spans:
            said.append("only in %s: %s, %s" % (
                whose, _count(len(spans), "scene"),
                _clock(sum(span.seconds for span in spans))))
            said += ["  %s - %s  (%s)" % (
                _clock(span.start), _clock(span.stop), _count(span.frames, "frame"))
                for span in spans[:LISTED]]
            if len(spans) > LISTED:
                said.append("  and %d more" % (len(spans) - LISTED))
    return said + how_joined(found, backbone, other)


def on_one_disc(discs: Iterable[list[Clips]], longer: float, shorter: float
                ) -> tuple[Clips, Clips] | None:
    """The clip lists of two films that run ``longer`` and ``shorter`` seconds, where
    one disc holds a title as long as each."""
    for titles in discs:
        pair = [next((title for title in titles
                      if abs(title.seconds - seconds) <= SAME_LENGTH), None)
                for seconds in (longer, shorter)]
        if pair[0] and pair[1] and pair[0] is not pair[1]:
            return pair[0], pair[1]
    return None


def _checked(found: cutmap.CutMap, clips: tuple[Clips, Clips]) -> tuple[cutmap.CutMap, str]:
    """``found`` with the disc's clip lists as evidence, where they say the same; and
    what they say where they do not."""
    longer, shorter = (set(title.clips) for title in clips)
    if bool(longer - shorter) == bool(found.only_backbone) \
            and bool(shorter - longer) == bool(found.only_other):
        return found._replace(evidence=(*found.evidence, "disc clips")), ""
    return found, ("the disc's clip lists say otherwise: %s only in the longer cut, %d "
                   "only in the shorter one" % (
                       _count(len(longer - shorter), "clip"), len(shorter - longer)))


class _Pair(NamedTuple):
    """One of the other cuts of a film, mapped against the longest: the map, the two
    cuts, and both as they were read to be compared."""

    found: cutmap.CutMap
    backbone: Cut
    other: Cut
    longest: cutmap.Film
    film: cutmap.Film
    # The shape the longest was read in to be compared with the other, and which
    # soundtracks of the two were listened to.
    aspect: float
    audio: tuple[int, int]


def _mapped(files: list[str], discs: Sequence[list[Clips]] = ()
            ) -> tuple[list[str], list[_Pair]]:
    """The report of one film, every other cut against the longest, and the maps."""
    profiles = {path: plexcompare.read_profile(path, _edition(path)[0]) for path in files}
    ranked = sorted((path for path in files if profiles[path] is not None),
                    key=lambda path: -(profiles[path].seconds))  # type: ignore[union-attr]
    said = ["could not be read: " + path for path in files if profiles[path] is None]
    pairs: list[_Pair] = []
    if len(ranked) < 2:
        return said, pairs
    longest, *others = ranked
    films: dict[tuple[float, int], cutmap.Film] = {}
    for path in others:
        if safety.abort_requested():
            return said, pairs
        pair = plexcompare.audio_pair(profiles[longest], profiles[path])  # type: ignore[arg-type]
        audio = (pair[0].stream, pair[1].stream) if pair else (0, 0)
        names = [Cut(longest, _edition(longest)[0]), Cut(path, _edition(path)[0])]
        try:
            cutmap.check_rates(longest, path, audio)
            shown, others_shown = cutmap.shapes(longest, path)
            if (shown, audio[0]) not in films:
                films = {(shown, audio[0]): cutmap.read(longest, audio[0], aspect=shown)}
            read = {longest: films[shown, audio[0]],
                    path: cutmap.read(path, audio[1], aspect=others_shown)}
            found = cutmap.mapped(read[longest], read[path])
        except cutmap.NoMapError as why:
            said += ["%s (%s) and %s (%s): no map, %s" % (
                os.path.basename(names[0].path), names[0].name,
                os.path.basename(names[1].path), names[1].name, why)]
            continue
        cuts = {cut.path: read_cut(cut.path, cut.edition) for cut in names}
        seconds = {name: profiles[name].seconds for name in cuts}  # type: ignore[union-attr]
        clips = on_one_disc(discs, seconds[found.backbone], seconds[found.other])
        otherwise = ""
        if clips:
            found, otherwise = _checked(found, clips)
        said += lines(found, cuts[found.backbone], cuts[found.other])
        said += [otherwise] if otherwise else []
        # By their frames the second of the two can be the longer one.
        turned = found.backbone != longest
        pairs.append(_Pair(found, cuts[found.backbone], cuts[found.other],
                           read[found.backbone], read[found.other],
                           others_shown if turned else shown,
                           audio[::-1] if turned else audio))
    return said, pairs


# --- writing the one file ---------------------------------------------------------------


class _NotWritten(Exception):
    """Why there is no multi-cut file of a film."""


class _Track(NamedTuple):
    """A soundtrack the longest cut's file has not, laid out on its time."""

    path: str
    name: str
    language: str
    starts: float
    commentary: bool


def target_of(files: Sequence[str]) -> str:
    """Where the multi-cut file of a film goes: beside the first of its ``files``."""
    folder, name = os.path.split(files[0])
    return os.path.join(folder, plexnames.multi_cut_stem(os.path.splitext(name)[0]) + ".mkv")


def _standing(files: Sequence[str]) -> str:
    """What stands where the file would go: "" for nothing or one made of other files,
    which a new one replaces, else what to say."""
    target = target_of(files)
    if not os.path.lexists(target):
        return ""
    before = multicut.made_from(target)
    if before is None:
        return ("not written: %s is already there and was not made by this command"
                % os.path.basename(target))
    if before == sorted(multicut.identity(path) for path in files):
        return "already written, and its cuts are unchanged: " + os.path.basename(target)
    return ""


def _joinable(pairs: Sequence[_Pair]) -> list[_Pair]:
    """The cuts that go into one file with the longest: it with scenes left out."""
    return [pair for pair in pairs if pair.found.insert and pair.found.only_backbone
            and not _barred(pair.backbone)
            and pair.backbone.path == pairs[0].backbone.path]


def _marks(pairs: Sequence[_Pair]) -> list[tuple[float, str]]:
    """The film's chapters in the time of the longest cut: its own, or another cut's
    where only that has names, or any at all."""
    longest = pairs[0].backbone.path
    own = chapterdb.existing_chapters(longest)
    best = own if own and own.names else None
    marks = list(zip(own.starts, own.names, strict=False)) if best and own else []
    for pair in pairs:
        theirs = chapterdb.existing_chapters(pair.other.path)
        if theirs is None or not theirs.names or (
                best and (best.kind == "named" or theirs.kind != "named")):
            continue
        across = acrosscuts.across(pair.found, pair.other.path)
        best = theirs
        marks = list(acrosscuts.chapters(theirs, across.passages, across.seconds).chapters)
    return marks


def _tracks(pairs: Sequence[_Pair], scratch: str, log: Callable[[str], None]
            ) -> list[_Track]:
    """The soundtracks to add: those only another cut has, and a cut's own where what
    is heard at one of its joins is not the longest cut's."""
    longest = pairs[0].backbone
    mine = plexcompare.read_profile(longest.path, longest.edition)
    done: list[_Track] = []
    taken = set()
    for pair in pairs:
        theirs = plexcompare.read_profile(pair.other.path, pair.other.edition)
        if mine is None or theirs is None:
            raise _NotWritten("the soundtracks could not be read")
        across = acrosscuts.across(pair.found, pair.other.path)
        fill = plexcarry.filling(mine)
        plan = plexcarry.plan(mine, theirs, None, "", lambda _track: True,
                              lambda _track: (), keep_tracks=True, better_audio="off",
                              across=across, fill=True)
        for line in plan.left:
            log("  not added: " + line)
        wanted = [(carried.kind, carried.audio, carried.filling)
                  for carried in plan.audio if carried.over is None]
        differs = multicut.other_at_joins(pair.found, pair.longest, pair.film)
        if differs is None:
            log("  the sound of the two is too different to compare at the joins; the "
                "%s plays with the longest cut's" % pair.other.name)
        elif differs and theirs.audio:
            own = next((track for track in theirs.audio if track.stream == pair.audio[1]),
                       theirs.audio[0])
            log("  %s of the %s heard otherwise than in the longest cut, so its own "
                "soundtrack is added: %s" % (
                    _count(len(differs), "join"), pair.other.name,
                    ", ".join(_clock(at) for at in differs[:5])
                    + (", ..." if len(differs) > 5 else "")))
            wanted.append(("own", own._replace(name=padding.padded_name(
                own.name, pair.other.edition or "Shorter Cut")), fill))
        for kind, track, filling in wanted:
            key = (kind, track.language, "" if kind == "soundtrack"
                   else track.name.casefold())
            if key in taken:
                continue
            taken.add(key)
            log("  adding %s" % (track.name or track.language))
            dest = os.path.join(scratch, "track%d.mka" % len(done))
            whole = audiostitch.piece(pair.other.path, track.stream)
            with diskturn.turn(pair.other.path):
                starts = padding.build(
                    across, whole, whole, 0.0,
                    audiostitch.piece(longest.path, filling.stream) if filling else None,
                    filling.language if filling else "", dest)
            done.append(_Track(dest, track.name, track.language, starts,
                               kind == "commentary"))
    return done


def _plays(pairs: Sequence[_Pair]) -> list[multicut.Play]:
    """The editions of the file: the longest cut whole, and the others."""
    times = pairs[0].longest.times
    names = multicut.edition_names([pairs[0].backbone.edition,
                                    *(pair.other.edition for pair in pairs)])
    marks = _marks(pairs)
    begins = mediaprobe.document(pairs[0].backbone.path, "-show_entries",
                                 "format=start_time").get("format") or {}
    # The times read with ffmpeg count from the start of the file's first track.
    late = max(0.0, float(begins.get("start_time") or 0))

    def play(name: str, frames: tuple[tuple[int, int], ...]) -> multicut.Play:
        ranges = [(multicut.edge(times, first) + (late if first else 0.0),
                   multicut.edge(times, end) + late) for first, end in frames]
        return multicut.Play(name, frames, multicut.atoms(ranges, marks))

    return [play(names[0], ((0, len(times)),))] + [
        play(name, multicut.played(pair.found))
        for name, pair in zip(names[1:], pairs, strict=True)]


def _muxed(backbone: str, tracks: Sequence[_Track], plays: Sequence[multicut.Play],
           files: Sequence[str], scratch: str) -> str:
    made = os.path.join(scratch, "film.mkv")
    written = {"chapters.xml": multicut.chapters_xml(plays),
               "tags.xml": multicut.tags_xml(plays, files, plexnames.film_key(
                   os.path.splitext(os.path.basename(files[0]))[0]))}
    for name, text in written.items():
        with open(os.path.join(scratch, name), "w", encoding="utf-8") as out:
            out.write(text)
    argv = ["mkvmerge", "-q", "-o", made,
            "--chapters", os.path.join(scratch, "chapters.xml"),
            "--global-tags", os.path.join(scratch, "tags.xml"),
            "--no-chapters", backbone]
    for track in tracks:
        argv += ["--sync", "0:%d" % round(track.starts * 1000),
                 "--language", "0:" + (track.language or "und"),
                 "--track-name", "0:" + track.name, "--default-track-flag", "0:0"]
        argv += ["--commentary-flag", "0:1"] if track.commentary else []
        argv += ["--no-chapters", "--no-global-tags", track.path]
    with diskturn.turn(backbone):
        done = toolcapture.watched(argv, skipped="no multi-cut file was written",
                                   stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
    if not toolcapture.warnings_at_most(done.returncode):
        raise _NotWritten("mkvmerge could not write it")
    return made


def _count_tracks(path: str) -> int:
    return len(mediaprobe.document(path, "-show_entries", "stream=index").get("streams")
               or [])


def _wrong(made: str, pairs: Sequence[_Pair], plays: Sequence[multicut.Play],
           added: int) -> list[str]:
    """What is wrong with the finished file, compared with each cut's own."""
    had = _count_tracks(pairs[0].backbone.path)
    if _count_tracks(made) != had + added:
        return ["it has %d tracks, not %d" % (_count_tracks(made), had + added)]
    # Read once for each shape and sound its cuts were compared by.
    by: dict[tuple[float, int], list[int]] = {}
    for at, pair in enumerate(pairs):
        by.setdefault((pair.aspect, pair.audio[0]), []).append(at)
    said: list[str] = []
    for (aspect, audio), which in by.items():
        film = cutmap.read(made, audio, aspect=aspect)
        said += multicut.wrong(made, film, plays, pairs[which[0]].longest, [
            (pairs[at].found, pairs[at].film) for at in which],
            [0, *(at + 1 for at in which)])
    return said


def _write(files: list[str], pairs: Sequence[_Pair], log: Callable[[str], None]) -> str:
    """The multi-cut file of a film made, checked and put beside its cuts; what to say
    of it. The scratch folder is all that is ever removed."""
    joined = _joinable(pairs)
    if not joined:
        return ""
    backbone = joined[0].backbone.path
    if editionchapters.holds_several(backbone):
        return "not written: the longest cut's file already holds several cuts"
    target = target_of(files)
    folder = os.path.dirname(target)
    size = os.path.getsize(backbone)
    scratch, on_disk, status = ramscratch.ram_scratch_dir_for(
        str(round(size * 1.1)), "multiCut", folder)
    if status:
        return "not written: no scratch folder could be made"
    ramscratch.add_exit_cleanup([scratch])
    try:
        if ramscratch.free_bytes(folder) < size * 1.1:
            raise _NotWritten("there is not enough room for another %.1f GB"
                              % (size / 1e9))
        plays = _plays(joined)
        tracks = _tracks(joined, scratch, log)
        safety.exit_if_aborted()
        log("  writing one file with %s" % " and ".join(play.name for play in plays))
        made = _muxed(backbone, tracks, plays, files, scratch)
        safety.exit_if_aborted()
        log("  checking every frame of it against the cuts")
        wrong = _wrong(made, joined, plays, len(tracks))
        if wrong:
            raise _NotWritten("the finished file is not right: " + "; ".join(wrong))
        safety.exit_if_aborted()
        # Asked again: nothing that appeared meanwhile is overwritten.
        standing = _standing(files)
        if standing:
            return standing
        failure = safety.replace_file(made, target)
        if failure:
            raise _NotWritten("it could not be put in place: " + failure)
        filmrecord.forget(target)
    except (_NotWritten, audiostitch.NotJoined, cutmap.NoMapError, OSError) as why:
        return "not written: %s" % why
    finally:
        ramscratch.release_exit_cleanup([scratch])
    return ("written: %s. It plays as separate cuts in mpv; Plex shows one long film. "
            "The files it was made from are unchanged." % os.path.basename(target))


def report(root: str, name: str, script_dir: str, log: Callable[[str], None], *,
           library: bool = True, write: bool = False) -> int:
    """The films under ``root`` that there are several cuts of, mapped and written to
    this folder's list and the screen, and with ``write`` as one file each; how many
    there are."""
    named = _library(log) if library else lambda _movie: []
    several = groups(plexphase.films(root), named)
    written: list[str] = []
    ripped = DoneRecord(commands.logs_file(script_dir, DONE_RECORD)).clips()
    with phaselog.Phase(PHASE, several, log):
        for files in several:
            safety.exit_if_aborted()
            film = plexnames.film_key(os.path.splitext(os.path.basename(files[0]))[0])
            log("%s: %s" % (film, _count(len(files), "file")))
            standing = _standing(files) if write else ""
            said, pairs = ([], []) if standing else _mapped(files, ripped)
            for line in said:
                log("  " + line)
            end = standing or (_write(files, pairs, log) if write else "")
            if end:
                log("  " + end)
                said.append(end)
            written += [film, *("  " + line for line in said), ""]
    if written:
        path = commands.logs_file(script_dir, LIST % name)
        with open(path, "w", encoding="utf-8", errors="surrogateescape") as handle:
            handle.write("\n".join(written))
        log('How the cuts differ is written to "%s"' % path)
    return len(several)
