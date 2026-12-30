"""How the cuts of one film differ, and whether they could be one file: the films
kept in several cuts, in one folder or as one here and one in the library, mapped
against each other (:mod:`medialib.lib.cutmap`) and reported, and written as one file
that plays each of them (:mod:`medialib.lib.multicut`).

It runs on ``-O multicut``, which writes only with ``-w``, or in a full ingest where
the ``multiCut`` setting says ``report``, ``insert`` or ``all``.

The films' own files are opened for reading and nothing else, whatever happens: not
deleted, renamed, or marked as replaced. The new file is made in a scratch folder,
checked frame by frame, and only then given its name.
"""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Callable, Iterable, Sequence
from typing import NamedTuple

from medialib import commands
from medialib.cli import ingest_movies as rules
from medialib.cli import ingest_movies_plex as plexphase
from medialib.cli.ingest_discs import Clips, DoneRecord
from medialib.cli.ingest_movies_discs import DONE_RECORD
from medialib.lib import (
    acrosscuts,
    aieditions,
    audiostitch,
    chapterdb,
    clioptions,
    cutmap,
    cutresearch,
    diskturn,
    durationcheck,
    dvdcompare,
    editionchapters,
    filmrecord,
    mediaprobe,
    mediaserver,
    multicut,
    ownscenes,
    padding,
    phaselog,
    plexcarry,
    plexcompare,
    plexnames,
    ramscratch,
    runcontext,
    safety,
    settings,
    subtitletracks,
    tmdbidentify,
    toolcapture,
    tooldeps,
)

__all__ = ["LIST", "PHASE", "Cut", "adds_scenes", "groups", "how_joined", "lines",
           "report", "wanted", "writes"]

CHOICES = ("off", "report", "insert", "all")

# The setting that switches looking the cuts up off.
RESEARCH_VARIABLE = "multiCutLlm"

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
            'The multiCut setting says "%s". It is off, report, insert or all.' % value)
    return value != "off"


def writes() -> bool:
    """Whether a full ingest writes the multi-cut files too."""
    return wanted() and settings.value("multiCut").casefold() in ("insert", "all")


def adds_scenes() -> bool:
    """Whether a full ingest writes them for cuts with scenes of their own too."""
    return wanted() and settings.value("multiCut").casefold() == "all"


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


def _cut_name(path: str) -> str:
    """The cut's name in a file's own, without the word of a converted copy."""
    return " ".join(word for word in _edition(path)[0].split()
                    if word != plexnames.CONVERTED_EDITION)


def _converted(path: str) -> str:
    """The finished converted copy of a film, "" where there is none."""
    folder, name = os.path.split(path)
    copy = os.path.join(folder, plexnames.converted_stem(os.path.splitext(name)[0]) + ".mkv")
    if not os.path.isfile(copy):
        return ""
    length, own = (mediaprobe.seconds(one) for one in (copy, path))
    return copy if own > 0 and durationcheck.length_matches(own, length) else ""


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
        return "is interlaced, and has no converted copy (-r) to take its place"
    if backbone.codec == "vc1":
        return ("is VC-1, which nothing encodes, and has no converted copy (-r) to take "
                "its place")
    return ""


def _cannot_be_added(backbone: Cut, other: Cut) -> str:
    """Why the shorter cut's own scenes cannot be put behind the longer cut, "" where
    they can."""
    if backbone.dolby_vision:
        return "the longer cut is Dolby Vision, and the shorter one has scenes of its own"
    if other.interlaced:
        return "the shorter cut is interlaced, and has scenes of its own"
    if backbone.codec != other.codec and backbone.codec not in ownscenes.CODECS:
        return "the shorter cut has scenes of its own, which nothing encodes as %s" % (
            backbone.codec or "the longer one")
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
    elif why := _cannot_be_added(backbone, other):
        said = ["could not be one file: " + why]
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
    profiles = {path: plexcompare.read_profile(path, _cut_name(path)) for path in files}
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
        names = [Cut(longest, _cut_name(longest)), Cut(path, _cut_name(path))]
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


def _stands_in(path: str, log: Callable[[str], None]) -> str:
    """The file a cut is read from: its converted copy where its own picture is of a
    kind that cannot be joined, itself otherwise."""
    copy = _converted(path) if _barred(read_cut(path)) else ""
    if not copy:
        return path
    log("  %s cannot be joined as it is: its converted copy takes its place"
        % os.path.basename(path))
    return copy


# --- what is published about them ---------------------------------------------------------


def _disc_kind(cut: Cut) -> str:
    return ("uhd" if cut.width > 1920 or cut.height > 1080
            else "bluray" if cut.width > 1024 or cut.height > 576 else "dvd")


def _looked_up(pairs: Sequence[_Pair], site: dvdcompare.Site | None,
               log: Callable[[str], None]) -> tuple[list[_Pair], list[str], bool]:
    """The pairs with their unnamed cuts named, what was found out about them, and
    whether it contradicts what was measured. A name a file already has stays."""
    cuts = {cut.path: (cut, film) for pair in pairs
            for cut, film in ((pair.backbone, pair.longest), (pair.other, pair.film))}
    longest = pairs[0].backbone.path
    folder = os.path.dirname(longest)
    _base, tag = plexnames.untagged_base(os.path.basename(folder))
    title, year = rules._film_title_year(folder)
    if not title:
        return list(pairs), [], False
    lengths = {path: float(film.times[-1] - film.times[0])
               for path, (_cut, film) in cuts.items()}
    names, said = {}, []
    listed = (site.cuts(title, year, _disc_kind(cuts[longest][0])) or []
              if site and year else [])
    for path, (cut, _film) in cuts.items():
        if name := aieditions.sanitize_edition(
                cutresearch.name_by_length(lengths[path], listed)):
            said.append("dvdcompare lists a cut of this length as %s: %s" % (
                name, os.path.basename(path)))
            names[path] = cut.edition or name

    contradicted = False
    info = tmdbidentify.film_info(title, year, tag)
    found = {proposal.file: proposal for proposal in aieditions.research_cuts(
        title, year, [aieditions.CutInfo(os.path.basename(path), lengths[path],
                                         names.get(path, cut.edition), "")
                      for path, (cut, _film) in cuts.items()],
        tmdb=info.tmdb, imdb=info.imdb, log=log)}
    for path, (cut, _film) in cuts.items():
        proposal = found.get(os.path.basename(path))
        if proposal is None:
            continue
        said.append(aieditions.format_cut_proposal(proposal))
        if proposal.edition:
            names.setdefault(path, cut.edition or proposal.edition)
    for pair in pairs:
        proposal = found.get(os.path.basename(pair.other.path))
        if proposal is None or pair.backbone.path != longest:
            continue
        spans = (*pair.found.only_backbone, *pair.found.only_other)
        line, against = cutresearch.agreement(
            (len(spans), sum(span.seconds for span in spans)),
            (proposal.scenes, proposal.seconds))
        contradicted |= against
        said += ["%s (%s)" % (line, proposal.source)] if line else []

    # Two cuts under one name could not be told apart in a player's list.
    called = [names.get(path, cut.edition).casefold() for path, (cut, _film) in cuts.items()]
    if len(set(called)) < len(called):
        names = {}
    return [pair._replace(
        backbone=pair.backbone._replace(edition=names.get(pair.backbone.path,
                                                          pair.backbone.edition)),
        other=pair.other._replace(edition=names.get(pair.other.path, pair.other.edition)))
        for pair in pairs], said, contradicted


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


def _joinable(pairs: Sequence[_Pair], scenes: bool) -> list[_Pair]:
    """The cuts that go into one file with the longest: it with scenes left out, and
    with ``scenes`` also those that have scenes of their own."""
    return [pair for pair in pairs
            if (pair.found.only_backbone or pair.found.only_other)
            and (pair.found.insert or (scenes and not _cannot_be_added(
                pair.backbone, pair.other)))
            and not _barred(pair.backbone)
            and pair.backbone.path == pairs[0].backbone.path]


def _marks(pairs: Sequence[_Pair], added: _Added | None = None
           ) -> list[tuple[float, str]]:
    """The film's chapters in the time of the file: the longest cut's own, or another
    cut's where only that has names, or any at all; and those that begin in the
    ``added`` scenes."""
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
    for one in added.scenes if added else ():
        theirs = chapterdb.existing_chapters(one.pair.other.path)
        for start, name in zip(theirs.starts, theirs.names, strict=False) if theirs else ():
            if one.start <= start < one.stop:
                marks.append((one.at + start - one.start, name))
    return marks


# --- scenes only a shorter cut has ------------------------------------------------------


class _Scene(NamedTuple):
    """A scene of one of the shorter cuts, from ``start`` to ``stop`` in its file, and
    where it is in the finished one: ``at``, in seconds, and its ``frames``."""

    pair: _Pair
    start: float
    stop: float
    at: float
    frames: tuple[int, int]


class _Added(NamedTuple):
    """The ``scenes`` behind the film in its new ``picture``, when the film itself
    ``ends``, and what the file has in place of tracks of the longest cut that do not
    go on through the scenes: a file for each by the track's id."""

    picture: ownscenes.Picture
    scenes: tuple[_Scene, ...]
    ends: float
    instead: dict[int, str]


def _with_scenes(pairs: Sequence[_Pair], scratch: str, log: Callable[[str], None]
                 ) -> _Added | None:
    """The scenes only the shorter cuts have, added to the picture; None where there
    are none."""
    own = [(pair, span) for pair in pairs for span in pair.found.only_other]
    if not own:
        return None
    wanted = [ownscenes.Wanted(pair.other.path, span.first, span.end, pair.film.times)
              for pair, span in own]
    returns = [next((shared.backbone.first for shared in pair.found.shared
                     if shared.other.first == span.end), None) for pair, span in own]
    longest = pairs[0].backbone.path
    with diskturn.turn(longest):
        try:
            picture = ownscenes.add(longest, wanted, returns, scratch)
        except ownscenes.NotAdded as why:
            raise _NotWritten("the shorter cut's own scenes could not be added: %s"
                              % why) from why
    late = {pair.other.path: multicut.begins(pair.other.path) for pair in pairs}
    scenes = tuple(_Scene(
        pair, span.start + late[pair.other.path], span.stop + late[pair.other.path],
        float(picture.times[place[0]]), place)
        for (pair, span), place in zip(own, picture.places, strict=True))
    for scene, made in zip(scenes, picture.scenes, strict=True):
        log("  adding %s - %s of the %s, %s" % (
            _clock(scene.start), _clock(scene.stop), scene.pair.other.edition or "shorter cut",
            "encoded anew: " + made.why if made.why else "copied as it is"))
    count = len(pairs[0].longest.times)
    ends = multicut.ranges(picture.times, ((0, count),))[0][1]
    return _Added(picture, scenes, ends, {})


def _heard_in(track: plexcompare.Audio, theirs: plexcompare.Profile,
              ordinary: bool) -> plexcompare.Audio | None:
    """What is heard in a scene of another cut where ``track`` of the longest one plays:
    its soundtrack in that language, else the first. ``ordinary`` is whether the track
    is a soundtrack, and no commentary, whose own words the other cut has not."""
    same = [one for one in theirs.audio
            if ordinary and one.language == track.language and not one.padded]
    same.sort(key=lambda one: (one.codec != track.codec, one.channels != track.channels))
    return (same or list(theirs.audio) or [None])[0]


def _sound_goes_on(pairs: Sequence[_Pair], added: _Added, scratch: str,
                   log: Callable[[str], None]) -> None:
    """The longest cut's soundtracks continued through the added scenes, into
    ``added.instead``. The packets of the film are never encoded for it: a track that
    would need that ends with the film, and without the default one there is no file."""
    longest = pairs[0].backbone
    mine = plexcompare.read_profile(longest.path, longest.edition)
    others = {pair.other.path: plexcompare.read_profile(pair.other.path, pair.other.edition)
              for pair in pairs}
    if mine is None or any(one is None for one in others.values()):
        raise _NotWritten("the soundtracks could not be read")
    default = plexcarry.filling(mine)
    if default is None:
        return
    whole = {track.stream: audiostitch.piece(longest.path, track.stream)
             for track in (*mine.audio, *mine.commentaries, *mine.others)}
    for track in sorted((*mine.audio, *mine.commentaries, *mine.others),
                        key=lambda one: one.stream != default.stream):
        scenes = []
        for one in added.scenes:
            theirs = others[one.pair.other.path]
            assert theirs is not None
            heard = _heard_in(track, theirs, track in mine.audio)
            if heard is not None:
                scenes.append(padding.Added(
                    audiostitch.piece(one.pair.other.path, heard.stream),
                    one.start, one.stop, one.at))
        try:
            if len(scenes) < len(added.scenes):
                raise audiostitch.NotJoined("the shorter cut has no sound")
            made = audiostitch.plan(padding.continued(
                whole[track.stream], whole[default.stream], added.ends, scenes))
            first = made.steps[0]
            if first.way != audiostitch.COPY and made.codec != "flac":
                raise audiostitch.NotJoined("the film's part would have to be encoded")
            dest = os.path.join(scratch, "goes-on%d.mka" % track.stream)
            with diskturn.turn(longest.path):
                audiostitch.build(made, dest + ".part.mka", scratch)
            wrong = audiostitch.verify(made, dest + ".part.mka")
            if wrong:
                raise audiostitch.NotJoined("; ".join(wrong))
            _on_the_clock(dest + ".part.mka", first.piece.start, dest)
        except audiostitch.NotJoined as why:
            if track.stream == default.stream:
                raise _NotWritten("the sound does not go on in the shorter cut's own "
                                  "scenes: %s" % why) from why
            log("  %s ends with the longest cut: %s" % (track.name or track.language, why))
            continue
        added.instead[track.track] = dest


def _on_the_clock(path: str, starts: float, dest: str) -> None:
    """``path`` moved to ``dest``, with its first sound at ``starts`` seconds."""
    done = toolcapture.watched(
        ["mkvmerge", "-q", "-o", dest, "--sync", "0:%d" % round(starts * 1000), path],
        skipped="no multi-cut file was written", stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL)
    if not toolcapture.warnings_at_most(done.returncode):
        raise audiostitch.NotJoined("it could not be put in its place")
    os.remove(path)


def _text_tracks(path: str) -> list[dict]:
    return [track for track in _identified(path) if track["type"] == "subtitles"
            and subtitletracks.subtitle_form(track["properties"]["codec_id"]) == "text"]


def _identified(path: str) -> list[dict]:
    said = toolcapture.stdout_of(["mkvmerge", "-J", path])
    try:
        return json.loads(said).get("tracks") or []
    except ValueError:
        return []


def _subtitle_goes_on(pairs: Sequence[_Pair], added: _Added, scratch: str,
                      log: Callable[[str], None]) -> None:
    """The longest cut's text subtitles with the lines of the added scenes, into
    ``added.instead``."""
    def kind(track: dict) -> tuple:
        about = track["properties"]
        return (about["codec_id"], about.get("language"), subtitletracks.subtitle_role(
            about.get("track_name") or "", forced=bool(about.get("forced_track")),
            hearing_impaired=bool(about.get("flag_hearing_impaired")),
            commentary=bool(about.get("flag_commentary"))))

    longest = pairs[0].backbone.path
    lines: dict[int, str] = {}
    mine = _text_tracks(longest)
    for number, pair in enumerate(pairs):
        passages = [acrosscuts.Passage(one.start, one.stop, one.at)
                    for one in added.scenes if one.pair is pair]
        theirs = {kind(track): track["id"] for track in reversed(_text_tracks(pair.other.path))}
        wanted = {track["id"]: theirs[kind(track)] for track in mine if kind(track) in theirs}
        if not passages or not wanted:
            continue
        texts = _extracted(pair.other.path, sorted(set(wanted.values())),
                           os.path.join(scratch, "lines%d-" % number))
        for track in mine:
            text = texts.get(wanted.get(track["id"], -1))
            if text:
                moved = acrosscuts.moved_transcript(text, passages, _form(track))
                lines[track["id"]] = lines.get(track["id"], "") + "".join(
                    line for line in moved.splitlines(keepends=True)
                    if _form(track) != "ass" or line.lstrip().startswith("Dialogue"))
    own = _extracted(longest, [at for at, said in lines.items() if said.strip()],
                     os.path.join(scratch, "film-"))
    for at, text in own.items():
        dest = os.path.join(scratch, "goes-on%d.%s" % (
            at, "ass" if "[Script Info]" in text else "srt"))
        with open(dest, "w", encoding="utf-8") as out:
            out.write(text.rstrip("\n") + ("\n" if dest.endswith("ass") else "\n\n")
                      + lines[at])
        added.instead[at] = dest
    left = [track for track in _identified(longest) if track["type"] == "subtitles"
            and track["id"] not in added.instead]
    if left:
        log("  %s no lines in the added scenes" % _count(
            len(left), "subtitle track has", "subtitle tracks have"))


def _form(track: dict) -> str:
    return "srt" if track["properties"]["codec_id"] == "S_TEXT/UTF8" else "ass"


def _extracted(path: str, tracks: Sequence[int], stem: str) -> dict[int, str]:
    """The text of subtitle ``tracks`` of a file, by their ids."""
    if not tracks:
        return {}
    with diskturn.turn(path):
        toolcapture.watched(
            ["mkvextract", "-q", path, "tracks",
             *("%d:%s%d.txt" % (at, stem, at) for at in tracks)],
            skipped="the added scenes get no lines", stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL)
    texts = {}
    for at in tracks:
        if os.path.isfile("%s%d.txt" % (stem, at)):
            with open("%s%d.txt" % (stem, at), encoding="utf-8", errors="replace") as said:
                texts[at] = said.read()
    return texts


def _in_the_file(across: acrosscuts.Across, pair: _Pair, added: _Added,
                 whole: audiostitch.Piece) -> acrosscuts.Across:
    """How the ``whole`` sound of a shorter cut goes into the file with the ``added``
    scenes, by the clocks of the two files."""
    theirs = multicut.begins(pair.other.path)
    mine = multicut.begins(pair.backbone.path)
    passages = [acrosscuts.Passage(one.start + theirs, one.stop + theirs, one.at + mine)
                for one in across.passages]
    passages += [acrosscuts.Passage(one.start, one.stop, one.at)
                 for one in added.scenes if one.pair is pair]
    kept = []
    for one in passages:
        start, stop = max(one.start, whole.start), min(one.stop, whole.end)
        if stop > start:
            kept.append(acrosscuts.Passage(start, stop, one.at + start - one.start))
    ends = max(one.at + one.stop - one.start for one in added.scenes)
    return acrosscuts.Across(tuple(kept), (cutmap.Span(0, 0, added.ends, ends),))


# --- the soundtracks to add ---------------------------------------------------------------


def _tracks(pairs: Sequence[_Pair], scratch: str, log: Callable[[str], None],
            added: _Added | None = None) -> list[_Track]:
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
            called = pair.other.edition or "Shorter Cut"
            log("  %s: at %s the sound is not the longest cut's, so its own soundtrack "
                "is added: %s" % (
                    called, _count(len(differs), "join"),
                    ", ".join(_clock(at) for at in differs[:5])
                    + (", ..." if len(differs) > 5 else "")))
            if all(track.stream != own.stream for _kind, track, _filling in wanted):
                wanted.append(("own", own._replace(
                    name=padding.padded_name(own.name, called)), fill))
        for kind, track, filling in wanted:
            key = (kind, track.language, "" if kind == "soundtrack"
                   else track.name.casefold())
            if key in taken:
                continue
            taken.add(key)
            log("  adding %s" % (track.name or track.language))
            dest = os.path.join(scratch, "track%d.mka" % len(done))
            whole = audiostitch.piece(pair.other.path, track.stream)
            filled = audiostitch.piece(longest.path, filling.stream) if filling else None
            goes = across
            if added and fill:
                # Every track goes through every scene of the file.
                goes = _in_the_file(across, pair, added, whole)
                filling, filled = fill, audiostitch.piece(added.instead[fill.track])
            with diskturn.turn(pair.other.path):
                starts = padding.build(goes, whole, whole, 0.0, filled,
                                       filling.language if filling else "", dest)
            done.append(_Track(dest, track.name, track.language, starts,
                               kind == "commentary"))
    return done


def _plays(pairs: Sequence[_Pair], added: _Added | None = None) -> list[multicut.Play]:
    """The editions of the file: the longest cut whole, and the others."""
    count = len(pairs[0].longest.times)
    times = added.picture.times if added else \
        pairs[0].longest.times + multicut.begins(pairs[0].backbone.path)
    names = multicut.edition_names([pairs[0].backbone.edition,
                                    *(pair.other.edition for pair in pairs)])
    marks = _marks(pairs, added)
    film_ends = multicut.ranges(times, ((0, count),))[0][1]

    def play(name: str, frames: tuple[tuple[int, int], ...]) -> multicut.Play:
        return multicut.Play(name, frames, multicut.atoms(
            multicut.ranges(times, frames), marks, film_ends))

    return [play(names[0], ((0, count),))] + [
        play(name, multicut.played(pair.found, [
            one.frames for one in added.scenes if one.pair is pair] if added else ()))
        for name, pair in zip(names[1:], pairs, strict=True)]


_FLAGS = (("default_track", "--default-track-flag"), ("forced_track", "--forced-display-flag"),
          ("enabled_track", "--track-enabled-flag"),
          ("flag_commentary", "--commentary-flag"),
          ("flag_hearing_impaired", "--hearing-impaired-flag"),
          ("flag_visual_impaired", "--visual-impaired-flag"),
          ("flag_original", "--original-flag"))


def _as_it_was(track: dict) -> list[str]:
    """The options that give the only track of a file what ``track`` has beside its
    packets: name, language and flags."""
    about = track["properties"]
    said = ["--language", "0:" + str(about.get("language_ietf") or about.get("language")
                                     or "und")]
    if about.get("track_name"):
        said += ["--track-name", "0:" + about["track_name"]]
    for name, option in _FLAGS:
        if name in about:
            said += [option, "0:%d" % bool(about[name])]
    return said


def _film_with(backbone: str, added: _Added) -> list[str]:
    """What mkvmerge takes for the longest cut with the ``added`` scenes: the new
    picture, the tracks that go on, and the rest from the cut's own file, in its order."""
    had = _identified(backbone)
    video = next(track for track in had if track["type"] == "video")
    others = [track for track in had if track["type"] != "video"]
    argv = [*_as_it_was(video), "--no-chapters", "--no-global-tags", added.picture.path,
            "--no-video"]
    for kind, option in (("audio", "audio"), ("subtitles", "subtitle")):
        kept = [str(track["id"]) for track in others
                if track["type"] == kind and track["id"] not in added.instead]
        argv += ["--%s-tracks" % option, ",".join(kept)] if kept else [
            "--no-audio" if kind == "audio" else "--no-subtitles"]
    argv += ["--no-chapters", backbone]
    order, number = ["0:0"], 2
    for track in others:
        if track["id"] in added.instead:
            argv += [*_as_it_was(track), "--no-chapters", "--no-global-tags",
                     added.instead[track["id"]]]
            order.append("%d:0" % number)
            number += 1
        else:
            order.append("1:%d" % track["id"])
    return ["--track-order", ",".join(order), *argv]


def _muxed(backbone: str, tracks: Sequence[_Track], plays: Sequence[multicut.Play],
           files: Sequence[str], scratch: str, added: _Added | None = None) -> str:
    made = os.path.join(scratch, "film.mkv")
    written = {"chapters.xml": multicut.chapters_xml(plays),
               "tags.xml": multicut.tags_xml(plays, files, plexnames.film_key(
                   os.path.splitext(os.path.basename(files[0]))[0]),
                   [made.why for made in added.picture.scenes] if added else ())}
    for name, text in written.items():
        with open(os.path.join(scratch, name), "w", encoding="utf-8") as out:
            out.write(text)
    argv = ["mkvmerge", "-q", "-o", made,
            "--chapters", os.path.join(scratch, "chapters.xml"),
            "--global-tags", os.path.join(scratch, "tags.xml"),
            *(_film_with(backbone, added) if added else ("--no-chapters", backbone))]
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


def _encoded_spans(added: _Added | None,
                   pairs: Sequence[_Pair]) -> list[list[tuple[int, int]]]:
    """Where the scenes the picture had to encode anew sit in the finished file, by
    pair: those are held to their order, their length and their sound rather than to
    a frame-for-frame likeness no encode of another dynamic range survives."""
    if added is None:
        return [[] for _ in pairs]
    spans = [[] for _ in pairs]
    for number, made_scene in enumerate(added.picture.scenes):
        if not made_scene.why:
            continue
        place = tuple(added.picture.places[number])
        for at, pair in enumerate(pairs):
            if added.scenes[number].pair is pair:
                spans[at].append(place)
                break
    return spans


def _wrong(made: str, pairs: Sequence[_Pair], plays: Sequence[multicut.Play],
           added: int,
           encoded: Sequence[Sequence[tuple[int, int]]] = ()) -> list[str]:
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
            [0, *(at + 1 for at in which)],
            encoded=((), *(encoded[at] for at in which)))
    return said


def _write(files: list[str], pairs: Sequence[_Pair], log: Callable[[str], None],
           own_scenes: bool = True) -> str:
    """The multi-cut file of a film made, checked and put beside its cuts; what to say
    of it. The scratch folder is all that is ever removed. ``own_scenes`` is whether cuts
    with scenes of their own are joined too."""
    joined = _joinable(pairs, own_scenes)
    if not joined:
        return ""
    backbone = joined[0].backbone.path
    if editionchapters.holds_several(backbone):
        return "not written: the longest cut's file already holds several cuts"
    target = target_of(files)
    folder = os.path.dirname(target)
    size = os.path.getsize(backbone)
    # With scenes added, the new picture is there beside the finished file.
    branched = any(not pair.found.insert for pair in joined)
    scratch, _on_disk, status = ramscratch.ram_scratch_dir_for(
        str(round(size * (3.3 if branched else 1.1))), "multiCut", folder)
    if status:
        return "not written: no scratch folder could be made"
    ramscratch.add_exit_cleanup([scratch])
    try:
        if ramscratch.free_bytes(folder) < size * 1.1:
            raise _NotWritten("there is not enough room for another %.1f GB"
                              % (size / 1e9))
        added = _with_scenes(joined, scratch, log)
        plays = _plays(joined, added)
        if added:
            _sound_goes_on(joined, added, scratch, log)
            _subtitle_goes_on(joined, added, scratch, log)
        tracks = _tracks(joined, scratch, log, added)
        safety.exit_if_aborted()
        log("  writing one file with %s" % " and ".join(play.name for play in plays))
        made = _muxed(backbone, tracks, plays, files, scratch, added)
        safety.exit_if_aborted()
        log("  checking every frame of it against the cuts")
        again = sum(1 for scene in added.picture.scenes if scene.why) if added else 0
        if again:
            log("  holding %s that had to be encoded anew to order, length and sound, "
                "not to a frame-for-frame likeness"
                % ("the one scene" if again == 1 else "the %d scenes" % again))
        wrong = _wrong(made, joined, plays, len(tracks), _encoded_spans(added, joined))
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
           library: bool = True, write: bool = False, own_scenes: bool = True,
           asked_for: bool = True) -> int:
    """The films under ``root`` that there are several cuts of, mapped and written to
    this folder's list and the screen, and with ``write`` as one file each, those with
    ``own_scenes`` in a shorter cut only where that says so; how many there are. One
    whose published differences contradict the map is written only where the user
    ``asked_for`` the files themselves."""
    look_up = settings.switched_on(RESEARCH_VARIABLE) and bool(
        runcontext.get(runcontext.AI_VARIABLE))
    site = (dvdcompare.Site(dvdcompare.directory(script_dir), log)
            if look_up and tooldeps.tool_present("curl") else None)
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
            said, pairs = ([], []) if standing else _mapped(
                [_stands_in(path, log) for path in files], ripped)
            contradicted = False
            if look_up and pairs:
                pairs, found_out, contradicted = _looked_up(pairs, site, log)
                said += found_out
            for line in said:
                log("  " + line)
            if standing or not write:
                end = standing
            elif contradicted and not asked_for:
                end = ("not written: what is published about these cuts contradicts what "
                       "was measured. -wO multicut writes it all the same")
            else:
                end = _write(files, pairs, log, own_scenes)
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
