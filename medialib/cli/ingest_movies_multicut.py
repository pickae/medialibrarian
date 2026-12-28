"""How the cuts of one film differ, and whether they could be one file: the films
kept in several cuts, in one folder or as one here and one in the library, mapped
against each other (:mod:`medialib.lib.cutmap`) and reported.

A report and nothing else: the files are only read. It runs on ``-O multicut``, or in
a full ingest where the ``multiCut`` setting says ``report``.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Sequence
from typing import NamedTuple

from medialib import commands
from medialib.cli import ingest_movies_plex as plexphase
from medialib.cli.ingest_discs import Clips, DoneRecord
from medialib.cli.ingest_movies_discs import DONE_RECORD
from medialib.lib import (
    clioptions,
    cutmap,
    mediaprobe,
    mediaserver,
    phaselog,
    plexcompare,
    plexnames,
    safety,
    settings,
)

__all__ = ["LIST", "PHASE", "Cut", "groups", "how_joined", "lines", "report", "wanted"]

CHOICES = ("off", "report")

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
            'The multiCut setting says "%s". It is off or report.' % value)
    return value == "report"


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
    names. The converted copies ``-r`` writes and the parts of a split film are no
    cuts."""
    found: dict[tuple[str, str], list[str]] = {}
    for movie in movies:
        edition, part = _edition(movie)
        if part or plexnames.CONVERTED_EDITION.casefold() in edition.casefold().split():
            continue
        stem = os.path.splitext(os.path.basename(movie))[0]
        found.setdefault((os.path.dirname(movie), plexnames.film_key(stem)), []).append(movie)
    several = []
    for files in found.values():
        every = list(files)
        for copy in (copy for movie in files for copy in in_library(movie)):
            if all(os.path.realpath(copy) != os.path.realpath(kept) for kept in every):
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


def how_joined(found: cutmap.CutMap, backbone: Cut, other: Cut) -> list[str]:
    """Whether one file could play both cuts, and what would have to be done to the
    scenes only the shorter one has."""
    if not found.only_backbone and not found.only_other:
        return ["the same cut twice: nothing to join"]
    if backbone.interlaced:
        return ["could not be one file: the longer cut is interlaced"]
    if backbone.codec == "vc1":
        return ["could not be one file: the longer cut is VC-1, which nothing encodes"]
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


def _mapped(files: list[str], discs: Sequence[list[Clips]] = ()) -> list[str]:
    """The report of one film: every other cut against the longest."""
    profiles = {path: plexcompare.read_profile(path, _edition(path)[0]) for path in files}
    ranked = sorted((path for path in files if profiles[path] is not None),
                    key=lambda path: -(profiles[path].seconds))  # type: ignore[union-attr]
    said = ["could not be read: " + path for path in files if profiles[path] is None]
    if len(ranked) < 2:
        return said
    longest, *others = ranked
    films: dict[float, cutmap.Film] = {}
    for path in others:
        if safety.abort_requested():
            return said
        pair = plexcompare.audio_pair(profiles[longest], profiles[path])  # type: ignore[arg-type]
        audio = (pair[0].stream, pair[1].stream) if pair else (0, 0)
        names = [Cut(longest, _edition(longest)[0]), Cut(path, _edition(path)[0])]
        try:
            cutmap.check_rates(longest, path, audio)
            shown, others_shown = cutmap.shapes(longest, path)
            if shown not in films:
                films = {shown: cutmap.read(longest, audio[0], aspect=shown)}
            found = cutmap.mapped(films[shown],
                                  cutmap.read(path, audio[1], aspect=others_shown))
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
    return said


def report(root: str, name: str, script_dir: str, log: Callable[[str], None], *,
           library: bool = True) -> int:
    """The films under ``root`` that there are several cuts of, mapped and written to
    this folder's list and the screen; how many there are."""
    named = _library(log) if library else lambda _movie: []
    several = groups(plexphase.films(root), named)
    written: list[str] = []
    ripped = DoneRecord(commands.logs_file(script_dir, DONE_RECORD)).clips()
    with phaselog.Phase(PHASE, several, log):
        for files in several:
            safety.exit_if_aborted()
            film = plexnames.film_key(os.path.splitext(os.path.basename(files[0]))[0])
            log("%s: %s" % (film, _count(len(files), "file")))
            said = _mapped(files, ripped)
            for line in said:
                log("  " + line)
            written += [film, *("  " + line for line in said), ""]
    if written:
        path = commands.logs_file(script_dir, LIST % name)
        with open(path, "w", encoding="utf-8", errors="surrogateescape") as handle:
            handle.write("\n".join(written))
        log('How the cuts differ is written to "%s"' % path)
    return len(several)
