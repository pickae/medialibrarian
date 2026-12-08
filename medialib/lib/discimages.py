"""Disc images - a DVD's, a Blu-ray's or a 4K Blu-ray's ``.iso`` - read and
planned: which of the disc's titles is the film, which are other cuts of it,
which are its extras, and which are only the same material again.

A disc is read with ``makemkvcon -r info`` (:func:`parse_info` reads what it
prints). Which kind of image a file is - a video disc's, an audio CD's
(:data:`CD_IMAGE_EXTENSIONS`, laid out by its cue sheet, see
:mod:`medialib.lib.cdimages`) or an SACD's (:func:`is_sacd_image`, which
makemkvcon cannot read) - is told here too. Nothing here runs a tool: the
ripping and the moving into place are
:mod:`medialib.cli.ingest_movies_discs`'s.

A disc holds far more titles than it has things on it. A Blu-ray plays its
film through a playlist, and keeps several more of the same length - another
language's credits, a seamless-branching cut that is the same film, a
protection scheme's decoys - beside a "play all" of its extras and the pieces
of the film its scene menu jumps to. So :func:`plan` keeps:

- **the film**: the longest title of the group's discs, the sharpest picture
  winning a tie, so a 4K set's UHD disc gives the film and its Blu-ray copy
  is the same cut again;
- **another cut** of it: a title of feature length that runs a minute or more
  longer or shorter than the film - a director's cut on the same disc;
- **an extra**: every other title, unless it is the film again (the same
  clips, or the same length to within a minute), a piece of the film (a
  Blu-ray title made only of the film's own clips), or a "play all" (other
  extras of its disc, one after the other).

One case is not guessed at: titles the film's length made of the very same
clips in another order are a protection scheme's decoys, only one of which
plays the film right, and which one cannot be told from here. A group with
those is left alone (:attr:`Plan.refused`).
"""

from __future__ import annotations

import csv
import os
import re
from dataclasses import dataclass, field

from medialib.lib.enums import PART_WORDS

__all__ = [
    "DISC_IMAGE_EXTENSIONS",
    "CD_IMAGE_EXTENSIONS",
    "MIN_TITLE_SECONDS",
    "Title",
    "Disc",
    "Pick",
    "Plan",
    "is_disc_image",
    "is_cd_image",
    "is_sacd_image",
    "parse_info",
    "parse_clock",
    "plan",
    "plan_cuts",
    "plan_episodes",
    "is_generic_file_name",
    "episode_length",
    "disc_number",
    "disc_free_stem",
    "set_free_stem",
    "is_bonus_disc",
    "names_only_a_disc",
    "is_generic_name",
    "listed_durations",
    "match_listing",
    "file_safe",
]

DISC_IMAGE_EXTENSIONS = ("iso",)

# A raw CD image: every sector's 2352 bytes, audio or data, and a cue sheet
# beside it that says where each track starts.
CD_IMAGE_EXTENSIONS = ("bin", "img")

# An SACD's image carries its master table of contents at sector 510 of
# 2048 bytes, opening with this mark: an .iso no video disc tool reads.
_SACD_MARK = b"SACDMTOC"
_SACD_MARK_OFFSET = 510 * 2048

# Titles shorter than this are not read off a disc at all: logos, warnings,
# menu loops. A trailer runs longer.
MIN_TITLE_SECONDS = 60

# A title within this of the film's length is the film again - another
# language's credits, a logo more or less - and not another cut of it.
SAME_CUT_SECONDS = 60

# A title this long, and at least this share of the film's length, is a cut
# of the film rather than an extra.
VERSION_MIN_SECONDS = 45 * 60
VERSION_MIN_SHARE = 0.75

# How far apart a listed extra's length and a title's may be and still be
# the same extra: a listing's lengths are read off a player's clock.
LISTING_TOLERANCE_SECONDS = 2

# makemkvcon's attribute ids (apdefs.h), the ones read here.
_TYPE = 1
_NAME = 2
_LANG_CODE = 3
_CHAPTERS = 8
_DURATION = 9
_SIZE_BYTES = 11
_SOURCE = 16
_VIDEO_SIZE = 19
_SEGMENTS_MAP = 26
_OUTPUT_NAME = 27
_VOLUME_NAME = 32
_COMMENT = 49


def is_disc_image(name: str) -> bool:
    """Whether ``name`` is a disc image, by its extension."""
    _stem, dot, extension = name.rpartition(".")
    return bool(dot) and extension.lower() in DISC_IMAGE_EXTENSIONS


def is_cd_image(name: str) -> bool:
    """Whether ``name`` is a raw CD image, by its extension."""
    _stem, dot, extension = name.rpartition(".")
    return bool(dot) and extension.lower() in CD_IMAGE_EXTENSIONS


def is_sacd_image(path: str) -> bool:
    """Whether the disc image at ``path`` is an SACD's, by the mark its table
    of contents opens with. False for what cannot be read."""
    try:
        with open(path, "rb") as handle:
            handle.seek(_SACD_MARK_OFFSET)
            return handle.read(len(_SACD_MARK)) == _SACD_MARK
    except OSError:
        return False


@dataclass
class Title:
    """One title of a disc, as makemkvcon numbers and describes it."""

    index: int
    name: str = ""
    comment: str = ""
    seconds: int = 0
    chapters: int = 0
    size: int = 0
    source: str = ""
    segments: tuple[int, ...] = ()
    output_name: str = ""
    height: int = 0
    audio: list[str] = field(default_factory=list)
    subtitles: list[str] = field(default_factory=list)


@dataclass
class Disc:
    """A disc image and what makemkvcon read off it."""

    path: str = ""
    kind: str = ""
    name: str = ""
    volume: str = ""
    titles: list[Title] = field(default_factory=list)

    @property
    def label(self) -> str:
        return os.path.basename(self.path) if self.path else self.name


@dataclass(frozen=True)
class Pick:
    """One title the plan keeps: which disc it is on (an index into the
    group's discs), which title, and as what - ``main``, ``version`` or
    ``extra``."""

    disc: int
    title: int
    role: str


@dataclass
class Plan:
    """What a group of discs gives: the titles kept, in the order they are
    ripped (the film first), and each title left out with the reason.
    ``refused`` says why the whole group is left alone, where it is."""

    picks: list[Pick] = field(default_factory=list)
    dropped: list[tuple[int, int, str]] = field(default_factory=list)
    refused: str = ""

    @property
    def main(self) -> Pick | None:
        return next((pick for pick in self.picks if pick.role == "main"), None)


# --- reading makemkvcon --------------------------------------------------------

def parse_clock(text: str) -> int:
    """``h:mm:ss`` or ``m:ss`` as seconds; 0 for what is neither."""
    parts = text.strip().split(":")
    if not 2 <= len(parts) <= 3 or not all(part.isdigit() for part in parts):
        return 0
    seconds = 0
    for part in parts:
        seconds = seconds * 60 + int(part)
    return seconds


def _segments(text: str) -> tuple[int, ...]:
    """A segment map - ``"55"``, ``"10,12,14"``, ``"1-4,7"`` - as the clips
    in order."""
    found: list[int] = []
    for piece in text.replace(" ", "").split(","):
        if not piece:
            continue
        low, dash, high = piece.partition("-")
        if dash and low.isdigit() and high.isdigit() \
                and int(high) >= int(low) and int(high) - int(low) < 10000:
            found.extend(range(int(low), int(high) + 1))
        elif piece.isdigit():
            found.append(int(piece))
    return tuple(found)


def _fields(rest: str) -> list[str]:
    try:
        return next(csv.reader([rest]))
    except (StopIteration, csv.Error):
        return []


def parse_info(text: str, path: str = "") -> Disc:
    """What ``makemkvcon -r info`` printed, read into a :class:`Disc`."""
    disc = Disc(path=path)
    titles: dict[int, Title] = {}
    # A stream's type is said before its language, in makemkvcon's order.
    stream_types: dict[tuple[int, str], str] = {}
    disc_type = ""

    def title(index: int) -> Title:
        if index not in titles:
            titles[index] = Title(index)
        return titles[index]

    for line in (text or "").splitlines():
        kind, colon, rest = line.partition(":")
        if not colon:
            continue
        fields = _fields(rest)
        if kind == "CINFO" and len(fields) >= 3 and fields[0].isdigit():
            attribute, value = int(fields[0]), fields[2]
            if attribute == _TYPE:
                disc_type = value.lower()
            elif attribute == _NAME:
                disc.name = value.strip()
            elif attribute == _VOLUME_NAME:
                disc.volume = value.strip()
        elif kind == "TINFO" and len(fields) >= 4 \
                and fields[0].isdigit() and fields[1].isdigit():
            item, attribute, value = title(int(fields[0])), int(fields[1]), \
                fields[3]
            if attribute == _NAME:
                item.name = value.strip()
            elif attribute == _COMMENT:
                item.comment = value.strip()
            elif attribute == _CHAPTERS and value.isdigit():
                item.chapters = int(value)
            elif attribute == _DURATION:
                item.seconds = parse_clock(value)
            elif attribute == _SIZE_BYTES and value.isdigit():
                item.size = int(value)
            elif attribute == _SOURCE:
                item.source = value.strip()
            elif attribute == _SEGMENTS_MAP:
                item.segments = _segments(value)
            elif attribute == _OUTPUT_NAME:
                item.output_name = value.strip()
        elif kind == "SINFO" and len(fields) >= 5 \
                and fields[0].isdigit() and fields[2].isdigit():
            item, attribute, value = title(int(fields[0])), int(fields[2]), \
                fields[4]
            stream = (int(fields[0]), fields[1])
            if attribute == _TYPE:
                stream_types[stream] = value.lower()
            elif attribute == _VIDEO_SIZE:
                match = re.match(r"\s*(\d+)\s*x\s*(\d+)", value)
                if match:
                    item.height = max(item.height, int(match.group(2)))
            elif attribute == _LANG_CODE and value.strip():
                kind_of = stream_types.get(stream, "")
                if kind_of.startswith("audio"):
                    item.audio.append(value.strip())
                elif kind_of.startswith("subtitle"):
                    item.subtitles.append(value.strip())

    disc.titles = [titles[index] for index in sorted(titles)]
    if any(item.height >= 2000 for item in disc.titles):
        disc.kind = "uhd"
    elif "blu" in disc_type or any(item.source.lower().endswith(".mpls")
                                   for item in disc.titles):
        disc.kind = "bluray"
    elif "dvd" in disc_type or disc.titles:
        disc.kind = "dvd"
    return disc


# --- planning ----------------------------------------------------------------

def _clips_unique(disc: Disc) -> bool:
    """Whether a segment number names the same clip in every title of the
    disc: a Blu-ray's clip files do, a DVD's cells are numbered per title
    set."""
    return disc.kind in ("bluray", "uhd")


def _play_all(candidate: Title, others: list[Title], by_clips: bool,
              fewest: int = 2) -> bool:
    """Whether ``candidate`` is ``fewest`` or more of ``others`` (in title
    order) played one after the other: the very same clips where clips name
    the same thing in every title, else a run of consecutive titles that adds
    up to its length."""
    tolerance = LISTING_TOLERANCE_SECONDS
    for start in range(len(others)):
        total = 0
        clips: list[int] = []
        for end in range(start, len(others)):
            total += others[end].seconds
            clips.extend(others[end].segments)
            if end - start + 1 < fewest and not (
                    by_clips and tuple(clips) == candidate.segments
                    and end > start):
                continue
            slack = tolerance * (end - start + 1)
            if by_clips:
                if tuple(clips) == candidate.segments:
                    return True
            elif abs(total - candidate.seconds) <= slack:
                return True
            if total > candidate.seconds + slack:
                break
    return False


def plan(discs: list[Disc], film_on=None) -> Plan:
    """Which titles of ``discs`` - one film's discs - are ripped, and as what.

    ``film_on``, where given, is the indices of the discs the film may come
    from - not a bonus disc's - and with none of them the discs give extras
    only. See the module's docstring for the rules."""
    result = Plan()
    every = [(disc_index, item) for disc_index, disc in enumerate(discs)
             for item in disc.titles if item.seconds >= MIN_TITLE_SECONDS]
    if not every:
        result.refused = "no title on the disc runs a minute or more"
        return result

    candidates = [pair for pair in every
                  if film_on is None or pair[0] in film_on]
    if not candidates:
        return _extras_only(discs, every, result)
    main_disc, main = max(candidates, key=lambda pair: (
        pair[1].seconds, pair[1].height, pair[1].size, -pair[0],
        -pair[1].index))

    # Decoys: the film's length, the film's clips, another order.
    if main.segments and _clips_unique(discs[main_disc]):
        for disc_index, item in every:
            if disc_index == main_disc and item is not main \
                    and abs(item.seconds - main.seconds) <= 1 \
                    and sorted(item.segments) == sorted(main.segments) \
                    and item.segments != main.segments:
                result.refused = (
                    "titles %d and %d are the film's length and clips in "
                    "another order - a protected disc, whose real playlist "
                    "cannot be told" % (main.index, item.index))
                return result

    result.picks.append(Pick(main_disc, main.index, "main"))
    kept_cuts = [main]
    kept_clips: dict[int, set[tuple[int, ...]]] = {main_disc: {main.segments}}
    extras: list[tuple[int, Title]] = []

    def drop(disc_index: int, item: Title, why: str) -> None:
        result.dropped.append((disc_index, item.index, why))

    for disc_index, item in sorted(every, key=lambda pair: (
            -pair[1].seconds, pair[0], pair[1].index)):
        if item is main:
            continue
        clips = item.segments
        unique = _clips_unique(discs[disc_index])
        same_clips = clips and clips in kept_clips.get(disc_index, set())
        if same_clips and (unique or any(
                abs(cut.seconds - item.seconds) <= 1 for cut in kept_cuts)):
            drop(disc_index, item, "the same clips as a title already kept")
            continue
        if any(abs(cut.seconds - item.seconds) < SAME_CUT_SECONDS
               for cut in kept_cuts):
            drop(disc_index, item, "the film again, to within a minute")
            continue
        # A seamlessly branched cut is made of the film's own clips, so the
        # length says it is a cut before the clips say it is a piece.
        # Only the film's own discs carry another cut of it: a bonus disc's
        # feature-length title is a documentary.
        if (film_on is None or disc_index in film_on) \
                and item.seconds >= VERSION_MIN_SECONDS \
                and item.seconds >= VERSION_MIN_SHARE * main.seconds:
            result.picks.append(Pick(disc_index, item.index, "version"))
            kept_cuts.append(item)
            kept_clips.setdefault(disc_index, set()).add(clips)
            continue
        if unique and disc_index == main_disc and clips \
                and set(clips) < set(main.segments):
            drop(disc_index, item, "a piece of the film")
            continue
        extras.append((disc_index, item))
    _keep_extras(discs, extras, result)
    return result


def _extras_only(discs: list[Disc], every: list, result: Plan) -> Plan:
    """The plan of discs that hold no film - a bonus disc on its own: every
    title an extra, but the same clips twice and a "play all"."""
    extras: list[tuple[int, Title]] = []
    kept_clips: dict[int, set[tuple[int, ...]]] = {}
    for disc_index, item in sorted(every, key=lambda pair: (
            -pair[1].seconds, pair[0], pair[1].index)):
        if item.segments and _clips_unique(discs[disc_index]) \
                and item.segments in kept_clips.get(disc_index, set()):
            result.dropped.append((disc_index, item.index,
                                   "the same clips as a title already kept"))
            continue
        kept_clips.setdefault(disc_index, set()).add(item.segments)
        extras.append((disc_index, item))
    _keep_extras(discs, extras, result)
    return result


def _keep_extras(discs: list[Disc], extras: list, result: Plan) -> None:
    """The extras put on the plan, a "play all" of the others left out."""
    def drop(disc_index: int, item: Title, why: str) -> None:
        result.dropped.append((disc_index, item.index, why))

    for disc_index in range(len(discs)):
        unique = _clips_unique(discs[disc_index])
        on_disc = sorted((item for index, item in extras if index == disc_index),
                         key=lambda item: item.index)
        seen: list[Title] = []
        for item in on_disc:
            others = [other for other in on_disc
                      if other is not item and other.seconds < item.seconds]
            if item.segments and any(
                    other.segments == item.segments
                    and (unique or abs(other.seconds - item.seconds) <= 1)
                    for other in seen):
                drop(disc_index, item, "the same clips as a title already kept")
                continue
            if _play_all(item, others, unique and bool(item.segments)):
                drop(disc_index, item, "a \"play all\" of the extras beside it")
                continue
            result.picks.append(Pick(disc_index, item.index, "extra"))
            seen.append(item)


def plan_cuts(discs: list[Disc], cuts: list) -> Plan:
    """The plan of one film's discs, each of which says which cut of the film
    it carries - ``cuts[i]`` for ``discs[i]``: any value, a disc of an
    edition or a part of a split film saying which, or None for a bonus
    disc that carries none.

    Each cut gets a film of its own, from its own discs; the bonus discs'
    extras are planned once, beside the first cut; and an extra a later
    cut's discs carry again - the same length to within the listing's
    tolerance, as an edition's set repeats them - is left out."""
    labels: list = []
    for cut in cuts:
        if cut is not None and cut not in labels:
            labels.append(cut)
    if len(labels) <= 1:
        return plan(discs, {index for index, cut in enumerate(cuts)
                            if cut is not None})
    result = Plan()
    bonus = [index for index, cut in enumerate(cuts) if cut is None]
    kept_extras: list[Title] = []
    for number, label in enumerate(labels):
        own = [index for index, cut in enumerate(cuts) if cut == label]
        members = own + (bonus if number == 0 else [])
        part = plan([discs[index] for index in members],
                    set(range(len(own))))
        if part.refused:
            result.refused = part.refused
            return result
        result.dropped += [(members[disc], title, why)
                           for disc, title, why in part.dropped]
        mine: list[Title] = []
        for pick in part.picks:
            disc_index = members[pick.disc]
            item = next(title for title in discs[disc_index].titles
                        if title.index == pick.title)
            if pick.role == "extra" and any(
                    abs(item.seconds - other.seconds) <= LISTING_TOLERANCE_SECONDS
                    for other in kept_extras):
                result.dropped.append((disc_index, pick.title,
                                       "an extra another cut's disc carries too"))
                continue
            if pick.role == "extra":
                mine.append(item)
            result.picks.append(Pick(disc_index, pick.title, pick.role))
        kept_extras += mine
    order = {"main": 0, "version": 1, "extra": 2}
    result.picks.sort(key=lambda pick: order[pick.role])
    return result


# --- a season's discs -----------------------------------------------------------

# A season's episodes run to one length: a title within this share of
# another (either way) is counted as running as long as it.
EPISODE_LENGTH_SPREAD = 1.25

# And what an episode may run, against that length: a short one, and a
# double-length one (a pilot, a finale), are still episodes.
EPISODE_MIN_SHARE = 0.6
EPISODE_MAX_SHARE = 2.2


def episode_length(lengths: list[int]) -> int:
    """The length most of ``lengths`` run to: the one with the most others
    within :data:`EPISODE_LENGTH_SPREAD` of it, the longer winning a tie,
    given as the middle of those. 0 for none."""
    best: list[int] = []
    for length in sorted(lengths, reverse=True):
        near = sorted(other for other in lengths
                      if length / EPISODE_LENGTH_SPREAD <= other
                      <= length * EPISODE_LENGTH_SPREAD)
        if len(near) > len(best):
            best = near
    return best[len(best) // 2] if best else 0


def plan_episodes(discs: list[Disc], episodes_on=None) -> Plan:
    """Which titles of ``discs`` - one season's discs, in the order the set
    numbers them - are ripped, and as what: ``episode`` or ``extra``.

    ``episodes_on``, where given, is the indices of the discs that may hold
    episodes - not a bonus disc's.

    Of every title a minute long or longer, a title made of the same clips as
    one already kept, and a "play all" - three or more titles of its disc one
    after the other, or any of them where the clips say so - are left out.
    Of the rest, the titles that run as long as most of them do (from
    :data:`EPISODE_MIN_SHARE` to :data:`EPISODE_MAX_SHARE` of it) are the
    episodes, in disc and then title order - the order the disc lists them,
    which is the order they are numbered in; every other title is an extra.
    A double-length episode is only told from a "play all" of two by its
    clips, so two are not enough to drop a title on a DVD."""
    result = Plan()
    if not any(item.seconds >= MIN_TITLE_SECONDS
               for disc in discs for item in disc.titles):
        result.refused = "no title on the disc runs a minute or more"
        return result
    kept: list[tuple[int, Title]] = []
    for disc_index, disc in enumerate(discs):
        unique = _clips_unique(disc)
        on_disc = sorted((item for item in disc.titles
                          if item.seconds >= MIN_TITLE_SECONDS),
                         key=lambda item: item.index)
        seen: list[Title] = []
        for item in on_disc:
            if item.segments and any(
                    other.segments == item.segments
                    and (unique or abs(other.seconds - item.seconds) <= 1)
                    for other in seen):
                result.dropped.append((disc_index, item.index,
                                       "the same clips as a title already kept"))
                continue
            others = [other for other in on_disc
                      if other is not item and other.seconds < item.seconds]
            if _play_all(item, others, unique and bool(item.segments), 3):
                result.dropped.append((disc_index, item.index,
                                       "a \"play all\" of the titles beside it"))
                continue
            seen.append(item)
            kept.append((disc_index, item))

    def may_hold(disc_index: int) -> bool:
        return episodes_on is None or disc_index in episodes_on

    length = episode_length([item.seconds for disc_index, item in kept
                             if may_hold(disc_index)])
    episodes = [Pick(disc_index, item.index, "episode")
                for disc_index, item in kept
                if may_hold(disc_index) and length
                and EPISODE_MIN_SHARE * length <= item.seconds
                <= EPISODE_MAX_SHARE * length]
    chosen = {(pick.disc, pick.title) for pick in episodes}
    result.picks = episodes + [Pick(disc_index, item.index, "extra")
                               for disc_index, item in kept
                               if (disc_index, item.index) not in chosen]
    return result


# --- names ----------------------------------------------------------------------

# Which disc of a set a disc is - the stacking words a film's files are
# named with (:data:`medialib.lib.enums.PART_WORDS`) that name a disc, and a
# Blu-ray's "BD" beside them - and which pieces of a split film: the others.
_SET_WORDS = ("disc", "disk", "dvd", "bd")
_FILM_PART_WORDS = tuple(word for word in PART_WORDS if word not in _SET_WORDS)


def _trailing(words: str) -> str:
    return (r"[\s._-]*(?:[\[(]\s*)?(?:" + words + r")(?:\s*[\])])?\s*$")


_NUMBERED = r"(?:%s)[\s._-]*\d+"
_BONUS = (r"bonus(?:[\s._-]*(?:disc|disk))?|extras"
          r"|special[\s._-]*features")
_SET_DISC = re.compile(_trailing(_NUMBERED % "|".join(_SET_WORDS)), re.I)
_A_BONUS_DISC = re.compile(_trailing(_BONUS), re.I)
_FILM_PART = re.compile(_trailing(_NUMBERED % "|".join(_FILM_PART_WORDS)), re.I)


def _strip(stem: str, patterns) -> str:
    while True:
        shorter = stem
        for pattern in patterns:
            shorter = pattern.sub("", shorter)
        if shorter == stem or not shorter.strip(" ._-"):
            return stem.strip(" ._-") or stem
        stem = shorter


def set_free_stem(stem: str) -> str:
    """A disc's name without the words that only say which disc of the set
    it is - ``Disc 2``, ``DVD1``, ``BD1``, ``Bonus Disc`` - but with the
    part of a split film it is (``Part 1``)."""
    return _strip(stem, (_SET_DISC, _A_BONUS_DISC))


def disc_free_stem(stem: str) -> str:
    """A disc's name without the words that say which disc of the set it is,
    or which part of the film - ``Disc 2``, ``BD1``, ``Bonus Disc``,
    ``Part 1``, ``cd2`` - which the film's name is not."""
    return _strip(stem, (_SET_DISC, _A_BONUS_DISC, _FILM_PART))


_SET_NUMBER = re.compile(
    r"(?<![A-Za-z0-9])(?:" + "|".join(_SET_WORDS) + r")[\s._-]*(\d+)(?![0-9])",
    re.I)


def disc_number(name: str) -> int | None:
    """Which disc of its set ``name`` says it is - ``Disc 2``,
    ``DVD2``, ``BD 3`` - or None where it says none."""
    found = _SET_NUMBER.findall(name)
    return int(found[-1]) if found else None


def is_bonus_disc(name: str) -> bool:
    """Whether ``name`` says the disc holds only the extras - ``Bonus Disc``,
    ``Extras``, ``Special Features`` - so the film is not looked for on it."""
    stem = name
    while True:
        if _A_BONUS_DISC.search(stem):
            return True
        shorter = _SET_DISC.sub("", _FILM_PART.sub("", stem))
        if shorter == stem:
            return False
        stem = shorter


def names_only_a_disc(name: str) -> bool:
    """Whether ``name`` says only which disc of a set it is - ``Disc 2``,
    ``BD1``, ``Bonus``, ``Part 2`` - and nothing of the film."""
    stem = " " + name
    while stem.strip(" ._-"):
        shorter = _A_BONUS_DISC.sub("", _SET_DISC.sub("", _FILM_PART.sub("", stem)))
        if shorter == stem:
            return False
        stem = shorter
    return True


_GENERIC = re.compile(
    r"^(?:title|titre|titel|track|playlist|chapter|feature|bonus|extra|"
    r"angle|segment|clip|video|movie|main|menu)?[\s_#-]*\d*"
    r"(?:\.(?:mpls|m2ts|vob|ifo|mkv))?$|_t\d+(?:\.mkv)?$",
    re.IGNORECASE)


def is_generic_name(name: str, disc: Disc) -> bool:
    """Whether a title's name says nothing of what the title is: empty, a
    number, a file name, or only the disc's own name again."""
    text = " ".join((name or "").split())
    if not text or _GENERIC.search(text):
        return True
    folded = text.casefold()
    return folded in {disc.name.casefold(), disc.volume.casefold(),
                      os.path.splitext(disc.label)[0].casefold()} \
        or folded.replace(" ", "_") == disc.volume.casefold()


# A DVD's own file of a title: "VTS_01_1".
_DVD_FILE = re.compile(r"^vts_\d+_\d+$", re.IGNORECASE)

# The count a name is given to keep it clear of another: "Extra 01 (2)".
_COUNTED = re.compile(r"\s*\(\d{1,2}\)$")


def is_generic_file_name(stem: str, film: str = "") -> bool:
    """Whether an extra's file name says nothing of what it is: a number, a
    disc's file name, a ripper's ``title_t03`` or ``Title 3``, a numbered
    ``Extra 01``, or the film's own name again (``film``, its folder's
    name), with or without a number after it."""
    text = _COUNTED.sub("", " ".join(stem.split()))
    if not text or _GENERIC.search(text) or _DVD_FILE.match(text):
        return True
    if not film:
        return False
    folded = text.casefold()
    own = " ".join(film.split()).casefold()
    rest = folded[len(own):] if folded.startswith(own) else None
    return rest is not None and not rest.strip(" ._-()0123456789")


# A length in brackets, the way a listing writes one: "(8:39)", "(HD -
# 8:39)", "(1:02:03)", or "(95:03)" with the minutes run on past the hour.
_LISTED_LENGTH = re.compile(r"\([^()]*?\b(\d{1,3}(?::\d{2}){1,2})\s*\)")

# What a listing says of an extra after its name that is not its name.
_LISTED_TAIL = re.compile(r"\s+with\s+(?:optional\s+)?(?:audio\s+)?"
                          r"commentary\b.*$", re.IGNORECASE)


def listed_durations(lines: list[str]) -> list[tuple[str, int]]:
    """The extras a release listing names with a length: ``(name, seconds)``,
    the name with its length, its quotes, its leading dash and an optional
    commentary it comes with taken off."""
    found: list[tuple[str, int]] = []
    for line in lines:
        lengths = list(_LISTED_LENGTH.finditer(line))
        if not lengths:
            continue
        last = lengths[-1]
        seconds = parse_clock(last.group(1))
        if not seconds:
            continue
        name = (line[:last.start()] + line[last.end():])
        name = name.replace('"', "").replace("“", "").replace("”", "")
        name = _LISTED_TAIL.sub("", " ".join(name.split()))
        name = name.strip(" -–:;,")
        if name:
            found.append((name, seconds))
    return found


def match_listing(lengths: dict[int, int],
                  listed: list[tuple[str, int]]) -> dict[int, str]:
    """Each title (by key, with its length in seconds) that exactly one listed
    extra fits - its length within a couple of seconds - and that no other
    title fits: the name the listing gives it."""
    tolerance = LISTING_TOLERANCE_SECONDS
    names: dict[int, str] = {}
    for key, seconds in lengths.items():
        fitting = {name for name, length in listed
                   if abs(length - seconds) <= tolerance}
        if len(fitting) != 1:
            continue
        name = fitting.pop()
        rivals = [other for other, other_seconds in lengths.items()
                  if other != key and any(
                      listed_name == name
                      and abs(length - other_seconds) <= tolerance
                      for listed_name, length in listed)]
        if not rivals:
            names[key] = name
    return names


_UNSAFE = re.compile(r'[\\/:*?"<>|\x00-\x1f]+')


def file_safe(name: str, limit: int = 120) -> str:
    """``name`` as a file name: no path separator or character a filesystem
    refuses, no braces (the server's tags), one space between words, and not
    so long that the film's name in front of it runs past a filesystem's
    limit."""
    text = _UNSAFE.sub(" - ", name or "")
    text = text.replace("{", "(").replace("}", ")")
    text = " ".join(text.split()).strip(" .-")
    text = re.sub(r"(?:\s-\s)+", " - ", text)
    return text[:limit].rstrip(" .-")
