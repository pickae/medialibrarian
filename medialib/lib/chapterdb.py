"""Chapter marks for a film that has none, or only numbered ones, from the
ChapterDB archive.

ChapterDB was the database ChapterGrabber filled: chapter times read off a DVD or
Blu-ray, with the scene names from its menu typed in beside them. The site went
read-only and lives on as an archive at :data:`SITE`: files on a static server,
which searches nothing itself. Its browse page names one file listing every set
there is - the index, which :func:`search` reads - and each set is a file of its
own. Nothing can be added to it any more, so a recent film is simply not in it.

The index is some megabytes and its address changes when it does, so it is kept
in the cache home and fetched again only when the browse page names another.

A set is only ever as good as the disc it was read from, and the archive holds
every disc of a film: a DVD and a Blu-ray, a theatrical and an extended cut, a
PAL transfer running 4% fast. Chapter times from the wrong one land every mark
in the wrong scene. So a set has to be **the same length as the file** before it
is looked at, within a couple of seconds - the only thing a rip and the disc it
came from agree on exactly - and then pass the rest of :func:`plausible`.

What a film is given, by what it already has:

  no chapters         the best set with names, else the best numbered one
  numbered chapters   a named set REPLACING them - but only one whose every
                      chapter starts where the film's own do, so that what
                      changes is the names and nothing else; marks the film
                      already has are not thrown away for different ones
  named chapters      nothing - and nothing is asked
  several cuts        nothing: each has chapters of its own, which are what
                      makes it a cut, and one plain list would replace them all

Written with ``mkvpropedit``, in place: chapters are one element of the
container, and the film is not remuxed for them. ``--chapters`` replaces every
chapter the file had, so a film never ends up carrying two sets.
"""

from __future__ import annotations

import functools
import html
import itertools
import json
import os
import re
import subprocess
import tempfile
import unicodedata
import urllib.parse
import xml.etree.ElementTree as ET
from collections.abc import Callable
from typing import NamedTuple

from medialib.lib import (
    chapters,
    editionchapters,
    filmrecord,
    mediaprobe,
    pendingedits,
    plexnames,
    redo,
    runlog,
    safety,
    settings,
    subtitlefiles,
    titlematch,
    toolcapture,
    webfetch,
    webqueue,
)

__all__ = ["SITE", "ChapterSet", "Existing", "add_chapters", "apply_set",
           "ask_archive",
           "choose", "empty_outcome", "examine", "existing_chapters",
           "film_title", "find_set", "findings", "index_file", "is_named",
           "parse_index", "parse_set", "plausible", "search", "write_chapters"]

SITE = "https://chapterdb.plex.tv"

# Where the archive is asked instead, when set: the suite points it at a port
# nothing listens on, so a CLI case that runs the whole ingest cannot reach the
# real one.
SITE_VARIABLE = "chapterDbSite"

# The page that names the index, and the shape of index read here.
BROWSE = "/browse"
INDEX_VERSION = 1

# How long a set may take to arrive, in seconds, and the index, which is far
# larger.
SET_SECONDS = 30
INDEX_SECONDS = 180

# How many sets are downloaded to be judged in full. The index's own duration
# has already ruled out every other cut, so what is left is a handful
# of people who ripped the same disc.
MAX_CANDIDATES = 8

# How far a set's duration may be from the file's. A rip is the disc's title
# written out, so the two agree to a frame; the slack is for a DVD's IFO, which
# rounds, and a set typed in by hand. A different cut is minutes away, and a
# PAL transfer of a two-hour film five.
DURATION_TOLERANCE_SECONDS = 2.0

# The filter on the index's durations is wider than the final one, so that it
# never refuses a set the XML would have passed.
LISTED_TOLERANCE_SECONDS = DURATION_TOLERANCE_SECONDS + 2.0

# The fewest marks worth writing. Two is a film and its end credits, which a
# player's seek bar already does better.
MIN_CHAPTERS = 3

# A first mark that is not at the start is a set someone typed out from a
# menu, starting at the first scene they could name.
MAX_FIRST_START_SECONDS = 1.0

# Where the last mark must at least reach, as a share of the film. A set whose
# marks all sit in the first minutes is a disc's menu loop, or times typed into
# the wrong field.
MIN_LAST_START_SHARE = 0.5

# How far a chapter of a named set may start from the film's own numbered one
# and still be the same mark. A disc's chapter falls on a frame, and a rip of
# it keeps that frame; the second is for a set read off a DVD, whose times are
# rounded. Chapters placed by anything else - every five minutes, by a scene
# cut - are nowhere near a disc's.
MARK_TOLERANCE_SECONDS = 1.0

# A name that only numbers its chapter, in the six languages - or no more than
# a number, a time, or nothing. Matched whole, so "Chapter 1: The Arrival" is a
# name. A roman numeral only after the word: on its own, "Mix" is one.
_GENERIC = re.compile(
    r"(?:chapter|chap|ch|kapitel|chapitre|capitulo|capítulo|capitolo|"
    r"hoofdstuk|scene|scène|szene|escena|scena|part|teil|partie|parte|deel|"
    r"track)\s*[.:#-]?\s*(?:[0-9]+|" + titlematch.ROMAN + r")?\s*[.:]?|"
    r"[0-9]*\s*[.:]?|"
    r"[0-9]{1,2}(?::[0-9]{2}){1,2}(?:[.,][0-9]+)?",
    re.IGNORECASE)

# The words a disc label or a release name puts after the title: what makes
# "Nordwind (1998) HDDVD" or "Falcons.Forever.Rising.2007.EXTENDED" the
# film it is a set of. Cut at the year, which is where a title always ends.
_TRAILING_YEAR = re.compile(r"\s*[(\[]?[12][0-9]{3}[)\]]?(?:\s.*)?$")

_INDEX_NAME = re.compile(r'\bdata-index="([^"]+)"')

# The archive is one person's leftover server rather than a service with a
# stated limit, so it is asked at the pace a person clicking through it would
# ask, and no faster: its row in medialib/config/sitepaces.tsv.
_PACER = webqueue.Pacer()

# The browse page and the index as this process was answered them, by address:
# every film's lookup asks for both.
_HELD: dict[str, str] = {}


class Row(NamedTuple):
    """One line of the index: enough to decide whether to download it."""
    set_id: str
    title: str
    source: str
    seconds: float


class ChapterSet(NamedTuple):
    """One set, as its XML download has it."""
    set_id: str
    title: str
    source: str
    language: str
    confirmations: int
    seconds: float
    chapters: tuple  # of (start seconds, name)

    @property
    def named(self) -> bool:
        return is_named([name for _start, name in self.chapters])


class Existing(NamedTuple):
    """What a film already has: its length, and its chapters' names and
    starts - the default one's, for a film that holds several ``editions``."""
    seconds: float
    names: tuple
    starts: tuple = ()
    editions: int = 1

    @property
    def kind(self) -> str:
        """"none", "numbered" or "named" - which decides what may replace it."""
        if not self.names:
            return "none"
        # Any real name at all and the set is somebody's work: a file that
        # names half its chapters was named by hand, and is left alone.
        if any(not _GENERIC.fullmatch(name.strip()) for name in self.names):
            return "named"
        return "numbered"


# --- the network --------------------------------------------------------------

def _site() -> str:
    return os.environ.get(SITE_VARIABLE) or SITE


def ask_archive(path: str, params=()) -> str | None:
    """One GET of the archive, or ``None`` when it did not answer. The browse
    page and the index are asked for once and remembered."""
    url = _site() + path
    if url in _HELD:
        return _HELD[url]
    a_set = path.startswith(BROWSE + "/")
    text = webfetch.fetch(url, params, pacer=_PACER,
                          seconds=SET_SECONDS if a_set else INDEX_SECONDS).text
    if text is not None and not a_set:
        _HELD[url] = text
    return text


class Index(NamedTuple):
    """Every set the archive holds, most confirmed first, and the folded
    title of each."""
    rows: tuple
    keys: tuple


def _folded(title: str) -> str:
    """A title's letters and digits alone, so that a disc label's dots, a
    capital and an accent are no difference."""
    return "".join(character for character
                   in unicodedata.normalize("NFKD", title).casefold()
                   if character.isalnum())


@functools.lru_cache(maxsize=1)
def parse_index(text: str) -> Index | None:
    """The index's rows, or ``None`` when ``text`` is not an index of the
    shape known here.

    A row is a set's id, title, type (its place in ``types``), duration in
    milliseconds, user, confirmations, flags and date.
    """
    try:
        index = json.loads(text)
        if index["version"] != INDEX_VERSION:
            return None
        types = index["types"]
        rows = [(confirmations, Row(str(int(set_id)), title.strip(),
                                    types[source], milliseconds / 1000))
                for set_id, title, source, milliseconds, _user, confirmations,
                *_rest in index["rows"]]
        rows.sort(key=lambda row: -row[0])
    except (ValueError, TypeError, LookupError, AttributeError):
        return None
    if not rows:
        return None
    return Index(tuple(row for _confirmations, row in rows),
                 tuple(_folded(row.title) for _confirmations, row in rows))


def index_file() -> str:
    """Where the index is kept between runs: the address it was read from on
    the first line, and the index itself after it."""
    return os.path.join(settings.cache_home(), "chapterdb-index")


def _kept_index(address: str) -> Index | None:
    """The index kept from ``address``, or ``None``."""
    try:
        with open(index_file(), encoding="utf-8") as handle:
            if handle.readline().rstrip("\n") != address:
                return None
            return parse_index(handle.read())
    except (OSError, ValueError):
        return None


def _index(fetch: Callable) -> Index | None:
    """The archive's index, or ``None`` when it could not be had: no answer,
    a page that names none, or one that is not read here."""
    page = fetch(BROWSE)
    named = _INDEX_NAME.search(page or "")
    if named is None:
        return None
    path = urllib.parse.urljoin(BROWSE, html.unescape(named.group(1)))
    if not path.startswith("/") or path.startswith("//"):
        return None
    index = _kept_index(_site() + path)
    if index is not None:
        return index
    text = fetch(path)
    index = parse_index(text) if text is not None else None
    if index is not None:
        try:
            safety.write_text(index_file(), _site() + path + "\n" + text)
        except OSError:
            pass  # only costs the next run the download
    return index


def search(title: str, fetch: Callable | None = None) -> list | None:
    """Every row whose title starts with ``title``, or ``None`` when the
    archive could not be asked at all - which is not the same answer as no
    rows."""
    index = _index(fetch or ask_archive)
    if index is None:
        return None
    wanted = _folded(title)
    return [row for row, key in zip(index.rows, index.keys, strict=True)
            if key.startswith(wanted)]


def _seconds(stamp: str) -> float:
    """``HH:MM:SS[.fraction]`` as seconds; a malformed one as -1, which no
    check passes."""
    parts = stamp.strip().split(":")
    try:
        if len(parts) != 3:
            raise ValueError(stamp)
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    except ValueError:
        return -1.0


def parse_set(set_id: str, text: str) -> ChapterSet | None:
    """One set's XML download, or ``None`` when it is not one."""
    try:
        root = ET.fromstring(text)
    except ET.ParseError:
        return None
    # The namespace is read off the document rather than spelled out here:
    # every element of a set is in the one its root declares.
    namespace, _brace, local = root.tag.rpartition("}")
    if local != "chapterInfo":
        return None
    ns = namespace + "}" if namespace else ""
    try:
        confirmations = int(root.get("confirmations") or 0)
    except ValueError:
        confirmations = 0
    chapters = tuple(
        (_seconds(chapter.get("time") or ""), (chapter.get("name") or "").strip())
        for chapter in root.iter(ns + "chapter"))
    return ChapterSet(
        set_id=set_id,
        title=(root.findtext(ns + "title") or "").strip(),
        source=(root.findtext(ns + "source/" + ns + "type") or "").strip(),
        language=root.get("{http://www.w3.org/XML/1998/namespace}lang") or "",
        confirmations=confirmations,
        seconds=_seconds(root.findtext(ns + "source/" + ns + "duration")
                         or ""),
        chapters=chapters)


# --- the judgement ------------------------------------------------------------

def is_named(names) -> bool:
    """Whether a set's names say something: every one of them a real name,
    and no two the same. A set that names three chapters and numbers the rest
    is a set somebody gave up on, and its numbered ones would be written into
    the film as they are."""
    names = [name.strip() for name in names]
    if not names or any(_GENERIC.fullmatch(name) for name in names):
        return False
    return len({name.casefold() for name in names}) == len(names)


def _comparable(title: str) -> str:
    """A set's title the way a release or a disc label wrote it, read as a
    title: separators as spaces, and everything from the year on cut away."""
    spaced = " ".join(re.sub(r"[._]+", " ", title).split())
    return _TRAILING_YEAR.sub("", spaced) or spaced


def same_title(film: str, row_title: str) -> bool:
    """Whether a set is filed under this film's title."""
    return (titlematch.equivalent(film, row_title)
            or titlematch.equivalent(film, _comparable(row_title)))


def plausible(chapter_set: ChapterSet, film_seconds: float) -> str:
    """Why ``chapter_set`` cannot be this film's chapters, or "" when it can."""
    if chapter_set.seconds <= 0:
        return "states no duration"
    if abs(chapter_set.seconds - film_seconds) > DURATION_TOLERANCE_SECONDS:
        return "runs %.1fs, the film %.1fs" % (chapter_set.seconds,
                                               film_seconds)
    starts = [start for start, _name in chapter_set.chapters]
    if len(starts) < MIN_CHAPTERS:
        return "has %d chapter(s)" % len(starts)
    if any(start < 0 for start in starts):
        return "has a malformed time"
    if starts[0] > MAX_FIRST_START_SECONDS:
        return "does not start at the start"
    if any(later <= earlier for earlier, later in itertools.pairwise(starts)):
        return "is not in order"
    if starts[-1] >= min(film_seconds, chapter_set.seconds):
        return "has a chapter past the end"
    if starts[-1] < film_seconds * MIN_LAST_START_SHARE:
        return "has every chapter in the first half"
    return ""


def _at_the_end(start: float, end: float) -> bool:
    """Whether a mark sits at the very end: some discs close their title with
    an empty chapter, and a mark a player can only land on as the film stops
    is not one to write, nor one to compare. Only within a second of the end -
    a mark well past it is left for :func:`plausible` to refuse the set over."""
    return end - 1.0 <= start <= end + DURATION_TOLERANCE_SECONDS


def _trimmed(chapter_set: ChapterSet, film_seconds: float) -> ChapterSet:
    """``chapter_set`` without a mark at the very end."""
    end = min(film_seconds, chapter_set.seconds)
    kept = tuple(chapter for chapter in chapter_set.chapters
                 if not _at_the_end(chapter[0], end))
    return chapter_set._replace(chapters=kept)


def same_marks(chapter_set: ChapterSet, existing: Existing) -> bool:
    """Whether ``chapter_set`` has the chapters the film already has: as many,
    each starting within :data:`MARK_TOLERANCE_SECONDS` of the film's own.

    What makes replacing numbered chapters worth doing at all. The film's
    marks are the ones its rip kept, so a set that puts them anywhere else
    is a different authoring, or a different disc of the same length - and
    names are no reason to give up marks that were right for ones that may
    not be.
    """
    theirs = [start for start, _name in chapter_set.chapters]
    ours = [start for start in existing.starts
            if not _at_the_end(start, existing.seconds)]
    return len(theirs) == len(ours) and all(
        abs(one - other) <= MARK_TOLERANCE_SECONDS
        for one, other in zip(theirs, ours, strict=True))


def choose(sets, existing: Existing, *, title: str = "",
           log: Callable[[str], None] = runlog.log,
           use_llm: bool = True,
           meter_file: str = "", again: bool = False) -> ChapterSet | None:
    """The set this film should be given, or ``None``.

    Only sets :func:`plausible` passes, and of those a named one over a
    numbered one - a numbered one only for a film that has no chapters at all,
    and for a film with numbered ones only a named set with
    :func:`same_marks`. A film with named ones keeps them, but under
    ``again`` (-R) another named set may take their place.
    Deterministically, English names win, then the set more people confirmed,
    then the closer length. When ``use_llm`` is true and named sets fit,
    :func:`medialib.lib.aichapterdb.choose` may pick a set matching the
    library's language or translate one into it, falling back to that
    deterministic winner otherwise.
    """
    if existing.kind == "named" and not again:
        return None
    fitting = [candidate for candidate in
               (_trimmed(each, existing.seconds) for each in sets)
               if not plausible(candidate, existing.seconds)]
    if existing.kind == "numbered":
        fitting = [candidate for candidate in fitting
                   if candidate.named and same_marks(candidate, existing)]
    elif existing.kind == "named":
        fitting = [candidate for candidate in fitting if candidate.named]
    if not fitting:
        return None
    best = min(fitting, key=lambda candidate: (
        not candidate.named, candidate.language != "eng",
        -candidate.confirmations, abs(candidate.seconds - existing.seconds)))
    if not use_llm:
        return best
    named = [candidate for candidate in fitting if candidate.named]
    if not named:
        return best
    from medialib.lib import aichapterdb
    return aichapterdb.choose(named, best, film_title=title,
                              meter_file=meter_file, log=log)


# --- the film -----------------------------------------------------------------

def film_title(movie: str) -> str:
    """The title a tagged film's folder carries, or "" for a folder the
    tagging has not named: an untagged folder's title is a guess, and chapters
    from a namesake of the same length would be written in as fact."""
    folder = os.path.basename(os.path.dirname(os.path.abspath(movie)))
    base, tag = plexnames.untagged_base(folder)
    if not tag:
        return ""
    return plexnames.untitled_base(base, plexnames.year_of(base)).strip()


def existing_chapters(movie: str) -> Existing | None:
    """The film's length and its chapters' names and starts, or ``None``
    when ffprobe cannot read it.

    For a file holding several cuts they are the default one's, as it plays
    (:mod:`editionchapters`)."""
    probe = mediaprobe.document(movie, "-show_chapters",
                                "-show_entries", "format=duration")
    if "format" not in probe:
        return None
    chapters = probe.get("chapters") or []
    try:
        seconds = float(probe["format"].get("duration") or 0)
        starts = tuple(float(chapter.get("start_time") or 0)
                       for chapter in chapters)
    except (ValueError, AttributeError):
        return None
    editions = editionchapters.several(movie)
    if editions:
        cut = editionchapters.default_edition(editions)
        marks = cut.played_marks()
        return Existing(cut.seconds or seconds,
                        tuple(name for _start, name in marks),
                        tuple(start for start, _name in marks), len(editions))
    names = tuple((chapter.get("tags") or {}).get("title", "")
                  for chapter in chapters)
    return Existing(seconds, names, starts)


def _stamp(seconds: float) -> str:
    nanoseconds = round(seconds * 1e9)
    whole, fraction = divmod(nanoseconds, 1_000_000_000)
    return "%02d:%02d:%02d.%09d" % (whole // 3600, whole // 60 % 60,
                                    whole % 60, fraction)


def chapters_xml(chapter_set: ChapterSet) -> str:
    """The set as a Matroska chapter file. A numbered set is written with names
    of this library's own, so every numbered film reads alike."""
    language = chapter_set.language or "und"
    chapters = ET.Element("Chapters")
    edition = ET.SubElement(chapters, "EditionEntry")
    for number, (start, name) in enumerate(chapter_set.chapters, 1):
        atom = ET.SubElement(edition, "ChapterAtom")
        ET.SubElement(atom, "ChapterTimeStart").text = _stamp(start)
        display = ET.SubElement(atom, "ChapterDisplay")
        ET.SubElement(display, "ChapterString").text = (
            name if chapter_set.named else "Chapter %02d" % number)
        ET.SubElement(display, "ChapterLanguage").text = language
    return ('<?xml version="1.0" encoding="UTF-8"?>\n'
            + ET.tostring(chapters, encoding="unicode") + "\n")


def write_chapters(movie: str, chapter_set: ChapterSet) -> bool:
    """Replace every chapter ``movie`` has with ``chapter_set``, in place,
    and say whether the film now has them.

    mkvpropedit exits 1 for warnings with the edit made, and 2 when it could
    not make it. A film not Matroska yet has them held for the improve remux
    to write into its copy (:mod:`pendingedits`). One that holds several cuts
    is left as it was: the list would take the place of every one of them.
    """
    if editionchapters.holds_several(movie):
        return False
    if pendingedits.is_not_matroska(movie):
        pendingedits.hold_chapters(movie, chapters_xml(chapter_set))
        return True
    handle, path = tempfile.mkstemp(suffix=".xml", prefix="chapters-")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as out:
            out.write(chapters_xml(chapter_set))
        try:
            done = toolcapture.watched(["mkvpropedit", "--quiet", movie,
                                        "--chapters", path],
                                       skipped="the chapters were not written",
                                       stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT,
                                       stdin=subprocess.DEVNULL)
        except OSError:
            return False
        finally:
            filmrecord.forget(movie)
        if done.returncode not in (0, 1):
            return False
    finally:
        os.remove(path)
    # Read back, because a zero exit only says mkvpropedit had no complaint:
    # the film is what is supposed to have changed.
    written = existing_chapters(movie)
    return written is not None and len(written.names) == len(
        chapter_set.chapters)


def find_set(title: str, existing: Existing,
             fetch: Callable | None = None, *,
             log: Callable[[str], None] = runlog.log,
             use_llm: bool = True,
             meter_file: str = "",
             row_fits: Callable | None = None,
             again: bool = False) -> tuple:
    """(the set for this film or ``None``, whether the archive answered).

    ``row_fits`` says whether a row of the index is filed under this file, where
    that is not :func:`same_title` - an episode, whose sets are filed under
    its show and its episode (ingest-series). ``again`` is :func:`choose`'s."""
    fetch = fetch or ask_archive
    fits = row_fits or (lambda row: same_title(title, row.title))
    found = search(title, fetch)
    if found is None:
        return None, False
    rows = [row for row in found
            if abs(row.seconds - existing.seconds) <= LISTED_TOLERANCE_SECONDS
            and fits(row)]
    sets = []
    for row in rows[:MAX_CANDIDATES]:
        body = fetch("/browse/%s.xml" % row.set_id)
        parsed = parse_set(row.set_id, body) if body is not None else None
        if parsed is not None:
            sets.append(parsed)
    return choose(sets, existing, title=title, log=log, use_llm=use_llm,
                  meter_file=meter_file, again=again), True


def examine(movie: str, title_of: Callable[[str], str] = film_title,
            again: redo.Redo = redo.NOTHING) -> tuple:
    """(verdict, title, existing) for one film, without asking the archive
    anything: "untagged", "failed", "cuts" or "kept" when it is not to be
    looked up, and "" when it is - by ``title``, for a film with ``existing``.
    ``title_of`` reads the title, :func:`film_title` unless another command
    knows its files by another (an episode by its show's). Under ``again``
    (-R) named chapters are looked up like any other."""
    title = title_of(movie)
    if not title:
        return "untagged", "", None
    existing = existing_chapters(movie)
    if existing is None or existing.seconds <= 0:
        return "failed", title, None
    if existing.editions > 1:
        return "cuts", title, existing
    if existing.kind == "named" and not again.again(redo.CHAPTERS, movie):
        return "kept", title, existing
    return "", title, existing


def findings(directory: str, log: Callable[[str], None],
             fetch: Callable | None = None, *,
             meter_file: str = "", movies: list | None = None,
             title_of: Callable[[str], str] = film_title,
             row_fits_for: Callable | None = None,
             again: redo.Redo = redo.NOTHING):
    """Every film under ``directory`` as ``(movie, verdict, existing, set)``:
    the verdicts :func:`examine` comes to, "unmatched" for a film the archive
    has no fitting set for, and "found" with the set it has.

    ``fetch`` is how the archive is asked, :func:`ask_archive` unless a caller
    has a way of its own - pages it asked for ahead of need. The first time the
    archive does not answer, the rest of the films are not asked about: it is
    down, or it has started refusing, and either way asking again per film
    only waits out the timeout a few hundred times.

    Each film opens with its place in the folder, and a line under it says
    what it came to - for a film a set was found for, which set it is.

    ``movies``, ``title_of`` and ``row_fits_for(movie, existing)`` are
    another command's files and how each is looked up (ingest-series').
    """
    if movies is None:
        movies = subtitlefiles.subtitle_movies(directory)
    for index, movie in enumerate(movies, start=1):
        log(runlog.film_header(index, len(movies), directory, movie))
        verdict, title, existing = examine(movie, title_of, again)
        if verdict:
            log("  " + _NOT_LOOKED_UP[verdict])
            yield movie, verdict, existing, None
            continue
        chosen, answered = find_set(
            title, existing, fetch, log=log, meter_file=meter_file,
            row_fits=(row_fits_for(movie, existing) if row_fits_for
                      else None), again=again.wants(redo.CHAPTERS))
        if not answered:
            log("WARNING: the chapter archive at %s did not answer - no more "
                "films are looked up this run"
                % _site())
            return
        if chosen is None:
            log("  no set in the archive fits")
        else:
            log("  set %s fits: %d %s chapters (%s, %d confirmation(s))" % (
                chosen.set_id, len(chosen.chapters),
                "named" if chosen.named else "numbered",
                chosen.source or "unknown source", chosen.confirmations))
        yield (movie, "unmatched" if chosen is None else "found", existing,
               chosen)


# What is said under a film's header for each reason it is not looked up.
_NOT_LOOKED_UP = {"untagged": "untagged - not looked up",
                  "failed": "WARNING: could not read its length - skipped",
                  "cuts": "holds several cuts, each with chapters of its own - "
                          "left as it is",
                  "kept": "already has named chapters"}


def apply_set(movie: str, existing: Existing, chosen: ChapterSet,
              log: Callable[[str], None], name: str = "",
              again: redo.Redo = redo.NOTHING) -> str:
    """Write the set a film was found, and say what came of it: "added",
    "replaced", "redone" for named ones under ``again`` (-R), or "failed".
    ``name`` is what ``again`` keeps the old ones under."""
    verdict = {"numbered": "replaced", "named": "redone"}.get(
        existing.kind, "added")
    if again.wants(redo.CHAPTERS) and existing.kind and not again.keep(
            name or os.path.basename(movie), chapters.rows_of(movie)):
        return "failed"
    if write_chapters(movie, chosen):
        again.done(redo.CHAPTERS, movie)
        # the set itself was said under the film's header
        log("Chapters %s from set %s: %s" % (
            "replaced" if verdict == "redone" else verdict, chosen.set_id, movie))
        return verdict
    log("WARNING: mkvpropedit could not write the chapters, left as it was: "
        + movie)
    return "failed"


def empty_outcome() -> dict:
    """The films by what came of them, before any has come to anything."""
    return {"added": [], "replaced": [], "redone": [], "unmatched": [], "kept": [],
            "cuts": [], "untagged": [], "failed": []}


def add_chapters(directory: str, log: Callable[[str], None],
                 fetch: Callable | None = None, *,
                 meter_file: str = "", movies: list | None = None,
                 title_of: Callable[[str], str] = film_title,
                 row_fits_for: Callable | None = None,
                 again: redo.Redo = redo.NOTHING) -> dict:
    """Give every tagged film under ``directory`` the chapters :func:`choose`
    picks for it, one film at a time, and return the films by what came of
    them. ``fetch`` and the rest are :func:`findings`'."""
    outcome = empty_outcome()
    for movie, verdict, existing, chosen in findings(
            directory, log, fetch, meter_file=meter_file, movies=movies,
            title_of=title_of, row_fits_for=row_fits_for, again=again):
        if verdict == "found":
            verdict = apply_set(movie, existing, chosen, log,
                                os.path.relpath(movie, directory), again)
        outcome[verdict].append(movie)
    return outcome
