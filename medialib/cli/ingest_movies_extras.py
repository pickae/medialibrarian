"""ingest-movies's extras named: an extra whose file name says nothing of
what it is - ``title_t03.mkv``, ``Title 3``, ``00800``, ``VTS_01_1``,
``Extra 01``, the film's own name again - given the name of the feature it
is, before the bonus sorting reads the names to put each in its folder.

The same chain names a disc's extras as they are ripped
(:mod:`medialib.cli.ingest_movies_discs`), and here names the ones that came
already as files, a rip's left unnamed included:

1. dvdcompare.net's listing of the film's releases, where exactly one listed
   extra runs the file's length to within a couple of seconds, and no other
   file fits that extra;
2. under ``-A``, a web-searching language model (:mod:`aidiscextras`), told
   the film, the names of the discs kept beside it, and each file's length,
   chapter count, size, file name and languages - once per film, for every
   extra still unnamed. What the model was asked about is recorded
   (:data:`ASKED_RECORD`), by the file's content, so a rerun does not ask
   about the same file again.

A file nothing names keeps its name. A file is renamed in place, with the
sidecars that share its name, a name already taken counted clear of it -
and runs just before the bonus sorting, which then places it by its new
name. One that an earlier run had already sorted into another bonus folder
by the name that said nothing goes back into Featurettes, where its new
name's keywords say another folder, so the sorting places it again.
"""

from __future__ import annotations

import json
import os

from medialib import commands
from medialib.cli import ingest_discs as discs
from medialib.cli import ingest_movies as rules
from medialib.cli import ingest_movies_layout as layoutphase
from medialib.cli.ingest_discs import Source
from medialib.lib import (
    aidiscextras,
    discimages,
    dvdcompare,
    filmrecord,
    plexnames,
    runlog,
    safety,
    tooldeps,
)
from medialib.lib.runlog import log

__all__ = ["ASKED_RECORD", "listing", "by_listing", "probe", "kind_of",
           "generic_extras", "name_extras"]

# The extras the model was asked about, by content, kept across runs under
# the medialib data directory's logs.
ASKED_RECORD = os.path.join("ingest-movies", "ingest-movies-extras-asked.txt")


# --- the chain -------------------------------------------------------------------

def listing(state, film: str, year: str, kind: str) -> list[str]:
    """dvdcompare.net's extras lines for the film, or [] where it cannot be
    asked or does not know the film."""
    if not film or not year:
        return []
    site = getattr(state, "disc_listing_site", None)
    if site is None:
        if not tooldeps.tool_present("curl"):
            return []
        site = dvdcompare.Site(dvdcompare.directory(state.script_dir), log)
        try:
            state.disc_listing_site = site
        except AttributeError:
            pass
    return site.extras(film, year, kind) or []


def by_listing(lengths: dict, lines: list[str]) -> dict:
    """The names a listing gives ``lengths`` (seconds, by any key): each
    only where exactly one listed extra fits it and it fits no other."""
    listed = discimages.listed_durations(lines)
    if not listed or not lengths:
        return {}
    return discimages.match_listing(lengths, listed)


def film_of(state, folder: str) -> tuple[str, str]:
    """The film's title and year, read off its folder's cleaned name."""
    name = os.path.basename(os.path.normpath(folder))
    cleaned = layoutphase.rename(name, getattr(state, "fragments_file", ""))
    film, year = rules._film_title_year(cleaned)
    return film or cleaned, year


# --- one file --------------------------------------------------------------------

def probe(path: str, index: int = 0) -> discimages.Title:
    """What ``mkvmerge -J`` reads of a video file, as a disc's title would be
    described: its length, chapters, size, picture height, languages and the
    title it carries. Zeros where it cannot be read."""
    item = discimages.Title(index, source=os.path.basename(path))
    try:
        item.size = os.path.getsize(path)
        done = filmrecord.output(["mkvmerge", "-J", path], path)
        document = json.loads(done.stdout.decode("utf-8", "surrogateescape"))
    except (OSError, ValueError):
        return item
    if not isinstance(document, dict):
        return item
    container = (document.get("container") or {}).get("properties") or {}
    try:
        item.seconds = int(round(int(container.get("duration") or 0) / 1e9))
    except (TypeError, ValueError):
        item.seconds = 0
    item.name = str(container.get("title") or "")
    for chapters in document.get("chapters") or []:
        if isinstance(chapters, dict):
            item.chapters += int(chapters.get("num_entries") or 0)
    for track in document.get("tracks") or []:
        if not isinstance(track, dict):
            continue
        properties = track.get("properties") or {}
        language = str(properties.get("language") or "")
        if track.get("type") == "video" and not item.height:
            size = str(properties.get("pixel_dimensions") or "")
            _width, _x, height = size.partition("x")
            item.height = int(height) if height.isdigit() else 0
        elif track.get("type") == "audio" and language:
            item.audio.append(language)
        elif track.get("type") == "subtitles" and language:
            item.subtitles.append(language)
    if not item.seconds:
        item.seconds = rules._duration_of(path)
    return item


def kind_of(height: int) -> str:
    """The disc a picture this tall comes from, as dvdcompare files it."""
    if height >= 1600:
        return "uhd"
    if height >= 700:
        return "bluray"
    return "dvd" if height else ""


# --- finding them ---------------------------------------------------------------

def _is_extras_folder(folder: str) -> bool:
    name = os.path.basename(os.path.normpath(folder))
    return rules.is_bonus_folder(folder) or name.casefold().endswith(
        ("extras", "specials", "bonus"))


def _films_in(folder: str) -> list[str]:
    return [os.path.join(folder, name) for name in rules._names_in(folder)
            if plexnames.is_video_name(name)
            and os.path.isfile(os.path.join(folder, name))
            and not plexnames.is_kept_copy(name)]


def generic_extras(root: str) -> dict[str, list[str]]:
    """The extras under ``root`` whose file names say nothing, by the film
    folder they are the extras of: the videos in a film folder's extras
    folders - ``Featurettes``, the other bonus folders, or one whose name
    ends in Extras, Specials or Bonus - nested or not."""
    found: dict[str, list[str]] = {}
    for folder in rules._folders_below(os.path.normpath(root), min_depth=2):
        if not _is_extras_folder(folder):
            continue
        film = os.path.dirname(folder)
        while _is_extras_folder(film) and film != root:
            film = os.path.dirname(film)
        if film == folder or not _films_in(film):
            continue
        title = os.path.basename(os.path.normpath(film))
        for name in sorted(rules._names_in(folder)):
            path = os.path.join(folder, name)
            if os.path.isfile(path) and plexnames.is_video_name(name) \
                    and not plexnames.is_kept_copy(name) \
                    and discimages.is_generic_file_name(
                        os.path.splitext(name)[0], title):
                found.setdefault(film, []).append(path)
    return found


def _disc_names(film: str) -> list[str]:
    """The names of the discs kept in the film's folder - an image's, a disc
    folder's - which say the release to look up."""
    names = []
    for source in discs.find_discs(film):
        if os.path.normpath(source.path) != os.path.normpath(film):
            names.append(source.name)
    return names


# --- asking ----------------------------------------------------------------------

class _Asked:
    """The files the model was asked about, by content."""

    def __init__(self, path: str) -> None:
        self.path = path
        self.keys: dict[str, str] = {}
        if not path:
            return
        try:
            with open(path, encoding="utf-8") as handle:
                for line in handle.read().splitlines():
                    key, _tab, where = line.partition("\t")
                    if key and not key.startswith("#"):
                        self.keys[key] = where
        except OSError:
            pass

    def __contains__(self, key: str) -> bool:
        return bool(key) and key in self.keys

    def add(self, entries: dict[str, str]) -> None:
        self.keys.update({key: where for key, where in entries.items() if key})
        if not self.path:
            return
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with open(self.path + ".part", "w", encoding="utf-8") as handle:
                handle.write("".join("%s\t%s\n" % item
                                     for item in sorted(self.keys.items())))
            os.replace(self.path + ".part", self.path)
        except OSError as error:
            log("WARNING: the record of the extras asked about could not be "
                "written (%s): the next run asks again" % error)


def _asked(state) -> _Asked:
    record = getattr(state, "extras_asked", None)
    if record is None:
        record = _Asked(commands.logs_file(state.script_dir, ASKED_RECORD)
                        if state.script_dir else "")
        try:
            state.extras_asked = record
        except AttributeError:
            pass
    return record


def _names_for(state, film: str, files: list[str]) -> dict[str, str]:
    """The names the chain gives ``files``, the extras of the film in the
    folder ``film``, by path."""
    title, year = film_of(state, film)
    items = {path: probe(path, index) for index, path in enumerate(files, 1)}
    main = max(_films_in(film), key=os.path.getsize, default="")
    kind = kind_of(probe(main).height if main else 0)
    lines = listing(state, title, year, kind)
    named: dict[str, str] = {}
    for path, name in by_listing({path: item.seconds for path, item
                                  in items.items() if item.seconds},
                                 lines).items():
        named[path] = name
        runlog.detail('  %s: "%s", by its length in dvdcompare.net\'s listing'
                      % (path, name))
    record = _asked(state)
    keys = {path: discs.disc_key(Source(path)) for path in files
            if path not in named}
    unnamed = [path for path in keys if keys[path] not in record]
    if not unnamed or not aidiscextras.enabled():
        return named
    asked = {"f:%d" % items[path].index: path for path in unnamed}
    replied: list[bool] = []
    answered = aidiscextras.name_titles(
        title, year, kind, _disc_names(film),
        [aidiscextras.Asked(key, "extra", items[path].seconds,
                            items[path].chapters, items[path].size,
                            items[path].source, "", tuple(items[path].audio),
                            tuple(items[path].subtitles))
         for key, path in asked.items()],
        lines, meter_file=getattr(state, "disc_meter", ""),
        on_answer=lambda: replied.append(True))
    if replied:
        record.add({keys[path]: path for path in unnamed})
    for key, name in answered.items():
        named[asked[key]] = name
        runlog.detail('  %s: "%s", by the model' % (asked[key], name))
    return named


def _folder_for(film: str, path: str, name: str) -> str:
    """Where a renamed extra goes: where it is - unless it is in a bonus
    folder other than Featurettes, which an earlier sorting may have put it
    in by the name that said nothing, and its new name's keywords say
    another. Then it goes back into Featurettes, for the sorting that follows
    to place it by its new name."""
    folder = os.path.dirname(path)
    current = os.path.basename(folder)
    if current == discs.EXTRAS_FOLDER:
        return folder
    category = rules.bonus_category_for(name)
    if category and category != current:
        return os.path.join(film, discs.EXTRAS_FOLDER)
    return folder


def _rename(state, path: str, name: str, into: str = "") -> bool:
    """``path`` renamed to ``name`` - in its folder, or in ``into`` - with
    the sidecars that share its name; whether it was."""
    folder, old = os.path.split(path)
    stem, extension = os.path.splitext(old)
    safe = discimages.file_safe(name)
    into = into or folder
    if not safe or (safe == stem and into == folder):
        return False
    os.makedirs(into, exist_ok=True)
    target = os.path.join(into, safe + extension)
    count = 1
    while os.path.lexists(target):
        count += 1
        target = os.path.join(into, "%s (%d)%s" % (safe, count, extension))
    new_stem = os.path.splitext(os.path.basename(target))[0]
    for other in sorted(os.listdir(folder)):
        if other != old and other.startswith(stem + ".") \
                and os.path.isfile(os.path.join(folder, other)):
            safety.safe_rename(os.path.join(folder, other),
                               os.path.join(into, new_stem + other[len(stem):]),
                               state.skips)
    return safety.safe_rename(path, target, state.skips)


def name_extras(state, root: str) -> int:
    """Every extra under ``root`` whose file name says nothing named, where
    the listing or the model knows it; how many were renamed."""
    found = generic_extras(root)
    if not found:
        return 0
    log("Phase: naming the extras whose file names say nothing")
    renamed = 0
    for film, files in sorted(found.items()):
        if safety.abort_requested():
            break
        for path, name in sorted(_names_for(state, film, files).items()):
            if _rename(state, path, name, _folder_for(film, path, name)):
                renamed += 1
    if renamed:
        log("Named %d extra(s) after what they are" % renamed)
    return renamed
