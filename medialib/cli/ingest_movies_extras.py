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

import os

from medialib.cli import ingest_discs as discs
from medialib.cli import ingest_extras as extras
from medialib.cli import ingest_movies as rules
from medialib.cli import ingest_movies_layout as layoutphase
from medialib.cli import ingest_movies_state as runstate
from medialib.lib import (
    discimages,
    dvdcompare,
    phaselog,
    plexnames,
    runlog,
    safety,
    tooldeps,
)
from medialib.lib.runlog import log

__all__ = ["ASKED_RECORD", "listing", "by_listing", "generic_extras",
           "name_extras"]

# The extras the model was asked about, by content, kept across runs under
# the medialib data directory's logs.
ASKED_RECORD = os.path.join("ingest-movies", "ingest-movies-extras-asked.txt")


# --- the chain -------------------------------------------------------------------

def listing(state: runstate.State, film: str, year: str, kind: str) -> list[str]:
    """dvdcompare.net's extras lines for the film, or [] where it cannot be
    asked or does not know the film."""
    if not film or not year:
        return []
    site = state.disc_listing_site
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


def film_of(state: runstate.State, folder: str) -> tuple[str, str]:
    """The film's title and year, read off its folder's cleaned name."""
    name = os.path.basename(os.path.normpath(folder))
    cleaned = layoutphase.rename(name, state.fragments_file)
    film, year = rules._film_title_year(cleaned)
    return film or cleaned, year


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
            if os.path.isfile(path) and extras.is_generic(path, title):
                found.setdefault(film, []).append(path)
    return found


def _names_for(state: runstate.State, film: str, files: list[str]) -> dict[str, str]:
    """The names the chain gives ``files``, the extras of the film in the
    folder ``film``, by path."""
    title, year = film_of(state, film)
    items = {path: extras.probe(path, index)
             for index, path in enumerate(files, 1)}
    main = max(_films_in(film), key=os.path.getsize, default="")
    kind = extras.kind_of(extras.probe(main).height if main else 0)
    lines = listing(state, title, year, kind)
    named: dict[str, str] = {}
    for path, name in by_listing({path: item.seconds for path, item
                                  in items.items() if item.seconds},
                                 lines).items():
        named[path] = name
        runlog.detail('  %s: "%s", by its length in dvdcompare.net\'s listing'
                      % (path, name))
    unnamed = {path: item for path, item in items.items() if path not in named}
    named.update(extras.ask_model(state, ASKED_RECORD, title, year, kind,
                                  extras.disc_names(film), unnamed, lines))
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


def name_extras(state: runstate.State, root: str) -> int:
    """Every extra under ``root`` whose file name says nothing named, where
    the listing or the model knows it; how many were renamed."""
    found = generic_extras(root)
    extras.announce_again(state, ASKED_RECORD,
                          [path for files in found.values() for path in files])
    renamed = 0
    with phaselog.Phase("naming the extras whose file names say nothing",
                        found, log):
        for film, files in sorted(found.items()):
            if safety.abort_requested():
                break
            for path, name in sorted(_names_for(state, film, files).items()):
                if extras.rename(state, path, name,
                                 _folder_for(film, path, name)):
                    renamed += 1
    if renamed:
        log("Named %d extra(s) after what they are" % renamed)
    return renamed
