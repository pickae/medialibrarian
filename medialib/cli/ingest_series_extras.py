"""ingest-series's extras named: an extra whose file name says nothing of what
it is - ``title_t03.mkv``, ``Title 3``, ``00800``, ``VTS_01_1``, ``Extra 01``,
the show's own name again - given the name of the feature it is, just before
the extras sorting (:func:`ingest_series.extras_sorted`) reads the names to
put each in its folder, which it does on every run.

The extras looked at are the videos in a show's or a season's extras folders
(``Featurettes``, the other bonus folders, or one ending in Extras, Bonus or
Featurettes), a disc's rips left as ``Extra 01`` among them. Under ``-A``,
the web-searching model (:func:`ingest_extras.ask_model`) is asked about the
ones of each show or season together, told the show and the season, the
names of the discs kept in the folder, and each file's length, chapters,
size, file name and languages. dvdcompare.net is not asked: its listings are
of a film's releases. What the model was asked about is recorded by content,
so a rerun does not ask again.
"""

from __future__ import annotations

import os

from medialib.cli import ingest_extras as extras
from medialib.cli import ingest_movies as movies
from medialib.cli import ingest_movies_state as runstate
from medialib.cli import ingest_series as rules
from medialib.lib import enums, phaselog, plexnames, safety, seriesfolders, treewalk
from medialib.lib.runlog import log

__all__ = ["ASKED_RECORD", "generic_extras", "name_extras"]

# The extras the model was asked about, by content, kept across runs under
# the medialib data directory's logs.
ASKED_RECORD = os.path.join("ingest-series", "ingest-series-extras-asked.txt")


def _is_extras_folder(name: str) -> bool:
    return enums.shell_lower(name).endswith(("extras", "bonus", "featurettes")) \
        or plexnames.is_bonus_folder_name(name)


def generic_extras(root: str) -> dict[tuple[str, int | None], list[str]]:
    """The extras under ``root`` whose file names say nothing, by the show
    folder and season (None for the show's own) they are the extras of."""
    found: dict[tuple[str, int | None], list[str]] = {}
    for show in rules.shows_in(root):
        own = os.path.basename(os.path.normpath(show))
        levels: list[tuple[int | None, str]] = [(None, show)]
        levels += seriesfolders.season_folders(show)
        for season, level in levels:
            for name in sorted(movies._names_in(level)):
                folder = os.path.join(level, name)
                if not os.path.isdir(folder) or not _is_extras_folder(name) \
                        or treewalk.is_held_out(folder):
                    continue
                for parent, dirs, files in os.walk(folder):
                    dirs[:] = sorted(entry for entry in dirs
                                     if not treewalk.is_held_out(
                                         os.path.join(parent, entry)))
                    for file in sorted(files):
                        path = os.path.join(parent, file)
                        if seriesfolders.is_video(file) \
                                and extras.is_generic(path, own):
                            found.setdefault((show, season), []).append(path)
    return found


def _what(show: str, season: int | None) -> tuple[str, str]:
    """The show - and season - the model is told the extras are of, and the
    show's year."""
    title, year = rules.show_title_of(os.path.basename(os.path.normpath(show)))
    what = title or os.path.basename(os.path.normpath(show))
    if season:
        what += ", season %d" % season
    elif season == 0:
        what += ", specials"
    return what, year


def _level(show: str, season: int | None) -> str:
    if season is None:
        return show
    for number, path in seriesfolders.season_folders(show):
        if number == season:
            return path
    return show


def name_extras(state: runstate.State, root: str) -> int:
    """Every extra under ``root`` whose file name says nothing named, where
    the model knows it; how many were renamed."""
    found = generic_extras(root)
    extras.announce_again(state, ASKED_RECORD,
                          [path for files in found.values() for path in files])
    with phaselog.Phase("naming the extras whose file names say nothing",
                        found, log):
        return _name_found(state, found) if found else 0


def _name_found(state: runstate.State, found: dict) -> int:
    """:func:`name_extras` over the extras it found."""
    renamed = 0
    for (show, season), files in sorted(found.items(), key=lambda entry: (
            entry[0][0], -1 if entry[0][1] is None else entry[0][1])):
        if safety.abort_requested():
            break
        items = {path: extras.probe(path, index)
                 for index, path in enumerate(files, 1)}
        level = _level(show, season)
        episodes = [os.path.join(level, name)
                    for name in seriesfolders.videos_in(level)]
        sample = max(episodes, key=os.path.getsize, default="")
        height = extras.probe(sample).height if sample else max(
            (item.height for item in items.values()), default=0)
        what, year = _what(show, season)
        named = extras.ask_model(state, ASKED_RECORD, what, year,
                                 extras.kind_of(height),
                                 extras.disc_names(level), items,
                                 subject="Show")
        for path, name in sorted(named.items()):
            if extras.rename(state, path, name):
                renamed += 1
    if renamed:
        log("Named %d extra(s) after what they are" % renamed)
    return renamed
