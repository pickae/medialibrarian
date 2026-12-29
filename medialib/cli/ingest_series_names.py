"""ingest-series' unreadable names, read under ``-A``: the videos whose show,
season or episode no rule can tell, named so that every later phase can.

The model (:mod:`medialib.lib.aiepisodes`) says what a file is, and a
catalogue has to agree: TMDb or TheTVDB must have the show under one of the
titles given, with that season and episode in it, and a season the name itself
gives has to be the one. Only then is the file -
and its sidecars - moved to its show's season folder under the name the
servers read. Everything else stays as it is.
"""

from __future__ import annotations

import os
from typing import NamedTuple

from medialib.cli import ingest_movies as movies
from medialib.cli import ingest_series as rules
from medialib.lib import (
    aiepisodes,
    aiworkname,
    episodes,
    phaselog,
    plexnames,
    seriesfolders,
    seriesidentify,
    seriesnames,
    standin,
    titlematch,
    treewalk,
    tvdbclient,
    webqueue,
)
from medialib.lib.runlog import log

__all__ = ["PHASE", "Group", "unread", "read_names", "confirmed",
           "spelling"]

PHASE = "reading the episode names no rule can read"


class Group(NamedTuple):
    """Videos asked about together: the folder they are in, the show folder
    they belong to ("" for loose ones), and their names."""

    folder: str
    show: str
    names: list[str]


def _unread_in(folder: str, in_season: bool, loose: bool = False) -> list[str]:
    """The videos in ``folder`` whose season and episode cannot be read, or
    with ``loose``, whose show cannot."""
    found = []
    for name in seriesfolders.videos_in(folder):
        if seriesnames.is_inline_extra(name) \
                or plexnames.is_converted_copy(name) \
                or movies.bonus_category_for(name):
            continue
        if episodes.has_episode_token(name):
            if loose and rules.names_no_show(name):
                found.append(name)
        elif episodes.date_of(name) is None and not (
                in_season and episodes.numbered_episode(name) is not None):
            found.append(name)
    return found


def unread(root: str) -> list[Group]:
    """The videos under ``root`` the model is asked about, by folder."""
    groups = []
    if not rules.is_one_show(root):
        groups.append(Group(root, "", _unread_in(root, False, loose=True)))
        groups += [Group(path, "", _unread_in(path, False, loose=True))
                   for path in rules.not_shows_in(root)]
    for show in rules.shows_in(root):
        groups.append(Group(show, show, _unread_in(show, False)))
        seasons = [path for _season, path in seriesfolders.season_folders(show)]
        groups += [Group(path, show, _unread_in(path, True))
                   for path in seasons]
        # A folder that is no season anyone can read: "Show/K".
        others = {os.path.join(show, name) for name in movies._names_in(show)
                  if not name.startswith(".")
                  and not plexnames.is_bonus_folder_name(name)}
        others -= {*seasons, *rules.nested_shows(show)}
        groups += [Group(path, show, _unread_in(path, False))
                   for path in sorted(others) if os.path.isdir(path)
                   and not treewalk.is_held_out(path)]
    return [group for group in groups if group.names]


def spelling(show: seriesidentify.Show, title: str) -> str:
    """The catalogue title a show called ``title`` here is named under: the
    first of the show's own titles that ``title`` meets - which keeps a show
    filed under its own language's title - else the catalogue's main one."""
    want = titlematch.title_keys(title)
    for one in show.titles:
        if titlematch.title_keys(one) & want:
            return one
    return show.title


def confirmed(named: aiworkname.WorkName, on_disk: seriesidentify.OnDisk
              ) -> seriesidentify.Show | None:
    """The one catalogue show ``named`` is that holds ``on_disk``, or None."""
    def look(title: str, year: str) -> seriesidentify.Show | None:
        show = seriesidentify.identify(title, year, on_disk).show
        # Under the title it was found by: a show filed under its own
        # language's keeps it.
        return show and show._replace(title=spelling(show, title))

    return aiworkname.confirmed(named, look)


def _starts_with(name: str, title: str) -> bool:
    """Whether a file's name starts with ``title``, as whole words."""
    words = titlematch.normalize_title(os.path.splitext(name)[0]).split()
    wanted = titlematch.normalize_title(title).split()
    return bool(wanted) and words[:len(wanted)] == wanted


def _fullest_first(name: str, named: aiworkname.WorkName) -> aiworkname.WorkName:
    """``named`` with the titles the file's name starts with first, the
    longest before the others: "Show XL ..." is asked about as "Show XL"
    before "Show", a show of its own the catalogue would confirm as well."""
    return named._replace(titles=tuple(sorted(
        named.titles, key=lambda title: -len(title)
        if _starts_with(name, title) else 0)))


def _show_of(group: Group, name: str, reading: aiepisodes.Reading
             ) -> seriesidentify.Show | None:
    """The catalogue show a file read as ``reading`` is an episode of. A file
    already in a show's folder is of that show where the title given only
    adds to it ("Show XL") or is no show's at all - an episode's title, taken
    for one - and of no other that the folder does not name."""
    on_disk = seriesidentify.OnDisk({reading.season: set(reading.episodes)})
    named = _fullest_first(name, reading.show)
    title, year = rules.show_title_of(os.path.basename(group.show))
    if not title:
        return confirmed(named, on_disk)
    own = named._replace(titles=(title,), year=year)
    if any(rules.is_part_of(one, title, os.path.basename(group.folder))
           for one in named.titles):
        return confirmed(own, on_disk)
    return confirmed(named, on_disk) or confirmed(own, on_disk)


def _show_beside(root: str, name: str) -> str:
    """The show folder under ``root`` whose title a loose file's name starts
    with - the longest where several do - or ""."""
    if rules.is_one_show(root):
        return ""
    found = [(len(title), show) for show in rules.shows_in(root)
             for title in [rules.show_title_of(os.path.basename(show))[0]]
             if _starts_with(name, title)]
    return max(found)[1] if found else ""


def _is_of(show_folder: str, show: seriesidentify.Show) -> bool:
    """Whether a show folder is ``show``'s, by its id or its title."""
    read = seriesfolders.read_series_folder(os.path.basename(show_folder))
    if read.tag:
        provider, number = plexnames.id_of(read.tag)
        return number == {"tmdb": show.tmdb, "tvdb": show.tvdb,
                          "imdb": show.imdb}.get(provider)
    return any(titlematch.equivalent(read.title, title)
               for title in (show.title, *show.titles))


def _place(root: str, group: Group, home: str, name: str,
           reading: aiepisodes.Reading, show: seriesidentify.Show,
           skips) -> bool:
    """One file, and its sidecars, moved to where its episode belongs: in
    ``home``, its show's folder, or a new one where that is ""."""
    base = rules.show_folder_name(show.title, show.year)
    folder = os.path.join(home or os.path.join(root, base),
                          seriesnames.season_folder_name(reading.season))
    stem, extension = os.path.splitext(name)
    wanted = seriesnames.episode_name(base, reading.season, reading.episodes,
                                      "", extension)
    names = sorted(movies._names_in(group.folder))
    source = os.path.join(group.folder, name)
    target = os.path.join(folder, wanted)
    if not rules._move(source, target, skips):
        return False
    log("  %s -> %s" % (name, os.path.relpath(target, root)))
    standin.remark(target, 'the model read it as "%s" season %d episode %d, '
                   "which the catalogue has" % (
                       show.title, reading.season, reading.episodes[0]))
    for rename in rules._sidecar_renames(group.folder, names, stem,
                                         os.path.splitext(wanted)[0], name):
        rules._move(rename.source, os.path.join(
            folder, os.path.basename(rename.target)), skips)
    return True


def _read_group(root: str, group: Group, skips) -> int:
    where = os.path.relpath(group.folder, os.path.dirname(root))
    beside = [name for name in seriesfolders.videos_in(group.folder)
              if name not in group.names]
    readings = aiepisodes.read_files(where, group.names, beside, log)
    moved = 0
    for name, reading in readings.items():
        home = group.show or _show_beside(root, name)
        written = {int(match.group(1)) for match
                   in episodes.NAMES_SEASON.finditer(name)}
        if written and reading.season not in written:
            log("  %s: read as season %d, which is not the one its name gives "
                "- left as it is" % (name, reading.season))
            continue
        show = _show_of(group, name, reading)
        if show is None:
            log('  %s: read as "%s" season %d episode %d, which no catalogue '
                "confirms - left as it is" % (
                    name, reading.show.titles[0], reading.season,
                    reading.episodes[0]))
        elif home and not _is_of(home, show):
            log('  %s: read as "%s", which is not the show of its folder - '
                "left as it is" % (name, show.title))
        else:
            moved += _place(root, group, home, name, reading, show, skips)
    left = len(group.names) - len(readings)
    if left:
        log("  %d file(s) in %s the model could not place - left as they are"
            % (left, os.path.basename(group.folder)))
    return moved


def read_names(root: str, skips) -> int:
    """Every video under ``root`` no rule can read named, where the model
    is sure and a catalogue confirms it. Answers how many were."""
    if not aiepisodes.available() or not (
            os.environ.get("tmdbApiKey") or tvdbclient.available()):
        return 0
    groups = unread(root)
    moved = 0
    with phaselog.Phase(PHASE, groups, log):
        for group in groups:
            try:
                moved += _read_group(root, group, skips)
            except webqueue.NoAnswer as error:
                log("WARNING: %s - the names in %s are left for a later run"
                    % (error, os.path.basename(group.folder)))
    return moved
