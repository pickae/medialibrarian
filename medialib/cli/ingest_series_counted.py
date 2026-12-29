"""ingest-series' counted episodes: a library kept by hand names its files
with a bare number - ``1/01 - Title.mkv``, ``301 Title.mkv``,
``Show - 01.mkv`` - and its seasons with whatever suits it. Every such name
is given the episode token the servers read, and every such folder the name of
its season, so that all later phases find an ordinary show.

One number says nothing; a run of them does. A folder is read only where
nearly all of its videos carry a number of their own in the same place
(:func:`medialib.lib.episodes.numbered_run`), and what stays unclear stays as
it is: a count that does not begin at the beginning, specials (whose numbers
no two catalogues agree on), and a file whose number another already has.
"""

from __future__ import annotations

import os
import re

from medialib.cli import ingest_movies as movies
from medialib.cli import ingest_series as rules
from medialib.lib import (
    episodes,
    plexnames,
    seriesfolders,
    seriesnames,
    treewalk,
)
from medialib.lib.runlog import log

__all__ = ["name_counted"]

_LEADING = re.compile(r"^([0-9]{1,2})(?![0-9])")
# "R1", "V2": a release's own name for a season.
_LETTERED = re.compile(r"^[A-Za-z][ ._-]?([0-9]{1,2})$")
# How far into its show a count may begin and still be one from the start.
_LATEST_START = 3


def _folders_in(path: str) -> list[str]:
    """The folders directly in ``path`` that may be a season or a show."""
    return [os.path.join(path, name) for name in sorted(movies._names_in(path))
            if not name.startswith(".")
            and os.path.isdir(os.path.join(path, name))
            and not plexnames.is_bonus_folder_name(name)
            and not treewalk.is_held_out(os.path.join(path, name))]


def _run_in(folder: str) -> dict:
    return episodes.numbered_run([
        name for name in seriesfolders.videos_in(folder)
        if not seriesnames.is_inline_extra(name)
        and not episodes.has_episode_token(name)
        and episodes.date_of(name) is None])


def _own_season(folder: str, title: str) -> int | None:
    """The one season every episode in ``folder`` says it is of, where they
    are episodes of the show called ``title``."""
    videos = seriesfolders.videos_in(folder)
    seasons = {found[0][0] for name in videos
               for found in [episodes.episodes_of(name)] if found}
    if len(videos) < 2 or len(seasons) != 1 or not all(
            episodes.has_episode_token(name) for name in videos):
        return None
    for name in videos:
        theirs = "" if rules.names_no_show(name) \
            else rules.show_title_of(name)[0]
        if theirs and not rules.is_part_of(theirs, title,
                                           os.path.basename(folder)):
            return None
    return seasons.pop()


def _season_of(folder: str, run: dict, title: str) -> int | None:
    """The season a folder holds, by its name and by what is in it."""
    season = seriesfolders.season_of(folder)
    if season is not None:
        return season
    name = os.path.basename(folder)
    match = _LEADING.match(name)
    if match and run:
        season = int(match.group(1))
        if name.strip() == match.group(1) or _by_hundreds(run, season):
            return season
    match = _LETTERED.match(name.strip())
    if match and run:
        return int(match.group(1))
    return _own_season(folder, title)


def _by_hundreds(run: dict, season: int) -> bool:
    """Whether a season's numbers are written with it: 301, 302, ..."""
    return season > 0 and all(number // 100 == season and number % 100
                              for _span, number in run.values())


def _offsets(runs: dict) -> dict:
    """What each season's numbers are counted from: its hundred, the end of
    the season before where the show is counted straight through, else 0.
    ``runs`` is {season: run}; a season whose count begins nowhere clear is
    left out."""
    found: dict = {}
    held = {season: sorted(number for _span, number in run.values())
            for season, run in runs.items()}
    ordered = sorted(season for season in held if season > 0)
    through = len(ordered) > 1 and ordered[0] == 1 and all(
        held[season][0] == held[season - 1][-1] + 1
        for season in ordered[1:] if season - 1 in held) \
        and ordered == list(range(1, len(ordered) + 1))
    for season in ordered:
        if _by_hundreds(runs[season], season):
            found[season] = season * 100
        elif through and season > 1:
            found[season] = held[season - 1][-1]
        elif held[season][0] <= _LATEST_START:
            found[season] = 0
    return found


def _write_tokens(folder: str, season: int, run: dict, offset: int,
                  skips) -> int:
    """The token written where each file's number stands; its sidecars
    follow."""
    taken = {number for name in seriesfolders.videos_in(folder)
             for theirs, number in episodes.episodes_of(name)
             if theirs == season}
    named = 0
    for name, (span, counted) in run.items():
        number = counted - offset
        if number < 1 or number in taken:
            continue
        token = episodes.write_episode_token(season, [number],
                                             seriesnames.style().token)
        wanted = name[:span[0]] + token + name[span[1]:]
        names = sorted(movies._names_in(folder))
        if not rules._move(os.path.join(folder, name),
                           os.path.join(folder, wanted), skips):
            continue
        named += 1
        for rename in rules._sidecar_renames(
                folder, names, os.path.splitext(name)[0],
                os.path.splitext(wanted)[0], name):
            rules._move(rename.source, rename.target, skips)
    return named


def _name_show(show: str, skips, titled: bool = False) -> int:
    """One folder's counted seasons, or the count loose in it. With
    ``titled``, only files that name their show: the folder is a part of
    another."""
    title = rules.show_title_of(os.path.basename(show))[0]
    folders = _folders_in(show)
    seasons: dict = {}
    for folder in folders:
        run = _run_in(folder)
        season = _season_of(folder, run, title)
        if season is not None:
            seasons.setdefault(season, []).append((folder, run))
    named = 0
    runs = {season: found[0][1] for season, found in seasons.items()
            if len(found) == 1 and found[0][1]}
    offsets = _offsets(runs)
    for season, found in seasons.items():
        if len(found) > 1:
            continue
        folder, run = found[0]
        if run and season in offsets:
            named += _write_tokens(folder, season, run, offsets[season], skips)
        elif run:
            log("  %s: numbered, but not from its season's first episode - "
                "left as it is" % os.path.relpath(folder, os.path.dirname(show)))
        wanted = seriesnames.season_folder_name(season)
        if os.path.basename(folder) != wanted \
                and (offsets.get(season) is not None or not run):
            rules._rename_folder(folder, os.path.join(show, wanted), skips)
    if not seasons:
        run = _run_in(show)
        if titled:
            run = {name: found for name, found in run.items()
                   if any(letter.isalpha() for letter in name[:found[0][0]])}
        if run and _offsets({1: run}):
            named += _write_tokens(show, 1, run, 0, skips)
        elif run:
            log("  %s: numbered, but not from a first episode - left as it is"
                % os.path.basename(show))
    return named


def name_counted(root: str, skips) -> int:
    """Every counted episode under ``root`` given its token, and every
    season folder known by what it holds its name. Answers how many episodes
    were named."""
    if rules.is_one_show(root):
        return _name_show(root, skips)
    named = 0
    for folder in _folders_in(root):
        named += _name_show(folder, skips)
        # A collection's shows, or one kept inside another's folder.
        for inner in _folders_in(folder):
            if seriesfolders.season_of(inner) is None:
                named += _name_show(
                    inner, skips,
                    titled=seriesfolders.looks_like_series(folder))
    return named
