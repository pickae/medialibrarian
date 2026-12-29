"""Renaming the films and shows under some paths so that another media server
reads them: finding their folders, planning what :mod:`~medialib.lib.servernames`
says of each, and carrying it out.
"""

from __future__ import annotations

import datetime
import os
from collections.abc import Callable, Iterable, Sequence
from typing import NamedTuple

from medialib.lib import filmfolders, plexnames, safety, seriesfolders, treewalk
from medialib.lib.servernames import Layout, Renames

__all__ = ["Folder", "Moved", "plan", "expected", "carry_out", "now_at"]


class Folder(NamedTuple):
    """One folder and what is to be renamed of it. ``beside`` holds the names in
    it that would have to be renamed as well, and are not among the paths."""

    path: str
    renames: Renames
    beside: Sequence = ()


class Moved(NamedTuple):
    """What a run renamed: every file and folder, as (from, to) in the order it
    was done, and the ones that could not be, as (path, why)."""

    done: Sequence
    failed: Sequence


class _Found(NamedTuple):
    films: dict                 # folder: the names a run is limited to, or None
    shows: list


def _is_film_folder(entry: os.DirEntry) -> bool:
    return filmfolders.is_film_folder(entry) \
        or bool(plexnames.untagged_base(entry.name)[1])


def _entry(path: str) -> os.DirEntry | None:
    """``path`` as a listing of the folder it is in gives it."""
    try:
        with os.scandir(os.path.dirname(path)) as listing:
            return next((entry for entry in listing
                         if entry.name == os.path.basename(path)), None)
    except OSError:
        return None


def _outermost(paths: Iterable[str]) -> list[str]:
    """The paths without the ones that lie in another of them."""
    kept: list[str] = []
    for path in sorted(set(map(os.path.abspath, paths))):
        if not any(path.startswith(os.path.join(other, "")) for other in kept):
            kept.append(path)
    return kept


def _find(paths: Iterable[str]) -> _Found:
    found = _Found({}, [])

    def look(entry: os.DirEntry) -> None:
        if not entry.is_dir(follow_symlinks=False) or entry.name.startswith(".") \
                or treewalk.is_held_out(entry.path) or treewalk.is_disc_root(entry.path):
            return
        if seriesfolders.season_of(entry.path) is not None \
                and seriesfolders.videos_in(entry.path):
            return
        if seriesfolders.looks_like_series(entry.path):
            found.shows.append(entry.path)
        elif _is_film_folder(entry):
            found.films[entry.path] = None
        else:
            for inner in _listed(entry.path):
                look(inner)

    for path in _outermost(paths):
        entry = _entry(path)
        if entry is None or os.path.isdir(path):
            if entry is not None:
                look(entry)
            continue
        folder = _entry(os.path.dirname(path))
        if folder is not None and not treewalk.in_disc_structure(path) \
                and not seriesfolders.looks_like_series(folder.path) \
                and _is_film_folder(folder):
            found.films.setdefault(folder.path, set()).add(entry.name)
    return found


def _listed(path: str) -> list[os.DirEntry]:
    try:
        with os.scandir(path) as listing:
            return sorted(listing, key=lambda entry: entry.name)
    except OSError:
        return []


def _split(path: str) -> tuple[list[str], list[str]]:
    """The names of the files and of the folders in ``path``."""
    files, folders = [], []
    for entry in _listed(path):
        if entry.is_dir(follow_symlinks=False):
            folders.append(entry.name)
        elif entry.is_file(follow_symlinks=False):
            files.append(entry.name)
    return files, folders


def _inner(layout: Layout, folders: Sequence[str]) -> tuple[list, list[str]]:
    """The renames of the folders inside one, and what is said of those whose
    new name is taken."""
    renames, notes = [], []
    taken = {name.casefold() for name in folders}
    for name in folders:
        new = layout.inner(name)
        if new == name:
            continue
        if new.casefold() in taken:
            notes.append('"%s" is not read, and "%s" is there already' % (name, new))
            continue
        taken.add(new.casefold())
        renames.append((name, new))
    return renames, notes


def _film(layout: Layout, path: str, only: set | None, editions: bool,
          both: bool) -> Folder:
    files, folders = _split(path)
    own = os.path.basename(path)
    renames = layout.film(own, files, editions, both)
    if only is None:
        inner, notes = _inner(layout, folders)
        return Folder(path, renames._replace(
            files=[*renames.files, *inner], notes=[*renames.notes, *notes]))
    wanted = set(only)
    for name in only:
        if plexnames.is_video_name(name):
            wanted.update(plexnames.sidecar_names(files, name))
    beside = [old for old, _new in renames.files if old not in wanted]
    if renames.folder != own:
        beside.append(own)
    return Folder(path, renames._replace(folder=own, files=[
        (old, new) for old, new in renames.files if old in wanted]), beside)


def _show(layout: Layout, path: str) -> list[Folder]:
    """A show's folder after those of its seasons, so that each is renamed while
    it is still where it was found."""
    result = []
    for place in [*(season for _number, season in seriesfolders.season_folders(path)),
                  path]:
        files, folders = _split(place)
        notes = [said for said in dict.fromkeys(map(layout.episode, files)) if said]
        own = os.path.basename(place)
        inner, taken = _inner(layout, folders)
        result.append(Folder(place, Renames(
            layout.show(own) if place == path else own, inner,
            notes=[*notes, *taken])))
    return result


def plan(paths: Iterable[str], layout: Layout, editions: bool = False,
         both: bool = False) -> list[Folder]:
    """What is to be renamed under ``paths`` for ``layout``, and what there is to
    say of it; of a file, only itself and its sidecars."""
    with treewalk.holding_out_discs():
        found = _find(paths)
        result = [_film(layout, path, only, editions, both)
                  for path, only in found.films.items()]
        for show in found.shows:
            result += _show(layout, show)
    return [folder for folder in result if _steps(folder) or folder.renames.why
            or folder.renames.notes or folder.beside]


def _steps(folder: Folder) -> list[tuple[str, str]]:
    """Every rename of a folder as paths, its own last."""
    steps = [(os.path.join(folder.path, old), os.path.join(folder.path, new))
             for old, new in folder.renames.files]
    if folder.renames.folder != os.path.basename(folder.path):
        steps.append((folder.path, os.path.join(os.path.dirname(folder.path),
                                                folder.renames.folder)))
    return steps


def expected(folders: Iterable[Folder]) -> list[tuple[str, str]]:
    """Every rename of a plan, as paths in the order they are done."""
    return [step for folder in folders for step in _steps(folder)]


def now_at(path: str, renamed: Iterable[tuple[str, str]]) -> str:
    """Where the file that was at ``path`` is after ``renamed``."""
    for old, new in renamed:
        if path == old:
            path = new
        elif path.startswith(os.path.join(old, "")):
            path = new + path[len(old):]
    return path


def carry_out(folders: Iterable[Folder], log_file: Callable[[str], str]) -> Moved:
    """Rename what was planned, and write each rename down as it is made, in the
    file ``log_file`` gives for a name. A folder one of whose files could not be
    renamed keeps its own name."""
    done: list = []
    failed: list = []
    skips = safety.RunSkipLog()
    path = log_file("videoserver-sync-renames-%s.tsv"
                    % datetime.date.today().isoformat())

    def rename(old: str, new: str) -> bool:
        safety.assert_within(os.path.dirname(old), new)
        refused = len(skips.skips)
        if not safety.safe_rename(old, new, skips):
            failed.append((old, '"%s" is there already' % os.path.basename(new)
                           if len(skips.skips) > refused
                           else "it could not be renamed"))
            return False
        done.append((old, new))
        with open(path, "a", encoding="utf-8", errors="surrogateescape") as handle:
            handle.write("%s\t%s\n" % (old, new))
        return True

    for folder in folders:
        steps = _steps(folder)
        own = [step for step in steps if step[0] == folder.path]
        waiting = [step for step in steps if step[0] != folder.path]
        # A name may be free only once the file that has it is renamed itself.
        while waiting:
            free = [step for step in waiting if not os.path.lexists(step[1])
                    or step[0].casefold() == step[1].casefold()]
            for step in free or waiting:
                rename(*step)
            waiting = [step for step in waiting if step not in free] if free else []
        if own and not any(os.path.dirname(old) == folder.path
                           for old, _why in failed):
            rename(*own[0])
    return Moved(done, failed)
