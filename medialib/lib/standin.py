"""A library's stand-in: a tree of the same names and sizes with nothing in
the files, for a phase that renames and moves to be run on for real while the
library itself is not touched. What came of every file afterwards is what the
phase would do (:meth:`StandIn.changes`) - so a dry run cannot say one thing
and the run it stands for do another.

A phase that has to read what is IN a file asks :func:`source_of` for the one
the stand-in is of, and one that can say why a file goes where it goes leaves
it with :func:`remark`. Both do nothing outside a stand-in.
"""

from __future__ import annotations

import collections
import contextlib
import os
from collections.abc import Iterator
from typing import NamedTuple

from medialib.lib import treewalk

__all__ = ["Change", "StandIn", "build", "source_of", "remark", "is_standing"]

_ACTIVE: StandIn | None = None


class Change(NamedTuple):
    """What became of one file or folder, by its path under the root:
    ``target`` is where it is now, "" for one that was deleted."""

    source: str
    target: str
    remark: str = ""


class StandIn:
    """The stand-in for ``original``, standing at ``root``."""

    def __init__(self, original: str, root: str) -> None:
        self.original = original
        self.root = root
        self._files: dict[int, str] = {}
        self._remarks: dict[int, str] = {}

    @contextlib.contextmanager
    def standing(self) -> Iterator[str]:
        """The root to work on, with :func:`source_of` and :func:`remark`
        about this stand-in for as long as the block runs."""
        global _ACTIVE
        before, _ACTIVE = _ACTIVE, self
        try:
            yield self.root
        finally:
            _ACTIVE = before

    def source_of(self, path: str) -> str:
        """The library's own path of the file now at ``path``."""
        try:
            relative = self._files.get(os.lstat(path).st_ino)
        except OSError:
            return path
        return path if relative is None \
            else os.path.join(self.original, relative)

    def said(self, path: str) -> str:
        """``path`` under the stand-in as a path under the library's root."""
        return os.path.relpath(path, self.root) \
            if path.startswith(self.root + os.sep) else path

    def changes(self) -> list[Change]:
        """Every file that is elsewhere now, or gone, by its old path. A
        folder most of whose files went together to a name of its own is one
        change, written with a slash at its end, and the others of its files
        are changes beside it."""
        now: dict[str, str] = {}
        for parent, _dirs, names in os.walk(self.root):
            for name in names:
                path = os.path.join(parent, name)
                relative = self._files.get(os.lstat(path).st_ino)
                if relative is not None:
                    now[relative] = os.path.relpath(path, self.root)
        remarks = {self._files[number]: text
                   for number, text in self._remarks.items()}
        found = {old: Change(old, now.get(old, ""), remarks.get(old, ""))
                 for old in self._files.values() if now.get(old, "") != old}
        return _folded(found, self._files.values(), now)


def _folded(found: dict[str, Change], every, now: dict[str, str]
            ) -> list[Change]:
    """``found`` with a folder most of whose files went together made one
    change. The rest of its files keep a change of their own, made before it:
    a file that stays where it is keeps its folder from being one."""
    below: dict[str, list[str]] = {}
    for old in every:
        folder = os.path.dirname(old)
        while folder:
            below.setdefault(folder, []).append(old)
            folder = os.path.dirname(folder)
    whole: dict[str, str] = {}
    for folder in sorted(below):
        if any(folder.startswith(done + os.sep) for done in whole):
            continue
        files = below[folder]
        if not all(old in found for old in files):
            continue
        went = collections.Counter(
            now[old][:-len(old) + len(folder)] for old in files
            if now.get(old, "").endswith(old[len(folder):]))
        target, times = went.most_common(1)[0] if went else ("", 0)
        if target and target not in below and times * 2 > len(files) \
                and not target.startswith(folder + os.sep):
            whole[folder] = target
    changes = [Change(folder + os.sep, target + os.sep)
               for folder, target in whole.items()]
    for old, change in found.items():
        folder = next((one for one in whole if old.startswith(one + os.sep)),
                      "")
        if change.remark or not folder \
                or change.target != whole[folder] + old[len(folder):]:
            changes.append(change)
    return sorted(changes)


def build(original: str, scratch: str) -> StandIn:
    """The stand-in of ``original``, made in the folder ``scratch`` under the
    root's own name. What a run is holding out is left out; the inside of a
    disc is there, for its folder to be known by."""
    original = os.path.abspath(original)
    root = os.path.join(scratch, os.path.basename(original) or "root")
    made = StandIn(original, root)
    os.makedirs(root)
    for parent, dirs, names in os.walk(original):
        dirs[:] = sorted(
            name for name in dirs
            if not treewalk.is_held_out(os.path.join(parent, name))
            or treewalk.in_disc_structure(os.path.join(parent, name)))
        relative = os.path.relpath(parent, original)
        here = root if relative == os.curdir else os.path.join(root, relative)
        for name in list(dirs):
            path = os.path.join(parent, name)
            if os.path.islink(path):
                dirs.remove(name)
                names = [*names, name]
            else:
                os.mkdir(os.path.join(here, name))
        for name in names:
            path, copy = os.path.join(parent, name), os.path.join(here, name)
            try:
                if os.path.islink(path):
                    os.symlink(os.readlink(path), copy)
                else:
                    with open(copy, "wb") as handle:
                        handle.truncate(os.path.getsize(path))
            except FileNotFoundError:
                continue
            made._files[os.lstat(copy).st_ino] = os.path.relpath(path, original)
    return made


def source_of(path: str) -> str:
    """The file whose contents ``path`` stands for: itself, but in a
    stand-in."""
    return path if _ACTIVE is None else _ACTIVE.source_of(path)


def is_standing() -> bool:
    """Whether the run is working on a stand-in: a dry run."""
    return _ACTIVE is not None


def remark(path: str, text: str) -> None:
    """``text`` kept as the reason the file now at ``path`` is there."""
    if _ACTIVE is None:
        return
    with contextlib.suppress(OSError):
        number = os.lstat(path).st_ino
        if number in _ACTIVE._files:
            _ACTIVE._remarks[number] = text
