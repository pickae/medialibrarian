"""Every entry at or below a directory, in find's own order.

Its own module because more than one caller asks this question, and one
definition of a rule beats several that agree today.
"""

import contextlib
import os
from collections.abc import Iterable, Iterator

__all__ = ["entries_below", "holding_out", "holding_out_discs", "is_disc_root",
           "in_disc_structure", "is_held_out", "mirror_folders"]

# The folders a run has said no walk of it is to go into - ingest-movies'
# shows, which are ingest-series' to ingest - as normalised absolute paths.
_HELD_OUT: frozenset = frozenset()

# Whether every walk that asks is also to pass over the inside of a disc
# folder - a DVD's VIDEO_TS, a Blu-ray's BDMV and what stands beside them -
# which is ripped as a whole and kept as it is: its VOBs are not films to
# remux, its small ones not samples to delete, its upper-case names not
# extensions to lower.
_HOLD_DISCS = False

# The folders that make a folder a disc, and those that only stand beside
# them on one.
_DISC_STRUCTURE = frozenset({"bdmv", "video_ts"})
_DISC_SIDE = frozenset({"audio_ts", "certificate", "aacs"})


def _normal(path: str) -> str:
    return os.path.normcase(os.path.abspath(path))


@contextlib.contextmanager
def holding_out(paths: Iterable[str]):
    """For as long as the block runs, every walk that asks
    :func:`is_held_out` - :func:`entries_below` among them - passes over
    ``paths`` and everything below them."""
    global _HELD_OUT
    before = _HELD_OUT
    _HELD_OUT = before | frozenset(_normal(path) for path in paths)
    try:
        yield
    finally:
        _HELD_OUT = before


@contextlib.contextmanager
def holding_out_discs():
    """For as long as the block runs, every walk that asks
    :func:`is_held_out` passes over the inside of a disc folder
    (:func:`in_disc_structure`)."""
    global _HOLD_DISCS
    before = _HOLD_DISCS
    _HOLD_DISCS = True
    try:
        yield
    finally:
        _HOLD_DISCS = before


def is_disc_root(path: str) -> bool:
    """Whether ``path`` is a disc's folder: it holds a BDMV or a VIDEO_TS
    folder, in any case."""
    try:
        names = os.listdir(path)
    except OSError:
        return False
    return any(name.casefold() in _DISC_STRUCTURE
               and os.path.isdir(os.path.join(path, name)) for name in names)


def in_disc_structure(path: str) -> bool:
    """Whether ``path`` is, or is inside, a disc's own structure: a BDMV or
    VIDEO_TS folder, or the AUDIO_TS, CERTIFICATE or AACS folder beside
    one. The disc's folder itself is not: the rip of it is put there."""
    parts = os.path.abspath(path).split(os.sep)
    for index in range(1, len(parts)):
        folded = parts[index].casefold()
        if folded in _DISC_STRUCTURE:
            return True
        parent = os.sep.join(parts[:index]) or os.sep
        if folded in _DISC_SIDE and is_disc_root(parent):
            return True
    return False


def is_held_out(path: str) -> bool:
    """Whether ``path`` is, or is below, a folder a run is holding out."""
    if _HOLD_DISCS and in_disc_structure(path):
        return True
    if not _HELD_OUT:
        return False
    normal = _normal(path)
    return any(normal == held or normal.startswith(held + os.sep)
               for held in _HELD_OUT)


def entries_below(top: str) -> Iterator[os.DirEntry]:
    """Every entry under ``top`` - files, folders, links and the rest - the way
    ``find <top> -mindepth 1`` lists them.

    The order is the filesystem's: each directory's entries in readdir order,
    a subdirectory descended into at once, where it stands rather than after
    its siblings. A link is yielded but never followed. A folder that cannot be
    listed - lost+found on an ext4 drive is root's alone - is yielded and
    passed over: it holds nothing the caller could act on, and one unreadable
    corner must not end the walk of a whole drive.

    Each directory is listed in full before its entries are yielded, so a
    caller may remove an entry it was just handed. Iterative rather than
    recursive, because the depth of a tree - an unpacked archive's above all -
    is not something this can assume anything about.
    """
    def listing(path: str) -> Iterator[os.DirEntry]:
        try:
            return iter(list(os.scandir(path)))
        except OSError:
            return iter(())

    pending = [listing(top)]
    while pending:
        entry = next(pending[-1], None)
        if entry is None:
            pending.pop()
            continue
        if (_HELD_OUT or _HOLD_DISCS) and is_held_out(entry.path):
            continue
        yield entry
        if entry.is_dir(follow_symlinks=False):
            pending.append(listing(entry.path))


def mirror_folders(input_dir: str, output_dir: str) -> None:
    """The input's sub-folder structure, made again under the output, so the two
    trees line up folder for folder."""
    for parent, _dirs, _files in os.walk(input_dir):
        relative = os.path.relpath(parent, input_dir)
        target = output_dir if relative == "." else os.path.join(output_dir, relative)
        os.makedirs(target, exist_ok=True)
