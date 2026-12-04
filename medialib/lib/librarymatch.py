"""Holding a media server's library matches to what the files on disk say.

A media server matches untagged folders by guess, and sometimes gets it wrong:
filing a copy of one show or film under another, filing an unrelated folder
under this one, splitting one folder's seasons or files across different items,
or still pointing at a path that was renamed since its last scan.

Everything here is shared between ``ingest-series`` and ``ingest-movies``:
comparing a library path's own title, year and id tag against an ingested
item, locating a file whose folder was renamed beside it, asking the server
to rescan moved folders, and collecting a deduplicated end-of-run warning list
of matches to fix on the server.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from typing import NamedTuple

from medialib.lib import filmmatch, mediaserver, plexnames, titlematch
from medialib.lib.tmdbidentify import NEAR_YEARS

__all__ = [
    "Mismatch",
    "MismatchLog",
    "tag_provider",
    "tags_compatible",
    "title_key_set",
    "names_item",
    "same_folder_dir",
    "folders_on",
    "same_shelf_folder",
    "resolve_moved",
    "ask_rescans",
]


class Mismatch(NamedTuple):
    """One server-side library match problem to report at the end of a run.

    ``kind`` is ``"wrong_match"`` (the server files another item's folder
    under this one), ``"misfiled"`` (the server files this item's folder
    under another), or ``"split_folder"`` (the server splits one folder's
    files across different items).
    """

    kind: str
    folder: str
    server_as: str
    expected: str
    sample: str = ""


class MismatchLog:
    """Library mismatches and moved folders gathered over one comparison run,
    deduplicated by folder so a whole season of episodes produces one cleanup
    line at the end."""

    def __init__(self) -> None:
        self.mismatches: list[Mismatch] = []
        self._seen: set[tuple[str, str, str, str]] = set()
        self.rescans: set[str] = set()

    def record(self, mismatch: Mismatch) -> bool:
        key = (mismatch.kind, os.path.normcase(mismatch.folder),
               mismatch.server_as, mismatch.expected)
        if key in self._seen:
            return False
        self._seen.add(key)
        self.mismatches.append(mismatch)
        return True

    def report(self, display: str, say: Callable[[str], None]) -> None:
        if not self.mismatches:
            return
        say("%s: %d library match(es) to fix on the server:"
            % (display, len(self.mismatches)))
        for item in self.mismatches:
            if item.kind == "wrong_match":
                say('%s:   %s - server files it under %s, but its folder says '
                    '"%s" (left out; fix the match on the server)'
                    % (display, item.folder, item.server_as, item.expected))
            elif item.kind == "misfiled":
                say("%s:   %s - server files it under %s, but its path says "
                    "%s (fix the match on the server)"
                    % (display, item.folder, item.server_as, item.expected))
            elif item.kind == "split_folder":
                say("%s:   %s - server splits this folder across %s (fix the "
                    "match on the server)"
                    % (display, item.folder, item.server_as))


def tag_provider(tag: str) -> str:
    """The catalogue provider of an id tag ("tmdb", "tvdb", "imdb"), or ""."""
    provider, _number = plexnames.id_of(tag)
    return provider


def tags_compatible(tag_a: str, tag_b: str) -> bool:
    """Whether two optional id tags could name the same item: equal when
    canonicalised, or from different providers (or one absent). Two different
    numbers from the same provider contradict each other."""
    if not tag_a or not tag_b:
        return True
    canon_a = plexnames.canonical_id(tag_a)
    canon_b = plexnames.canonical_id(tag_b)
    if canon_a == canon_b:
        return True
    prov_a, prov_b = tag_provider(canon_a), tag_provider(canon_b)
    return not (prov_a and prov_a == prov_b)


def _split_titles(titles: Sequence[str]) -> list[str]:
    parts: list[str] = []
    for title in titles:
        if not title:
            continue
        parts.extend(titlematch.titles_written_together(title) or (title,))
    return parts


def title_key_set(titles: Sequence[str]) -> frozenset[str]:
    """Every ``titlematch`` comparison key across ``titles``, also splitting
    multi-title ("aka") spellings."""
    keys: set[str] = set()
    for part in _split_titles(titles):
        keys.update(titlematch.title_keys(part))
    return frozenset(keys)


def _segment_keys(titles: Sequence[str]) -> frozenset[str]:
    """``titlematch`` keys of each title's leading and trailing subtitle
    segments (the same parts :mod:`medialib.lib.filmmatch` accepts in the same
    year, e.g. "Sandfall" for "Sandfall: Part One")."""
    keys: set[str] = set()
    for part in titles:
        head, _rest = titlematch.leading_segment(part)
        for segment in (head, titlematch.last_segment(part)):
            if segment:
                keys.update(titlematch.title_keys(segment))
    return frozenset(keys)


def names_item(path_title: str, path_year: str, path_tag: str,
               titles: Sequence[str], year: str,
               tags: Sequence[str]) -> bool:
    """Whether a library path's own (title, year, tag) names the item known by
    ``titles``, ``year`` and ``tags``.

    Uses the same rungs as :mod:`medialib.lib.filmmatch` and
    :mod:`medialib.lib.titlematch`:

    * an id tag on the library path settles it whenever ``tags`` knows an id
      from the SAME provider (a tag from another provider falls through);
    * same year (or either year absent): ``titlematch.title_keys`` match;
    * same year: also subtitle segment match (``leading_segment`` /
      ``last_segment``) or ``titlematch.one_slip_apart``;
    * one year apart (:data:`NEAR_YEARS`, festival vs release year): exact
      ``titlematch.normalize_title`` match in the same script.
    """
    if path_tag:
        canon = plexnames.canonical_id(path_tag)
        if canon in tags:
            return True
        provider = tag_provider(canon)
        if provider and any(tag_provider(known) == provider for known in tags):
            return False
    if not path_title:
        return False
    wanted_parts = _split_titles(titles)
    if not wanted_parts:
        return False
    path_parts = _split_titles((path_title,))
    gap = filmmatch.year_gap(year, path_year)
    if gap is not None and gap > NEAR_YEARS:
        return False
    if gap is not None and gap > 0:
        # One year apart: require the exact folded title in the same script
        # (matching filmmatch's near-year rung).
        for p in path_parts:
            p_latin = titlematch.in_latin_script(p)
            p_fold = titlematch.normalize_title(p)
            if not p_fold:
                continue
            for w in wanted_parts:
                if (titlematch.in_latin_script(w) == p_latin
                        and titlematch.normalize_title(w) == p_fold):
                    return True
        return False
    path_keys = title_key_set(path_parts)
    wanted_keys = title_key_set(wanted_parts)
    if path_keys & wanted_keys:
        return True
    if gap == 0:
        if (path_keys & _segment_keys(wanted_parts)) \
                or (wanted_keys & _segment_keys(path_parts)):
            return True
        return any(titlematch.one_slip_apart(p, w)
                   for p in path_parts for w in wanted_parts)
    return False


def same_folder_dir(path_a: str, path_b: str) -> bool:
    """Whether two file paths sit in the same directory."""
    return (os.path.normcase(os.path.dirname(os.path.abspath(path_a)))
            == os.path.normcase(os.path.dirname(os.path.abspath(path_b))))


def folders_on(shelf: str) -> list[str]:
    """Non-hidden subdirectories of ``shelf``, sorted; [] where unreadable."""
    try:
        return sorted(entry.name for entry in os.scandir(shelf)
                      if entry.is_dir() and not entry.name.startswith("."))
    except OSError:
        return []


def same_shelf_folder(old_title: str, old_year: str, old_tag: str,
                      new_title: str, new_year: str, new_tag: str) -> bool:
    """Whether a neighbouring folder on the same shelf could be the renamed
    version of a vanished library folder."""
    if not tags_compatible(old_tag, new_tag):
        return False
    tags = [plexnames.canonical_id(old_tag)] if old_tag else []
    return names_item(new_title, new_year, new_tag, [old_title], old_year, tags)


def resolve_moved(copy, find_moved: Callable[[str], str],
                  rescans: set[str] | None = None,
                  notes: list[str] | None = None):
    """``copy`` with its files where they are now: unchanged while every file
    still exists, else locating each missing file through ``find_moved``.
    Records moved folders into ``rescans`` and human-readable lines into
    ``notes``."""
    if not copy.files or all(os.path.exists(file) for file in copy.files):
        return copy
    moved = [file if os.path.exists(file) else find_moved(file)
             for file in copy.files]
    if not all(moved):
        return copy
    for old, new in zip(copy.files, moved, strict=True):
        if old == new:
            continue
        if rescans is not None:
            rescans.add(os.path.dirname(new))
        if notes is not None:
            notes.append("  the server has not scanned since %s moved to %s "
                         "- compared there" % (old, new))
    return copy._replace(files=tuple(moved))


def ask_rescans(server, display: str, rescans: set[str],
                say: Callable[[str], None],
                folder_for: Callable[[str], str] | None = None) -> None:
    """Ask ``server`` to scan each moved folder again, where it supports it."""
    rescan = getattr(server, "rescan", None)
    targets = sorted({folder_for(path) if folder_for is not None else path
                      for path in rescans})
    for folder in targets:
        if rescan is None:
            say("%s: scan %s again - it has not seen it since it moved"
                % (display, folder))
            continue
        try:
            rescan(folder)
            say("%s: asked to scan %s again" % (display, folder))
        except mediaserver.MediaServerError as error:
            say("%s: could not ask it to scan %s again (%s)"
                % (display, folder, error))
