"""A record of the films a heavy phase has finished, kept across runs.

One film per line - its key (:func:`plexnames.id_key`), a tab, the path it
was finished under (there for whoever reads the file, never read back), and
the scope it was finished for: the comma list of codes the run was told to
do, in the language table's order - so a film is known by its id wherever it
has since been moved and however its title has since been spelled, and for
what an earlier run got through. A line written before the scope was
recorded has none, and holds no code; a film is done for a
run only when its recorded scope holds every code the run wants, so a code
added to the list later is fetched for the film once, and never again. A
film with no id tag is never recorded, and so never skipped. Deleting a
line, or the file, has the film or every film done again.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Iterable

from medialib.lib import languages, plexnames, redo, safety


def _ordered(codes: set | tuple) -> tuple:
    """``codes`` in :data:`languages.NAMED`'s order, any other code after them."""
    order = {code: index for index, code in enumerate(languages.NAMED)}
    return tuple(sorted(set(codes),
                        key=lambda code: (order.get(code, len(order)), code)))


class DoneLog:
    """The films recorded in ``path``, and the means to record one more.

    Each film is appended as soon as it is finished rather than at the end of
    the run, so a run that is stopped keeps every film it got through. A film
    is recorded for the codes its run was told to do, and a later run is told
    off for a film only when that film's recorded scope holds every code the
    later run wants.
    """

    def __init__(self, path: str, key=None) -> None:
        self.path = path
        # What a file is known by: a film's id key, or the key another
        # command's files carry (ingest-series' episodes, seriesnames.series_key).
        self._key = key or plexnames.id_key
        self._lock = threading.Lock()
        self._scope: dict = {}
        self._lines: list = []
        self._line: dict = {}
        try:
            with open(path, encoding="utf-8") as handle:
                self._lines = handle.readlines()
        except FileNotFoundError:
            pass
        for index, line in enumerate(self._lines):
            fields = line.rstrip("\n").split("\t")
            key = fields[0].strip()
            if not key or key.startswith("#"):
                continue
            codes = fields[2].strip() if len(fields) > 2 else ""
            self._scope[key] = frozenset(codes.split(",")) if codes else frozenset()
            self._line[key] = index

    def __len__(self) -> int:
        return len(self._scope)

    def has(self, movie: str, wanted: tuple = ()) -> bool:
        """Is ``movie`` recorded as done for every code in ``wanted`` - the
        codes a run wants, ``()`` for one that wants none in particular?"""
        key = self._key(movie)
        if not key:
            return False
        with self._lock:
            if key not in self._scope:
                return False
            return set(wanted) <= self._scope[key]

    def add(self, movie: str, codes: tuple = ()) -> bool:
        """Record ``movie`` as done for ``codes``, and say whether it could
        be: a film with no id tag cannot. A film already recorded is
        rewritten only when this run got through more than its line says -
        its line then carries the wider scope, in place."""
        key = self._key(movie)
        if not key:
            return False
        with self._lock:
            scope = self._scope.get(key, frozenset()) | set(codes)
            if key in self._line:
                if set(codes) <= self._scope[key]:
                    return True
                self._lines[self._line[key]] = (
                    "%s\t%s\t%s\n" % (key, movie, ",".join(_ordered(scope))))
                self._scope[key] = scope
                self._write()
                return True
            if codes:
                line = "%s\t%s\t%s\n" % (key, movie, ",".join(_ordered(codes)))
            else:
                line = "%s\t%s\n" % (key, movie)
            self._lines.append(line)
            self._line[key] = len(self._lines) - 1
            self._scope[key] = scope
            self._write()
            return True

    def _write(self) -> None:
        """The lines back to the file, one film per line as read."""
        safety.write_text(self.path, "".join(self._lines))


class RedoneLog(DoneLog):
    """The record under -R: a film is done only when it was done again, by
    this run's stopped forerunner, and one done in this run is recorded for
    ``again`` too, as ``part``, by its key."""

    def __init__(self, path: str, key=None, *, again: redo.Redo,
                 part: str) -> None:
        super().__init__(path, key)
        self._again = again
        self._part = part

    def _item(self, movie: str) -> str:
        return os.sep + self._key(movie)

    def announce(self, movies: Iterable[str], codes: tuple = ()) -> None:
        """Say how many of ``movies`` an earlier run had done."""
        if self._again.wants(self._part):
            self._again.announce(self._part, [
                self._item(movie) for movie in movies
                if DoneLog.has(self, movie, codes)])

    def has(self, movie: str, wanted: tuple = ()) -> bool:
        return super().has(movie, wanted) \
            and not self._again.again(self._part, self._item(movie))

    def add(self, movie: str, codes: tuple = ()) -> bool:
        added = super().add(movie, codes)
        if added:
            self._again.done(self._part, self._item(movie))
        return added
