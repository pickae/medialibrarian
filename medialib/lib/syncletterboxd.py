"""Letterboxd as a provider of a watch history.

It is read from a data export or an account's feed, and takes nothing but a
file the user uploads (:mod:`medialib.lib.letterboxd`). So what it is told is
"waiting" and not done, and it is remembered until Letterboxd is seen to have
it: until then it counts as had, and is not told again.

Films only. Letterboxd keeps no returning shows, its importer can take a show
for a film of a similar name, and TMDb numbers films and shows separately, so
the id of a show can name an unrelated film.
"""

from __future__ import annotations

import datetime
import os
import zipfile
from collections.abc import Sequence

from medialib.lib import letterboxd, runlog
from medialib.lib.filmmatch import Film
from medialib.lib.letterboxd import Row
from medialib.lib.syncproviders import Outcome, ProviderError, Side
from medialib.lib.watchsync import Can, Change, State, merged, plain

__all__ = ["LetterboxdSync", "open_provider"]


class LetterboxdSync:

    can = Can(marks=True, plays="all", creates=True, watchlist="films")
    read_only = ""

    def __init__(self, which: str = "", out: str = "", today: str = "") -> None:
        self._which = which
        self._out = out
        self._today = today or datetime.date.today().isoformat()
        self._state = letterboxd.State([], [])
        self._keep: dict = {}

    def account(self) -> str:
        return ""

    def read(self, kept: dict | None, _whole: bool = False) -> Side:
        known = letterboxd.unpacked(kept) if kept else letterboxd.State([], [])
        films, made, watchlist = self._asked(known)
        waiting, again = letterboxd.settle_pending(known.pending, films, made)
        wanted, wanted_again = letterboxd.settle_wanted(known.wanted, watchlist,
                                                        films, made)
        for what, still, offered in (("", waiting, again),
                                     ("watchlist ", wanted, wanted_again)):
            if offered:
                runlog.warn("Letterboxd: %d %srow(s) written before this export was "
                            "made are not in it, and are offered again"
                            % (len(offered), what))
            if still:
                runlog.log("Letterboxd: %d %srow(s) written earlier are not there "
                           "yet, and are not written again" % (len(still), what))
        self._state = letterboxd.State(films, waiting, watchlist, wanted)
        self._keep.update(letterboxd.packed(self._state))
        return Side([_state(film) for film in films],
                    [State(film, film) for film in watchlist],
                    self._keep, bool(made), sent=_sent(waiting),
                    wanted_sent=[State(None, row.film) for row in wanted])

    def _asked(self, known: letterboxd.State) -> tuple:
        """What Letterboxd has: its films, the day an export of it was made, ""
        without one, and its watchlist.

        An export is the whole of it and replaces what was known. A feed holds
        the latest entries, added to what was known, and no watchlist. Neither
        given, what is known stands."""
        if self._which.lower().endswith(".zip") or os.path.isfile(self._which):
            try:
                export = letterboxd.read_export(self._which)
            except (OSError, ValueError, zipfile.BadZipFile) as error:
                raise ProviderError(str(error)) from error
            return (letterboxd.with_ids_of(export.films, known.films), export.made,
                    letterboxd.with_ids_of(export.watchlist, known.watchlist))
        if not known.films:
            # With the feed alone, everything older would look new.
            raise ProviderError(
                "nothing is known about Letterboxd yet: the first run needs a "
                "data export (Settings > Data > Export)")
        if not self._which:
            return known.films, "", known.watchlist
        try:
            feed = letterboxd.read_feed(self._which)
        except OSError as error:
            raise ProviderError(str(error)) from error
        return letterboxd.merge(known.films, feed), "", known.watchlist

    def write(self, changes: Sequence[Change],
              wanted: Sequence[State]) -> Outcome:
        rows = [row._replace(sent=self._today)
                for change in changes for row in _rows(change)]
        wishes = [plain(state.film) for state in wanted]
        files = []
        try:
            if rows:
                path = _unused(self._out)
                letterboxd.write_import(path, rows)
                files.append((path, "upload it at https://letterboxd.com/import/"))
            if wishes:
                path = _unused("-watchlist".join(os.path.splitext(self._out)))
                letterboxd.write_watchlist(path, wishes)
                files.append((path, "upload it with the import on your Letterboxd "
                                    "watchlist page"))
        except OSError as error:
            raise ProviderError(str(error)) from error
        self._state = self._state._replace(
            pending=self._state.pending + rows,
            wanted=[*self._state.wanted,
                    *(Row(film, sent=self._today) for film in wishes)])
        self._keep.update(letterboxd.packed(self._state))
        return Outcome(waiting=len(changes) + len(wishes), files=files)


def _unused(path: str) -> str:
    """``path``, or the next free name like it: a file already there may hold
    rows nobody has uploaded yet."""
    base, ending = os.path.splitext(path)
    count = 1
    while os.path.lexists(path):
        count += 1
        path = "%s-%d%s" % (base, count, ending)
    return path


def _state(film: Film) -> State:
    return State(film, film, True, tuple(film.dates), film.rating)


def _sent(rows: Sequence[Row]) -> list:
    """The rows that were sent and are not on Letterboxd yet, by film."""
    by_film: dict[Film, list] = {}
    for row in rows:
        by_film.setdefault(plain(row.film), []).append(
            State(None, plain(row.film), True, (row.date,) if row.date else (),
                  row.rating))
    return [merged(states) for states in by_film.values()]


def _rows(change: Change) -> list:
    """A change as lines of an import: one for every day, the last of them with
    the rating, or one with no day. A day is a rewatch where the film was
    watched, or logged as watched, before it."""
    film = plain(change.source.film)
    had = change.target
    known = set(had.dates if had else ())
    if had is not None and had.film.logged:
        known.add(had.film.logged)
    days = sorted(change.dates)
    earliest = min(known | set(days), default="")
    rows = [Row(film, day, rewatch=earliest < day) for day in days]
    if not rows:
        return [Row(film, rating=change.rating)]
    rows[-1] = rows[-1]._replace(rating=change.rating)
    return rows


def open_provider(which: str = "", out: str = "") -> LetterboxdSync:
    return LetterboxdSync(which, out)
