"""A media server as a provider of a watch history, on top of its client
(:class:`~medialib.lib.mediaserver.MediaServer`)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

from medialib.lib import mediaserver
from medialib.lib.mediaserver import MediaServerError, Movie, Told, Wanted
from medialib.lib.syncproviders import Outcome, ProviderError, Side
from medialib.lib.watchsync import Can, Change, State, local_day

__all__ = ["ServerSync"]


class ServerSync:
    """The films and episodes of one server."""

    can = Can(copies=True)
    read_only = ""

    def __init__(self, server: mediaserver.MediaServer) -> None:
        self.server = server
        self._keep: dict = {}
        self._places: dict = {}

    def account(self) -> str:
        return ""

    def misreads(self) -> str:
        return ""

    def rescan(self, folder: str) -> None:
        try:
            self.server.rescan(folder)
        except MediaServerError as error:
            raise ProviderError(str(error)) from error

    def read(self, kept: dict | None, whole: bool = False) -> Side:
        try:
            library = self.server.library(kept, whole)
        except MediaServerError as error:
            raise ProviderError(str(error)) from error
        self._keep = library.cache
        self._places = mediaserver.placed(self._keep)
        items = [_state(movie) for movie in library.movies]
        wanted = [State(entry, entry.film, kind=entry.kind,
                        show_ids=entry.show_ids) for entry in library.watchlist]
        return Side(items, wanted, self._keep, library.whole, copy=True)

    def write(self, changes: Sequence[Change],
              wanted: Sequence[State]) -> Outcome:
        """One change after another. One that fails is said and not fatal: a film
        removed since the library was last read whole cannot be marked, and the
        rest still can."""
        done, failed, left = 0, [], []
        for change in changes:
            if change.target is None:
                continue
            try:
                self._tell(change, cast(Movie, change.target.item))
                done += 1
            except MediaServerError as error:
                failed.append((change.target, str(error)))
        for state in wanted:
            try:
                reason = self._want(state)
            except MediaServerError as error:
                failed.append((state, str(error)))
                continue
            if reason:
                left.append((state, reason))
            else:
                done += 1
        return Outcome(done, 0, failed, left)

    def _tell(self, change: Change, movie: Movie) -> None:
        told = Told(change.watched or bool(change.last), change.last,
                    change.times, change.position, change.rating)
        stamp = self.server.tell(movie, told)
        film = movie.film
        if told.last:
            # A real play, and no stamp: it may be told to others.
            film = film._replace(dates=tuple(sorted(
                {*film.dates, local_day(told.last)})))
        if told.rating:
            film = film._replace(rating=told.rating)
        movie = movie._replace(
            film=film, played=movie.played or told.played,
            last=max(movie.last, told.last) if "T" in told.last else movie.last,
            times=max(movie.times, told.times, told.played),
            position=0 if told.played else told.position or movie.position)
        mediaserver.updated(self._keep, movie, stamp, self._places)

    def _want(self, state: State) -> str:
        """Put a film or show on the watchlist: "" when it is, or why it has no
        place there."""
        key = self.server.catalogue_key(state.film, state.kind, state.show_ids)
        if not key:
            return "not in the server's catalogue"
        self._add(key, state)
        return ""

    def _add(self, key: str, state: State) -> None:
        self.server.add_to_watchlist(key)
        self._keep.setdefault("watchlist", []).insert(0, mediaserver.packed_wanted(
            Wanted(key, state.film, state.kind, state.show_ids)))


def _state(movie: Movie) -> State:
    film = movie.film
    return State(movie, film, movie.played, tuple(film.dates), film.rating,
                 movie.kind, movie.at, movie.show, movie.show_ids, movie.edition,
                 movie.section, movie.files, movie.last, movie.times,
                 movie.position)
