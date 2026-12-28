"""A media server as a provider of a watch history, on top of its client
(:class:`~medialib.lib.mediaserver.MediaServer`)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

from medialib.lib import mediaserver
from medialib.lib.mediaserver import MediaServerError, Movie
from medialib.lib.syncproviders import Outcome, ProviderError, Side
from medialib.lib.watchsync import Can, Change, State

__all__ = ["ServerSync"]


class ServerSync:
    """The films of one server. A server without a watchlist says so in its
    :class:`Can` and is never given one."""

    can = Can(copies=True)
    read_only = ""

    def __init__(self, server: mediaserver.MediaServer) -> None:
        self.server = server
        self._keep: dict = {}

    def account(self) -> str:
        return ""

    def read(self, kept: dict | None, whole: bool = False) -> Side:
        try:
            library = self.server.library(kept, whole)
        except MediaServerError as error:
            raise ProviderError(str(error)) from error
        self._keep = library.cache
        items = [_state(movie) for movie in library.movies]
        wanted = [State(entry, entry.film) for entry in library.watchlist]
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
        if change.watched or change.last:
            day = change.last[:10]
            stamp = self.server.mark_played(movie, day)
            if day and stamp == day:
                # A real play, and no stamp: it may be told to others.
                movie = movie._replace(film=movie.film._replace(
                    dates=tuple(sorted({*movie.film.dates, day}))))
                stamp = ""
            movie = movie._replace(played=True)
            mediaserver.updated(self._keep, movie, stamp)
        if change.rating:
            self.server.rate(movie, change.rating)
            mediaserver.updated(self._keep, movie._replace(
                film=movie.film._replace(rating=change.rating)))

    def _want(self, state: State) -> str:
        """Put a film on the watchlist: "" when it is, or why it has no place
        there."""
        key = self.server.catalogue_key(state.film)
        if not key:
            return "not in the server's catalogue"
        self.server.add_to_watchlist(key)
        self._keep.setdefault("watchlist", []).insert(0, dict(
            mediaserver.packed_film(state.film), key=key))
        return ""


def _state(movie: Movie) -> State:
    film = movie.film
    return State(movie, film, movie.played, tuple(film.dates), film.rating,
                 library=movie.section)
