"""Plex as a provider of a watch history.

It is told that a film was watched, and neither when nor how often: it dates the
film to the moment it is told, and leaves no play in its history. So the days it
gives are only the ones its history holds.
"""

from __future__ import annotations

import os

from medialib.lib import plexserver, runlog, tmdbidentify, webqueue
from medialib.lib.syncmediaserver import ServerSync
from medialib.lib.syncproviders import ProviderError, Side
from medialib.lib.watchsync import Can, State

__all__ = ["PlexSync", "open_provider"]


class PlexSync(ServerSync):

    server: plexserver.Server

    can = Can(kinds=frozenset({"movie", "episode"}), plays="none", progress=True,
              watchlist="all", copies=True)

    def __init__(self, server, identify=None) -> None:
        super().__init__(server)
        self._identify = identify
        if server.account != plexserver.OWNER:
            # The library answers for the account the token belongs to.
            self.read_only = ("Plex account %s can only be read: plexToken marks "
                              "and rates films for the server's owner"
                              % server.account)

    def account(self) -> str:
        return "" if self.server.account == plexserver.OWNER \
            else self.server.account

    def read(self, kept: dict | None, whole: bool = False) -> Side:
        side = super().read(kept, whole)
        if not self.read_only:
            return side
        runlog.warn("Plex account %s: only the plays in the server's history are "
                    "its own. What it marked as watched, its ratings and its "
                    "watchlist cannot be read" % self.server.account)
        return side._replace(wanted=[], items=[
            state._replace(watched=bool(state.dates), rating=0, times=0,
                           position=0)
            for state in side.items])

    def _want(self, state: State) -> str:
        """Plex names a film on the watchlist by its own catalogue's id, found
        by the film's TMDb or IMDb id. A film without either is named by TMDb
        first, where a key for it is set."""
        film = state.film
        if state.kind == "movie" and not (film.tmdb or film.imdb) \
                and self._identify is not None:
            try:
                match = self._identify(film.title, film.year)
            except webqueue.NoAnswer as error:
                raise plexserver.PlexError(str(error)) from error
            state = state._replace(film=film._replace(tmdb=match.tmdb,
                                                      imdb=match.imdb))
        return super()._want(state)


def open_provider(which: str = "", _out: str = "") -> PlexSync:
    if which and not which.isdigit():
        raise ProviderError("a Plex account is named by its number on the "
                            'server, not "%s"' % which)
    server = plexserver.from_environment(which)
    if server is None:
        raise ProviderError("Plex cannot be reached: set plexUrl and plexToken")
    return PlexSync(server, tmdbidentify.identify
                    if os.environ.get("tmdbApiKey", "") else None)
