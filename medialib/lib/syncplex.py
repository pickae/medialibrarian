"""Plex as a provider of a watch history.

It is told that a film was watched and never when: it dates the film to the
moment it is told, and leaves no play in its history. So the days it gives are
only the ones its history holds.
"""

from __future__ import annotations

import os

from medialib.lib import plexserver, tmdbidentify, webqueue
from medialib.lib.syncmediaserver import ServerSync
from medialib.lib.syncproviders import ProviderError
from medialib.lib.watchsync import Can, State

__all__ = ["PlexSync", "open_provider"]


class PlexSync(ServerSync):

    can = Can(plays="none", watchlist="films", copies=True)

    def __init__(self, server, identify=None) -> None:
        super().__init__(server)
        self._identify = identify

    def _want(self, state: State) -> str:
        """Plex names a film on the watchlist by its own catalogue's id, found
        by the film's TMDb or IMDb id. A film without either is named by TMDb
        first, where a key for it is set."""
        film = state.film
        if not (film.tmdb or film.imdb) and self._identify is not None:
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
