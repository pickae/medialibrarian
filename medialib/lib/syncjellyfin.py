"""Jellyfin as a provider of a watch history.

It keeps the last play of a film and how often it was played, and takes both when
it is told. Told of no day, it may date the film itself, which is a stamp and
never passed on.

It has no watchlist. What a user marks as a favourite and has not watched yet
stands for one.
"""

from __future__ import annotations

from collections.abc import Sequence

from medialib.lib import jellyfinserver
from medialib.lib.mediaserver import MediaServerError
from medialib.lib.syncmediaserver import ServerSync
from medialib.lib.syncproviders import ProviderError, Side
from medialib.lib.watchsync import Can, State, listed

__all__ = ["JellyfinSync", "open_provider"]

# The first version that reads an id in curly brackets.
_READS_PLEX_NAMES = 12


class JellyfinSync(ServerSync):

    server: jellyfinserver.Server

    can = Can(kinds=frozenset({"movie", "episode"}), plays="last", counts=True,
              progress=True, watchlist="all", listed_only=True, copies=True)

    def __init__(self, server: jellyfinserver.Server) -> None:
        super().__init__(server)
        self._items: Sequence[State] = ()

    def read(self, kept: dict | None, whole: bool = False) -> Side:
        side = super().read(kept, whole)
        self._items = side.items
        return side

    def misreads(self) -> str:
        try:
            version = self.server.version()
        except MediaServerError as error:
            raise ProviderError(str(error)) from error
        major = version.partition(".")[0]
        if major.isdigit() and int(major) >= _READS_PLEX_NAMES:
            return ""
        return ("Jellyfin reads ids as Plex has them written from version %d on, "
                "and this is %s" % (_READS_PLEX_NAMES, version or "an unknown one"))

    def _want(self, state: State) -> str:
        found, _missing = listed([state], self._items)
        if not found:
            return "not in the library"
        item = found[0][1]
        self._add(item.show if state.kind == "show" else item.item.key, state)
        return ""

    def account(self) -> str:
        try:
            return self.server.user_id()
        except MediaServerError as error:
            raise ProviderError(str(error)) from error


def open_provider(which: str = "", _out: str = "") -> JellyfinSync:
    server = jellyfinserver.from_environment(which)
    if server is None:
        raise ProviderError("Jellyfin cannot be reached: set jellyfinUrl, "
                            "jellyfinUser and jellyfinApiKey")
    return JellyfinSync(server)
