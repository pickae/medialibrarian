"""Jellyfin as a provider of a watch history.

It keeps one day for a film, the last it was played on, and takes that day when
it is told of one. Told of none it is given today, which is a stamp and never
passed on.
"""

from __future__ import annotations

from medialib.lib import jellyfinserver
from medialib.lib.mediaserver import MediaServerError
from medialib.lib.syncmediaserver import ServerSync
from medialib.lib.syncproviders import ProviderError
from medialib.lib.watchsync import Can

__all__ = ["JellyfinSync", "open_provider"]


class JellyfinSync(ServerSync):

    server: jellyfinserver.Server

    can = Can(plays="last", copies=True)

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
