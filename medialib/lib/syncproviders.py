"""Who a watch history can be read from and written to, and what every one of
them is asked the same way.

A provider is one entry in :data:`PROVIDERS` and one module, whose ``open``
gives the :class:`SyncProvider` its settings name. What it takes when it is the
target it says in its :class:`~medialib.lib.watchsync.Can`; the planner
(:mod:`medialib.lib.watchsync`) works from that alone, so another provider
changes nothing outside its own module and this table.
"""

from __future__ import annotations

import importlib
from collections.abc import Sequence
from typing import NamedTuple, Protocol

from medialib.lib import clioptions
from medialib.lib.enums import shell_lower
from medialib.lib.watchsync import Can, Change, State

__all__ = ["Outcome", "PROVIDERS", "Provider", "ProviderError", "Side",
           "SyncProvider", "named"]


class ProviderError(Exception):
    """A provider could not be opened, read or written to."""


class Side(NamedTuple):
    """A provider as it was read.

    ``sent`` and ``wanted_sent`` are what it was sent earlier and does not show
    yet: it counts as had, and is not sent again. ``keep`` is what the next read
    is to be given, brought up to date by a write.
    """

    items: list                 # State
    wanted: list                # State, its watchlist
    keep: dict
    whole: bool                 # rather than only what changed since
    sent: Sequence = ()
    wanted_sent: Sequence = ()


class Outcome(NamedTuple):
    """What came of a write, in items: ``done`` on the provider; ``waiting``
    for the user to upload ``files``; ``failed`` and ``left`` each with a
    reason, where ``left`` is no fault: the provider has no place for it."""

    done: int = 0
    waiting: int = 0
    failed: Sequence = ()       # (State, reason)
    left: Sequence = ()         # (State, reason)
    files: Sequence = ()


class SyncProvider(Protocol):
    """What every provider's module answers."""

    can: Can

    # ``kept`` is an earlier read's ``keep``, None on the first one; ``whole``
    # reads everything where a provider could read only what changed.
    def read(self, kept: dict | None, whole: bool = False) -> Side: ...

    # After ``read``: the changes, and the items to put on its watchlist.
    def write(self, changes: Sequence[Change],
              wanted: Sequence[State]) -> Outcome: ...


class Provider(NamedTuple):
    """One provider medialib can sync with, and what the part after ``=`` on
    the command line names for it."""

    name: str
    display: str
    module: str
    which: str

    def open(self, which: str = "", out: str = "") -> SyncProvider:
        """The provider its settings name, for the account ``which``. ``out``
        is where one that takes a file gets it."""
        return importlib.import_module(self.module).open_provider(which, out)


PROVIDERS: dict[str, Provider] = {
    "plex": Provider("plex", "Plex", "medialib.lib.syncplex",
                     "the account's number on the server"),
    "jellyfin": Provider("jellyfin", "Jellyfin", "medialib.lib.syncjellyfin",
                         "a user's name"),
    "letterboxd": Provider("letterboxd", "Letterboxd",
                           "medialib.lib.syncletterboxd",
                           "a data export or an account's name"),
}


def named(text: str) -> tuple[Provider, str]:
    """The provider ``<name>[=<which>]`` names, and its ``which``."""
    name, _, which = text.partition("=")
    name = shell_lower(name.strip())
    if name not in PROVIDERS:
        raise clioptions.UsageError('"%s" is no provider. It is one of %s.' % (
            name, ", ".join(PROVIDERS)))
    return PROVIDERS[name], which.strip()
