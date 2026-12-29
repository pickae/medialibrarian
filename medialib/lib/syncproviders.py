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

from medialib.lib import clioptions, servernames
from medialib.lib.enums import shell_lower
from medialib.lib.watchsync import Can, Change, State

__all__ = ["FileProvider", "Outcome", "PROVIDERS", "Provider", "ProviderError", "Side",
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
    # ``keep`` holds nothing but a copy of what was read, so that a run that
    # changes nothing may store it.
    copy: bool = False
    sent: Sequence = ()
    wanted_sent: Sequence = ()


class Outcome(NamedTuple):
    """What came of a write, in items: ``done`` on the provider; ``waiting``
    for the user to do something with ``files``, which is said with each;
    ``failed`` and ``left`` each with a reason, where ``left`` is no fault: the
    provider has no place for it."""

    done: int = 0
    waiting: int = 0
    failed: Sequence = ()       # (State, reason)
    left: Sequence = ()         # (State, reason)
    files: Sequence = ()        # (path, what is to be done with it)


class SyncProvider(Protocol):
    """What every provider's module answers."""

    can: Can
    # Why nothing can be written to it as it was opened, "" where it can be.
    read_only: str

    # Which account this is, as what is remembered of it is filed under: the same
    # one whichever way it was named. "" where a provider has only one.
    def account(self) -> str: ...

    # ``kept`` is an earlier read's ``keep``, None on the first one; ``whole``
    # reads everything where a provider could read only what changed.
    def read(self, kept: dict | None, whole: bool = False) -> Side: ...

    # After ``read``: the changes, and the items to put on its watchlist.
    def write(self, changes: Sequence[Change],
              wanted: Sequence[State]) -> Outcome: ...


class FileProvider(SyncProvider, Protocol):
    """What one that keeps files answers as well."""

    # Why files renamed as its ``layout`` has them would not be read, "" where
    # they would.
    def misreads(self) -> str: ...

    # Have it look at a folder again whose files were renamed.
    def rescan(self, folder: str) -> None: ...


class Provider(NamedTuple):
    """One provider medialib can sync with, and what the part after ``=`` on
    the command line names for it."""

    name: str
    display: str
    module: str
    which: str
    # ``which`` names an account, and can be left out for the one the settings
    # name. Otherwise it is where the provider is read from, and a source needs it.
    accounts: bool = True
    # Two of its accounts can be synced with each other.
    twice: bool = False
    # It lists films by title and year alone, so a language model may suggest
    # which film is meant where that does not settle it.
    titles_only: bool = False
    # It says which files its items are, so a run can be limited to some of them.
    files: bool = False
    # How the files are to be named for it to read them, where it reads any.
    layout: servernames.Layout | None = None

    def open(self, which: str = "", out: str = "") -> SyncProvider:
        """The provider its settings name, for the account ``which``. ``out``
        is where one that takes a file gets it."""
        return importlib.import_module(self.module).open_provider(which, out)


PROVIDERS: dict[str, Provider] = {
    "plex": Provider("plex", "Plex", "medialib.lib.syncplex",
                     "the account's number on the server", files=True,
                     layout=servernames.PLEX),
    "jellyfin": Provider("jellyfin", "Jellyfin", "medialib.lib.syncjellyfin",
                         "a user's name", twice=True, files=True,
                         layout=servernames.JELLYFIN),
    "letterboxd": Provider("letterboxd", "Letterboxd",
                           "medialib.lib.syncletterboxd",
                           "a data export or an account's name",
                           accounts=False, titles_only=True),
    "trakt": Provider("trakt", "Trakt", "medialib.lib.synctrakt",
                      "an account's name"),
}


def named(text: str) -> tuple[Provider, str]:
    """The provider ``<name>[=<which>]`` names, and its ``which``."""
    name, _, which = text.partition("=")
    name = shell_lower(name.strip())
    if name not in PROVIDERS:
        raise clioptions.UsageError('"%s" is no provider. It is one of %s.' % (
            name, ", ".join(PROVIDERS)))
    return PROVIDERS[name], which.strip()
