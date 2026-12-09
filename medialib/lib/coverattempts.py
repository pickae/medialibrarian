"""What an online cover search tried, for whoever needs to say so afterwards:
the catalogues asked, whether a model was asked and which, and the sites the
model's images came from.

The search itself (:mod:`medialib.lib.onlinecover`, :mod:`medialib.lib.aicover`)
says what it tries as it goes; the calls here are what keeps it. They do
nothing unless a caller opened :func:`recording` around the search, so a run
that keeps no record of its searches pays nothing for this.

What is tried is kept under the key :func:`about` names - a series' episodes
are searched together, and each keeps its own - and under "" otherwise.
"""

from __future__ import annotations

import contextlib
import contextvars
import urllib.parse
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field


@dataclass
class Attempt:
    """What was tried for one thing looked for."""

    # The catalogues asked, each as "provider (host)", in the order asked.
    catalogues: list[str] = field(default_factory=list)
    # The models asked to search, each by name - with what went wrong where
    # one failed.
    models: list[str] = field(default_factory=list)
    # Why no model was asked, where none was.
    no_model: str = ""
    # The sites the images a model offered came from, in the order offered.
    model_sites: list[str] = field(default_factory=list)

    @property
    def asked_a_model(self) -> bool:
        return bool(self.models)

    def merged(self, other: Attempt) -> Attempt:
        """This attempt with ``other``'s added after it."""
        return Attempt(
            catalogues=_unique(self.catalogues + other.catalogues),
            models=_unique(self.models + other.models),
            no_model=self.no_model or other.no_model,
            model_sites=_unique(self.model_sites + other.model_sites))


Trail = dict[str, Attempt]

_trail: contextvars.ContextVar[Trail | None] = contextvars.ContextVar(
    "cover_trail", default=None)
_keys: contextvars.ContextVar[tuple[str, ...]] = contextvars.ContextVar(
    "cover_trail_keys", default=("",))


def _unique(values: Iterable[str]) -> list[str]:
    seen: list[str] = []
    for value in values:
        if value and value not in seen:
            seen.append(value)
    return seen


def host_of(address: str) -> str:
    """The site ``address`` is on, without a leading www.; "" for none."""
    host = urllib.parse.urlsplit(address).netloc.lower()
    return host[4:] if host.startswith("www.") else host


@contextlib.contextmanager
def recording() -> Iterator[Trail]:
    """Inside the block, what a search tries is kept in the trail it
    yields, by key (see :func:`about`)."""
    trail: Trail = {}
    token = _trail.set(trail)
    try:
        yield trail
    finally:
        _trail.reset(token)


@contextlib.contextmanager
def about(*keys: str) -> Iterator[None]:
    """Inside the block, what is tried is kept under each of ``keys`` -
    several where one search serves them all."""
    token = _keys.set(tuple(keys) or ("",))
    try:
        yield
    finally:
        _keys.reset(token)


def _current() -> list[Attempt]:
    trail = _trail.get()
    if trail is None:
        return []
    return [trail.setdefault(key, Attempt()) for key in _keys.get()]


def catalogue(provider: str, address: str) -> None:
    """A catalogue asked, at ``address``."""
    host = host_of(address)
    shown = "%s (%s)" % (provider, host) if host and host != provider \
        else provider
    for attempt in _current():
        if shown not in attempt.catalogues:
            attempt.catalogues.append(shown)


def model_asked(name: str, error: str = "") -> None:
    """A model asked to search; ``error`` where it failed."""
    shown = "%s (%s)" % (name, error) if error else name
    for attempt in _current():
        if shown not in attempt.models:
            attempt.models.append(shown)


def no_model(why: str) -> None:
    """Why no model was asked."""
    for attempt in _current():
        attempt.no_model = attempt.no_model or why


def model_offered(addresses: Iterable[str]) -> None:
    """The pages (or, failing a page, the images) a model offered."""
    hosts = [host_of(address) for address in addresses]
    for attempt in _current():
        for host in hosts:
            if host and host not in attempt.model_sites:
                attempt.model_sites.append(host)
