"""What every request to a model shares, whichever protocol carries it: the
errors it can end in, and the time it is given.

An error says whether asking again could help - a refusal that would only be
refused again, a server that is not there or whose queue is full, a run that
was interrupted - and that decides what :meth:`medialib.lib.llmclient.Llm.ask`
does next. The time is :func:`request_seconds` for one request, or less inside
a :func:`time_limit`, which a step that must not hold up its item puts around
its requests: each request is given what is left of it, and none is sent once
it is spent.

These live apart from :mod:`medialib.lib.llmclient` so the per-protocol
requests of :mod:`medialib.lib.llmproviders` can raise and time themselves
without importing, at run time, the client that calls them.
"""

from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import Iterator

from medialib.lib import settings

# The setting for how long one request may take. Long by default, because a
# local model reading a whole podcast transcript spends minutes on the prompt
# before the first word.
REQUEST_SECONDS_VARIABLE = "llmRequestSeconds"

# When the requests of the step now running on this thread must be done by,
# as a time.monotonic() reading (``until``); unset while no :func:`time_limit`
# is. Per thread, because a command's threads each work an item of their own.
_limit = threading.local()


class LlmError(Exception):
    """The model could not be asked, or did not answer."""


class NoServerError(LlmError):
    """No server answers where the model is, and none can be started now."""


class _PermanentLlmError(LlmError):
    """A refusal that repeating the same request will not cure."""


class RunInterruptedError(_PermanentLlmError):
    """The run was interrupted: no request goes out after that, so a step a
    thread is still finishing cannot load a model again once the run has
    stopped its servers."""


class OutOfTimeError(LlmError):
    """The time a :func:`time_limit` gave the step's requests ran out."""


class _UnavailableError(LlmError):
    """Nothing listens at the server, or its queue is full: asking again a
    few seconds later only adds to the load that refused it."""


class _QueueFullError(_UnavailableError):
    """A local server's queue is full: the run's own requests filled it. Not
    asked again, unless the caller would rather wait for it to drain
    (:meth:`Llm.ask`'s ``queue_waits``)."""


# The errors that say the model cannot be asked now, whatever it is asked: a
# step that shared one request out among its items does not ask item by item
# after one of these.
NOT_NOW = (_UnavailableError, NoServerError, RunInterruptedError,
           OutOfTimeError)


@contextlib.contextmanager
def time_limit(seconds: float) -> Iterator[None]:
    """Every request asked inside the block - waiting for a slot, waiting
    for the server, the request itself and its retries - done within
    ``seconds`` of the block starting: what is left of it is each request's
    timeout, and once it is spent a request is not sent (OutOfTimeError).
    0 or less is no limit. Inside another limit, the earlier one stands.
    For the thread it is set on, and the threads
    :func:`medialib.lib.llmclient.at_once` starts inside the block."""
    until = time.monotonic() + seconds if seconds > 0 else None
    with _limited_to(until):
        yield


@contextlib.contextmanager
def _limited_to(until: float | None) -> Iterator[None]:
    """This thread's requests done by ``until`` (a :func:`_deadline` reading),
    or by the limit it is already under where that is earlier."""
    before = _deadline()
    if until is not None:
        _limit.until = until if before is None else min(before, until)
    try:
        yield
    finally:
        _limit.until = before


def give_back(seconds: float) -> None:
    """``seconds`` added to this thread's :func:`time_limit`: time that was
    not the model's, spent waiting for whisper to be done with the GPU."""
    until = _deadline()
    if until is not None:
        _limit.until = until + seconds


def _deadline() -> float | None:
    return getattr(_limit, "until", None)


def _seconds_left() -> float | None:
    until = _deadline()
    return None if until is None else until - time.monotonic()


def request_seconds() -> int:
    """How long one request may take at most: :data:`REQUEST_SECONDS_VARIABLE`."""
    return int(settings.number(REQUEST_SECONDS_VARIABLE, least=1.0))


def _request_seconds() -> int:
    """How long the next request may take: :func:`request_seconds`, or what
    is left of the :func:`time_limit` where that is less."""
    most = request_seconds()
    left = _seconds_left()
    if left is None:
        return most
    return max(1, min(most, int(left)))


def _out_of_time(what: str = "") -> OutOfTimeError:
    return OutOfTimeError("the time given for asking ran out%s"
                          % (" " + what if what else ""))
