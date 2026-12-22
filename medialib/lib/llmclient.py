"""One language model, behind one call: a system prompt and a user prompt in
- and pictures, for a model that sees - the model's text out.

Two wire protocols cover nearly every model a user could point this at, local
or hosted, and neither is preferred:

  openai     the Chat Completions protocol, which is what local servers speak
             (Ollama, llama.cpp, vLLM, LM Studio, NInfer, ...) and what most
             hosted APIs offer beside their own (OpenAI, Groq, Mistral,
             OpenRouter, DeepSeek, Gemini's compatibility endpoint, ...). Sent
             with curl, the key on stdin and never on the argv, the way every
             other request this package makes is sent.
  anthropic  Claude, through the official ``anthropic`` package, imported only
             when this protocol is asked for - a run that never asks needs no
             package.

An :class:`Llm` is one model the user has: which protocol, where, which
model, with what key. Which of them a use of a model asks - and so which
model chapters a recording or looks for a cover - is
:mod:`medialib.lib.llmroster`'s to decide, by what each one is
(:attr:`Llm.traits`, :mod:`medialib.lib.llmtraits`). The single-model
settings (:data:`API_VARIABLE` and the ones after it) describe one model
(:func:`from_environment`); the roster file describes any number.

Whether the model is local or in the cloud is its ``local`` trait
(:mod:`medialib.lib.llmtraits`): read off its address (:func:`is_local`)
unless the user declared it. A local server has one GPU to share, so its
requests are held to :data:`JOBS_VARIABLE` at a time; a cloud API is
serverless and scales with what it is sent, so every request goes the moment
it is ready, unless that setting says otherwise.

:data:`URL_VARIABLE` may name several servers, the preferred first, for a
machine whose one card holds one model at a time: each request goes to the
first that answers (:meth:`Llm.serving`). The first, not running, is started
with :data:`SERVE_VARIABLE` where the GPU has room for it, and stopped again
once idle (:mod:`medialib.lib.modelserver`); further down, the model a server
lists is asked when it does not list :data:`MODEL_VARIABLE`, and the window
is the one it lists when that is smaller than :data:`CONTEXT_VARIABLE`.

A model behind the openai protocol cannot look anything up, so where the user
has an agent harness (:data:`HARNESS_VARIABLE`, :mod:`medialib.lib.llmharness`)
a request that is to search the web (:meth:`Llm.searching`) is asked through
it instead. A harness may let the model share a request out among
subagents, as many at once as :data:`SUBAGENTS_VARIABLE` says the setup runs;
a request whose task has parts to share out (:meth:`Llm.sharing`) is told so.
:mod:`medialib.lib.modelmeter` counts what each use asked.

A run that fans out to worker processes shares its models' servers and their
request slots across them (:func:`held_for_run`), and a step that must not hold
up its item gives its requests a :func:`time_limit`.

How a request reaches the model over each protocol is
:mod:`medialib.lib.llmproviders`; the errors a request can end in and the time
it is given are :mod:`medialib.lib.llmrequest`, which this module and that
one both build on.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import importlib.util
import ipaddress
import json
import os
import re
import shutil
import socket
import sys
import threading
import time
import typing
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import TypeVar

from medialib.lib import (
    gpu,
    llmharness,
    llmproviders,
    llmtraits,
    modelserver,
    runcontext,
    runlog,
    settings,
    tooldeps,
)
from medialib.lib.llmrequest import (
    NOT_NOW,
    LlmError,
    NoServerError,
    OutOfTimeError,
    RunInterruptedError,
    _deadline,
    _limited_to,
    _out_of_time,
    _PermanentLlmError,
    _QueueFullError,
    _request_seconds,
    _seconds_left,
    _UnavailableError,
    give_back,
    time_limit,
)
from medialib.lib.modelmeter import Tally

T = TypeVar("T")
R = TypeVar("R")

__all__ = ["API_VARIABLE", "URL_VARIABLE", "MODEL_VARIABLE", "KEY_VARIABLE",
           "CONTEXT_VARIABLE", "OPTIONS_VARIABLE", "JOBS_VARIABLE",
           "SERVE_VARIABLE", "SERVE_MIB_VARIABLE",
           "HARNESS_VARIABLE", "HARNESS_MODEL_VARIABLE", "TRAITS_VARIABLE",
           "SUBAGENTS_VARIABLE",
           "SERVE_MIB", "APIS", "DEFAULT_API",
           "DEFAULT_ANTHROPIC_MODEL", "DEFAULT_CONTEXT_TOKENS", "DEFAULT_JOBS",
           "HOSTED_LANES", "at_once",
           "THOROUGH_EFFORT", "LlmError", "OutOfTimeError", "RunInterruptedError",
           "Tally", "Llm",
           "from_environment", "build", "preflight", "usable", "is_local",
           "longest_json", "json_strings", "json_objects", "time_limit", "guarded",
           "held_for_run",
           "SLOTS_VARIABLE"]

# The settings, by the names a user gives them.
API_VARIABLE = "llmApi"
URL_VARIABLE = "llmUrl"
MODEL_VARIABLE = "llmModel"
KEY_VARIABLE = "llmKey"
CONTEXT_VARIABLE = "llmContext"
OPTIONS_VARIABLE = "llmOptions"
JOBS_VARIABLE = "llmJobs"
SERVE_VARIABLE = "llmServe"
SERVE_MIB_VARIABLE = "llmServeMib"
HARNESS_VARIABLE = llmharness.HARNESS_VARIABLE
HARNESS_MODEL_VARIABLE = llmharness.MODEL_VARIABLE
TRAITS_VARIABLE = "llmTraits"
SUBAGENTS_VARIABLE = "llmSubagents"

# The free GPU memory, in MiB, the first server is started with unless
# SERVE_MIB_VARIABLE says: a 35B-A3B's weights are 22 GiB, and a long
# transcript's cache wants most of the rest of a 32 GiB card.
SERVE_MIB = 26000

# How long a server started here waits unused before it is stopped.
SERVE_IDLE = 300.0

# The servers started here, one per address and command, so every recording
# and every thread holds the same one.
_servers: dict = {}
_servers_lock = threading.Lock()

APIS = ("openai", "anthropic")
DEFAULT_API = "openai"

# The Claude model asked when the setting names none.
DEFAULT_ANTHROPIC_MODEL = "claude-opus-5-5"

# How many tokens of transcript one request may carry, when nothing says how
# large the model's window is. Small enough for most local servers as they are
# usually started, so a run on an unconfigured one degrades to more, smaller
# requests rather than to a server silently cutting the transcript short.
DEFAULT_CONTEXT_TOKENS = 32000

# How many requests are in flight at once on a local server. Two keeps a
# single GPU busy without queueing so deep that the server's own admission
# timeout fires. A hosted API gets every request the moment it is ready (0).
DEFAULT_JOBS = 2

# How many requests one step sends a hosted model at once, where it sets no
# limit of its own (``jobs`` 0) - :meth:`Llm.lanes`.
HOSTED_LANES = 8

# Host names that never leave this machine or its network: mDNS, home routers,
# Tailscale, and the names RFC 6761 keeps off the Internet.
_LOCAL_SUFFIXES = (".localhost", ".local", ".lan", ".home", ".internal",
                   ".home.arpa", ".ts.net", ".test", ".invalid")

# Tailscale's addresses, which ipaddress does not count as private.
_SHARED_SPACE = ipaddress.ip_network("100.64.0.0/10")

# How hard the model thinks when it is asked to do more than divide the
# recording - follow the user's own instructions, look something up. Sent as
# ``reasoning_effort`` over the openai protocol, over whatever the options say
# there, and as the effort over the anthropic one.
THOROUGH_EFFORT = "medium"

# The setting for how many times a request that got no usable answer is sent
# again, and how long to wait before each, doubling.
RETRIES_VARIABLE = "llmRetries"
RETRY_WAIT_SECONDS = 5
# The longest one wait for a local server's full queue to drain.
QUEUE_WAIT_SECONDS = 60

# Where a run that fans out to worker processes keeps its request slots: one
# lock file per slot, so :attr:`Llm.jobs` holds over every process of the run
# rather than over each one (:func:`held_for_run`).
SLOTS_VARIABLE = "LLM_SLOTS_DIR"
_SLOT_POLL = 0.25
# Whether this platform can lock those files; Windows cannot, and each
# process keeps its own slots there.
_CAN_LOCK = importlib.util.find_spec("fcntl") is not None

# A reasoning model's thinking, where a server hands it back inside the text.
_THINKING = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_THINKING_TAIL = re.compile(r"</think>", re.IGNORECASE)

# A backslash before anything JSON does not escape (such as \' or \a in a
# model's JSON string), which json.loads rejects.
_STRAY_ESCAPE = re.compile(r'(?<!\\)((?:\\\\)*)\\(?!["\\/bfnrtu])')


@contextlib.contextmanager
def guarded(what: str, log: Callable[[str], None]) -> Iterator[None]:
    """A step that asks a model, kept from costing the item it is a step of:
    any error out of the block - one the step did not expect, as well as a
    model's - is said as a warning and goes no further, so what the item makes
    is still written. An interrupt still stops the run."""
    try:
        yield
    except Exception as error:
        log("    WARNING: %s failed and was left out: %s"
            % (what, str(error) or type(error).__name__))


def retry_count() -> int:
    """How many times a request that got no usable answer is sent again:
    :data:`RETRIES_VARIABLE`."""
    return int(settings.number(RETRIES_VARIABLE))


class _RunSlot:
    """One of ``count`` request slots shared by every process of the run: a
    lock file per slot in ``directory``, the first free one taken. Waited
    for until the :func:`time_limit`, if there is one."""

    def __init__(self, directory: str, key: str, count: int) -> None:
        self.paths = [os.path.join(directory, "%s.%d" % (key, slot))
                      for slot in range(count)]
        self.handle: typing.TextIO | None = None
        self.more: list[typing.TextIO] = []

    def take_more(self, count: int) -> int:
        """As many as ``count`` slots more, of those free right now, held
        until this one is given back; how many it got. Never waited for."""
        import fcntl
        for path in self.paths:
            if len(self.more) >= count:
                break
            handle = open(path, "a")  # noqa: SIM115 - held past this call
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                handle.close()
                continue
            self.more.append(handle)
        return len(self.more)

    def give_back_more(self) -> None:
        for handle in self.more:
            handle.close()
        self.more = []

    def __enter__(self) -> _RunSlot:
        import fcntl
        while True:
            for path in self.paths:
                handle = open(path, "a")
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError:
                    handle.close()
                    continue
                self.handle = handle
                return self
            left = _seconds_left()
            if left is not None and left <= 0:
                raise _out_of_time("waiting for the model")
            time.sleep(_SLOT_POLL if left is None else min(_SLOT_POLL, left))

    def __exit__(self, *_exc) -> None:
        self.give_back_more()
        if self.handle is not None:
            self.handle.close()
            self.handle = None


@contextlib.contextmanager
def _semaphore(slots: threading.BoundedSemaphore) -> Iterator[None]:
    left = _seconds_left()
    if not slots.acquire(timeout=None if left is None else max(0.0, left)):
        raise _out_of_time("waiting for the model")
    try:
        yield
    finally:
        slots.release()


@dataclass
class Llm:
    """One configured model. :meth:`ask` is all a caller uses."""

    api: str
    url: str
    model: str
    key: str = ""
    context_tokens: int = DEFAULT_CONTEXT_TOKENS
    # How many requests may be in flight at once, over the whole run; 0 is
    # no limit.
    jobs: int = DEFAULT_JOBS
    options: dict = field(default_factory=dict)
    # A server on this machine or its network, rather than a hosted API.
    # None is as its address says (:func:`is_local`).
    local: bool | None = None
    limit_field: int = field(default=0, compare=False)
    effort: str = ""
    search: bool = False
    instructions: str = ""
    # The servers asked when :attr:`url`'s is not to be had, in order.
    fallbacks: tuple[str, ...] = ()
    # The command that starts :attr:`url`'s server, and the free GPU memory
    # in MiB it is started with.
    serve: str = ""
    serve_mib: int = SERVE_MIB
    # Whether :attr:`context_tokens` was set, rather than the default: a
    # server's own window replaces the default, and only narrows a setting.
    context_given: bool = True
    # The harnesses the user has, preferred first, and the model they are
    # asked for; :attr:`harness` is the one a request goes through, set by
    # :meth:`following`.
    harnesses: tuple[llmharness.Harness, ...] = ()
    harness_model: str = ""
    harness: llmharness.Harness | None = None
    # How many subagents the harness runs at once for one request, at no
    # cost worth counting (0: none); and, for a task with parts to share out
    # among them, how many it is told of and what the parts are
    # (:meth:`sharing`).
    subagents: int = 0
    shared: tuple[int, str] = (0, "")
    # What the model is asked for - "chapter", "cover" - which names a
    # harness's sessions (:func:`llmharness.session_title`).
    purpose: str = "chapter"
    # What the user declared it is (:func:`llmtraits.declared`), over what
    # is found out; and the name the roster knows it by.
    said: dict = field(default_factory=dict, compare=False)
    name: str = "llm"
    _slots: threading.BoundedSemaphore | None = field(
        default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.local is None:
            self.local = is_local(self.url)
        if self.jobs > 0:
            self._slots = threading.BoundedSemaphore(self.jobs)

    # Pickled with the run state a worker is started from: the copy gets
    # request slots of its own, as many as this model has.
    def __getstate__(self) -> dict:
        state = dict(self.__dict__)
        state["_slots"] = None
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        if self.jobs > 0:
            self._slots = threading.BoundedSemaphore(self.jobs)

    def _slot(self):
        """One request slot, held while a request is in flight: shared by the
        whole run where it keeps its slots in files (:data:`SLOTS_VARIABLE`),
        this process's own otherwise, and on a platform that cannot lock
        files. A model's slots are its server's, so
        two entries asking the same model at the same address share them."""
        directory = runcontext.get(SLOTS_VARIABLE)
        if directory and self.jobs > 0 and _CAN_LOCK:
            key = hashlib.sha1(("%s %s" % (modelserver.root(self.url), self.model))
                               .encode("utf-8")).hexdigest()[:16]
            return _RunSlot(directory, key, self.jobs)
        return _semaphore(self._slots) if self._slots else contextlib.nullcontext()

    @contextlib.contextmanager
    def _slots_for(self, subagents: int) -> Iterator[int]:
        """A request slot (:meth:`_slot`), and one more for each of as many as
        ``subagents`` the request may start - each subagent is a request to
        the same server - of the slots free right now and within this step's
        share of :attr:`jobs` (:func:`runcontext.sharers`); how many subagents
        that leaves it, 0 where fewer than two (one is not worth telling of).
        A model without a limit gets them all."""
        with self._slot() as held:
            if subagents < 2 or self.jobs <= 0:
                yield subagents if subagents >= 2 else 0
                return
            share = max(1, self.jobs // runcontext.sharers())
            wanted = min(subagents, share - 1)
            got = 0
            if isinstance(held, _RunSlot):
                got = held.take_more(wanted) if wanted >= 2 else 0
                if got < 2:
                    held.give_back_more()
                    got = 0
                yield got
                return
            slots = self._slots
            try:
                while slots is not None and got < wanted \
                        and slots.acquire(blocking=False):
                    got += 1
                if got < 2:
                    for _ in range(got):
                        slots.release()  # type: ignore[union-attr]
                    got = 0
                yield got
            finally:
                for _ in range(got):
                    slots.release()  # type: ignore[union-attr]

    def describe(self) -> str:
        """The model as a run reports it: which, and where, and how hard it
        thinks when that was raised."""
        where = self.url or ("the Claude API" if self.api == "anthropic" else "")
        if self.serve:
            where += " (started when needed)"
        if self.fallbacks:
            where += ", else " + ", else ".join(self.fallbacks)
        text = "%s at %s (%s protocol, %s)" % (
            self.model or "the model listed", where, self.api,
            "local" if self.local else "hosted")
        # Through a harness the effort goes as the model's variant, which a
        # model that already names one does not take.
        asked = llmharness.model_at(self.harness_model, self.effort) \
            if self.harness else ""
        if self.effort and (not self.harness or asked != self.harness_model):
            text += ", reasoning at %s effort" % self.effort
        if self.search:
            text += ", with web search"
        if self.harness:
            text += ", through %s asking %s, with web search" % (
                self.harness.program, asked)
            if self.shared[0]:
                text += " and up to %d subagents" % self.shared[0]
        return text

    def following(self, instructions: str) -> Llm:
        """This model with the user's own ``instructions`` for every chapter
        request (:mod:`medialib.lib.aichapters` puts them in), and asked to
        reason at :data:`THOROUGH_EFFORT` while it follows them - Claude
        allowed to search the web as well, which no server behind the openai
        protocol does for its caller - so a model behind that protocol is
        asked through the first of :attr:`harnesses` that is installed, when
        there is one. Itself when there are no instructions.

        The copy shares this model's request slots, so the two together stay
        within :attr:`jobs`."""
        instructions = (instructions or "").strip()
        if not instructions:
            return self
        return self._thorough(instructions=instructions)

    def searching(self, purpose: str = "") -> Llm | None:
        """This model as it can look things up online, reasoning at
        :data:`THOROUGH_EFFORT`: Claude with its web search, a model behind
        the openai protocol through the first of :attr:`harnesses` that is
        installed. None where it cannot search - an openai server and no
        harness. ``purpose`` names what it is asked for (:attr:`purpose`).

        The copy shares this model's request slots, as :meth:`following`'s
        does."""
        copy = self._thorough(purpose=purpose or self.purpose)
        return copy if copy.search or copy.harness else None

    def lanes(self) -> int:
        """How many requests one step sends this model at once: its
        :attr:`jobs` (the ``llmJobs`` setting, what the user found their
        server does best, or the shipped default), or :data:`HOSTED_LANES`
        where it sets no limit. For a request through a harness that is told
        of subagents (:meth:`sharing`), each request counts as one lane and
        one per subagent, so fewer of them go: they are what fills the lanes.

        Divided by how many run this step side by side already - the files a
        run works on in worker processes at once, the threads of an
        :func:`at_once` this one was started from (:func:`runcontext.sharers`)
        - so they share the lanes out rather than each asking for all of them
        and queueing. Every request still holds one of the run's slots, and
        one more for each subagent it is told of (:meth:`_slots_for`), so the
        server is never asked more than :attr:`jobs` at once whatever this
        says."""
        lanes = self.jobs if self.jobs > 0 else HOSTED_LANES
        lanes = max(1, lanes // runcontext.sharers())
        if self.harness and self.shared[0]:
            return max(1, lanes // (1 + self.shared[0]))
        return lanes

    def sharing(self, most: int, parts: str) -> Llm:
        """This model told, on a request through a harness, that it may share
        out ``parts`` - what a task's request has several of that can be
        looked into apart - among as many subagents at once as both ``most``
        and :attr:`subagents` allow. Itself where either allows fewer than
        two. The copy shares this model's request slots."""
        count = min(most, self.subagents)
        if count < 2 or not parts:
            return self
        copy = replace(self, shared=(count, parts))
        copy._slots = self._slots
        return copy

    def at_effort(self, effort: str) -> Llm:
        """This model asked to reason at ``effort`` (:attr:`effort`), sharing
        its request slots - for a question it answers more reliably after a
        moment's thought than straight off."""
        copy = replace(self, effort=self._fitted(effort))
        copy._slots = self._slots
        return copy

    def _fitted(self, effort: str) -> str:
        """``effort`` as the nearest this model takes: those its traits
        declare, or Claude's where it declares none."""
        able = self.said.get("efforts") or (
            llmtraits.ANTHROPIC_EFFORTS if self.api == "anthropic" else None)
        return llmtraits.fit_effort(effort, able)

    def _thorough(self, **changes) -> Llm:
        copy = replace(self, effort=self._fitted(THOROUGH_EFFORT), search=self.api == "anthropic",
                       harness=llmharness.installed(self.harnesses)
                       if self.api == "openai" else None, **changes)
        copy._slots = self._slots
        return copy

    @contextlib.contextmanager
    def serving(self, log: Callable[[str], None], *,
                announce: bool = True) -> Iterator[Llm]:
        """This model on the first server of the ladder that can be had now,
        held until the block ends: the first one answering, or the first
        started where it is not running (:attr:`serve`) and the GPU has room.
        A server started here is stopped once it has been idle a while, and at
        the end of the run at the latest.

        The model is :attr:`model` where the server lists it, or names none,
        and otherwise the first it lists; the window is the one it lists
        where that is narrower. LlmError when no server can be had, or one
        names no model and lists none.

        A single address with a model and no command is used as it is,
        unasked - a hosted API need not list its models - unless nothing
        listens there at all (the connection is refused): that is named
        (NoServerError) instead of failing every request that follows."""
        if self.api != "openai" or not (self.fallbacks or self.serve
                                        or not self.model):
            if self.api == "openai" and _refused(self.url):
                raise NoServerError("no model server answers at %s, nor can "
                                    "one be started now" % self.url)
            yield self
            return
        for at, url in enumerate((self.url,) + self.fallbacks):
            server = None
            if at == 0 and self.serve:
                server = _server(url, self.serve, self.serve_mib)
                if not server.acquire(log, until=_deadline()):
                    continue
                _serving[modelserver.root(url)] = server
            try:
                listing = _listing(url, self.key)
                if listing is None:
                    continue
                yield self._on(url, listing, log, announce=announce)
                return
            finally:
                if server is not None:
                    server.release()
        raise NoServerError("no model server answers at %s, nor can one be "
                            "started now" % ", ".join((self.url,) + self.fallbacks))

    def _on(self, url: str, listed: dict[str, int],
            log: Callable[[str], None], *, announce: bool = True) -> Llm:
        """This model as the server at ``url``, listing ``listed``, serves it
        - see :meth:`serving`."""
        model = self.model
        if listed and model not in listed:
            model = next(iter(listed))
        if not model:
            raise LlmError("%s lists no model and %s names none"
                           % (url, MODEL_VARIABLE))
        window = listed.get(model, 0)
        context = self.context_tokens
        if window and (not self.context_given or window < context):
            context = window
        if announce and (url != self.url or model != self.model):
            log("    asking %s at %s" % (model, url))
        bound = replace(self, url=url, model=model, context_tokens=context,
                        fallbacks=(), serve="")
        bound._slots = self._slots
        return bound

    @property
    def traits(self) -> llmtraits.Traits:
        """What this model is (:mod:`medialib.lib.llmtraits`): what the user
        declared (:attr:`said`), else what a local server says, else what
        its name says. Found out once per model. Of the model :meth:`serving`
        gave, it is the model the server really holds."""
        return llmtraits.detect(self.api, self.url, self.model, self.key,
                                bool(self.local), self.said)

    def sees_images(self) -> bool:
        """Whether this model can be shown pictures (:meth:`ask`'s ``images``)."""
        return bool(self.traits.vision)

    def can_search(self) -> bool:
        """Whether :meth:`searching` has a way to search the web: Claude's
        own, or an installed harness for a model behind the openai protocol."""
        return self.api == "anthropic" or (
            self.api == "openai" and llmharness.installed(self.harnesses) is not None)

    def has(self, trait: str) -> bool:
        """Whether this model has ``trait`` - one of :mod:`llmtraits`'s, or
        ``web``, which is the route's (:meth:`can_search`)."""
        if trait == "web":
            return self.can_search()
        return self.traits.has(trait)

    def ask(self, system: str, prompt: str, tally: Tally | None = None,
            images: Sequence[str] = (), *, numbered: bool = False,
            options: dict | None = None, max_tokens: int | None = None,
            allow_empty: bool = False, retries: int | None = None,
            queue_waits: int = 0) -> str:
        """The model's text answer, its thinking taken out. LlmError when no
        answer came after the retries. Safe to call from many threads: the
        requests in flight never pass :attr:`jobs`. Every answer, a retried
        one too, is counted into ``tally``, timed from when its request held
        a slot.

        ``images`` are pictures - JPEG, PNG, GIF or WebP files - shown to the
        model, in their order; for a model that :meth:`sees_images`, and never
        through a harness. With ``numbered``, the prompt comes first and each
        picture after its ``Image N:`` label (when there is more than one).
        ``options`` adds per-request fields over :attr:`options` on the openai
        protocol; ``max_tokens`` overrides the output limit; ``allow_empty``
        lets an empty reply stand as ``""`` instead of retrying.

        A request the server refused - nothing listening, its queue full - is
        not sent again; nor is one once the :func:`time_limit` is spent
        (OutOfTimeError). With ``queue_waits``, a local server's full queue
        is waited out that many times instead, each wait twice the last up to
        :data:`QUEUE_WAIT_SECONDS`, without using up a retry: for a step that
        sends many requests at once and loses its whole work to one refused.

        Through a harness, a server this model starts (:attr:`serve`) is
        held for the whole request, as :meth:`serving` holds it for any
        other: the harness reaches it on its own, so nothing else would start
        it, and it would be stopped as idle under a long session."""
        if images and self.harness:
            raise LlmError("pictures are not sent through %s" % self.harness.program)
        if self.harness and self.serve:
            with self.serving(runlog.detail, announce=False) as bound:
                return bound.ask(system, prompt, tally, numbered=numbered,
                                 options=options, max_tokens=max_tokens,
                                 allow_empty=allow_empty, retries=retries,
                                 queue_waits=queue_waits)
        pictures = [_picture(path) for path in images]
        tries = retry_count() if retries is None else retries
        last = ""
        attempt = waited = 0
        waited_now = False
        while attempt <= tries:
            if attempt and not waited_now:
                wait = RETRY_WAIT_SECONDS * 2 ** (attempt - 1)
                left = _seconds_left()
                if left is not None and left <= wait:
                    raise _out_of_time("after: %s" % last)
                time.sleep(wait)
            waited_now = False
            left = _seconds_left()
            if left is not None and left <= 0:
                raise _out_of_time()
            try:
                with self._slots_for(self.shared[0] if self.harness else 0) \
                        as subagents, self._turn_on_the_card():
                    started = time.monotonic()
                    outcome = self._ask_once(
                        system, prompt, pictures, numbered=numbered,
                        options=options, max_tokens=max_tokens,
                        subagents=subagents)
            except _QueueFullError as error:
                if waited >= queue_waits:
                    raise
                wait = min(QUEUE_WAIT_SECONDS, RETRY_WAIT_SECONDS * 2 ** waited)
                waited += 1
                left = _seconds_left()
                if left is not None and left <= wait:
                    raise _out_of_time("after: %s" % error) from error
                time.sleep(wait)
                waited_now = True
                continue
            except (_PermanentLlmError, _UnavailableError, OutOfTimeError):
                raise
            except LlmError as error:
                left = _seconds_left()
                if left is not None and left <= 0:
                    raise _out_of_time("after: %s" % error) from error
                last = str(error)
                attempt += 1
                continue
            if len(outcome) == 3:
                text, tokens, read = outcome
            else:
                text, tokens = outcome
                read = None
            if tally is not None:
                tally.add(time.monotonic() - started, tokens, read)
            text = _strip_thinking(text)
            if text or allow_empty:
                return text
            last = "an empty answer"
            attempt += 1
        raise LlmError(last)

    def ask_pictures(
        self, system: str, batch_prompt: str, alone_prompt: str | Sequence[str],
        images: Sequence[str], tally: Tally | None = None, *,
        options: dict | None = None, max_tokens_each: int | None = None,
        allow_empty: bool = False, retries: int | None = None,
        reask: Callable[[int, str], bool] | None = None, queue_waits: int = 0,
        objects: bool = False,
    ) -> list[str | None]:
        """Ask the model about a group of ``images`` in one numbered request
        whose answer is a JSON array of one string per picture - or, with
        ``objects``, of one JSON object per picture, each handed back as its
        own JSON text, so that a caller reads a picture's answer the same way
        whether it came in the group's or alone.

        When there is only one picture, when the batched request fails, or when
        its answer is not a JSON array of ``len(images)`` of them, each picture
        is asked again one at a time with ``alone_prompt`` - one for every
        picture, or a list of one each (None for a picture that still
        fails). A server that cannot be asked now (:data:`NOT_NOW`) is not
        asked picture by picture: LlmError, or None for the pictures left
        when some were answered already. When the batch succeeds and ``reask(index, text)``
        returns True for a picture, that picture alone is re-asked and its new
        answer replaces the batch's when it comes back. ``queue_waits`` is
        :meth:`ask`'s, for every request of the group."""
        if images and self.harness:
            raise LlmError("pictures are not sent through %s" % self.harness.program)
        if not images:
            return []
        alone = ([alone_prompt] * len(images) if isinstance(alone_prompt, str)
                 else list(alone_prompt))
        if len(alone) != len(images):
            raise ValueError("one prompt alone for each picture")
        found: list[str] | None = None
        if len(images) > 1:
            batch_limit = (max_tokens_each * len(images)
                           if max_tokens_each is not None else None)
            try:
                reply = self.ask(
                    system, batch_prompt, tally, images=images, numbered=True,
                    options=options, max_tokens=batch_limit,
                    allow_empty=False, retries=retries,
                    queue_waits=queue_waits)
                found = (json_objects if objects else json_strings)(
                    reply, len(images))
            except NOT_NOW:
                raise
            except LlmError:
                found = None
        if found is None:
            results: list[str | None] = []
            for path, prompt in zip(images, alone, strict=True):
                try:
                    results.append(self.ask(
                        system, prompt, tally, images=(path,),
                        numbered=True, options=options,
                        max_tokens=max_tokens_each, allow_empty=allow_empty,
                        retries=retries, queue_waits=queue_waits))
                except NOT_NOW:
                    if not any(text is not None for text in results):
                        raise
                    return results + [None] * (len(images) - len(results))
                except LlmError:
                    results.append(None)
            return results
        checked: list[str | None] = list(found)
        if reask is not None:
            for index, text in enumerate(found):
                if reask(index, text):
                    try:
                        checked[index] = self.ask(
                            system, alone[index], tally,
                            images=(images[index],), numbered=True,
                            options=options, max_tokens=max_tokens_each,
                            allow_empty=allow_empty, retries=retries,
                            queue_waits=queue_waits)
                    except LlmError:
                        pass
        return checked

    @contextlib.contextmanager
    def _turn_on_the_card(self) -> Iterator[None]:
        """The GPU's turn for one request to a model served from this machine
        (:mod:`medialib.lib.gpu`), with its server up: whisper's turn before
        it may have stopped one a run started. What was waited for is not
        taken off the step's :func:`time_limit`. Nothing for a model
        elsewhere."""
        if self.api != "openai" or not self.local \
                or not modelserver.on_this_machine(self.url):
            yield
            return
        # Without a command to start it with, the server is waited for: the
        # run that holds it brings it back (modelserver.held_for_run).
        server = _serving.get(modelserver.root(self.url)) \
            or modelserver.Server(self.url)
        while True:
            try:
                with gpu.claim(gpu.MODEL, gpu.model_mib(),
                               runcontext.interrupted, runlog.log) as waited:
                    give_back(waited)
                    if not modelserver.was_evicted(self.url):
                        modelserver.note_asked(self.url, self.model)
                        yield
                        return
            except gpu.TurnAborted:
                raise RunInterruptedError(
                    "the run was interrupted, %s is not asked"
                    % (self.model or self.url)) from None
            if not server.bring_up(runlog.detail, until=_deadline()):
                raise _UnavailableError("the model server at %s could not be "
                                        "started again" % self.url)

    def _step_tokens(self) -> int:
        """The most tokens one step of a harness session may write: a local
        model's :data:`llmharness.STEP_TOKENS`, or a quarter of its window
        where that is less; 0, the harness's own limit, for a hosted one,
        whose API may refuse a limit above the model's."""
        if not self.local:
            return 0
        if not self.context_tokens:
            return llmharness.STEP_TOKENS
        return min(llmharness.STEP_TOKENS, self.context_tokens // 4)

    def _ask_once(
        self, system: str, prompt: str,
        pictures: Sequence[tuple[str, str]] = (), *, numbered: bool = False,
        options: dict | None = None, max_tokens: int | None = None,
        subagents: int = 0,
    ) -> tuple[str, int | None] | tuple[str, int | None, int | None]:
        """The answer and the tokens the model wrote (and read) for it, None
        where they were not reported. ``pictures`` are (media type, base64)
        pairs; ``subagents`` how many a request through a harness is told it
        may start (:meth:`_slots_for`)."""
        if runcontext.interrupted():
            raise RunInterruptedError("the run was interrupted, %s is not asked"
                                      % (self.model or self.url))
        if self.harness:
            try:
                if subagents:
                    system += "\n\n" + llmharness.subagent_hint(
                        subagents, self.shared[1])
                answer = llmharness.ask_counted(
                    self.harness, self.harness_model, system, prompt,
                    _request_seconds(), llmharness.session_title(self.purpose),
                    self.effort, subagents=bool(subagents),
                    step_tokens=self._step_tokens())
                return answer.text, answer.written, answer.read
            except llmharness.HarnessUnavailable as error:
                raise _UnavailableError(str(error)) from error
            except llmharness.HarnessTimeout as error:
                raise _PermanentLlmError(str(error)) from error
            except llmharness.HarnessError as error:
                raise LlmError(str(error)) from error
        # Plain text calls keep their original 3-argument shape so callers and
        # tests patching llmproviders._ask_openai / _ask_anthropic stay
        # compatible.
        if self.api == "anthropic":
            if numbered or max_tokens is not None:
                return llmproviders._ask_anthropic(
                    self, system, prompt, pictures,
                    numbered=numbered, max_tokens=max_tokens)
            return llmproviders._ask_anthropic(
                self, system, prompt, *([pictures] if pictures else []))
        if numbered or options is not None or max_tokens is not None:
            return llmproviders._ask_openai(
                self, system, prompt, pictures, numbered=numbered,
                options=options, max_tokens=max_tokens)
        return llmproviders._ask_openai(
            self, system, prompt, *([pictures] if pictures else []))


def at_once(items: Sequence[T], ask: Callable[[T], R], lanes: int) -> list[R]:
    """``ask`` for each of ``items``, ``lanes`` at a time (a model's
    :meth:`Llm.lanes`); what each gave, in order. One after the other where
    only one goes at a time. Each keeps to the :func:`time_limit` of the
    thread that calls this."""
    workers = max(1, min(lanes, len(items)))
    if workers == 1:
        return [ask(item) for item in items]
    width = runcontext.thread_width() * workers
    until = _deadline()

    def one(item: T) -> R:
        with runcontext.threads_of(width), _limited_to(until):
            return ask(item)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(one, items))


def from_environment(environ=None) -> Llm:
    """The model the single-model settings describe. LlmError naming what is
    missing or wrong, so a run can refuse before it transcribes anything."""
    environ = os.environ if environ is None else environ
    entry = {field: environ.get(name) for field, name in SETTING_FIELDS.items()
             if (environ.get(name) or "").strip()}
    return build(entry, "llm", settings=True)


# Which of an entry's fields (:func:`build`) each single-model setting gives.
SETTING_FIELDS = {"api": API_VARIABLE, "url": URL_VARIABLE, "model": MODEL_VARIABLE,
                  "key": KEY_VARIABLE, "context": CONTEXT_VARIABLE,
                  "options": OPTIONS_VARIABLE, "jobs": JOBS_VARIABLE,
                  "serve": SERVE_VARIABLE, "serve_mib": SERVE_MIB_VARIABLE,
                  "harness": HARNESS_VARIABLE, "harness_model": HARNESS_MODEL_VARIABLE,
                  "traits": TRAITS_VARIABLE, "subagents": SUBAGENTS_VARIABLE}

# The fields an entry may hold beyond those: the roster's own.
ROSTER_FIELDS = ("key_env", "tasks")


def build(entry: dict, name: str, settings: bool = False) -> Llm:
    """The model one entry describes: a table of :data:`SETTING_FIELDS`'s
    fields, as the roster file holds them (typed: a list of addresses, a
    table of options or traits) or as the settings do (all text). ``name``
    is what the roster calls it; with ``settings`` a problem is named by the
    setting it is in, otherwise by the field.
    LlmError for an entry that cannot be used."""
    def said(field: str) -> str:
        return SETTING_FIELDS[field] if settings else "%s's %s" % (name, field)

    unknown = sorted(set(entry) - set(SETTING_FIELDS) - set(ROSTER_FIELDS))
    if unknown:
        raise LlmError("%s has no field %s; it takes %s" % (
            name, ", ".join(unknown),
            ", ".join(list(SETTING_FIELDS) + list(ROSTER_FIELDS))))
    api = str(entry.get("api") or DEFAULT_API).strip().lower()
    if api not in APIS:
        raise LlmError("%s is %r; it takes %s" % (said("api"), api, " or ".join(APIS)))
    addresses = entry.get("url") or ""
    if isinstance(addresses, str):
        addresses = addresses.split(",")
    urls = [str(address).strip().rstrip("/") for address in addresses
            if str(address).strip()]
    url = urls[0] if urls else ""
    if urls[1:] and api != "openai":
        raise LlmError("%s names one address for the anthropic protocol" % said("url"))
    model = str(entry.get("model") or "").strip()
    key = str(entry.get("key") or "")
    if not key and entry.get("key_env"):
        key = os.environ.get(str(entry["key_env"]), "")
    if api == "openai":
        if not url:
            raise LlmError("%s is not set: give the address of an OpenAI-compatible "
                           "server, e.g. http://localhost:11434/v1 for Ollama or "
                           "https://api.openai.com/v1" % said("url"))
        if not model and not is_local(url):
            raise LlmError("%s is not set: give the model that API is to be "
                           "asked for" % said("model"))
    else:
        model = model or DEFAULT_ANTHROPIC_MODEL
    extra = entry.get("options") or {}
    if isinstance(extra, str):
        try:
            extra = json.loads(extra) if extra.strip() else {}
        except ValueError as error:
            raise LlmError("%s is not JSON: %s" % (said("options"), error)) from error
    if not isinstance(extra, dict):
        raise LlmError("%s has to be a JSON object" % said("options"))
    if extra and api != "openai":
        raise LlmError("%s applies to the openai protocol only" % said("options"))
    serve = str(entry.get("serve") or "").strip()
    if serve and api != "openai":
        raise LlmError("%s applies to the openai protocol only" % said("serve"))
    harness_names = entry.get("harness") or ""
    if not isinstance(harness_names, str):
        harness_names = ",".join(str(each) for each in harness_names)
    try:
        harnesses = llmharness.parse(harness_names)
    except llmharness.HarnessError as error:
        raise LlmError(str(error)) from error
    harness_model = str(entry.get("harness_model") or "").strip()
    if harnesses and not harness_model:
        # Not the harness's own default: that can be a hosted model, and the
        # transcript would be sent to it.
        raise LlmError("%s is not set: name the model %s is to ask, as it "
                       "names models (e.g. provider/model)"
                       % (said("harness_model"), harnesses[0].program))
    traits = entry.get("traits") or {}
    try:
        if isinstance(traits, str):
            declared = llmtraits.parse_traits(traits)
        elif isinstance(traits, dict):
            declared = llmtraits.declared(traits)
        else:
            raise llmtraits.TraitsError("a table or a comma list, not %r" % (traits,))
    except llmtraits.TraitsError as error:
        raise LlmError("%s: %s" % (said("traits"), error)) from error
    # The local trait as declared, else as the address says: it decides
    # whether requests queue for a GPU or all go at once.
    local = declared.get("local", is_local(url))
    return Llm(api, url, model, key,
               _positive(entry, "context", DEFAULT_CONTEXT_TOKENS, said),
               _positive(entry, "jobs", DEFAULT_JOBS if local else 0, said),
               extra, local, fallbacks=tuple(urls[1:]), serve=serve,
               serve_mib=_positive(entry, "serve_mib", SERVE_MIB, said),
               context_given=bool(str(entry.get("context") or "").strip()),
               harnesses=harnesses, harness_model=harness_model,
               subagents=_positive(entry, "subagents", 0, said),
               said=declared, name=name)


# The server each address a request goes to is started by, where one is.
_serving: dict[str, modelserver.Server] = {}


def _server(url: str, command: str, need_mib: int) -> modelserver.Server:
    """The one :class:`modelserver.Server` for ``url`` started by ``command``,
    shared by every recording and thread of the run."""
    key = (url, command, need_mib)
    with _servers_lock:
        if key not in _servers:
            _servers[key] = modelserver.Server(url, command, need_mib,
                                               idle=SERVE_IDLE)
        return _servers[key]


@contextlib.contextmanager
def held_for_run(llms, slots_dir: str,
                 log: Callable[[str], None]) -> Iterator[None]:
    """The servers ``llms`` start where they are not running, held by this
    process for the worker processes it starts (:func:`modelserver.held_for_run`),
    and every model's request slots shared by them all through files in
    ``slots_dir`` - so :attr:`Llm.jobs` is what the server is asked at once
    over the whole run, not in each worker. Nothing at all without a model."""
    llms = list(llms)
    if not llms:
        yield
        return
    servers = [_server(llm.url, llm.serve, llm.serve_mib)
               for llm in llms if llm.api == "openai" and llm.serve]
    os.makedirs(slots_dir, exist_ok=True)
    runcontext.settle(SLOTS_VARIABLE, slots_dir)
    try:
        with modelserver.held_for_run(servers, log):
            yield
    finally:
        runcontext.forget(SLOTS_VARIABLE)
        shutil.rmtree(slots_dir, ignore_errors=True)


def _refused(url: str) -> bool:
    """Whether the connection to the server at ``url`` is refused: nothing
    listens there."""
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/models", timeout=10):
            pass
    except urllib.error.URLError as error:
        return isinstance(error.reason, ConnectionRefusedError)
    except OSError:
        pass
    return False


def _listing(url: str, key: str = "") -> dict[str, int] | None:
    """The models the server at ``url`` lists, in its order, each with the
    window it serves it with (``max_model_len``, 0 where it says none). None
    when it does not answer; nothing listed when it answers with an error, as
    a hosted API that keeps its list to itself does."""
    request = urllib.request.Request(url.rstrip("/") + "/models")
    if key:
        request.add_header("Authorization", "Bearer " + key)
    try:
        with urllib.request.urlopen(request, timeout=10) as reply:
            body = json.loads(reply.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError:
        return {}
    except (OSError, ValueError):
        return None
    entries = body.get("data") if isinstance(body, dict) else None
    listed = {}
    for entry in entries if isinstance(entries, list) else []:
        if isinstance(entry, dict) and entry.get("id"):
            window = entry.get("max_model_len")
            listed[str(entry["id"])] = window if isinstance(window, int) \
                and window > 0 else 0
    return listed


def _picture(path: str) -> tuple[str, str]:
    """The picture at ``path`` as (media type, base64). LlmError for a file
    that is none of the kinds every vision API takes."""
    try:
        with open(path, "rb") as handle:
            data = handle.read()
    except OSError as error:
        raise LlmError("the picture %s cannot be read: %s" % (path, error)) from error
    if data.startswith(b"\xff\xd8\xff"):
        kind = "image/jpeg"
    elif data.startswith(b"\x89PNG"):
        kind = "image/png"
    elif data[:4] == b"GIF8":
        kind = "image/gif"
    elif data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        kind = "image/webp"
    else:
        raise LlmError("%s is not a JPEG, PNG, GIF or WebP picture" % path)
    return kind, base64.b64encode(data).decode("ascii")


def is_local(url: str) -> bool:
    """Whether the model at ``url`` runs on this machine or its network rather
    than as a hosted API. No address is the protocol's own hosted endpoint.

    Read off the host: a loopback, private or Tailscale address, a name
    without a dot (a machine on the LAN), one of :data:`_LOCAL_SUFFIXES`, or
    a name that resolves to local addresses only. A name that does not
    resolve is taken as local, the cautious side: a local server is only
    queued for, a hosted one is never waited on.
    """
    if not url:
        return False
    host = (urllib.parse.urlsplit(url if "//" in url else "//" + url).hostname
            or "").lower().rstrip(".")
    if not host or host == "localhost" or "." not in host and ":" not in host \
            or host.endswith(_LOCAL_SUFFIXES):
        return True
    try:
        return _local_address(ipaddress.ip_address(host))
    except ValueError:
        pass
    try:
        found = socket.getaddrinfo(host, None)
    except (OSError, UnicodeError):
        return True
    addresses = {str(entry[4][0]).split("%", 1)[0] for entry in found}
    return bool(addresses) and all(_local_address(ipaddress.ip_address(address))
                                   for address in addresses)


def _local_address(address) -> bool:
    return (address.is_loopback or address.is_private or address.is_link_local
            or address.version == 4 and address in _SHARED_SPACE)


def preflight(llm: Llm, program: str, purpose: str = "") -> bool:
    """Whether what asking ``llm`` goes through is here - the ``anthropic``
    package, or curl - after saying what is missing where it is not. With
    ``purpose``, a harness listed and none installed is warned about: what
    it was for (``purpose``) is asked without web search."""
    skip = tooldeps.preflight_skipped()
    if purpose and llm.harnesses and llm.api == "openai" \
            and not llmharness.installed(llm.harnesses):
        sys.stderr.write("\nWarning: %s lists %s, and none is installed: "
                         "%s without web search.\n"
                         % (llm.name, ", ".join(each.program for each in llm.harnesses),
                            purpose))
    if llm.api == "anthropic":
        return not tooldeps.require_python_module(
            "anthropic", program, "asks Claude (pip install anthropic)",
            skip_preflight=skip)
    return not tooldeps.require_tools(program, ["curl"], skip_preflight=skip)


def usable(llm: Llm) -> bool:
    """Whether ``llm`` can be asked without a word: its protocol's package
    is here. For a model a step only uses where it can."""
    return llm.api != "anthropic" or importlib.util.find_spec("anthropic") is not None


def _positive(entry: dict, field: str, default: int,
              said: Callable[[str], str]) -> int:
    value = str(entry.get(field) or "").strip()
    if not value:
        return default
    if not value.isdigit() or int(value) < 1:
        raise LlmError("%s is %r; it takes a whole number above 0"
                       % (said(field), value))
    return int(value)


def _strip_thinking(text: str) -> str:
    """``text`` with any ``<think>...</think>`` block or leading thinking
    before a stray ``</think>`` removed."""
    text = _THINKING.sub("", text)
    if _THINKING_TAIL.search(text):
        text = _THINKING_TAIL.split(text)[-1]
    return text.strip()


def _unescaped(text: str) -> str:
    """``text`` without the backslashes JSON does not know."""
    return _STRAY_ESCAPE.sub(r"\1", text)


def longest_json(text: str):
    """The JSON object or array a model answered with, wherever in the text
    it is - after a preamble, inside a fenced block, its stray backslashes
    stripped. None when there is none.

    Where the text holds several, the longest is the answer: a model that
    talks about its answer quotes bits of it - ``"show": []`` - before
    giving it whole.

    Read this way rather than asked for as a response format, which half the
    servers refuse: every model that can follow the prompt at all writes the
    JSON, and most of the rest is talk around it.
    """
    # Repaired before it is read: skipping the object a stray escape is in
    # would hand back a smaller one from inside it.
    text = _unescaped(text)
    decoder = json.JSONDecoder()
    found, longest, start = None, 0, 0
    for match in re.finditer(r"[\[{]", text):
        if match.start() < start:
            continue
        try:
            value, end = decoder.raw_decode(text, match.start())
        except ValueError:
            continue
        if end - match.start() > longest:
            found, longest = value, end - match.start()
        start = end
    return found


def json_strings(text: str, count: int) -> list[str] | None:
    """``count`` strings out of a JSON array the model answered with - fence
    and stray backslashes stripped - or None when the answer is not one."""
    items = _json_array(text)
    if items is None or len(items) != count \
            or not all(isinstance(item, str) for item in items):
        return None
    return items


def json_objects(text: str, count: int) -> list[str] | None:
    """``count`` JSON objects out of a JSON array the model answered with,
    each as its own JSON text - or None when the answer is not one."""
    items = _json_array(text)
    if items is None or len(items) != count \
            or not all(isinstance(item, dict) for item in items):
        return None
    return [json.dumps(item, ensure_ascii=False) for item in items]


def _json_array(text: str) -> list | None:
    """The JSON array the model answered with - fence and stray backslashes
    stripped - or None."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end <= start:
        return None
    snippet = text[start:end + 1]
    try:
        items = json.loads(snippet)
    except ValueError:
        try:
            items = json.loads(_unescaped(snippet))
        except ValueError:
            return None
    return items if isinstance(items, list) else None
