"""Asking a model through an agent harness: a program that wraps the model in
tools - web search and fetch, and no others (:func:`_opencode_config`) - and
runs the loop of looking things up that a bare chat server cannot.

A local server behind the openai protocol only ever sees the transcript, so it
cannot check how a speaker's name is spelled. The same model asked through a
harness can. Which harnesses a user has is the setting
:data:`HARNESS_VARIABLE`, a comma list of :class:`Harness` names, the preferred
first; the model the harness asks is :data:`MODEL_VARIABLE`, named as that
harness names models.

How hard the model thinks is the task's, not the harness's: a request asked
at an effort names it as the model's variant, ``provider/model#high`` in
opencode (:func:`model_at`). Opencode gives a model that reasons the variants
``low``, ``medium`` and ``high``; any other effort is a variant the user
defines under the model in their own ``opencode.json``, and until they do the
request is asked at the model's default and the run says so, once.

A harness can let the model hand parts of its work to subagents, which run
at once. Where the user's setup runs them at no cost worth counting - a local
server with lanes to spare - and a task's request has parts that can be looked
into apart, the system prompt says so (:func:`subagent_hint`). Told nothing,
the model works through a series' episodes one after the other; told, it
shares them out about half the time. The session may then start one kind of
subagent, as limited as itself (:data:`LOOKUP_HELPER`), and no other.

Every request is one throwaway session. A harness keeps its sessions where its
own interface lists them, so each one is removed again the moment its answer
is read - and made hidden when it starts, for the case that the run is killed
before it can be removed - or a user opening the harness for real would find
it buried in hundreds of chapter or cover requests.

The pages a session fetches are its model's to choose, and it is told nothing
of the pace the code's own requests keep to (:mod:`webqueue`). Each fetch is
recorded there as the harness reports it, so a request the run sends to the
same site soon after waits out its gap from the model's.

A site that complains - too many requests, or it refuses the fetch - is left
alone there too, and the web search (:data:`SEARCH_SITE`) like a site. The
model is told not to ask one again (:data:`WEB_MANNERS`), and need not be
trusted to: a session may not fetch from a site that is being left alone, for
as long as it is (:class:`_Session`), whichever session or command it
complained to.

What the session did - the prompt, the tools it called, the pages it fetched,
the answer - is what a run's author needs to judge it, so each session is
exported into the run's own folder under `logs/llm/` (:func:`session_dir`)
just before it is deleted.
"""

from __future__ import annotations

import enum
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterable
from typing import NamedTuple

from medialib import commands
from medialib.lib import errorlog, runlog, webqueue

__all__ = ["HARNESS_VARIABLE", "MODEL_VARIABLE", "Harness", "HarnessError",
           "HarnessUnavailable", "Answer", "parse", "installed", "model_at",
           "subagent_hint", "ask", "ask_counted", "LOOKUP_AGENT",
           "LOOKUP_HELPER", "STEP_TOKENS", "WEB_MANNERS", "SEARCH_SITE"]

HARNESS_VARIABLE = "llmHarness"
MODEL_VARIABLE = "llmHarnessModel"

# What the sessions are called, so a leftover one is recognisable: each use
# of the model names its own (:func:`session_title`).
SESSION_TITLE = "medialib chapter request"


def session_title(purpose: str) -> str:
    """What a session asked for ``purpose`` - "chapter", "cover" - is called."""
    return "medialib %s request" % (purpose or "model")

# What the harness is told to do with the prompt file. The file holds the
# whole request - system prompt, instructions, transcript - because a
# transcript is longer than one argument can be.
_MESSAGE = ("The attached file is your complete task: read it and do exactly "
            "what it says. You may look things up online with your tools where "
            "its instructions call for it. Reply with the answer the file asks "
            "for, in the form it asks for, and nothing else.")


# What every session is told of the sites it asks. The code holds it to it
# (:func:`_web_rules`), which the model sees as a tool that is denied.
WEB_MANNERS = (
    "Be polite to the sites you ask. One that answers 429 (too many requests), "
    "403 (forbidden) or 503 is asking to be left alone: do not ask it again, "
    "in other words or at another address, and do not go through a proxy to "
    "it. The same goes for the web search when it is rate limited. \"Permission "
    "denied\" means the site, or the search, is closed to you for now. Go on "
    "with other sources, and when they do not have it, answer from what you "
    "have.")

# What the harness's web search is called in the request queue: which site is
# behind it is the harness's to know.
SEARCH_SITE = "web-search"


class HarnessError(Exception):
    """The harness could not be run, or did not answer."""


class HarnessUnavailable(HarnessError):
    """The model's server refused the session: nothing listens there, or its
    queue is full."""


class HarnessTimeout(HarnessError):
    """The session did not answer within its time. Not asked again: a session
    searches and reads for as long as it is let, so a second one would most
    likely run out of time the same way, at the same cost."""


class _VariantUnavailable(HarnessError):
    """The harness has no variant of the model by the name it was asked for."""


class Harness(enum.Enum):
    """The harnesses a model can be asked through. The value is the name a
    setting gives it, and the program that is started."""

    OPENCODE = "opencode"

    @property
    def program(self) -> str:
        return self.value


def parse(text: str) -> tuple[Harness, ...]:
    """The harnesses a setting lists, in its order. HarnessError on a name that
    is none of :class:`Harness`."""
    found: list[Harness] = []
    for name in (text or "").split(","):
        name = name.strip().lower()
        if not name:
            continue
        try:
            harness = Harness(name)
        except ValueError:
            raise HarnessError("%s names %r; it takes %s" % (
                HARNESS_VARIABLE, name,
                ", ".join(each.value for each in Harness))) from None
        if harness not in found:
            found.append(harness)
    return tuple(found)


def installed(harnesses: tuple[Harness, ...]) -> Harness | None:
    """The first of ``harnesses`` whose program is on the PATH."""
    return next((each for each in harnesses if shutil.which(each.program)), None)


def model_at(model: str, effort: str) -> str:
    """``model`` as the harness is asked for it at ``effort``: its variant of
    that name. ``model`` itself where there is no effort, no model to have a
    variant of, or the model already names a variant - the user's pick."""
    if not effort or not model or "#" in model:
        return model
    return "%s#%s" % (model, effort)


def subagent_hint(count: int, parts: str) -> str:
    """What the model is told when it may share ``parts`` - "the episodes" -
    out among ``count`` subagents at once. A request with only one of them
    reads past it. Its answers return on their own, and a harness run has
    nobody to answer a question: told neither, a model was seen to poll for
    the answers and to ask whether to go on."""
    return ("This setup runs up to %d subagents at once, at no extra cost. "
            "Where this task lists several of %s, they can be looked into apart "
            "once what they share is known: after a first look at that, hand "
            "them to subagents with your subagent (task) tool, as the "
            "%s agent, several calls in "
            "one message so they run at once - each a few of them, with "
            "everything it needs from this task in its prompt, answering in this "
            "task's form - and merge their answers into yours. Their answers "
            "come back to you by themselves; do not wait for them in a loop. "
            "Nobody can answer questions: decide yourself."
            % (count, parts, LOOKUP_HELPER))


# The variants found missing, so each is said once a run.
_MISSING: set[tuple[str, str]] = set()


class Answer(NamedTuple):
    """What a session answered, and the tokens its model wrote and read for
    it: None for each where the harness did not say."""

    text: str
    written: int | None = None
    read: int | None = None


def ask(harness: Harness, model: str, system: str, prompt: str,
        timeout: float, title: str = SESSION_TITLE, effort: str = "",
        subagents: bool = False, step_tokens: int = 0) -> str:
    """The text ``harness`` answers to ``system`` and ``prompt`` with ``model``
    reasoning at ``effort`` (:func:`model_at`), in a session called ``title``
    that is gone again when this returns. Where the harness has no such
    variant, it is asked again at the model's default, and that is said.
    ``subagents`` lets the session start subagents, for a request whose
    system prompt carries :func:`subagent_hint`. ``step_tokens`` is the most
    the model may write in one step (:data:`STEP_TOKENS`), 0 for what the
    harness gives it. HarnessError when it cannot be run, fails, or says
    nothing."""
    return ask_counted(harness, model, system, prompt, timeout, title,
                       effort, subagents, step_tokens).text


def ask_counted(harness: Harness, model: str, system: str, prompt: str,
                timeout: float, title: str = SESSION_TITLE,
                effort: str = "", subagents: bool = False,
                step_tokens: int = 0) -> Answer:
    """:func:`ask`, with the tokens the session's model wrote and read."""
    asked = model_at(model, effort)
    try:
        return _ask(harness, asked, system, prompt, timeout, title, subagents,
                    step_tokens)
    except _VariantUnavailable:
        if asked == model:
            raise
    if (model, effort) not in _MISSING:
        _MISSING.add((model, effort))
        runlog.warn(
            "%s has no %r variant of %s, so it was asked at the model's own "
            "default effort, not %s. To send %s, define the variant under that "
            "model in opencode.json: \"variants\": {\"%s\": "
            "{\"reasoningEffort\": \"%s\"}}" % (
                harness.program, effort, model, effort, effort, effort, effort))
    return _ask(harness, model, system, prompt, timeout, title, subagents,
                step_tokens)


def _ask(harness: Harness, model: str, system: str, prompt: str,
         timeout: float, title: str, subagents: bool = False,
         step_tokens: int = 0) -> Answer:
    work = tempfile.mkdtemp(prefix="llmharness.")
    session = ""
    try:
        with open(os.path.join(work, "task.md"), "w", encoding="utf-8") as handle:
            handle.write("%s\n\n%s\n\n---\n\n%s\n"
                         % (system, _manners(), prompt))
        try:
            if harness is Harness.OPENCODE:
                proc = _opencode(work, model, timeout, title, subagents,
                                 step_tokens)
                session = _opencode_session(proc.stdout)
                if proc.returncode != 0:
                    _raise_session_error(proc.stdout)
                    raise HarnessError("opencode: %s" % (
                        proc.stderr.decode("utf-8", "replace").strip()[-300:]
                        or "exited %d" % proc.returncode))
                return Answer(_opencode_answer(proc.stdout),
                              *_opencode_tokens(proc.stdout))
            raise HarnessError("no way to run %s" % harness.value)
        except subprocess.TimeoutExpired as error:
            session = _opencode_session(error.stdout or b"") or session
            raise HarnessTimeout("%s did not answer within %d seconds"
                               % (harness.program, timeout)) from error
        except OSError as error:
            raise HarnessError("%s could not be started: %s"
                               % (harness.program, error)) from error
    finally:
        if session:
            _keep(harness, work, session)
            _forget(harness, work, session, title)
        shutil.rmtree(work, ignore_errors=True)


# The tools a session has: the web's, and nothing else. A lookup is told all
# it may use of the item - its name, metadata, the names of the folders it is
# in, the files beside it - in the task file; given a shell, the model goes
# looking on the machine instead, running find over the whole disk and
# unpacking the very file it was told about, and a lookup that takes a minute
# takes ten. Without a shell it can never start one of these commands again
# either, nor load a skill that would tell it to.
_WEB_ONLY = {"*": "deny", "websearch": "allow", "webfetch": "allow"}

# The agent a session runs as. opencode adds the rules of every config file
# it reads - the user's own included - to every agent, and an agent's own
# rules after them, so only rules that name THIS agent come last: a user's
# global config that lets its own agents use a shell cannot give one to it.
LOOKUP_AGENT = "medialib-lookup"

# The one subagent a session may start, when the setup runs subagents
# (:func:`subagent_hint`): web-only like the session, and unable to start
# subagents of its own. opencode starts subagents through a tool that
# ``"*": "deny"`` denies with the rest, so without this a model told of
# subagents would find it cannot start any.
LOOKUP_HELPER = "medialib-lookup-helper"


# The most tokens a local model may write in one step of a session, its
# reasoning included. A small model can fall into a loop - weighing one choice
# over and over, or repeating a word - and then writes until it is stopped: at
# the limit a user's opencode.json gives the model for their own work, that is
# minutes a step, and a few such steps are the whole lookup's time. A step of a
# lookup is some 600 tokens, and 99 in 100 are under 22000. Past the limit
# opencode tells the model it was cut off and lets it go on.
STEP_TOKENS = 24000


def _manners() -> str:
    """:data:`WEB_MANNERS`, and which sites are being left alone now."""
    closed = sorted(webqueue.resting())
    if not closed:
        return WEB_MANNERS
    sites = [host for host in closed if host != SEARCH_SITE]
    said = []
    if len(sites) < len(closed):
        said.append("The web search is closed now: fetch pages you know of.")
    if sites:
        said.append("Closed now: %s." % ", ".join(sites))
    return " ".join([WEB_MANNERS, *said])


def _web_rules(closed: Iterable[str] = ()) -> dict:
    """:data:`_WEB_ONLY`, less the sites in ``closed``."""
    rules: dict = dict(_WEB_ONLY)
    closed = sorted(closed)
    if SEARCH_SITE in closed:
        rules["websearch"] = "deny"
    fetch = {"*": "allow"}
    for host in closed:
        if host != SEARCH_SITE:
            # The last rule that matches wins. host_of drops a "www.".
            for name in (host, "www." + host):
                fetch["*://" + name] = fetch["*://%s/*" % name] = "deny"
    if len(fetch) > 1:
        rules["webfetch"] = fetch
    return rules


def _opencode_config(subagents: bool, model: str = "",
                     step_tokens: int = 0,
                     closed: Iterable[str] = ()) -> dict:
    """The opencode.json a session's folder holds: web search and fetch for
    every agent, and the session's own agent, which may start
    :data:`LOOKUP_HELPER` and no other subagent when ``subagents``.
    ``step_tokens`` is the output limit of ``model``, for this session only:
    opencode lays the folder's file over the user's own. ``closed`` are the
    sites it may not fetch from."""
    closed = tuple(closed)
    lookup = _web_rules(closed)
    agents: dict = {LOOKUP_AGENT: {
        "mode": "primary",
        "description": "A medialib lookup: web search and fetch only.",
        "permission": lookup}}
    if subagents:
        lookup["task"] = {"*": "deny", LOOKUP_HELPER: "allow"}
        agents[LOOKUP_HELPER] = {
            "mode": "subagent",
            "description": "Looks up part of a medialib lookup on the web.",
            "permission": _web_rules(closed)}
    config = {"$schema": "https://opencode.ai/config.json",
              "permission": _web_rules(closed), "agent": agents}
    provider, _, name = model.partition("#")[0].partition("/")
    if step_tokens and provider and name:
        config["provider"] = {provider: {"models": {
            name: {"limit": {"output": step_tokens}}}}}
    return config


class _Session:
    """What one session may ask the web, kept up with the sites that are being
    left alone: opencode reads its folder's opencode.json again whenever it
    changes, so a site that complains is closed to the session's next step,
    and open again once its rest is over."""

    def __init__(self, work: str, subagents: bool, model: str,
                 step_tokens: int) -> None:
        self.path = os.path.join(work, "opencode.json")
        self.given = (subagents, model, step_tokens)
        self.closed: frozenset[str] | None = None
        self.settle()

    def settle(self) -> None:
        """Write the config where the closed sites have changed: put in place
        whole, so that opencode never reads half of one."""
        closed = frozenset(webqueue.resting())
        if closed == self.closed:
            return
        part = self.path + ".part"
        with open(part, "w", encoding="utf-8") as handle:
            json.dump(_opencode_config(*self.given, closed), handle)
        os.replace(part, self.path)
        self.closed = closed

    def hear(self, line: bytes) -> None:
        """A line of the session's events."""
        if _record_lookup(line):
            self.settle()


def _opencode(work: str, model: str, timeout: float,
              title: str = SESSION_TITLE, subagents: bool = False,
              step_tokens: int = 0):
    """One ``opencode run`` in ``work``, as the finished process.

    ``--auto`` because a run with nobody to ask turns every permission request
    down, and web fetch is one of them. It approves only what is not denied,
    and ``work``'s own opencode.json (:func:`_opencode_config`) denies every
    tool but web search and fetch - and starting :data:`LOOKUP_HELPER`, when
    ``subagents``. The session runs as :data:`LOOKUP_AGENT`. It is created
    archived and titled, so a run that dies before :func:`_forget` leaves one
    that is out of the way and can be told apart."""
    session = _Session(work, subagents, model, step_tokens)
    argv = ["opencode", "run", "--format", "json", "--archived",
            "--title", title, "--auto", "--agent", LOOKUP_AGENT,
            "--file", os.path.join(work, "task.md")]
    if model:
        argv += ["--model", model]
    argv.append(_MESSAGE)
    return _run_reporting(argv, work, timeout, session.hear)


def _run_reporting(argv: list[str], cwd: str, timeout: float,
                   on_line) -> subprocess.CompletedProcess:
    """``subprocess.run(argv, capture_output=True, timeout=timeout)``, with
    each line of the output handed to ``on_line`` as it is written rather than
    once the process is done. TimeoutExpired, with the output so far, as
    ``run`` raises it."""
    process = subprocess.Popen(argv, cwd=cwd, stdin=subprocess.DEVNULL,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out: list[bytes] = []
    err: list[bytes] = []

    def pump_out() -> None:
        assert process.stdout is not None
        for line in process.stdout:
            out.append(line)
            try:
                on_line(line)
            except Exception:  # noqa: BLE001 - a log is no reason to stop
                pass

    def pump_err() -> None:
        assert process.stderr is not None
        err.append(process.stderr.read())

    readers = [threading.Thread(target=pump_out, daemon=True),
               threading.Thread(target=pump_err, daemon=True)]
    for reader in readers:
        reader.start()
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
        for reader in readers:
            reader.join(5)
        raise subprocess.TimeoutExpired(argv, timeout, output=b"".join(out),
                                        stderr=b"".join(err)) from None
    for reader in readers:
        reader.join()
    return subprocess.CompletedProcess(argv, process.returncode,
                                       b"".join(out), b"".join(err))


# A page or a search the site turned away: "status code (429 GET ...)", "Web
# search rate limited (HTTP 429)".
_REFUSED = re.compile(r"(?:status code \(|HTTP )(403|429|503)\b")


def _record_lookup(line: bytes) -> bool:
    """What the session's model asked the web, recorded in the request queue
    with how its site took it; whether ``line`` told of any."""
    found = False
    for event in _events(line):
        part = event.get("part")
        if event.get("type") != "tool_use" or not isinstance(part, dict):
            continue
        state = part.get("state")
        if not isinstance(state, dict):
            continue
        given = state.get("input")
        url: object = None
        if part.get("tool") == "websearch":
            url = SEARCH_SITE
        elif part.get("tool") == "webfetch" and isinstance(given, dict):
            url = given.get("url")
        else:
            continue
        found = True
        error = str(state.get("error") or "")
        # A denied fetch never reached its site.
        if not isinstance(url, str) or not url \
                or error.startswith("Permission denied"):
            continue
        webqueue.record(url)
        refused = _REFUSED.search(error)
        if refused:
            webqueue.complained(url, why="HTTP " + refused.group(1))
        elif state.get("status") == "completed":
            webqueue.answered(url)
    return found


def _events(output: bytes):
    for line in output.decode("utf-8", "replace").splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict):
            yield event


def _opencode_session(output: bytes) -> str:
    return next((str(event["sessionID"]) for event in _events(output)
                 if event.get("sessionID")), "")


# What a session ends on when its model's server refused it: nothing listens
# there, or its queue is full.
_UNAVAILABLE = re.compile(r"ECONNREFUSED|connection refused|queue is full"
                          r"|rate[-_ ]limit|server_overloaded", re.IGNORECASE)


# What a session ends on when the model has no variant by the name asked.
_NO_VARIANT = re.compile(r"variant unavailable", re.IGNORECASE)


def _session_error(event: dict):
    """The error a session's event carries: its own, or the message's."""
    if event.get("type") == "error":
        return event.get("error")
    for holder in (event, event.get("part"), event.get("info")):
        if isinstance(holder, dict) and isinstance(holder.get("error"), dict):
            return holder["error"]
    return None


def _raise_session_error(output: bytes) -> None:
    """The last error a failed session's events name, raised -
    HarnessUnavailable where its server refused it - and nothing where they
    name none."""
    found = None
    for event in _events(output):
        error = _session_error(event)
        if error is not None:
            found = error
    if found is None:
        return
    text = json.dumps(found, ensure_ascii=False)
    status = found.get("status") if isinstance(found, dict) else None
    if _NO_VARIANT.search(text):
        raise _VariantUnavailable("opencode: %s" % text[:300])
    kind = HarnessUnavailable if status == 429 or _UNAVAILABLE.search(text) \
        else HarnessError
    raise kind("opencode: %s" % text[:300])


def _opencode_answer(output: bytes) -> str:
    """The text of the last message that has any: the messages before it are
    the harness thinking aloud between its tool calls."""
    last = ""
    parts: list[str] = []
    for event in _events(output):
        if event.get("type") == "error":
            _raise_session_error(json.dumps(event).encode("utf-8"))
            raise HarnessError("opencode: %s" % json.dumps(event)[:300])
        part = event.get("part")
        if event.get("type") != "text" or not isinstance(part, dict):
            continue
        message = str(part.get("messageID"))
        if message != last:
            last, parts = message, []
        parts.append(str(part.get("text") or ""))
    text = "".join(parts).strip()
    if not text:
        raise HarnessError("opencode answered with no text")
    return text


def _opencode_tokens(output: bytes) -> tuple[int | None, int | None]:
    """(written, read): the tokens the session's steps wrote, reasoning
    included, and read, cached context included, added up from the counts
    each step ends on - the counts opencode's own tokens a second are worked
    out from. (None, None) where no step said."""
    written = read = 0
    counted = False
    for event in _events(output):
        part = event.get("part")
        tokens = part.get("tokens") if isinstance(part, dict) else None
        if event.get("type") != "step_finish" or not isinstance(tokens, dict):
            continue
        cache = tokens.get("cache")
        cache = cache if isinstance(cache, dict) else {}
        try:
            written += int(tokens.get("output") or 0) \
                + int(tokens.get("reasoning") or 0)
            read += int(tokens.get("input") or 0) \
                + int(cache.get("read") or 0) + int(cache.get("write") or 0)
        except (TypeError, ValueError):
            continue
        counted = True
    return (written, read) if counted else (None, None)


def session_dir() -> str:
    """This run's folder for what its model sessions did: `logs/llm/`, then
    the name the run's error and info logs share, without the suffix."""
    name = os.path.splitext(os.path.basename(errorlog.current_file()))[0]
    return os.path.join(commands.script_dir(), "logs", "llm", name)


def _keep(harness: Harness, work: str, session: str) -> None:
    """Export the session into :func:`session_dir`, as the harness writes it.
    Never raises: the log is a copy, and losing it is no reason to lose the
    answer."""
    try:
        done = subprocess.run([harness.program, "session", "export", session],
                              cwd=work, capture_output=True, timeout=120,
                              stdin=subprocess.DEVNULL)
        if done.returncode != 0 or not done.stdout.strip():
            raise OSError("exit %d" % done.returncode)
        folder = session_dir()
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, "%s-%s-%s.json" % (
            time.strftime("%H%M%S"), harness.program, session))
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(errorlog.redact(done.stdout.decode("utf-8", "replace")))
        runlog.detail("kept the %s session in %s" % (harness.program, path))
    except (OSError, subprocess.TimeoutExpired) as error:
        runlog.warn("could not keep the %s session %s: %s"
                    % (harness.program, session, error))


def _forget(harness: Harness, work: str, session: str,
            title: str = SESSION_TITLE) -> None:
    """Delete the session. A failure is said, once, not raised: the answer is
    already in hand, and the session is hidden."""
    try:
        done = subprocess.run([harness.program, "session", "delete", session],
                              cwd=work, capture_output=True, timeout=60,
                              stdin=subprocess.DEVNULL)
        failed = done.returncode != 0
    except (OSError, subprocess.TimeoutExpired):
        failed = True
    if failed:
        sys.stderr.write("  Could not delete the %s session %s (titled %r); it is "
                         "hidden, and can be removed with `%s session delete`.\n"
                         % (harness.program, session, title,
                            harness.program))
