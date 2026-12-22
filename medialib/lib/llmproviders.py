"""One request to a model, over each of the two wire protocols: the Chat
Completions request every openai-protocol server takes, sent with curl, and
the Messages request to Claude, through the official ``anthropic`` package.

Each takes a configured :class:`medialib.lib.llmclient.Llm`, a system and a
user prompt and any pictures, and answers with the text and the tokens the
model reported writing and reading. Everything around the one request -
choosing the server, holding a slot, retrying, taking the thinking out of the
answer - is the client's; what a request can end in, and how long it may take,
is :mod:`medialib.lib.llmrequest`'s.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import typing
from collections.abc import Callable, Sequence

from medialib.lib import settings, tmdbclient
from medialib.lib.llmrequest import (
    LlmError,
    _PermanentLlmError,
    _QueueFullError,
    _request_seconds,
    _UnavailableError,
)

if typing.TYPE_CHECKING:
    from medialib.lib.llmclient import Llm

# What a picture is counted as against the window, in tokens: about what a
# vision model makes of one picture scaled to a thousand pixels.
PICTURE_TOKENS = 1500

# How hard Claude thinks when the model is given no effort of its own (see
# medialib.lib.llmclient.THOROUGH_EFFORT, the one it is given to do more).
DEFAULT_ANTHROPIC_EFFORT = "medium"

# The setting for how many web searches one Claude request may make, when it
# may search.
MAX_SEARCHES_VARIABLE = "llmMaxSearches"

# How many times a Claude request whose searching ran past the API's own turn
# limit is resumed before what it has is taken.
MAX_CONTINUATIONS = 3

# The most a reply may run to. An outline is a few kilobytes of JSON; the
# headroom is for a model that reasons before it answers, which can spend
# tens of thousands of tokens on a long transcript - and a server left to its
# own default (8192 is common) cuts the answer off before the JSON.
MAX_OUTPUT_TOKENS = 32768
MIN_OUTPUT_TOKENS = 4096

# The names the output limit goes by, in the order they are tried: the one
# nearly every server takes, the one OpenAI's reasoning models insist on, and
# none at all for a server that takes neither. A server refusing one moves the
# run on to the next for every later request.
_LIMIT_FIELDS = ("max_tokens", "max_completion_tokens", "")


def _image_parts(prompt: str, pictures: Sequence[tuple[str, str]],
                 numbered: bool, make_part: Callable[[tuple[str, str]], dict]) -> list[dict]:
    """The content parts of a user message carrying ``pictures`` and ``prompt``:
    pictures before the prompt by default, or the prompt first and each picture
    after its ``Image N:`` label when ``numbered`` is set."""
    if not numbered:
        return [*(make_part(picture) for picture in pictures),
                {"type": "text", "text": prompt}]
    parts: list[dict] = [{"type": "text", "text": prompt}]
    if len(pictures) == 1:
        parts.append(make_part(pictures[0]))
        return parts
    for number, picture in enumerate(pictures, 1):
        parts.append({"type": "text", "text": "Image %d:" % number})
        parts.append(make_part(picture))
    return parts


def _reported_tokens(usage) -> tuple[int | None, int | None]:
    """(written, read) token counts from an OpenAI-style ``usage`` object."""
    if not isinstance(usage, dict):
        return None, None
    written = usage.get("completion_tokens")
    if not isinstance(written, int):
        written = usage.get("output_tokens")
    read = usage.get("prompt_tokens")
    if not isinstance(read, int):
        read = usage.get("input_tokens")
    return (written if isinstance(written, int) else None,
            read if isinstance(read, int) else None)


def _ask_openai(
    llm: Llm, system: str, prompt: str,
    pictures: Sequence[tuple[str, str]] = (), *, numbered: bool = False,
    options: dict | None = None, max_tokens: int | None = None,
) -> tuple[str, int | None] | tuple[str, int | None, int | None]:
    """One Chat Completions request through curl, with ``pictures`` as
    ``image_url`` parts of the user's message where there are any.

    Nothing beyond the messages and an output limit is asked for - no
    temperature, no response format - because each of those is refused by
    some server this protocol is meant to reach, and the answer is read
    leniently instead (:func:`medialib.lib.llmclient.longest_json`). What one
    server takes and another does not - how hard to think, a sampling setting -
    is the user's to add, in :data:`medialib.lib.llmclient.OPTIONS_VARIABLE`,
    except the ``reasoning_effort`` a model
    given instructions (:meth:`Llm.following`) sends over it, and any per-call
    ``options`` a caller merges in. The limit is ``max_tokens`` when given, or
    what the window has left after the prompt, up to :data:`MAX_OUTPUT_TOKENS`,
    under whichever of :data:`_LIMIT_FIELDS` the server takes.

    The body goes in a file and the key in the config on stdin: /proc shows
    every account an argv, and a transcript is too long for one anyway.
    """
    while True:
        tried = llm.limit_field
        try:
            if pictures or numbered or options is not None or max_tokens is not None:
                return _post_openai(llm, system, prompt, tried, pictures,
                                    numbered=numbered, options=options,
                                    max_tokens=max_tokens)
            return _post_openai(llm, system, prompt, tried)
        except _LimitRefused:
            # Requests running side by side can all be refused the same name;
            # each moves the run one past the name it sent, not one further.
            llm.limit_field = max(llm.limit_field, tried + 1)


class _LimitRefused(Exception):
    """The server refused the name the output limit was sent under."""


def _post_openai(
    llm: Llm, system: str, prompt: str, tried: int,
    pictures: Sequence[tuple[str, str]] = (), *, numbered: bool = False,
    options: dict | None = None, max_tokens: int | None = None,
) -> tuple[str, int | None, int | None]:
    request: dict = dict(llm.options)
    if options:
        request.update(options)
    if llm.effort:
        request["reasoning_effort"] = llm.effort
    asked: str | list = prompt
    if pictures:
        asked = _image_parts(
            prompt, pictures, numbered,
            lambda picture: {"type": "image_url",
                             "image_url": {"url": "data:%s;base64,%s" % picture}})
    messages = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": asked}]
    request.update({"model": llm.model, "messages": messages})
    limit_field = _LIMIT_FIELDS[min(tried, len(_LIMIT_FIELDS) - 1)]
    if limit_field and not any(name in request for name in _LIMIT_FIELDS if name):
        if max_tokens is not None:
            request[limit_field] = max_tokens
        else:
            left = llm.context_tokens - (len(system) + len(prompt)) // 3 \
                - PICTURE_TOKENS * len(pictures)
            request[limit_field] = max(MIN_OUTPUT_TOKENS, min(MAX_OUTPUT_TOKENS, left))
    body = json.dumps(request, ensure_ascii=False)
    descriptor, body_file = tempfile.mkstemp(prefix="llmclient.", suffix=".json")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(body)
        value = tmdbclient._config_value
        lines = ["url = " + value(llm.url + "/chat/completions"),
                 "request = \"POST\"", "silent", "show-error",
                 "max-time = %d" % _request_seconds(),
                 'header = "Content-Type: application/json"',
                 "data-binary = " + value("@" + body_file),
                 'write-out = "\\n%{http_code}"']
        if llm.key:
            lines.append("header = " + value("Authorization: Bearer " + llm.key))
        try:
            proc = subprocess.run(["curl", "--config", "-"],
                                  input="\n".join(lines).encode("utf-8"),
                                  capture_output=True)
        except OSError as error:
            raise LlmError("curl could not be started: %s" % error) from error
    finally:
        try:
            os.remove(body_file)
        except OSError:
            pass
    if proc.returncode != 0:
        detail = "%s: %s" % (llm.url, proc.stderr.decode("utf-8", "replace").strip()
                             or "curl exited %d" % proc.returncode)
        # 7: the connection was refused - nothing listens there.
        raise (_UnavailableError if proc.returncode == 7 else LlmError)(detail)
    text, _, status = proc.stdout.decode("utf-8", "replace").rpartition("\n")
    if status == "400" and limit_field and re.search(
            r"max_(completion_)?tokens|unsupported parameter|unrecognized",
            text, re.IGNORECASE):
        raise _LimitRefused()
    if not status.startswith("2"):
        detail = "%s answered HTTP %s: %s" % (llm.url, status, _error_text(text))
        # A local server's queue is full: the run's own requests filled it.
        # A hosted API's rate limit is waited out like any other failure.
        if status == "429" and llm.local:
            raise _QueueFullError(detail)
        if status.startswith("4") and status not in ("408", "429"):
            raise _PermanentLlmError(detail)
        raise LlmError(detail)
    try:
        reply = json.loads(text)
        message = reply["choices"][0]["message"]
    except (ValueError, KeyError, IndexError, TypeError) as error:
        raise LlmError("%s: not a chat completion: %s" % (llm.url, text[:200])) from error
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, list):
        content = "".join(part.get("text", "") for part in content
                          if isinstance(part, dict))
    written, read = _reported_tokens(reply.get("usage") if isinstance(reply, dict) else None)
    return content or "", written, read


def _error_text(body: str) -> str:
    """What a server said went wrong, out of its error body when there is one."""
    try:
        error = json.loads(body).get("error")
    except (ValueError, AttributeError):
        return body.strip()[:300]
    if isinstance(error, dict):
        return str(error.get("message") or error)[:300]
    return str(error or body)[:300]


def _ask_anthropic(
    llm: Llm, system: str, prompt: str,
    pictures: Sequence[tuple[str, str]] = (), *, numbered: bool = False,
    max_tokens: int | None = None,
) -> tuple[str, int | None, int | None]:
    """One Messages request through the official SDK, streamed, because a long
    transcript is a long request; ``pictures`` go as image blocks (before the
    prompt by default, or numbered after it when ``numbered`` is set).

    The key is the setting when there is one, and otherwise whatever the SDK
    finds itself (ANTHROPIC_API_KEY, a login profile). A refusal is retried on
    another model by the API itself (the fallbacks), and one that still stands
    is no answer.

    With :attr:`Llm.search` the model may search the web, which Anthropic runs
    on its side. A turn that searches past the API's own limit comes back
    paused and is sent again as it stands, which resumes it.
    """
    try:
        import anthropic
    except ImportError as error:
        raise LlmError("the Python \"anthropic\" package is not installed") from error
    options: dict = {}
    if llm.key:
        options["api_key"] = llm.key
    if llm.url:
        options["base_url"] = llm.url
    client = anthropic.Anthropic(timeout=_request_seconds(), **options)
    request: dict = {}
    if llm.search:
        request["tools"] = [{"type": "web_search_20260209", "name": "web_search",
                             "max_uses": int(settings.number(
                                 MAX_SEARCHES_VARIABLE, least=1.0))}]
    content: str | list = prompt
    if pictures:
        content = _image_parts(
            prompt, pictures, numbered,
            lambda picture: {"type": "image", "source": {
                "type": "base64", "media_type": picture[0], "data": picture[1]}})
    messages: list = [{"role": "user", "content": content}]
    tokens: int | None = None
    read: int | None = None
    limit = max_tokens if max_tokens is not None else MAX_OUTPUT_TOKENS
    for _ in range(MAX_CONTINUATIONS + 1):
        try:
            with client.beta.messages.stream(
                    model=llm.model, max_tokens=limit,
                    system=system, messages=messages,
                    output_config={"effort": _anthropic_effort(llm.effort)},
                    betas=["server-side-fallback-2026-07-01"],
                    fallbacks="default", **request) as stream:
                message = stream.get_final_message()
        except anthropic.APIStatusError as error:
            refused = (400 <= error.status_code < 500
                       and error.status_code not in (408, 429))
            raise (_PermanentLlmError if refused else LlmError)(
                "the Claude API answered HTTP %d: %s"
                % (error.status_code, error.message)) from error
        except anthropic.APIConnectionError as error:
            raise LlmError("the Claude API could not be reached: %s" % error) from error
        usage = getattr(message, "usage", None)
        written = getattr(usage, "output_tokens", None)
        if isinstance(written, int):
            tokens = (tokens or 0) + written
        seen = getattr(usage, "input_tokens", None)
        if isinstance(seen, int):
            read = (read or 0) + seen
        if message.stop_reason != "pause_turn":
            break
        messages = [{"role": "user", "content": content},
                    {"role": "assistant", "content": message.content}]
    if message.stop_reason == "refusal":
        raise LlmError("the model declined to answer")
    return "".join(block.text for block in message.content if block.type == "text"), tokens, read


def _anthropic_effort(effort: str) -> str:
    """The effort Claude is asked at for a model asked at ``effort``
    (already one it takes, :meth:`medialib.lib.llmclient.Llm.at_effort`)."""
    return effort or DEFAULT_ANTHROPIC_EFFORT
