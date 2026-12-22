"""One request over HTTP: how curl is told of it, when it goes out, and what
came of it.

curl is told everything on stdin (``--config -``), never in argv: a request
can carry a key, and /proc/<pid>/cmdline is readable by every account on the
machine.

A request to a website waits for its turn in the one queue (:mod:`webqueue`)
where it is given a pacer, and what the site answered is heard there. One to a
server of the user's own (``own``) is neither: it is asked as fast as it
answers.
"""

from __future__ import annotations

import subprocess
from collections.abc import Iterable
from typing import NamedTuple

from medialib.lib import webqueue

__all__ = ["Reply", "config_value", "fetch"]

# The escapes a curl config file's double-quoted value has, and all it has.
_CONFIG_ESCAPES = (("\\", "\\\\"), ('"', '\\"'), ("\t", "\\t"),
                   ("\n", "\\n"), ("\r", "\\r"), ("\v", "\\v"))


def config_value(text: str) -> str:
    """One value as a curl config file spells it: double-quoted, with the six
    escapes that syntax has applied."""
    for character, escape in _CONFIG_ESCAPES:
        text = text.replace(character, escape)
    return '"' + text + '"'


class Reply(NamedTuple):
    """What came of a request."""

    # The answer, or None when there was none: no network, an error status, a
    # site left to rest.
    body: bytes | None
    # What curl said of it, where there was none.
    error: str = ""
    # Whether the site answered that it has no such thing.
    not_there: bool = False

    @property
    def text(self) -> str | None:
        return None if self.body is None \
            else self.body.decode("utf-8", "replace")


def fetch(url: str, params: Iterable[tuple] = (), *,
          pacer: webqueue.Pacer | None = None, own: bool = False,
          method: str = "GET", data: str | None = None,
          headers: Iterable[str] = (), agent: str = "", seconds: int = 30,
          follow: bool = False, into: str = "",
          options: Iterable[str] = ()) -> Reply:
    """Ask ``url`` once, given up on after ``seconds``.

    ``params`` go in the address, url-encoded - or in the body of a POST,
    which ``data`` is where it is given. ``into`` is a file the answer is
    written to, ``body`` then being empty. ``options`` are further lines of
    curl's config.
    """
    lines = ["url = " + config_value(url),
             "request = " + config_value(method),
             "fail", "silent", "show-error", "max-time = %d" % seconds]
    if data is not None:
        lines.append("data-binary = " + config_value(data))
    elif method != "POST":
        lines.append("get")
    lines += ["data-urlencode = " + config_value("%s=%s" % (key, value))
              for key, value in params]
    lines += ["header = " + config_value(header) for header in headers]
    if agent:
        lines.append("user-agent = " + config_value(agent))
    if follow:
        lines.append("location")
    if into:
        lines.append("output = " + config_value(into))
    lines += options
    try:
        if pacer is not None:
            pacer.wait(url)
        done = subprocess.run(["curl", "--config", "-"],
                              input="\n".join(lines).encode("utf-8"),
                              capture_output=True)
    except OSError as error:
        return Reply(None, str(error))
    if not own:
        webqueue.heard(url, done)
    if done.returncode != 0:
        return Reply(None, done.stderr.decode("utf-8", "replace").strip()
                     or "curl exited %d" % done.returncode,
                     webqueue.not_there(done))
    return Reply(done.stdout)
