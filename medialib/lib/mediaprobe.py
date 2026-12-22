"""What ffprobe says about a media file.

A file it cannot read, or an ffprobe that is not there, answers nothing: ""
for text, 0 for a length and {} for a document. ffprobe's own complaint and
its exit status are not kept.
"""

from __future__ import annotations

import json
import os

from medialib.lib import formatting, toolcapture

__all__ = ["document", "output", "seconds", "value"]


def output(path: str, *options: str, errors: str = "replace") -> str:
    """What ffprobe prints about ``path`` for ``options``. ``errors`` is
    :meth:`bytes.decode`'s, for a tag that is no UTF-8.

    The file is named from the root: a relative name that starts with
    ``Name: ...`` is taken by ffprobe for a URL of protocol "Name"."""
    return toolcapture.stdout_of(
        ["ffprobe", "-v", "quiet", *options, os.path.abspath(path)],
        errors=errors)


def value(path: str, entry: str, streams: str = "") -> str:
    """One field, such as ``stream=codec_name``: of the first of ``streams``
    (``a:0``) where several answer."""
    chosen = ("-select_streams", streams) if streams else ()
    return output(path, *chosen, "-show_entries", entry,
                  "-of", "default=nk=1:nw=1").partition("\n")[0].strip()


def seconds(path: str) -> float:
    """How long the file is, by its container's own figure."""
    return formatting.awk_number(value(path, "format=duration"))


def document(path: str, *options: str, errors: str = "replace") -> dict:
    """What ffprobe says for ``options``, as the document it prints."""
    try:
        found = json.loads(output(path, *options, "-of", "json",
                                  errors=errors) or "{}")
    except ValueError:
        return {}
    return found if isinstance(found, dict) else {}
