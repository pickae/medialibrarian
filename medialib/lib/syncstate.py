"""What is remembered of each provider of a watch history between two runs: one
file a provider and account, whichever other provider it was synced with.

It holds what the provider asked to be given by its next read, and the ids TMDb
gave the films it lists without one.

The file is worth more than the time it saves. A media server dates a film to
the moment it is told that the film was watched, and only this file knows which
days those are. So a file that is there and cannot be read is an error, and
never taken for none.
"""

from __future__ import annotations

import json
import os
import re
from typing import NamedTuple

from medialib.lib import safety

__all__ = ["Kept", "path_for", "load", "save"]


class Kept(NamedTuple):
    path: str
    # What the last read or write left for the next read, None before the first.
    read: dict | None
    # The (tmdb, imdb) of a film by its title and year, both "" for one TMDb
    # could not name.
    ids: dict


def path_for(directory: str, provider: str, account: str) -> str:
    """The file of one account of a provider."""
    account = re.sub(r"[^\w.-]", "_", account)
    return os.path.join(directory, "-".join(filter(None, (provider, account)))
                        + ".json")


def load(path: str) -> Kept:
    """ValueError for a file that is not one :func:`save` wrote."""
    if not os.path.lexists(path):
        return Kept(path, None, {})
    try:
        with open(path, encoding="utf-8") as handle:
            entries = json.load(handle)
        read = entries["read"]
        ids = {name: tuple(pair) for name, pair in entries["ids"].items()}
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise ValueError('"%s" cannot be read: %s' % (path, error)) from error
    if not isinstance(read, dict | None):
        raise ValueError('"%s" cannot be read: not a state of a sync' % path)
    return Kept(path, read, ids)


def save(kept: Kept) -> None:
    safety.write_text(kept.path, json.dumps(
        {"read": kept.read, "ids": kept.ids}, ensure_ascii=False) + "\n")
