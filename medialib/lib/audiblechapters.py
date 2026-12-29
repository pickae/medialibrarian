"""The names of an audiobook's numbered chapters, from the list Audible has for it.

An audiobook that came from Audible often says which one it is, in a tag or in
its file name (:func:`asin`), while its chapters are only "Chapter 1" to "Chapter
90". Audnexus (:data:`SITE`) gives out the chapter list Audible has under that
number, with the names the publisher gave.

A list is taken only for the recording it was made for (:func:`lined_up`): it is
as long, and every chapter starts where the list says one does. Then only names
change, and only those that say nothing but a number; no start is moved.

A book is sold under one number in some countries and another in others, and a
number is known only where it is sold, so the stores are asked in turn.
"""

from __future__ import annotations

import bisect
import json
import os
import re
from collections.abc import Callable, Mapping, Sequence
from typing import NamedTuple

from medialib.lib import (
    aicontents,
    chapters,
    chaptertitles,
    enums,
    onlinecover,
    runlog,
    settings,
    tagcarry,
    webfetch,
    webqueue,
)

__all__ = ["SWITCH_VARIABLE", "SITE", "SITE_VARIABLE", "STORES", "Published", "asin", "enabled",
           "lined_up", "named_rows", "parsed", "published"]

SWITCH_VARIABLE = "audibleChapters"

SITE = "https://api.audnex.us"
SITE_VARIABLE = "audibleChaptersSite"

# The countries Audible has a store for, the largest first.
STORES = ("us", "uk", "ca", "au", "de", "fr", "it", "es", "in", "jp")

# The tags a book's number is kept in, best first.
_TAGS = ("audible_asin", "asin", "cdek")

_ASIN = re.compile(r"B0[0-9A-Z]{8}|\d{9}[\dX]")

# In a file name it stands in brackets. One made of figures alone is as likely
# something else there.
_IN_NAME = re.compile(r"\[(B0[0-9A-Z]{8})\]")

# Fewer chapters than this agree with a list by chance.
MIN_CHAPTERS = 2

# How far a chapter may start from where the list has it, in ms.
_NEAR_MS = 500

# How long the entries before a chapter's own may run together, in ms: "Book One"
# has a second to itself before its "Chapter 1", and is no chapter in the file.
_HEADING_MS = 3000

# How far the recording's length may be from the list's, in ms.
_LENGTH_MS = 5000

_MAX_TITLE_CHARS = 200

_AUDIO_SUFFIX = re.compile(r"\.(?:%s)$" % "|".join(
    map(re.escape, enums.AUDIO_EXTENSIONS)), re.IGNORECASE)

_PACER = webqueue.Pacer()

# Asks the site for a book's chapters in one store.
Fetch = Callable[[str, str], webfetch.Reply]


class Published(NamedTuple):
    """The chapter list of a book, as Audible plays it."""

    # (start in milliseconds, title), in order.
    chapters: list[tuple[int, str]]
    length: int
    # What Audible says before and after the book, which a file may lack.
    intro: int
    outro: int


def enabled() -> bool:
    """Whether the list is looked for at all: unless the setting says off."""
    return settings.switched_on(SWITCH_VARIABLE)


def _tagged(tags: Mapping[str, str]) -> str:
    for tag in _TAGS:
        number = tags.get(tag, "").strip().upper()
        if _ASIN.fullmatch(number):
            return number
    return ""


def _original(track: str) -> str:
    """The file a converted ``track`` was made from, where convert-and-concat still
    has it: its name may have been cleaned of the number since. Else the track."""
    folder, name = os.path.split(track)
    source, stem = onlinecover.source_folder(folder), os.path.splitext(name)[0]
    if source == folder:
        return track
    return next((entry.path for entry in sorted(os.scandir(source), key=str)
                 if entry.is_file() and os.path.splitext(entry.name)[0] == stem), track)


def asin(audio: str, tracks: Sequence[str] = (),
         probe: Callable[[str], dict[str, str]] = tagcarry.tags_of) -> str:
    """The number Audible has the book ``audio`` under, made from ``tracks`` where
    there are any: by the tags of the first, or by the name of a file or of the
    folder they are in. "" where nothing says."""
    first = _original(tracks[0]) if tracks else audio
    number = _tagged(probe(first))
    if number:
        return number
    for path in (first, audio, os.path.dirname(os.path.abspath(first))):
        named = _IN_NAME.search(os.path.basename(path))
        if named:
            return named.group(1)
    return ""


def parsed(text: str) -> Published | None:
    """The chapter list in the site's answer, None where there is none."""
    try:
        data = json.loads(text)
        found = sorted(
            (int(entry["startOffsetMs"]),
             _AUDIO_SUFFIX.sub("", chaptertitles.clean(entry["title"],
                                                       _MAX_TITLE_CHARS)))
            for entry in data["chapters"])
        names = chaptertitles.calmed([title for _start, title in found])
        found = [(start, name) for (start, _title), name in zip(found, names, strict=True)]
        return Published(found, int(data["runtimeLengthMs"]),
                         int(data.get("brandIntroDurationMs") or 0),
                         int(data.get("brandOutroDurationMs") or 0)) if found else None
    except (ValueError, TypeError, KeyError, AttributeError):
        return None


def _ask(number: str, store: str) -> webfetch.Reply:
    site = os.environ.get(SITE_VARIABLE) or SITE
    return webfetch.fetch("%s/books/%s/chapters" % (site, number),
                          [("region", store)], pacer=_PACER)


def published(number: str, fetch: Fetch = _ask) -> Published | None:
    """The chapter list of the book sold under ``number``, from the first store
    that has it. Any answer but "not here" ends the search."""
    for store in STORES:
        reply = fetch(number, store)
        if reply.text is not None:
            return parsed(reply.text)
        if not reply.not_there:
            runlog.log("    No answer about Audible's chapter list: %s" % reply.error)
            return None
    return None


def lined_up(starts: Sequence[int], length: int, book: Published) -> list[str] | None:
    """The title ``book`` has for each of ``starts``, all in ms, of a recording
    that plays for ``length``. None where it is not that recording, or is divided
    in another way.

    A heading that runs for a moment before the first chapter under it is put in
    front of that: "Book One: Chapter 1"."""
    for before, around in ((book.intro, book.intro + book.outro), (0, 0)):
        if abs(length + around - book.length) > _LENGTH_MS:
            continue
        titles: list[list[str]] = [[] for _start in starts]
        for place, title in book.chapters:
            # The first chapter begins with the file, whatever Audible says first.
            at = max(0, place - before)
            index = bisect.bisect_right(starts, at + _NEAR_MS) - 1
            if index < 0 or at - starts[index] > (
                    _HEADING_MS if titles[index] else _NEAR_MS):
                break
            titles[index].append(title)
        else:
            if all(titles):
                return [": ".join(filter(None, told)) for told in titles]
    return None


def named_rows(rows: Sequence[str], audio: str, tracks: Sequence[str] = (), *,
               fetch: Fetch = _ask,
               probe: Callable[[str], dict[str, str]] = tagcarry.tags_of,
               duration: Callable[[str], int] = chapters.duration_ms) -> list[str]:
    """``rows``, the chapters of ``audio``, with the names Audible has for those
    that are only numbered. As they are where it has none, or none that fit.
    ``tracks`` are the files it was joined from."""
    marks = chapters._row_chapters(rows)
    held = [title for _start, title in marks]
    if len(held) < MIN_CHAPTERS or not any(map(aicontents.bare, held)) or not enabled():
        return list(rows)
    number = asin(audio, tracks, probe)
    if not number:
        return list(rows)
    book = published(number, fetch)
    if book is None:
        runlog.log("    Audible's chapter list for %s was not found" % number)
        return list(rows)
    titles = lined_up([start for start, _title in marks], duration(audio), book)
    if titles is None:
        runlog.log("    Audible's chapter list for %s is not of this recording: its "
                   "length or its chapters differ" % number)
        return list(rows)
    if all(not title or aicontents.bare(title) for title in titles):
        runlog.log("    Audible's chapter list for %s has only numbers too" % number)
        return list(rows)
    made = [new if new and aicontents.bare(old) else old
            for old, new in zip(held, titles, strict=True)]
    runlog.log("    Chapter names from Audible's list for %s: %d of %d, the others "
               "are numbered there too" % (
                   number, sum(not aicontents.bare(title) for title in made), len(made)))
    return aicontents.renamed(rows, made)
