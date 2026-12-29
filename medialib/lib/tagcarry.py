"""The tags of a source, in what was made from it.

An encode or a join keeps only some of them: ffmpeg hands on the tags of a stream
or those of the file, never both, an .m4a drops every name MP4 has no atom for,
and an external encoder writes none at all. :func:`carry` fills in what is
missing afterwards, whichever way the file was made.

Chapters and covers are no tags here: they are written by steps of their own.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor

from medialib.lib import mediaprobe, mutagentags

__all__ = ["carry", "shared", "tags_of"]

Reader = Callable[[str], dict[str, str]]

# What describes the container, the encoder or the stream it was, not the work.
_TECHNICAL = re.compile(
    r"major_brand|minor_version|compatible_brands|encoder|encoder[_ -]?(?:options|settings)"
    r"|creation_time|handler_name|vendor_id|timecode|duration(?:-.*)?|bps(?:-.*)?"
    r"|number_of_.*|_statistics.*|source_id(?:-.*)?|itunsmpb|itunnorm|id3v2_priv\..*"
    r"|waveformatextensible_channel_mask|metadata_block_picture|coverart(?:mime)?"
    r"|cuesheet|chapter\d+(?:name|url)?", re.IGNORECASE)

# What is one track's own, even where every track of a book says the same.
_OF_A_TRACK = frozenset(("title", "track", "tracktotal", "totaltracks", "disc",
                         "disctotal", "totaldiscs", "isrc", "lyrics"))

_PROBES = 8


def tags_of(path: str) -> dict[str, str]:
    """The tags of ``path`` that say something about the work, by ffprobe's names
    in lower case: the file's own, then its first audio stream's."""
    document = mediaprobe.document(path, "-select_streams", "a:0", "-show_entries",
                                   "format_tags:stream_tags")
    found: dict[str, str] = {}
    for part in (document.get("format") or {}, *(document.get("streams") or [])):
        for name, value in (part.get("tags") or {}).items():
            name, text = str(name).lower(), str(value).strip()
            if text and not _TECHNICAL.fullmatch(name) \
                    and (name, text) != ("language", "und"):
                found.setdefault(name, text)
    return found


def shared(tracks: Sequence[str], read: Reader = tags_of) -> dict[str, str]:
    """The tags all ``tracks`` agree on, which are the book's as well."""
    if not tracks:
        return {}
    with ThreadPoolExecutor(_PROBES) as pool:
        first, *others = pool.map(read, tracks)
    return {name: text for name, text in first.items()
            if name not in _OF_A_TRACK
            and all(other.get(name) == text for other in others)}


def carry(tags: Mapping[str, str], made: str, read: Reader = tags_of, *,
          replace: bool = False) -> bool:
    """Write those of ``tags`` that ``made`` lacks into it, and with ``replace``
    those it has otherwise. False where that failed, which leaves the file as it
    was."""
    if not tags:
        return True
    there = read(made)
    missing = {name: text for name, text in tags.items()
               if name not in there or (replace and there[name] != text)}
    return not missing or mutagentags.add_tags(made, missing) == 0
