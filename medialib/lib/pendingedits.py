"""The edits a film that is not Matroska yet is waiting to be given.

A main movie that arrives as an MP4 stays one until the improve remux writes
it into Matroska, and the phases before that still have flags, names and
chapters to give it - which mkvpropedit, being Matroska's, cannot write into
an MP4. They are held here instead, against the film's path: every read of
its tracks sees them as though they had been written, and the remux writes
them into the copy it makes.

Held for the run only. A run that stops before the remux has written nothing,
and the next one finds the film as it arrived and decides again.
"""

import os
import threading

from medialib.lib import filmrecord

MATROSKA_MAGIC = b"\x1a\x45\xdf\xa3"

# mkvpropedit's property names, as the track fields they set.
TRACK_FIELDS = {
    "name": "name",
    "language": "language",
    "flag-commentary": "commentary",
    "flag-default": "default",
    "flag-forced": "forced",
    "flag-visual-impaired": "visual_impaired",
    "flag-hearing-impaired": "hearing_impaired",
}
FLAG_FIELDS = frozenset(("commentary", "default", "forced", "visual_impaired",
                         "hearing_impaired"))

_lock = threading.Lock()
# {film: {track position from 1: {field: value}}}
_tracks: dict = {}
# {film: Matroska chapter XML}
_chapters: dict = {}


def _key(movie: str) -> str:
    return os.path.realpath(movie)


def is_not_matroska(movie: str) -> bool:
    """Whether ``movie`` is a readable file that is not Matroska: one whose
    edits are held here rather than written. A file too short to have a
    header says nothing either way, and is left to mkvpropedit to refuse."""
    try:
        with open(movie, "rb") as handle:
            head = handle.read(len(MATROSKA_MAGIC))
    except OSError:
        return False
    return len(head) == len(MATROSKA_MAGIC) and head != MATROSKA_MAGIC


def hold_track_edits(movie: str, arguments: list) -> bool:
    """mkvpropedit's ``--edit track:N --set key=value`` ``arguments`` held
    for ``movie`` rather than run. False when they are not all track edits
    this can hold, and nothing was held."""
    held: dict = {}
    position = 0
    index = 0
    while index < len(arguments):
        option = arguments[index]
        value = arguments[index + 1] if index + 1 < len(arguments) else ""
        index += 2
        if option == "--edit" and value.startswith("track:") \
                and value[len("track:"):].isdigit():
            position = int(value[len("track:"):])
            continue
        if option != "--set" or not position or "=" not in value:
            return False
        key, setting = value.split("=", 1)
        field = TRACK_FIELDS.get(key)
        if field is None:
            return False
        if field in FLAG_FIELDS:
            setting = "true" if setting in ("1", "true") else "false"
        held.setdefault(position, {})[field] = setting
    with _lock:
        film = _tracks.setdefault(_key(movie), {})
        for at, fields in held.items():
            film.setdefault(at, {}).update(fields)
    filmrecord.forget(movie)
    return True


def hold_chapters(movie: str, xml: str) -> None:
    """A Matroska chapter file held for ``movie``, in place of the chapters
    it has."""
    with _lock:
        _chapters[_key(movie)] = xml


def track_edits(movie: str) -> dict:
    """{track position from 1: {field: value}} held for ``movie``."""
    with _lock:
        return {at: dict(fields)
                for at, fields in _tracks.get(_key(movie), {}).items()}


def chapters(movie: str) -> str:
    """The chapter file held for ``movie``, "" when none is."""
    with _lock:
        return _chapters.get(_key(movie), "")


def forget(movie: str) -> None:
    """Whatever was held for ``movie``, let go - once its copy has it."""
    with _lock:
        _tracks.pop(_key(movie), None)
        _chapters.pop(_key(movie), None)
