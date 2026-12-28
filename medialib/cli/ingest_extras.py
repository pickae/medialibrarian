"""Extras whose file names say nothing - ``title_t03.mkv``, ``Title 3``,
``00800``, ``VTS_01_1``, ``Extra 01``, the film's or show's own name again -
named after what they are, before a command's bonus sorting reads the names
to put each in its folder. What both ingest commands share: reading a file
as a disc's title would be described (:func:`probe`), asking the
web-searching model about a set of them once (:func:`ask_model`, under
``-A``), remembering what it was asked about by content
(:class:`AskedRecord`), and renaming a file with its sidecars
(:func:`rename`).

Which files are a film's or a show's extras, and what else names them, are
the commands' own: :mod:`medialib.cli.ingest_movies_extras` (dvdcompare.net's
listing first) and :mod:`medialib.cli.ingest_series_extras`.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Sequence

from medialib import commands
from medialib.cli import ingest_discs as discs
from medialib.cli import ingest_movies as rules
from medialib.cli import ingest_movies_state as runstate
from medialib.cli.ingest_discs import Source
from medialib.lib import (
    aidiscextras,
    discimages,
    editionchapters,
    filmrecord,
    instructions,
    llmroster,
    plexnames,
    redo,
    runlog,
    safety,
    standin,
)
from medialib.lib.runlog import log

__all__ = ["probe", "kind_of", "AskedRecord", "asked_record",
           "announce_again", "ask_model",
           "disc_names", "rename", "is_generic"]


# --- one file --------------------------------------------------------------------

def probe(path: str, index: int = 0) -> discimages.Title:
    """What ``mkvmerge -J`` reads of a video file, as a disc's title would be
    described: its length, chapters, size, picture height, languages and the
    title it carries. Zeros where it cannot be read. A file holding several
    cuts is described by its default one."""
    item = discimages.Title(index, source=os.path.basename(path))
    path = standin.source_of(path)
    try:
        item.size = os.path.getsize(path)
        done = filmrecord.output(["mkvmerge", "-J", path], path)
        document = json.loads(done.stdout.decode("utf-8", "surrogateescape"))
    except (OSError, ValueError):
        return item
    if not isinstance(document, dict):
        return item
    container = (document.get("container") or {}).get("properties") or {}
    try:
        item.seconds = int(round(int(container.get("duration") or 0) / 1e9))
    except (TypeError, ValueError):
        item.seconds = 0
    item.name = str(container.get("title") or "")
    for chapters in document.get("chapters") or []:
        if isinstance(chapters, dict):
            item.chapters += int(chapters.get("num_entries") or 0)
    for track in document.get("tracks") or []:
        if not isinstance(track, dict):
            continue
        properties = track.get("properties") or {}
        language = str(properties.get("language") or "")
        if track.get("type") == "video" and not item.height:
            size = str(properties.get("pixel_dimensions") or "")
            _width, _x, height = size.partition("x")
            item.height = int(height) if height.isdigit() else 0
        elif track.get("type") == "audio" and language:
            item.audio.append(language)
        elif track.get("type") == "subtitles" and language:
            item.subtitles.append(language)
    if not item.seconds:
        item.seconds = rules._duration_of(path)
    cuts = editionchapters.several(path)
    if cuts:
        cut = editionchapters.default_edition(cuts)
        item.seconds = int(round(cut.seconds)) or item.seconds
        item.chapters = len(cut.played_marks())
    return item


def kind_of(height: int) -> str:
    """The disc a picture this tall comes from, as dvdcompare files it."""
    if height >= 1600:
        return "uhd"
    if height >= 700:
        return "bluray"
    return "dvd" if height else ""


# --- asking ----------------------------------------------------------------------

class AskedRecord:
    """The files the model was asked about, by content."""

    def __init__(self, path: str) -> None:
        self.path = path
        self.keys: dict[str, str] = {}
        if not path:
            return
        try:
            with open(path, encoding="utf-8") as handle:
                for line in handle.read().splitlines():
                    key, _tab, where = line.partition("\t")
                    if key and not key.startswith("#"):
                        self.keys[key] = where
        except OSError:
            pass

    def __contains__(self, key: str) -> bool:
        return bool(key) and key in self.keys

    def add(self, entries: dict[str, str]) -> None:
        self.keys.update({key: where for key, where in entries.items() if key})
        # A dry run's answers are kept in its plan. Recorded here, a run
        # without that plan would never ask for them.
        if not self.path or standin.is_standing():
            return
        try:
            safety.write_text(self.path, "".join(
                "%s\t%s\n" % item for item in sorted(self.keys.items())))
        except OSError as error:
            log("WARNING: the record of the extras asked about could not be "
                "written (%s): the next run asks again" % error)


def asked_record(state: runstate.State, record_path: str) -> AskedRecord:
    """The run's record of the extras the model was asked about, kept at
    ``record_path`` under the data directory's logs - read once a run."""
    record = state.extras_asked
    if record is None:
        record = AskedRecord(commands.logs_file(state.script_dir, record_path)
                             if state.script_dir else "")
        try:
            state.extras_asked = record
        except AttributeError:
            pass
    return record


def _asked_key(path: str) -> str:
    """What the record knows a file by: its content, and the instructions the
    model had. "" for one that cannot be read."""
    key = discs.disc_key(Source(standin.source_of(path)))
    mark = instructions.mark(llmroster.DISC_EXTRAS)
    return "%s prompt:%s" % (key, mark) if key and mark else key


def announce_again(state: runstate.State, record_path: str,
                   files: Iterable[str]) -> None:
    """Under -R, say how many of ``files``, whose names say nothing, the model
    was asked about before."""
    if not state.again.wants(redo.NAMES):
        return
    record = asked_record(state, record_path)
    state.again.announce(redo.NAMES, [
        os.sep + key for key in map(_asked_key, files) if key in record])


def ask_model(state: runstate.State, record_path: str, what: str, year: str, kind: str,
              names_of_discs: list[str], items: dict, listing: Sequence[str] = (),
              subject: str = "Film") -> dict:
    """The names the web-searching model is sure of for ``items`` - each a
    file's path and what :func:`probe` read of it - by path, under ``-A``.

    A file the model was asked about before (:class:`AskedRecord`, by its
    content) is not asked about again, unless the user's instructions (-P)
    are others than then, or -R asks again; the files are recorded only when a model did answer,
    so a run with none to ask leaves them for one with."""
    record = asked_record(state, record_path)
    keys = {path: _asked_key(path) for path in items}
    unasked = [path for path in items if keys[path] not in record
               or state.again.again(redo.NAMES, os.sep + keys[path])]
    if not unasked or not aidiscextras.enabled():
        return {}
    asked = {"f:%d" % number: path for number, path in enumerate(unasked, 1)}
    replied: list[bool] = []
    answered = aidiscextras.name_titles(
        what, year, kind, names_of_discs,
        [aidiscextras.Asked(key, "extra", items[path].seconds,
                            items[path].chapters, items[path].size,
                            items[path].source, "", tuple(items[path].audio),
                            tuple(items[path].subtitles))
         for key, path in asked.items()],
        list(listing), meter_file=state.disc_meter,
        subject=subject, on_answer=lambda: replied.append(True))
    if replied:
        record.add({keys[path]: path for path in unasked})
        for path in unasked:
            if keys[path]:
                state.again.done(redo.NAMES, os.sep + keys[path])
    named = {}
    for key, name in answered.items():
        named[asked[key]] = name
        standin.remark(asked[key], "named by the model")
        runlog.detail('  %s: "%s", by the model' % (asked[key], name))
    return named


def is_generic(path: str, own: str = "") -> bool:
    """Whether the extra at ``path`` has a file name that says nothing - a
    video, not a kept copy, named by a ripper or a disc or for ``own`` (the
    film's or the show's folder name) again."""
    name = os.path.basename(path)
    return plexnames.is_video_name(name) and not plexnames.is_kept_copy(name) \
        and discimages.is_generic_file_name(os.path.splitext(name)[0], own)


def disc_names(folder: str) -> list[str]:
    """The names of the discs kept in ``folder`` - an image's, a disc
    folder's - which say the release to look up."""
    names = []
    for source in discs.find_discs(folder):
        if os.path.normpath(source.path) != os.path.normpath(folder):
            names.append(source.name)
    return names


# --- renaming ------------------------------------------------------------------

def rename(state: runstate.State, path: str, name: str, into: str = "") -> bool:
    """``path`` renamed to ``name`` - in its folder, or in ``into`` - with
    the sidecars that share its name; whether it was."""
    folder, old = os.path.split(path)
    stem, extension = os.path.splitext(old)
    safe = discimages.file_safe(name)
    into = into or folder
    if not safe or (safe == stem and into == folder):
        return False
    os.makedirs(into, exist_ok=True)
    target = os.path.join(into, safe + extension)
    count = 1
    while os.path.lexists(target):
        count += 1
        target = os.path.join(into, "%s (%d)%s" % (safe, count, extension))
    new_stem = os.path.splitext(os.path.basename(target))[0]
    for other in sorted(os.listdir(folder)):
        if other != old and other.startswith(stem + ".") \
                and os.path.isfile(os.path.join(folder, other)):
            safety.safe_rename(os.path.join(folder, other),
                               os.path.join(into, new_stem + other[len(stem):]),
                               state.skips)
    return safety.safe_rename(path, target, state.skips)


