"""The discs both ingest commands take: a DVD's, a Blu-ray's or a 4K
Blu-ray's disc image (``.iso``) or disc folder (one holding a ``VIDEO_TS`` or
``BDMV``), found, read and ripped with makemkvcon.

What a disc's titles are - a film and its extras, or a season's episodes -
and where each is written is the commands' own
(:mod:`medialib.cli.ingest_movies_discs`,
:mod:`medialib.cli.ingest_series_discs`); this module holds what does not
depend on it:

- finding the discs under a folder (:func:`find_discs`);
- knowing a disc again whatever it is called and wherever it is moved
  (:func:`disc_key`), and which of its titles are in place
  (:class:`DoneRecord`);
- reading a disc (:func:`read_disc`) and ripping its titles, each into a
  scratch directory, checked for its length and put in place on its own, so
  a title that fails costs only itself (:func:`rip_jobs`) - the scratch
  (:func:`rip_scratch`) and the length check (:func:`length_fits`) are
  ingest-music's for its CD and SACD images too;
- moving a loose disc in beside what was ripped from it
  (:func:`keep_discs`). The disc itself is never changed.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import NamedTuple

from medialib import commands
from medialib.cli import ingest_movies as rules
from medialib.cli import ingest_movies_state as runstate
from medialib.lib import (
    discimages,
    episodes,
    formatting,
    ramscratch,
    runlog,
    safety,
    toolcapture,
    treewalk,
)
from medialib.lib.runlog import log

__all__ = ["Clips", "TOOL", "EXTRAS_FOLDER", "Source", "Job", "DoneRecord",
           "find_discs", "has_discs", "disc_key", "record_for", "read_disc",
           "read_discs", "rip_title", "rip_jobs", "rip_scratch", "length_fits",
           "keep_discs", "within",
           "ripped_titles", "all_ripped", "rip_plan", "say_dropped",
           "season_named", "season_disc_number", "is_a_shows_disc"]

# makemkvcon, by the names its builds install it under.
TOOL = "makemkvcon|makemkvcon64"

# Where a disc's extras are put: the folder both commands' bonus sorting
# takes its extras from on every run - a rerun's extras included, where an
# "Extras" folder would not be renamed onto a Featurettes the first run left.
EXTRAS_FOLDER = "Featurettes"

# How far a ripped title's length may be from what the disc said of it.
_LENGTH_SLACK_SECONDS = 5
_LENGTH_SLACK_SHARE = 0.01

# How much of an image is read to know it again.
_KEY_BYTES = 1 << 20


@dataclass(frozen=True)
class Source:
    """One disc: an image file, or a folder holding a disc's structure."""

    path: str
    folder: bool = False

    @property
    def name(self) -> str:
        base = os.path.basename(os.path.normpath(self.path))
        return base if self.folder else os.path.splitext(base)[0]

    @property
    def makemkv(self) -> str:
        return ("file:" if self.folder else "iso:") + self.path


# --- a show's disc ----------------------------------------------------------

# A season and a disc in one token, the way a set's discs are often named:
# "S02D1", "S02 D1", "s2.d3".
_SEASON_DISC = re.compile(
    r"(?<![A-Za-z0-9])s([0-9]{1,3})[ ._-]*d([0-9]{1,2})(?![0-9])", re.I)


def season_named(name: str) -> int | None:
    """The season a disc's own name gives - "Show S02 Disc 1", "S02D1",
    "Show S02E01-E04", "Show Season 2", or a folder's "Season 2" - or None."""
    found = episodes.episodes_of(name)
    if found:
        return found[0][0]
    match = _SEASON_DISC.search(name)
    if match:
        return int(match.group(1))
    match = episodes.NAMES_SEASON.search(name)
    if match and match.start() > 0:
        return int(match.group(1))
    season = episodes.season_of_folder(name)
    return season if season else None


def season_disc_number(name: str) -> int | None:
    """Which disc of its set ``name`` says it is: the ``D1`` of a "S02D1",
    or a "Disc 2", "DVD2", "BD 3"."""
    match = _SEASON_DISC.search(name)
    if match:
        return int(match.group(2))
    return discimages.disc_number(name)


def is_a_shows_disc(root: str, source: Source) -> bool:
    """Whether a disc is a show's: its name, or a folder it sits in below
    ``root``, names a season. ingest-movies passes such a disc over, and
    ingest-series rips it."""
    root = os.path.normpath(root)
    if season_named(source.name) is not None:
        return True
    folder = os.path.dirname(os.path.normpath(source.path))
    while folder != root and len(folder) > len(root):
        if season_named(os.path.basename(folder)) is not None:
            return True
        folder = os.path.dirname(folder)
    return False


# --- finding the discs ------------------------------------------------------------

def find_discs(root: str) -> list[Source]:
    """Every disc under ``root`` - images, and folders holding a disc's
    structure (``root`` itself among them) - in path order. An SACD's image
    is not one: makemkvcon cannot read it, and it is ingest-music's."""
    found = [Source(path) for path in
             rules._files_below(root, matches=discimages.is_disc_image)
             if not discimages.is_sacd_image(path)]
    for folder in [root] + rules._folders_below(root):
        if treewalk.in_disc_structure(folder):
            continue
        if treewalk.is_disc_root(folder):
            found.append(Source(folder, folder=True))
    return sorted(found, key=lambda source: source.path)


def has_discs(roots) -> bool:
    """Whether any of ``roots`` holds a disc."""
    return any(find_discs(root) for root in roots)


# --- knowing a disc again -----------------------------------------------------------

def disc_key(source: Source) -> str:
    """What the disc is known by whatever it is called and wherever it is
    moved: an image's size and its first megabyte; a disc folder's size and
    its index file. "" when it cannot be read."""
    digest = hashlib.sha1()
    try:
        if not source.folder:
            with open(source.path, "rb") as handle:
                digest.update(handle.read(_KEY_BYTES))
            return "iso-%d-%s" % (os.path.getsize(source.path),
                                  digest.hexdigest()[:16])
        total = 0
        index = ""
        for name in sorted(os.listdir(source.path)):
            structure = os.path.join(source.path, name)
            if name.casefold() not in ("bdmv", "video_ts") \
                    or not os.path.isdir(structure):
                continue
            for parent, _dirs, names in os.walk(structure):
                for file_name in names:
                    path = os.path.join(parent, file_name)
                    total += os.path.getsize(path)
                    if file_name.casefold() in ("index.bdmv", "video_ts.ifo") \
                            and not index:
                        index = path
        if index:
            with open(index, "rb") as handle:
                digest.update(handle.read(_KEY_BYTES))
        return "dir-%d-%s" % (total, digest.hexdigest()[:16])
    except OSError:
        return ""


class Clips(NamedTuple):
    """What a title of a disc is made of: how long it runs and the disc's clips it
    plays, in order. Two cuts on one disc share most of them."""

    seconds: int
    clips: tuple[int, ...]


def _clips_said(text: str) -> dict[int, Clips]:
    said = {}
    for part in text.split(";"):
        title, _colon, rest = part.partition(":")
        seconds, _colon, clips = rest.partition(":")
        numbers = clips.split(",")
        if title.isdigit() and seconds.isdigit() and all(n.isdigit() for n in numbers):
            said[int(title)] = Clips(int(seconds), tuple(map(int, numbers)))
    return said


class DoneRecord:
    """Which titles of which disc are in place, kept in ``path``: one disc
    per line - its key, a tab, the titles in place, a tab, ``complete``
    once every title it was planned for is, the path it was last seen
    under, for whoever reads the file, and what each title in place is made
    of: its number, its seconds and its clips. Deleting a line has that disc
    ripped again."""

    def __init__(self, path: str) -> None:
        self.path = path
        self._done: dict[str, set[int]] = {}
        self._complete: set[str] = set()
        self._where: dict[str, str] = {}
        self._clips: dict[str, dict[int, Clips]] = {}
        if not path:
            return
        try:
            with open(path, encoding="utf-8") as handle:
                lines = handle.read().splitlines()
        except OSError:
            return
        for line in lines:
            fields = line.split("\t")
            if not fields[0] or fields[0].startswith("#"):
                continue
            key = fields[0]
            titles = fields[1] if len(fields) > 1 else ""
            self._done[key] = {int(item) for item in titles.split(",")
                               if item.isdigit()}
            if len(fields) > 2 and fields[2] == "complete":
                self._complete.add(key)
            self._where[key] = fields[3] if len(fields) > 3 else ""
            self._clips[key] = _clips_said(fields[4]) if len(fields) > 4 else {}

    def done(self, key: str) -> set[int]:
        return set(self._done.get(key, ())) if key else set()

    def complete(self, key: str) -> bool:
        return bool(key) and key in self._complete

    def clips(self) -> list[list[Clips]]:
        """The clip lists of the titles in place, those of one disc together."""
        return [list(titles.values()) for titles in self._clips.values() if titles]

    def record(self, key: str, titles: set[int], complete: bool,
               where: str, made_of: Iterable[discimages.Title] = ()) -> None:
        if not key:
            return
        self._clips.setdefault(key, {}).update(
            (title.index, Clips(title.seconds, title.segments))
            for title in made_of if title.index in titles and title.segments)
        self._done[key] = set(titles)
        if complete:
            self._complete.add(key)
        else:
            self._complete.discard(key)
        self._where[key] = where
        if not self.path:
            return
        lines = ["%s\t%s\t%s\t%s\t%s" % (
            disc, ",".join(str(index) for index in sorted(indexes)),
            "complete" if disc in self._complete else "partial",
            self._where.get(disc, ""),
            ";".join("%d:%d:%s" % (title, made.seconds, ",".join(map(str, made.clips)))
                     for title, made in sorted(self._clips.get(disc, {}).items())))
            for disc, indexes in sorted(self._done.items())]
        try:
            safety.write_text(self.path, "\n".join(lines) + "\n")
        except OSError as error:
            log("WARNING: the record of the ripped discs could not be written "
                "(%s): the next run rips them again" % error)


def record_for(state: runstate.State, done_record: str) -> DoneRecord:
    """The run's record of ripped discs, kept at ``done_record`` under the
    data directory's logs - read once a run."""
    record = state.disc_record
    if record is None:
        record = DoneRecord(commands.logs_file(state.script_dir, done_record)
                            if state.script_dir else "")
        try:
            state.disc_record = record
        except AttributeError:
            pass
    return record


# --- makemkvcon -----------------------------------------------------------------

def _tool() -> str:
    for name in TOOL.split("|"):
        found = shutil.which(name)
        if found:
            return found
    return TOOL.split("|")[0]


def _base_argv() -> list[str]:
    return [_tool(), "-r", "--noscan",
            "--minlength=%d" % discimages.MIN_TITLE_SECONDS]


def read_disc(source: Source) -> discimages.Disc | None:
    """What makemkvcon reads off the disc, or None when it cannot."""
    done = toolcapture.run(_base_argv() + ["info", source.makemkv],
                           label=source.path, tool="makemkvcon",
                           stdout="capture",
                           warning="the disc could not be read, left as it "
                                   "is: " + source.path)
    if done.failure:
        return None
    disc = discimages.parse_info(done.stdout, source.path)
    if not disc.titles:
        log("WARNING: no title could be read off the disc, left as it is: "
            + source.path)
        return None
    return disc


def length_fits(path: str, seconds: float) -> bool:
    """Whether the file at ``path`` runs as long as its disc said, give or
    take a few seconds or a hundredth of it."""
    measured = rules._duration_of(path)
    slack = max(_LENGTH_SLACK_SECONDS, seconds * _LENGTH_SLACK_SHARE)
    return measured > 0 and abs(measured - seconds) <= slack


def rip_title(source: Source, item: discimages.Title, into: str) -> str:
    """The title ripped into the directory ``into``: the file, or "" when
    it could not be."""
    os.makedirs(into, exist_ok=True)
    done = toolcapture.run(
        _base_argv() + ["mkv", source.makemkv, str(item.index), into],
        label=source.path, tool="makemkvcon",
        warning="title %d could not be ripped, left for the next run: %s"
                % (item.index, source.path))
    if done.failure:
        return ""
    made = [os.path.join(into, name) for name in sorted(os.listdir(into))
            if name.lower().endswith(".mkv")]
    if len(made) != 1:
        log("WARNING: makemkvcon wrote %d files for title %d, left for the "
            "next run: %s" % (len(made), item.index, source.path))
        return ""
    if not length_fits(made[0], item.seconds):
        log("WARNING: title %d came out %s long where the disc says %s, left "
            "for the next run: %s" % (
                item.index, formatting.fmt_clock(rules._duration_of(made[0])),
                formatting.fmt_clock(item.seconds), source.path))
        return ""
    return made[0]


# --- ripping ---------------------------------------------------------------------

def within(path: str, folder: str) -> bool:
    path, folder = os.path.normcase(os.path.abspath(path)), \
        os.path.normcase(os.path.abspath(folder))
    return path == folder or path.startswith(folder + os.sep)


def keep_discs(state: runstate.State, sources: list[Source], folder: str) -> None:
    """Loose discs moved into the folder what was ripped from them went to,
    once it is there, so each disc is kept with its rips. A disc already
    inside it, or holding it, stays; a name taken is a skip."""
    if not os.path.isdir(folder):
        return
    for source in sources:
        if within(source.path, folder) or within(folder, source.path):
            continue
        target = os.path.join(folder,
                              os.path.basename(os.path.normpath(source.path)))
        if os.path.lexists(target):
            state.skips.record(source.path, target)
            continue
        rules._rename_quiet(source.path, target)


@dataclass
class Job:
    """One title to rip: the disc it is on, what makemkvcon read of it, where
    it goes, and what it is, as the log says it ("the film", "an extra")."""

    source: Source
    disc: discimages.Disc
    title: discimages.Title
    target: str
    role: str
    pick: discimages.Pick | None = None


def rip_jobs(state: runstate.State, root: str, folder: str, jobs: list[Job],
             placed: Callable[[Job], None]) -> int:
    """Each title of ``jobs`` ripped into a scratch directory - in RAM, or
    beside ``folder`` on its disk when it is too large - checked for its
    length, and put in place on its own; ``placed`` told of each that is.
    Answers how many were."""
    if not jobs:
        return 0
    total = sum(job.title.size for job in jobs)
    count = 0
    with rip_scratch(total, folder) as scratch:
        if not scratch:
            log("WARNING: no scratch directory could be made, left as it is: "
                + ", ".join(sorted({job.source.path for job in jobs})))
            return 0
        for number, job in enumerate(jobs, 1):
            if safety.abort_requested():
                break
            if _rip_one(state, root, job, os.path.join(scratch, str(number))):
                count += 1
                placed(job)
    return count


@contextmanager
def rip_scratch(byte_count: int, folder: str) -> Iterator[str]:
    """A scratch directory for ripping ``byte_count`` bytes off a disc - in
    RAM, or beside ``folder`` on its disk when it is too large - removed
    when the block ends, or on the way out of a stopped run. "" when none
    could be made."""
    parent = folder if os.path.isdir(folder) else os.path.dirname(folder)
    while parent and not os.path.isdir(parent):
        parent = os.path.dirname(parent)
    scratch, _on_disk, status = ramscratch.ram_scratch_dir_for(
        str(byte_count) if byte_count else "", "discRip", parent)
    if status != 0 or not scratch:
        yield ""
        return
    ramscratch.add_exit_cleanup([scratch])
    try:
        yield scratch
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
        ramscratch.release_exit_cleanup([scratch])


def _rip_one(state: runstate.State, root: str, job: Job, into: str) -> bool:
    """One title ripped and put in place; whether it was."""
    item, target = job.title, job.target
    log("Ripping title %d of %s (%s), %s -> ./%s" % (
        item.index, job.disc.label, formatting.fmt_clock(item.seconds),
        job.role, os.path.relpath(target, root)))
    made = rip_title(job.source, item, into)
    if not made:
        return False
    if os.path.lexists(target):
        state.skips.record(made, target)
        log("WARNING: %s appeared during the rip, title %d is left for the "
            "next run" % (target, item.index))
        return False
    os.makedirs(os.path.dirname(target), exist_ok=True)
    rules._rename_quiet(made, target)
    if not os.path.exists(target):
        log("WARNING: the rip could not be put in place at %s, title %d is "
            "left for the next run" % (target, item.index))
        return False
    return True


# --- one group of discs, end to end ----------------------------------------------

def ripped_titles(state: runstate.State, done_record: str, sources: list[Source]) -> list[set[int]]:
    """The titles of each of ``sources`` already in place, by the record."""
    record = record_for(state, done_record)
    return [record.done(disc_key(source)) for source in sources]


def all_ripped(state: runstate.State, done_record: str, sources: list[Source]) -> bool:
    """Whether every one of ``sources`` has all its titles in place - and so
    is not read again."""
    record = record_for(state, done_record)
    return all(record.complete(disc_key(source)) for source in sources)


def read_discs(sources: list[Source]) -> list[discimages.Disc] | None:
    """What makemkvcon reads off each disc, or None when one cannot be read:
    a group is planned whole or not at all, so its numbering never shifts."""
    found = []
    for source in sources:
        disc = read_disc(source)
        if disc is None:
            return None
        found.append(disc)
    return found


def say_dropped(discs: list[discimages.Disc], dropped: list) -> None:
    for disc_index, title, why in dropped:
        runlog.detail("  Title %d of %s left out: %s"
                      % (title, discs[disc_index].label, why))


def rip_plan(state: runstate.State, root: str, folder: str, sources: list[Source],
             discs: list[discimages.Disc], picks: list[discimages.Pick],
             targets: dict, done_record: str,
             describe: Callable[[discimages.Pick], str]) -> tuple[int, int]:
    """The ``picks`` not yet in place ripped to their ``targets``, the record
    kept after each: (how many were put in place, how many are still left).

    A target already taken is never written over: the title is a skip, and
    left for a run that finds the name free."""
    record = record_for(state, done_record)
    keys = [disc_key(source) for source in sources]
    done = [record.done(key) for key in keys]

    def keep_record() -> None:
        for index, key in enumerate(keys):
            wanted = {pick.title for pick in picks if pick.disc == index}
            record.record(key, done[index], wanted <= done[index],
                          sources[index].path, discs[index].titles)

    jobs = []
    for pick in picks:
        if pick.title in done[pick.disc]:
            continue
        disc = discs[pick.disc]
        target = targets[pick]
        if os.path.lexists(target):
            state.skips.record(disc.path, target)
            log("WARNING: %s is already there, title %d of %s is not ripped"
                % (target, pick.title, disc.label))
            continue
        item = next(title for title in disc.titles if title.index == pick.title)
        jobs.append(Job(sources[pick.disc], disc, item, target,
                        describe(pick), pick))

    def placed(job: Job) -> None:
        assert job.pick is not None
        done[job.pick.disc].add(job.pick.title)
        keep_record()

    count = rip_jobs(state, root, folder, jobs, placed)
    keep_record()
    left = sum(1 for pick in picks if pick.title not in done[pick.disc])
    return count, left
