"""find-covers: a cover looked for online for every audio file in a tree that
carries none, written into a mirrored output tree - the input is only read.

The search is the one concat-audio and convert-audio end their cover ladders
with: the catalogues of the provider table, then, under -A, a language model
that can search the web, with a vision model judging what it found. Under -A
the catalogues are skipped and the model is asked straight away - it finds
what they would, and sooner - unless no model can be had for both.

A folder of numbered tracks, the way a CD is ripped, is an album: it is looked
for once, by its folder's name and its tracks' tags, and what is found is
written as one folder.jpg (or .png) for the whole folder. It is left alone when
it holds a cover-named image already - what its tracks carry does not count.
Tracks too whole to be tracks make no album, however they are named: when the
first and the last each run longer than the findCoversEpisodeMinutes setting
(30), or each hold 3 chapters or more, or all of them together run longer
than findCoversSeriesHours (5) at 10 minutes or more each on average, the
folder is a series of episodes, and each file is an episode of it. Under
-t an album's tracks are looked for one by one, like any other file.

Any other file that is the only audio in its folder is looked for as a book,
by its folder's name; any other as a track, by its own. Such a file is left
alone when it carries a cover of its own, and - unless -i - when its folder
holds an image named as a cover (folder.jpg, cover.png, front.webp, ...) or
one sharing its own name, which the converters would embed instead; also when
it is shorter than -l minutes or smaller than -z megabytes. What is found is
embedded in a copy of the file, or under -s written beside it as an image
named after it.

A folder is a series of episodes also when most of its files are named the
way podcast downloads are, opening with a date or ending in a YouTube id, or
when its files are too whole to be tracks though not named like them. Its
episodes are looked for together: each for its own image, which is embedded
(or under -s written beside it), and the series for its artwork - a catalogue
matching the show, or a model saying so - which is written once as the
folder's folder.jpg (or .png), never embedded. The catalogues are asked
episode by episode; what they find nothing for (under -A, every episode) is
asked of the model in one search for the whole series, since the same show
pages serve every episode.
That folder image is not the episode's own cover, so it neither stops an
episode being looked for nor counts as one done; it is only not looked for
again once there.

A cover smaller than -m megapixels is overlooked: the file or album is then
looked for. What is found is never written when it is smaller than -m
megapixels itself - neither to replace a small cover nor where there is none.

Everything is written at its own relative path under <outputDir>, so what was
found can be looked at before anything is moved back. A format that cannot
carry a cover is not looked for to embed one.

What no cover was written for is kept in a fail log under logs/find-covers,
one per input folder, with when it was looked for, whether only the
catalogues were asked or a model as well, and the sites that were tried. It
is kept up to date as the run goes, so it holds what an interrupted run got
through. A rerun looks for those again unless -k leaves them alone, which
carries on where the last run stopped; -f looks for them and nothing else.

Under -j nothing is looked for: the covers the input has are judged by the
rules one found is held to - under -m megapixels it is too small, and under
-A a model that sees judges it as it judges one found, by whether it is this
recording's cover art and by the detail it really holds. A cover embedded
that is found unfit is taken out of a copy of the file, written at its
relative path under <outputDir>; a cover image found unfit - an album's or a
series' folder.jpg, an image named after a file - is listed, since the input
is only read and a mirrored tree cannot take a file away.
"""

from __future__ import annotations

import datetime
import json
import os
import re
import shutil
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

from medialib import commands
from medialib.lib import (
    aicover,
    clioptions,
    coverattempts,
    enums,
    imagecodecs,
    imagemagick,
    imagesizes,
    llmroster,
    modelmeter,
    mutagentags,
    onlinecover,
    ramscratch,
    runcontext,
    runlog,
    safety,
    settings,
    thumbnails,
    toolcapture,
    tooldeps,
    workerpool,
)
from medialib.lib.enums import lower_extension_of, shell_lower
from medialib.lib.runlog import log
from medialib.lib.versionsort import version_key

USAGE_HEAD = """Usage:
    {program} [options] <inputDir> <outputDir>

    inputDir      the tree whose audio files are looked at; only read.
    outputDir     where what is found is written, at the same relative path:
                  a copy of the file with the cover embedded, or the cover as
                  an image - folder.jpg for an album, one named after the
                  file under -s; under -j, a copy of the file with its
                  unfit cover taken out. Created if missing, and refused if
                  it lies inside inputDir.
Options:"""

CREDITS_LINE = "look online for the covers audio files lack"

OPT_SPEC = """
f |  | Look only for what the fail log lists, the files and
                    albums no cover was written for in the runs before.
h |  | Print this help page.
i |  | Also look for a file or album whose folder holds a cover
                    image (folder.jpg, cover.png, an image sharing its name,
                    ...), rather than taking that image as its cover.
j |  | Judge the covers the files and albums have rather than
                    look for any: one under -m, or one a model that sees
                    finds unfit (under -A), is taken out of a copy of its
                    file; an unfit cover image is only listed.
k |  | Leave alone what the fail log lists, carrying on where
                    the last run stopped rather than looking for those again.
l | <minutes> | Leave alone a file shorter than this; an album is not
                    held to it, its tracks are under -t. A fraction is
                    allowed. Default 0, every length.
m | <megapixels> | A cover smaller than this - embedded, or the image
                    beside the file - is looked to be replaced, and one
                    found smaller than this is not written. A fraction is
                    allowed; 0 keeps and writes any cover. Default {minimum}
n |  | Only list the files and albums that would be looked for;
                    nothing is searched or written.
s |  | Write the cover found for a file that is no album track
                    beside it, as an image named after it (track.jpg),
                    rather than embedding it in a copy.
t |  | Look for an album's tracks one by one, like any other file,
                    rather than for the album once as its folder.jpg.
z | <megabytes> | Leave alone a file smaller than this; an album is not
                    held to it, its tracks are under -t. A fraction is
                    allowed. Default 0, every size.
"""

OPT_CHECKS = """
l | nonNegNum | minimum length
m | nonNegNum | megapixel threshold
z | nonNegNum | minimum size
"""

OPT_VARS = ("f:failedOnly i:ignoreFolderCovers j:judge k:skipFailed "
            "l:minMinutes "
            "m:minMegapixels n:dryRun s:sidecar t:perTrack z:minMegabytes")
OPT_COLUMN = 20
OPT_LONG = ("f:failed-only h:help i:ignore-folder-covers j:judge "
            "k:skip-failed "
            "l:min-length m:min-megapixels n:dry-run s:sidecar t:per-track "
            "z:min-size")

# A cover with fewer megapixels than this is looked to be replaced, and one
# found with fewer is not written: 500x500 and up is kept.
DEFAULT_MIN_MEGAPIXELS = 0.25

# The words an image's name holds when it is a folder's cover - the converters'
# own cover-name words, the back cover and the inlay left out.
COVER_WORDS = ("cover", "folder", "front", "albumart")

# The name an album's cover is written under, the one media servers and the
# converters read first.
ALBUM_COVER_STEM = "folder"

# The fewest tracks a folder holds to be an album.
ALBUM_MIN_TRACKS = 2

# The settings that hold how long a file runs at most to be an album's track,
# in minutes, and an album's tracks together, in hours.
EPISODE_MINUTES_VARIABLE = "findCoversEpisodeMinutes"
SERIES_HOURS_VARIABLE = "findCoversSeriesHours"

# A file longer than the findCoversEpisodeMinutes setting, or holding this many
# chapters, is no album's track but a whole of its own - an episode, or one
# volume of a series ripped a CD to a file - even when it is named like one:
# "01 Volume One.m4b" at 70 minutes and 12 chapters.
TRACK_MAX_CHAPTERS = 3

# Files that run longer together than the findCoversSeriesHours setting are no
# one album either, when they are no short tracks: a CD holds 80 minutes, and
# a folder of many hours in files of this many minutes or more on average is a
# series of episodes. An audiobook ripped from its CDs is as long, but in
# tracks of a few minutes, and stays one.
SERIES_MIN_AVERAGE_MINUTES = 10

# The track number a ripped CD's track name opens with: "01 Title",
# "1-03 Title", "CD2-04 Title", "Disc 1 - 05", "03. Title", "Track 07", "07".
# Four digits are a year, not a track: "2019-05-01 Episode" is no track.
_TRACK_NAME = re.compile(
    r"^\s*(?:(?:cd|dis[ck])\s*\d{1,2}\s*[-_. ]\s*)?(?:track\s*)?"
    r"\d{1,3}(?:\s*[-_.]\s*\d{1,3})?(?=[\s._\-)\]]|$)", re.IGNORECASE)

# The date a podcast download's episode name opens with: "20240105 Title",
# "2024-01-05 Title", "2024.01.05".
_EPISODE_DATE = re.compile(
    r"^\s*(?:19|20)\d{2}([-_. ]?)(?:0[1-9]|1[0-2])\1(?:0[1-9]|[12]\d|3[01])"
    r"(?!\d)")

# The image formats a cover written beside the files keeps; any other is
# turned into a JPEG first.
_KEPT_IMAGE_SUFFIXES = {".jpg": ".jpg", ".jpeg": ".jpg", ".png": ".png"}

# The prefix of a file written before it takes the output name, so an
# interrupted run never leaves a half-written file under it.
PARTIAL_PREFIX = ".find-covers."

# Where what no cover was written for is listed, one file per input folder,
# named after it, under logs/ in the medialib data directory - not in the
# input, which is only read, nor in the output, which is for covers.
LOGS = "find-covers"
FAIL_LOG = os.path.join(LOGS, "find-covers-failed-%s.tsv")

# The fail log's columns, in order.
FAIL_COLUMNS = ("when", "what", "kind", "outcome", "search", "catalogues",
                "model", "model sites")

# The comment line naming the input folder a fail log is about.
_FAIL_INPUT = "# input: "


def spec(program: str) -> clioptions.Spec:
    return clioptions.with_shared_options(clioptions.Spec(
        head=USAGE_HEAD.format(program=program),
        options=OPT_SPEC.format(minimum=DEFAULT_MIN_MEGAPIXELS),
        long=OPT_LONG,
        vars=OPT_VARS,
        checks=OPT_CHECKS,
        column=OPT_COLUMN,
        credits=CREDITS_LINE,
    ))


# --- what is looked for ---------------------------------------------------------

def _suffix(name: str) -> str:
    return "." + lower_extension_of(name)


def _stem(name: str) -> str:
    return os.path.splitext(os.path.basename(name))[0]


def audio_files(root: str) -> list[str]:
    """Every audio file under ``root``, relative to it, version-sorted folder
    by folder. Hidden entries and links are left out."""
    found: list[str] = []
    for parent, folders, names in os.walk(root):
        folders[:] = sorted((f for f in folders if not f.startswith(".")
                             and not os.path.islink(os.path.join(parent, f))),
                            key=version_key)
        for name in sorted(names, key=version_key):
            path = os.path.join(parent, name)
            if (name.startswith(".") or os.path.islink(path)
                    or _suffix(name) not in onlinecover.AUDIO_SUFFIXES):
                continue
            found.append(os.path.relpath(path, root))
    return found


def by_folder(relatives: list[str]) -> dict[str, list[str]]:
    """``relatives`` grouped by the folder they lie in ("" for the top), in
    the order they come."""
    groups: dict[str, list[str]] = {}
    for relative in relatives:
        groups.setdefault(os.path.dirname(relative), []).append(relative)
    return groups


def _images(folder: str) -> list[str]:
    """The image files' names in ``folder``, version-sorted; [] when it
    cannot be read."""
    try:
        names = sorted(os.listdir(folder), key=version_key)
    except OSError:
        return []
    return [name for name in names if _suffix(name) in onlinecover.IMAGE_SUFFIXES]


def _cover_named(stem: str) -> bool:
    own = shell_lower(stem)
    return any(word in own for word in COVER_WORDS)


def folder_cover(source: str) -> str:
    """The image in ``source``'s own folder that is its cover, or "": one
    named with a cover word, or one sharing the file's name."""
    folder = os.path.dirname(source) or "."
    stem = shell_lower(_stem(source))
    for name in _images(folder):
        own = _stem(name)
        if shell_lower(own) == stem or _cover_named(own):
            return os.path.join(folder, name)
    return ""


def own_image(source: str) -> str:
    """The image in ``source``'s own folder sharing its name, or ""."""
    folder = os.path.dirname(source) or "."
    stem = shell_lower(_stem(source))
    for name in _images(folder):
        if shell_lower(_stem(name)) == stem:
            return os.path.join(folder, name)
    return ""


def album_cover(folder: str) -> str:
    """The image in ``folder`` that is its album's cover - one named with a
    cover word - or ""."""
    for name in _images(folder):
        if _cover_named(_stem(name)):
            return os.path.join(folder, name)
    return ""


def is_track_name(name: str) -> bool:
    """Whether ``name`` opens with a track number, the way a ripped CD's
    tracks are named."""
    return bool(_TRACK_NAME.match(_stem(name)))


def is_album(folder: str, names: list[str],
             probe: Callable[[str], dict] | None = None) -> bool:
    """Whether the audio files ``names`` in ``folder`` are an album's tracks:
    at least two, most of them named with a track number - or, where the
    names do not say, the first and the last tagged with a track number and
    the same album."""
    if len(names) < ALBUM_MIN_TRACKS:
        return False
    numbered = sum(1 for name in names if is_track_name(name))
    if 2 * numbered > len(names):
        return True
    reader = probe or onlinecover.probe_tags
    ordered = sorted(names, key=version_key)
    first, last = (reader(os.path.join(folder, os.path.basename(name)))
                   for name in (ordered[0], ordered[-1]))
    album = shell_lower(first.get("album", "").strip())
    return (bool(album)
            and album == shell_lower(last.get("album", "").strip())
            and bool(first.get("track", "").strip())
            and bool(last.get("track", "").strip()))


def length_and_chapters(path: str) -> tuple[float, int]:
    """``path``'s length in seconds and its chapter count; (0, 0) when ffprobe
    will not say."""
    try:
        done = subprocess.run(
            ["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
             "-show_chapters", "-of", "json", path],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL)
    except OSError:
        return 0.0, 0
    try:
        parsed = json.loads(done.stdout.decode("utf-8", "replace") or "{}")
        seconds = float((parsed.get("format") or {}).get("duration") or 0)
        return seconds, len(parsed.get("chapters") or [])
    except (AttributeError, TypeError, ValueError):
        return 0.0, 0


def _setting_number(name: str) -> float:
    """A number the settings give, or 0 - which holds nothing to it - when
    the one given is none."""
    try:
        return max(0.0, float(settings.value(name)))
    except ValueError:
        runlog.warn("the %s setting is no number: %r" % (
            name, settings.value(name)))
        return 0.0


def episode_minutes() -> float:
    """How long a file runs at most to be an album's track."""
    return _setting_number(EPISODE_MINUTES_VARIABLE)


def series_hours() -> float:
    """How long a folder's files run together at most to be one album."""
    return _setting_number(SERIES_HOURS_VARIABLE)


def whole_of_its_own(folder: str, names: list[str],
                     measure: Callable[[str], tuple[float, int]]
                     | None = None) -> str:
    """Why the files ``names`` in ``folder``, though they look like an
    album's tracks, are each a whole of its own, or "": the first and the
    last both longer than :func:`episode_minutes`, or both holding
    TRACK_MAX_CHAPTERS chapters or more. Both are asked, so one long closing
    track leaves an album an album; what cannot be read holds them to
    nothing. Failing that, all of them together running longer than
    :func:`series_hours`, at SERIES_MIN_AVERAGE_MINUTES or more each on
    average."""
    reader = measure or length_and_chapters
    ordered = sorted(names, key=version_key)

    def measured(name: str) -> tuple[float, int]:
        return reader(os.path.join(folder, os.path.basename(name)))

    ends = [measured(name) for name in (ordered[0], ordered[-1])]
    minutes = episode_minutes()
    if minutes and all(seconds > minutes * 60 for seconds, _ in ends):
        return "its tracks run over %s minutes each" % _figure(minutes)
    if all(chapters >= TRACK_MAX_CHAPTERS for _, chapters in ends):
        return "its tracks hold %d and %d chapters" % (ends[0][1], ends[1][1])
    hours = series_hours()
    if hours:
        middle = [measured(name)[0] for name in ordered[1:-1]]
        total = sum(seconds for seconds, _ in ends) + sum(middle)
        if (total > hours * 3600
                and total / len(ordered) >= SERIES_MIN_AVERAGE_MINUTES * 60):
            return "its tracks run %s hours together" % _figure(
                round(total / 3600, 1))
    return ""


def is_episode_name(name: str) -> bool:
    """Whether ``name`` is the way a podcast download names an episode: it
    opens with a date - "20240105 Title", "2024-01-05 Title" - or ends in a
    YouTube id."""
    stem = _stem(name)
    return bool(_EPISODE_DATE.match(stem) or onlinecover.youtube_id(stem))


def are_episodes(names: list[str]) -> bool:
    """Whether the audio files ``names`` of one folder are a series'
    episodes by their names: at least two, most of them named as one."""
    if len(names) < ALBUM_MIN_TRACKS:
        return False
    return 2 * sum(1 for name in names if is_episode_name(name)) > len(names)


def image_size(path: str) -> tuple[int, int]:
    """An image file's (width, height), or (0, 0) when it cannot be read."""
    try:
        done = subprocess.run(
            imagemagick.identify_argv(["-ping", "-format", "%w %h\\n",
                                       imagecodecs.coder_prefixed(path)]),
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL)
    except OSError:
        return 0, 0
    if done.returncode != 0:
        return 0, 0
    return onlinecover.largest_size(done.stdout.decode("utf-8", "replace"))


def _pixels(size: tuple[int, int]) -> int:
    return size[0] * size[1]


def _shown(size: tuple[int, int]) -> str:
    return "%dx%d" % size


def _figure(value: float) -> str:
    return "%g" % value


def is_book(source: str) -> bool:
    """Whether ``source`` is the only audio file in its folder: a joined book,
    looked for by its folder's name the way concat-audio looks for one."""
    folder = os.path.dirname(source) or "."
    try:
        names = os.listdir(folder)
    except OSError:
        return False
    return sum(1 for n in names if _suffix(n) in onlinecover.AUDIO_SUFFIXES
               and os.path.isfile(os.path.join(folder, n))) == 1


# --- the run --------------------------------------------------------------------

@dataclass
class Tally:
    embedded: list[str] = field(default_factory=list)
    beside: list[str] = field(default_factory=list)
    unwritten: list[str] = field(default_factory=list)
    missed: list[str] = field(default_factory=list)
    too_small: list[str] = field(default_factory=list)
    # The folders of episodes their series' artwork was written for.
    series: list[str] = field(default_factory=list)
    # The episodes nothing but their series' artwork was found for.
    series_only: list[str] = field(default_factory=list)
    cannot_carry: int = 0
    own_cover: int = 0
    folder_cover: int = 0
    album_cover: int = 0
    below_minimum: int = 0
    done_before: int = 0
    failed_before: int = 0
    # Under -j: the covers kept, those taken out of a copy, those that could
    # not be, the unfit cover images with why, and those not judged.
    kept: int = 0
    stripped: list[str] = field(default_factory=list)
    unstripped: list[str] = field(default_factory=list)
    unfit_images: list[tuple[str, str]] = field(default_factory=list)
    unjudged: int = 0


@dataclass
class Failure:
    """One row of the fail log: what was looked for, when, how it went and
    what was tried."""

    when: str
    what: str
    kind: str
    outcome: str
    search: str = ""
    catalogues: str = ""
    model: str = ""
    model_sites: str = ""

    def cells(self) -> list[str]:
        return [_cell(value) for value in (
            self.when, self.what, self.kind, self.outcome, self.search,
            self.catalogues, self.model, self.model_sites)]


def _cell(value: str) -> str:
    """``value`` fit for one cell of a TSV row: no tab or line break in it."""
    return re.sub(r"[\t\r\n]+", " ", value).strip()


def failure_from(what: str, kind: str, outcome: str,
                 attempt: coverattempts.Attempt | None,
                 now: datetime.datetime | None = None) -> Failure:
    """The fail log's row for ``what``, from what its search tried. The
    search is "code" where only the catalogues were asked, "AI" where only
    a model searched, "code+AI" where both did, and "none" where neither
    was asked."""
    attempt = attempt or coverattempts.Attempt()
    if attempt.asked_a_model:
        model = ", ".join(attempt.models)
    elif attempt.no_model:
        model = "not asked: " + attempt.no_model
    else:
        model = "not asked"
    return Failure(
        when=(now or datetime.datetime.now()).astimezone().isoformat(
            timespec="seconds"),
        what=what, kind=kind, outcome=outcome,
        search="+".join(([] if not attempt.catalogues else ["code"])
                        + (["AI"] if attempt.asked_a_model else [])) or "none",
        catalogues=", ".join(attempt.catalogues),
        model=model,
        model_sites=", ".join(attempt.model_sites))


class FailLog:
    """The files and albums no cover was written for, by their path under
    the input folder, as the last run to look for each left them.

    Rewritten whole each time it changes, so a run that is stopped leaves
    it as far as it got; one found since drops off it. Nothing is written
    while ``readonly``, as on a dry run."""

    def __init__(self, path: str, input_dir: str, readonly: bool = False):
        self.path = path
        self.input_dir = input_dir
        self.readonly = readonly
        self.entries: dict[str, Failure] = {}
        # The folders are checked on a thread of their own, which drops
        # what is done from the log while the search adds what failed.
        self._lock = threading.Lock()

    @staticmethod
    def input_of(path: str) -> str:
        """The input folder the fail log at ``path`` is about, or "" when
        there is none there or it does not say."""
        try:
            with open(path, encoding="utf-8") as handle:
                for line in handle:
                    if line.startswith(_FAIL_INPUT):
                        return line[len(_FAIL_INPUT):].rstrip("\r\n")
        except OSError:
            pass
        return ""

    @classmethod
    def for_input(cls, script_dir: str, input_dir: str,
                  readonly: bool = False) -> FailLog:
        """The fail log of ``input_dir``: the one named after it, or - where
        that one is another folder's of the same name - the first numbered
        after it that is this folder's or nobody's."""
        name = os.path.basename(input_dir.rstrip(os.sep)) or "root"
        for number in range(1, 1000):
            shown = name if number == 1 else "%s (%d)" % (name, number)
            path = commands.logs_file(script_dir, FAIL_LOG % shown)
            owner = cls.input_of(path)
            if not os.path.exists(path) or owner == input_dir:
                break
        fails = cls(path, input_dir, readonly)
        fails.load()
        return fails

    def load(self) -> None:
        try:
            with open(self.path, encoding="utf-8") as handle:
                lines = handle.read().splitlines()
        except OSError:
            return
        for line in lines:
            if not line.strip() or line.startswith("#"):
                continue
            cells = line.split("\t")
            if tuple(cells) == FAIL_COLUMNS or len(cells) < 4:
                continue
            cells += [""] * (len(FAIL_COLUMNS) - len(cells))
            failure = Failure(*cells[:len(FAIL_COLUMNS)])
            self.entries[failure.what] = failure

    def __contains__(self, relative: str) -> bool:
        return relative in self.entries

    def record(self, failure: Failure) -> None:
        with self._lock:
            self.entries[failure.what] = failure
            self._save()

    def forget(self, relative: str) -> None:
        with self._lock:
            if self.entries.pop(relative, None) is not None:
                self._save()

    def _save(self) -> None:
        """The log as it stands written, or removed when nothing is left in
        it. A log that cannot be written is said once, and the run goes on:
        it is a record of the search, not its result."""
        if self.readonly:
            return
        if not self.entries:
            safety.remove_quietly(self.path)
            return
        lines = [
            "# What find-covers wrote no cover for, the last time each was",
            "# looked for. search: code = only the cover catalogues were",
            "# asked; AI = only a language model searched the web;",
            "# code+AI = both.",
            "# Rerun with -f to look for these again and nothing else, or",
            "# with -k to leave them alone and carry on with the rest.",
            _FAIL_INPUT + self.input_dir,
            "\t".join(FAIL_COLUMNS),
        ]
        lines += ["\t".join(failure.cells()) for failure in sorted(
            self.entries.values(), key=lambda failure: version_key(
                failure.what))]
        partial = os.path.join(os.path.dirname(self.path), PARTIAL_PREFIX
                               + os.path.basename(self.path))
        try:
            with open(partial, "w", encoding="utf-8", newline="\n") as handle:
                handle.write("\n".join(lines) + "\n")
            os.replace(partial, self.path)
        except OSError as error:
            safety.remove_quietly(partial)
            runlog.warn('the fail log "%s" could not be written: %s; the run '
                        "goes on without it" % (self.path, error))
            self.readonly = True


@dataclass
class Held:
    """A cover the input has, to be judged under -j: the cover of ``what`` -
    a folder or a file, under the input - kept as the image ``image`` there,
    or, where that is "", carried by the file itself."""

    what: str
    image: str = ""

    @property
    def label(self) -> str:
        return "%s (%s)" % (self.what or ".",
                            os.path.basename(self.image) if self.image
                            else "embedded")


@dataclass
class Run:
    input_dir: str
    output_dir: str
    ram_dir: str
    model_meter: str
    resolution: str
    # A cover with fewer pixels than this is looked to be replaced, and one
    # found with fewer is not written; 0 never.
    min_pixels: int = 0
    # Whether a file that is no album track has its cover written beside it
    # rather than embedded.
    sidecar: bool = False
    # Whether an album's tracks are looked for one by one.
    per_track: bool = False
    # A file that is no album track, shorter or smaller than this, is left
    # alone; 0 holds none to it.
    min_seconds: float = 0.0
    min_bytes: int = 0
    # Whether the catalogues are asked before the model; not when a model
    # searches straight away under -A.
    catalogues: bool = True
    tally: Tally = field(default_factory=Tally)
    # The files and albums looked for to replace a small cover, with that
    # cover's size.
    replacing: dict[str, tuple[int, int]] = field(default_factory=dict)
    # The albums looked for, by their folder, with their tracks.
    albums: dict[str, list[str]] = field(default_factory=dict)
    # The folders whose files are episodes of one series, looked for one by
    # one, with whether the series' artwork is still wanted as their cover
    # image - not when the input has one that was not looked past.
    episode_folders: dict[str, bool] = field(default_factory=dict)
    # Where what no cover was written for is listed; None keeps no list.
    fails: FailLog | None = None
    # Under -j, the models that may judge a cover on sight; none judges
    # only its size.
    judge_lookers: list = field(default_factory=list)

    def copy_of(self, relative: str) -> str:
        """Where the copy of one input file or folder is written."""
        return os.path.join(self.output_dir, relative)

    def too_small(self, size: tuple[int, int]) -> bool:
        """Whether a cover of ``size`` is looked to be replaced. One whose size
        could not be read is kept, since nothing is known to be gained."""
        return 0 < _pixels(size) < self.min_pixels

    def plan(self, relatives: list[str],
             ignore_folder_covers: bool) -> list[str]:
        """What is looked for, in order: an album by its folder, any other
        file by itself - counting why not where not."""
        return [relative
                for looked in self.plan_folders(relatives, ignore_folder_covers)
                for relative in looked]

    def plan_folders(self, relatives: list[str], ignore_folder_covers: bool
                     ) -> Iterator[list[str]]:
        """:meth:`plan` one folder at a time, as each is checked: what is
        looked for in it, [] where nothing is."""
        for folder, files in by_folder(relatives).items():
            yield self.plan_folder(folder, files, ignore_folder_covers)

    def plan_folder(self, folder: str, files: list[str],
                    ignore_folder_covers: bool) -> list[str]:
        """What is looked for among the audio files ``files`` of ``folder``."""
        path = os.path.join(self.input_dir, folder)
        album = is_album(path, files)
        why = ""
        if album:
            why = whole_of_its_own(path, files)
            if why:
                album = False
                runlog.detail("    %s: no album, %s" % (
                    self.label_of_album(folder, len(files)), why))
        if album and not self.per_track:
            return ([folder]
                    if self.wanted_album(folder, files, ignore_folder_covers)
                    else [])
        if (not album and len(files) >= ALBUM_MIN_TRACKS
                and (why or are_episodes(files)
                     or whole_of_its_own(path, files))):
            self.episode_folders[folder] = self.input_lacks_series_art(
                folder, ignore_folder_covers)
        return [relative for relative in files
                if self.wanted(relative, ignore_folder_covers)]

    def batches(self, wanted: list[str]
                ) -> list[tuple[str | None, list[str]]]:
        """``wanted`` as it is looked for: each episode of a series together
        with the others of its folder, by that folder, and anything else by
        itself, under None - in the order of each one's first."""
        batched: list[tuple[str | None, list[str]]] = []
        series: dict[str, list[str]] = {}
        for relative in wanted:
            folder = os.path.dirname(relative)
            if relative in self.albums or folder not in self.episode_folders:
                batched.append((None, [relative]))
            elif folder in series:
                series[folder].append(relative)
            else:
                series[folder] = [relative]
                batched.append((folder, series[folder]))
        return batched

    def input_lacks_series_art(self, folder: str,
                          ignore_folder_covers: bool) -> bool:
        """Whether the series of episodes in ``folder`` lacks a cover image
        of its own in the input - one too small not counting - or it is
        looked past."""
        if ignore_folder_covers:
            return True
        beside = album_cover(os.path.join(self.input_dir, folder))
        if not beside:
            return True
        return self.too_small(image_size(beside) if self.min_pixels
                              else (0, 0))

    def wanted_album(self, folder: str, tracks: list[str],
                     ignore_folder_covers: bool) -> bool:
        """Whether the album in ``folder`` is looked for: whether it lacks a
        cover image - what its tracks carry is not asked."""
        shown = self.label_of_album(folder, len(tracks))
        done = album_cover(self.copy_of(folder))
        if not done and all(self.output_cover(t) for t in tracks):
            done = "a cover for every track"
        if done:
            self.tally.done_before += 1
            runlog.detail("    %s: in the output already (%s)"
                          % (shown, os.path.basename(done)))
            self.forget_failed(folder)
            return False
        if not ignore_folder_covers:
            beside = album_cover(os.path.join(self.input_dir, folder))
            if beside:
                size = image_size(beside) if self.min_pixels else (0, 0)
                if not self.too_small(size):
                    self.tally.album_cover += 1
                    runlog.detail("    %s: has the cover image %s"
                                  % (shown, os.path.basename(beside)))
                    return False
                self.replacing[folder] = size
                runlog.detail("    %s: the cover image %s is only %s"
                              % (shown, os.path.basename(beside),
                                 _shown(size)))
        self.albums[folder] = tracks
        return True

    def output_cover(self, relative: str, own_only: bool = False) -> str:
        """What in the output already gives the file ``relative`` a cover,
        whichever way it was written, or "": a cover image in its folder
        there - unless ``own_only`` - an image named after it, or a copy of
        it - in any audio format - that carries one."""
        folder = self.copy_of(os.path.dirname(relative))
        found = "" if own_only else album_cover(folder)
        if found:
            return found
        stem = shell_lower(_stem(relative))
        try:
            names = sorted(os.listdir(folder), key=version_key)
        except OSError:
            return ""
        for name in names:
            if shell_lower(_stem(name)) != stem:
                continue
            path = os.path.join(folder, name)
            suffix = _suffix(name)
            if suffix in onlinecover.IMAGE_SUFFIXES or (
                    suffix in onlinecover.AUDIO_SUFFIXES and os.path.isfile(path)
                    and onlinecover.has_embedded_cover(path)):
                return path
        return ""

    def below_minimum(self, source: str) -> str:
        """Why ``source`` is too short or too small to be looked for, or "".
        A length that cannot be read holds it to nothing."""
        if self.min_bytes:
            try:
                size = os.path.getsize(source)
            except OSError:
                size = self.min_bytes
            if size < self.min_bytes:
                return "smaller than %s MB" % _figure(self.min_bytes / 1e6)
        if self.min_seconds:
            seconds = onlinecover.media_seconds(source)
            if 0 < seconds < self.min_seconds:
                return ("shorter than %s minute(s)"
                        % _figure(self.min_seconds / 60))
        return ""

    def wanted(self, relative: str, ignore_folder_covers: bool) -> bool:
        """Whether ``relative`` is looked for, counting why not where not.
        An episode's folder cover image is its series' artwork, not its own
        cover: only an image named after it counts."""
        source = os.path.join(self.input_dir, relative)
        episode = os.path.dirname(relative) in self.episode_folders
        done = self.output_cover(relative, own_only=episode)
        if done:
            self.tally.done_before += 1
            runlog.detail("    %s: in the output already (%s)"
                          % (relative, os.path.basename(done)))
            self.forget_failed(relative)
            return False
        if (not self.sidecar
                and not relative.lower().endswith(mutagentags.COVER_SUFFIXES)):
            self.tally.cannot_carry += 1
            runlog.detail("    %s: a %s cannot carry a cover"
                          % (relative, _suffix(relative)))
            return False
        why = self.below_minimum(source)
        if why:
            self.tally.below_minimum += 1
            runlog.detail("    %s: %s" % (relative, why))
            return False
        small = (0, 0)
        if not ignore_folder_covers:
            beside = own_image(source) if episode else folder_cover(source)
            if beside:
                size = image_size(beside) if self.min_pixels else (0, 0)
                if not self.too_small(size):
                    self.tally.folder_cover += 1
                    runlog.detail("    %s: has the cover image %s beside it"
                                  % (relative, os.path.basename(beside)))
                    return False
                small = size
                runlog.detail("    %s: the cover image %s beside it is only %s"
                              % (relative, os.path.basename(beside),
                                 _shown(size)))
        if onlinecover.has_embedded_cover(source):
            size = (onlinecover.embedded_cover_size(source)
                    if self.min_pixels else (0, 0))
            if not self.too_small(size):
                self.tally.own_cover += 1
                runlog.detail("    %s: carries a cover of its own" % relative)
                return False
            runlog.detail("    %s: the cover it carries is only %s"
                          % (relative, _shown(size)))
            small = max(small, size, key=_pixels)
        if _pixels(small):
            self.replacing[relative] = small
        return True

    @staticmethod
    def label_of_album(folder: str, tracks: int) -> str:
        return "%s (album of %d tracks)" % (folder or ".", tracks)

    def label(self, relative: str) -> str:
        """``relative`` as a listing shows it: an album as its folder and
        track count, and with the size of the small cover it is looked for
        to replace, where it is."""
        if relative in self.albums:
            shown = self.label_of_album(relative, len(self.albums[relative]))
        else:
            shown = relative
        small = self.replacing.get(relative)
        return ("%s (its cover is %s)" % (shown, _shown(small)) if small
                else shown)

    def find(self, relative: str) -> None:
        """One file or album looked for, and what was found written."""
        source = os.path.normpath(os.path.join(self.input_dir, relative))
        scratch, status = ramscratch.ram_scratch_dir("findCovers")
        if status != 0 or not scratch:
            runlog.error("no scratch directory for %s" % self.label(relative))
            self.tally.missed.append(relative)
            self.note_outcomes([relative], {})
            return
        before = self.outcomes_so_far()
        try:
            with coverattempts.recording() as trail:
                self._find_in(relative, source, scratch)
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
        self.note_outcomes([relative], {relative: trail.get("")}, before)

    # The tally's lists of what no cover was written for, with what the fail
    # log says of each.
    FAILED_OUTCOMES = (("missed", "no cover found"),
                       ("too_small", "only a cover under the minimum found"),
                       ("unwritten", "a cover found but not written"),
                       ("series_only", "only the series' artwork found"))
    WRITTEN_OUTCOMES = ("embedded", "beside")

    def outcomes_so_far(self) -> dict[str, int]:
        """How long each of the tally's lists of outcomes is."""
        return {name: len(getattr(self.tally, name))
                for name in [n for n, _ in self.FAILED_OUTCOMES]
                + list(self.WRITTEN_OUTCOMES)}

    def note_outcomes(self, relatives: list[str],
                      attempts: dict[str, coverattempts.Attempt | None],
                      before: dict[str, int] | None = None) -> None:
        """What became of ``relatives`` since the tally stood at ``before``
        put in the fail log: each one no cover was written for listed with
        what its search tried, ``attempts`` by it, and each one written
        taken off."""
        if self.fails is None:
            return
        before = before or {}
        wanted = set(relatives)
        for name in self.WRITTEN_OUTCOMES:
            for relative in getattr(self.tally, name)[before.get(name, 0):]:
                if relative in wanted:
                    self.fails.forget(relative)
        for name, outcome in self.FAILED_OUTCOMES:
            for relative in getattr(self.tally, name)[before.get(name, 0):]:
                if relative in wanted:
                    self.fails.record(failure_from(
                        relative, self.kind_of(relative), outcome,
                        attempts.get(relative)))

    def forget_failed(self, relative: str) -> None:
        if self.fails is not None:
            self.fails.forget(relative)

    def kind_of(self, relative: str) -> str:
        """What ``relative`` was looked for as: an album, an episode, a
        book or a track."""
        if relative in self.albums:
            return "album"
        if os.path.dirname(relative) in self.episode_folders:
            return "episode"
        if is_book(os.path.join(self.input_dir, relative)):
            return "book"
        return "track"

    def _search(self, relative: str, source: str, scratch: str) -> str:
        """The image found for one file or album, or ""."""
        tracks = self.albums.get(relative)
        if tracks is not None:
            paths = [os.path.join(self.input_dir, t) for t in tracks]
            seconds = sum(onlinecover.media_seconds(p) for p in paths)
            stereo = onlinecover.media_channels(paths[0]) >= 2
            return thumbnails.online_book_cover(
                source, seconds, stereo, os.path.join(scratch, "album"),
                self.model_meter, root=self.input_dir,
                catalogues=self.catalogues)
        seconds = onlinecover.media_seconds(source)
        stereo = onlinecover.media_channels(source) >= 2
        if is_book(source):
            return thumbnails.online_book_cover(
                os.path.dirname(source), seconds, stereo,
                os.path.join(scratch, "book"), self.model_meter,
                root=self.input_dir, catalogues=self.catalogues)
        return onlinecover.track_image(source, seconds, scratch,
                                       stereo=stereo,
                                       meter_file=self.model_meter,
                                       root=self.input_dir,
                                       catalogues=self.catalogues)

    def wants_series_art(self, folder: str) -> bool:
        """Whether the series of episodes in ``folder`` still lacks its own
        artwork as its cover image: in the output, or - where it was not
        looked past - in the input."""
        if album_cover(self.copy_of(folder)):
            return False
        return self.episode_folders.get(folder, True)

    def find_series(self, folder: str, relatives: list[str]) -> None:
        """The episodes ``relatives`` of the series in ``folder`` looked for
        together, and the series' artwork with them while it is wanted: what
        is found for each episode embedded or written beside it, the
        series' written once as the folder's cover image."""
        scratch, status = ramscratch.ram_scratch_dir("findCovers")
        if status != 0 or not scratch:
            runlog.error("no scratch directory for %s" % (folder or "."))
            self.tally.missed.extend(relatives)
            self.note_outcomes(relatives, {})
            return
        before = self.outcomes_so_far()
        try:
            with coverattempts.recording() as trail:
                self._find_series_in(folder, relatives, scratch)
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
        # Each episode's own search, with the one for the series' artwork
        # that served them all.
        shared = trail.get("") or coverattempts.Attempt()
        attempts: dict[str, coverattempts.Attempt | None] = {}
        for relative in relatives:
            own = trail.get(os.path.normpath(
                os.path.join(self.input_dir, relative)))
            attempts[relative] = own.merged(shared) if own else shared
        self.note_outcomes(relatives, attempts, before)

    def _find_series_in(self, folder: str, relatives: list[str],
                        scratch: str) -> None:
        want_series = self.wants_series_art(folder)
        sources = [os.path.normpath(os.path.join(self.input_dir, relative))
                   for relative in relatives]
        images, series = onlinecover.series_images(
            [(source, onlinecover.media_seconds(source),
              onlinecover.media_channels(source) >= 2) for source in sources],
            scratch, meter_file=self.model_meter, root=self.input_dir,
            want_series=want_series, catalogues=self.catalogues)
        if series and want_series:
            self._write_series(relatives[0], folder, series, scratch)
        for relative, source in zip(relatives, sources, strict=True):
            image = images.get(source)
            if not image:
                if series:
                    runlog.detail("    %s: only the series' artwork found"
                                  % self.label(relative))
                    self.tally.series_only.append(relative)
                else:
                    self.tally.missed.append(relative)
                continue
            found = settled_image(image, scratch, keep_png=self.sidecar)
            if not found:
                self.tally.missed.append(relative)
                continue
            self._write_found(relative, source, found, scratch, album=False)

    def _write_series(self, relative: str, folder: str, image: str,
                      scratch: str) -> None:
        """The series' artwork ``image``, found with the episode
        ``relative``, written as ``folder``'s cover image unless it is under
        the minimum."""
        found = settled_image(image, scratch, keep_png=True, stem="series")
        if not found:
            return
        size = image_size(found) if self.min_pixels else (0, 0)
        if self.too_small(size):
            runlog.detail("    %s: the series' artwork found, %s, is under "
                          "%s megapixels" % (folder or ".", _shown(size),
                                             _figure(self.min_pixels / 1e6)))
            return
        if self._write_beside(relative, found, folder, ALBUM_COVER_STEM,
                              counted=False):
            self.tally.series.append(folder)

    def _find_in(self, relative: str, source: str, scratch: str) -> None:
        album = relative in self.albums
        image = self._search(relative, source, scratch)
        if not image:
            self.tally.missed.append(relative)
            return
        found = settled_image(image, scratch, keep_png=album or self.sidecar)
        if not found:
            self.tally.missed.append(relative)
            return
        self._write_found(relative, source, found, scratch, album)

    def _write_found(self, relative: str, source: str, found: str,
                     scratch: str, album: bool) -> None:
        """The image ``found`` for one file or album written, where it is
        worth it."""
        why = self.unworthy(relative, found)
        if why:
            runlog.detail("    %s: the cover found, %s"
                          % (self.label(relative), why))
            self.tally.too_small.append(relative)
            return

        if album:
            self._write_beside(relative, found, relative, ALBUM_COVER_STEM)
        elif self.sidecar:
            self._write_beside(relative, found, os.path.dirname(relative),
                               _stem(relative))
        else:
            self._embed(relative, source, found, scratch)

    def unworthy(self, relative: str, found: str) -> str:
        """Why the image ``found`` for ``relative`` is not written, or "": it
        is under the minimum, or no larger than the small cover it would
        replace. One whose size cannot be read is written only where there
        is no cover to lose."""
        small = self.replacing.get(relative)
        if not self.min_pixels and not small:
            return ""
        size = image_size(found)
        if self.too_small(size):
            return "%s, is under %s megapixels" % (
                _shown(size), _figure(self.min_pixels / 1e6))
        if small and _pixels(size) <= _pixels(small):
            return "%s, is no larger than its own %s" % (_shown(size),
                                                         _shown(small))
        return ""

    def _write_beside(self, relative: str, found: str, folder: str,
                      stem: str, counted: bool = True) -> bool:
        """``found`` written as ``stem`` in the output's ``folder``; whether
        it was. Unless ``counted`` is False, ``relative`` is tallied as
        written or not."""
        target_dir = self.copy_of(folder)
        name = stem + _suffix(found)
        target = os.path.join(target_dir, name)
        partial = os.path.join(target_dir, PARTIAL_PREFIX + name)
        try:
            os.makedirs(target_dir, exist_ok=True)
            safety.remove_at_exit(partial)
            shutil.copyfile(found, partial)
            os.replace(partial, target)
        except OSError as error:
            runlog.warn("%s: the cover found could not be written: %s"
                        % (self.label(relative), error))
            if counted:
                self.tally.unwritten.append(relative)
            return False
        log("    Wrote %s" % os.path.relpath(target, self.output_dir))
        if counted:
            self.tally.beside.append(relative)
        return True

    def _embed(self, relative: str, source: str, found: str,
               scratch: str) -> None:
        copy = self.copy_of(relative)
        os.makedirs(os.path.dirname(copy), exist_ok=True)
        partial = os.path.join(os.path.dirname(copy),
                               PARTIAL_PREFIX + os.path.basename(copy))
        safety.remove_at_exit(partial)
        shutil.copy2(source, partial)
        cover = os.path.join(scratch, "cover.jpg")
        if thumbnails.embed_cover_file(
                relative, partial, found, cover, thumbnails.cover_threshold(),
                thumbnails.cover_quality(), self.resolution,
                origin="an online search") != 0:
            os.remove(partial)
            runlog.warn("%s: the cover found could not be embedded" % relative)
            self.tally.unwritten.append(relative)
            return
        # The source's own modification time: the copy is the source with a
        # cover, and the embed is what bumped it.
        shutil.copystat(source, partial)
        os.replace(partial, copy)
        log("    Embedded in %s" % os.path.relpath(copy, self.output_dir))
        self.tally.embedded.append(relative)

    # --- judging the covers there are (-j) --------------------------------------

    def held_covers(self, relatives: list[str]) -> list[Held]:
        """The covers the input has, folder by folder: each folder's cover
        image, then each file's image named after it and the cover it
        carries - counting why not where a file's is not judged."""
        held: list[Held] = []
        for folder, files in by_folder(relatives).items():
            beside = album_cover(os.path.join(self.input_dir, folder))
            if beside:
                held.append(Held(folder, os.path.relpath(beside,
                                                         self.input_dir)))
            for relative in files:
                held.extend(self.held_by(relative, beside))
        return held

    def held_by(self, relative: str, folder_image: str) -> list[Held]:
        """The covers of the file ``relative`` to be judged: the image named
        after it, unless it is ``folder_image``, and the one it carries."""
        source = os.path.join(self.input_dir, relative)
        why = self.below_minimum(source)
        if why:
            self.tally.below_minimum += 1
            runlog.detail("    %s: %s" % (relative, why))
            return []
        held: list[Held] = []
        own = own_image(source)
        if own and own != folder_image:
            held.append(Held(relative, os.path.relpath(own, self.input_dir)))
        if not onlinecover.has_embedded_cover(source):
            return held
        if os.path.exists(self.copy_of(relative)):
            self.tally.done_before += 1
            runlog.detail("    %s: in the output already" % relative)
        elif not relative.lower().endswith(mutagentags.COVER_SUFFIXES):
            self.tally.cannot_carry += 1
            runlog.detail("    %s: the cover a %s carries cannot be taken out"
                          % (relative, _suffix(relative)))
        else:
            held.append(Held(relative))
        return held

    def judge(self, held: Held) -> None:
        """One cover judged, and taken out of a copy of its file - or listed,
        for an image - where it is unfit."""
        scratch, status = ramscratch.ram_scratch_dir("findCovers")
        if status != 0 or not scratch:
            runlog.error("no scratch directory for %s" % held.label)
            self.tally.unjudged += 1
            return
        try:
            self._judge_in(held, scratch)
        finally:
            shutil.rmtree(scratch, ignore_errors=True)

    def _judge_in(self, held: Held, scratch: str) -> None:
        source = os.path.join(self.input_dir, held.what)
        picture = (os.path.join(self.input_dir, held.image) if held.image
                   else carried_cover(source, scratch))
        if not picture:
            runlog.warn("%s: the cover it carries could not be read, so it is "
                        "kept" % held.what)
            self.tally.unjudged += 1
            return
        why = self.unworthy(held.what, picture)
        if why:
            why = "the cover, " + why
        elif self.judge_lookers:
            fit, said = aicover.judge_cover(
                picture, _stem(held.what) if held.what else
                os.path.basename(self.input_dir), self.subject_of(held.what),
                lookers=self.judge_lookers, meter_file=self.model_meter)
            if fit is False:
                why = "a model that sees finds it unfit" + (
                    ": " + said if said else "")
            elif fit is None:
                runlog.detail("    %s: not judged on sight, %s"
                              % (held.label, said))
        if not why:
            self.tally.kept += 1
            runlog.detail("    %s: kept" % held.label)
            return
        log("    %s: %s" % (held.label, why))
        if held.image:
            self.tally.unfit_images.append((held.image, why))
            return
        self._strip(held.what, source)

    def subject_of(self, what: str) -> onlinecover.Subject:
        """What the folder or file ``what`` is judged as: a folder, and a
        file that is the only audio in its own, as a book by the folder's
        name and its tracks' tags; any other file as a track."""
        path = os.path.normpath(os.path.join(self.input_dir, what))
        folder = path if os.path.isdir(path) else os.path.dirname(path)
        if os.path.isdir(path) or is_book(path):
            tracks = [os.path.join(folder, name) for name in sorted(
                os.listdir(folder), key=version_key)
                if _suffix(name) in onlinecover.AUDIO_SUFFIXES
                and os.path.isfile(os.path.join(folder, name))]
            seconds = sum(onlinecover.media_seconds(t) for t in tracks)
            stereo = bool(tracks) and onlinecover.media_channels(tracks[0]) >= 2
            return onlinecover.book_subject(folder, tracks, seconds, stereo,
                                            meter_file=self.model_meter,
                                            root=self.input_dir)
        return onlinecover.track_subject(
            path, onlinecover.media_seconds(path),
            onlinecover.media_channels(path) >= 2,
            meter_file=self.model_meter, root=self.input_dir)

    def _strip(self, relative: str, source: str) -> None:
        """A copy of ``source`` without the cover it carries written at
        ``relative`` in the output."""
        copy = self.copy_of(relative)
        os.makedirs(os.path.dirname(copy), exist_ok=True)
        partial = os.path.join(os.path.dirname(copy),
                               PARTIAL_PREFIX + os.path.basename(copy))
        safety.remove_at_exit(partial)
        shutil.copy2(source, partial)
        if (mutagentags.remove_cover(partial) != 0
                or onlinecover.has_embedded_cover(partial)):
            safety.remove_quietly(partial)
            runlog.warn("%s: the cover could not be taken out" % relative)
            self.tally.unstripped.append(relative)
            return
        shutil.copystat(source, partial)
        os.replace(partial, copy)
        log("    Took the cover out of a copy in %s"
            % os.path.relpath(copy, self.output_dir))
        self.tally.stripped.append(relative)


def carried_cover(source: str, scratch: str) -> str:
    """The cover ``source`` carries, drawn out into ``scratch`` under the
    extension of its kind, or "" when none could be."""
    thumbnails.extract_source_cover(source, scratch)
    drawn = os.path.join(scratch, "tempCover.jpg")
    if not os.path.isfile(drawn) or os.path.getsize(drawn) == 0:
        return ""
    kind = onlinecover.image_kind(drawn)
    if kind and kind != "jpg":
        named = os.path.join(scratch, "tempCover." + kind)
        os.replace(drawn, named)
        return named
    return drawn


def settled_image(image: str, scratch: str, keep_png: bool,
                  stem: str = "found") -> str:
    """``image`` moved to ``scratch`` as found.jpg (or ``stem``.jpg) - or,
    with ``keep_png``, as a .png for a PNG - turned into a JPEG first where
    it is neither; "" when that fails."""
    kept = _KEPT_IMAGE_SUFFIXES.get(_suffix(image))
    if kept and (kept == ".jpg" or keep_png):
        found = os.path.join(scratch, stem + kept)
        os.replace(image, found)
        return found
    found = os.path.join(scratch, stem + ".jpg")
    toolcapture.run(imagemagick.convert_argv(
        ["-quiet", imagecodecs.coder_prefixed(image), found]),
        warning="the cover found was not converted to a JPEG")
    return found if os.path.isfile(found) else ""


def model_straight_away() -> tuple[bool, str]:
    """Whether a model searches for every cover straight away, the
    catalogues not asked first: under -A, where one can search and one can
    look. Else why not - "" without -A."""
    if not runcontext.get(runcontext.AI_VARIABLE):
        return False, ""
    if not aicover.enabled():
        return False, "the %s setting is off" % aicover.SWITCH_VARIABLE
    for task in (llmroster.COVER_SEARCH, llmroster.COVER_LOOK):
        models, why = llmroster.optional(task)
        if not models:
            return False, why
    return True, ""


def report(run: Run, looked_for: list[str]) -> None:
    tally = run.tally
    spans, models = modelmeter.gathered(run.model_meter)
    if models.requests > 1:
        log("Cover model over the run: "
            + modelmeter.rate_line("all", spans.seconds, models))
    if tally.missed:
        log("No cover found for:")
        for relative in tally.missed:
            log("  " + run.label(relative))
    if tally.too_small:
        log("Only a cover under %s megapixels found for:"
            % _figure(run.min_pixels / 1e6))
        for relative in tally.too_small:
            log("  " + run.label(relative))
    if tally.unwritten:
        log("A cover found but not written for:")
        for relative in tally.unwritten:
            log("  " + run.label(relative))
    skipped = []
    if tally.album_cover:
        skipped.append("%d album(s) have a cover image" % tally.album_cover)
    if tally.own_cover:
        skipped.append("%d carry their own" % tally.own_cover)
    if tally.folder_cover:
        skipped.append("%d have a cover image beside them" % tally.folder_cover)
    if tally.below_minimum:
        skipped.append("%d are under the minimum length or size"
                       % tally.below_minimum)
    if tally.done_before:
        skipped.append("%d are in the output already" % tally.done_before)
    if tally.cannot_carry:
        skipped.append("%d cannot carry a cover" % tally.cannot_carry)
    if tally.failed_before:
        skipped.append("%d failed before" % tally.failed_before)
    albums = sum(1 for relative in looked_for if relative in run.albums)
    what = "%d file(s)" % (len(looked_for) - albums)
    if albums:
        what = "%d album(s) and %s" % (albums, what)
    written = ["%d embedded" % len(tally.embedded)]
    if tally.beside or run.albums or run.sidecar:
        written.append("%d written as an image" % len(tally.beside))
    if tally.series or run.episode_folders:
        written.append("%d series' cover(s) written as an image"
                       % len(tally.series))
    if tally.series_only:
        written.append("%d episode(s) with only the series' cover"
                       % len(tally.series_only))
    written.append("%d not written" % len(tally.unwritten))
    written.append("%d not found" % len(tally.missed))
    if tally.too_small:
        written.append("%d too small" % len(tally.too_small))
    runlog.result("Looked for %s: %s%s."
                  % (what, ", ".join(written),
                     ("; skipped: " + ", ".join(skipped)) if skipped else ""))
    if tally.embedded or tally.beside:
        runlog.result('Written to "%s"' % run.output_dir)
    if run.fails is not None and run.fails.entries:
        runlog.result('%d without a cover listed in "%s" - rerun with -f to '
                      "look for them again, or -k to leave them alone"
                      % (len(run.fails.entries), run.fails.path))


def report_judged(run: Run, held: list[Held]) -> None:
    tally = run.tally
    spans, models = modelmeter.gathered(run.model_meter)
    if models.requests > 1:
        log("Cover model over the run: "
            + modelmeter.rate_line("all", spans.seconds, models))
    if tally.unfit_images:
        log("Unfit cover images, left in the input to remove:")
        for image, why in tally.unfit_images:
            log("  %s: %s" % (image, why))
    if tally.unstripped:
        log("An unfit cover that could not be taken out of:")
        for relative in tally.unstripped:
            log("  " + relative)
    skipped = []
    if tally.below_minimum:
        skipped.append("%d are under the minimum length or size"
                       % tally.below_minimum)
    if tally.done_before:
        skipped.append("%d are in the output already" % tally.done_before)
    if tally.cannot_carry:
        skipped.append("%d carry one that cannot be taken out"
                       % tally.cannot_carry)
    judged = ["%d kept" % tally.kept,
              "%d taken out of a copy" % len(tally.stripped),
              "%d unfit image(s) listed" % len(tally.unfit_images)]
    if tally.unstripped:
        judged.append("%d not taken out" % len(tally.unstripped))
    if tally.unjudged:
        judged.append("%d not read" % tally.unjudged)
    runlog.result("Judged %d cover(s): %s%s."
                  % (len(held), ", ".join(judged),
                     ("; skipped: " + ", ".join(skipped)) if skipped else ""))
    if tally.stripped:
        runlog.result('Written to "%s"' % run.output_dir)


def _judge_run(run: Run, relatives: list[str], dry_run: bool) -> int:
    log('Checking %d audio file(s) in "%s" for the covers they have'
        % (len(relatives), run.input_dir))
    held = run.held_covers(relatives)
    if dry_run:
        for one in held:
            runlog.result(one.label)
        runlog.result("%d cover(s) would be judged." % len(held))
        return 0
    for index, one in enumerate(held, start=1):
        safety.exit_if_aborted()
        log("[%d/%d] %s" % (index, len(held), one.label))
        run.judge(one)
    report_judged(run, held)
    return 0


def cli(argv: list | None = None) -> int:
    settings.load()
    runlog.start_run(argv)
    if tooldeps.require_declared_packages(
            commands.program_name(__spec__.name)):
        return 1
    if argv is None:
        argv = sys.argv[1:]
    return main(argv, program=commands.program_name(__spec__.name))


def main(argv: list, program: str = "find-covers",
         script_dir: str = "") -> int:
    declaration = spec(program)
    try:
        result = clioptions.parse(declaration, argv)
        clioptions.settle_verbosity(result)
    except clioptions.HelpRequested:
        sys.stdout.write(clioptions.help_text(declaration))
        return 0
    except clioptions.UsageError as error:
        clioptions.refuse_usage(declaration, error.message)
        return 1

    if clioptions.args_out_of_range(len(result.positionals), 2, 2):
        sys.stdout.write(clioptions.no_args_text(declaration))
        return 1
    if "f" in result.given and "k" in result.given:
        clioptions.refuse_usage(
            declaration, "-f looks for nothing but what -k leaves alone: "
            "give one of them")
        return 1
    judge = "j" in result.given
    beside_the_point = [letter for letter in "fikst" if letter in result.given]
    if judge and beside_the_point:
        clioptions.refuse_usage(
            declaration, "-j judges the covers there are and looks for none: "
            "-%s has nothing to do with it" % beside_the_point[0])
        return 1

    input_arg, output_arg = result.positionals
    if not os.path.isdir(input_arg):
        clioptions.refuse_missing_dir(declaration, input_arg)
        return 1
    input_dir = os.path.realpath(input_arg)
    output_dir = os.path.realpath(output_arg)
    if safety.require_separate_output(input_dir, output_dir):
        return 1
    straight_away, why_not = (False, "") if judge else model_straight_away()
    if not judge and not straight_away and not onlinecover.enabled():
        runlog.error("the coverSearch setting is off, so there is nothing to "
                     "look with. Nothing was changed.", kind="usage")
        return 1
    if tooldeps.require_tools(program,
                              ("ffprobe", imagemagick.CONVERT_SPEC)
                              + (("ffmpeg",) if judge else ())):
        return 1

    relatives = audio_files(input_dir)
    if not relatives:
        return safety.fail_no_relevant_input(
            input_arg, "audio files (%s)"
            % enums.extension_list(list(enums.AUDIO_EXTENSIONS)))

    ramscratch.init_ram_base()
    try:
        ram_dir, status = ramscratch.ram_scratch_dir("findCovers")
        if status != 0 or not ram_dir:
            sys.stderr.write("\nError: no scratch directory could be made for "
                             "this run.\nNothing was changed.\n")
            return 1
        ramscratch.add_exit_cleanup([ram_dir])
        safety.init_abort_flag(os.path.join(ram_dir, "abortRequested"))
        safety.trap_run_abort()
        megapixels = float(result.values["minMegapixels"]
                           or DEFAULT_MIN_MEGAPIXELS)
        minutes = float(result.values["minMinutes"] or 0)
        megabytes = float(result.values["minMegabytes"] or 0)
        dry_run = "n" in result.given
        run = Run(input_dir, output_dir, ram_dir,
                  os.path.join(ram_dir, "coverModel.meter"),
                  imagesizes.geometry(imagesizes.DEFAULT_TIER) or "",
                  min_pixels=round(megapixels * 1_000_000),
                  sidecar="s" in result.given,
                  per_track="t" in result.given,
                  min_seconds=minutes * 60,
                  min_bytes=round(megabytes * 1_000_000),
                  catalogues=not straight_away,
                  fails=None if judge else FailLog.for_input(
                      script_dir or commands.script_dir(), input_dir,
                      readonly=dry_run))
        if judge:
            lookers, why_none = llmroster.optional(llmroster.COVER_LOOK)
            run.judge_lookers = lookers
            if not lookers:
                log("Only the covers' size is judged: no model looks at them, "
                    "since %s" % why_none)
            return _judge_run(run, relatives, dry_run)
        if straight_away:
            log("A model searches for every cover; the catalogues are not "
                "asked")
        elif why_not:
            log("The catalogues are asked first: no model searches straight "
                "away, since %s" % why_not)
        return _run(run, relatives, "i" in result.given, dry_run,
                    failed="f" if "f" in result.given
                    else "k" if "k" in result.given else "")
    finally:
        ramscratch.run_exit_cleanup()


def by_fail_log(run: Run, wanted: list[str], failed: str) -> list[str]:
    """``wanted`` as -f or -k (``failed``) has it: under -f only what the
    fail log lists, under -k none of it - counted as failed before."""
    if not failed or run.fails is None:
        return wanted
    if failed == "f":
        return [relative for relative in wanted if relative in run.fails]
    kept = [relative for relative in wanted if relative not in run.fails]
    run.tally.failed_before += len(wanted) - len(kept)
    for relative in wanted:
        if relative in run.fails:
            runlog.detail("    %s: failed before, at %s" % (
                relative, run.fails.entries[relative].when))
    return kept


def _run(run: Run, relatives: list[str], ignore_folder_covers: bool,
         dry_run: bool, failed: str = "") -> int:
    if failed == "f" and (run.fails is None or not run.fails.entries):
        runlog.result("No fail log lists anything in \"%s\": nothing to look "
                      "for again." % run.input_dir)
        return 0
    log('Checking %d audio file(s) in "%s" for a cover'
        % (len(relatives), run.input_dir))
    if dry_run:
        count = 0
        for looked in run.plan_folders(relatives, ignore_folder_covers):
            looked = by_fail_log(run, looked, failed)
            for relative in looked:
                runlog.result(run.label(relative))
            count += len(looked)
        runlog.result("%d file(s) or album(s) would be looked for." % count)
        return 0
    # The folders are checked on a thread of their own, the search starting
    # on the first folder with something to look for while the rest are
    # still being checked: on a large tree the checks alone take a long while.
    wanted: list[str] = []
    checked = False
    stderr = sys.stderr
    output = workerpool.HeldOutput(stderr)

    def batches() -> Iterator[tuple[tuple[str | None, list[str]], int]]:
        nonlocal checked
        output.ahead = threading.get_ident()
        for looked in run.plan_folders(relatives, ignore_folder_covers):
            if safety.abort_requested():
                return
            looked = by_fail_log(run, looked, failed)
            wanted.extend(looked)
            for batch in run.batches(looked):
                yield batch, 0
        checked = True
        log("Checked all %d audio file(s): %d file(s) or album(s) to look for"
            % (len(relatives), len(wanted)))

    def total() -> str:
        """How many are looked for - while the check goes on, so far."""
        return "%d" % len(wanted) if checked else "%d+" % len(wanted)

    sys.stderr = output
    queue = workerpool.ahead(batches(), max(1, len(relatives)), log=log)
    index = 0
    try:
        while True:
            # The check's held lines come out between two searches, and
            # while the run waits on the check.
            output.live(True)
            batch = next(queue, None)
            output.live(False)
            if batch is None:
                break
            safety.exit_if_aborted()
            folder, batched = batch
            if folder is None:
                index += 1
                log("[%d/%s] %s" % (index, total(), run.label(batched[0])))
                run.find(batched[0])
                continue
            log("[%d-%d/%s] %s: %d episode(s) of one series" % (
                index + 1, index + len(batched), total(), folder or ".",
                len(batched)))
            index += len(batched)
            run.find_series(folder, batched)
    finally:
        output.live(True)
        queue.close()
        output.live(True)
        sys.stderr = stderr
    safety.exit_if_aborted()
    report(run, wanted)
    return 0


if __name__ == "__main__":
    sys.exit(cli())
