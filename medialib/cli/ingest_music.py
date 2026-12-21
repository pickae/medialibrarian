"""ingest-music: a folder of freshly downloaded music, ingested into a clean
lossless library.

Every lossless source is re-encoded to a normalised FLAC (16-bit at 48 kHz or
less, the source's own resolution with -k), everything else is copied across,
large cover images become AVIF, stray videos are remuxed to MKV,
cue sheets give up their chapters into the flacs they describe, and beets and
`clean-folder-structure` finish the names off. The download tree itself is never
renamed.

Running the same download folder again adds only what is new, which takes some
doing: the last run ENDED by cleaning the library's names, so nothing in there is
called what this script called it. Three things survive that.

  * Every ingested flac records the download it came from, so a track already in
    the library is recognised whatever it is called now.
  * Those same records say which FOLDER a release lives in now, so this run's
    copies and cover art are written there rather than into a second folder named
    after the download.
  * A sidecar or a cover carries no such tag, so one the library already holds
    under a cleaned name is recognised by its content instead.

Without all three the library doubles on every run.
"""

import collections
import os
import re
import shutil
import subprocess
import sys
import time

from medialib import commands
from medialib.cli import ingest_music_discs as musicdiscs
from medialib.lib import (
    aimusic,
    beetsextras,
    clioptions,
    console,
    cuechapters,
    discimages,
    downloadcleanup,
    durationcheck,
    enums,
    ffmpegselect,
    formatting,
    imagecodecs,
    imagemagick,
    imagesizes,
    keepparts,
    musiclayout,
    mutagentags,
    ramscratch,
    runcontext,
    runlog,
    safety,
    settings,
    statusline,
    toolcapture,
    tooldeps,
    workerpool,
)
from medialib.lib.runlog import log

USAGE_HEAD = """Usage:
    {program} [options] <downloadDir> <ingestDir> [opusCopyDir]

    downloadDir   directory holding the freshly downloaded music to ingest
    ingestDir     directory the cleaned/encoded library is written to
                  (created if it does not exist)
    opusCopyDir   directory the 120 kbps Opus copies are written to
                  (optional; defaults to the sibling folder "<ingestDir>opus")

Options:"""

OPT_SPEC = """
h |  | Print this help page.
c | <file> | The beets config the tagging phase runs with. The one that
                  ships with the package for the musicLayout setting is the
                  default, and its "directory: ." resolves to <ingestDir>
                  because beets runs from inside it - a config that names a
                  directory of its own moves the library there.
                  Default the shipped medialib/config/beets.yaml
j | <jobs> | Run up to <jobs> encoder processes in parallel
                  (default: the number of CPU cores).
k | [part] | keep <part>: takes nothing away. The parts are resolution,
                  downloads and covers, comma-separated, and a bare -k keeps
                  all three. resolution: the source's bit depth and sample
                  rate, which a run otherwise turns into 16-bit at 48 kHz or
                  less. Kept, the lossless copy stays at the source's
                  resolution; the Opus copies are not affected. downloads:
                  the download folder is not changed - no duplicate is
                  deleted, and a multi-disc folder is split in the run's
                  scratch, not in place. covers: cover images are copied as
                  they are whatever their size, and the cover a track embeds
                  is not scaled down. A folder literally named "covers" is
                  written ./covers: the word after -k goes to -k when it is a
                  part.
o |  | Offline: the tagging phase is skipped, so the run reaches no
                  network and needs no beets.
"""

OPT_VARS = "j:jobs k:keepParts c:beetsConfig o:offline"
OPT_COLUMN = 18
OPT_LONG = "h:help j:jobs k:keep c:beets-config o:offline"

USAGE_TAIL = """

Dependencies:
    ffmpeg, mkvtoolnix, ImageMagick, rsync, fdupes and beets (unless -o).
    Optional: flock (numbers the progress lines), flac (beets' check of the
    ingested files for damage), python3-discogs-client (Discogs as a
    second source, with the discogsToken setting), and for the discs a
    download may hold beside an audio CD's image (.bin or .img and its .cue):
    sacd_extract (an SACD), makemkvcon (a Blu-ray) and dvda2track (a PCM
    DVD-Audio disc; an MLP one needs only ffmpeg)."""

# The lossless sources the encoder takes: the lossless containers, and the
# DSF and DSDIFF files an SACD is ripped into. DSD is one bit at megahertz
# rates, which no PCM resolution is the same as: kept, it is encoded at
# 24-bit 176.4 kHz, past which a DSD stream holds only its shaped noise.
LOSSLESS_SOURCE_EXTENSIONS = enums.LOSSLESS_AUDIO_EXTENSIONS + ("dsf", "dff")
DSD_CODECS = ("dsd_lsbf", "dsd_msbf", "dsd_lsbf_planar", "dsd_msbf_planar")
DSD_KEPT_RATE = 176400
# How many of beets' last lines on stderr are kept, for the reason an import
# that stopped gives.
TEED_LINES = 200

# Cover-image conversion: only images of at least this size are re-encoded to
# AVIF (smaller ones are copied unchanged), and the AVIF encode settings. The
# size and the quality are settings.
COVER_MIN_BYTES_VARIABLE = "musicCoverAvifBytes"
COVER_AVIF_DEPTH = "10"
COVER_AVIF_QUALITY_VARIABLE = "musicCoverAvifQuality"
COVER_AVIF_SPEED = "2"

def cover_min_bytes() -> int:
    """The size, in bytes, from which an album's cover becomes AVIF."""
    return int(settings.number(COVER_MIN_BYTES_VARIABLE))


# Flac parameters.
HEARING_THRESHOLD = 48000
EXPERIMENTAL_FLAC_LEVEL = "12"

# The Vorbis comment every ingested flac carries, holding the path (relative to
# the download folder) of the track it was made from. Upper case because that is
# the Vorbis-comment convention, and its own name because the two sides of that
# round trip must spell it identically.
INGEST_SOURCE_TAG = "INGESTSOURCE"

# ImageMagick spends about four threads on one image whatever we do.
IMAGE_THREADS_PER_CONVERSION = 4

# The Opus copies the run ends with.
OPUS_COPY_BITRATE = "120"

# One chapter is a CHAPTERnn= line plus its CHAPTERnnNAME= line, so a chapter
# list shorter than this holds no complete chapter.
LINES_PER_CHAPTER = 2

# The stray video containers remuxed into Matroska. Matched on the bare suffix,
# which also catches a name ending in those letters without a dot.
STRAY_VIDEO_SUFFIXES = ("avi", "mp4", "m4v", "flv", "flv2", "m3u8", "mov",
                        "webm", "mpg")

_CHAPTER_START = re.compile(r"^CHAPTER[0-9]+=(.+)$")


def spec(program: str) -> "clioptions.Spec":
    return clioptions.with_shared_options(clioptions.Spec(
        head=USAGE_HEAD.format(program=program),
        options=OPT_SPEC,
        long=OPT_LONG,
        vars=OPT_VARS,
        flags="optionalArg:k:^(covers|downloads|resolution)(,(covers|downloads|resolution))*$",
        column=OPT_COLUMN,
        tail=USAGE_TAIL,
    ))


# --- the pure questions -------------------------------------------------------

def is_lossless_codec(codec: str) -> bool:
    """``isLosslessCodec``: is this codec, as ffprobe spells it, one of the
    lossless ones this script re-encodes? An SACD's DSD among them."""
    codec = enums.shell_lower(codec)
    return codec in enums.LOSSLESS_CODECS or codec in DSD_CODECS


def is_dsd_codec(codec: str) -> bool:
    """Whether ffprobe's codec is an SACD's one-bit DSD."""
    return enums.shell_lower(codec) in DSD_CODECS


def chapter_time_ms(timestamp: str) -> int:
    """``chapterTimeMs``: an OGM "H:MM:SS.mmm" timestamp as whole milliseconds.

    Each field is read as base-10, because "08" is not octal here, and the
    value is computed with its own unit factors rather than the matching ones
    in the cue library - it must not depend on an ambient global.
    """
    hours, _, rest = timestamp.partition(":")
    minutes, _, seconds_and_ms = rest.rpartition(":")
    seconds, _, milliseconds = seconds_and_ms.partition(".")
    return (_base_ten(hours) * 3600000 + _base_ten(minutes) * 60000
            + _base_ten(seconds) * 1000 + _base_ten(milliseconds))


def _base_ten(field: str) -> int:
    """One timestamp field as a base-10 integer, 0 if it is not one."""
    try:
        return int(field, 10)
    except ValueError:
        return 0


def max_chapter_ms(chapter_lines: list) -> int:
    """``maxChapterMs``: the largest chapter START in a chapter list."""
    largest = 0
    for line in chapter_lines:
        found = _CHAPTER_START.match(line)
        if not found:
            continue
        largest = max(largest, chapter_time_ms(found.group(1)))
    return largest


def _one_level(directory: str, matches) -> list:
    """The files directly in ``directory`` whose name ``matches``, in the order
    ``find`` walks them."""
    try:
        with os.scandir(directory) as entries:
            found = [entry.path for entry in entries
                     if entry.is_file(follow_symlinks=False)
                     and matches(entry.name)]
    except OSError:
        return []
    return found


def flac_for_cue(cue: str) -> str:
    """``flacForCue``: the flac a cue sheet belongs to, or "" when undecidable.

    Its own name first; failing that, a folder holding exactly ONE flac and ONE
    cue leaves nothing to be ambiguous about.
    """
    directory = os.path.dirname(cue) or "."
    stem = enums.shell_lower(os.path.splitext(os.path.basename(cue))[0])

    sibling = _one_level(
        directory,
        lambda name: enums.shell_lower(name) == stem + ".flac")
    if sibling:
        return sorted(sibling)[0]

    flacs = _one_level(directory,
                       lambda name: enums.lower_extension_of(name) == "flac")
    cues = _one_level(directory,
                      lambda name: enums.lower_extension_of(name) == "cue")
    if len(flacs) == 1 and len(cues) == 1:
        return flacs[0]
    return ""


def has_twin_in(path: str, directory: str) -> bool:
    """``hasTwinIn``: does ``directory`` already hold, under some other name, a
    file with exactly these bytes?

    The other half of the problem the folder map solves. A run cleans the names
    of what it COPIED as well as of what it encoded, so the next run's copy of
    the same sidecar matches nothing by name and lands beside it as a second
    copy. A flac says what it came from; a rip log or a booklet scan carries no
    tag to say it, so what identifies it is what it IS.

    Size first and only then a comparison, so the read happens for the one
    candidate that could match rather than for every file in the folder.
    """
    try:
        size = os.stat(path).st_size
    except OSError:
        return False
    for candidate in _one_level(directory, lambda name: True):
        try:
            if os.path.samefile(candidate, path):
                continue
            if os.stat(candidate).st_size != size:
                continue
        except OSError:
            continue
        if _same_bytes(candidate, path):
            return True
    return False


def _same_bytes(left: str, right: str) -> bool:
    """``cmp -s``, which answers no rather than raising for a file it cannot
    read."""
    try:
        with open(left, "rb") as one, open(right, "rb") as two:
            while True:
                block_one = one.read(65536)
                block_two = two.read(65536)
                if block_one != block_two:
                    return False
                if not block_one:
                    return True
    except OSError:
        return False


def delete_unneeded_cue(root: str, counters=None) -> int:
    """``deleteUnneededCue``: drop every cue sheet whose companion flac is not
    beside it.

    Only worth asking after the encoding and the chapter embedding have both run:
    the copy brings every cue across before a single flac has been encoded, so
    pruning them where the copy happens threw away every cue in the release -
    each one an orphan at that moment.
    """
    dropped = 0
    for parent, _dirs, names in os.walk(root):
        for name in sorted(names):
            if not name.endswith(".cue"):
                continue
            cue = os.path.join(parent, name)
            if os.path.isfile(os.path.splitext(cue)[0] + ".flac"):
                continue
            try:
                os.remove(cue)
            except OSError:
                continue
            dropped += 1
            if counters is not None:
                counters.bump("cuesDropped")
    return dropped


# --- writing where the library actually keeps things --------------------------
# Everything except the flacs is addressed by its path in the DOWNLOAD, and the
# flacs are what know better: each records the download it came from, so the
# folder a flac lives in IS the folder that download folder became.

def read_folder_map(path: str) -> dict:
    """The finished answer, as the workers read it: a download-relative folder to
    the folder in the library that holds what was ingested from it, listed only
    where the two differ."""
    try:
        with open(path, "rb") as handle:
            fields = handle.read().split(b"\0")
    except OSError:
        return {}
    pairs = {}
    for index in range(0, len(fields) - 1, 2):
        pairs[fields[index].decode("utf-8", "surrogateescape")] = \
            fields[index + 1].decode("utf-8", "surrogateescape")
    return pairs


def resolve_ingested_dir(wanted: str, folder_map: dict) -> str:
    """``resolveIngestedDir``: where this download folder's files belong, as a
    path relative to the library ("." for its root).

    The same path it was given whenever nothing is known about it, so an unmapped
    run behaves exactly as it did before.
    """
    return folder_map.get(wanted, wanted)


def ingest_path_for(relative: str, ingest_dir: str, folder_map: dict,
                    new_extension: str = "") -> str:
    """``ingestPathFor``: where one download file's output belongs in the library
    - its folder resolved as above, its name kept, or its extension replaced for
    the encoder's .flac and the cover's .avif.

    Checked, because this destination is WORKED OUT rather than walked to: the
    folder comes from a map learnt from a file the last run wrote, and every
    encode, copy and rename in the ingest lands where this says.
    """
    directory = os.path.dirname(relative) or "."
    name = os.path.basename(relative)
    if new_extension:
        name = os.path.splitext(name)[0] + "." + new_extension
    directory = resolve_ingested_dir(directory, folder_map)
    if directory == ".":
        target = os.path.join(ingest_dir, name)
    else:
        target = os.path.join(ingest_dir, directory, name)
    return safety.assert_within(ingest_dir, target, "ingest path")


def ingested_dir_path(relative: str, ingest_dir: str, folder_map: dict) -> str:
    """The library folder one download folder's files belong in, checked the same
    way and for the same reason."""
    return safety.assert_within(
        ingest_dir,
        os.path.join(ingest_dir, resolve_ingested_dir(relative, folder_map)),
        "ingest folder")


def build_ingested_folder_map(pairs_file: str, ingest_dir: str) -> tuple:
    """``buildIngestedFolderMap``: what each download folder became, from the
    direct evidence - the flacs ingested out of it and the folder they are in.

    A folder whose tracks are spread over SEVERAL library folders is recorded as
    ambiguous rather than resolved to one of them: someone has reorganised that
    album by hand, and which folder its rip log now belongs to is not this
    script's guess to make.
    """
    became: dict[str, str] = {}
    ambiguous: set[str] = set()
    try:
        with open(pairs_file, "rb") as handle:
            fields = handle.read().split(b"\0")
    except OSError:
        return became, ambiguous

    for index in range(0, len(fields) - 1, 2):
        source = fields[index].decode("utf-8", "surrogateescape")
        library = fields[index + 1].decode("utf-8", "surrogateescape")
        source_dir = os.path.dirname(source) or "."
        library_dir = os.path.dirname(library)
        # is_within and not startswith: a prefix with no separator under it
        # reads "/srv/musicExtra" as a folder inside "/srv/music".
        if safety.is_within(ingest_dir, library_dir):
            library_dir = os.path.relpath(library_dir, ingest_dir)
        library_dir = library_dir.lstrip("/") or "."
        if source_dir == library_dir:
            continue
        if source_dir in became and became[source_dir] != library_dir:
            ambiguous.add(source_dir)
        else:
            became[source_dir] = library_dir
    return became, ambiguous


def resolve_through_ancestors(wanted: str, became: dict, ambiguous: set) -> str:
    """``resolveThroughAncestors``: the same question for a folder that holds no
    flac of its own.

    A "Scans" subfolder of an album that WAS renamed belongs under the renamed
    album, so the nearest mapped ancestor decides and the path below it is
    carried across unchanged.
    """
    current, suffix = wanted, ""
    while True:
        if current in became and current not in ambiguous:
            base = became[current]
            if base == ".":
                base = ""
            return (base + suffix) or "."
        if current == ".":
            return wanted
        suffix = "/" + os.path.basename(current) + suffix
        current = os.path.dirname(current) or "."


def _download_folders(download_dir: str) -> list:
    """"." and every folder below the download tree: relative, parents first."""
    folders = ["."]
    for parent, dirs, _names in os.walk(download_dir):
        dirs.sort()
        for name in dirs:
            folders.append(os.path.relpath(os.path.join(parent, name),
                                           download_dir))
    return folders


def write_folder_map(download_dir: str, map_file: str, became: dict,
                     ambiguous: set) -> int:
    """``writeFolderMap``: the finished answer for EVERY folder in the download
    tree, so the workers only ever match a path rather than walk up it - and only
    the folders that resolve somewhere else, so an ordinary first run leaves the
    file empty and every path stays exactly what it was."""
    redirects = 0
    with open(map_file, "wb") as handle:
        if not became:
            return 0
        for relative in _download_folders(download_dir):
            resolved = resolve_through_ancestors(relative, became, ambiguous)
            if resolved == relative:
                continue
            handle.write(relative.encode("utf-8", "surrogateescape") + b"\0")
            handle.write(resolved.encode("utf-8", "surrogateescape") + b"\0")
            redirects += 1
            log('  "%s" is "%s" in the library by now - writing there'
                % (relative, resolved))
    return redirects


# --- what the run says while it works -----------------------------------------

class Counters:
    """The shared counters, the per-item lines and the live status row.

    All three are files rather than variables, because the encode and cover
    phases run as worker PROCESSES whose tallies would otherwise die with them.
    The queue position is per PHASE: this script's phases count different things
    (tracks, images, cue sheets, videos), and one counter running across all of
    them would put a track and a cover in the same numbering.
    """

    NAMES = ("current", "encoded", "upToDate", "notLossless", "failed",
             "coverAvif", "coverCopied", "coverAlreadyThere",
             "copiesAlreadyThere", "chaptersEmbedded", "chaptersSkipped",
             "chaptersFailed", "videosRemuxed", "videosFailed", "discsSplit",
             "foldersRefused", "discsRipped", "discsUpToDate", "discsFailed",
             "discsLeftOut",
             "alacRenamed", "cuesDropped", "folderRedirects")

    def __init__(self, counter_dir: str, run_start_epoch: int) -> None:
        self.counter_dir = counter_dir
        self.run_start_epoch = run_start_epoch
        self.duration_file = os.path.join(counter_dir, "duration")
        # The run's console: its lock, the phase's position ("current") and
        # the row, shared with every worker.
        self.console = console.Console(counter_dir)
        self.label = ""
        self.unit = ""
        self.total = 0
        self.shows_speed = False

    def create(self) -> None:
        """The tallies, up front, so the closing report can be asked for figures
        from a phase a Ctrl+C stopped the run before."""
        for name in self.NAMES:
            self._write(os.path.join(self.counter_dir, name), "0")
        self._write(self.duration_file, "0\n")

    @staticmethod
    def _write(path: str, text: str) -> None:
        with open(path, "w") as handle:
            handle.write(text)

    def _read(self, path: str, default: str = "0") -> str:
        try:
            with open(path) as handle:
                return handle.read().strip() or default
        except OSError:
            return default

    def start_phase(self, label: str, unit: str, total: int,
                    shows_speed: bool = False) -> None:
        self.label, self.unit = label, unit
        self.total, self.shows_speed = total, shows_speed
        self.console.set("current", 0)
        self.console.show(self.status_text)

    def end_phase(self) -> None:
        """Stop refreshing the row and leave it behind as this phase's last
        word."""
        self.console.hide()

    def progress(self, line: str) -> None:
        """One counted line, printed under the same lock as the row it displaces.

        On stderr, next to the log lines and the row rather than on stdout: this
        run's account of itself is one interleaved narrative, and splitting it
        over two streams would put the headings on the terminal and the items in
        the file.

        The position counts items STARTED, so an encode announces itself before
        the minutes it takes rather than after them.
        """
        self.console.counted(line, self.total, name="current")

    def advance(self) -> None:
        """Bump the position WITHOUT printing, for a phase whose items are too
        many and too quick to deserve a line each - the provenance scan is one
        ffprobe per flac in a library that can hold tens of thousands."""
        self.console.count("current")

    def note(self, line: str, said: str = "") -> None:
        """One UNCOUNTED line about an item that has already announced itself -
        the warning a failed encode has to give afterwards. Indented, because by
        then the line it belongs to can be several items up the screen.

        ``said`` is what the tool that failed said, replayed under it in the
        same lock (:func:`toolcapture.replay_text`)."""
        self.console.say("    %s\n%s" % (line, said))

    def bump(self, name: str, amount: int = 1) -> None:
        """Add to one of the tallies. Its own lock per counter, so a worker
        recording an outcome never waits on the console lock."""
        path = os.path.join(self.counter_dir, name)
        with open(path + ".lock", "w") as lock, runlog.take_lock(lock):
            try:
                value = int(self._read(path)) + amount
            except ValueError:
                value = amount
            self._write(path, str(value))

    def tally_duration(self, add) -> None:
        """Encoded audio-seconds, tallied as tracks finish rather than probed at
        the end, so a re-run that skipped 90 of 100 already-ingested tracks
        reports the speed of the work IT did."""
        if not add:
            return
        with open(self.duration_file + ".lock", "w") as lock, \
                runlog.take_lock(lock):
            current = formatting.awk_number(self._read(self.duration_file))
            self._write(self.duration_file,
                        "%.3f\n" % (current + formatting.awk_number(add)))

    def value(self, name: str) -> int:
        """One tally, for the closing report. A counter file a phase never
        reached reads as 0: the report is named above every point the run can be
        stopped, so it can be asked for figures from before the phase that
        produces them."""
        try:
            return int(self._read(os.path.join(self.counter_dir, name)))
        except ValueError:
            return 0

    def status_text(self) -> str:
        """ONE line saying how the RUN is doing, pinned under the per-item lines.

        Elapsed is measured from the start of the run, not of the phase, so the
        figure converges on the one the closing report divides by instead of
        dropping at the end. The encoded-audio and speed-up fields are shown only
        where they mean something: during the cover, chapter and remux phases
        nothing is being encoded, and a speed-up frozen at whatever the encoder
        last reached would read as a claim about work that is not happening.

        No ETA, deliberately: the items left are tracks and albums of unknown
        length, so extrapolating from a position in the queue would be inventing
        a number.
        """
        current = self.console.value("current")
        elapsed = max(0, int(time.time()) - self.run_start_epoch)

        # Without flock the counter can lose increments, so the row says how much
        # work there is without claiming a position in it.
        if runlog.have_flock():
            position = "%d/%d %s" % (current, self.total, self.unit)
        else:
            position = "%d %s" % (self.total, self.unit)

        if not self.shows_speed:
            return "  %s %s: elapsed %s" % (self.label, position,
                                            formatting.fmt_clock(elapsed))

        with open(self.duration_file + ".lock", "w") as lock, \
                runlog.take_lock(lock):
            duration = formatting.awk_number(self._read(self.duration_file))
        speed = formatting.fmt_ratio(
            "%.6f" % (duration / elapsed) if elapsed > 0 else "0")
        return "  %s %s: elapsed %s  encoded %s  %sx realtime" % (
            self.label, position, formatting.fmt_clock(elapsed),
            formatting.fmt_clock("%.3f" % duration), speed)


# --- the work -----------------------------------------------------------------

class Run:
    """One run's settings, and the work its queue jobs do."""

    # Declared, not defaulted: the settings dict supplies every one, so a name
    # it does not carry is still an AttributeError at the read.
    download_dir: str
    ingest_dir: str
    script_dir: str
    counters: "Counters"
    skips: safety.RunSkipLog
    # The -k parts this run was told to keep: what a run would otherwise take
    # away is left as the source has it.
    keep_parts: frozenset
    # The download folders the run refused rather than change in place, as
    # relative paths: what a kept download could not be split in the scratch
    # copy, so it is not ingested this run. Empty when nothing was refused.
    refused: frozenset
    # The CD and SACD images of the download, ripped before the encode.
    discs: musicdiscs.Found
    # Where each download folder's tracks actually landed, filled in as the
    # library is read.
    folder_map: dict
    lossless_total: int
    # A number, not None: DEFAULT_TIER is a row of the table by construction.
    cover_max_edge: str
    ingested_sources: str
    ingested_pairs: str
    model_meter: str
    beets_summary: aimusic.Summary | None
    beets_reports: beetsextras.Reports | None
    # Why beets stopped the import before it was done, or "" when it was not
    # stopped.
    beets_failed: str
    # The run's clocks, each unset until the phase it times has begun.
    run_start: float
    run_end: float | None
    encode_start: float | None
    encode_end: float | None

    def __init__(self, **settings) -> None:
        self.__dict__.update(settings)

    # --- the library as it stands --------------------------------------------

    def read_ingest_source(self, flac: str) -> None:
        """``readIngestSource``: what one flac already in the library was made
        from, read back out of the tag the encoder wrote into it.

        A flac without the tag - ingested before it was recorded, or added by
        hand - contributes nothing and falls back to the check by name. The
        appends are serialised: a lost record would only cost a needless
        re-encode, but a half-written one could match the wrong track.
        """
        source = _probe(["ffprobe", "-v", "quiet", "-show_entries",
                         "format_tags=" + INGEST_SOURCE_TAG,
                         "-of", "default=nk=1:nw=1", flac]).strip()
        if source:
            with open(self.ingested_sources + ".lock", "w") as lock, \
                    runlog.take_lock(lock):
                with open(self.ingested_sources, "ab") as handle:
                    handle.write(_bytes(source) + b"\0")
                with open(self.ingested_pairs, "ab") as handle:
                    handle.write(_bytes(source) + b"\0" + _bytes(flac) + b"\0")
        self.counters.advance()

    # --- encoding -------------------------------------------------------------

    def encode(self, relative: str) -> None:
        """One lossless track re-encoded into a normalised FLAC: 16-bit samples,
        capped at 48 kHz - the source's bit depth and sample rate when
        resolution is kept - any embedded cover re-encoded as MJPEG and scaled
        to the cap, at its own size when the covers are kept.

        Every track leaves exactly ONE counted line behind, on all four paths
        through here - encoded, already up to date, not lossless after all, or
        failed - so the phase counter reaches its total and the closing
        categories add up to it.
        """
        output = ingest_path_for(relative, self.ingest_dir, self.folder_map,
                                 "flac")
        source = os.path.join(self.download_dir, relative)

        # Resume, on PROVENANCE rather than on names: this is what survives the
        # ingested copy being renamed by the end of the last run. First, and
        # before the probes, so a re-run over a finished library costs one lookup
        # per track instead of four ffprobe processes.
        if self._already_ingested(relative):
            self.counters.bump("upToDate")
            self.counters.progress("Skip (already ingested): " + relative)
            return

        input_duration = _duration_seconds(source)
        output_duration = _duration_seconds(output)
        codec, rate = _codec_and_rate(source)

        if not is_lossless_codec(codec):
            # A lossless extension over something else - a wav holding mp3 data,
            # an ape that is really a tag dump. Not encoded, and the copy
            # excludes those extensions, so it is not carried across either.
            # Worth a line for exactly that reason: it is the one input a run
            # silently leaves behind.
            self.counters.bump("notLossless")
            self.counters.progress("Skip (not lossless, %s): %s"
                                   % (codec, relative))
            return

        # And the same check by name, for tracks ingested before provenance was
        # recorded: no tag to go by, but a flac of at least the source's length
        # under the expected name is still an ingested track.
        if os.path.isfile(output) and input_duration <= output_duration:
            self.counters.bump("upToDate")
            self.counters.progress("Skip (already ingested): " + relative)
            return

        # The two things the normalisation takes away from the source, or
        # nothing at all when the run keeps the source's resolution: the track
        # is still re-encoded to FLAC, which is what makes the formats uniform.
        # The line's word for the resolution the encode settles on: the cap,
        # with its figure, or the part's - the source's own bit depth and rate,
        # which the source figure below already names.
        source_rate = rate
        keep_resolution = "resolution" in getattr(self, "keep_parts",
                                                  frozenset())
        if keep_resolution and is_dsd_codec(codec):
            rate = min(rate, DSD_KEPT_RATE) if rate else DSD_KEPT_RATE
            sample_args = ["-sample_fmt", "s32", "-ar", str(rate)]
            settled = "24-bit at %s kHz, all of DSD a PCM copy holds" % (
                _khz(rate))
        elif keep_resolution:
            sample_args = []
            settled = "at the source's resolution"
        else:
            # Ultrasound music files are useless.
            rate = min(rate, HEARING_THRESHOLD) if rate else HEARING_THRESHOLD
            sample_args = ["-sample_fmt", "s16", "-ar", str(rate)]
            settled = "16-bit at %s kHz" % _khz(rate)

        # The cover is scaled to the cap, or written at its own size when the
        # run keeps the covers - re-encoded as MJPEG either way, which is what
        # makes the art readable in a flac.
        if "covers" in getattr(self, "keep_parts", frozenset()):
            scale = "format=yuvj420p"
            cover = "the cover at its own size"
        else:
            scale = ("scale='min(%s,iw)':min'(%s,ih)'"
                     ":force_original_aspect_ratio=decrease,format=yuvj420p"
                     % (self.cover_max_edge, self.cover_max_edge))
            cover = "the cover scaled to at most fullHD"

        # Announced before the encode, not after it: a single track is minutes of
        # work, and a line that only appears once it is over says nothing about
        # what the run is doing right now. The line states the two decisions on
        # the source's own figures - the resolution the track is encoded at and
        # what happens to its cover - the way the copy states the tracks it
        # carries across.
        source_figure = ("%s %s kHz" % (codec, _khz(source_rate))
                         if source_rate else codec)
        self.counters.progress(
            "Encoding: %s (%s: %s, %s)"
            % (relative, source_figure, settled, cover))
        argv = ["ffmpeg", "-nostdin", "-hide_banner",
                *toolcapture.ffmpeg_loglevel(),
                "-y", "-i", source, "-map", "0:a:0", "-map", "0:v:0?",
                "-filter:v", scale, "-c:v", "mjpeg", "-c:a", "flac",
                *sample_args,
                "-compression_level", EXPERIMENTAL_FLAC_LEVEL,
                # The provenance the resume check above reads. It survives what
                # happens to the file afterwards - the mutagen chapter write,
                # beets' tag write, and any rename - because all three edit tags
                # they know and leave the rest of the comment block alone.
                "-metadata", "%s=%s" % (INGEST_SOURCE_TAG, relative),
                "-f", "flac", output]
        # ffmpeg's status says it wrote a file, not that it wrote the whole
        # track: a decode that gives up part way still closes a valid flac and
        # exits 0, so the length is what settles it.
        encoded = _tool(argv, relative)
        whole = encoded.ok and durationcheck.verify(
            relative, source, output, input_duration)
        if whole and _copy_mtime(source, output):
            self.counters.bump("encoded")
            # Only counted when the encode landed, so the figure stays the rate
            # of real work.
            self.counters.tally_duration(input_duration)
        else:
            self.counters.bump("failed")
            if encoded.ok and not whole:
                encoded.failure = "exited 0, but its output fell short"
            self.counters.note("WARNING: ffmpeg could not encode this track, "
                               "no flac written: " + relative,
                               "" if whole else toolcapture.replay_text(encoded))

    def _already_ingested(self, relative: str) -> bool:
        """One whole NUL-terminated record in the file equal to this path."""
        try:
            with open(self.ingested_sources, "rb") as handle:
                records = handle.read().split(b"\0")
        except OSError:
            return False
        return _bytes(relative) in records

    # --- cover art ------------------------------------------------------------

    def convert_image(self, relative: str) -> None:
        """One cover image to AVIF when it is large enough to be worth it and no
        output exists yet; otherwise copied across unchanged - as it is
        whatever its size when the run keeps the covers. A failed conversion
        falls back to a plain copy so no art is lost.

        One counted line per image, saying which of the two happened - the AVIF
        encode is seconds of work per file at this speed preset, so a folder of
        scans is a phase with a visible position in it rather than a pause.
        """
        source = os.path.join(self.download_dir, relative)
        output = ingest_path_for(relative, self.ingest_dir, self.folder_map,
                                 "avif")
        copy = ingest_path_for(relative, self.ingest_dir, self.folder_map)
        cover_dir = os.path.dirname(copy)
        try:
            size = os.stat(source).st_size
        except OSError:
            size = 0

        # Copied as it is whatever its size when the run keeps the covers: the
        # AVIF encode is the measure the part keeps out.
        if (size < cover_min_bytes()
                or "covers" in getattr(self, "keep_parts", frozenset())):
            # Unless the library already holds these very bytes. It usually holds
            # them under another name: a cover copied by an earlier run is
            # "folder.png" by now, so a check by name alone would copy it a
            # second time on every run.
            if os.path.isfile(copy) or has_twin_in(source, cover_dir):
                self.counters.bump("coverAlreadyThere")
                self.counters.progress("Cover already in the library: "
                                       + relative)
            else:
                self.counters.bump("coverCopied")
                self.counters.progress("Cover copied as it is: " + relative)
                _copy(source, copy)
            return

        if os.path.isfile(output):
            self.counters.bump("coverAlreadyThere")
            self.counters.progress("Cover already converted: " + relative)
            return

        self.counters.progress("Cover to AVIF (%s): %s"
                               % (formatting.fmt_bytes(size), relative))
        # -depth goes after the source. Before it, it is a read setting, and the
        # AVIF keeps the source's own depth: 8-bit from an 8-bit JPEG, and
        # 12-bit (profile 2, which many decoders cannot play) from a 16-bit PNG.
        argv = imagemagick.convert_argv(
            ["-format", "avif", "-quality",
             "%d" % settings.number(COVER_AVIF_QUALITY_VARIABLE, least=1.0),
             "-define", "heic:speed=" + COVER_AVIF_SPEED,
             imagecodecs.coder_prefixed(source),
             "-depth", COVER_AVIF_DEPTH, output])
        # Counted by what the image ENDED UP as, not by what was attempted: the
        # fall-back copy is a copy, and a tally that called it an AVIF would say
        # the library holds art it does not.
        converted = _tool(argv, relative)
        if converted.ok:
            # The encode is a pure function of the source and these settings, so
            # an AVIF the library already holds under a cleaned name is byte for
            # byte this one: keep theirs, drop ours. The encode itself cannot be
            # skipped that way - what it will produce is only known once it has.
            if has_twin_in(output, cover_dir):
                safety.remove_quietly(output)
                self.counters.bump("coverAlreadyThere")
            else:
                self.counters.bump("coverAvif")
        else:
            self.counters.bump("coverCopied")
            self.counters.note("WARNING: the AVIF encode failed, copying the "
                               "image as it is: " + relative,
                               toolcapture.replay_text(converted))
            _copy(source, copy)

    # --- the serial phases ----------------------------------------------------

    def mux_video(self, files: list) -> None:
        """``muxVideo``: stray video files remuxed into Matroska, replacing the
        original on success so the library holds a single video format."""
        for path in files:
            relative = _relative_to(path, self.ingest_dir)
            self.counters.progress("Remuxing to Matroska: " + relative)
            target = os.path.splitext(path)[0] + ".mkv"
            remuxed = _tool(["mkvmerge", "-o", target, path], relative)
            if remuxed.ok and _remove_tree(path):
                self.counters.bump("videosRemuxed")
            else:
                self.counters.bump("videosFailed")
                self.counters.note("WARNING: mkvmerge could not remux this "
                                   "file, left as it is: " + relative,
                                   "" if remuxed.ok
                                   else toolcapture.replay_text(remuxed))

    def embed_cue_chapters(self, cues: list) -> None:
        """``embedCueChapters``: the chapters a cue sheet describes, written into
        the flac it belongs to.

        Every cue leaves one counted line behind, including the four ways it can
        be declined, so a release whose cue names a disc that never got copied
        does not come out without chapters and without a word about it.
        """
        for cue in cues:
            relative = _relative_to(cue, self.ingest_dir)

            flac = flac_for_cue(cue)
            if not flac:
                self.counters.bump("chaptersSkipped")
                self.counters.progress(
                    "Skip (no flac this cue could belong to): " + relative)
                continue

            lines = cuechapters.chapters_from_cue(cue)
            if len(lines) < LINES_PER_CHAPTER:
                self.counters.bump("chaptersSkipped")
                self.counters.progress("Skip (no chapter in the cue): "
                                       + relative)
                continue

            duration_ms = _duration_ms(flac)
            if duration_ms <= 0:
                self.counters.bump("chaptersSkipped")
                self.counters.progress("Skip (flac reports no duration): "
                                       + relative)
                continue
            # Never write a chapter set that starts at or after the real
            # duration: that cue describes a different disc.
            if max_chapter_ms(lines) >= duration_ms:
                self.counters.bump("chaptersSkipped")
                self.counters.progress(
                    "Skip (chapters start past the flac's end, wrong disc): "
                    + relative)
                continue

            title = os.path.splitext(os.path.basename(flac))[0]
            self.counters.progress("Chapters (%d): %s"
                                   % (len(lines) // LINES_PER_CHAPTER,
                                      relative))
            chapter_file, _status = ramscratch.ram_scratch_file(
                "ingestMusic.chapters")
            with open(chapter_file, "w") as handle:
                handle.write("\n".join(lines) + "\n")
            # --force: the cue is what the release says its chapters are.
            written = mutagentags.embed_chapters(flac, chapter_file, title,
                                                 force=True) == 0
            if written:
                self.counters.bump("chaptersEmbedded")
            else:
                self.counters.bump("chaptersFailed")
                self.counters.note(
                    "WARNING: the chapter marks could not be written into "
                    + _relative_to(flac, self.ingest_dir))
            safety.remove_quietly(chapter_file)

    def rename_alac(self, root: str) -> None:
        """``renameAlac``: Apple Music files carry .m4a whether their codec is
        lossy AAC or lossless ALAC, so the lossless ones are renamed up front and
        the later copy hands them to the encoder instead of carrying them across
        as if they were lossy.

        One line per RENAME rather than per m4a examined: a lossy m4a is the
        ordinary case and is meant to be copied, while a file that changed its
        extension before the encoder ever saw it is the kind of thing a run
        should say out loud.
        """
        for path in _find_files(root, lambda name:
                                enums.lower_extension_of(name) == "m4a"):
            codec, _rate = _codec_and_rate(path)
            if codec != "alac":
                continue
            target = os.path.splitext(path)[0] + ".flac"
            if safety.safe_rename(path, target, self.skips):
                self.counters.bump("alacRenamed")
                log("  Lossless m4a (ALAC) renamed for the encoder: "
                    + _relative_to(path, self.download_dir))

    def split_disc_images(self, root: str) -> None:
        """``splittableImagesToSubfolders``: a folder holding several CD images
        (image + CUE per disc) gets one subfolder per disc, so downstream tools
        treat them as separate albums.

        Redundant CUE sidecars are dropped and byte-identical duplicates removed
        first.
        """
        image_extensions = _DISC_IMAGE_EXTENSIONS

        for path in _find_files(root, lambda name: name.endswith(".ape.cue")
                                or name.endswith(".wav.cue")):
            safety.remove_quietly(path)

        # Silenced, like every other fdupes call in this repo: it prints a
        # paragraph per duplicate set it deletes, before the run has said what it
        # is doing at all.
        log("De-duplicating byte-identical files (fdupes)")
        _run(["fdupes", "-q", "-rdN", root])

        for path in _find_files(root, lambda name: name.endswith(".flac.cue")):
            _force_rename(path, os.path.splitext(os.path.splitext(path)[0])[0]
                          + ".cue")

        # The heading waits for the first disc it is about: most releases are a
        # single image or plain tracks, and a heading for a split that never
        # happens would be the only thing the run said about them here.
        announced = False
        for _cue, folder in discs_to_split(root):
            if not announced:
                log("Splitting multi-disc CUE images into subfolders")
                announced = True
            for duplicate in _one_level(
                    folder,
                    lambda name: enums.lower_extension_of(name) == "cue"):
                new_folder = os.path.splitext(duplicate)[0]
                os.makedirs(new_folder, exist_ok=True)
                _move_no_clobber(duplicate, new_folder)
                for extension in ["log"] + image_extensions:
                    companion = os.path.splitext(duplicate)[0] + "." + extension
                    if os.path.isfile(companion):
                        _move_no_clobber(companion, new_folder)
                self.counters.bump("discsSplit")
                log("  Disc moved into a folder of its own: "
                    + _relative_to(new_folder, self.download_dir))


# --- the small commands this run runs out to ----------------------------------

def _bytes(text: str) -> bytes:
    return text.encode("utf-8", "surrogateescape")


def _run(argv: list) -> int:
    """One tool, its own output kept for the replay and the error log when
    it fails. A tool that is not there is a 127 rather than an exception."""
    return toolcapture.watched(argv, on_missing=127, stdin=subprocess.DEVNULL,
                               stdout=subprocess.DEVNULL).returncode


def _tool(argv: list, label: str):
    """One tool doing an item's work, its output kept for the warning a
    failure gives (:func:`toolcapture.replay_text`)."""
    return toolcapture.run(argv, label, report=False)


# The one place this module asks a probe, so a test can answer in its stead.
_probe = toolcapture.stdout_of


def _duration_seconds(path: str) -> int:
    """The duration rounded to whole seconds, 0 for a file it cannot read."""
    text = _probe(["ffprobe", "-i", path, "-show_format", "-v", "quiet"])
    for line in text.splitlines():
        if line.startswith("duration="):
            return int(round(formatting.awk_number(line[len("duration="):])))
    return 0


def _duration_ms(path: str) -> int:
    """``durationMs``: the duration in whole milliseconds, 0 on failure."""
    text = _probe(["ffprobe", "-v", "quiet", "-show_entries",
                   "format=duration", "-of", "default=nk=1:nw=1", path])
    return int(formatting.awk_number(text.strip() or 0) * 1000)


def _codec_and_rate(path: str) -> tuple:
    """The first stream's codec name and sample rate, as ffprobe reports
    them for ``path``."""
    return parse_stream_info(_probe(
        ["ffprobe", "-loglevel", "0", "-print_format", "json",
         "-show_format", "-show_streams", path]))


def parse_stream_info(text: str) -> tuple:
    """The first stream's codec name and sample rate out of ffprobe's JSON -
    an absent codec answering the literal "null", an absent rate 0, and
    anything that is not such a document both."""
    import json
    try:
        document = json.loads(text)
    except ValueError:
        return "null", 0
    if not isinstance(document, dict):
        return "null", 0
    streams = document.get("streams") or []
    if not streams or not isinstance(streams[0], dict):
        return "null", 0
    codec = streams[0].get("codec_name")
    rate = streams[0].get("sample_rate")
    return ("null" if codec is None else str(codec),
            int(formatting.awk_number(rate)) if rate is not None else 0)


def _khz(rate: int) -> str:
    """A sample rate in hertz, in the kHz a line says it in: whole where it
    is whole, the fraction kept where it is not - 48000 is 48, 44100 is 44.1."""
    if not rate:
        return ""
    value = rate / 1000.0
    if value == int(value):
        return str(int(value))
    return ("%.3f" % value).rstrip("0").rstrip(".")


def _copy_mtime(source: str, target: str) -> bool:
    """``touch -r``: the encoded flac keeps its source's modification time."""
    try:
        stamp = os.stat(source)
        os.utime(target, (stamp.st_atime, stamp.st_mtime))
    except OSError:
        return False
    return True


def _copy(source: str, target: str) -> None:
    try:
        os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
        shutil.copy(source, target)
    except OSError:
        pass


def _remove_tree(path: str) -> bool:
    try:
        if os.path.isdir(path) and not os.path.islink(path):
            shutil.rmtree(path)
        else:
            os.remove(path)
    except OSError:
        return False
    return True


def _force_rename(source: str, target: str) -> None:
    """Deliberately not the safe rename: these two names are the same cue sheet,
    and the overwrite is intended."""
    try:
        os.replace(source, target)
    except OSError:
        pass


def _move_no_clobber(source: str, folder: str) -> None:
    """``mv -n``: into the folder, unless something of that name is there."""
    target = os.path.join(folder, os.path.basename(source))
    if os.path.exists(target):
        return
    try:
        os.replace(source, target)
    except OSError:
        pass


def _relative_to(path: str, root: str) -> str:
    """The path with the leading ``root/`` removed, or exactly as it is when it
    does not start there."""
    prefix = root.rstrip("/") + "/"
    return path[len(prefix):] if path.startswith(prefix) else path


def _find_files(root: str, matches) -> list:
    """Every file below ``root`` whose name matches, deterministically ordered."""
    found = []
    for parent, dirs, names in os.walk(root):
        dirs.sort()
        for name in sorted(names):
            path = os.path.join(parent, name)
            if os.path.isfile(path) and matches(name):
                found.append(path)
    return found


def _find_relative(root: str, matches) -> list:
    """The same, as paths relative to ``root``."""
    return [os.path.relpath(path, root) for path in _find_files(root, matches)]


def _is_lossless_source(name: str) -> bool:
    """Whether a file is one the encoder takes."""
    return enums.lower_extension_of(name) in LOSSLESS_SOURCE_EXTENSIONS


def _is_copied_audio(name: str) -> bool:
    """Whether a file is the audio the plain copy carries across as-is: an audio
    extension that is not a lossless one. That is the whole of the copy's audio -
    the lossless ones are the encoder's queue, not the copy's."""
    extension = enums.lower_extension_of(name)
    return (extension in enums.AUDIO_EXTENSIONS
            and extension not in enums.LOSSLESS_AUDIO_EXTENSIONS)


# What a cue sheet's disc image can be: any of the lossless containers, plus
# the ALAC .m4a - the split runs BEFORE renameAlac, so an ALAC image still
# wears the extension it arrived with - and a CD's raw image, which is ripped
# after the split.
_DISC_IMAGE_EXTENSIONS = (list(enums.LOSSLESS_AUDIO_EXTENSIONS) + ["m4a"]
                          + list(discimages.CD_IMAGE_EXTENSIONS))


def discs_to_split(root: str) -> list:
    """The (cue, folder) of every cue sheet the disc split would move: its
    folder holds a second cue, and the image this cue names is there. A folder
    is multi-disc when this names anything in it."""
    to_split = []
    for cue in _find_files(root, lambda name:
                           enums.lower_extension_of(name) == "cue"):
        folder = os.path.dirname(cue)
        cue_count = len(_one_level(
            folder, lambda name: name.endswith(".cue")))
        stem = os.path.splitext(cue)[0]
        has_image = any(os.path.isfile(stem + "." + extension)
                        for extension in _DISC_IMAGE_EXTENSIONS)
        if cue_count < 2 or not has_image:
            continue
        to_split.append((cue, folder))
    return to_split


def _under_any(relative: str, refused: frozenset[str]) -> bool:
    """Whether a relative path is in, or below, one of the refused folders."""
    for folder in refused:
        if folder == "." or relative == folder \
                or relative.startswith(folder + "/"):
            return True
    return False


def _downloads_copy(download_dir: str) -> str:
    """The download tree in the run's scratch, or ``""`` when it cannot be
    made.

    What a kept-downloads run works on: the de-duplication, the disc split and
    the renames all happen on the copy, and the folder itself comes out of the
    run as it went in."""
    size = 0
    for parent, _dirs, names in os.walk(download_dir):
        for name in names:
            try:
                size += os.path.getsize(os.path.join(parent, name))
            except OSError:
                pass
    scratch, _on_disk, status = ramscratch.ram_scratch_dir_for(
        str(size), "ingestMusic.downloads")
    if status != 0 or not scratch:
        return ""
    ramscratch.add_exit_cleanup([scratch])
    if _run(["rsync", "-rm", "--quiet", download_dir + "/", scratch]) != 0:
        ramscratch.release_exit_cleanup([scratch])
        return ""
    return scratch


def _refuse_discs(state, download_dir: str) -> frozenset:
    """The folders of the disc images a kept download cannot ingest without
    the scratch copy - a rip is written beside its image - each named,
    counted, and left in the download."""
    refused = musicdiscs.disc_folders(download_dir)
    for relative in sorted(refused):
        state.counters.bump("foldersRefused")
        state.counters.note(
            'Refused "%s": a disc image is ripped beside itself, which in a '
            "kept download folder happens in the run's scratch copy, and the "
            "copy did not hold. It is not ingested this run, and the download "
            "is left as it was; run without -k downloads to rip it in place."
            % relative)
    return refused


def _refuse_multi_disc(state, download_dir: str) -> frozenset:
    """The multi-disc folders a kept download cannot ingest without the
    scratch copy: each named with what the refusal means, counted, and left in
    the download - not copied, not split, nothing changed."""
    refused = set()
    for _cue, folder in discs_to_split(download_dir):
        relative = os.path.relpath(folder, download_dir)
        if relative in refused:
            continue
        refused.add(relative)
        state.counters.bump("foldersRefused")
        state.counters.note(
            'Refused "%s": a kept download folder is split in the run\'s '
            "scratch, and the scratch copy of the tree did not hold. It is not "
            "ingested this run, and the download is left as it was; run "
            "without -k downloads to split it in place." % relative)
    return frozenset(refused)


# --- the closing report -------------------------------------------------------

def _stat_row(label: str, value) -> None:
    runlog.say("%-20s %s\n" % (label + ":", value))


def _stat_row_if_any(label: str, value) -> None:
    """Only when there is something to say, so an ordinary run of album rips does
    not carry rows of zeroes about ALAC files it never saw."""
    if isinstance(value, int) and value > 0:
        _stat_row(label, value)


def footer(state) -> None:
    counters = state.counters
    tracks = state.lossless_total
    encoded = counters.value("encoded")
    covers = (counters.value("coverAvif") + counters.value("coverCopied")
              + counters.value("coverAlreadyThere"))
    # Each group's own total, so its indented rows always have a heading above
    # them: a run whose only cue sheet was skipped would otherwise print a lone
    # "skipped: 1" under the covers, belonging to nothing.
    cues = (counters.value("chaptersEmbedded")
            + counters.value("chaptersSkipped")
            + counters.value("chaptersFailed"))
    videos = counters.value("videosRemuxed") + counters.value("videosFailed")
    audio_seconds = formatting.awk_number(
        counters._read(counters.duration_file))

    total_seconds = (state.run_end or time.time()) - state.run_start
    # An encode phase that started but never finished is timed up to NOW, not to
    # its own missing end: a run stopped an hour into the encoding did that hour
    # of work, and falling back to the phase's start would report it as having
    # taken no time at an infinite speed-up.
    if state.encode_start:
        encode_seconds = (state.encode_end or time.time()) - state.encode_start
    else:
        encode_seconds = 0

    runlog.say("\nStats\n=====\n")
    _stat_row("Lossless tracks", tracks)
    _stat_row_if_any("  encoded", encoded)
    _stat_row_if_any("  up to date", counters.value("upToDate"))
    _stat_row_if_any("  not lossless", counters.value("notLossless"))
    _stat_row_if_any("  failed", counters.value("failed"))
    _stat_row_if_any("Cover images", covers)
    _stat_row_if_any("  to AVIF", counters.value("coverAvif"))
    _stat_row_if_any("  copied unchanged", counters.value("coverCopied"))
    _stat_row_if_any("  already there", counters.value("coverAlreadyThere"))
    _stat_row_if_any("Cue sheets", cues)
    _stat_row_if_any("  embedded", counters.value("chaptersEmbedded"))
    _stat_row_if_any("  skipped", counters.value("chaptersSkipped"))
    _stat_row_if_any("  failed", counters.value("chaptersFailed"))
    _stat_row_if_any("  dropped, no flac", counters.value("cuesDropped"))
    _stat_row_if_any("Video files", videos)
    _stat_row_if_any("  remuxed to MKV", counters.value("videosRemuxed"))
    _stat_row_if_any("  failed", counters.value("videosFailed"))
    disc_images = (counters.value("discsRipped")
                   + counters.value("discsUpToDate")
                   + counters.value("discsFailed")
                   + counters.value("discsLeftOut"))
    _stat_row_if_any("Disc images", disc_images)
    _stat_row_if_any("  ripped", counters.value("discsRipped"))
    _stat_row_if_any("  already ripped", counters.value("discsUpToDate"))
    _stat_row_if_any("  failed", counters.value("discsFailed"))
    _stat_row_if_any("  left as they are", counters.value("discsLeftOut"))
    _stat_row_if_any("Discs split off", counters.value("discsSplit"))
    _stat_row_if_any("Folders refused", counters.value("foldersRefused"))
    _stat_row_if_any("ALAC renamed", counters.value("alacRenamed"))
    _stat_row_if_any("Folders re-homed", counters.value("folderRedirects"))
    _stat_row_if_any("Already in library",
                     counters.value("copiesAlreadyThere"))
    beets_summary = getattr(state, "beets_summary", None)
    if beets_summary and beets_summary.total_logged:
        _stat_row("Beets skipped", beets_summary.total_logged)
        _stat_row_if_any("  unmatched", beets_summary.skipped)
        _stat_row_if_any("  matched by model", beets_summary.matched)
        _stat_row_if_any("  still unmatched", beets_summary.still_skipped)
        _stat_row_if_any("  duplicates", beets_summary.duplicate_skips)
        _stat_row_if_any("  imported as-is", beets_summary.asis)
    if getattr(state, "beets_failed", ""):
        _stat_row("Beets import", "stopped, the rest untagged")
    beets_reports = getattr(state, "beets_reports", None)
    if beets_reports:
        _stat_row_if_any("Albums missing tracks", beets_reports.missing)
        _stat_row_if_any("Duplicate albums", beets_reports.duplicates)
        _stat_row_if_any("Damaged files", beets_reports.bad)
    _stat_row("Total time", "%s s (%s)" % (
        "%.2f" % total_seconds, formatting.fmt_hms("%.2f" % total_seconds)))

    # Only once there has been an encoding phase to time: everything below
    # divides by the work the encoder did, and a run stopped during the copy did
    # none.
    if encode_seconds > 0:
        _stat_row("Encoding time", "%s s (%s)" % (
            "%.2f" % encode_seconds,
            formatting.fmt_hms("%.2f" % encode_seconds)))
        # Per track and the speed-up both divide by what was ENCODED, not by what
        # was found: a re-run that skipped 90 of 100 tracks did the work of ten,
        # and dividing by a hundred would report a machine ten times faster than
        # it is. The audio figure goes with them: a re-run that found every track
        # up to date encoded none, and "0 s" of it says nothing the rows above
        # have not.
        if encoded > 0:
            _stat_row("Audio encoded", "%d s (%s)" % (
                round(audio_seconds), formatting.fmt_hms(audio_seconds)))
            _stat_row("Time per track",
                      "%.2f s" % (encode_seconds / encoded))
            _stat_row("Real-time speedup", "%sx" % formatting.fmt_ratio(
                "%.6f" % (audio_seconds / encode_seconds)))

    safety.report_safety_skips()
    durationcheck.report()


# --- the run ------------------------------------------------------------------

def main(argv: list, program: str = "ingest-music",
         script_dir: str = "") -> int:
    declaration = spec(program)
    try:
        result = clioptions.parse(declaration, argv)
        clioptions.settle_verbosity(result)
        # The -k parts this run is told to keep, settled with the rest of the
        # command line: a part the run will not keep is refused with the page,
        # like a bad option. A bare -k keeps them all; without the flag the
        # run takes its normal measures and keeps none.
        keep_parts = (keepparts.parse(result.values["keepParts"],
                                      ("covers", "downloads", "resolution"))
                      if "k" in result.given else frozenset())
    except clioptions.HelpRequested:
        sys.stdout.write(clioptions.help_text(declaration))
        return 0
    except clioptions.UsageError as error:
        clioptions.refuse_usage(declaration,
                                error.message)
        return 1

    if clioptions.args_out_of_range(len(result.positionals), 2, None):
        sys.stdout.write(clioptions.no_args_text(declaration))
        return 1

    script_dir = script_dir or commands.script_dir()

    jobs = int(result.values["jobs"] or runlog.cpu_count())
    download_dir = result.positionals[0]
    ingest_dir = result.positionals[1].rstrip("/")
    # The Opus copies land in an optional third argument, defaulting to a sibling
    # folder next to the lossless library.
    opus_copy_dir = (result.positionals[2] if len(result.positionals) > 2
                     else ingest_dir + "opus")

    offline = "o" in result.given
    try:
        layout = musiclayout.chosen(
            os.environ.get(musiclayout.SETTING_VARIABLE, ""))
    except ValueError as error:
        sys.stderr.write("\nThe %s setting: %s.\n\n"
                         % (musiclayout.SETTING_VARIABLE, error))
        return 1
    if offline:
        # The tagging phase will not run, so its config is not asked for.
        beets_config = ""
    else:
        # The option wins over the beetsConfig setting, which settings.load()
        # put in the environment; the file the layout ships is what neither
        # names.
        beets_config = (result.values["beetsConfig"]
                        or os.environ.get("beetsConfig", "")
                        or musiclayout.config_path(layout,
                                                   commands.config_dir()))
        if not os.path.isfile(beets_config):
            sys.stderr.write('\nThe beets config "%s" does not exist.\n\n%s\n'
                             % (beets_config, clioptions.page(declaration)))
            return 1

    # This is a long run - every lossless track re-encoded, then beets over the
    # whole library, then a second library in Opus - so its log lines carry a
    # wall-clock stamp. Exported, so the child scripts this one ends with stamp
    # their own the same way and the console reads as one run rather than two.
    runcontext.settle("LOG_TIMESTAMPS", "1")

    if not os.path.isdir(download_dir):
        clioptions.refuse_missing_dir(declaration,
                                      download_dir)
        return 1

    # Three folders, so three ways to nest one inside another, and all three
    # break the same way: the FLAC library written into the download folder would
    # be ingested again by the next run, and so would the opus copies. Checked
    # before the ingest folder is created, so a refused run leaves nothing
    # behind.
    if safety.require_separate_output(download_dir, ingest_dir):
        return 1
    if safety.require_separate_output(download_dir, opus_copy_dir):
        return 1
    if safety.require_separate_output(ingest_dir, opus_copy_dir):
        return 1

    try:
        return _settle_and_ingest(program, script_dir, download_dir,
                                  ingest_dir, opus_copy_dir, jobs,
                                  keep_parts, beets_config, offline, layout)
    finally:
        # The ffmpeg pin can make the run directory before init_ram_base
        # does, and every refusal after it must hand it back.
        ramscratch.run_exit_cleanup()


def _settle_and_ingest(program: str, script_dir: str, download_dir: str,
                       ingest_dir: str, opus_copy_dir: str, jobs: int,
                       keep_parts: frozenset, beets_config: str,
                       offline: bool, layout: musiclayout.Layout) -> int:
    # Which of this machine's ffmpeg builds does the re-encoding - inherited by
    # the convert-audio child, and settled before the preflight below asks
    # whether PATH can reach one.
    ffmpegselect.select_ffmpeg()
    ffmpegselect.report_ffmpeg_selection()

    # This script's own tools plus everything convert-audio needs, because that
    # runs as a child right at the end: the point of a preflight is lost if the
    # last phase of a long ingest is where a missing encoder finally shows up.
    # beets is what makes this an INGEST rather than a copy, so its absence is a
    # refusal and not a warning - asked only when the tagging phase will run.
    tools = ["ffmpeg", "ffprobe", "rsync", "fdupes", "beet",
             imagemagick.CONVERT_SPEC,
             "mkvmerge", "mkvpropedit", "mkvextract"]
    if offline:
        tools.remove("beet")
    # An SACD's image is ripped with sacd_extract and a Blu-ray with
    # makemkvcon, each needed only where there is one; a CD's needs ffmpeg
    # alone, and a DVD-Audio's ffmpeg or, for a PCM disc, dvda2track, which
    # is asked for when one is met.
    tools += musicdiscs.tools_needed(musicdiscs.find(download_dir))
    if tooldeps.require_tools(program, tools):
        return 1
    runlog.warn_uncounted_progress()
    if not offline:
        _warn_unloadable_plugins(beets_config)

    # Unlike the other wrappers this one ingests a whole download folder rather
    # than one file type, so any file at all is something to do. Only a folder
    # holding no file whatsoever has nothing for it.
    if not _find_files(download_dir, lambda name: True):
        return safety.fail_no_relevant_input(
            download_dir, "the files of a freshly downloaded music release")

    os.makedirs(ingest_dir, exist_ok=True)

    statusline.init_status_line()

    # This run's counters live in a RAM-backed directory together with the
    # safety-skip log and the interrupt flag: they are written once per item by
    # worker processes, so they have to be files every process can see, and they
    # are scratch nobody wants left behind.
    ramscratch.init_ram_base(os.environ.get("musicRamBase", ""))
    counter_dir, status = ramscratch.ram_scratch_dir("ingestMusic.counters")
    if status != 0:
        return 1
    ramscratch.add_exit_cleanup([counter_dir])

    safety.init_safety_log(os.path.join(counter_dir, "safetySkips.log"))
    durationcheck.init_log(os.path.join(counter_dir, "lengthMismatch.log"))
    skips = safety.RunSkipLog()
    safety.init_abort_flag(os.path.join(counter_dir, "abortRequested"))
    safety.trap_run_abort()

    try:
        return _ingest(script_dir, download_dir, ingest_dir,
                       opus_copy_dir, counter_dir, skips, jobs, keep_parts,
                       beets_config, offline, layout)
    finally:
        console.hide_active()


def _ingest(script_dir: str, download_dir: str, ingest_dir: str,
            opus_copy_dir: str, counter_dir: str, skips, jobs: int,
            keep_parts: frozenset, beets_config: str, offline: bool,
            layout: musiclayout.Layout) -> int:
    # Stamped here rather than at the top of the run proper, because the closing
    # report divides by it and the pretreatment below - de-duplicating, splitting
    # discs, copying - is already part of what the run cost.
    run_start = time.time()

    counters = Counters(counter_dir, int(run_start))
    counters.create()

    for name in ("ingestedSources", "ingestedPairs", "folderMap"):
        with open(os.path.join(counter_dir, name), "wb"):
            pass

    cover_tier = imagesizes.DEFAULT_TIER
    state = Run(
        download_dir=download_dir, ingest_dir=ingest_dir,
        script_dir=script_dir, counters=counters, skips=skips,
        keep_parts=keep_parts,
        refused=frozenset(), discs=musicdiscs.Found(),
        folder_map={}, lossless_total=0,
        cover_max_edge=imagesizes.height(cover_tier),
        ingested_sources=os.path.join(counter_dir, "ingestedSources"),
        ingested_pairs=os.path.join(counter_dir, "ingestedPairs"),
        model_meter=os.path.join(counter_dir, "musicModel.meter"),
        beets_summary=None, beets_reports=None, beets_failed="",
        run_start=run_start, run_end=None,
        encode_start=None, encode_end=None)
    safety.set_run_footer(lambda: footer(state))

    # A kept download folder is not changed in place: the run works on the
    # scratch copy of the tree, and the de-duplication, the disc split and the
    # renames all happen on it.
    copy_failed = False
    if "downloads" in keep_parts:
        work_dir = _downloads_copy(download_dir)
        if work_dir:
            download_dir = work_dir
            state.download_dir = work_dir
        else:
            copy_failed = True
            # The copy did not hold: the tree is read, not written - nothing is
            # de-duplicated, renamed or split - and the folders the split needs
            # are refused rather than ingested flat, and so are the disc
            # images, whose rips are written beside them.
            state.refused = (_refuse_multi_disc(state, download_dir)
                             | _refuse_discs(state, download_dir))

    if not copy_failed:
        # Put CD images that need splitting in separate folders if needed.
        state.split_disc_images(download_dir)

        # Before anything reads the tree: an ALAC .m4a is a lossless source wearing a
        # lossy extension, and renaming it now is what puts it in the encoder's queue
        # below instead of in the plain copy.
        state.rename_alac(download_dir)

    # The CD and SACD images, whose rips the encode takes like any other
    # lossless track of the download.
    state.discs = musicdiscs.find(download_dir, state.refused)
    # A disc folder's own structure - its AUDIO_TS, BDMV and the folders
    # beside them - is the disc's, ripped as a whole: no other phase takes
    # its files, the way a refused folder's are not taken.
    state.refused = state.refused | state.discs.held

    # What the library already holds, and under what names, read out of the flacs
    # themselves. Only where there is something lossless to ingest, because it
    # walks the whole library to answer a question a run of nothing but lossy
    # downloads never asks; and before the discs are ripped, because a disc
    # whose rip the library holds is not ripped again.
    if state.discs or any(
            not _under_any(relative, state.refused)
            for relative in _find_relative(download_dir, _is_lossless_source)):
        _read_library_folders(state, download_dir, ingest_dir, counter_dir,
                              jobs)
    musicdiscs.rip(state, state.discs, state._already_ingested)
    safety.exit_if_aborted()

    # The encoder's queue, collected into a list first, and the SAME list both
    # counted and dispatched - a denominator from a second walk could disagree
    # with it over a file that arrived, left, or was renamed in between.
    # Collected after the rips, which are in it.
    lossless_tracks = [
        relative for relative in _find_relative(download_dir,
                                                _is_lossless_source)
        if not _under_any(relative, state.refused)]
    state.lossless_total = len(lossless_tracks)

    # The target folders - each one where the library actually keeps it, which is
    # the same path it has in the download unless a previous run's name cleaning
    # moved it. A refused folder has no target: nothing of it is ingested this
    # run.
    for relative in _download_folders(download_dir)[1:]:
        if _under_any(relative, state.refused):
            continue
        os.makedirs(
            ingested_dir_path(relative, ingest_dir, state.folder_map),
            exist_ok=True)

    _copy_the_rest(state, download_dir, ingest_dir, counters)

    _encode_lossless(state, lossless_tracks, jobs)

    # A CD rip's cue sheet, written for the flac it now is: the original names
    # the image, which the library does not get.
    musicdiscs.write_library_cues(
        state.discs, lambda relative, extension: ingest_path_for(
            relative, ingest_dir, state.folder_map, extension))

    _convert_covers(state, download_dir)

    _settle_videos_and_cues(state, ingest_dir)

    # Tag and organise with beets, against the OUTPUT so the original input is
    # never renamed. The config is the one the run was given - the shipped
    # medialib/config/beets.yaml by default, which travels with the package
    # instead of a personal ~/.config/beets - and beets runs from inside the
    # library so its "directory: ." resolves there. A layout that lets beets
    # name the library moves each matched album, into the folder -d names.
    if offline:
        log("Tagging and organising with beets: skipped, offline")
    else:
        log("Tagging and organising with beets (the %s layout)" % layout.name)
        beets_config = _with_discogs_if_asked(beets_config, layout,
                                              counter_dir)
        beets_log = commands.logs_file(script_dir, "beets.log")
        beets_offset = aimusic.log_offset(beets_log)
        options = musiclayout.beet_options(layout, ingest_dir)
        # beets writes "added" in local time to the second; the reports look
        # for what this run added from here on.
        since = time.strftime("%Y-%m-%dT%H:%M:%S")
        status, output = _run_in_teed(
            ingest_dir, ["beet", "-c", beets_config, *options,
                         "import", musiclayout.import_flags(layout),
                         "-l", beets_log, "."])
        if status != 0:
            _report_import_failure(state, status, output)
        state.beets_summary = aimusic.resolve_skipped(
            ingest_dir, beets_config, beets_log, beets_offset,
            meter_file=state.model_meter, run_beet=_run_in,
            beet_options=options,
            import_flags=musiclayout.import_flags(layout, retry=True))
        log("Reading beets' reports on the library")
        state.beets_reports = beetsextras.run_reports(
            ["beet", "-c", beets_config, *options], ingest_dir, since, log)

    if layout.beets_names and not offline:
        # beets named the library, so its names stay: what it left behind of
        # each album it moved follows the album, and the folders it emptied go.
        log("Moving what beets left behind after the albums it moved")
        _carry_after_beets(state, download_dir, ingest_dir, counter_dir, jobs)
    else:
        # Final name and structure cleanup, applied to the output only. It also
        # prunes any folders left empty in the ingest tree, so no separate
        # prune is needed here.
        log("Cleaning ingested folder and file names")
        _run_child("clean-folder-structure", [ingest_dir], script_dir)

    # The Opus copies of the finished lossless library, reusing convert-audio:
    # its -c also carries the cover art and other sidecar files across, and music
    # tracks fall under its long-file split threshold so they are encoded whole.
    log('Creating %s kbps Opus copies in "%s"'
        % (OPUS_COPY_BITRATE, opus_copy_dir))
    copies_failed = _run_child(
        "convert-audio", ["-cb", OPUS_COPY_BITRATE, "-j", jobs, "-c",
                          ingest_dir, opus_copy_dir], script_dir)

    state.run_end = time.time()
    safety.print_run_footer()
    return workerpool.exit_status(
        1 if durationcheck.failures() or state.beets_failed or copies_failed
        or any(state.counters.value(name) for name in (
            "failed", "videosFailed", "chaptersFailed", "discsFailed")) else 0)


def _read_library_folders(state: Run, download_dir: str, ingest_dir: str,
                          counter_dir: str, jobs: int) -> None:
    """Where the library keeps each release this download holds, read out of
    the flacs already in it: the folder map the copy and the encode write
    through."""
    library_flacs = _find_files(
        ingest_dir,
        lambda name: enums.lower_extension_of(name) == "flac")
    if library_flacs:
        log("Reading what the %d flac(s) already in the library were "
            "made from" % len(library_flacs))
        state.counters.start_phase("reading the library", "flacs",
                                   len(library_flacs))
        workerpool.map(library_flacs, jobs, state.read_ingest_source)
        state.counters.end_phase()
        safety.exit_if_aborted()
        log("  %d of them name the download they came from"
            % _record_count(state.ingested_sources))
        became, ambiguous = build_ingested_folder_map(
            state.ingested_pairs, ingest_dir)
        redirects = write_folder_map(
            download_dir, os.path.join(counter_dir, "folderMap"),
            became, ambiguous)
        state.counters.bump("folderRedirects", redirects)
        state.folder_map = read_folder_map(
            os.path.join(counter_dir, "folderMap"))


def _with_discogs_if_asked(beets_config: str, layout: musiclayout.Layout,
                           scratch_dir: str) -> str:
    """The config beets runs with: with the discogsToken setting, the run's
    own copy of the shipped config, with Discogs added as a second source.

    A config named with -c or beetsConfig is used as it is: it is the
    user's, and so is whether it asks Discogs.
    """
    token = os.environ.get(beetsextras.DISCOGS_VARIABLE, "")
    if not token:
        return beets_config
    shipped = musiclayout.config_path(layout, commands.config_dir())
    if os.path.abspath(beets_config) != os.path.abspath(shipped):
        log("  %s is set, but the config is not a shipped one: add the "
            "discogs plugin to it to have Discogs asked"
            % beetsextras.DISCOGS_VARIABLE)
        return beets_config
    try:
        return beetsextras.write_run_config(beets_config, token, scratch_dir)
    except (OSError, ValueError) as error:
        log("  Discogs not asked: %s" % error)
        return beets_config


def where_beets_put(pairs_file: str, ingest_dir: str) -> dict:
    """What each download folder became once beets moved the albums: the
    library folder its flacs are in now, relative to the library.

    Unlike ``build_ingested_folder_map``, a folder whose flacs are now in
    SEVERAL folders is not ambiguous here. beets put them there, as the
    "Disc N" folders of one album, so the folder they share is the answer.
    It stays unmapped only when the folder they share is the library itself.
    """
    targets: dict[str, set] = {}
    try:
        with open(pairs_file, "rb") as handle:
            fields = handle.read().split(b"\0")
    except OSError:
        return {}
    for index in range(0, len(fields) - 1, 2):
        source = fields[index].decode("utf-8", "surrogateescape")
        library = fields[index + 1].decode("utf-8", "surrogateescape")
        library_dir = os.path.dirname(library)
        if not safety.is_within(ingest_dir, library_dir):
            continue
        targets.setdefault(os.path.dirname(source) or ".", set()).add(
            os.path.relpath(library_dir, ingest_dir))
    became = {}
    for source_dir, folders in targets.items():
        shared = (folders.pop() if len(folders) == 1
                  else os.path.commonpath(sorted(folders)))
        if shared and shared != ".":
            became[source_dir] = shared.replace(os.sep, "/")
    return became


def _carry_after_beets(state: Run, download_dir: str, ingest_dir: str,
                       counter_dir: str, jobs: int) -> None:
    """``carryAfterBeets``: beets moves an album's tracks and its cover, and
    nothing else, so the rip log, the scans and the rest stay behind in the
    folder the run wrote. They follow the album here.

    Where the album is now is read from the INGESTSOURCE tags, the same way
    the run finds a renamed album. A folder that still holds a flac was not
    moved whole, so it is left as it is, and so is a file whose name the
    album's new folder already holds.
    """
    before = {
        relative: ingested_dir_path(relative, ingest_dir, state.folder_map)
        for relative in _download_folders(download_dir)[1:]
        if not _under_any(relative, state.refused)}

    state.ingested_sources = os.path.join(counter_dir, "afterBeetsSources")
    state.ingested_pairs = os.path.join(counter_dir, "afterBeetsPairs")
    for name in (state.ingested_sources, state.ingested_pairs):
        with open(name, "wb"):
            pass
    library_flacs = _find_files(
        ingest_dir, lambda name: enums.lower_extension_of(name) == "flac")
    state.counters.start_phase("reading where beets moved the albums",
                               "flacs", len(library_flacs))
    workerpool.map(library_flacs, jobs, state.read_ingest_source)
    state.counters.end_phase()
    safety.exit_if_aborted()
    became = where_beets_put(state.ingested_pairs, ingest_dir)

    carried = held = 0
    for relative, old in before.items():
        new_relative = resolve_through_ancestors(relative, became, set())
        new = safety.assert_within(
            ingest_dir, os.path.join(ingest_dir, new_relative),
            "ingest folder")
        if (os.path.normpath(new) == os.path.normpath(old)
                or not os.path.isdir(old)):
            continue
        names = sorted(os.listdir(old))
        if any(enums.lower_extension_of(name) == "flac" for name in names):
            continue
        for name in names:
            path = os.path.join(old, name)
            if os.path.islink(path) or not os.path.isfile(path):
                continue
            target = os.path.join(new, name)
            if os.path.lexists(target):
                log('  "%s" stays where it is: "%s" already holds a file of '
                    "that name" % (_relative_to(path, ingest_dir),
                                   _relative_to(new, ingest_dir)))
                held += 1
                continue
            os.makedirs(new, exist_ok=True)
            os.rename(path, target)
            carried += 1
    pruned = downloadcleanup.prune_empty_folders(ingest_dir)
    log("  %d file(s) moved after their album, %d left where they were, "
        "%d empty folder(s) removed" % (carried, held, pruned))


def _encode_lossless(state: Run, lossless_tracks: list, jobs: int) -> None:
    """The download's lossless tracks encoded to FLAC in the library."""
    if lossless_tracks:
        log("Encoding %d lossless track(s) to FLAC%s"
            % (state.lossless_total,
               _in_parallel(jobs, state.lossless_total)))
        # Only stamped where there is encoding to time, so the closing report can
        # tell a run that encoded nothing from one that was stopped while
        # encoding.
        state.encode_start = time.time()
        state.counters.start_phase("encoding", "tracks",
                                   state.lossless_total, True)
        workerpool.map(lossless_tracks, jobs, state.encode)
        state.counters.end_phase()
        safety.exit_if_aborted()
        state.encode_end = time.time()
    else:
        log("No lossless source to encode - everything here is already lossy")


def _convert_covers(state: Run, download_dir: str) -> None:
    """The download's cover images converted into the library, the large ones
    to AVIF."""
    # Cover-image conversion is CPU-heavier per file, so it runs roughly
    # cores/4 at once instead of one per core. Its own number, so the encoder
    # jobs (and the -j the user passed) stay intact.
    image_jobs = runlog.jobs_per_core(IMAGE_THREADS_PER_CONVERSION)
    cover_images = [
        relative for relative in _find_relative(
            download_dir,
            lambda name: enums.lower_extension_of(name)
            in enums.COVER_IMAGE_EXTENSIONS)
        if not _under_any(relative, state.refused)]
    if cover_images:
        log("Converting %d cover image(s), the large ones to AVIF%s"
            % (len(cover_images),
               _in_parallel(image_jobs, len(cover_images))))
        state.counters.start_phase("converting", "images",
                                   len(cover_images))
        workerpool.map(cover_images, image_jobs, state.convert_image)
        state.counters.end_phase()
        safety.exit_if_aborted()


def _settle_videos_and_cues(state: Run, ingest_dir: str) -> None:
    """The library's stray videos remuxed to MKV, its cue sheets' chapters
    embedded in their flacs, and the cue sheets left over dropped."""
    stray_videos = _find_files(
        ingest_dir,
        lambda name: any(name.endswith(suffix)
                         for suffix in STRAY_VIDEO_SUFFIXES))
    if stray_videos:
        log("Remuxing %d stray video file(s) to MKV" % len(stray_videos))
        state.counters.start_phase("remuxing", "videos",
                                   len(stray_videos))
        state.mux_video(stray_videos)
        state.counters.end_phase()

    # The chapters, while cue and flac still share a base name - before beets and
    # the name cleaning rename them.
    cue_sheets = _find_files(
        ingest_dir, lambda name: enums.lower_extension_of(name) == "cue")
    if cue_sheets:
        log("Embedding the chapters of %d cue sheet(s) into the flacs they "
            "describe" % len(cue_sheets))
        state.counters.start_phase("embedding chapters from", "cues",
                                   len(cue_sheets))
        state.embed_cue_chapters(cue_sheets)
        state.counters.end_phase()

    # Only NOW are the leftover cue sheets dropped: the copy brings every cue
    # across before a single flac has been encoded, so pruning them where the
    # copy happens threw away every cue in the release - each one an orphan at
    # that moment. After the encoding and the embedding, the cues that are still
    # companionless really are.
    delete_unneeded_cue(ingest_dir, state.counters)


def _copy_the_rest(state, download_dir: str, ingest_dir: str,
                   counters) -> None:
    """Everything that is not a lossless source, an image or a rip-checker
    leftover, copied into the library.

    Two paths on purpose. With nothing to redirect - a first ingest, or a library
    whose names still match the download's - it is a single recursive rsync.
    Once the map holds something, the tree is copied folder by folder
    instead, each into the folder the library keeps it in: -d rather than -r so
    each rsync moves that one folder's files and leaves its subfolders to their
    own turn, since a subfolder can resolve somewhere its parent does not.
    """
    log("Copying non-lossless files into the ingest tree")
    # The tracks the copy carries across as-is, said one per track on the figure
    # that put them here - they are not lossless - the way the encoder says the
    # ones it takes. A re-run over a finished library re-says them, the way it
    # re-says the tracks it leaves up to date.
    copied_tracks = [
        relative for relative in _find_relative(download_dir,
                                                _is_copied_audio)
        if not _under_any(relative, state.refused)]
    for relative in copied_tracks:
        runlog.detail("Copied as it is, not lossless: " + relative)
    # The lossless sources are excluded from the same enum the encoder's queue
    # was built from, so a format cannot end up queued for encoding AND copied
    # across as-is.
    excludes = ["--exclude=*." + extension
                for extension in LOSSLESS_SOURCE_EXTENSIONS]
    excludes += ["--exclude=accurip.txt", "--exclude=auCDtect.txt*",
                 "--exclude=*.accurip", "--exclude=foo_dr*",
                 "--exclude=*.unwanted*", "--exclude=*.jpeg",
                 "--exclude=*.jpg", "--exclude=*.png", "--exclude=*.svg",
                 "--exclude=*.tiff", "--exclude=*.tif", "--exclude=*.bmp",
                 "--exclude=*.webp*"]
    # A refused folder is not ingested this run, and neither is what is under
    # it. A refused ROOT is the whole tree: rsync will not exclude the transfer
    # root itself, so that one is excluded as everything.
    if os.curdir in state.refused:
        excludes += ["--exclude=*"]
    else:
        excludes += ["--exclude=/" + folder for folder in sorted(state.refused)]

    # The disc images are not copied: their rips are what the library gets.
    discs = getattr(state, "discs", None) or musicdiscs.Found()
    if not state.folder_map:
        _run(["rsync", "-rm", "--quiet", "--size-only"] + excludes
             + musicdiscs.copy_excludes(discs)
             + [download_dir + "/", ingest_dir])
        return

    # The flag that names what was actually transferred, which is what the twin
    # check below has to look at: rsync's own comparison is by name and size, so
    # it transfers again exactly those files the last run's name cleaning
    # renamed. Settled once here rather than per folder - which spelling this
    # rsync takes cannot change mid-pass.
    naming = _transfer_format()
    for relative in _download_folders(download_dir):
        if _under_any(relative, state.refused):
            continue
        copy_to = ingested_dir_path(relative, ingest_dir, state.folder_map)
        os.makedirs(copy_to, exist_ok=True)
        transferred = _probe(
            ["rsync", "-d", "--size-only", naming] + excludes
            + musicdiscs.copy_excludes(discs, relative)
            + [os.path.join(download_dir, relative) + "/", copy_to + "/"])
        for name in transferred.splitlines():
            # Directories come through as "name/", and are not files to compare.
            if not name or name.endswith("/"):
                continue
            copied = os.path.join(copy_to, name)
            if not os.path.isfile(copied):
                continue
            if has_twin_in(copied, copy_to):
                safety.remove_quietly(copied)
                counters.bump("copiesAlreadyThere")


def _transfer_format() -> str:
    """The flag that makes rsync print one line per transferred item, in the
    spelling the rsync on PATH understands.

    ``--out-format`` is rsync 3.0 and later, which is every Linux
    distribution's. macOS is the reason there is a second rung: it ships rsync
    2.6.9, where the same flag is spelled ``--log-format``, and openrsync on
    14 and later carries that spelling too. An rsync that took neither would
    exit without copying, so the fallback is to the OLD name rather than to no
    flag at all - the caller reads the output, and a copy with nothing to read
    would silently stop de-duplicating.

    Asked by reading ``rsync --help``, which both spellings appear in, rather
    than by parsing a version number: a distribution patch and a rewrite
    (openrsync) both make the number a poor proxy for what the flags are.

    Asked once per copying PASS and held in a local by the caller, rather than
    cached in the module: one extra process for a run that copies hundreds of
    folders is nothing, and module state that outlives a run is the thing a
    test then has to remember to clear.
    """
    return ("--out-format=%n" if "--out-format" in _rsync_help()
            else "--log-format=%n")


def _rsync_help() -> str:
    """``rsync --help``, or "" when it cannot be run at all - which reads as
    the modern spelling, because that is what the preflight asked for and what
    every host this has ever run on has."""
    try:
        done = subprocess.run(["rsync", "--help"], stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT)
    except OSError:
        return "--out-format"
    return done.stdout.decode("utf-8", "replace")


def _in_parallel(jobs: int, items: int) -> str:
    """The heading's " (up to N in parallel)", with N no larger than the number
    of items - and nothing at all when that leaves one at a time, which is not
    parallel."""
    width = min(jobs, items)
    return " (up to %d in parallel)" % width if width > 1 else ""


def _record_count(path: str) -> int:
    """How many NUL-terminated records a file holds."""
    try:
        with open(path, "rb") as handle:
            return handle.read().count(b"\0")
    except OSError:
        return 0


def _run_in(directory: str, argv: list) -> int:
    try:
        return subprocess.run(argv, cwd=directory).returncode
    except OSError:
        return 127


def _run_in_teed(directory: str, argv: list) -> tuple[int, str]:
    """Runs <argv> in <directory> with its output on the console as it comes,
    and gives back its exit status and the last of what it wrote to stderr -
    where beets says why it stopped."""
    tail: collections.deque = collections.deque(maxlen=TEED_LINES)
    try:
        child = subprocess.Popen(argv, cwd=directory, stderr=subprocess.PIPE,
                                 text=True, errors="replace")
    except OSError:
        return 127, ""
    assert child.stderr is not None
    for line in child.stderr:
        sys.stderr.write(line)
        sys.stderr.flush()
        tail.append(line)
    return child.wait(), "".join(tail)


def _warn_unloadable_plugins(beets_config: str) -> None:
    """A warning for each plugin of <beets_config> beets cannot load: beets
    runs on without it, so what it would have added is missing from every
    album, and nothing else would say so."""
    for plugin, module in beetsextras.unloadable_plugins(
            ["beet", "-c", beets_config], os.getcwd()):
        if module:
            runlog.warn("beets cannot load its %s plugin, the Python module "
                        "%s is missing - install it for the Python beets "
                        "runs on: %s"
                        % (plugin, module, tooldeps.module_hint(module)))
        else:
            runlog.warn("beets cannot load its %s plugin - `beet -c %s "
                        "version` says why" % (plugin, beets_config))


def _report_import_failure(state: Run, status: int, output: str) -> None:
    """The import stopped before it was done: what was not reached keeps the
    tags it came with, and the run says so and fails."""
    reason = beetsextras.import_failure(output) or "exit status %d" % status
    state.beets_failed = reason
    runlog.error("beets stopped the import: %s" % reason, kind="tool-failed")
    runlog.error_continued(
        "  The music it had not reached keeps the tags it came with. Run "
        "ingest-music again once that is fixed - a MusicBrainz that is down "
        "or busy is usually back within the hour.")


def _run_child(command: str, argv: list, script_dir: str) -> int:
    """A sibling command, its output left exactly where it goes: the run's console
    is one narrative and the child's lines belong in it."""
    try:
        return commands.run_command(command, argv,
                                    script_dir=script_dir).returncode
    except OSError:
        return 127


def cli(argv: list | None = None) -> int:
    settings.load()
    runlog.start_run(argv)
    if tooldeps.require_declared_packages(
            commands.program_name(__spec__.name)):
        return 1
    if argv is None:
        argv = sys.argv[1:]
    return main(argv, commands.program_name(__spec__.name),
                commands.script_dir())


if __name__ == "__main__":
    sys.exit(cli())
