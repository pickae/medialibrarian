"""ingest-music's discs: an audio CD's raw image (a ``.bin`` or ``.img`` and
its cue sheet) and an SACD's ``.iso``, ripped into audio the rest of the run
ingests like any other download.

- **A CD image** becomes one FLAC of its audio tracks, beside its cue sheet
  and named after it, the way a ripper writes an image rip: the run then
  encodes it, and the library gets a cue sheet of its own for it, which
  gives the flac its chapters. A data track - the CD-ROM part of a mixed-mode
  or enhanced CD - is left out (:mod:`medialib.lib.cdimages`).
- **An SACD image** gives its stereo area's tracks as DSF files
  (``sacd_extract``), into the image's folder when nothing else is in it,
  or else into a folder named after the image beside it; the run then
  encodes them to FLAC.

The image is never changed, and is not copied into the library. A rip that
is already there - beside the image, or in the library, by the provenance
every ingested flac records - is not made again. Any other ``.iso`` (a
DVD-Audio's, a data disc's) is left as it is and copied like any file, and
said so.

What is shared with the video ingests - which image an SACD's is, a scratch
for a rip, the length check - is in :mod:`medialib.lib.discimages` and
:mod:`medialib.cli.ingest_discs`.
"""

from __future__ import annotations

import array
import os
import shutil
from collections.abc import Callable
from dataclasses import dataclass, field

from medialib.cli import ingest_discs
from medialib.lib import cdimages, discimages, enums, toolcapture
from medialib.lib.runlog import log

__all__ = ["SACD_TOOL", "CdDisc", "SacdDisc", "Found", "find", "has_sacd",
           "disc_folders", "rip", "copy_excludes", "write_library_cues"]

# sacd_extract, by the names its builds install it under.
SACD_TOOL = "sacd_extract|sacd_extract.exe"

# What a CD's audio is, as ffmpeg is told to read the raw samples.
_CD_PCM = ["-f", "s16le", "-ar", "44100", "-ac", "2"]

# How much of the image is moved through at a time.
_CHUNK_BYTES = cdimages.SECTOR_BYTES * 1024

# The files an SACD's rip gives.
_DSD_EXTENSIONS = ("dsf", "dff")


@dataclass
class CdDisc:
    """A CD image to rip: its cue sheet and the image's files (relative to
    the download), the sheet and where its audio is, and the flac the rip
    is written to."""

    cue: str
    images: list[str]
    sheet: cdimages.CueSheet
    layout: cdimages.Layout
    rip: str


@dataclass
class SacdDisc:
    """An SACD image to rip, and the folder its tracks go to (both relative
    to the download)."""

    image: str
    folder: str


@dataclass
class Found:
    """The discs of a download, and each image left as it is, with why."""

    cds: list[CdDisc] = field(default_factory=list)
    sacds: list[SacdDisc] = field(default_factory=list)
    left: list[tuple[str, str]] = field(default_factory=list)

    def __bool__(self) -> bool:
        return bool(self.cds or self.sacds)


# --- finding the discs ---------------------------------------------------------

def _walk(root: str):
    for parent, dirs, names in os.walk(root):
        dirs.sort()
        yield parent, sorted(names)


def _under(relative: str, refused: frozenset) -> bool:
    relative = relative.replace(os.sep, "/")
    return any(folder == "." or relative == folder
               or relative.startswith(folder + "/") for folder in refused)


def _relative(path: str, root: str) -> str:
    """As the run's own walks name a download file - the name its flac's
    provenance records."""
    return os.path.relpath(path, root)


def _holds_only(folder: str, image: str) -> bool:
    """Whether ``image`` is the only disc image and the only audio of its
    folder, so its tracks can go into the folder itself."""
    for name in os.listdir(folder):
        if name == image or not os.path.isfile(os.path.join(folder, name)):
            continue
        extension = enums.lower_extension_of(name)
        if discimages.is_disc_image(name) or discimages.is_cd_image(name) \
                or extension in enums.AUDIO_EXTENSIONS \
                or extension in enums.LOSSLESS_AUDIO_EXTENSIONS \
                or extension in _DSD_EXTENSIONS:
            return False
    return True


def find(root: str, refused: frozenset = frozenset()) -> Found:
    """The CD and SACD images under ``root``, but in the folders ``refused``
    (relative to it)."""
    found = Found()
    for parent, names in _walk(root):
        for name in names:
            path = os.path.join(parent, name)
            relative = _relative(path, root)
            if _under(relative, refused):
                continue
            extension = enums.lower_extension_of(name)
            if extension == "cue":
                _found_cue(found, root, path, relative)
            elif discimages.is_disc_image(name):
                if not discimages.is_sacd_image(path):
                    found.left.append((relative, "not an SACD's image - only "
                                       "an audio CD's and an SACD's are "
                                       "ripped - and copied as it is"))
                    continue
                stem = os.path.splitext(name)[0]
                folder = os.path.dirname(relative) or "."
                if not _holds_only(parent, name):
                    folder = os.path.normpath(os.path.join(folder, stem))
                found.sacds.append(SacdDisc(relative, folder))
    return found


def _found_cue(found: Found, root: str, path: str, relative: str) -> None:
    sheet = cdimages.read_cue(path)
    folder = os.path.dirname(path)
    images = cdimages.image_files(sheet, folder)
    if images is None:
        # A sheet of a WAVE or FLAC image, which the run reads already, or
        # of an image that is not there.
        return
    sizes = [os.path.getsize(image) for image in images]
    layout = cdimages.layout(sheet, sizes)
    if layout.refused:
        found.left.append((relative, layout.refused + ", not ripped"))
        return
    stem = os.path.splitext(relative)[0]
    found.cds.append(CdDisc(relative, [_relative(image, root)
                                       for image in images],
                            sheet, layout, stem + ".flac"))


def has_sacd(root: str) -> bool:
    """Whether ``root`` holds an SACD's image - asked before the run, for
    the tool it needs."""
    return any(discimages.is_disc_image(name)
               and discimages.is_sacd_image(os.path.join(parent, name))
               for parent, names in _walk(root) for name in names)


def disc_folders(root: str) -> frozenset:
    """The folders (relative to ``root``) holding a disc to rip: what a run
    that may not write into the download cannot ingest."""
    found = find(root)
    return frozenset(os.path.dirname(item) or "."
                     for item in [disc.cue for disc in found.cds]
                     + [disc.image for disc in found.sacds])


# --- ripping ---------------------------------------------------------------------

def _ingested_folders(state) -> set[str]:
    """The download folders the library already holds an SACD's track from,
    by the provenance its flacs record."""
    try:
        with open(state.ingested_sources, "rb") as handle:
            records = handle.read().split(b"\0")
    except (OSError, AttributeError):
        return set()
    folders = set()
    for record in records:
        source = record.decode("utf-8", "surrogateescape")
        if enums.lower_extension_of(source) in _DSD_EXTENSIONS:
            folders.add(os.path.dirname(source) or ".")
    return folders


def rip(state, found: Found, already_ingested: Callable[[str], bool]) -> None:
    """Every disc of ``found`` whose rip is neither beside it nor in the
    library ripped into the download, for the run's encode to take."""
    total = len(found.cds) + len(found.sacds)
    for relative, why in found.left:
        state.counters.bump("discsLeftOut")
        log("  Disc image left as it is: %s (%s)" % (relative, why))
    if not total:
        return
    log("Ripping %d disc image(s)" % total)
    state.counters.start_phase("ripping", "discs", total)
    in_library = _ingested_folders(state) if found.sacds else set()
    try:
        for disc in found.cds:
            if os.path.exists(os.path.join(state.download_dir, disc.rip)) \
                    or already_ingested(disc.rip):
                state.counters.bump("discsUpToDate")
                state.counters.progress("Skip (already ripped): " + disc.cue)
            elif _rip_cd(state, disc):
                state.counters.bump("discsRipped")
            else:
                state.counters.bump("discsFailed")
        for sacd in found.sacds:
            target = os.path.join(state.download_dir, sacd.folder)
            if _dsd_in(target) or sacd.folder in in_library:
                state.counters.bump("discsUpToDate")
                state.counters.progress("Skip (already ripped): "
                                        + sacd.image)
            elif _rip_sacd(state, sacd):
                state.counters.bump("discsRipped")
            else:
                state.counters.bump("discsFailed")
    finally:
        state.counters.end_phase()


def _write_audio(state, disc: CdDisc, raw: str) -> bool:
    """The audio sectors of a CD image, joined into one little-endian file."""
    try:
        with open(raw, "wb") as out:
            for segment in disc.layout.segments:
                swap = cdimages.byte_order(disc.sheet, segment.file) == "big"
                left = segment.frames * cdimages.SECTOR_BYTES
                with open(os.path.join(state.download_dir,
                                       disc.images[segment.file]),
                          "rb") as image:
                    image.seek(segment.start * cdimages.SECTOR_BYTES)
                    while left > 0:
                        chunk = image.read(min(_CHUNK_BYTES, left))
                        if not chunk:
                            return False
                        left -= len(chunk)
                        if swap:
                            samples = array.array("h")
                            samples.frombytes(chunk[:len(chunk) // 2 * 2])
                            samples.byteswap()
                            chunk = samples.tobytes()
                        out.write(chunk)
    except OSError:
        return False
    return True


def _rip_cd(state, disc: CdDisc) -> bool:
    """A CD image's audio tracks ripped into one flac beside its cue sheet;
    whether it was."""
    layout = disc.layout
    dropped = (", %d data track(s) left out" % layout.data_tracks
               if layout.data_tracks else "")
    state.counters.progress("Ripping the CD image: %s (%d track(s)%s) -> %s"
                            % (disc.cue, len(layout.tracks), dropped,
                               disc.rip))
    target = os.path.join(state.download_dir, disc.rip)
    size = layout.frames * cdimages.SECTOR_BYTES
    with ingest_discs.rip_scratch(size * 2, os.path.dirname(target)) \
            as scratch:
        if not scratch:
            state.counters.note("WARNING: no scratch directory could be made, "
                                "left for the next run: " + disc.cue)
            return False
        raw = os.path.join(scratch, "audio.raw")
        made = os.path.join(scratch, "audio.flac")
        if not _write_audio(state, disc, raw):
            state.counters.note("WARNING: the image could not be read whole, "
                                "left for the next run: " + disc.cue)
            return False
        done = toolcapture.run(
            ["ffmpeg", "-nostdin", "-hide_banner",
             *toolcapture.ffmpeg_loglevel(), "-y", *_CD_PCM, "-i", raw,
             "-c:a", "flac", made],
            label=disc.cue, tool="ffmpeg",
            warning="the CD image could not be ripped, left for the next "
                    "run: " + disc.cue)
        if done.failure:
            return False
        if not ingest_discs.length_fits(made, layout.seconds):
            state.counters.note("WARNING: the rip came out of another length "
                                "than the cue sheet's, left for the next run: "
                                + disc.cue)
            return False
        return _put(state, made, target, disc.images[0], disc.cue)


def _dsd_in(folder: str) -> bool:
    try:
        return any(enums.lower_extension_of(name) in _DSD_EXTENSIONS
                   for name in os.listdir(folder))
    except OSError:
        return False


def _sacd_tool() -> str:
    for name in SACD_TOOL.split("|"):
        found = shutil.which(name)
        if found:
            return found
    return SACD_TOOL.split("|")[0]


def _rip_sacd(state, sacd: SacdDisc) -> bool:
    """An SACD image's stereo tracks ripped as DSF files into its folder;
    whether any were."""
    image = os.path.join(state.download_dir, sacd.image)
    target = os.path.join(state.download_dir, sacd.folder)
    state.counters.progress("Ripping the SACD image: %s (stereo, DSF) -> %s"
                            % (sacd.image, sacd.folder))
    with ingest_discs.rip_scratch(os.path.getsize(image), target) as scratch:
        if not scratch:
            state.counters.note("WARNING: no scratch directory could be made, "
                                "left for the next run: " + sacd.image)
            return False
        done = toolcapture.run(
            [_sacd_tool(), "-2", "-s", "-c", "-i", image, "-o", scratch],
            label=sacd.image, tool="sacd_extract",
            warning="the SACD image could not be ripped, left for the next "
                    "run: " + sacd.image)
        if done.failure:
            return False
        tracks = sorted(os.path.join(parent, name)
                        for parent, names in _walk(scratch) for name in names
                        if enums.lower_extension_of(name) in _DSD_EXTENSIONS)
        if not tracks:
            state.counters.note("WARNING: sacd_extract gave no stereo track, "
                                "left as it is: " + sacd.image)
            return False
        os.makedirs(target, exist_ok=True)
        placed = 0
        for track in tracks:
            if _put(state, track, os.path.join(target,
                                               os.path.basename(track)),
                    sacd.image, sacd.image):
                placed += 1
        return placed == len(tracks)


def _put(state, made: str, target: str, dated_like: str, label: str) -> bool:
    """A rip moved into place, dated like the image it came from, and never
    over a file that is there."""
    if os.path.lexists(target):
        state.skips.record(made, target)
        state.counters.note("WARNING: %s appeared during the rip, left for the "
                            "next run: %s" % (target, label))
        return False
    try:
        shutil.move(made, target)
        stamp = os.stat(os.path.join(state.download_dir, dated_like))
        os.utime(target, (stamp.st_atime, stamp.st_mtime))
    except (OSError, shutil.Error):
        state.counters.note("WARNING: the rip could not be put in place at "
                            "%s, left for the next run: %s" % (target, label))
        return False
    return True


# --- the library -------------------------------------------------------------------

def _literal(name: str) -> str:
    """A name as an rsync pattern that matches only it: a wildcard escaped,
    which rsync takes as an escape only where a wildcard is present."""
    return "".join("\\" + char if char in "*?[\\" else char for char in name)


def copy_excludes(found: Found, folder: str | None = None) -> list[str]:
    """The rsync excludes that keep the images out of the library copy: each
    by its path from the download's top, or, given ``folder``, only those in
    it, by name, for a copy of that one folder. A CD image's cue sheet is
    left out too: the library gets its own (:func:`write_library_cues`)."""
    paths = [disc.cue for disc in found.cds]
    paths += [image for disc in found.cds for image in disc.images]
    paths += [disc.image for disc in found.sacds]
    if folder is None:
        return ["--exclude=/" + _literal(path.replace(os.sep, "/"))
                for path in paths]
    return ["--exclude=/" + _literal(os.path.basename(path)) for path in paths
            if (os.path.dirname(path) or ".") == folder]


def write_library_cues(found: Found,
                       library_path: Callable[[str, str], str]) -> int:
    """The cue sheet of each CD rip the library now holds, written beside
    it where it has none - the sheet whose chapters the run then embeds.
    ``library_path`` answers where a download file goes in the library,
    with its extension replaced where one is given. Answers how many were
    written."""
    written = 0
    for disc in found.cds:
        flac = library_path(disc.rip, "flac")
        cue = library_path(disc.cue, "")
        if not os.path.isfile(flac) or os.path.lexists(cue):
            continue
        text = cdimages.audio_cue(disc.sheet, disc.layout,
                                  os.path.basename(flac))
        try:
            with open(cue, "w", encoding="utf-8") as handle:
                handle.write(text)
        except OSError as error:
            log("WARNING: the cue sheet could not be written beside %s (%s)"
                % (flac, error))
            continue
        written += 1
    return written
