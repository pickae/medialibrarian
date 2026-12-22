"""ingest-music's discs: an audio CD's raw image (a ``.bin`` or ``.img`` and
its cue sheet), an SACD's ``.iso``, and a DVD-Audio's or a Blu-ray's - an
``.iso``, or a folder holding its ``AUDIO_TS`` or ``BDMV`` - ripped into audio
the rest of the run ingests like any other download.

- **A CD image** becomes one FLAC of its audio tracks, beside its cue sheet
  and named after it, the way a ripper writes an image rip: the run then
  encodes it, and the library gets a cue sheet of its own for it, which
  gives the flac its chapters. A data track - the CD-ROM part of a mixed-mode
  or enhanced CD - is left out (:mod:`medialib.lib.cdimages`).
- **An SACD image** gives its stereo area's tracks as DSF files
  (``sacd_extract``), into the image's folder when nothing else is in it,
  or else into a folder named after the image beside it; the run then
  encodes them to FLAC.
- **A Blu-ray** is read and its longest title ripped with makemkvcon, as the
  video ingests do; its best lossless audio stream - stereo before more
  channels, then the highest rate - becomes one FLAC named after the disc,
  beside it, with a cue sheet of the title's chapters, which are its tracks.
  A Blu-ray that carries only lossy audio is left as it is.
- **A DVD-Audio disc**'s title sets are probed with ffprobe, and the best is
  ripped into one FLAC a track, where an SACD's tracks would go: an MLP
  one decoded by ffmpeg and cut at the track marks its IFO gives
  (:mod:`medialib.lib.dvdaudio`) - or kept whole, named after the disc,
  where those cannot be read or do not fit its audio; a PCM one, whose
  packing ffmpeg does not decode, by ``dvda2track``. An image's ``AUDIO_TS`` is read out
  of its ISO 9660 file system (:mod:`medialib.lib.isofiles`).

The image is never changed, and is not copied into the library; nor is a disc
folder's structure. A rip that is already there - beside the image, or in the
library, by the provenance every ingested flac records - is not made again.
Any other ``.iso`` (a DVD-Video's, a data disc's) is left as it is and copied
like any file, and said so.

What is shared with the video ingests - which image an SACD's is, reading and
ripping a Blu-ray with makemkvcon, a scratch for a rip, the length check - is
in :mod:`medialib.lib.discimages` and :mod:`medialib.cli.ingest_discs`.
"""

from __future__ import annotations

import array
import json
import os
import re
import shutil
from collections.abc import Callable
from dataclasses import dataclass, field

from medialib.cli import ingest_discs
from medialib.lib import (
    cdimages,
    discimages,
    dvdaudio,
    enums,
    isofiles,
    safety,
    toolcapture,
)
from medialib.lib.runlog import log

__all__ = ["SACD_TOOL", "DVDA_TOOL", "CdDisc", "SacdDisc", "DiscRip", "Found",
           "find", "tools_needed", "disc_folders", "rip", "copy_excludes",
           "write_library_cues", "best_stream"]

# sacd_extract, by the names its builds install it under.
SACD_TOOL = "sacd_extract|sacd_extract.exe"

# What a CD's audio is, as ffmpeg is told to read the raw samples.
_CD_PCM = ["-f", "s16le", "-ar", "44100", "-ac", "2"]

# How much of the image is moved through at a time.
_CHUNK_BYTES = cdimages.SECTOR_BYTES * 1024

# The files an SACD's rip gives.
_DSD_EXTENSIONS = ("dsf", "dff")

# Python Audio Tools' DVD-Audio ripper, for the PCM discs ffmpeg cannot read.
DVDA_TOOL = "dvda2track"

# A disc folder's own folders, held out of the rest of the run, and the one
# that makes a folder a DVD-Audio's or a Blu-ray's.
_STRUCTURE = ("audio_ts", "video_ts", "bdmv", "certificate", "aacs")

# A DVD-Audio title set's audio objects: "ATS_01_1.AOB".
_AOB = re.compile(r"^ATS_(\d\d)_(\d)\.AOB$", re.IGNORECASE)

# How far a title set's track table may add up from its decoded audio, and
# a cut track from its own length, and still be the disc's: a second or two,
# or half a percent of a long set.
_SPLIT_SLACK_SECONDS = 2.0
_SPLIT_SLACK_SHARE = 0.005

# The audio codecs that keep every bit, as ffprobe names them.
_LOSSLESS = ("flac", "truehd", "mlp", "alac")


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
class DiscRip:
    """A Blu-ray or DVD-Audio disc to rip (``kind`` ``bluray`` or
    ``dvd-audio``): its image or folder, the flac a rip into one file is
    written to, and the folder a rip into one file a track goes to - all
    relative to the download."""

    kind: str
    path: str
    folder: bool
    rip: str
    tracks: str


@dataclass
class Found:
    """The discs of a download, the disc folders' own folders the rest of the
    run is to keep out of, and each image left as it is, with why."""

    cds: list[CdDisc] = field(default_factory=list)
    sacds: list[SacdDisc] = field(default_factory=list)
    others: list[DiscRip] = field(default_factory=list)
    held: frozenset = frozenset()
    left: list[tuple[str, str]] = field(default_factory=list)

    def __bool__(self) -> bool:
        return bool(self.cds or self.sacds or self.others)


# --- finding the discs ---------------------------------------------------------

def _walk(root: str):
    """Every folder below ``root`` and its files, but inside a disc folder's
    own structure."""
    for parent, dirs, names in os.walk(root):
        dirs[:] = sorted(name for name in dirs
                         if name.casefold() not in _STRUCTURE)
        yield parent, sorted(names)


def _structure(folder: str) -> dict[str, str]:
    """A folder's disc structure folders, by their folded name."""
    try:
        names = os.listdir(folder)
    except OSError:
        return {}
    return {name.casefold(): name for name in names
            if name.casefold() in _STRUCTURE
            and os.path.isdir(os.path.join(folder, name))}


def _aobs(names) -> dict[int, list[str]]:
    """A DVD-Audio's audio objects among ``names``: each title set's, in
    order."""
    sets: dict[int, list[tuple[int, str]]] = {}
    for name in names:
        match = _AOB.match(os.path.basename(name))
        if match:
            sets.setdefault(int(match.group(1)), []).append(
                (int(match.group(2)), name))
    return {number: [name for _part, name in sorted(parts)]
            for number, parts in sorted(sets.items())}


def _under(relative: str, refused: frozenset) -> bool:
    relative = relative.replace(os.sep, "/")
    return any(folder == "." or relative == folder
               or relative.startswith(folder + "/") for folder in refused)


def _relative(path: str, root: str) -> str:
    """As the run's own walks name a download file - the name its flac's
    provenance records."""
    return os.path.relpath(path, root)


def _holds_only(folder: str, image: str, rips: tuple[str, ...]) -> bool:
    """Whether ``image`` is the only disc image and the only audio of its
    folder - its own rip's files, of the extensions ``rips``, set aside, so a
    rerun finds them where the first run put them - and its tracks can go
    into the folder itself."""
    for name in os.listdir(folder):
        if name == image or not os.path.isfile(os.path.join(folder, name)):
            continue
        extension = enums.lower_extension_of(name)
        if extension in rips:
            continue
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
    held: set[str] = set()
    for parent, names in _walk(root):
        relative_folder = _relative(parent, root)
        if not _under(relative_folder, refused):
            _found_folder(found, held, root, parent, relative_folder)
        for name in names:
            path = os.path.join(parent, name)
            relative = _relative(path, root)
            if _under(relative, refused):
                continue
            extension = enums.lower_extension_of(name)
            if extension == "cue":
                _found_cue(found, root, path, relative)
            elif discimages.is_disc_image(name):
                _found_image(found, parent, name, relative)
    found.held = frozenset(held)
    return found


def _tracks_folder(parent: str, name: str, relative: str,
                   rips: tuple[str, ...]) -> str:
    """Where an image's rip into one file a track goes: its own folder when
    it holds nothing else, else a folder named after the image beside it."""
    folder = os.path.dirname(relative) or "."
    if _holds_only(parent, name, rips):
        return folder
    return os.path.normpath(os.path.join(folder, os.path.splitext(name)[0]))


def _found_image(found: Found, parent: str, name: str, relative: str) -> None:
    path = os.path.join(parent, name)
    if discimages.is_sacd_image(path):
        found.sacds.append(SacdDisc(relative, _tracks_folder(
            parent, name, relative, _DSD_EXTENSIONS)))
        return
    files = isofiles.entries(path)
    paths = [entry.path for entry in files or []]
    rip = os.path.splitext(relative)[0] + ".flac"
    tracks = _tracks_folder(parent, name, relative, ("flac",))
    if any(item.upper().startswith("AUDIO_TS/") for item in _aob_paths(paths)):
        found.others.append(DiscRip("dvd-audio", relative, False, rip, tracks))
    elif any(item.upper().startswith("VIDEO_TS/") for item in paths) \
            and not any(item.upper().startswith("BDMV/") for item in paths):
        found.left.append((relative, "a DVD-Video's image - its films are "
                           "ingest-movies' - copied as it is"))
    else:
        # A Blu-ray's image is UDF alone, which makemkvcon reads; what it
        # holds is told once it is read.
        found.others.append(DiscRip("bluray", relative, False, rip, tracks))


def _aob_paths(paths: list[str]) -> list[str]:
    return [name for parts in _aobs(paths).values() for name in parts]


def _found_folder(found: Found, held: set, root: str, parent: str,
                  relative: str) -> None:
    """A folder holding a DVD-Audio's or a Blu-ray's structure."""
    structure = _structure(parent)
    kind = ""
    if "audio_ts" in structure and _aobs(
            os.listdir(os.path.join(parent, structure["audio_ts"]))):
        kind = "dvd-audio"
    elif "bdmv" in structure:
        kind = "bluray"
    if not kind:
        return
    name = os.path.basename(os.path.abspath(parent)) or "disc"
    found.others.append(DiscRip(kind, relative, True,
                                os.path.normpath(os.path.join(
                                    relative, name + ".flac")), relative))
    held.update(os.path.normpath(os.path.join(relative, folder))
                for folder in structure.values())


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


def tools_needed(found: Found) -> list[str]:
    """The tools the discs need, asked before the run: sacd_extract for an
    SACD, makemkvcon for a Blu-ray. dvda2track is asked for only when a PCM
    DVD-Audio disc is met, which only probing it tells."""
    tools = []
    if found.sacds:
        tools.append(SACD_TOOL)
    if any(disc.kind == "bluray" for disc in found.others):
        tools.append(ingest_discs.TOOL)
    return tools


def disc_folders(root: str) -> frozenset:
    """The folders (relative to ``root``) holding a disc to rip: what a run
    that may not write into the download cannot ingest."""
    found = find(root)
    return frozenset([os.path.dirname(item) or "."
                      for item in [disc.cue for disc in found.cds]
                      + [disc.image for disc in found.sacds]]
                     + [disc.path if disc.folder
                        else os.path.dirname(disc.path) or "."
                        for disc in found.others])


# --- ripping ---------------------------------------------------------------------

def _ingested_folders(state, extensions=_DSD_EXTENSIONS) -> set[str]:
    """The download folders the library already holds a track of these
    ``extensions`` from, by the provenance its flacs record."""
    try:
        with open(state.ingested_sources, "rb") as handle:
            records = handle.read().split(b"\0")
    except (OSError, AttributeError):
        return set()
    folders = set()
    for record in records:
        source = record.decode("utf-8", "surrogateescape")
        if enums.lower_extension_of(source) in extensions:
            folders.add(os.path.dirname(source) or ".")
    return folders


def rip(state, found: Found, already_ingested: Callable[[str], bool]) -> None:
    """Every disc of ``found`` whose rip is neither beside it nor in the
    library ripped into the download, for the run's encode to take."""
    total = len(found.cds) + len(found.sacds) + len(found.others)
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
        flac_folders = _ingested_folders(state, ("flac",)) \
            if found.others else set()
        for other in found.others:
            tracks = os.path.join(state.download_dir, other.tracks)
            if os.path.exists(os.path.join(state.download_dir, other.rip)) \
                    or already_ingested(other.rip) \
                    or (other.kind == "dvd-audio"
                        and (_flac_in(tracks) or other.tracks in flac_folders)):
                state.counters.bump("discsUpToDate")
                state.counters.progress("Skip (already ripped): "
                                        + other.path)
                continue
            outcome = (_rip_bluray(state, other) if other.kind == "bluray"
                       else _rip_dvda(state, other))
            state.counters.bump({"ripped": "discsRipped",
                                 "left": "discsLeftOut"}.get(outcome,
                                                             "discsFailed"))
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


def _flac_in(folder: str) -> bool:
    try:
        return any(enums.lower_extension_of(name) == "flac"
                   for name in os.listdir(folder))
    except OSError:
        return False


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
        failure = safety.put_in_place(made, target)
        if failure:
            raise OSError(failure)
        stamp = os.stat(os.path.join(state.download_dir, dated_like))
        os.utime(target, (stamp.st_atime, stamp.st_mtime))
    except (OSError, shutil.Error):
        state.counters.note("WARNING: the rip could not be put in place at "
                            "%s, left for the next run: %s" % (target, label))
        return False
    return True


# --- a Blu-ray's and a DVD-Audio's audio -------------------------------------------

def _probe_json(argv: list[str]) -> dict:
    try:
        return json.loads(toolcapture.stdout_of(argv) or "{}")
    except ValueError:
        return {}


def _streams(path: str, extra: tuple[str, ...] = ()) -> list[dict]:
    """The audio streams of a file, as ffprobe describes them."""
    return _probe_json(["ffprobe", "-v", "quiet", *extra, "-print_format",
                        "json", "-show_streams", "-select_streams", "a",
                        path]).get("streams", [])


def _lossless(stream: dict) -> bool:
    codec = str(stream.get("codec_name", "")).lower()
    return codec in _LOSSLESS or codec.startswith("pcm_") \
        or (codec == "dts" and "MA" in str(stream.get("profile", "")))


def best_stream(streams: list[dict]) -> dict | None:
    """The stream a music library wants of a disc's: lossless, stereo before
    more channels (the mix most players play), then the highest rate and the
    most bits; None where no stream is lossless."""
    lossless = [stream for stream in streams if _lossless(stream)]
    if not lossless:
        return None

    def rank(stream: dict):
        bits = int(stream.get("bits_per_raw_sample") or 0)
        return (int(stream.get("channels") or 0) == 2,
                int(stream.get("sample_rate") or 0), bits,
                -int(stream.get("index") or 0))
    return max(lossless, key=rank)


def _duration(path: str) -> float:
    text = toolcapture.stdout_of(["ffprobe", "-v", "quiet", "-show_entries",
                                  "format=duration", "-of",
                                  "default=nk=1:nw=1", path]).strip()
    try:
        return float(text)
    except ValueError:
        return 0.0


def _to_flac(state, source: str, stream: int, made: str, label: str,
             fmt: tuple[str, ...] = ()) -> bool:
    """One stream of ``source`` decoded into a flac, as it is."""
    done = toolcapture.run(
        ["ffmpeg", "-nostdin", "-hide_banner",
         *toolcapture.ffmpeg_loglevel(), "-y", *fmt, "-i", source,
         "-map", "0:%d" % stream, "-vn", "-sn", "-map_chapters", "-1",
         "-c:a", "flac", made],
        label=label, tool="ffmpeg",
        warning="the disc's audio could not be decoded, left for the next "
                "run: " + label)
    return not done.failure and _duration(made) > 0


def _chapters(path: str) -> list[tuple[float, str]]:
    """A file's chapters: where each starts, in seconds, and its title."""
    found = []
    for chapter in _probe_json(["ffprobe", "-v", "quiet", "-print_format",
                                "json", "-show_chapters", path]).get(
                                    "chapters", []):
        try:
            start = float(chapter.get("start_time", 0))
        except (TypeError, ValueError):
            continue
        found.append((start, str((chapter.get("tags") or {}).get("title",
                                                                    ""))))
    return found


def _write_cue(target: str, chapters: list[tuple[float, str]]) -> None:
    """The cue sheet of a rip's chapters beside it, where it names a track
    more than one and no cue sheet of that name is there: the run reads it
    for the flac's chapters, as an image rip's."""
    cue = os.path.splitext(target)[0] + ".cue"
    if len(chapters) < 2 or os.path.lexists(cue):
        return
    titles = [title for _start, title in chapters]
    if all(discimages.is_generic_name(title, discimages.Disc())
           or re.fullmatch(r"(?i)chapter\s*\d+", title.strip())
           for title in titles):
        titles = []
    try:
        with open(cue, "w", encoding="utf-8") as handle:
            handle.write(cdimages.cue_of_starts(
                os.path.basename(target), [start for start, _t in chapters],
                titles))
    except OSError as error:
        log("WARNING: the cue sheet could not be written beside %s (%s)"
            % (target, error))


def _rip_bluray(state, disc: DiscRip) -> str:
    """A Blu-ray's album ripped into one flac with its chapters beside it:
    ``ripped``, ``failed`` or ``left``."""
    path = os.path.join(state.download_dir, disc.path)
    source = ingest_discs.Source(path, folder=disc.folder)
    state.counters.progress("Reading the Blu-ray: " + disc.path)
    read = ingest_discs.read_disc(source)
    if read is None:
        return "failed"
    if read.kind not in ("bluray", "uhd"):
        state.counters.note("Left as it is, a DVD-Video's (its films are "
                            "ingest-movies'): " + disc.path)
        return "left"
    plan = discimages.plan([read])
    if plan.refused or plan.main is None:
        state.counters.note("Left as it is (%s): %s" % (
            plan.refused or "no title to rip", disc.path))
        return "left"
    title = next(item for item in read.titles
                 if item.index == plan.main.title)
    target = os.path.join(state.download_dir, disc.rip)
    state.counters.progress("Ripping the Blu-ray's audio: %s (title %d, %s) "
                            "-> %s" % (disc.path, title.index,
                                       _clock(title.seconds), disc.rip))
    with ingest_discs.rip_scratch(title.size * 2, os.path.dirname(target)) \
            as scratch:
        if not scratch:
            state.counters.note("WARNING: no scratch directory could be made, "
                                "left for the next run: " + disc.path)
            return "failed"
        mkv = ingest_discs.rip_title(source, title,
                                     os.path.join(scratch, "title"))
        if not mkv:
            return "failed"
        stream = best_stream(_streams(mkv))
        if stream is None:
            state.counters.note("Left as it is, no lossless audio on it: "
                                + disc.path)
            return "left"
        made = os.path.join(scratch, "audio.flac")
        if not _to_flac(state, mkv, int(stream.get("index", 0)), made,
                        disc.path):
            return "failed"
        if not ingest_discs.length_fits(made, title.seconds):
            state.counters.note("WARNING: the audio came out of another length "
                                "than the title's, left for the next run: "
                                + disc.path)
            return "failed"
        chapters = _chapters(mkv)
        if not _put(state, made, target, disc.path, disc.path):
            return "failed"
    _write_cue(target, chapters)
    return "ripped"


def _clock(seconds: float) -> str:
    whole = int(seconds)
    return "%d:%02d:%02d" % (whole // 3600, whole // 60 % 60, whole % 60)


def _audio_ts(state, disc: DiscRip, scratch: str) -> str:
    """The disc's AUDIO_TS folder: a disc folder's own, or an image's copied
    out into ``scratch``; "" when it cannot be had."""
    path = os.path.join(state.download_dir, disc.path)
    if disc.folder:
        structure = _structure(path)
        return os.path.join(path, structure["audio_ts"]) \
            if "audio_ts" in structure else ""
    target = os.path.join(scratch, "AUDIO_TS")
    os.makedirs(target, exist_ok=True)
    for entry in isofiles.entries(path) or []:
        folder, _slash, name = entry.path.rpartition("/")
        if folder.upper() != "AUDIO_TS":
            continue
        if not isofiles.copy_out(path, entry, os.path.join(target, name)):
            return ""
    return target


def _rip_dvda(state, disc: DiscRip) -> str:
    """A DVD-Audio disc's best title set ripped - an MLP one by ffmpeg into
    one flac, a PCM one by dvda2track into one flac a track: ``ripped``,
    ``failed`` or ``left``."""
    path = os.path.join(state.download_dir, disc.path)
    size = os.path.getsize(path) if not disc.folder else 0
    target = os.path.join(state.download_dir, disc.rip)
    with ingest_discs.rip_scratch(size * 2, os.path.dirname(target)) \
            as scratch:
        if not scratch:
            state.counters.note("WARNING: no scratch directory could be made, "
                                "left for the next run: " + disc.path)
            return "failed"
        audio_ts = _audio_ts(state, disc, scratch)
        sets = _aobs(os.listdir(audio_ts)) if audio_ts else {}
        if not sets:
            state.counters.note("WARNING: the disc's AUDIO_TS could not be "
                                "read, left for the next run: " + disc.path)
            return "failed"
        probed = []
        for number, parts in sets.items():
            for stream in _streams(os.path.join(audio_ts, parts[0]),
                                   ("-f", "mpeg")):
                probed.append((number, stream))
        best = best_stream([dict(stream, index=number)
                            for number, stream in probed])
        if best is None:
            state.counters.note("Left as it is, no audio ffprobe can read on "
                                "it: " + disc.path)
            return "left"
        number = int(best["index"])
        codec = str(best.get("codec_name", "")).lower()
        if codec in ("mlp", "truehd"):
            return _rip_dvda_mlp(state, disc, audio_ts, sets[number], scratch,
                                 target, number)
        return _rip_dvda_pcm(state, disc, audio_ts, scratch)


def _rip_dvda_mlp(state, disc: DiscRip, audio_ts: str, parts: list[str],
                  scratch: str, target: str, number: int) -> str:
    state.counters.progress("Ripping the DVD-Audio's title set %d (MLP, "
                            "ffmpeg): %s -> %s" % (number, disc.path,
                                                   disc.rip))
    joined = os.path.join(scratch, "titleset.aob")
    try:
        with open(joined, "wb") as out:
            for part in parts:
                with open(os.path.join(audio_ts, part), "rb") as handle:
                    shutil.copyfileobj(handle, out, 1 << 20)
    except OSError:
        state.counters.note("WARNING: the title set could not be read whole, "
                            "left for the next run: " + disc.path)
        return "failed"
    streams = _streams(joined, ("-f", "mpeg"))
    mlp = next((stream for stream in streams if str(
        stream.get("codec_name", "")).lower() in ("mlp", "truehd")), None)
    if mlp is None:
        return "failed"
    made = os.path.join(scratch, "audio.flac")
    if not _to_flac(state, joined, int(mlp.get("index", 0)), made, disc.path,
                    ("-f", "mpeg")):
        return "failed"
    times = _track_times(audio_ts, number, _duration(made))
    if times is None:
        state.counters.note("The title set's track table could not be read, "
                            "or does not fit its audio: ripped into one file, "
                            "without track marks: " + disc.path)
        return "ripped" if _put(state, made, target, disc.path, disc.path) \
            else "failed"
    return _split(state, disc, made, times, scratch)


def _track_times(audio_ts: str, number: int,
                 decoded: float) -> list[tuple[float, float]] | None:
    """Where each track of title set ``number`` starts and how long it runs,
    off its IFO - where there are two or more, and they add up to the
    ``decoded`` audio's length; else None."""
    wanted = "ats_%02d_0.ifo" % number
    names = [name for name in os.listdir(audio_ts)
             if name.casefold() == wanted]
    if not names:
        return None
    try:
        with open(os.path.join(audio_ts, names[0]), "rb") as handle:
            titles = dvdaudio.read_ats(handle.read())
    except OSError:
        return None
    if not titles:
        return None
    times = dvdaudio.track_times(titles)
    total = sum(title.seconds for title in titles)
    if len(times) < 2 or abs(total - decoded) > max(
            _SPLIT_SLACK_SECONDS, decoded * _SPLIT_SLACK_SHARE):
        return None
    return times


def _split(state, disc: DiscRip, made: str,
           times: list[tuple[float, float]], scratch: str) -> str:
    """The decoded title set cut at its track marks, a flac a track, into
    where a rip a track a file goes."""
    out = os.path.join(scratch, "tracks")
    os.makedirs(out, exist_ok=True)
    pieces = []
    for number, (start, length) in enumerate(times, 1):
        piece = os.path.join(out, "Track %02d.flac" % number)
        last = number == len(times)
        # After the input, so the cut falls on the sample, not a frame.
        end = [] if last else ["-to", "%.6f" % times[number][0]]
        done = toolcapture.run(
            ["ffmpeg", "-nostdin", "-hide_banner",
             *toolcapture.ffmpeg_loglevel(), "-y", "-i", made,
             "-ss", "%.6f" % start, *end, "-c:a", "flac", piece],
            label=disc.path, tool="ffmpeg",
            warning="track %d could not be cut, the disc is left for the "
                    "next run: %s" % (number, disc.path))
        if done.failure or (not last and abs(_duration(piece) - length)
                            > _SPLIT_SLACK_SECONDS):
            return "failed"
        pieces.append(piece)
    state.counters.progress("Cut into %d track(s) at the disc's marks -> %s"
                            % (len(pieces), disc.tracks))
    folder = os.path.join(state.download_dir, disc.tracks)
    os.makedirs(folder, exist_ok=True)
    placed = sum(1 for piece in pieces
                 if _put(state, piece, os.path.join(
                     folder, os.path.basename(piece)), disc.path, disc.path))
    return "ripped" if placed == len(pieces) else "failed"


def _rip_dvda_pcm(state, disc: DiscRip, audio_ts: str, scratch: str) -> str:
    tool = shutil.which(DVDA_TOOL)
    if not tool:
        state.counters.note(
            "WARNING: a PCM DVD-Audio disc, whose audio ffmpeg cannot "
            "decode, needs dvda2track (Python Audio Tools, "
            "https://audiotools.sourceforge.net), left for the next run: "
            + disc.path)
        return "failed"
    state.counters.progress("Ripping the DVD-Audio (PCM, dvda2track): %s -> %s"
                            % (disc.path, disc.tracks))
    out = os.path.join(scratch, "tracks")
    done = toolcapture.run(
        [tool, "-A", audio_ts, "-t", "flac", "-d", out, "--no-musicbrainz",
         "--no-freedb", "--no-replay-gain", "-D", "-V", "quiet"],
        label=disc.path, tool=DVDA_TOOL,
        warning="the DVD-Audio disc could not be ripped, left for the next "
                "run: " + disc.path)
    if done.failure:
        return "failed"
    tracks = sorted(os.path.join(parent, name)
                    for parent, names in _walk(out) for name in names
                    if enums.lower_extension_of(name) == "flac")
    if not tracks:
        state.counters.note("WARNING: dvda2track gave no track, left for the "
                            "next run: " + disc.path)
        return "failed"
    folder = os.path.join(state.download_dir, disc.tracks)
    os.makedirs(folder, exist_ok=True)
    placed = sum(1 for track in tracks
                 if _put(state, track, os.path.join(
                     folder, os.path.basename(track)), disc.path, disc.path))
    return "ripped" if placed == len(tracks) else "failed"


# --- the library -------------------------------------------------------------------

def _literal(name: str) -> str:
    """A name as an rsync pattern that matches only it: a wildcard escaped,
    which rsync takes as an escape only where a wildcard is present."""
    return "".join("\\" + char if char in "*?[\\" else char for char in name)


def copy_excludes(found: Found, folder: str | None = None) -> list[str]:
    """The rsync excludes that keep the images out of the library copy: each
    by its path from the download's top, or, given ``folder``, only those in
    it, by name, for a copy of that one folder. A CD image's cue sheet is
    left out too: the library gets its own (:func:`write_library_cues`). A
    disc folder's structure is held out of the run as a whole
    (:attr:`Found.held`)."""
    paths = [disc.cue for disc in found.cds]
    paths += [image for disc in found.cds for image in disc.images]
    paths += [disc.image for disc in found.sacds]
    paths += [disc.path for disc in found.others if not disc.folder]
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
