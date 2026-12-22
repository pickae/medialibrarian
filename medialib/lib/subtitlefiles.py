"""The subtitle sidecar helpers.

Everything that gets a movie its ``.xx.srt`` files and keeps them in sync: a
``*Subs`` folder pre-existing one level down is lifted up, sidecars whose name
names a language are renamed to the ``<movie>.<xx>.srt`` convention, a fetched
sidecar is aligned to the film - to the timings of a picture subtitle the film
carries where it has one, to its audio where it has none - and a subtitle that
cannot be aligned is thrown out rather than kept out of step. ``sync_subtitle`` is the one function
the parallel commentary workers run, so its three outcomes - synced, died,
refused - are reported as a status rather than an exception: ffsubsync exits 0
both when it applied an alignment and when its quality check refused one, so
the verdict comes from the log file, never from stderr (which rich hard-wraps
wherever COLUMNS is unset).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from medialib import helpers
from medialib.lib import (
    aisubtitleads,
    cuetimes,
    diskturn,
    donelog,
    episodes,
    languages,
    phaselog,
    plexnames,
    runlog,
    safety,
    seriesfolders,
    settings,
    speakersubtitles,
    subtitleads,
    subtitletracks,
    tmdbidentify,
    toolcapture,
    treewalk,
    webqueue,
)
from medialib.lib.safety import SkipLog

__all__ = [
    "move_subs",
    "rename_subs",
    "ffsubsync_python",
    "can_measure_confidence",
    "sync_subtitle",
    "TimingReference",
    "film_imdb_id",
    "imdb_of_name",
    "Provider",
    "PROVIDERS",
    "providers_to_ask",
    "missing_login_warning",
    "download_srt",
    "subtitle_movies",
    "download_subs",
    "download_subs_for",
    "check_srt",
    "check_subs",
]

# How far an alignment's best offset must stand out from every offset more than
# two seconds away from it - in spreads of the agreement across the search
# window, see medialib/helpers/ffsubsync_confidence.py - to be believed. Over a
# library's worth of pairings another film's subtitle never measured above 0.7,
# and a film's own - out of step by two minutes, or at another frame rate - never
# below 1.25. A subtitle for a different CUT measures low as well, rightly: its
# scenes sit at two offsets, and no one shift puts both in step.
MIN_SYNC_CONFIDENCE = 1.0

# A subtitle drawn as pictures is one ffsubsync cannot read, and so replaces
# with the audio's voice detection. A film that carries one carries
# the exact on-screen times of its dialogue, so those times are lifted out and
# handed to ffsubsync as a text subtitle of their own. Voice detection hears
# singing over an orchestra as noise, so for a musical the picture subtitle is
# the only reference there is; for anything else it is still the better one.
# A text subtitle the film carries needs none of this: ffsubsync reads it
# itself before it ever listens to the audio.
# The fewest cues a picture subtitle needs to stand in for the dialogue. A
# forced track that is only the signs and the odd foreign line has a few
# dozen, and so few cues line up with almost any shift.
MIN_REFERENCE_CUES = subtitletracks.MIN_REFERENCE_CUES

# A Blu-ray subtitle takes a line off the screen with a packet of its own that
# carries no picture, about 30 bytes where one with a picture runs to thousands.
_PGS_CLEAR_BYTES = 50

_CONFIDENCE = re.compile(r"^alignment confidence: (-?[0-9.]+)$", re.M)
_OFFSET = re.compile(r"^offset seconds: (-?[0-9.]+)$", re.M)
# How far off the best fit was, in the line ffsubsync refuses it with.
_REFUSED_OFFSET = re.compile(r"\|offset\| ([0-9.]+)s")


def _move(source: str, destination: str) -> None:
    """A destination that is a directory receives the source under its own
    name, and the kernel's rename then decides what an existing name of that
    shape allows - a file is replaced, a folder replaces an empty folder of
    its own name, and a file onto a folder or a folder onto a non-empty one is
    left where it is rather than failing the run."""
    if os.path.isdir(destination):
        destination = os.path.join(destination, os.path.basename(source))
    if safety.would_hide(destination):
        return
    try:
        os.rename(source, destination)
    except OSError:
        return
    phaselog.worked()


def move_subs(directory: str) -> None:
    """Lift the content of every ``*Subs`` folder exactly one level down.

    The folder is two levels below the one handed in (a movie's own ``Subs``),
    the name match is case-sensitive, and an entry whose name is taken at the
    level above (by a non-empty folder, or by a file when the entry is one) is
    left where it is rather than failing the run. A symlink is a link, so
    neither a linked movie folder is descended into nor a linked ``*Subs``
    lifted, while a link INSIDE the lifted folder moves as a link.
    """
    for entry in os.listdir(directory):
        movie_dir = os.path.join(directory, entry)
        if os.path.islink(movie_dir) or not os.path.isdir(movie_dir):
            continue
        for subs_name in os.listdir(movie_dir):
            subs_dir = os.path.join(movie_dir, subs_name)
            if os.path.islink(subs_dir) \
                    or not os.path.isdir(subs_dir) \
                    or not subs_name.endswith("Subs"):
                continue
            for name in os.listdir(subs_dir):
                # the folder itself: _move's destination rule names the entry
                # in it
                _move(os.path.join(subs_dir, name), movie_dir)


def rename_subs(directory: str, skip_log: SkipLog | None = None) -> None:
    """Rename sidecars whose name names a language to ``<movie>.<xx>.srt``.

    For every movie folder and every language of the table, a sidecar matching
    ``*<SubWord>.srt`` case-insensitively is renamed to the movie's own name
    with the language's code2. A sidecar nested one level down still names the
    movie it belongs to. A target that already exists is skipped - and the
    skip is recorded - rather than overwriting the subtitle that got there
    first. A linked movie folder is not a movie, a linked sidecar is not a
    file, and a linked subfolder is not descended into.
    """
    for movie in os.listdir(directory):
        movie_dir = os.path.join(directory, movie)
        if os.path.islink(movie_dir) or not os.path.isdir(movie_dir):
            continue
        # One pass per language: the safety-skip report it produces reads a
        # movie's skips language by language, not file by file.
        for row in languages.recognised():
            suffix = row.sub_word.lower() + ".srt"
            target = "{}/{}.{}".format(movie, movie, row.code2) + ".srt"
            for dirpath, _dirnames, filenames in os.walk(movie_dir):
                for filename in filenames:
                    if not filename.lower().endswith(suffix):
                        continue
                    source = os.path.join(dirpath, filename)
                    if os.path.islink(source):
                        continue
                    # The two spellings compared: subtitle keeps the "./" the
                    # walk started from; the target is the same path without
                    # it.
                    subtitle = "./" + os.path.relpath(source, directory)
                    if os.path.exists(os.path.join(directory, target)) \
                            and subtitle != target:
                        if skip_log is not None:
                            skip_log.record(subtitle, target)
                        continue
                    _move(source, os.path.join(directory, target))


def ffsubsync_python() -> list | None:
    """The interpreter the installed ffsubsync runs under, as the argv that
    starts it, or None when there is no ffsubsync or it cannot be told.

    Its own script's ``#!`` line says, for a pipx or pip install alike; a
    script whose ``#!`` is a shell wrapper (pip writes one for a path too long
    for the kernel) still has its venv's ``python`` beside it.
    """
    script = shutil.which("ffsubsync")
    if not script:
        return None
    try:
        with open(script, "rb") as handle:
            first = handle.readline().decode("utf-8", "replace").strip()
    except OSError:
        return None
    if first.startswith("#!"):
        argv = first[2:].split()
        if argv and "python" in os.path.basename(argv[-1]):
            return argv
    beside = os.path.join(os.path.dirname(os.path.realpath(script)), "python")
    return [beside] if os.access(beside, os.X_OK) else None


def can_measure_confidence() -> bool:
    """Whether the installed ffsubsync is one the confidence helper can watch."""
    python = ffsubsync_python()
    if python is None:
        return False
    try:
        probe = subprocess.run(
            [*python, helpers.path_of("ffsubsync_confidence.py"), "--probe"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        return False
    return probe.returncode == 0


def sync_subtitle(reference: str, srt: str, max_offset: str,
                  quality_offset: str, quality: str,
                  measured: dict | None = None,
                  stream: str | None = None) -> int:
    """Align one subtitle to its reference, and say which of three things
    happened: 0 the subtitle was synced, 1 ffsubsync died outright (bad
    arguments, a missing dependency) or caught its own failure, 2 the
    alignment was refused as too poor to trust.

    ``quality`` is what the installed ffsubsync can be asked, settled once per
    run. "confidence": run through the confidence helper, and refuse an
    alignment that does not stand out from every other offset by
    :data:`MIN_SYNC_CONFIDENCE` - which is what tells the film's own subtitle
    from another film's, where no offset limit can; ffsubsync's own check still
    refuses the absurd, but with the whole search window as its offset limit,
    since a right subtitle found far away is still right. "yes": ffsubsync's
    own check alone, with ``quality_offset`` as the furthest offset believed.
    Anything else: no check at all.

    ``stream``, when given, is the one stream of ``reference`` to align
    against, as ffsubsync's ``--reference-stream`` takes it ("0:s:2",
    "0:a:0"). Without it ffsubsync picks for itself, and from a film it picks
    the text subtitle that ends last - which is a commentary transcript
    wherever the film carries one, since commentators talk over the credits.

    ``measured``, when handed one, is given what the log says of the
    alignment: its ``offset`` in seconds - or, for one ffsubsync refused, the
    ``distance`` of its best fit - and its ``confidence``, each only where the
    log has it.

    Telling 2 from 0 needs the log file read, because ffsubsync exits 0 for
    both. The log is read from ``--log-dir-path`` and not from stderr, because
    stderr is rendered by rich, which hard-wraps to 80 columns whenever COLUMNS
    is unset and thereby splits the very message being matched across lines.
    """
    command = ["ffsubsync"]
    quality_args = []
    if quality == "confidence":
        python = ffsubsync_python()
        if python is None:
            return 1
        command = [*python, helpers.path_of("ffsubsync_confidence.py")]
        quality_args = ["--skip-sync-on-low-quality",
                        "--quality-max-offset-seconds", max_offset]
    elif quality == "yes":
        quality_args = ["--skip-sync-on-low-quality",
                        "--quality-max-offset-seconds", quality_offset]
    # The explicit dir honours TMPDIR without consulting tempfile's cached
    # resolution of it
    try:
        log_dir = tempfile.mkdtemp(dir=os.environ.get("TMPDIR"))
    except OSError:
        return 1
    try:
        try:
            ran = toolcapture.watched(
                [*command, reference, "-i", srt, "-o", srt,
                 "--max-offset-seconds", max_offset, *quality_args,
                 *(["--reference-stream", stream] if stream else []),
                 "--log-dir-path", log_dir],
                tool="ffsubsync", announce=False,
                skipped="the subtitle was not synced",
                stdout=subprocess.DEVNULL)
        except OSError:
            return 1
        if ran.returncode != 0:
            return 1
        try:
            with open(os.path.join(log_dir, "ffsubsync.log"),
                      encoding="utf-8", errors="replace") as handle:
                log_text = handle.read()
        except OSError:
            return 1 if quality == "confidence" else 0
        measured_confidence = _CONFIDENCE.search(log_text)
        if measured is not None:
            offset = _OFFSET.search(log_text)
            refused = _REFUSED_OFFSET.search(log_text)
            if offset:
                measured["offset"] = float(offset.group(1))
            elif refused:
                measured["distance"] = float(refused.group(1))
            if measured_confidence:
                measured["confidence"] = float(measured_confidence.group(1))
        if "low-quality alignment" in log_text:
            return 2
        if quality != "confidence":
            return 0
        if not measured_confidence:
            return 1
        return (0 if float(measured_confidence.group(1)) >= MIN_SYNC_CONFIDENCE
                else 2)
    finally:
        shutil.rmtree(log_dir, ignore_errors=True)


def _probe(args: list, file: str) -> dict:
    """ffprobe's JSON answer about a file, or an empty one for a probe that
    failed. The file is named from the root: a relative name whose first
    folder reads ``Name: ...`` is taken by ffprobe for a URL of protocol
    "Name"."""
    try:
        ran = subprocess.run(["ffprobe", "-v", "error", *args, "-of", "json",
                              os.path.abspath(file)],
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        return json.loads(ran.stdout.decode("utf-8", "replace"))
    except (OSError, ValueError):
        return {}


def _frames(stream: dict) -> int:
    """The packet count mkvmerge's statistics tags give a stream, 0 unknown."""
    for key, value in stream.get("tags", {}).items():
        if key.upper().startswith("NUMBER_OF_FRAMES"):
            try:
                return int(value)
            except ValueError:
                return 0
    return 0


def _reference_stream(film: str) -> dict | None:
    """The picture subtitle a film's timings are taken from: the one with the
    most packets that is not a commentary, and not a forced one while there
    is another - a film in a foreign language flags its whole subtitle forced,
    and a forced track that is only the signs is caught by its few cues. None
    when the film has none, or when it carries a dialogue text subtitle, which
    ffsubsync is pointed at on its own (:func:`_film_stream`)."""
    streams = _probe(["-select_streams", "s",
                      "-show_entries", "stream=index,codec_name"
                      ":stream_disposition=forced,comment,hearing_impaired"
                      ":stream_tags"], film
                     ).get("streams", [])
    roles = {id(s): _stream_role(s) for s in streams}
    if any(_dialogue_text(s, roles[id(s)]) for s in streams):
        return None
    usable = [s for s in streams if roles[id(s)] != "commentary"
              and subtitletracks.subtitle_form(s.get("codec_name")) == "image"]
    if not usable:
        return None
    # max keeps the first of equals, the stream the film lists first
    return max(usable, key=lambda s: (roles[id(s)] != "forced", _frames(s)))


def _stream_role(stream: dict) -> str:
    """An ffprobe subtitle stream's role, from its disposition and title."""
    disposition = stream.get("disposition") or {}
    return subtitletracks.subtitle_role(
        (stream.get("tags") or {}).get("title", ""),
        forced=bool(disposition.get("forced")),
        hearing_impaired=bool(disposition.get("hearing_impaired")),
        commentary=bool(disposition.get("comment")))


def _dialogue_text(stream: dict, role: str) -> bool:
    """Whether a subtitle stream is a text one carrying the film's dialogue:
    not a commentary's transcript, and not a forced track's few lines."""
    return (subtitletracks.subtitle_form(stream.get("codec_name") or "") == "text"
            and role not in ("commentary", "forced"))


def _stream_seconds(stream: dict) -> float:
    """How far into the film a stream runs, from mkvmerge's DURATION tag; 0
    where it has none."""
    for key, value in (stream.get("tags") or {}).items():
        if key.upper().startswith("DURATION"):
            hours, _colon, rest = str(value).partition(":")
            minutes, _colon, seconds = rest.partition(":")
            try:
                return int(hours) * 3600 + int(minutes) * 60 + float(seconds)
            except ValueError:
                return 0.0
    return 0.0


def _film_stream(film: str) -> tuple[str | None, str]:
    """The stream of a film a subtitle is aligned to when aligned to the film
    itself, as ffsubsync's ``--reference-stream`` takes it, and what to call
    it in the verdict.

    The dialogue text subtitle that runs furthest - the one ffsubsync would
    pick itself, had it not counted a commentary's transcript or a forced
    track among them - and, where the film carries none, its first audio
    that is not a commentary. (None, "the audio") where neither can be told,
    and ffsubsync picks as it will.
    """
    streams = _probe(["-show_entries", "stream=index,codec_type,codec_name"
                      ":stream_disposition=forced,comment,hearing_impaired"
                      ":stream_tags"], film).get("streams", [])
    subtitles = [s for s in streams if s.get("codec_type") == "subtitle"]
    dialogue = [(number, s) for number, s in enumerate(subtitles)
                if _dialogue_text(s, _stream_role(s))]
    if dialogue:
        # max keeps the first of equals, the stream the film lists first
        number, _stream = max(dialogue, key=lambda pair: (
            _stream_seconds(pair[1]), _frames(pair[1])))
        return "0:s:%d" % number, "the film's subtitle track"
    audio = [s for s in streams if s.get("codec_type") == "audio"]
    for number, stream in enumerate(audio):
        disposition = stream.get("disposition") or {}
        title = (stream.get("tags") or {}).get("title", "")
        if not (disposition.get("comment")
                or languages.is_commentary_name(title)):
            return "0:a:%d" % number, "the audio"
    return None, "the audio"


def _reference_cues(film: str, stream: dict) -> list:
    """When each line of a picture subtitle is on screen, as (start, end)
    seconds. A line ends where the packet says it does, or - a Blu-ray's, whose
    packets say nothing - where the next packet clears it or replaces it."""
    packets = []
    for packet in _probe(["-select_streams", str(stream.get("index")),
                          "-show_entries", "packet=pts_time,duration_time,size"],
                         film).get("packets", []):
        try:
            start = float(packet["pts_time"])
            size = int(packet.get("size", 0))
        except (KeyError, ValueError):
            continue
        try:
            # "N/A" on a Blu-ray's
            duration = float(packet.get("duration_time", ""))
        except ValueError:
            duration = 0.0
        packets.append((start, duration, size))
    packets.sort()
    pgs = stream.get("codec_name") == "hdmv_pgs_subtitle"
    cues = []
    for number, (start, duration, size) in enumerate(packets):
        if pgs and size <= _PGS_CLEAR_BYTES:
            continue
        if duration > 0:
            cues.append((start, start + duration))
        elif number + 1 < len(packets):
            cues.append((start, packets[number + 1][0]))
    return cues


def _srt_time(seconds: float) -> str:
    return cuetimes.srt_stamp(int(round(seconds * 1000)))


class TimingReference:
    """The timings of a film's own picture subtitle, written out as a SubRip
    file ffsubsync can align against - read off the film the first time a
    subtitle asks for them, since a film nothing is downloaded for should not
    be read through for them. ``path`` is None for a film without one."""

    def __init__(self, film: str) -> None:
        self._film = film
        self._scratch: str | None = None
        self._path: str | None = None
        self._read = False

    def path(self) -> str | None:
        if self._read:
            return self._path
        self._read = True
        stream = _reference_stream(self._film)
        if stream is None:
            return None
        # Read through the whole film, so on the disk's turn.
        with diskturn.turn(self._film):
            cues = _reference_cues(self._film, stream)
        if len(cues) < MIN_REFERENCE_CUES:
            return None
        try:
            self._scratch = tempfile.mkdtemp(dir=os.environ.get("TMPDIR"))
            path = os.path.join(self._scratch, "reference.srt")
            with open(path, "w", encoding="utf-8") as handle:
                for number, (start, end) in enumerate(cues, 1):
                    handle.write("%d\n%s --> %s\n-\n\n" % (
                        number, _srt_time(start), _srt_time(end)))
        except OSError:
            return None
        self._path = path
        return path

    def close(self) -> None:
        if self._scratch:
            shutil.rmtree(self._scratch, ignore_errors=True)
        self._scratch = self._path = None

    def __enter__(self) -> TimingReference:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


def _sync_to_film(file: str, srt: str, timing: str | None, max_offset: str,
                  quality_offset: str, quality: str,
                  measured: dict | None = None) -> int:
    """:func:`sync_subtitle`'s status for a subtitle aligned to its film: to
    the film's picture-subtitle ``timing`` first where there is one, and to the
    film itself where there is none or that alignment was refused or failed -
    to its dialogue text subtitle where it carries one, to its audio where not
    (:func:`_film_stream`). The
    first try runs on a copy, so a refusal - after which ffsubsync may already
    have rewritten the file - hands the audio the subtitle as it came.

    ``measured`` is given :func:`sync_subtitle`'s measurement of the alignment
    that decided, and what it was aligned ``against``."""
    if measured is None:
        measured = {}
    if timing:
        try:
            scratch = tempfile.mkdtemp(dir=os.environ.get("TMPDIR"))
        except OSError:
            scratch = None
        if scratch:
            try:
                copy = os.path.join(scratch, os.path.basename(srt))
                shutil.copyfile(srt, copy)
                if sync_subtitle(timing, copy, max_offset, quality_offset,
                                 quality, measured) == 0:
                    shutil.copyfile(copy, srt)
                    measured["against"] = "the film's subtitle track"
                    return 0
            except OSError:
                pass
            finally:
                shutil.rmtree(scratch, ignore_errors=True)
    measured.clear()
    stream, against = _film_stream(file)
    measured["against"] = against
    # The film's whole audio is read for this one, so on the disk's turn.
    with diskturn.turn(file):
        return sync_subtitle(file, srt, max_offset, quality_offset, quality,
                             measured, stream)


def _said(language_code: str, text: str) -> str:
    """One subtitle's line under its film's header: the language, and what
    became of it."""
    row = languages.language(language_code)
    name = row.sub_word if row else language_code
    return "  {}: {}".format(name, text)


def _alignment(step: str, measured: dict) -> str:
    """"in step" or "out of step", with what the alignment was made against
    and what it came to where ffsubsync said: "in step with the audio
    (shifted +5.0 s, confidence 3.20)"."""
    if measured.get("against"):
        step += " with " + measured["against"]
    detail = []
    if "offset" in measured:
        detail.append("shifted {:+.1f} s".format(measured["offset"]))
    elif "distance" in measured:
        detail.append("best fit {:.1f} s off".format(measured["distance"]))
    if "confidence" in measured:
        detail.append("confidence {:.2f}".format(measured["confidence"]))
    return step + (" ({})".format(", ".join(detail)) if detail else "")


def film_imdb_id(file: str) -> str:
    """The IMDb id a film's name carries, or "" when it carries none.

    Read off the file's own name first and its folder's after it, since the
    tagging names both. A TMDb tag is looked up for the IMDb id it stands for,
    which is the only id OpenSubtitles is searched by.

    An episode - a file with an episode token in a season folder - is known
    by its SERIES' IMDb id and its season and episode, written
    ``tt0000001:S01E02`` (:func:`episode_imdb_id`): the form the helper
    searches an episode by.
    """
    episode = episode_imdb_id(file)
    if episode:
        return episode
    for name in (os.path.basename(file),
                 os.path.basename(os.path.dirname(os.path.abspath(file)))):
        imdb = imdb_of_name(name)
        if imdb:
            return imdb
    return ""


def episode_imdb_id(file: str) -> str:
    """``tt0000001:S01E02`` for an episode whose series folder carries an
    id: the series' IMDb id (a TMDb or TheTVDB tag looked up for it), the
    season and the first episode. "" for anything else."""
    folder = os.path.dirname(os.path.abspath(file))
    if seriesfolders.season_of(folder) is None:
        return ""
    found = episodes.episodes_of(os.path.basename(file))
    if not found:
        return ""
    provider, number = plexnames.id_of(os.path.basename(
        os.path.dirname(folder)))
    imdb = ""
    if provider == "imdb":
        imdb = number.lower()
    elif provider in ("tmdb", "tvdb"):
        from medialib.lib import seriesidentify
        try:
            imdb = seriesidentify.imdb_of(provider, number).lower()
        except webqueue.NoAnswer:
            return ""
    if not imdb:
        return ""
    return "%s:S%02dE%02d" % (imdb, found[0][0], found[0][1])


def imdb_of_name(name: str) -> str:
    """The IMDb id one name - or one id tag on its own, written either way -
    carries, or ""; a TMDb tag is looked up for the IMDb id it stands for."""
    provider, number = plexnames.id_of(name)
    if provider == "imdb":
        return number.lower()
    if provider == "tmdb":
        try:
            return tmdbidentify.imdb_of_tmdb(number)
        except webqueue.NoAnswer:
            return ""
    return ""


def _sidecar(file: str, language_code: str) -> str:
    """The ``<movie>.<xx>.srt`` a film's subtitle in one language is named."""
    dot = file.rfind(".")
    stem = file[:dot] if dot != -1 else file
    return subtitletracks.sidecar_name(stem, language_code)


def _to_subrip(srt: str, language_code: str,
               log: Callable[[str], None]) -> None:
    """A sidecar some provider labelled ``.srt`` but that ffprobe names as
    another format, converted to real SubRip in place. One that cannot be
    converted is left as it was."""
    try:
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "s:0",
             "-show_entries", "stream=codec_name",
             "-of", "default=nw=1:nk=1", srt],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        sub_codec = probe.stdout.decode("utf-8", "replace").rstrip("\n")
    except OSError:
        sub_codec = ""
    if sub_codec in ("ass", "ssa") and srt.lower().endswith(".srt"):
        ass = speakersubtitles.ass_path(srt)
        if not os.path.lexists(ass):
            try:
                os.replace(srt, ass)
            except OSError:
                pass
            else:
                _srt_from_ass(srt, language_code, log)
                return
    if sub_codec and sub_codec != "subrip":
        log(_said(language_code,
                  "converting from {} to SubRip".format(sub_codec)))
        converted = (srt[:-len(".srt")] + ".converted.srt"
                     if srt.endswith(".srt") else srt + ".converted.srt")
        try:
            made = toolcapture.watched(
                ["ffmpeg", "-y", "-loglevel", "error", "-nostats",
                 "-i", srt, converted],
                skipped="the subtitle was left in its own format",
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
            ok = made.returncode == 0
        except OSError:
            ok = False
        if ok:
            os.replace(converted, srt)
        else:
            try:
                os.remove(converted)
            except OSError:
                pass


def _srt_from_ass(srt: str, language_code: str,
                  log: Callable[[str], None]) -> bool:
    """The plain SubRip ``srt`` written from the ASS subtitle beside it
    (:func:`speakersubtitles.ass_path`), where there is that ASS and no
    ``srt`` yet - a provider's subtitle that came as ASS, which is kept for
    the players that show it. Whether ``srt`` was written."""
    ass = speakersubtitles.ass_path(srt)
    if os.path.lexists(srt) or not os.path.isfile(ass):
        return False
    try:
        with open(ass, encoding="utf-8-sig", errors="replace") as handle:
            text = speakersubtitles.subrip_text(handle.read())
    except OSError:
        return False
    if not text:
        return False
    staged = srt + ".part"
    try:
        with open(staged, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
        os.replace(staged, srt)
    except OSError:
        safety.remove_quietly(staged)
        return False
    log(_said(language_code, "an ASS subtitle - its plain SubRip copy "
              "written beside it"))
    return True


def _drop_ass(srt: str) -> None:
    """The ASS copy beside ``srt`` deleted, the way ``srt`` itself was."""
    safety.remove_quietly(speakersubtitles.ass_path(srt))


def _follow_srt(srt: str, language_code: str, max_offset: str,
                log: Callable[[str], None]) -> None:
    """The ASS copy beside a kept ``srt`` brought into line with it: an event
    none of whose lines the srt still says - an advert taken out of it - is
    dropped, and the rest synced to the srt, which is in step with the film.
    One that cannot be synced is deleted, the srt kept."""
    ass = speakersubtitles.ass_path(srt)
    if not os.path.isfile(ass):
        return
    try:
        with open(srt, encoding="utf-8", errors="replace") as handle:
            said: set = set()
            for _start, _end, words in speakersubtitles.cues(handle.read()):
                said |= speakersubtitles.said_lines(words)
        with open(ass, encoding="utf-8-sig", errors="replace") as handle:
            text, dropped = speakersubtitles.without_unsaid(handle.read(),
                                                            said)
    except OSError:
        return
    if dropped:
        try:
            with open(ass + ".part", "w", encoding="utf-8",
                      newline="") as handle:
                handle.write(text)
            os.replace(ass + ".part", ass)
        except OSError:
            safety.remove_quietly(ass + ".part")
    if sync_subtitle(srt, ass, max_offset, max_offset, "no") != 0:
        safety.remove_quietly(ass)
        log(_said(language_code, "WARNING: its ASS copy could not be synced "
                  "to it - thrown out, the SubRip kept"))


@dataclass(frozen=True)
class Provider:
    """One catalogue a missing subtitle is looked for in."""
    name: str
    """What subliminal calls it."""
    label: str
    """What the run's lines call it."""
    login: tuple
    """The environment variables its login is read from - a user and a
    password, or an API key - every one of which must be set for it to be
    asked."""
    site: str = ""
    """The address the helper asks it at, which its calls are paced at."""


# In the order they are asked. OpenSubtitles.org first; then
# OpenSubtitles.com, a separate service with accounts of its own; then SubDL,
# with the API key a free account gets. None of them is asked without its
# login: none of the catalogues that need no account was reachable, or would
# hand over a subtitle, when they were tried.
PROVIDERS = (
    Provider("opensubtitles", "OpenSubtitles.org",
             ("openSubtitlesUser", "openSubtitlesPassword"),
             "https://api.opensubtitles.org/"),
    Provider("opensubtitlescom", "OpenSubtitles.com",
             ("openSubtitlesComUser", "openSubtitlesComPassword"),
             "https://api.opensubtitles.com/"),
    Provider("subdl", "SubDL", ("subDlApiKey",), "https://api.subdl.com/"),
)

# The helper calls to one provider, at its site's pace. The helper is a
# process of its own that cannot ask the queue, so each call takes its turn
# before it starts.
_PACER = webqueue.Pacer()

# How many of one provider's subtitles are tried for one language before the
# next provider is asked - a catalogue tends to hold the same cut several times
# over, so its third best is rarely in step where its first two were not - and
# how many are tried in all, each costing a sync against the whole film - the
# latter a setting.
TRIES_PER_PROVIDER = 2
TRIES_PER_LANGUAGE_VARIABLE = "subtitleTriesPerLanguage"


def tries_per_language() -> int:
    """How many subtitles are tried for one language, over every provider."""
    return int(settings.number(TRIES_PER_LANGUAGE_VARIABLE))

# The helper's exit status for a film that already has the language, beside it
# or inside it: no provider need be asked.
_ALREADY_THERE = 3


def providers_to_ask(environ=None) -> tuple:
    """The providers a download asks, in order: every one of
    :data:`PROVIDERS` whose login is set."""
    environ = os.environ if environ is None else environ
    return tuple(provider for provider in PROVIDERS
                 if all(environ.get(name) for name in provider.login))


def missing_login_warning(providers: tuple) -> str:
    """What a run says once when a provider is left out for want of its
    login: that nothing can be downloaded, or that OpenSubtitles.org, the
    first source, was skipped - "" when it was not. The others are extras,
    and are not missed out loud."""
    if not providers:
        return ("WARNING: no subtitle source has its login set ({}) - "
                "skipping subtitle download".format(", ".join(
                    "/".join(provider.login) for provider in PROVIDERS)))
    if not any(provider.name == PROVIDERS[0].name for provider in providers):
        return ("WARNING: openSubtitlesUser/openSubtitlesPassword not set, "
                "OpenSubtitles skipped")
    return ""


def _fetch(file: str, language_code: str, imdb: str, provider: Provider,
           thrown: list) -> tuple:
    """One subtitle from one provider, saved as the film's sidecar: the
    helper's exit status, and the id of the subtitle it saved ("" for none).

    A provider's login travels in the environment the helper inherits, where
    argv would show it to every account on the machine."""
    try:
        _PACER.wait(provider.site or provider.name)
        done = subprocess.run(
            ["pipx", "run", helpers.path_of("subliminal_download.py"),
             language_code, imdb, file, provider.name, *thrown],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
            errors="replace")
    except OSError:
        return 1, ""
    printed = (done.stdout or "").split()
    return done.returncode, printed[-1] if printed else ""


def _first_tries(file: str, codes: list, imdb: str,
                 provider: Provider) -> dict:
    """The first try of several languages from one provider, in one helper
    call: {language code: (status, subtitle id)} for every language the helper
    answered for, the way :func:`_fetch` answers for one.

    One call rather than one per language because each call is a ``pipx run``
    and a subliminal start before it asks anything, and the provider is asked
    for every language in the one search. A helper that answers nothing usable
    answers for no language, and each is then tried on its own."""
    try:
        _PACER.wait(provider.site or provider.name)
        done = subprocess.run(
            ["pipx", "run", helpers.path_of("subliminal_download.py"),
             ",".join(codes), imdb, file, provider.name],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
            errors="replace")
    except OSError:
        return {}
    if done.returncode != 0:
        return {}
    answers: dict = {}
    for line in (done.stdout or "").splitlines():
        code, _tab, rest = line.partition("\t")
        if code not in codes:
            continue
        verdict, _tab, subtitle_id = rest.partition("\t")
        if verdict == "already":
            answers[code] = (_ALREADY_THERE, "")
        elif verdict == "saved":
            answers[code] = (0, subtitle_id)
        elif verdict == "none":
            answers[code] = (0, "")
    return answers


def _clean(srt: str, language_code: str, log: Callable[[str], None]) -> int:
    """:func:`subtitleads.clean` with what it says put under the language."""
    return subtitleads.clean(srt, language_code,
                             lambda text: log(_said(language_code, text)))


def _clean_together(subtitles: list[tuple[str, str]],
                    log: Callable[[str], None], done: str) -> None:
    """The adverts taken out of several subtitles of one film - each its file
    and language code - at once (:func:`subtitleads.clean_many`, which asks
    a language model about them together), how many each lost said under its
    language as ``done``."""
    if not subtitles:
        return
    def under(code: str) -> Callable[[str], None]:
        return lambda text: log(_said(code, text))

    jobs = [aisubtitleads.Job(srt, code, under(code)) for srt, code in subtitles]
    for (_srt, code), removed in zip(subtitles, subtitleads.clean_many(jobs),
                                     strict=True):
        if removed:
            log(_said(code, _adverts(removed) + " " + done))


def _adverts(count: int) -> str:
    return "{} advert cue{}".format(count, "" if count == 1 else "s")


def download_srt(file: str, language_code: str, providers: tuple,
                 max_sync_offset: str, max_sync_quality_offset: str,
                 ffsubsync_quality: str,
                 log: Callable[[str], None],
                 timing: TimingReference | None = None,
                 imdb: str | None = None,
                 first: tuple | None = None,
                 cleaned: bool = False) -> None:
    """Fetch one missing subtitle for one movie and one language.

    A sidecar that already exists is left in place - that is the resume
    check, and it looks for exactly the name the deletions below remove, so
    the next run re-downloads what this one threw out. The ``providers`` are
    asked in turn (see :func:`providers_to_ask`), and each one's subtitles are
    tried best first until one is kept - up to :data:`TRIES_PER_PROVIDER` of a
    provider's and :func:`tries_per_language` in all.

    A film whose name carries its id is searched for BY that id, and only a
    subtitle filed under that film is taken; one without is searched for by
    the title its name reads as. Every subtitle downloaded, whichever provider
    it came from, is put through the same test: one some provider labelled
    ``.srt`` but that ffprobe names as another format is converted to real
    SubRip first, its adverts are taken out, and one that cannot be synced is
    discarded rather than kept out of step - whether ffsubsync failed outright
    or the alignment it found was refused. It is synced to ``timing``, the
    film's own picture subtitle, where the film has one (see
    :func:`_sync_to_film`); one is read off the film here when none is handed in.

    ``imdb``, when given, is the id the film is searched for by instead of the
    one its name carries - the id a run has found for a film it has yet to
    rename. ``first``, when given, is the first provider's answer to the first
    try, already asked (see :func:`_first_tries`): its sidecar is that answer
    rather than a resume, and the try is not asked again. ``cleaned`` says
    that sidecar is already SubRip and cleaned of adverts, with the film's
    other languages.
    """
    srt = _sidecar(file, language_code)
    if first is None and os.path.isfile(srt):
        return
    if timing is None:
        with TimingReference(file) as own:
            return download_srt(file, language_code, providers,
                                max_sync_offset, max_sync_quality_offset,
                                ffsubsync_quality, log, own, imdb, first,
                                cleaned)
    if imdb is None:
        imdb = film_imdb_id(file)
    tries = 0
    most = tries_per_language()
    already_there = False
    for provider in providers:
        if already_there or tries >= most:
            break
        thrown: list = []
        while len(thrown) < TRIES_PER_PROVIDER and tries < most:
            prepared = False
            if first is not None:
                status, subtitle_id = first
                first = None
                prepared = cleaned
            else:
                status, subtitle_id = _fetch(file, language_code, imdb,
                                             provider, thrown)
                _srt_from_ass(srt, language_code, log)
            already_there = status == _ALREADY_THERE
            if already_there or not os.path.isfile(srt):
                break
            tries += 1
            if _keep_download(file, srt, language_code, provider,
                              max_sync_offset, max_sync_quality_offset,
                              ffsubsync_quality, log, timing, prepared):
                return
            if not subtitle_id:
                # Nothing to tell the provider not to offer again.
                break
            thrown.append(subtitle_id)
    if not tries:
        log(_said(language_code, "none found to download"))


def _keep_download(file: str, srt: str, language_code: str, provider: Provider,
                   max_sync_offset: str, max_sync_quality_offset: str,
                   ffsubsync_quality: str, log: Callable[[str], None],
                   timing: TimingReference, cleaned: bool = False) -> bool:
    """:func:`download_srt`'s test of one downloaded subtitle, which is synced
    and kept or deleted: whether it was kept. ``cleaned`` says it is already
    SubRip and cleaned of adverts."""
    if not cleaned:
        _to_subrip(srt, language_code, log)
        removed = _clean(srt, language_code, log)
        if removed:
            log(_said(language_code, _adverts(removed) + " removed"))

    measured: dict = {}
    status = _sync_to_film(file, srt, timing.path(), max_sync_offset,
                           max_sync_quality_offset, ffsubsync_quality,
                           measured)
    source = "downloaded from " + provider.label
    if status == 0:
        log(_said(language_code, "{}, {} - synced and kept".format(
            source, _alignment("in step", measured))))
        _follow_srt(srt, language_code, max_sync_offset, log)
        return True
    if status == 1:
        log(_said(language_code, "WARNING: {}, but could not be synced - "
                  "thrown out".format(source)))
    else:
        log(_said(language_code, "{}, {} - thrown out".format(
            source, _alignment("out of step", measured))))
    try:
        os.remove(srt)
    except OSError:
        pass
    _drop_ass(srt)
    return False


def subtitle_movies(directory: str) -> list:
    """Every movie under the tree that gets subtitles of its own.

    A movie is anything named ``*mkv`` (case-sensitively), or a video the
    improve remux has still to write into Matroska, anywhere under the tree,
    and one is NOT a movie when a folder on its way down from the tree is a
    bonus folder (:func:`plexnames.is_bonus_folder_name` - a whole folder
    name, so "The Otherwise Quiet Town (2001)" is a film), nor when it is the
    "(old)" copy an improved remux kept: its living sibling is getting these
    same subtitles.
    """
    def spell(rel):
        # how a path under the start point is spelled: a bare "." writes
        # "./name", a trailing slash is not doubled, and anything else joins
        # with a single slash
        if directory == ".":
            return "./" + rel
        if directory.endswith("/"):
            return directory + rel
        return directory + "/" + rel

    movies = []
    for entry in treewalk.entries_below(directory):
        if not (entry.name.endswith("mkv")
                or (plexnames.is_video_name(entry.name)
                    and not entry.name.lower().endswith("mkv"))):
            continue
        relative = os.path.relpath(entry.path, directory).replace(os.sep, "/")
        movie = spell(relative)
        if any(plexnames.is_bonus_folder_name(folder)
               for folder in relative.split("/")[:-1]):
            continue
        if plexnames.is_kept_copy(movie):
            continue
        movies.append(movie)
    # by name, folder by folder, so a walk that counts its films counts them
    # in an order that can be followed
    return sorted(movies, key=lambda movie: movie.split("/"))


def _file_key(path: str) -> tuple:
    """Device and inode of ``path``, which survive a rename, or ``()``."""
    try:
        info = os.stat(path)
    except OSError:
        return ()
    return info.st_dev, info.st_ino


def _check_existing(movie: str, wanted: tuple, max_sync_offset: str,
                    max_sync_quality_offset: str, ffsubsync_quality: str,
                    write: bool, log: Callable[[str], None],
                    timing: TimingReference,
                    verdicts: dict | None = None) -> int:
    """Check pre-existing sidecars beside ``movie`` in ``wanted`` languages.
    Returns the number of sidecars that could not be tested."""
    if write:
        _pair_unpaired_ass(movie, wanted, max_sync_offset,
                           max_sync_quality_offset, ffsubsync_quality, log,
                           timing)
    sidecars = [(_sidecar(movie, row.code2), row.code2)
                for row in wanted]
    sidecars = [(srt, code) for srt, code in sidecars
                if not os.path.islink(srt) and os.path.isfile(srt)]
    if not sidecars:
        return 0
    untested = 0
    with _prepared(sidecars, write, log) as ready:
        for srt, code in sidecars:
            verdict = check_srt(movie, srt, code, max_sync_offset,
                                max_sync_quality_offset,
                                ffsubsync_quality, write, log, timing,
                                ready.get(srt))
            if verdicts is not None:
                verdicts[verdict].append(srt)
            if verdict == "untested":
                untested += 1
    return untested


def _pair_unpaired_ass(movie: str, wanted: tuple, max_sync_offset: str,
                       max_sync_quality_offset: str, ffsubsync_quality: str,
                       log: Callable[[str], None],
                       timing: TimingReference) -> None:
    """An ASS subtitle beside ``movie`` in a ``wanted`` language that has no
    plain SubRip beside it - left by a run that kept the ASS alone - given
    one, which is then tested the way a sidecar already there is
    (:func:`check_srt`), the ASS with it."""
    for row in wanted:
        srt = _sidecar(movie, row.code2)
        if _srt_from_ass(srt, row.code2, log):
            check_srt(movie, srt, row.code2, max_sync_offset,
                      max_sync_quality_offset, ffsubsync_quality, True, log,
                      timing)


def download_subs(directory: str, providers: tuple,
                  max_sync_offset: str, max_sync_quality_offset: str,
                  ffsubsync_quality: str,
                  log: Callable[[str], None],
                  wanted: tuple | None = None, *,
                  done: donelog.DoneLog | None = None,
                  skip_record: set | None = None) -> None:
    """Do the one-language download for every movie of
    :func:`subtitle_movies` and every language the run wants. Sequential by
    design: rapid-fire downloads get throttled.

    ``wanted`` is the run's :func:`languages.spoken_languages` - the
    ``spokenLanguages`` setting - and the setting's default, where a run
    does not say.
    A provider left out for want of its login is said once for the folder
    (see :func:`missing_login_warning`) rather than once per film and
    language, and not at all where no subtitle is missing; with none left to
    ask, nothing is walked.

    With ``done``, each finished film is recorded in it for the wanted codes
    unless its file key is in ``skip_record`` (for example, when a
    pre-existing subtitle beside it could not be tested) or the run was
    interrupted.
    """
    if wanted is None:
        wanted = languages.spoken_languages()
    codes = tuple(row.code2 for row in wanted)
    movies = subtitle_movies(directory)
    warning = missing_login_warning(providers)
    if warning and any(not os.path.isfile(_sidecar(movie, row.code2))
                       for movie in movies for row in wanted):
        log(warning)
    if not providers:
        return
    for index, movie in enumerate(movies, start=1):
        log(runlog.film_header(index, len(movies), directory, movie))
        with TimingReference(movie) as timing:
            _download_missing(movie, providers, max_sync_offset,
                              max_sync_quality_offset, ffsubsync_quality, log,
                              timing, wanted=wanted)
        if (done is not None and not safety.abort_requested()
                and (not skip_record or _file_key(movie) not in skip_record)):
            done.add(movie, codes)


def _download_missing(movie: str, providers: tuple,
                      max_sync_offset: str, max_sync_quality_offset: str,
                      ffsubsync_quality: str, log: Callable[[str], None],
                      timing: TimingReference,
                      imdb: str | None = None,
                      wanted: tuple | None = None) -> None:
    """Every wanted language the film is missing, the first provider asked
    for all of them in one call before each language goes on through its own
    tries. ``wanted`` is the run's :func:`languages.spoken_languages`, and
    the setting's default, where a run does not say."""
    if wanted is None:
        wanted = languages.spoken_languages()
    _pair_unpaired_ass(movie, wanted, max_sync_offset,
                       max_sync_quality_offset, ffsubsync_quality, log,
                       timing)
    missing = [row.code2 for row in wanted
               if not os.path.isfile(_sidecar(movie, row.code2))]
    if not missing or not providers:
        return
    if imdb is None:
        imdb = film_imdb_id(movie)
    firsts = (_first_tries(movie, missing, imdb, providers[0])
              if len(missing) > 1 else {})
    for code in missing:
        # A subtitle the helper saved without saying so - it died after the
        # save, say - is one nobody tested: it goes, and the language is tried
        # on its own as if the call had never been made.
        if code not in firsts:
            safety.remove_quietly(_sidecar(movie, code))
            _drop_ass(_sidecar(movie, code))
        elif firsts[code][0] == 0:
            _srt_from_ass(_sidecar(movie, code), code, log)
    # The first tries saved are converted and cleaned of adverts together,
    # so a language model asks about them in one request.
    saved = [(_sidecar(movie, code), code) for code in missing
             if code in firsts and firsts[code][0] == 0
             and os.path.isfile(_sidecar(movie, code))]
    for srt, code in saved:
        _to_subrip(srt, code, log)
    _clean_together(saved, log, "removed")
    ready = {code for _srt, code in saved}
    for code in missing:
        download_srt(movie, code, providers, max_sync_offset,
                     max_sync_quality_offset, ffsubsync_quality, log, timing,
                     imdb, firsts.get(code), code in ready)


def download_subs_for(films: list, providers: tuple, max_sync_offset: str,
                      max_sync_quality_offset: str, ffsubsync_quality: str,
                      log: Callable[[str], None],
                      wanted: tuple | None = None, *,
                      check_existing: bool = False,
                      untested_movies: set | None = None,
                      done: donelog.DoneLog | None = None) -> list:
    """:func:`download_subs` for films a run has found the ids of before it
    has named them by them: ``films`` is [(movie, imdb id)], each searched for
    by its id. Asks nothing of a film without one - those wait for the walk
    over their names - unless ``check_existing`` is set and the film has
    pre-existing sidecars to test and sync before the remux. A film ``done``
    holds for every wanted code has its sidecars left as they are: an earlier
    run tested them, and :func:`check_subs` passes it over the same way.
    Stops between films once an interrupt is asked for; the films done, for
    the caller that wants to know which."""
    if wanted is None:
        wanted = languages.spoken_languages()
    codes = tuple(row.code2 for row in wanted)
    finished = []
    for movie, imdb in films:
        if safety.abort_requested():
            break
        if not os.path.isfile(movie):
            continue
        has_existing = (check_existing and ffsubsync_quality != "no"
                        and not (done is not None and done.has(movie, codes))
                        and any(not os.path.islink(_sidecar(movie, row.code2))
                                and os.path.isfile(_sidecar(movie, row.code2))
                                for row in wanted))
        can_download = bool(imdb and providers)
        if not has_existing and not can_download:
            continue
        log("Subtitles ahead for: " + movie)
        with TimingReference(movie) as timing:
            if has_existing:
                untested = _check_existing(
                    movie, wanted, max_sync_offset,
                    max_sync_quality_offset, ffsubsync_quality, True, log,
                    timing)
                if untested and untested_movies is not None:
                    key = _file_key(movie)
                    if key:
                        untested_movies.add(key)
            if can_download:
                _download_missing(movie, providers, max_sync_offset,
                                  max_sync_quality_offset, ffsubsync_quality,
                                  log, timing, imdb, wanted=wanted)
        finished.append(movie)
    return finished


def check_srt(file: str, srt: str, language_code: str, max_sync_offset: str,
              max_sync_quality_offset: str, ffsubsync_quality: str,
              write: bool, log: Callable[[str], None],
              timing: TimingReference | None = None,
              prepared: str | None = None) -> str:
    """Judge one subtitle already beside its film by the alignment a download
    is judged by, and say what it came to: "kept", "discarded" or "untested".

    With ``write`` the verdict is carried out the way :func:`download_srt`
    carries it out - converted to SubRip, synced in place, and thrown out when
    the alignment is refused, its adverts taken out first. Without it the same
    test runs on a copy, and the sidecar is not touched. One ffsubsync could
    not align at all is left alone either way: unlike a download it may be a
    subtitle that cannot be fetched again, and a tool that failed says nothing
    about whether it is in step.

    ``prepared``, when given, is the subtitle already converted and cleaned
    of adverts with the film's other languages (:func:`_prepared`): with
    ``write`` the sidecar itself, without it the copy the test is run on.
    """
    if timing is None:
        with TimingReference(file) as own:
            return check_srt(file, srt, language_code, max_sync_offset,
                             max_sync_quality_offset, ffsubsync_quality,
                             write, log, own, prepared)
    measured: dict = {}
    if prepared is not None:
        status = _sync_to_film(file, prepared, timing.path(), max_sync_offset,
                               max_sync_quality_offset, ffsubsync_quality,
                               measured)
    elif write:
        _to_subrip(srt, language_code, log)
        removed = _clean(srt, language_code, log)
        if removed:
            log(_said(language_code, _adverts(removed) + " removed"))
        status = _sync_to_film(file, srt, timing.path(), max_sync_offset,
                               max_sync_quality_offset, ffsubsync_quality,
                               measured)
    else:
        status = _test_copy(file, srt, language_code, max_sync_offset,
                            max_sync_quality_offset, ffsubsync_quality,
                            timing.path(), measured, log)

    if status == 1:
        log(_said(language_code, "WARNING: could not be tested - left alone"))
        return "untested"
    if status == 2:
        log(_said(language_code, "{} - {}".format(
            _alignment("out of step", measured),
            "thrown out" if write else "would be thrown out")))
        if write:
            try:
                os.remove(srt)
            except OSError:
                pass
            _drop_ass(srt)
        return "discarded"
    log(_said(language_code, "{} - {}".format(
        _alignment("in step", measured),
        "synced and kept" if write else "would be kept")))
    if write:
        _follow_srt(srt, language_code, max_sync_offset, log)
    return "kept"


def _test_copy(file: str, srt: str, language_code: str, max_sync_offset: str,
               max_sync_quality_offset: str, ffsubsync_quality: str,
               reference: str | None, measured: dict,
               log: Callable[[str], None] = lambda _line: None) -> int:
    """:func:`_sync_to_film`'s status for a copy of the sidecar, made the way
    the real one would be synced - converted to SubRip and cleaned of adverts
    first - so the dry run gives the verdict the real run would, and leaves the
    sidecar as it was. The adverts the copy lost are said through ``log``."""
    try:
        scratch = tempfile.mkdtemp(dir=os.environ.get("TMPDIR"))
    except OSError:
        return 1
    try:
        copy = os.path.join(scratch, os.path.basename(srt))
        try:
            shutil.copyfile(srt, copy)
        except OSError:
            return 1
        _to_subrip(copy, language_code, lambda _line: None)
        removed = _clean(copy, language_code, log)
        if removed:
            log(_said(language_code, _adverts(removed) + " would be removed"))
        return _sync_to_film(file, copy, reference, max_sync_offset,
                             max_sync_quality_offset, ffsubsync_quality,
                             measured)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


@contextmanager
def _prepared(sidecars: list[tuple[str, str]], write: bool,
              log: Callable[[str], None]) -> Iterator[dict]:
    """The ``sidecars`` of one film - each its file and language code -
    converted to SubRip and cleaned of adverts together, so a language model
    asks about them in one request: {sidecar: what to sync}. With ``write``
    that is the sidecar itself; without, a copy that is gone when the block
    ends, the sidecar left as it was (:func:`_test_copy`). A sidecar that
    could not be copied is left out, and :func:`check_srt` tests it alone."""
    if write:
        for srt, code in sidecars:
            _to_subrip(srt, code, log)
        _clean_together(sidecars, log, "removed")
        yield {srt: srt for srt, _code in sidecars}
        return
    if not sidecars:
        yield {}
        return
    try:
        scratch = tempfile.mkdtemp(dir=os.environ.get("TMPDIR"))
    except OSError:
        yield {}
        return
    try:
        copies: list[tuple[str, str]] = []
        ready: dict = {}
        for srt, code in sidecars:
            copy = os.path.join(scratch, os.path.basename(srt))
            try:
                shutil.copyfile(srt, copy)
            except OSError:
                continue
            _to_subrip(copy, code, lambda _line: None)
            copies.append((copy, code))
            ready[srt] = copy
        _clean_together(copies, log, "would be removed")
        yield ready
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def check_subs(directory: str, max_sync_offset: str,
               max_sync_quality_offset: str, ffsubsync_quality: str,
               write: bool, log: Callable[[str], None],
               providers: tuple | None = None,
               done: donelog.DoneLog | None = None,
               wanted: tuple | None = None) -> dict:
    """:func:`check_srt` for every ``<movie>.<xx>.srt`` beside every movie of
    :func:`subtitle_movies`, in every language the run wants - the sidecars a
    download would have written, and so never a commentary transcript, whose
    name carries the track number after the movie's.

    ``wanted`` is the run's :func:`languages.spoken_languages` - the
    ``spokenLanguages`` setting - and the setting's default, where a run
    does not say; the sidecars of a language the run does not want are not
    tested, having been fetched and tested by the run that named it.

    With ``providers`` (see :func:`providers_to_ask`) each film then has what
    is missing downloaded before the walk goes on to the next, so one thrown
    out is fetched again straight away.

    With ``done``, a film it holds for every wanted code is not walked at
    all, and with ``write`` and ``providers`` as well each film is recorded
    in it for the wanted codes once it has been through both - unless one of
    its subtitles could not be tested, or the run was interrupted, either of
    which may have left it half done.

    Returns the sidecars by verdict: ``{"kept": [...], "discarded": [...],
    "untested": [...]}``.
    """
    if wanted is None:
        wanted = languages.spoken_languages()
    codes = tuple(row.code2 for row in wanted)
    verdicts: dict = {"kept": [], "discarded": [], "untested": []}
    movies = subtitle_movies(directory)
    if done is not None:
        skipped = [movie for movie in movies if done.has(movie, codes)]
        if skipped:
            movies = [movie for movie in movies if not done.has(movie, codes)]
            log('{} film(s) skipped, done in an earlier run - recorded in '
                '"{}"'.format(len(skipped), done.path))
    record = write and bool(providers)
    for index, movie in enumerate(movies, start=1):
        log(runlog.film_header(index, len(movies), directory, movie))
        with TimingReference(movie) as timing:
            untested = _check_existing(movie, wanted, max_sync_offset,
                                       max_sync_quality_offset,
                                       ffsubsync_quality, write, log, timing,
                                       verdicts)
            if providers:
                _download_missing(movie, providers, max_sync_offset,
                                  max_sync_quality_offset, ffsubsync_quality,
                                  log, timing, wanted=wanted)
        if (done is not None and record and not untested
                and not safety.abort_requested()):
            done.add(movie, codes)
    return verdicts
