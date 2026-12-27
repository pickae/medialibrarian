"""The job that turns a movie's commentary AUDIO tracks into the subtitle files
worth keeping.

Work out what language each commentary is in, and drain one flat queue of
transcription runs.
"""

from __future__ import annotations

import fnmatch
import functools
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections.abc import Mapping

from medialib.lib import (
    aispeakernames,
    console,
    diskturn,
    errorlog,
    gpu,
    languages,
    mediaprobe,
    plexnames,
    runlog,
    safety,
    settings,
    speakersubtitles,
    toolcapture,
    treewalk,
)
from medialib.lib import whisper as whisper_lib
from medialib.lib.enums import shell_lower
from medialib.lib.formatting import awk_number
from medialib.lib.subtitlefiles import sync_subtitle

__all__ = [
    "NAME_MAX_BYTES",
    "COMMENTARY_SUFFIX_BYTES",
    "COMMENTARY_STEM_MAX_BYTES",
    "COMMENTARY_DETECT_SECONDS",
    "COMMENTARY_DETECT_MIN_PROBABILITY",
    "SYNC_SETTLE_SECONDS",
    "COMMENTARY_NO_NAME",
    "commentary_prefix",
    "commentary_prefixes",
    "split_prefixes",
    "commentary_stem",
    "detect_commentary_language",
    "commentary_language",
    "transcribe_commentary",
    "export_commentary",
    "DIARIZE_VARIABLE",
    "diarize",
    "diarize_mib",
    "whisper_plan",
]

# How long a commentary stem ("<movie> <trackIndex> <trackName>") may get before
# the suffixes are appended to it. Every output derived from one stem has to fit
# the file name limit, so the stem is cut to leave room for the longest of them.
# Taken from the naming, which cuts this same stem at this same place when an id
# tag pushes one of these past the limit.
NAME_MAX_BYTES = plexnames.NAME_MAX_BYTES
COMMENTARY_SUFFIX_BYTES = plexnames.COMMENTARY_SUFFIX_BYTES
COMMENTARY_STEM_MAX_BYTES = plexnames.COMMENTARY_STEM_MAX_BYTES

# The word a nameless commentary is known by, in its file name and in the
# matching that asks of a film's commentaries which one a name names. The rare
# track that carries no name of its own is read as "null", and the empty
# string is no name at all; both become the word, so a nameless transcript is
# named after the word rather than "null".
COMMENTARY_NO_NAME = "Commentary"

# How long a commentary excerpt is, cut from the MIDDLE of the track (commentaries
# open on the film's music or silence, and whisper only looks at the first 30 s),
# and the detection probability under which a guess is no answer at all.
COMMENTARY_DETECT_SECONDS = 120
COMMENTARY_DETECT_MIN_PROBABILITY = 0.5

# The pause between landing a finished transcript and aligning it.
SYNC_SETTLE_SECONDS = 1
# How far off the best fit of a transcript the sync scored too low may be for it
# to be kept as whisper timed it. A noisy recording - a hall, an audience, music
# underneath - is speech from end to end to the voice detection, so even a
# transcript in perfect step scores below zero against it.
IN_STEP_SECONDS = 1.0

# The setting that tells a commentary's speakers apart, on unless set off.
DIARIZE_VARIABLE = "commentaryDiarize"

# Whether this process has said why it does not, that it does not on the CPU,
# and whether it found that it cannot (:func:`transcribe_commentary`).
_DIARIZE_SAID = False
_DIARIZE_CPU_SAID = False
_DIARIZE_BROKEN = False

# whisper's "Detected language 'Dutch' with probability 0.987654" line.
_DETECT = re.compile(r"Detected language '([^']+)' with probability ([0-9.]+)")


def _run(args, **kwargs) -> subprocess.CompletedProcess:
    """A tool call run in silence: stderr and (where noted) stdout swallowed,
    stdin from /dev/null, an absent tool the call's own failure."""
    kwargs.setdefault("stdin", subprocess.DEVNULL)
    kwargs.setdefault("stderr", subprocess.DEVNULL)
    return subprocess.run(args, **kwargs)


def detect_commentary_language(mka: str, ram_root: str, whisper: Mapping,
                               log) -> str:
    """The language whisper hears in a commentary extract, or ``""``.

    whisper-ctranslate2 has no detect-only mode, so a short excerpt - cut from
    the MIDDLE of the track, decoded to the 16 kHz mono wav whisper resamples to
    anyway - is transcribed and everything but the "Detected language 'X' with
    probability Y" line is thrown away. The multilingual model does the
    listening (an English-only one would answer "English" to everything), and a
    detection whisper is not reasonably sure of counts as no answer at all.
    Prints the language NAME whisper reported, which is also a value its
    ``--language`` accepts.
    """
    excerpt = os.path.join(ram_root, "languageProbe.wav")
    dur = round(mediaprobe.seconds(mka))
    start = 0
    if dur > COMMENTARY_DETECT_SECONDS * 2:
        start = (dur - COMMENTARY_DETECT_SECONDS) // 2

    if os.path.exists(excerpt):
        os.remove(excerpt)
    try:
        made = _run(["ffmpeg", "-y", "-loglevel", "error", "-nostats",
                     "-ss", str(start), "-t", str(COMMENTARY_DETECT_SECONDS),
                     "-i", mka, "-vn", "-ac", "1", "-ar", "16000",
                     "-c:a", "pcm_s16le", excerpt])
    except OSError:
        made = None
    # an excerpt that cannot be made (or a missing ffmpeg) is a no-answer,
    # not an error
    if made is None or made.returncode != 0:
        return ""
    try:
        with whisper_lib.on_card(whisper, log) as plan:
            ran = _run([*whisper_lib.launcher(plan["device"]), excerpt,
                        "--output_dir", ram_root,
                        "--model", plan["modelMulti"],
                        "--task", "transcribe", "--output_format", "txt",
                        "--vad_filter", "True",
                        "--compute_type", plan["computeType"],
                        "--device", plan["device"],
                        "--threads", plan["threads"]],
                       stdout=subprocess.PIPE)
        # a failed probe drops its output too
        out = ran.stdout.decode("utf-8", "replace") if ran.returncode == 0 else ""
    except (OSError, gpu.TurnAborted):
        out = ""
    for path in (excerpt, excerpt[:-4] + ".txt"):
        if os.path.exists(path):
            os.remove(path)

    match = _DETECT.search(out)
    if not match:
        return ""
    # The comparison uses awk's numeric coercion, so a probability the parse
    # cannot read is its zero, not an error.
    if awk_number(match.group(2)) < awk_number(str(COMMENTARY_DETECT_MIN_PROBABILITY)):
        return ""
    return match.group(1)


def commentary_language(name: str, tag: str, mka: str, ram_root: str,
                        whisper: Mapping, log) -> tuple:
    """The language a commentary track is spoken in, as ``(spec, code)``.

    ``spec`` is what to hand whisper's ``--language``: a two-letter code for a
    language in the table, otherwise the English name whisper reported, empty
    when unknown. ``code`` is the ".xx.srt" suffix - the two-letter code, but
    ONLY for a table language; empty for anything else, which is exactly the
    test for "a native transcript is worth writing".

    Asked in order of cost and reliability: a language word in the track's own
    name, then the mkv language tag (``eng`` excepted - the default
    ``update_tags`` stamps, not evidence), then whisper on a short excerpt.
    """
    name = shell_lower(name)
    tag = shell_lower(tag)

    # 1. a language word in the track name
    for lang in languages.recognised():
        for keyword in lang.keywords:
            if keyword in name:
                return (lang.code2, lang.code2)

    # 2. the mkv language tag, unless it is the English default
    if tag not in ("eng", "en"):
        code2 = languages.code_from_tag(tag)
        if code2:
            return (code2, code2)

    # 3. ask whisper
    log("detecting the language it is spoken in")
    detected = detect_commentary_language(mka, ram_root, whisper, log)
    if not detected:
        return ("", "")
    spec = detected
    code = languages.code_from_name(detected)
    if code:
        spec = code
    return (spec, code)


def _strip_last_ext(path: str) -> str:
    """Drop the shortest ``.*`` suffix, or nothing."""
    dot = path.rfind(".")
    return path[:dot] if dot != -1 else path


def commentary_prefix(movie_stem: str, track_id) -> str:
    """The part of a commentary output's name that no cut may reach: the film it
    belongs to, and the number of the track it is of.

    Everything after it is the track's own name, which is the one part a name too
    long for the filesystem is cut into - so this is what says "an output of this
    track", whatever length the rest of it ended up being.

    The number is held off the film by a dot
    (:data:`plexnames.COMMENTARY_SEPARATOR`), so a server that reads a
    sidecar's title out of its name shows the commentary's.
    """
    return "%s%s%s " % (movie_stem, plexnames.COMMENTARY_SEPARATOR, track_id)


def commentary_prefixes(movie_stem: str, track_id) -> tuple:
    """Every prefix an output of this track may already be on disk under: the
    one :func:`commentary_prefix` writes first, then the space an older run
    held the number off with. What looks for a track's outputs asks all of
    them, so a transcript written before is found rather than made again."""
    return tuple("%s%s%s " % (movie_stem, separator, track_id)
                 for separator in plexnames.COMMENTARY_SEPARATORS)


def commentary_stem(movie_stem: str, track_id, name: str) -> str:
    """The stem every output of one commentary track hangs off, cut to leave
    room for the suffixes hung on it.

    The cut takes the FILE NAME only and counts BYTES, because that is what the
    limit is: a film in a deeply nested folder would otherwise lose the end of
    its transcripts' names to the length of the path above them, and an accented
    title spends two bytes on a letter that a count of characters spends one on.
    """
    stem = commentary_prefix(movie_stem, track_id) + name
    directory, base = os.path.split(stem)
    base = plexnames.cut_to_bytes(base, COMMENTARY_STEM_MAX_BYTES)
    return os.path.join(directory, base) if directory else base


def _display_name(raw: str) -> str:
    """A commentary's own name, or the word a nameless one is known by.

    Asked of the raw track name before the cleaning that follows it: the absent
    name is "null" and the empty string is no name at all, and both are the
    word rather than a "null" spelled into the file name.
    """
    return raw if raw and raw != "null" else COMMENTARY_NO_NAME


def _both_spellings(prefix: str) -> tuple:
    """One prefix :func:`commentary_prefix` wrote - or an older run did - as
    every prefix that track's outputs may stand under."""
    head = prefix[:-1] if prefix.endswith(" ") else prefix
    for separator in plexnames.COMMENTARY_SEPARATORS:
        stem, found, track = head.rpartition(separator)
        if found and track.isdigit():
            return commentary_prefixes(stem, track)
    return (prefix,)


def split_prefixes(prefixes) -> tuple:
    """:func:`commentary_prefixes` - or one prefix, widened to the spellings
    its track's outputs may stand under - as (the directory they are in, the
    start of a name each says), for a listing to be asked of."""
    if isinstance(prefixes, str):
        prefixes = _both_spellings(prefixes)
    directory = os.path.dirname(prefixes[0]) or "."
    return directory, tuple(os.path.basename(prefix) for prefix in prefixes)


def _existing_outputs(prefix) -> list:
    """The outputs of this track already on disk.

    Asked of the track and not of today's exact stem: the stem is cut at a
    different place once anything about the name above it changes - a folder
    renamed, an id tag added - and a check for the exact name would miss the
    transcript sitting right there and transcribe it a second time.
    """
    directory, start = split_prefixes(prefix)
    try:
        names = os.listdir(directory)
    except OSError:
        return []
    return [os.path.join(directory, name) for name in names
            if name.startswith(start) and name.endswith(
                (".opus",) + speakersubtitles.TRANSCRIPT_EXTENSIONS)]


def _has_existing_output(prefix) -> bool:
    """The resume check: whether this TRACK already has an output of any kind."""
    return bool(_existing_outputs(prefix))


def _size_of(path: str) -> int:
    """The bytes a file holds, 0 where it cannot be read.

    The queue's estimate of how long a transcription of this extract will
    take: the queue sorts from the largest of its items to the smallest, and
    a transcription runs as long as the audio it transcribes.
    """
    try:
        return os.path.getsize(path)
    except OSError:
        return 0


def _remove_sidecars(prefix) -> None:
    """The track's transcripts, gone: the too-small sidecars a -a run discards
    before re-transcribing. Only the .srt and its .ass copy with speakers are
    removed - the .opus this phase never writes to disk would belong to a run
    that did the opus pass, and is left alone."""
    for path in _existing_outputs(prefix):
        if speakersubtitles.is_transcript_name(path):
            try:
                os.remove(path)
            except OSError:
                pass


# What a commentary's output puts after the film it belongs to: the track's
# number, then the track's own name - the same shape the cut keeps, asked here
# to read a name the check above does not match on its number.
_STALE_TAIL = re.compile(r"^([0-9]+) (\S.*)$", re.S)

# The language the transcription writes between a commentary's name and its
# extension, read the way the append reads it: two or three letters, and nothing
# a track name would end on.
_LANGUAGE_SUFFIX = re.compile(r"^\.[A-Za-z]{2,3}$")


def _named_part(tail: str) -> str:
    """The name a commentary output was named for, with whatever the
    transcription hung on the end taken off: the ".srt" (or ".ass"), and the
    language code
    an aligned transcript carries between the name and it. A transcript an
    older version wrote carries no language at all, and its name is the whole
    of what is left of it."""
    named, _extension = os.path.splitext(tail)
    head, language = os.path.splitext(named)
    return head if _LANGUAGE_SUFFIX.match(language) else named


def _renumber_stale_transcripts(file_stem: str, track_id, name: str,
                                siblings: list, same_commentary_name,
                                log) -> bool:
    """The near miss the resume check cannot see: the transcript is beside the
    film, of the right film and the right commentary, but numbered for a track
    that no longer stands where the run that wrote it numbered it - the film's
    track layout changed under the name, or an older run numbered tracks a
    different way.

    Asked of the film and the track the way the check above asks of them: the
    film is the stem no cut may reach, and the commentary the name, which may
    be the one the file was written under or one of the film's commentary
    names cut short - a cut file name is the front of the name it was cut
    from. The caller's ``same_commentary_name`` is the rule that says whether
    a name names this commentary, the one the append uses to match a
    transcript to its track, and a name it answers no for is left for the
    track it is of rather than spent on the one it is not.

    Renumbered to the track's own number, the file is what the check above
    would have skipped on, and is asked the same questions it would have asked:
    a -a run still discards one too small to be the film's real transcript.
    The rest of the name is left as it was written, and the srt itself
    untouched - what is spent is the rename, not the transcription.

    Whether a single transcript came home renumbered.
    """
    directory, stem_base = os.path.split(file_stem)
    directory = directory or "."
    try:
        entries = os.listdir(directory)
    except OSError:
        return False

    found = []
    for entry in entries:
        # Held off the film by either separator: the dot written now, or the
        # space an older run wrote - which the rename below brings up to date.
        if not (entry.startswith(tuple(
                stem_base + separator
                for separator in plexnames.COMMENTARY_SEPARATORS))
                and speakersubtitles.is_transcript_name(entry)):
            continue
        tail = _STALE_TAIL.match(entry[len(stem_base) + 1:])
        if not tail or int(tail.group(1)) == track_id:
            continue
        # The number is the one thing the rule may not agree on; the name is
        # asked of the film's commentaries the way the append asks it.
        if not same_commentary_name(_named_part(tail.group(2)), name, siblings):
            continue
        found.append((entry, tail.group(2)))
    if not found:
        return False

    # Two copies under one name are one transcript twice over: the one that
    # lost least of the name to the cut is what the append would keep, and it
    # takes the number, the rest dropped rather than left to disagree about
    # which copy is the transcript.
    found.sort(key=lambda pair: len(pair[1]), reverse=True)
    kept = 0
    for entry, rest in found:
        target = "{}{}{} {}".format(stem_base, plexnames.COMMENTARY_SEPARATOR,
                                    track_id, rest)
        if os.path.exists(os.path.join(directory, target)):
            log("  track {}: WARNING: dropping a second transcript of the "
                "same commentary: {}".format(track_id, entry))
            try:
                os.remove(os.path.join(directory, entry))
            except OSError:
                pass
            continue
        try:
            os.rename(os.path.join(directory, entry),
                      os.path.join(directory, target))
        except OSError:
            continue
        kept += 1
        log("  track {}: renumbered its transcript from a stale track "
            "number: {} -> {}".format(track_id, entry, target))
    return kept > 0


def diarize() -> bool:
    """Whether commentaries are transcribed with their speakers told apart
    and named (:data:`DIARIZE_VARIABLE`): on unless set off, and only with
    the token the diarization model is fetched with - without one the
    transcripts are made without speakers, which is said once."""
    global _DIARIZE_SAID
    if not settings.switched_on(DIARIZE_VARIABLE) or _DIARIZE_BROKEN:
        return False
    if whisper_lib.diarize_token():
        return True
    if not _DIARIZE_SAID:
        _DIARIZE_SAID = True
        runlog.warn("commentaries are transcribed without their speakers: "
                    "set %s to tell them apart (docs/requirements.md), or %s"
                    "=off to say nothing"
                    % (whisper_lib.TOKEN_VARIABLE, DIARIZE_VARIABLE))
    return False


def whisper_plan(ram_root: str) -> whisper_lib.LazyPlan:
    """The plan a run's commentaries are transcribed on, settled when the
    first of them needs it, in ``ram_root``'s scratch."""
    return whisper_lib.LazyPlan(functools.partial(
        whisper_lib.init_whisper_model, str(runlog.cpu_count()), ram_root,
        runlog.log, diarize_mib()))


def diarize_mib() -> int:
    """The least each commentary transcription holds on the card whatever its
    whisper model, for :func:`whisper_lib.init_whisper_model`."""
    return whisper_lib.DIARIZE_VRAM_MIB if diarize() else 0


# A commentary named for the one person who speaks in it: "Commentary by film
# historian Jane Doe". Anything that may name more - "and", a list, "with", a
# group such as the cast - or names no one is not taken for one.
_ONE_PERSON = re.compile(
    r"^(?:audio\s+|feature\s+)?commentary\s+(?:by|from)\s+\S", re.I)
_SEVERAL = re.compile(
    r"\band\b|&|,|\+|/|\bwith\b|\bplus\b|\b(?:cast|crew|filmmakers|"
    r"team|members|panel|guests|friends|others|participants|writers|"
    r"producers|directors|actors|stars|critics|historians|scholars|experts|"
    r"editors|creators)\b", re.I)
# A commentary output's track number and name, after the film's own name.
_TRACK_NAME = re.compile(r"\.[0-9]+ (\S.*)$", re.S)


def _one_person(srt: str) -> bool:
    """Whether the commentary transcribed into ``srt`` is named for a single
    speaker (:data:`_ONE_PERSON`): its speakers are then not told apart."""
    found = _TRACK_NAME.search(_named_part(os.path.basename(srt)))
    if not found:
        return False
    name = found.group(1).strip()
    return bool(_ONE_PERSON.match(name)) and not _SEVERAL.search(name)


def _about(srt: str) -> str:
    """What a commentary is, as the speaker-naming model is told it: the
    film's folder, and the transcript's name - the film, the track's number
    and the commentary's own name."""
    folder = os.path.basename(os.path.dirname(os.path.abspath(srt)))
    return ("An audio commentary track of a film.\nFilm folder: %s\n"
            "Transcript file: %s" % (folder, os.path.basename(srt)))


def _transcribe_anywhere(mka: str, out_dir: str, whisper_srt: str,
                         whisper: Mapping, english: bool, task: str,
                         lang: str, srt: str, log,
                         speakers: bool) -> tuple[bool, bool, bool]:
    """One transcription, wherever it can be made: on the GPU in whisper's
    turn (:func:`whisper_lib.on_card`), then on the CPU. Whether the
    transcript is at ``whisper_srt``, whether it tells its speakers apart, and
    whether it is the CPU's for want of the GPU.

    A run that another program left too little memory for is made once more,
    in a turn of its own: that clears the card again and fits the run to what
    is free by then.

    The speakers are only told apart on the GPU (:func:`_speakers_here`): a
    run that fails there with them is made there again without them, and the
    CPU, should that fail too, makes it without them."""
    global _DIARIZE_BROKEN
    name = os.path.basename(srt)

    def attempt(plan: dict, diarize: bool) -> str:
        model = plan["model"] if english else plan["modelMulti"]
        return _whisper_attempt(mka, out_dir, whisper_srt, plan, model, task,
                                lang, diarize)

    if speakers or whisper_lib.engine() == "whisperx":
        # Before the GPU's turn: an install is no use of it.
        whisper_lib.ready_whisperx(log)
    ended = ""
    for again in (False, True):
        with whisper_lib.on_card(whisper, log) as plan:
            on_gpu = plan["device"] == "cuda"
            with_speakers = speakers and on_gpu
            ended = attempt(plan, with_speakers)
            if ended == "out-of-memory" and on_gpu and not again:
                log("WARNING: whisper ran out of GPU memory, trying once "
                    "more: {}".format(name))
                continue
            if ended != "made" and with_speakers:
                log("WARNING: telling the speakers apart failed, transcribing "
                    "without them: {}".format(name))
                failed, with_speakers = ended, False
                ended = attempt(plan, False)
                # Made without them where it failed with them, not for want of
                # memory: a token the model refuses fails every run alike, so
                # this process stops asking - the commentaries are worth more
                # than their speakers.
                if ended == "made" and failed == "failed":
                    _DIARIZE_BROKEN = True
        break
    if ended == "made" or not on_gpu:
        return (ended == "made", with_speakers,
                bool(plan.get(whisper_lib.FELL_BACK)))
    cpu = whisper_lib.on_the_cpu(plan)
    log("WARNING: whisper failed on the GPU, transcribing on the CPU instead "
        "({}): {}".format(cpu["model"] if english else cpu["modelMulti"],
                          name))
    return attempt(cpu, False) == "made", False, True


def _speakers_here(whisper: Mapping) -> bool:
    """Whether a commentary transcribed on the plan ``whisper`` tells its
    speakers apart: with :func:`diarize` on, and only on the GPU - on the CPU
    telling them apart takes longer than the commentary plays, hours a film,
    so there it is left out, which is said once."""
    global _DIARIZE_CPU_SAID
    if not diarize():
        return False
    if whisper.get("device") == "cuda":
        return True
    if not _DIARIZE_CPU_SAID:
        _DIARIZE_CPU_SAID = True
        runlog.warn("commentaries are transcribed without their speakers "
                    "on the CPU: telling them apart there takes longer than "
                    "the commentary plays")
    return False


def _whisper_attempt(mka: str, out_dir: str, whisper_srt: str, whisper: Mapping,
                     model: str, task: str, lang: str,
                     diarize: bool = False) -> str:
    """One whisper run of ``mka`` into ``out_dir`` on ``whisper``, the plan
    it was given its turn with: "made" when it left its transcript at
    ``whisper_srt``, "out-of-memory" when it failed for want of memory, "failed"
    otherwise. ``diarize`` tells the speakers apart (:func:`diarize`).

    What whisper prints is kept for the error log: its reason for a failure -
    a model the device could not load, say - goes to its standard output, not
    its standard error. ``--verbose False`` keeps the transcript itself out of
    that output."""
    # "Hello." is only handed to runs whose OUTPUT is English, where it
    # nudges whisper into punctuated output.
    argv = whisper_lib.command(
        [mka], out_dir, model=model, plan=whisper, output_format="srt",
        task=task, language=lang, cued=True, diarize=diarize, quiet=True,
        initial_prompt=("Hello." if task == "translate" or lang == "en"
                        else ""))
    skipped = "the commentary was not transcribed on the {}".format(
        "GPU" if whisper["device"] == "cuda" else "CPU")
    try:
        ran = toolcapture.watched(argv, tool="whisper", announce=False,
                                  skipped=skipped,
                                  stdin=subprocess.DEVNULL,
                                  stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT)
    except OSError:
        # a missing pipx is a failed run, logged as such
        return "failed"
    if ran.returncode != 0:
        output = getattr(ran, "stdout", None) or b""
        if isinstance(output, bytes):
            output = output.decode("utf-8", "replace")
        return ("out-of-memory" if any(
            errorlog.notable_key(line) == "out-of-memory"
            for line in output.splitlines()) else "failed")
    if os.path.isfile(whisper_srt):
        return "made"
    # An out-of-memory run exits 0 without a transcript.
    toolcapture.keep(argv, ran.returncode, getattr(ran, "stdout", None),
                     skipped=skipped, tool="whisper")
    return "out-of-memory"


def transcribe_commentary(record: str, whisper: Mapping,
                          max_sync_offset: str, quality: str, ram_root: str,
                          log) -> None:
    """One queued transcription - a worker entry point.

    ``record`` is a whole queue record whose five ``\\x1f`` separated fields are
    the mka extract, the finished-srt destination, the task (transcribe or
    translate), the language, and every srt queued for this same extract
    (``\\x1e`` separated). Runs the whisper run when the srt is not already
    there, aligns it, and frees the extract from RAM once every sibling is on
    disk.

    A GPU run that fails is run again on the CPU, and what the CPU made for
    want of the GPU is kept for the run's end to say
    (:func:`whisper_lib.note_fallback`).

    With :func:`diarize` on, every line of the transcript is put down to its
    speaker, named where :mod:`aispeakernames` can tell who it is - unless
    the commentary is named for one person (:func:`_one_person`); a
    transcript that cannot be made that way, or is made on the CPU, is made
    without them. Once synced, a transcript with more than one voice is
    written twice (:mod:`speakersubtitles`): an ``.ass`` beside the srt with
    each speaker's name above what they say, and the srt itself without the
    names.
    """
    fields = record.split("\x1f")
    mka, srt, task = fields[0], fields[1], fields[2]
    lang = fields[3] if len(fields) > 3 else ""
    siblings = fields[4] if len(fields) > 4 else ""

    if not os.path.isfile(srt):
        # Anything whose SOURCE is not English runs on the multilingual model,
        # which also covers the translations.
        english = task == "transcribe" and lang == "en"
        model = whisper["model"] if english else whisper["modelMulti"]
        if task == "translate":
            log("Translating commentary into English (from {}, {}): {}".format(
                lang, model, os.path.basename(srt)))
        else:
            log("Transcribing commentary ({}, {}): {}".format(
                lang, model, os.path.basename(srt)))

        # whisper names its output after the input file, so every run gets an
        # output directory of its own: the two runs of one extract would
        # otherwise overwrite each other.
        out_dir = tempfile.mkdtemp(prefix="whisper.", dir=ram_root)
        mka_name = os.path.basename(mka)
        whisper_srt = os.path.join(out_dir, _strip_last_ext(mka_name) + ".srt")
        speakers = _speakers_here(whisper)
        if speakers and _one_person(srt):
            log("  one speaker, by its name: transcribed without telling "
                "speakers apart")
            speakers = False
        try:
            made, speakers, fell_back = _transcribe_anywhere(
                mka, out_dir, whisper_srt, whisper, english, task, lang, srt,
                log, speakers)
            if made and fell_back:
                whisper_lib.note_fallback(ram_root, srt)
            called: dict = {}
            if speakers:
                called = aispeakernames.voices(whisper_srt, _about(srt),
                                               log=log)
            srt_dir = os.path.dirname(srt)
            if made and srt_dir:
                os.makedirs(srt_dir, exist_ok=True)
            if made:
                failure = safety.put_in_place(whisper_srt, srt)
                if failure:
                    raise OSError("%s could not be written: %s"
                                  % (srt, failure))
                time.sleep(SYNC_SETTLE_SECONDS)
                # A transcript that could not be synced is thrown out rather
                # than kept out of step: both ways of failing are the discard,
                # unless the refused fit says it is in step already.
                # Not by confidence, though, which needs a search wide enough
                # to have somewhere else to look: in a window of a few seconds
                # every offset is near the right one, and a transcript made
                # from this very audio scores no differently from another
                # commentary's.
                fit: dict = {}
                status = sync_subtitle(mka, srt, max_sync_offset,
                                       max_sync_offset,
                                       "yes" if quality == "confidence"
                                       else quality, fit)
                if status == 2 and abs(fit.get("offset", math.inf)
                                       ) <= IN_STEP_SECONDS:
                    log("  sync scored too low to trust, but its best fit is "
                        "only {:+.1f} s off: kept as whisper timed it: {}"
                        .format(fit["offset"], os.path.basename(srt)))
                    status = 0
                if status == 1:
                    log("WARNING: transcript sync failed, discarding: {}"
                        .format(os.path.basename(srt)))
                    os.remove(srt)
                elif status == 2:
                    log("WARNING: transcript sync rejected as low-quality, "
                        "discarding: {}".format(os.path.basename(srt)))
                    os.remove(srt)
                elif speakers:
                    # Labelled through the sync - it reads the audio, not
                    # the words - and only then written both ways.
                    speakersubtitles.write_speaker_copies(srt, called)
            else:
                log("WARNING: transcription failed: {}".format(
                    os.path.basename(srt)))
        finally:
            shutil.rmtree(out_dir, ignore_errors=True)

    # Free the extract from RAM as soon as no other queued run still needs it.
    # Whoever finishes last sees every sibling on disk; a run that failed leaves
    # its srt missing and its extract to the sweep.
    # An empty sibling list reads as zero fields, and zero fields pass the
    # check: the extract goes anyway.
    siblings_list = siblings.split("\x1e") if siblings else []
    if all(os.path.isfile(s) for s in siblings_list):
        # The last run of an extract frees it, and two runs of one extract can
        # finish at the same time: both see every sibling on disk, and the one
        # that loses the removal is not a failure but the extract already free.
        try:
            os.remove(mka)
        except OSError:
            pass


def _mkv_entries(top: str) -> list[str]:
    """Every entry under ``top`` whose name ends in "mkv", or that is a video
    the improve remux has still to write into Matroska, spelled from ``top``.

    In the filesystem's own order: each directory's entries in readdir order,
    and a subdirectory descended into where it stands rather than after its
    siblings. The pattern carries no dot - any name ending in "mkv" - and it
    is tested against directories too, not only the files.
    """
    return [entry.path for entry in treewalk.entries_below(top)
            if fnmatch.fnmatchcase(entry.name, "*mkv")
            or (plexnames.is_video_name(entry.name)
                and not entry.name.lower().endswith("mkv"))]


def _collect_orphans(file: str, names, comments, types, orphans: list) -> None:
    """Append stale numbered commentary transcripts for ``file`` to ``orphans``."""
    dir_name = os.path.dirname(file)
    movie_base = os.path.basename(_strip_last_ext(file))
    start = movie_base + " "
    commentary_numbers = {
        i - 1 for i in range(1, len(comments) + 1)
        if "audio" in types[i - 1] and (
            comments[i - 1] == "true"
            or languages.is_commentary_name(names[i - 1]))}
    try:
        entries = os.listdir(dir_name)
    except OSError:
        return
    for entry in entries:
        if not (entry.startswith(start)
                and entry.endswith(
                    (".opus",) + speakersubtitles.TRANSCRIPT_EXTENSIONS)):
            continue
        tail = _STALE_TAIL.match(entry[len(start):])
        if not tail or int(tail.group(1)) in commentary_numbers:
            continue
        orphans.append(os.path.join(dir_name, entry))


def _extract_commentary_audio(file: str, stream_index: int, mka: str,
                              track_log) -> bool:
    """Copy audio stream ``stream_index`` of ``file`` into ``mka`` under
    :func:`diskturn.turn`. Cleans up partial output on failure."""
    os.makedirs(os.path.dirname(mka), exist_ok=True)
    try:
        with diskturn.turn(file):
            made = toolcapture.watched(
                ["ffmpeg", "-y", "-loglevel", "error", "-nostats",
                 "-i", file, "-vn",
                 "-map", "0:a:{}".format(stream_index),
                 "-acodec", "copy", mka],
                label=os.path.basename(file),
                skipped="the commentary track could not be extracted",
                stdin=subprocess.DEVNULL)
        made_ok = made.returncode == 0
    except OSError:
        made_ok = False
    if not made_ok:
        track_log("WARNING: the extract failed - skipped")
        if os.path.exists(mka):
            os.remove(mka)
    return made_ok


def _plan_commentary_jobs(base: str, mka: str, spec: str, code: str,
                          track_log) -> list[tuple[str, int]]:
    """Build ``(record, size)`` queue items for one extracted commentary."""
    job_task: list[str] = []
    job_lang: list[str] = []
    job_srt: list[str] = []
    if code == "en":
        job_task.append("transcribe")
        job_lang.append(spec)
        job_srt.append(base + ".en.srt")
    else:
        if code:
            job_task.append("transcribe")
            job_lang.append(spec)
            job_srt.append("{}.{}.srt".format(base, code))
        job_task.append("translate")
        job_lang.append(spec)
        job_srt.append(base + ".en.srt")

    size = _size_of(mka)
    siblings = "\x1e".join(job_srt)
    track_log("queued to " + " and ".join(
        "transcribe ({})".format(job_lang[j])
        if job_task[j] == "transcribe"
        else "translate into English"
        for j in range(len(job_srt))))
    return [
        ("\x1f".join([mka, job_srt[j], job_task[j], job_lang[j], siblings]),
         size)
        for j in range(len(job_srt))
    ]


def _prepare_film_commentaries(
    index: int,
    count: int,
    file: str,
    *,
    directory: str,
    read_track_info,
    rename,
    audio_stream_index,
    ram_root: str,
    whisper: Mapping,
    log,
    discard_existing,
    same_commentary_name,
    orphans,
    unfixed,
):
    """Extract and yield transcription queue items for every commentary track
    in a single film ``file``."""
    log(runlog.film_header(index, count, ".", file))
    if not (os.path.basename(file).endswith(".mkv")
            or plexnames.is_video_name(os.path.basename(file))):
        log("  WARNING: no dot before the extension in its name - "
            "left untranscribed")
        if unfixed is not None:
            unfixed.append(file)
        return

    any_commentary = False
    (names, _codecs, _channels, comments, types, langs) = read_track_info(file)
    commentary_names = [
        rename(_display_name(n).replace("/", "").replace("&", "and"))
        for n, c, t in zip(names, comments, types, strict=True)
        if "audio" in t and (c == "true" or languages.is_commentary_name(n))]

    if orphans is not None:
        _collect_orphans(file, names, comments, types, orphans)

    real_dir = os.path.realpath(directory)
    file_stem = _strip_last_ext(file)
    for i in range(1, len(comments) + 1):
        comment = comments[i - 1]
        type_ = types[i - 1]
        if "audio" not in type_:
            continue
        if comment != "true" and not languages.is_commentary_name(names[i - 1]):
            continue
        any_commentary = True

        def track_log(line, track=i - 1):
            log("  track {}: {}".format(track, line))

        name = rename(_display_name(names[i - 1]).replace("/", "").replace("&", "and"))
        prefix = commentary_prefix(file_stem, i - 1)
        base = commentary_stem(file_stem, i - 1, name)
        # Keep both halves - os.path.join would drop ram_root at an absolute path.
        mka = "{}/{}/{}.mka".format(
            ram_root, real_dir, base[2:] if base.startswith("./") else base)

        existing = _has_existing_output(prefix)
        if not existing and same_commentary_name is not None:
            existing = _renumber_stale_transcripts(
                file_stem, i - 1, name, commentary_names,
                same_commentary_name, log)
        if existing:
            if discard_existing is None or not discard_existing(prefix, file):
                track_log("already transcribed")
                continue
            track_log("transcript too small to be the real one - "
                      "discarded, transcribing again")
            _remove_sidecars(prefix)

        track_log('extracting "{}"'.format(name))
        if not _extract_commentary_audio(file, audio_stream_index(i, types),
                                         mka, track_log):
            continue

        spec, code = commentary_language(name, langs[i - 1], mka,
                                         ram_root, whisper, track_log)
        if not spec:
            track_log("WARNING: could not tell its language - taken as English")
            spec, code = "en", "en"

        yield from _plan_commentary_jobs(base, mka, spec, code, track_log)

    if not any_commentary:
        log("  no commentary track")


def export_commentary(directory: str, read_track_info, is_bonus_folder,
                      rename, audio_stream_index, ram_root: str,
                      whisper: Mapping, log, drain_queue,
                      max_sync_offset: str, quality: str,
                      discard_existing=None, same_commentary_name=None,
                      orphans=None, unfixed=None, film_queued=None,
                      lane: str = "") -> None:
    """Extract every commentary, and hand the queue to the drain to run.

    ``read_track_info`` is the caller's track reader, returning the six
    per-track arrays for a movie;
    ``is_bonus_folder``, ``rename`` and ``audio_stream_index`` the caller's
    helpers. ``drain_queue`` is handed the queue itself - the generator below -
    and runs it: the walk prepares one commentary at a time - the resume check,
    the extract, the language, the wanted subtitles - and yields ``(record,
    size)`` for every transcription it queues, the size being the extract the
    transcription runs on, so the queue it is fed can keep the longest of them
    to the end. The preparation is a job of its own and runs beside the
    transcription rather than in front of it, which is why the queue is a
    producer and not a list. ``discard_existing``, when given, is the caller's
    verdict on a track that already has an output: True discards the sidecar
    and transcribes for real, and absent an existing output is the resume that
    skips the track. ``same_commentary_name``, when given, is the caller's rule
    for whether a name names a commentary, and it is what lets a transcript an
    older run numbered for a track that no longer stands where it numbered it
    be renumbered to the track's own number rather than transcribed a second
    time. ``orphans``, when given, is a list the walk fills with a transcript
    that names a track the film no longer numbers a commentary for; the -a run
    is the one that hands it one, so it can leave the list in a file.
    ``unfixed``, when given, is a list the walk fills with a movie whose name
    carries no dot before its extension: the film's stem cannot be read off a
    name like that, and a transcript written from it would land without a
    directory, so the film is left untranscribed and handed over to be
    reported. ``film_queued``, when given, is called with each film's absolute
    path once every transcription of it has been yielded - or once it is known
    to have none - which is what lets a caller tell the film whose transcripts
    are all queued from the film the walk is still on. ``lane`` names the walk
    when it runs beside other work: each film's lines then carry the film (see
    `medialib/lib/console.py`).
    Everything else is this run's own: the queue spans every movie and every
    language wanted, so the workers stay busy to the last record.
    """
    prev_cwd = os.getcwd()
    try:
        os.chdir(directory)
    except OSError:
        return

    def films():
        for file in _mkv_entries("."):
            # a commentary is a film's, so bonus material is passed over
            if is_bonus_folder(os.path.dirname(file)):
                continue
            # and so is the "(old)" copy an improved remux kept: its commentary
            # is the same audio as its living sibling's, already being
            # transcribed.
            if plexnames.is_kept_copy(file):
                continue
            if os.path.isfile(file):
                yield file

    def prepare():
        # by name, folder by folder, so the films are counted in an order
        # that can be followed
        found = sorted(films(), key=lambda file: file.split("/"))
        for index, file in enumerate(found, start=1):
            with console.about(os.path.abspath(file), lane):
                yield from _prepare_film_commentaries(
                    index, len(found), file,
                    directory=directory, read_track_info=read_track_info,
                    rename=rename, audio_stream_index=audio_stream_index,
                    ram_root=ram_root, whisper=whisper, log=log,
                    discard_existing=discard_existing,
                    same_commentary_name=same_commentary_name,
                    orphans=orphans, unfixed=unfixed)
            if film_queued is not None:
                film_queued(os.path.abspath(file))

    # Not in a finally: when the drain raises, the producer thread and the
    # workers may still be running under this cwd and on these extracts.
    drain_queue(prepare())

    # Extracts whose transcription never finished are left behind by the
    # workers, so sweep tmpfs clean here and restore the caller's cwd.
    for dirpath, _dirnames, filenames in os.walk(ram_root):
        for fn in filenames:
            if fn.endswith(".mka"):
                os.remove(os.path.join(dirpath, fn))
    try:
        os.chdir(prev_cwd)
    except OSError:
        pass
