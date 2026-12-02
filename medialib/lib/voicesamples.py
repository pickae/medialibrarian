"""The voice sample the narration engine clones from: made ready from what -V
was given, then picked for each book by the book's language.

-V names one recording or a folder of them. In a folder each sample is named
after the language it speaks (deu.wav, german.m4a, or "default" for the
fallback), and each is rewritten once into what cloning wants: mono, at the
model's rate, in its codec. A recording longer than a sample should be is cut
to a stretch of speech near its middle rather than to whatever silence sits
there. The map from language to sample is left in the run's environment
(narrationVoiceMap), where :func:`voice_sample_for` reads it for every book.
"""

import os
import re
import shutil
import stat
import subprocess

from medialib.lib import runcontext, toolcapture
from medialib.lib.booklanguage import book_language_code
from medialib.lib.booknarration import _media_duration
from medialib.lib.enums import lower_extension_of, shell_lower
from medialib.lib.formatting import awk_gt, awk_number, fmt_clock
from medialib.lib.narrationenv import _config, _noop, _run

__all__ = [
    "voice_sample_window",
    "prepare_voice_sample",
    "voice_sample_language",
    "prepare_voice_samples",
    "voice_sample_for",
]

# --- the voice sample -----------------------------------------------------------


def voice_sample_window(src, duration):
    """Print "<start> <length>" (seconds) of the slice to take out of an
    over-long voice sample: a stretch of speech near the middle, of at most
    voiceSampleSeconds. Returns the string, or "" when nothing could be worked
    out."""
    duration_number = awk_number(duration)
    search_seconds = awk_number(_config("voiceSampleSearchSeconds"))
    # start = d / 2 - s / 2, clamped at 0, to three decimals.
    start = duration_number / 2 - search_seconds / 2
    if start < 0:
        start = 0
    search_start = "%.3f" % start
    # len = s, clamped so the window does not run past the end of the file,
    # against the RAW duration: a duration that does not look like a number is
    # compared as TEXT against the window's own length, so an unreadable file is
    # not clamped to nothing - the whole search window is probed, which is what
    # the arm above has already decided to do.
    length = search_seconds
    if awk_gt(awk_number(search_start) + length, duration):
        length = duration_number - awk_number(search_start)
    search_length = "%.3f" % length

    noise = _config("voiceSilenceNoise")
    min_dur = _config("voiceSilenceMinDur")
    proc = _run(["ffmpeg", "-nostdin", "-hide_banner", "-copyts",
                 "-ss", search_start, "-t", search_length, "-i", src,
                 "-af", "silencedetect=noise=%s:d=%s" % (noise, min_dur),
                 "-f", "null", "-"],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    silence_text = ""
    if proc is not None:
        silence_text = proc.stdout.decode("utf-8", "replace")

    return _select_window(silence_text, search_start, search_length)


def _select_window(silence_text, search_start, search_length):
    """The window selection over the silence lines the silencedetect probe
    printed: the gaps, the stretches between the long ones, the best stretch,
    and the edges nudged out of any short pause."""
    win_start = awk_number(search_start)
    win_len = awk_number(search_length)
    want = awk_number(_config("voiceSampleSeconds"))
    min_want = awk_number(_config("voiceSampleMinSeconds"))
    max_gap = awk_number(_config("voiceSampleMaxGap"))

    starts = []
    ends = []
    for line in silence_text.split("\n"):
        fields = line.split()
        for index, field in enumerate(fields):
            if field == "silence_start:" and index + 1 < len(fields):
                starts.append(awk_number(fields[index + 1]))
            if field == "silence_end:" and index + 1 < len(fields):
                ends.append(awk_number(fields[index + 1]))

    win_end = win_start + win_len
    middle = win_start + win_len / 2
    pairs = min(len(starts), len(ends))

    # Every gap, in order, and which of them are long enough to end a stretch.
    cursor = win_start
    gap_start = []
    gap_end = []
    for i in range(pairs):
        if starts[i] < cursor:
            continue
        gap_start.append(starts[i])
        gap_end.append(ends[i])
        cursor = ends[i]
    gaps = len(gap_start)

    # The stretches: what lies between the LONG gaps.
    stretch_start = []
    stretch_end = []
    cursor = win_start
    for i in range(gaps):
        if gap_end[i] - gap_start[i] <= max_gap:
            continue
        if gap_start[i] > cursor:
            stretch_start.append(cursor)
            stretch_end.append(gap_start[i])
        cursor = gap_end[i]
    if cursor < win_end:
        stretch_start.append(cursor)
        stretch_end.append(win_end)
    stretches = len(stretch_start)

    best_start = None
    best_len = 0.0
    best_distance = 0.0
    for i in range(stretches):
        length = stretch_end[i] - stretch_start[i]
        if length < min_want:
            continue
        distance = (stretch_start[i] + length / 2) - middle
        if distance < 0:
            distance = -distance
        usable = length >= want
        best_usable = best_len >= want
        if (best_start is None
                or (usable and not best_usable)
                or (usable == best_usable
                    and (distance < best_distance if usable else length > best_len))):
            best_start = stretch_start[i]
            best_len = length
            best_distance = distance

    if best_start is None:
        best_start = win_start
        best_len = win_len
    take = best_len if best_len < want else want
    # Centred in the stretch it is cut from.
    start = best_start + (best_len - take) / 2
    stop = start + take

    # Both edges out of a pause.
    nudged_start = start
    nudged_stop = stop
    for i in range(gaps):
        if gap_start[i] < nudged_start < gap_end[i]:
            nudged_start = gap_end[i]
        if gap_start[i] < nudged_stop < gap_end[i]:
            nudged_stop = gap_start[i]
    if nudged_stop - nudged_start >= min_want:
        start = nudged_start
        take = nudged_stop - nudged_start

    return "%.3f %.3f" % (start, take)


def _probe_codec(src):
    """The file's first audio codec name, or "" when there is none."""
    proc = _run(["ffprobe", "-v", "quiet", "-select_streams", "a:0",
                 "-show_entries", "stream=codec_name", "-of",
                 "default=nk=1:nw=1", src],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    if proc is None:
        return ""
    lines = proc.stdout.decode("utf-8", "replace").split("\n")
    return lines[0] if lines else ""


def prepare_voice_sample(src, scratch_dir, log=None):
    """The voice sample to hand to the narration: the file itself when it is
    already what cloning wants, or a rewritten one in <scratch_dir>. Returns the
    path, or None for a file no audio could be read from at all."""
    if log is None:
        log = _noop
    if not os.path.isfile(src):
        return None

    duration = _media_duration(src)
    codec = _probe_codec(src)
    if not codec:
        return None
    extension = lower_extension_of(src)

    cut_args = []
    # A duration that does not LOOK like a number is compared as text - and an
    # unreadable file ("N/A", or a probe that printed a word and failed) reads
    # as OVER-LONG rather than as empty.
    if awk_gt(duration, _config("voiceSampleMaxSeconds")):
        window = voice_sample_window(src, duration)
        parts = window.split()
        if len(parts) == 2 and parts[0] and parts[1]:
            start, take = parts
            # Named, because a folder of samples says this once per sample.
            log('Voice sample "%s" is %s long: taking %s of speech from %s'
                % (os.path.basename(src), fmt_clock(duration), fmt_clock(take),
                   fmt_clock(start)))
            cut_args = ["-ss", start, "-t", take]
    elif extension == "wav" and codec == _config("voiceSampleCodec"):
        return src

    sample = os.path.join(scratch_dir, "voiceSample.wav")
    rate = _config("voiceSampleRate")
    codec = _config("voiceSampleCodec")
    if not toolcapture.run(["ffmpeg", "-y", "-nostdin", "-hide_banner",
                            *toolcapture.ffmpeg_loglevel()] + cut_args
                           + ["-i", src, "-map", "0:a:0", "-ac", "1",
                              "-ar", rate, "-c:a", codec, sample],
                           os.path.basename(src),
                           warning='voice sample "%s" could not be made '
                                   'ready' % os.path.basename(src)).ok:
        return None
    if not os.path.isfile(sample) or os.path.getsize(sample) == 0:
        return None
    return sample


def voice_sample_language(path):
    """The ISO 639-3 code a sample file names, "-" when it names one of the
    fallback names, or "" when it names neither."""
    base = path.rpartition("/")[2]
    dot = base.rfind(".")
    stem = base[:dot] if dot >= 0 else base
    if not stem:
        return ""

    stem_lower = shell_lower(stem)
    for candidate in _config("narrationVoiceFallbackNames").split():
        if stem_lower == candidate:
            return "-"

    code = book_language_code(stem)
    if code:
        return code

    # The parts, from the back: "voice sample de" says "de" louder than "voice".
    for token in reversed(re.split(r"[ \t._-]", stem)):
        if not token:
            continue
        code = book_language_code(token)
        if code:
            return code
    return ""


def prepare_voice_samples(given, scratch_dir, log=None):
    """The voice map for what -V was given, having prepared every sample in it
    exactly once. Returns the map (one "<code><TAB><path>" per line, no trailing
    newline), or None when nothing usable came out of it at all."""
    if log is None:
        log = _noop
    voices_dir = os.path.join(scratch_dir, "voices")
    map_lines = []

    if os.path.isfile(given):
        fallback_dir = os.path.join(voices_dir, "fallback")
        try:
            os.makedirs(fallback_dir, exist_ok=True)
        except OSError:
            return None
        prepared = prepare_voice_sample(given, fallback_dir, log)
        if prepared is None:
            return None
        if not prepared.startswith(fallback_dir + os.sep):
            target = os.path.join(fallback_dir, "voiceSample.wav")
            try:
                shutil.copyfile(prepared, target)
            except OSError:
                return None
            prepared = target
        return "-\t" + prepared

    if not os.path.isdir(given):
        return None

    # Every file directly in the directory, in sorted order.
    try:
        names = []
        for name in os.listdir(given):
            try:
                info = os.lstat(os.path.join(given, name))
            except OSError:
                continue
            if stat.S_ISREG(info.st_mode):
                names.append(name)
        names.sort()
    except OSError:
        return None
    seen = set()
    for name in names:
        file = os.path.join(given, name)
        language = voice_sample_language(file)
        if not language:
            log('Voice sample "%s" names no language - ignored. Name it after the'
                % name)
            log("         language it speaks (deu.wav, german.m4a, de.mp3), or "
                '"default".')
            continue
        if language in seen:
            log('Voice sample "%s" is a second sample for the same voice - '
                'ignored.' % name)
            continue
        lang_dir = os.path.join(voices_dir, language)
        try:
            os.makedirs(lang_dir, exist_ok=True)
        except OSError:
            continue
        prepared = prepare_voice_sample(file, lang_dir, log)
        if prepared is None:
            log('No audio could be read from the voice sample "%s" - ignored.'
                % name)
            shutil.rmtree(lang_dir, ignore_errors=True)
            continue
        if not prepared.startswith(lang_dir + os.sep):
            target = os.path.join(lang_dir, "voiceSample.wav")
            try:
                shutil.copyfile(prepared, target)
            except OSError:
                continue
            prepared = target
        seen.add(language)
        map_lines.append(language + "\t" + prepared)

    if not map_lines:
        return None
    return "\n".join(map_lines)


def voice_sample_for(language=None):
    """The sample to clone for a book in that language: its own if there is one,
    else the fallback, else nothing at all."""
    voice_map = runcontext.get("narrationVoiceMap", "")
    if not voice_map:
        return ""
    fallback = ""
    want = language or ""
    for line in voice_map.split("\n"):
        parts = line.split("\t", 1)
        if len(parts) < 2:
            continue
        code, path = parts
        if not path:
            continue
        if code == "-":
            fallback = path
        elif want and code == want:
            return path
    return fallback
