"""What the ingest commands do before and after their phases: resolving the
folders, settling which optional tools there are and warning about those that
are not, and the lines of the recap. Shared by ``ingest-movies``,
``ingest-series`` and the single-phase commands.
"""

from __future__ import annotations

import os
import subprocess
import sys

from medialib.cli import ingest_movies as rules
from medialib.cli.ingest_movies import log
from medialib.lib import (
    aicommentary,
    aisubtitleads,
    clioptions,
    commentarytranscription,
    modelmeter,
    safety,
    subtitleads,
    subtitlefiles,
    subtitleocr,
    tooldeps,
)

# The phases named at more than one place.
JUNK_PHASE = "cleaning up junk files"
CONFORM_PHASE = "conforming mangled movie names to their folders'"
TAGGING_PHASE = "tagging movies with IMDb ids (Plex/Jellyfin naming)"
TITLE_PHASE = "setting mkv titles to the new names"
TRANSCRIBE_PHASE = "extracting and transcribing commentary tracks"
DOWNLOAD_PHASE = "downloading missing subtitles"
NAMING_PHASE = "naming numbered commentary tracks"
CHAPTERS_PHASE = "looking up chapters for films without named ones"

# What the subtitle and commentary phases lack without ffsubsync.
NO_SUBTITLE_TOOLS = "no ffsubsync/pipx, see the warning at startup"

# A commentary transcript of a film running M minutes weighs on the order of a
# kilobyte per minute - the words a commentator speaks are proportional to the
# film's length. A sidecar that comes in under half of that is the transcript a
# version of the script wrote before it could tell a commentary's language, which
# forced a non-English commentary through the English model and came back almost
# empty. Below it, a -a run discards the sidecar and re-transcribes.
MIN_COMMENTARY_KB_PER_MINUTE = 0.5


def has_tool(name: str) -> bool:
    import shutil
    return shutil.which(name) is not None


def write_subtitle_list(listing: str, root: str, verdicts: dict,
                         write: bool) -> None:
    """The subtitles of one folder found out of step, and the ones that could
    not be tested, one path per line under a heading each. A folder with none
    of either leaves no list - and removes the one an earlier run left, which
    would otherwise read as still standing."""
    out, untested = verdicts["discarded"], verdicts["untested"]
    if not out and not untested:
        try:
            os.remove(listing)
        except OSError:
            pass
        return
    with open(listing, "w", encoding="utf-8") as handle:
        if out:
            handle.write("# Out of step with their film - %s:\n"
                         % ("thrown out" if write else "would be thrown out"))
            for srt in out:
                handle.write(srt + "\n")
        if untested:
            handle.write("# Could not be tested - left alone:\n")
            for srt in untested:
                handle.write(srt + "\n")
    # Only the heading or headings the list actually has.
    if out and untested:
        what = "%d subtitle(s) in \"%s\" out of step and %d untested" % (
            len(out), root, len(untested))
    elif out:
        what = '%d subtitle(s) in "%s" out of step' % (len(out), root)
    else:
        what = '%d subtitle(s) in "%s" untested' % (len(untested), root)
    log('%s - listed in "%s"' % (what, listing))


def sidecar_too_small(prefix, movie: str, durations: dict) -> bool:
    """Whether the commentary sidecar already beside the film is too small to be
    its real transcript.

    The size is judged against the film's length: a real transcript runs to the
    order of a kilobyte per minute, so a sidecar under half a kilobyte per
    minute is the one an older run wrote forcing a non-English commentary
    through the English model. The .srt files are the only thing this phase
    writes, and their TOTAL is what is measured - a healthy supported-language
    commentary is two of them, and their sum clears the bar either way. A film
    whose length cannot be read is left alone: an existing transcript is not
    thrown away over a figure that is not there.
    """
    seconds = durations.get(movie)
    if seconds is None:
        seconds = rules._duration_of(movie)
        durations[movie] = seconds
    minutes = seconds / 60.0
    if minutes <= 0:
        return False
    directory, start = commentarytranscription.split_prefixes(prefix)
    try:
        names = os.listdir(directory)
    except OSError:
        return False
    total = 0
    found = False
    for name in names:
        if name.startswith(start) and name.endswith(".srt"):
            found = True
            try:
                total += os.path.getsize(os.path.join(directory, name))
            except OSError:
                pass
    if not found:
        return False
    return (total / 1024.0) < MIN_COMMENTARY_KB_PER_MINUTE * minutes


def report_commentary_judge_usage(usage: modelmeter.Usage) -> None:
    """The language model's account over the run for judging ambiguous audio
    tracks: only where it judged more than one, since one track's line already
    said it all."""
    if len(usage.spans.all()) > 1:
        log("Model time over the run (commentary judgement):\n    %s"
            % usage.line(aicommentary.PURPOSE))


def report_ocr_usage(usage: modelmeter.Usage) -> None:
    """The vision model's account over the run, the way generate-chapters
    closes a run of several files: only where it read more than one
    subtitle, since one subtitle's line already said it all."""
    if len(usage.spans.all()) > 1:
        log("Model time over the run (subtitle OCR):\n    %s" % usage.line("ocr"))


def report_subtitle_ads_usage(meter_file: str) -> None:
    """The subtitle-advert model's account over the run, when it was asked."""
    spans, tally = modelmeter.gathered(meter_file)
    if tally.requests:
        log("Model time over the run (subtitle adverts):\n    %s"
            % modelmeter.rate_line(aisubtitleads.PURPOSE, spans.seconds, tally))


def report_unsure_commentaries(lines: list) -> None:
    """The audio tracks that may be a commentary but were left as they are,
    named on stderr at the end of a full ingest, beside the other things a
    person has to look at. An empty list prints nothing."""
    if not lines:
        return
    sys.stderr.write(
        "\nMaybe a commentary, left unflagged: only one of the two signals\n"
        "said so. Listen, and flag the track by hand if it is one.\n")
    for line in lines:
        sys.stderr.write("  " + line + "\n")


def resolve_roots(declaration, arguments: list):
    """Every folder given, checked and named before any of them is touched - so
    a typo in the third of five is found now rather than after the first two
    have been ingested.

    Returns (roots, names), or (None, None) once it has written the refusal.
    The name is what a folder's lists are called after, so the same folder named
    twice is one folder, and two folders of the same name are a refusal: their
    lists would be written to one path and the second would silently replace the
    first.
    """
    roots: list = []
    names: list = []
    for argument in arguments:
        if not os.path.isdir(argument):
            clioptions.refuse_missing_dir(declaration, argument)
            return None, None
        absolute = os.path.realpath(argument)
        if absolute in roots:
            log('Ignoring "%s": that folder is already in this run' % argument)
            continue
        name = os.path.basename(absolute)
        name = capitalise(name) if name not in ("", "/") else "root"
        if name in names:
            safety.refuse(
                'two of the folders given are both named "%s":\n'
                "  %s\n  %s\n"
                "Their lists would be written to one file, and the second would "
                "replace the\nfirst. Rename one, or tag them in separate runs "
                "from separate folders.\nNothing was changed."
                % (name, roots[names.index(name)], absolute), kind="usage")
            return None, None
        roots.append(absolute)
        names.append(name)
    return roots, names


def settle_subtitle_work(commentary_only: bool = False) -> bool:
    """The subtitle work is all-or-nothing, and that is not the same as optional.

    Neither source of subtitles is worth muxing in unaligned: a downloaded one is
    usually cut for a different release, and a whisper transcript is only as
    trustworthy as the alignment that proves it matches the audio. ffsubsync is
    what decides that and pipx is what runs the two producers, so missing either,
    the choice is between muxing subtitles nobody checked and not producing them
    at all - and both phases are skipped together, said once here rather than as
    a surprise per movie.

    ``commentary_only`` is the -a run, which has the transcription and nothing
    else: the warning names only what that run loses, and does not promise the
    rest of a full ingest it is not going to do.
    """
    if tooldeps.preflight_skipped():
        return True
    missing = [name for name in ("ffsubsync", "pipx") if not has_tool(name)]
    if not missing:
        return True
    if commentary_only:
        log("WARNING: %s not installed - skipping commentary transcription."
            % " ".join(missing))
        log("         Only ffsubsync can prove a transcript is in step with "
            "the audio, and an unverified subtitle")
        log("         track is worse than none.")
    else:
        log("WARNING: %s not installed - skipping subtitle downloading AND "
            "commentary transcription for this run." % " ".join(missing))
        log("         Both produce a subtitle that only ffsubsync can prove is "
            "in step with the audio, and an unverified")
        log("         subtitle track is worse than none. Everything else "
            "(naming, tags, lossless transcoding, Dolby Vision, remuxing) runs.")
    # Only the step that is missing: a host with pipx already on it has no use
    # for the apt line, and one with ffsubsync already installed for the other.
    if missing == ["pipx"]:
        steps = "apt install pipx"
    elif missing == ["ffsubsync"]:
        steps = "pipx install ffsubsync"
    else:
        steps = "apt install pipx, then pipx install ffsubsync"
    log("         To enable %s: %s." % ("it" if commentary_only else "them",
                                        steps))
    return False


def warn_without_subcleaner() -> None:
    """Said once at the start: without subcleaner a subtitle keeps the adverts
    it came with, and the run goes on."""
    if tooldeps.preflight_skipped() or subtitleads.available():
        return
    log("WARNING: subcleaner not installed - subtitles keep the adverts they "
        "came with.")
    log("         To enable it: %s."
        % tooldeps.tool_note(subtitleads.TOOL).split("|", 1)[1])


def warn_without_seconv() -> None:
    """Said once at the start: without seconv a film's picture subtitles stay
    pictures, and the run goes on."""
    if tooldeps.preflight_skipped() or subtitleocr.available():
        return
    log("WARNING: seconv not installed - picture subtitles are not read into "
        "text.")
    log("         To enable it: %s."
        % tooldeps.tool_note(subtitleocr.TOOL).split("|", 1)[1])


def tool_help(name: str) -> str:
    """A tool's help page, or "" if it will not print one."""
    try:
        done = subprocess.run([name, "--help"], stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True)
    except OSError:
        return ""
    return done.stdout or ""


def settle_ffsubsync_quality(judged: str = "a downloaded subtitle",
                              say_unchecked: bool = True) -> str:
    """Which check this ffsubsync can make of an alignment: "confidence" when
    the confidence helper can watch it (and it knows
    ``--skip-sync-on-low-quality``), "yes" when it knows only the flag, "no"
    when it knows neither - see :func:`subtitlefiles.sync_subtitle`.

    Probed once here rather than per subtitle: an older ffsubsync handed an
    option it does not know fails argparse and exits non-zero, which BOTH sync
    call sites would read as a failed sync and answer by discarding a perfectly
    good subtitle. Captured whole rather than piped into a matcher, because a
    matcher that stops at its first hit can SIGPIPE the tool and turn a yes into
    a no.

    ``judged`` is what the run puts to the confidence test, for the warning a
    confidence-blind ffsubsync gets - and "" for a run that puts nothing to
    it, which is told nothing. ``say_unchecked`` False is for the caller that
    refuses the run over a "no" in words of its own.
    """
    if not has_tool("ffsubsync"):
        return "no"
    if "--skip-sync-on-low-quality" not in (tool_help("ffsubsync") or ""):
        if say_unchecked:
            log("WARNING: this ffsubsync has no --skip-sync-on-low-quality, "
                "so a bad alignment gets applied instead of rejected - "
                "upgrade ffsubsync to enable the check")
        return "no"
    if subtitlefiles.can_measure_confidence():
        return "confidence"
    if judged:
        log("WARNING: this ffsubsync cannot be asked how sure an alignment "
            "is, so %s is believed only within %ss of where it started - "
            "which throws out right subtitles found further off, and keeps "
            "wrong ones that land close"
            % (judged, rules.MAX_SYNC_QUALITY_OFFSET))
    return "yes"


def capitalise(text: str) -> str:
    """The first character upper-cased, the rest untouched."""
    return text[:1].upper() + text[1:]
