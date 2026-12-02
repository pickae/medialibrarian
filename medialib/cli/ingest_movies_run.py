"""ingest-movies's run: the phase sequence, and the improved-copy remux.

The decisions - which track is kept, dropped or swapped, which folder is bonus
material, what a name cleans to - are `medialib/cli/ingest_movies.py`. This is
what those decisions are carried out by, and it is separate for the same reason
the census is: the rules are worth reading on their own, and the run around them
is mostly plumbing.
"""

import contextlib
import dataclasses
import functools
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable

from medialib import commands
from medialib.cli import convert_video_chapters as chapterwork
from medialib.cli import ingest_movies as rules
from medialib.cli import ingest_movies_carry as carryphase
from medialib.cli import ingest_movies_convert as convertphase
from medialib.cli import ingest_movies_lanes as lanes
from medialib.cli import ingest_movies_plex as plexphase
from medialib.cli.ingest_movies import log
from medialib.lib import (
    aibonuscategory,
    aicommentary,
    aicommentarynames,
    aieditions,
    aifilmyear,
    ailistproposals,
    aisubtitleads,
    aitmdb,
    chapterdb,
    cleannamesindividually,
    clioptions,
    commentarydetection,
    commentarynames,
    commentarytranscription,
    console,
    diskturn,
    dolbyvision,
    donelog,
    durationcheck,
    dvdcompare,
    enums,
    errorlog,
    ffmpegselect,
    filmrecord,
    fixedpoint,
    gputurn,
    imdbdata,
    keepparts,
    languages,
    llmroster,
    modelmeter,
    overwrite,
    pendingedits,
    plexnames,
    ramscratch,
    research,
    runcontext,
    runlog,
    safety,
    seriesfolders,
    settings,
    statusline,
    subtitleads,
    subtitlefiles,
    subtitleocr,
    subtitletracks,
    tmdbclient,
    tmdbidentify,
    tmdblookup,
    tmdbworklists,
    toolcapture,
    tooldeps,
    treewalk,
    workerpool,
)

# One job wants about four cores: audio work is I/O bound long before it is CPU
# bound.
CORES_PER_JOB = 4

# How far the name cleaning is repeated before it is called stable. Some changes
# around parentheses induce new double spaces, so a pass can create work for the
# next; the cap is only there so a rule that oscillates cannot loop forever.
MAX_RENAME_PASSES = 10

# A commentary transcript of a film running M minutes weighs on the order of a
# kilobyte per minute - the words a commentator speaks are proportional to the
# film's length. A sidecar that comes in under half of that is the transcript a
# version of the script wrote before it could tell a commentary's language, which
# forced a non-English commentary through the English model and came back almost
# empty. Below it, a -a run discards the sidecar and re-transcribes.
MIN_COMMENTARY_KB_PER_MINUTE = 0.5


class Run:
    """One run's settings, and the work its jobs do."""

    # Declared, not defaulted: the settings dict supplies every one, so a name
    # it does not carry is still an AttributeError at the read.
    script_dir: str
    ram_root: str
    skips: safety.RunSkipLog
    fragments_file: str
    whisper: dict
    # What settling ``whisper`` said, still to be printed: held back until
    # there is a commentary to transcribe, and empty once it has been.
    whisper_said: list
    ffsubsync_quality: str
    long_names: tmdblookup.LongNames
    unfixed_movies: list
    # The audio tracks that might be a commentary the file does not call one,
    # but were not sure enough to be flagged: one line each, for the recap.
    unsure_commentaries: list
    # Where the disks' turns are shared with the workers (see diskturn), and
    # the RAM a remux leaves free for other writers into the scratch. Both are
    # read with a default: a Run made for one phase has neither.
    disk_turns: str
    scratch_headroom: int
    # Which film each folder of the root being ingested is, before the tagging
    # names them: what the remux reads a film's original language off. Read
    # with a default too: a Run made for one phase has none.
    film_tags: lanes.FilmTags | None
    # The local IMDb lists' database (imdbdata.prepare), or "": what both the
    # dry run behind film_tags and the tagging ask for a title TMDb's search
    # cannot reach, a misspelt one above all. Read with a default too.
    imdb: str
    # What each film takes from its copy in the Plex library, looked up while
    # the run does its first phases. Read with a default too.
    carry: carryphase.LibraryCarry | None
    # What the vision model reading picture subtitles was asked over the run
    # (subtitleocr.Usage). Read with a default too.
    ocr_usage: subtitleocr.Usage | None
    # What the language model judging ambiguous audio tracks was asked over
    # the run (aicommentary.Usage). Read with a default too.
    commentary_judge_usage: aicommentary.Usage | None
    # What the commentary-naming model was asked over the run
    # (aicommentarynames.Usage). Read with a default too.
    commentary_names_usage: aicommentarynames.Usage | None

    def __init__(self, **settings) -> None:
        self.__dict__.update(settings)

    # --- the improved copy ----------------------------------------------------

    def improve_main_movie(self, movie: str) -> None:
        """Remux ONE main movie into an improved copy, keeping the original
        beside it as "<name> - old.mkv" - so nothing is ever lost and a second
        run is a no-op, the "(old)" sibling being what makes the folder skip
        itself. A film that is not Matroska yet is written into Matroska by
        this same copy, its original kept under its own extension
        ("<name> - old.mp4").

        The film's converted lossless tracks wait in RAM for this one remux
        and are let go after it, whatever came of it: the improved copy is the
        only place they are ever written to disk."""
        try:
            self._improve_main_movie(movie)
        finally:
            rules.forget_lossless(self.ram_root, movie)

    def _improve_main_movie(self, movie: str) -> None:
        # The heading is held back until there is something to put under it,
        # so a film that needs nothing done is one line rather than two naming
        # it twice.
        headed: list[bool] = []

        def heading() -> None:
            if not headed:
                log("Improving main movie: " + movie)
                headed.append(True)

        def say(line: str) -> None:
            heading()
            log(line)

        base = os.path.splitext(movie)[0]

        tracks = rules._identify(movie)
        if not tracks:
            say("  Skipping (no tracks read): " + movie)
            return
        rules._object_flags(movie, tracks)

        keep_parts: frozenset = getattr(self, "keep_parts", frozenset())
        keep_tracks = "tracks" in keep_parts
        kept = getattr(self, "keep_languages", ("en",))
        film = self.film_languages(movie)
        changed = rules.decide_actions(tracks, movie, self.ram_root,
                                       film.original, film.spoken, keep_parts,
                                       kept)
        choice = rules.choose_languages(tracks, film.original, film.spoken)
        if choice.original and choice.first and not keep_tracks \
                and not languages.speaks(choice.first, "", choice.original):
            if not choice.keep_first:
                say("  Keeping the film's original language (%s, per TMDb) "
                    "and the kept languages (%s), not the first audio "
                    "track's (%s)"
                    % (choice.original, ", ".join(kept), choice.first))
            else:
                say("  Keeping the film's original language (%s, per TMDb), "
                    "the first audio track's (%s, %s) and the kept languages "
                    "(%s)"
                    % (choice.original, choice.first,
                       "which TMDb lists as spoken in it" if film.spoken
                       else "TMDb lists no spoken languages",
                       ", ".join(kept)))
        if not keep_tracks:
            # The language rule's per-track consequence: what it dropped, a
            # commentary it does not reach, and what it kept, each on the
            # rule's own figures - the drops change the film, so they are
            # said; the keeps are the ordinary case, and -v says them.
            primary = ""
            for track in tracks:
                if track.is_audio:
                    primary = enums.shell_lower(track.language)
                    break
            for track in tracks:
                if track.action == "drop":
                    say("  Dropping %s track %s (%s, %s): %s"
                        % ("audio" if track.is_audio else "image subtitle",
                           track.id, track.name, track.language,
                           rules.language_drop_reason(primary, choice,
                                                      kept)))
                elif (track.is_audio and track.is_commentary
                        and not rules._language_kept(track, primary, choice,
                                                     kept)):
                    say("  Keeping audio track %s (%s, %s): a commentary is "
                        "exempt from the language rule - %s"
                        % (track.id, track.name, track.language,
                           rules.language_drop_reason(primary, choice,
                                                      kept)))
                elif track.is_audio or rules.is_image_sub_codec(
                        track.codec):
                    runlog.detail(
                        "  Keeping %s track %s (%s, %s): %s"
                        % ("audio" if track.is_audio else "image subtitle",
                           track.id, track.name, track.language,
                           rules.language_keep_reason(track, primary,
                                                      choice, kept)))
        for position in ([] if keep_tracks
                         else rules.drop_audio_descriptions(tracks)):
            changed = True
            say("  Dropping audio description %s (%s, %s): the language has "
                "a soundtrack of its own" % (tracks[position].id,
                                             tracks[position].name,
                                             tracks[position].language))
        for position, winner in ([] if keep_tracks
                                 else rules.apply_surround_ladder(tracks)):
            changed = True
            say("  Surround ladder: dropping audio track %s (%s, %s) in favour "
                "of %s" % (tracks[position].id, tracks[position].name,
                           tracks[position].language, tracks[winner].name))

        # A film that is not Matroska yet is improved by being written into
        # it, whatever else is done to it: the layout left it for this one
        # copy rather than muxing it on its own.
        matroska = rules._is_matroska(movie) is not False
        if rules.needs_matroska_copy(movie):
            changed = True
            extension = enums.lower_extension_of(movie)
            say("  Writing it into Matroska: it is %s"
                % ("not Matroska despite its name" if extension == "mkv"
                   else extension.upper() or "not Matroska"))

        transcripts = rules.gather_commentary_transcripts(base, tracks,
                                                          say=say)
        if transcripts:
            changed = True
        if "ocr" not in getattr(self, "omit_phases", frozenset()):
            self.read_image_subtitles(movie, base, tracks, say)
        subtitles = rules.gather_downloaded_subtitles(base, tracks, say=say)
        if subtitles:
            changed = True
        carried = self.carried_inputs(movie)
        for item in carried:
            changed = True
            say("  Carried over from the library's copy: %s" % (
                "its transcript (%s) of %s" % (item.language,
                                               _carried_said(item.carried))
                if item.is_transcript else _carried_said(item.carried)))

        job = self.decide_dolby_vision_job(movie, tracks, say=say)

        # An overstated Dolby Vision LEVEL, corrected in place. This is not part
        # of the remux and must not wait for one: the level is a container
        # element, so correcting it is two bytes and no remux at all, and a film
        # whose level is the only thing wrong with it needs nothing else done -
        # it would otherwise return just below, uncorrected.
        # A film not Matroska yet has no such element to correct; its copy is
        # given the correction once the remux has written it.
        if matroska:
            dolbyvision.normalise_config_level(
                movie, script_dir=self.script_dir, log=say)

        if not changed and not job["wanted"]:
            log(("  No improvements needed: " if headed
                 else "No improvements needed: ") + movie)
            return

        heading()
        self.remux(movie, base, tracks, transcripts, job, subtitles, carried,
                   choice.original)

    def read_image_subtitles(self, movie: str, base: str, tracks: list,
                             say) -> None:
        """The film's picture subtitles read into the sidecars it has no text
        for (see :func:`rules.image_subtitles_to_read`), by seconv, for the
        remux to mux in. Without seconv nothing is read; the run said so at
        its start."""
        wanted = getattr(self, "subtitle_languages", None)
        if wanted is None:
            wanted = languages.spoken_languages()
        jobs = rules.image_subtitles_to_read(base, tracks, wanted)
        if not jobs or not subtitleocr.available():
            return
        scratch = tempfile.mkdtemp(dir=os.environ.get("TMPDIR"))
        try:
            with diskturn.turn(movie):
                images = subtitleocr.extract(
                    movie, [(job.track.id, job.track.codec) for job in jobs],
                    scratch)
            for job in jobs:
                if safety.abort_requested():
                    return
                image = images.get(job.track.id)
                if image is None:
                    say("  WARNING: %s picture subtitle (track %s) could not "
                        "be taken out of the film to read"
                        % (job.row.sub_word, job.track.id))
                    continue
                usage = subtitleocr.Usage()
                engine = subtitleocr.recognise(image, job.row, job.srt, say,
                                               usage=usage)
                if not engine:
                    say("  WARNING: no OCR engine could read the %s picture "
                        "subtitle (track %s)" % (job.row.sub_word,
                                                 job.track.id))
                else:
                    say("  Read the %s picture subtitle (track %s) by %s "
                        "OCR: %d lines -> %s"
                        % (job.row.sub_word, job.track.id, engine,
                           len(subtitletracks.cue_texts(job.srt)),
                           os.path.basename(job.srt)))
                # The vision model's account, as generate-chapters gives its
                # own: also where it was asked and another engine read.
                if usage.requests:
                    say("    model %s" % usage.line())
                    run_usage = getattr(self, "ocr_usage", None)
                    if run_usage is not None:
                        run_usage.merge(usage)
        finally:
            shutil.rmtree(scratch, ignore_errors=True)

    def carried_inputs(self, movie: str) -> list:
        """What the film takes from its copy in the Plex library, as remux
        inputs (:class:`carryphase.Input`) - nothing, without a carry-over."""
        carry = getattr(self, "carry", None)
        if carry is None:
            return []
        return carry.inputs_for(movie, getattr(self, "ram_root", ""))

    def carry_keeps(self, movie: str):
        """Which of a library copy's soundtracks the film's improved copy
        would keep: its rule for its own tracks, asked of a
        :class:`plexcompare.Audio`."""
        tracks = rules._identify(movie)
        film = self.film_languages(movie)
        primary = next((enums.shell_lower(track.language) for track in tracks
                        if track.is_audio), "")
        choice = rules.choose_languages(tracks, film.original, film.spoken)
        kept = getattr(self, "keep_languages", ("en",))

        def keeps(audio) -> bool:
            if "tracks" in getattr(self, "keep_parts", frozenset()):
                return True
            return rules._language_kept(
                rules.Track(language=audio.language, language_ietf=audio.ietf),
                primary, choice, kept)
        return keeps

    def carry_names(self, movie: str, names: list) -> str:
        """The film's commentaries given the names a carry-over says, in
        place - with the subtitle tracks and the sidecars named after them -
        and "" when they were, or why not."""
        tracks = rules._identify(movie)
        commentaries = [track for track in tracks
                        if track.is_audio and track.is_commentary]
        renames = [(str(track_id), name) for track_id, name in names]
        plan, why = _commentary_rename_plan(movie, tracks, commentaries,
                                            renames, self.fragments_file,
                                            "the library's copy", say=False)
        if plan is None:
            return why
        return _carry_out_commentary_names(plan)

    def film_languages(self, movie: str) -> tmdbidentify.FilmLanguages:
        """What TMDb says the film is spoken in, or nothing - which keeps the
        first audio track's language.

        The film is known by the id tag its own name or its folder's carries,
        and before the tagging has put one there by what the tagging would
        put (:class:`lanes.FilmTags`).

        A run given ``languages_of`` asks that instead: ingest-series, whose
        files are episodes and whose original language is the show's.
        """
        return self._film_languages(movie, wait=True)

    def known_original_language(self, movie: str) -> str:
        """The film's original language as far as it is known without
        waiting for the tagging's dry run - "" when only that could say it.
        For the tag refresh, which runs while that asking still goes on."""
        return self._film_languages(movie, wait=False).original

    def _film_languages(self, movie: str,
                        wait: bool) -> tmdbidentify.FilmLanguages:
        languages_of = getattr(self, "languages_of", None)
        if languages_of is not None:
            return languages_of(movie)
        if not os.environ.get("tmdbApiKey"):
            return tmdbidentify.FilmLanguages()
        stem = os.path.splitext(os.path.basename(movie))[0]
        folder = os.path.basename(os.path.dirname(os.path.abspath(movie)))
        found = (plexnames.ID_TAG_RE.search(stem)
                 or plexnames.ID_TAG_RE.search(folder))
        tag = found.group(0) if found else ""
        film_tags = getattr(self, "film_tags", None)
        try:
            if not tag and film_tags is not None:
                tag = (film_tags.tag_of(movie) if wait
                       else film_tags.known_tag_of(movie))
            return (tmdbidentify.film_languages(tag) if tag
                    else tmdbidentify.FilmLanguages())
        except Exception as error:  # noqa: BLE001 - the first track's language stands
            log("  WARNING: could not ask TMDb for the film's languages "
                "(%s); keeping the first audio track's: %s" % (error, movie))
            return tmdbidentify.FilmLanguages()

    def decide_dolby_vision_job(self, movie: str, tracks: list,
                                say=None) -> dict:
        """``decideDolbyVisionJob``: which Dolby Vision job this file needs, if
        any - converting a real dual-layer profile 7 to 8.1, or dropping a claim
        of ANY profile that the video does not back up with an RPU.

        Only the cheap probes and the eligibility checks happen here; the work on
        the stream is deferred until it is certain the remux runs at all.
        ``say`` is where its warnings go, the run's log when not given.
        """
        say = say or log
        video_indexes = [position for position, track in enumerate(tracks)
                         if track.is_video]
        info = dolbyvision.read_video_info(movie, run=filmrecord.run)
        job = {"wanted": False, "action": "", "fps": "", "source_hdr": False,
               "video_index": video_indexes[-1] if video_indexes else -1,
               "video_count": len(video_indexes),
               "stream_size": info["STREAM_SIZE"], "info": info}

        if not dolbyvision.claims_dolby_vision(info["PROFILE"],
                                               info["SETTINGS"]):
            return job

        is_profile7 = dolbyvision.is_profile7(info["PROFILE"], info["SETTINGS"])
        if not _has_tool("dovi_tool"):
            # Without dovi_tool neither job can even be DECIDED: the RPU probe is
            # what tells a real Dolby Vision file from one that only claims it.
            # Worth a word only for profile 7, the case with a known conversion
            # to miss.
            if is_profile7:
                say("  WARNING: dovi_tool not installed, leaving Dolby Vision "
                    "profile 7 as is: " + movie)
        elif dolbyvision.stream_has_rpu(movie):
            # Real Dolby Vision. Only dual-layer profile 7 has anything to gain;
            # profile 5 and 8.x are left exactly as they are.
            if is_profile7 \
                    and "dv" in getattr(self, "keep_parts", frozenset()):
                # Converting drops the enhancement layer.
                say("  Keeping Dolby Vision profile 7 as it is, enhancement "
                    "layer and all: " + movie)
            elif is_profile7:
                job["action"] = "convert"
        else:
            # The container advertises Dolby Vision the video does not carry,
            # whatever profile it named: there is nothing to CONVERT, so the
            # false claim is dropped instead.
            job["action"] = "strip"
            job["source_hdr"] = dolbyvision.is_hdr(info["TRANSFER"],
                                                   info["HDR"])

        if not job["action"]:
            return job

        # Both jobs replace the video track, so both need the same two things: a
        # frame rate to force on the raw stream (which carries no timing of its
        # own), and exactly one video track, since dropping file 0's video would
        # otherwise throw away one that is not replaced.
        description = ("converting Dolby Vision profile 7 to 8.1"
                       if job["action"] == "convert"
                       else "dropping the false Dolby Vision claim")
        if job["video_count"] != 1:
            say("  WARNING: %s needs exactly one video track, this has %d, "
                "leaving as is: %s" % (description, job["video_count"], movie))
            job["action"] = ""
        elif not info["FPS_SPEC"]:
            say("  WARNING: %s needs a frame rate, which mediainfo does not "
                "report, leaving as is: %s" % (description, movie))
            job["action"] = ""
        else:
            job["fps"] = info["FPS_SPEC"]
            job["wanted"] = True
        return job

    def remux(self, movie: str, base: str, tracks: list, transcripts: list,
              job: dict, subtitles: tuple | list = (),
              carried: tuple | list = (), original: str = "") -> None:
        """The improved copy itself: ONE mkvmerge call, however many of the
        improvements apply. ``original`` is the film's original language
        when the file has a soundtrack in it, "" otherwise."""
        # A film that is not Matroska yet is written into it by this copy.
        into_matroska = rules.needs_matroska_copy(movie)
        scratch, on_disk = self._scratch_for(movie, job)
        if scratch is None:
            log("  WARNING: no scratch directory could be created, left "
                "untouched: " + movie)
            return
        ramscratch.add_exit_cleanup([scratch])
        if on_disk:
            log("  Too large for the RAM scratch, working on disk instead: "
                + movie)

        try:
            hevc = self._prepare_video(movie, scratch, job)
            if job["wanted"] and not hevc:
                job["wanted"] = False
                if not any(track.action != "keep" for track in tracks) \
                        and not transcripts and not subtitles and not carried \
                        and not into_matroska:
                    log("  No other improvements needed, left untouched: "
                        + movie)
                    return
            argv, order, slots = self._mkvmerge_command(
                movie, tracks, transcripts, job, hevc, subtitles, carried,
                original)
            if into_matroska:
                argv = _with_held_edits(movie, tracks, argv, scratch)
            improved = self._run_and_swap(movie, scratch, argv, order, job,
                                          hevc)
            if improved:
                self._after_carrying(improved, base, carried, order, slots)
            if improved:
                pendingedits.forget(movie)
            if improved and into_matroska:
                # Tagged now, being Matroska at last: the tag refresh before
                # the lanes could not write into it, and the level correction
                # before the remux had no Matroska element to correct.
                dolbyvision.normalise_config_level(
                    improved, script_dir=self.script_dir, log=log)
                rules.refresh_tags(
                    improved,
                    roles="roles" not in getattr(self, "omit_phases",
                                                 frozenset()),
                    original_of=self.known_original_language)
        finally:
            # Handed back now rather than at exit, on every outcome: a run over a
            # folder would otherwise hold one abandoned copy of every film it
            # rejected, and on the disk path those are hidden directories in the
            # library rather than tmpfs that clears at reboot.
            ramscratch.release_exit_cleanup([scratch])

    def _scratch_for(self, movie: str, job: dict) -> tuple:
        """Where this ONE film's two large intermediates go.

        Both are held at the same time - mkvmerge reads the prepared video stream
        while writing the remux - so what the scratch has to take is the video
        stream plus a whole copy of the film, which for a 4K remux is more than
        any tmpfs on a normal machine has. The decision is therefore per FILE:
        RAM for the ordinary film, a hidden directory beside the original for the
        one that would not fit - beside it because that file system already has
        to hold the result, which turns the final move into a rename.
        """
        need = _scratch_need(rules._size_of(movie), job["wanted"],
                             job["stream_size"])
        # Room left over for whatever else is writing into the scratch while
        # this remux runs: the commentary extracts, while the transcription
        # still goes on beside the remux lane.
        headroom = getattr(self, "scratch_headroom", 0)
        if need and headroom:
            need = str(int(need) + headroom)
        path, on_disk, status = ramscratch.ram_scratch_dir_for(
            need, "improveMovie", os.path.dirname(movie))
        if status != 0:
            return None, False
        return path, on_disk

    def _prepare_video(self, movie: str, scratch: str, job: dict) -> str:
        """The expensive half of the Dolby Vision work, now that the remux is
        going to happen anyway.

        Either way the video ends up as a raw HEVC stream that replaces the
        original track; only what is done to it on the way differs. Failing at it
        falls back to keeping the video exactly as it is.
        """
        if not job["wanted"]:
            return ""
        info = job["info"]
        hevc = os.path.join(scratch, "dv", os.path.basename(movie) + ".hevc")
        os.makedirs(os.path.dirname(hevc), exist_ok=True)
        if job["action"] == "convert":
            log("  Normalising Dolby Vision profile 7 -> 8.1 (%s, %s): %s"
                % (info["PROFILE"] or info["SETTINGS"], job["fps"], movie))
            # Both report a status, where 0 is the success. 0 is falsy here,
            # so the == 0 is what makes the boolean.
            done = dolbyvision.convert_to_profile81(movie, hevc, log=log) == 0
        else:
            # Say which of the two outcomes this is, since that is the whole
            # point: the copy claims HDR and nothing else, or nothing at all.
            log("  Dolby Vision (%s) is claimed by the container but the video"
                % (info["PROFILE"] or info["SETTINGS"]))
            log("  carries no RPU, so there is nothing to convert - dropping")
            if job["source_hdr"]:
                log("    the Dolby Vision claim, the copy reports HDR only "
                    "(%s, %s): %s" % (info["TRANSFER"] or "HDR", job["fps"],
                                      movie))
            else:
                log("    the Dolby Vision claim, the copy reports no HDR at all "
                    "(%s, %s): %s" % (info["TRANSFER"] or "unknown transfer",
                                      job["fps"], movie))
            done = dolbyvision.extract_video_stream(movie, hevc, log=log) == 0
        return hevc if done else ""

    def _mkvmerge_command(self, movie: str, tracks: list, transcripts: list,
                          job: dict, hevc: str,
                          subtitles: tuple | list = (),
                          carried: tuple | list = (),
                          original: str = "") -> tuple:
        """File 0 is the original with unwanted tracks deselected; each
        swapped converted lossless track, each downloaded subtitle and each
        commentary srt is an extra input
        whose single track inherits the right language, name and flags.

        File ids are assigned deterministically - 0 the movie, then the prepared
        video stream, then the swapped converted lossless inputs in track
        order, then the downloaded subtitles, then the commentary subtitles.
        ``--track-order``
        puts every track back in its original slot, except that the commentary
        audio tracks move below the other audio, the downloaded subtitles go in
        just before the first commentary subtitle (after the last subtitle when
        there is none), and the commentary transcripts come at the very end.

        What is carried over from the library's copy comes after all of
        those: its audio below the film's own (a commentary below its
        commentaries), its transcripts after the film's. Each slot of those
        is returned with the input it is, for what is done after the swap.

        With ``original`` known, every audio and subtitle track has its
        original flag set or cleared by :func:`rules.is_original_version`, as
        the tag refresh sets it; without it the film's own tracks keep the
        flag they have.
        """
        extra, next_fid = [], 1
        video_fid = ""

        def original_flag(selector: str, track,
                          role: str = "") -> list:
            if not original:
                return []
            return ["--original-flag", "%s:%d" % (
                selector, rules.is_original_version(track, original,
                                                    role=role))]

        if job["wanted"] and hevc:
            video = tracks[job["video_index"]]
            video_fid = str(next_fid)
            next_fid += 1
            extra += ["--language", "0:" + (video.language or "und")]
            if video.name and video.name != "null":
                extra += ["--track-name", "0:" + video.name]
            extra += ["--default-track-flag",
                      "0:1" if video.default == "true" else "0:0"]
            if video.forced == "true":
                extra += ["--forced-display-flag", "0:1"]
            # A raw HEVC elementary stream has no timing of its own, so without
            # the duration mkvmerge falls back to 25 fps and desyncs every audio
            # track. --no-chapters for symmetry with the swapped-in audio:
            # chapters come from the main movie only.
            extra += ["--default-duration", "0:" + job["fps"],
                      "--no-chapters", hevc]

        lossless_fid = {}
        for track in tracks:
            if track.action != "swap":
                continue
            lossless_fid[track.id] = next_fid
            next_fid += 1
            extra += ["--language", "0:" + (track.language or "und")]
            # Always given, even empty: a conversion left by an older run can
            # still carry the movie's title, which mkvmerge would otherwise
            # take as the name of a track that had none.
            name = track.name if track.name and track.name != "null" else ""
            extra += ["--track-name", "0:" + name]
            extra += ["--default-track-flag",
                      "0:1" if track.default == "true" else "0:0"]
            if track.forced == "true":
                extra += ["--forced-display-flag", "0:1"]
            if track.is_commentary:
                extra += ["--commentary-flag", "0:1"]
            extra += original_flag("0", track)
            extra += ["--no-chapters", track.lossless]

        sub_fids = []
        for srt, language, role in subtitles:
            sub_fids.append(next_fid)
            next_fid += 1
            extra += ["--language", "0:" + language,
                      "--default-track-flag", "0:0"]
            if role == "forced":
                extra += ["--track-name", "0:Forced",
                          "--forced-display-flag", "0:1"]
            elif role == "sdh":
                extra += ["--track-name", "0:SDH",
                          "--hearing-impaired-flag", "0:1"]
            extra += original_flag(
                "0", rules.Track(type="subtitles", language=language), role)
            extra += ["--no-chapters", srt]

        carried_audio, carried_text = [], []
        for item in carried:
            fid = next_fid
            next_fid += 1
            audio = item.carried.audio
            within = item.track
            extra += ["--sync", "%d:%s" % (within, item.sync)]
            if item.is_transcript:
                title = audio.name or "Commentary"
                if sum(1 for other in carried if other.is_transcript
                       and other.carried == item.carried) > 1:
                    title = "%s (%s)" % (title, item.language.upper())
                extra += ["--language", "0:" + item.language, "--track-name",
                          "0:" + title, "--commentary-flag", "0:1",
                          "--default-track-flag", "0:0"]
                extra += original_flag("0", rules.Track(
                    type="subtitles", language=item.language,
                    commentary="true"))
                extra += [item.path]
                carried_text.append(("%d:0" % fid, item))
                continue
            extra += ["--language", "%d:%s" % (within, audio.language or "und"),
                      "--track-name", "%d:%s" % (within, audio.name),
                      "--default-track-flag", "%d:0" % within]
            if item.carried.kind == "commentary":
                extra += ["--commentary-flag", "%d:1" % within]
            extra += original_flag(str(within), rules.Track(
                type="audio", language=audio.language, language_ietf=audio.ietf,
                name=audio.name, commentary="true"
                if item.carried.kind == "commentary" else "false"))
            if not item.path.lower().endswith((".opus", ".flac")):
                # Straight out of the library's copy: that one track of it,
                # and nothing else it holds.
                extra += ["-a", str(within), "-D", "-S", "-B", "-M", "-T",
                          "--no-global-tags"]
            extra += ["--no-chapters", item.path]
            carried_audio.append(("%d:%d" % (fid, within), item))

        comm_fids = []
        for srt, language, title in transcripts:
            comm_fids.append(next_fid)
            next_fid += 1
            # mkvmerge takes the two-letter code of a transcript's suffix as
            # readily as the three-letter one.
            extra += ["--language", "0:" + language, "--track-name",
                      "0:" + title, "--commentary-flag", "0:1",
                      "--default-track-flag", "0:0"]
            extra += original_flag("0", rules.Track(
                type="subtitles", language=language, commentary="true"))
            extra += [srt]

        selection = []
        audio = [t for t in tracks if t.is_audio]
        subtitles = [t for t in tracks if t.is_subtitle]
        if audio:
            kept = [t.id for t in audio if t.action == "keep"]
            selection += ["-a", ",".join(kept)] if kept else ["-A"]
        if subtitles:
            kept = [t.id for t in subtitles if t.action != "drop"]
            selection += ["-s", ",".join(kept)] if kept else ["-S"]
        if job["wanted"] and hevc:
            # The video now comes from the prepared stream, so file 0
            # contributes every track except its video one.
            selection += ["-D"]
        # File 0's own audio and subtitles, as the selection above takes them.
        for track in tracks:
            if (track.is_audio and track.action == "keep") or (
                    track.is_subtitle and track.action != "drop"):
                selection += original_flag(track.id, track)

        placed = []
        for position, track in enumerate(tracks):
            if video_fid and position == job["video_index"]:
                placed.append((track, "%s:0" % video_fid))
            elif track.action == "keep":
                placed.append((track, "0:" + track.id))
            elif track.action == "swap":
                placed.append((track, "%s:0" % lossless_fid[track.id]))
        if carried_audio:
            last_audio = max((index for index, (track, _slot)
                              in enumerate(placed) if track.is_audio),
                             default=len(placed) - 1)
            placed = (placed[:last_audio + 1]
                      + [(rules.Track(type="audio", commentary="true"
                                      if item.carried.kind == "commentary"
                                      else "false"), slot)
                         for slot, item in carried_audio]
                      + placed[last_audio + 1:])
        placed = _commentary_audio_last(placed)
        placed = _insert_before_commentary_subtitles(
            placed, [(None, "%s:0" % fid) for fid in sub_fids])
        order = [slot for _track, slot in placed]
        order += ["%s:0" % fid for fid in comm_fids]
        order += [slot for slot, _item in carried_text]

        return (selection + [movie] + extra, order,
                dict(carried_audio + carried_text))

    def _run_and_swap(self, movie: str, scratch: str, argv: list, order: list,
                      job: dict, hevc: str) -> str:
        """Remux into the scratch, then swap the files on disk.

        mkvmerge exits 0 on success, 1 on non-fatal WARNINGS while still
        producing a valid file, and 2 on real errors, so 0 and 1 are both success
        - with any warning surfaced either way. The improved copy's path when
        it is in place, "" when it is not: ``movie`` with a ".mkv" for an
        extension, since the copy is Matroska whatever the original was.
        """
        target = os.path.splitext(movie)[0] + ".mkv"
        out = os.path.join(scratch, "improve", os.path.basename(target))
        os.makedirs(os.path.dirname(out), exist_ok=True)
        status, output = _mkvmerge(["--quiet", "-o", out, "--track-order",
                                    ",".join(order)] + argv)
        # Free the converted stream the moment mkvmerge is done with it, so a run
        # over many films never holds two of them at once.
        if hevc:
            safety.remove_quietly(hevc)

        reject = self._dolby_vision_reject(out, job, status)
        if reject:
            safety.remove_quietly(out)
            # Say what the remux claimed and what mkvmerge had to say: without
            # those the only way to find out why the result was rejected is to
            # redo the whole extract-convert-mux by hand.
            log("  WARNING: %s, left original untouched: %s" % (reject, movie))
            if output:
                log("    mkvmerge output: " + output)
            return ""

        if toolcapture.warnings_at_most(status):
            old = plexnames.old_name_for(movie)
            failure = _swap_in(out, movie, old, target)
            if failure:
                safety.remove_quietly(out)
                log("  WARNING: the improved copy could not be put in place "
                    "(%s), left original untouched: %s" % (failure, movie))
                return ""
            log('  Improved copy written (original kept as "%s"): %s'
                % (os.path.basename(old), target))
            if output:
                log("    mkvmerge warnings (ignored): " + output)
            return target
        else:
            safety.remove_quietly(out)
            log("  WARNING: mkvmerge failed, left original untouched: " + movie)
            log("    reason: " + (output or "<no output>"))
        return ""

    def _after_carrying(self, movie: str, base: str, carried,
                        order: list, slots: dict) -> None:
        """Once the improved copy is in place: each carried commentary's
        transcripts written beside it, named after the track as the
        transcription names its own, and the converted lossless tracks the
        carry-over encoded thrown away."""
        position = {slot: index for index, slot in enumerate(order)}
        audio_at = {id(item.carried): position[slot]
                    for slot, item in slots.items() if not item.is_transcript}
        extracts = []
        for slot, item in slots.items():
            if not item.is_transcript or id(item.carried) not in audio_at:
                continue
            name = item.carried.audio.name or "Commentary"
            name = rules.rename(name.replace("/", "").replace("&", "and"),
                                self.fragments_file)
            stem = commentarytranscription.commentary_stem(
                base, audio_at[id(item.carried)], name)
            extracts.append("%d:%s.%s.srt" % (position[slot], stem,
                                               item.language))
        if extracts:
            failure = rules._run_capture(["mkvextract", movie, "tracks"]
                                         + extracts)
            if failure:
                log("  WARNING: the carried transcripts were not written "
                    "beside the film: " + failure.replace("\n", " | "))
        for item in carried:
            if item.path.endswith((".opus", ".flac")) and not item.is_transcript:
                safety.remove_quietly(item.path)

    def _dolby_vision_reject(self, out: str, job: dict, status: int) -> str:
        """The Dolby Vision work, verified BEFORE the original is touched: a
        conversion has to REPORT profile 8, a strip has to report no Dolby Vision
        while still being as HDR as the source was. A result that does not is
        thrown away and the source left exactly as it was - still a perfectly
        playable file, if a mislabelled one."""
        if not toolcapture.warnings_at_most(status) or not job["wanted"]:
            return ""
        if job["action"] == "convert":
            ok, seen = dolbyvision.is_profile8(out)
            if not ok:
                return ('remux reports Dolby Vision profile "%s" instead of 8'
                        % (seen or "<none>"))
            return ""
        ok, seen = dolbyvision.is_dolby_vision_free(
            out, "1" if job["source_hdr"] else "0")
        if not ok:
            seen_profile, seen_settings, _hdr = seen
            if seen_profile or "RPU" in seen_settings.upper():
                return ('remux still claims Dolby Vision ("%s")'
                        % (seen_profile or seen_settings))
            return "remux lost the HDR metadata the source had"
        return ""


def _with_held_edits(movie: str, tracks: list, argv: list,
                     scratch: str) -> list:
    """``argv`` with the edits held for a film that was not Matroska
    (:mod:`pendingedits`) written into its copy: each of its own tracks'
    name and flags, set on that track as it is taken from the film, and the
    chapters held for it in place of its own."""
    options: list = []
    flags = {"commentary": "--commentary-flag", "default":
             "--default-track-flag", "forced": "--forced-display-flag",
             "visual_impaired": "--visual-impaired-flag",
             "hearing_impaired": "--hearing-impaired-flag"}
    for position, fields in sorted(pendingedits.track_edits(movie).items()):
        if not 0 < position <= len(tracks):
            continue
        track = tracks[position - 1]
        if track.action != "keep":
            continue
        for field, value in sorted(fields.items()):
            if field == "name":
                options += ["--track-name", "%s:%s" % (track.id, value)]
            elif field == "language":
                options += ["--language", "%s:%s" % (track.id, value)]
            elif field in flags:
                options += [flags[field], "%s:%d" % (track.id,
                                                     value == "true")]
    at = argv.index(movie)
    argv = argv[:at] + options + argv[at:]
    xml = pendingedits.chapters(movie)
    if xml:
        path = os.path.join(scratch, "chapters.xml")
        with open(path, "w", encoding="utf-8") as out:
            out.write(xml)
        at = argv.index(movie)
        argv = (["--chapters", path] + argv[:at] + ["--no-chapters"]
                + argv[at:])
    return argv


def _carried_said(carried) -> str:
    """A carried track in words, for the remux's lines."""
    audio = carried.audio
    return "the %s %s" % (carried.kind, '"%s"' % audio.name if audio.name
                          else "(%s)" % audio.language)


def _commentary_audio_last(placed: list) -> list:
    """The (track, slot) pairs with every commentary audio track moved to just
    below the last of the other audio tracks, each kind keeping its own order.
    With no other audio there is nothing to move them below."""
    commentary = [pair for pair in placed
                  if pair[0].is_audio and pair[0].is_commentary]
    rest = [pair for pair in placed if pair not in commentary]
    main = [index for index, (track, _slot) in enumerate(rest)
            if track.is_audio]
    if not commentary or not main:
        return placed
    after = main[-1] + 1
    return rest[:after] + commentary + rest[after:]


def _insert_before_commentary_subtitles(placed: list, new: list) -> list:
    """``new`` put in just before the first commentary subtitle, after the last
    subtitle where none is a commentary, and at the end where there is no
    subtitle at all."""
    if not new:
        return placed
    subtitles = [index for index, (track, _slot) in enumerate(placed)
                 if track.is_subtitle]
    commentary = [index for index in subtitles if placed[index][0].is_commentary]
    if commentary:
        at = commentary[0]
    elif subtitles:
        at = subtitles[-1] + 1
    else:
        at = len(placed)
    return placed[:at] + new + placed[at:]


def improve_main_movies(state, root: str, skip=(), around=None) -> None:
    """Every film folder's main movie, improved.

    Extras subfolders are skipped, as are folders already carrying an improved
    copy and folders whose several mkvs are several FILMS - there is no telling
    which of those is the feature. Several files of ONE film are improved one by
    one: an edition and a part are each their own container with their own
    tracks, and what makes them one film is that they are named systematically.

    ``skip`` are films already seen to - by the remux lane, in its spelling of
    them - and ``around``, when given, is what each remux is run inside of: the
    locks a film is held under while other lanes may still be at work.
    """
    for movie in items_of(state, root, say=runlog.detail):
        if lanes.key(movie) in skip:
            continue
        if around is None:
            state.improve_main_movie(movie)
            continue
        with around(movie):
            state.improve_main_movie(movie)


def items_of(state, root: str, say=None) -> list:
    """The files the run's per-file phases work through under ``root``: the
    run's own walker where it was given one (``state.items``, ingest-series'
    episodes), and the films :func:`main_movies` finds where it was not."""
    walker = getattr(state, "items", None) or main_movies
    return walker(root, say=say) if say is not None else walker(root)


def main_movies(root: str, say=None) -> list:
    """The films :func:`improve_main_movies` would improve, in its order.

    A film already improved is skipped - the (old) copy beside it, or the tag
    a drop-backups run wrote in its place, says so - and ``say``, when given,
    is where that is said, which is what makes a rerun over a done library say
    the no-op of each of its films under ``-v`` rather than stay silent about
    every film it does nothing to."""
    movies = []
    for directory in [root] + rules._folders_below(root):
        if rules.is_bonus_folder(directory):
            continue
        base, _tag = plexnames.untagged_base(os.path.basename(
            directory.rstrip("/")))
        names = [name for name in rules._names_in(directory)
                 if os.path.isfile(os.path.join(directory, name))]
        for name in plexnames.one_film_in(base, names):
            movie = os.path.join(directory, name)
            improved = _already_improved(movie)
            if improved:
                if say:
                    say("Already improved, left as it is: %s - %s"
                        % (movie, improved))
                continue
            movies.append(movie)
    return movies


def _already_improved(movie: str) -> str:
    """Why this film's improved copy has already been made, or "" when it has
    not - which is what a second run over the same library skips itself on.

    The "(old)" copy beside it says so, matched by the name it WOULD be given
    rather than the name it has: it is the one file the tagging leaves alone, so
    it still carries the version name its film was imported under. Where a
    drop-backups run has verified the copy and deleted that original, the tag
    it wrote in the copy's place says it.
    """
    if convertphase.kept_original(movie):
        return "the (old) copy beside it"
    if convertphase.has_ingested_tag(movie):
        return "the ingested tag in the (old) copy's place"
    return ""


def check_folders(root: str) -> None:
    """A folder holding no mkv at all, which usually means a file was named like
    the folder."""
    for directory in [root] + rules._folders_below(root):
        if not rules._files_below(directory,
                                  matches=lambda name: name.endswith(".mkv")):
            log("WARNING: folder without mkv (a file may be named like the "
                "folder): " + directory)


def _scratch_need(film_bytes: int, video_work: bool, stream_size) -> str:
    """The bytes one film's improvement needs in its scratch, as text: a whole
    copy of the film, and with Dolby Vision work the prepared video stream on
    top.

    The stream is its measured size where mediainfo reported one, and the
    whole film as the upper bound where it did not - a video track cannot be
    larger than the file it is in. An unreadable film size is the empty
    string rather than a number, and that is what tells the scratch it has
    nothing to size itself against.
    """
    if not film_bytes:
        return ""
    need = film_bytes
    if video_work:
        need += (int(stream_size) if str(stream_size).isdigit()
                 else film_bytes)
    return str(need)


def _swap_in(new: str, movie: str, old: str, target: str = "") -> str:
    """Put ``new`` in ``movie``'s place - or at ``target``, the name of its
    Matroska copy, where that is another - and keep the original as ``old``:
    ``""`` when done, else the reason, with ``movie`` as it was.

    The copy out of the scratch - the step a full disk fails - happens first,
    beside the film; only then do the two renames within its folder run, and a
    failed second one puts the original back.
    """
    target = target or movie
    if os.path.lexists(old):
        return '"%s" is already there' % os.path.basename(old)
    if target != movie and os.path.lexists(target):
        return '"%s" is already there' % os.path.basename(target)
    filmrecord.forget(movie)
    staged, failure = safety.stage_beside(new, movie)
    if failure:
        return failure
    try:
        os.rename(movie, old)
    except OSError as error:
        safety.remove_quietly(staged)
        return error.strerror or str(error)
    try:
        os.rename(staged, target)
    except OSError as error:
        try:
            os.rename(old, movie)
        except OSError:
            pass
        safety.remove_quietly(staged)
        return error.strerror or str(error)
    return ""


def _mkvmerge(argv: list) -> tuple:
    try:
        done = toolcapture.watched(["mkvmerge"] + argv, announce=False,
                                   skipped="the film was left as it was",
                                   stdin=subprocess.DEVNULL,
                                   stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT)
    except OSError:
        return 127, "mkvmerge not found"
    return done.returncode, done.stdout.decode("utf-8",
                                               "surrogateescape").strip()


def _has_tool(name: str) -> bool:
    import shutil
    return shutil.which(name) is not None


def main(argv: list, program: str = "ingest-movies",
         script_dir: str = "") -> int:
    declaration = rules.spec(program)
    try:
        result = clioptions.parse(declaration, argv)
        clioptions.settle_verbosity(result)
    except clioptions.HelpRequested:
        sys.stdout.write(clioptions.help_text(declaration))
        return 0
    except clioptions.UsageError as error:
        clioptions.refuse_usage(declaration,
                                error.message)
        return 1

    if clioptions.args_out_of_range(len(result.positionals), 1, None):
        sys.stderr.write(clioptions.no_args_text(declaration))
        return 1

    if "O" in result.given:
        return only_phases(declaration, result, program, script_dir)
    # -A chapters the extras beside a full ingest.
    result.values["extrasChapters"] = "1" if "A" in result.given else ""
    return _main_one(declaration, result, program, script_dir)


def only_phases(declaration, result, program: str, script_dir: str,
                phase_rules=rules, main_one=None) -> int:
    """-O: the single-phase sweeps it names, run one after the other exactly as
    the flag of each would have been typed in turn, stopping at the first that
    fails: a later phase leans on what an earlier one settled.

    ingest-series runs its own -O through here too, with its own phase lists
    (``phase_rules``) and its own runner of one phase (``main_one``)."""
    main_one = main_one or _main_one
    try:
        keepparts.parse(result.values["onlyPhases"], phase_rules.ONLY_PHASES,
                        flag="-O", word="phase")
    except clioptions.UsageError as error:
        clioptions.refuse_usage(declaration, error.message)
        return 1
    phases = result.values["onlyPhases"].split(",")
    for letter, key in (("r", "convertRemuxes"), ("k", None), ("o", None)):
        if (letter in result.given if key is None
                else result.values.get(key)):
            clioptions.refuse_usage(
                declaration,
                "-O names the phases to run on their own, and -%s belongs to "
                "a full ingest.\nDrop one." % letter)
            return 1
    for phase in phases:
        if phase in phase_rules.ONLY_NEEDS_AI and "A" not in result.given:
            clioptions.refuse_usage(
                declaration, "-O %s asks a language model, and one is asked "
                "only under -A." % phase)
            return 1
    if "P" in result.given and "extras-chapters" not in phases:
        clioptions.refuse_usage(
            declaration,
            "-P is for the chapter model of the extras-chapters phase, and "
            "extras-chapters is\nnot among the phases named in -O.")
        return 1
    if result.values.get("idList") and "tagging" not in phases:
        clioptions.refuse_usage(
            declaration,
            "-i is the id list the tagging phase reads back, and tagging is "
            "not among the\nphases named in -O.")
        return 1
    if result.values.get("writeTags") and not any(
            phase in phase_rules.ONLY_WRITES for phase in phases):
        writes = phase_rules.ONLY_WRITES
        clioptions.refuse_usage(
            declaration,
            "-w carries out the dry run of %s or %s, and none of\nthe phases "
            "named in -O is one. Drop the -w."
            % (", ".join(writes[:-1]), writes[-1]))
        return 1
    for number, phase in enumerate(phases, 1):
        if len(phases) > 1:
            log("-O phase %d/%d: %s" % (number, len(phases), phase))
        values = dict(result.values)
        if phase not in phase_rules.ONLY_WRITES:
            values["writeTags"] = False
        status = main_one(declaration,
                           dataclasses.replace(result, values=values),
                           program, script_dir, phase)
        if status:
            return status
    return 0


def _main_one(declaration, result, program: str, script_dir: str,
              phase: str = "") -> int:
    # The languages the improved copy keeps beside a film's own, read once
    # here, before any film is touched: a code the language table does not
    # know is refused with the page, like a bad option.
    try:
        kept = rules.kept_languages()
    except clioptions.UsageError as error:
        clioptions.refuse_usage(declaration, error.message)
        return 1

    # The languages the run fetches and tests subtitles for, read once here
    # too: a code the language table does not know is refused the same way,
    # and the setting's order is the order the sources are asked in.
    try:
        wanted = languages.spoken_languages()
    except clioptions.UsageError as error:
        clioptions.refuse_usage(declaration, error.message)
        return 1

    # The -k parts the run is told to keep, settled here too: a part the run
    # will not keep is refused with the page, like a bad option. A bare -k
    # keeps them all; without the flag the run takes its normal measures and
    # keeps none.
    try:
        keep_parts = (keepparts.parse(result.values["keepParts"],
                                      ("audio", "tracks", "dv"))
                      if "k" in result.given else frozenset())
    except clioptions.UsageError as error:
        clioptions.refuse_usage(declaration, error.message)
        return 1

    # The phases the run is told to omit from the full ingest, settled here
    # too: a phase the run will not omit is refused with the page, like a bad
    # option. A bare -o omits them all; without the flag the run does every
    # phase.
    try:
        omit_phases = (keepparts.parse(result.values["omitPhases"],
                                       rules.OMIT_PHASES, flag="-o",
                                       word="phase")
                       if "o" in result.given else frozenset())
    except clioptions.UsageError as error:
        clioptions.refuse_usage(declaration, error.message)
        return 1

    # The server the names are written for, settled here too: a value the
    # naming table does not know is refused with the page, like a bad option.
    try:
        plexnames.naming_style()
    except clioptions.UsageError as error:
        clioptions.refuse_usage(declaration, error.message)
        return 1

    # The codec the lossless audio is converted to, settled here too: a value
    # the run does not know is refused with the page, like a bad option.
    try:
        rules.lossless_audio_target()
    except clioptions.UsageError as error:
        clioptions.refuse_usage(declaration, error.message)
        return 1

    # -w carries out the dry run of a phase named in -O, and without one there
    # is none to carry out. Refused rather than ignored: a -w typed on its own
    # would otherwise be a full ingest, hours of converting and remuxing, on a
    # library asked for nothing but its names.
    if result.values.get("writeTags") and not phase:
        clioptions.refuse_usage(
            declaration,
            "-w on its own does nothing to carry out: it is what turns the dry "
            "run of the\ntagging, subtitles, names and backups phases of -O "
            "into the real thing, and none was\ngiven. Without one this is a "
            "FULL INGEST - converting, transcribing and remuxing -\nwhich -w "
            "has no part in.\n\nDid you mean -wO tagging?")
        return 1

    # -i is the id list of the tagging phase, and only that phase reads it.
    if result.values.get("idList") and not phase:
        clioptions.refuse_usage(
            declaration,
            "-i is the id list the tagging phase reads back, and no phase was "
            "named.\nDid you mean -O tagging -i <file>?")
        return 1

    # -k changes what a full ingest takes away, and -r encodes the picture.
    if "k" in result.given and result.values.get("convertRemuxes"):
        clioptions.refuse_usage(
            declaration,
            "-k says take nothing away, and -r converts the remuxes by "
            "encoding\nthem: they contradict each other. Drop one.")
        return 1
    # The instructions are for the model -A asks; without it there is none.
    if ("P" in result.given and not result.values.get("extrasChapters")
            and phase != "extras-chapters"):
        clioptions.refuse_usage(declaration, "-P (instructions for the chapter "
                                "model) needs -A, or -O extras-chapters.")
        return 1

    script_dir = script_dir or commands.script_dir()

    # This is a long run, so its log lines carry a wall-clock stamp.
    runcontext.settle("LOG_TIMESTAMPS", "1")

    # Which fragments this run removes. A -f path that cannot be read STOPS the
    # run rather than being ignored: cleaning a whole library without the
    # fragments someone asked for would have to be undone by hand.
    fragments_file, ok = cleannamesindividually.fragments_file_for(
        result.values.get("fragmentsOverride"))
    if not ok:
        sys.stderr.write('The fragments file "%s" does not exist or is empty.\n'
                         % result.values.get("fragmentsOverride"))
        return 1

    roots, names = _resolve_roots(declaration, result.positionals)
    if roots is None:
        return 1

    # A show is ingest-series' to ingest: read as films, "Show (2005)" would
    # be looked up and named as one, and its loose episodes sorted into film
    # folders - the step that is hardest to undo. Asked before anything is
    # moved, and every walk of the run passes over the shows found.
    roots, names, shows = _without_shows(roots, names)
    if not roots:
        return 1

    try:
        with treewalk.holding_out(shows):
            return _run_phases(result, program, script_dir, roots, names,
                               fragments_file, kept, wanted, keep_parts,
                               omit_phases, phase)
    finally:
        _report_shows(shows)
        # Every phase below can pin an ffmpeg or settle a run directory, and
        # each refusal after that must hand it back, not only a finished run.
        ramscratch.run_exit_cleanup()


def _run_phases(result, program: str, script_dir: str, roots: list,
                names: list, fragments_file: str,
                kept: tuple = ("en",),
                wanted: tuple | None = None,
                keep_parts: frozenset = frozenset(),
                omit_phases: frozenset = frozenset(),
                phase: str = "") -> int:
    # Commentary only is the one phase of the full ingest it names, run on the
    # folders given: the walk and the transcription, and not the rest of the
    # run around them.
    if phase == "commentary":
        if not _may_overwrite(script_dir, names, (), (COMMENTARY_ORPHANS_LIST,
                                                    UNFIXED_MOVIES_LIST)):
            return 1
        return _commentary_only(program, script_dir, roots, fragments_file)

    if phase == "layout":
        return _layout_only(program, script_dir, roots, fragments_file)

    if phase == "roles":
        return _roles_only(program, roots)

    if phase == "ocr":
        return _ocr_only(program, script_dir, roots, wanted)

    if phase == "extras-chapters":
        return _extras_chapters_only(
            program, script_dir, roots,
            (result.values.get("chapterInstructions") or "").strip())

    if phase == "names":
        write = bool(result.values.get("writeTags"))
        if tooldeps.require_tools(program, ["curl", "mkvmerge"]
                                  + (["mkvpropedit"] if write else [])):
            return 1
        if not _may_overwrite(script_dir, names, (COMMENTARY_NAMES_LIST,)):
            return 1
        usage = aicommentarynames.Usage()
        film_tags: dict[tuple[str, str], str] = {}
        site = _make_dvdcompare_site(script_dir, log, usage, film_tags)
        lazy_whisper: list[dict | None] = [None]

        def _names_whisper() -> dict:
            settled = lazy_whisper[0]
            if settled is None:
                from medialib.lib import whisper as whisper_lib
                settled = whisper_lib.init_whisper_model(
                    str(runlog.cpu_count()), ram_root, log)
                lazy_whisper[0] = settled
            return settled

        return _commentary_names(roots, names, write, site.releases,
                                 fragments_file, script_dir, queued=True,
                                 site=site, usage=usage, film_tags=film_tags,
                                 whisper_provider=_names_whisper)

    if phase == "subtitles":
        if not _may_overwrite(script_dir, names, (SUBTITLES_LIST,)):
            return 1
        return _subtitles_only(program, script_dir, roots, names,
                               bool(result.values.get("writeTags")),
                               wanted)

    if phase == "chapters":
        return _chapters_only(program, roots)

    if phase == "plex":
        if tooldeps.require_tools(program, ["curl", "mkvmerge", "mediainfo",
                                            "ffprobe", "ffmpeg"]):
            return 1
        return plexphase.compare_roots(roots, log,
                                       keeps_for=Run(
                                           keep_languages=kept).carry_keeps)

    if phase == "backups":
        if not _may_overwrite(script_dir, names, (BACKUPS_LIST,)):
            return 1
        return _drop_backups(program, script_dir, roots, names,
                             bool(result.values.get("writeTags")), kept)

    if phase == "tagging":
        if not _may_overwrite(script_dir, names,
                              *_tag_lists(bool(result.values.get("idList")),
                                          bool(result.values.get("writeTags")))):
            return 1
        return _tags_only(program, script_dir, roots, names,
                          bool(result.values.get("writeTags")),
                          result.values.get("idList") or "")

    # Which ffmpeg of the ones installed, before the preflight asks whether PATH
    # can reach one.
    ffmpegselect.select_ffmpeg()
    ffmpegselect.report_ffmpeg_selection()

    # curl joins the list only when there is a key for it to use: without one the
    # IMDb-id tagging is skipped with a warning of its own.
    tools = ["ffmpeg", "ffprobe", "mkvmerge", "mkvpropedit", "mediainfo"]
    if os.environ.get("tmdbApiKey"):
        tools.append("curl")
    # -A transcribes a bonus video with no dialogue subtitle through
    # transcribe-audio, in the last phase.
    if result.values.get("extrasChapters"):
        tools += [spec for spec in tooldeps.command_tools("transcribe-audio")
                  if spec not in tools]
    if tooldeps.require_tools(program, tools):
        return 1
    # Asked now, so a run whose model is not set up is refused before hours of
    # ingesting rather than found out at the last phase.
    extras_llm = None
    if result.values.get("extrasChapters"):
        extras_llm = chapterwork.model(
            program, (result.values.get("chapterInstructions") or "").strip(),
            "-A", log)
        if extras_llm is None:
            return 1

    subtitle_work = _settle_subtitle_work()
    # Only the subtitle work syncs anything, so with it off there is no
    # alignment to check and nothing to warn about how well it would be.
    ffsubsync_quality = _settle_ffsubsync_quality() if subtitle_work else "no"
    if subtitle_work:
        _warn_without_subcleaner()
    if "ocr" not in omit_phases:
        _warn_without_seconv()

    # Asked of each folder before any of them is set up for, and a folder with
    # nothing to ingest is dropped rather than ending the run: the others were
    # named in the same breath and are not answerable for it. One folder on its
    # own still gets the full refusal, which is the whole of what it was asked
    # to do.
    expected = "movies (.mkv, or a video to remux into Matroska: %s)" % (
        enums.extension_list(list(enums.SOURCE_VIDEO_EXTENSIONS)))
    ingestable = [root for root in roots
                  if rules._files_below(root, matches=lambda name:
                                        enums.lower_extension_of(name) == "mkv"
                                        or enums.lower_extension_of(name)
                                        in enums.SOURCE_VIDEO_EXTENSIONS)]
    for root in roots:
        if root not in ingestable:
            if len(roots) == 1:
                return safety.fail_no_relevant_input(root, expected)
            log('Nothing this ingest can read under "%s" - skipped' % root)
    if not ingestable:
        return 1

    ramscratch.init_ram_base()
    ram_root, status = ramscratch.ram_scratch_dir("ingestMovies")
    if status != 0:
        return 1
    ramscratch.add_exit_cleanup([ram_root])
    statusline.init_status_line()
    # The run's console, in the scratch so every worker shares its lock.
    console.Console(ram_root).activate()

    safety.init_safety_log(os.path.join(ram_root, "safetySkips.log"))
    durationcheck.init_log(os.path.join(ram_root, "lengthMismatch.log"))
    # The disks' turns, shared with the workers through the scratch; and
    # TMDb's answers kept, since the subtitles fetched ahead ask the tagging's
    # questions long before the tagging does.
    disk_turns = diskturn.init(os.path.join(ram_root, "diskTurns"))
    film_year_meter = os.path.join(ram_root, "filmYearMeter")
    tmdbclient.remember_answers()
    aifilmyear.remember_answers()
    skips = safety.RunSkipLog()
    long_names = tmdblookup.LongNames()
    safety.init_abort_flag(os.path.join(ram_root, "abortRequested"))
    safety.trap_run_abort()
    # The movies a transcription was skipped for because their name carried no
    # dot before its extension, gathered across every folder and reported at the
    # end: the name says the film cannot be told from its folder, and the film
    # is what someone has to look at.
    unfixed_movies: list = []
    unsure_commentaries: list = []
    # What the vision model reading picture subtitles was asked, over the run.
    ocr_usage = subtitleocr.Usage()
    ads_meter = os.path.join(ram_root, "subtitleAds.meter")
    # What the language model judging ambiguous audio tracks was asked.
    commentary_judge_usage = aicommentary.Usage()
    bonus_meter = os.path.join(ram_root, "bonusCategoryMeter.jsonl")
    # What the commentary-naming model was asked, over the run.
    commentary_names_usage = aicommentarynames.Usage()

    # Named above the phases a Ctrl+C can cut short, so an ingest stopped halfway
    # still recaps the renames it held back instead of leaving them buried in
    # output that scrolled away hours ago.
    def recap() -> None:
        safety.report_safety_skips()
        durationcheck.report()
        _report_long_names(long_names)
        _report_unfixed_movies(unfixed_movies)
        _report_unsure_commentaries(unsure_commentaries)
        if commentary_judge_usage.requests:
            _report_commentary_judge_usage(commentary_judge_usage)
        if ocr_usage.requests:
            _report_ocr_usage(ocr_usage)
        _report_subtitle_ads_usage(ads_meter)
        _report_bonus_category_usage(bonus_meter)
        if commentary_names_usage.requests:
            _report_commentary_names_usage(commentary_names_usage)
        spans, tally = modelmeter.gathered(film_year_meter)
        if tally.requests > 1:
            log("Undated folder year model: "
                + modelmeter.rate_line(aifilmyear.PURPOSE, spans.seconds, tally))

    safety.set_run_footer(recap)

    whisper = {}
    whisper_said: list = []
    if subtitle_work:
        # Done once, before anything is queued, so every worker inherits the
        # answer instead of probing the GPU again. Skipped when the subtitle work
        # is off: the probe IS a whisper run, so without pipx it would spend the
        # startup failing its way down the whole table to reach a conclusion
        # nothing will use. What it found is only said once there is a
        # commentary to transcribe with it: most films have none, and a
        # library without one would otherwise open on the GPU's plan for work
        # it never gets.
        from medialib.lib import whisper as whisper_lib
        whisper = whisper_lib.init_whisper_model(
            str(runlog.cpu_count()), ram_root, whisper_said.append)

    state = Run(script_dir=script_dir, ram_root=ram_root, skips=skips,
                fragments_file=fragments_file, whisper=whisper,
                whisper_said=whisper_said,
                ffsubsync_quality=ffsubsync_quality, long_names=long_names,
                unfixed_movies=unfixed_movies,
                unsure_commentaries=unsure_commentaries, disk_turns=disk_turns,
                scratch_headroom=0, ocr_usage=ocr_usage,
                commentary_judge_usage=commentary_judge_usage,
                bonus_meter=bonus_meter,
                commentary_names_usage=commentary_names_usage,
                convert_remuxes=bool(result.values.get("convertRemuxes")),
                keep_parts=keep_parts,
                omit_phases=omit_phases, extras_llm=extras_llm,
                film_year_meter=film_year_meter,
                gpu_gate=gputurn.Gate(os.path.join(ram_root, "gpuTurns")),
                keep_languages=kept, subtitle_languages=wanted)

    listed = dict(zip(roots, names, strict=True))
    try:
        with aisubtitleads.metering(ads_meter):
            for root in ingestable:
                _ingest(state, root, subtitle_work, listed[root])
    finally:
        aifilmyear.remember_answers(False)
        tmdbclient.remember_answers(False)
        diskturn.adopt("")
        ramscratch.run_exit_cleanup()
    return workerpool.exit_status(1 if durationcheck.failures() else 0)


# Every file this command leaves behind about a run goes in one folder of its
# own under logs/ in the medialib data directory, and not in the library: a run over the
# library deletes stray .txt files as junk, and these are worklists rather than
# part of the collection.
LOGS = "ingest-movies"

# Where the films TMDb could not identify are listed when -i named no file of
# its own. One file per folder given, named after it, because the lists are
# worked through by hand: two libraries' unnamed films in one file would be a
# worklist nobody could tell apart, and each folder overwriting the last one's
# file would be worse.
UNMATCHED_LIST = os.path.join(LOGS, "ingest-movies-unmatched-%s.tsv")

# And the folders holding more than one film, which no id can settle - named
# the same way and for the same reason.
AMBIGUOUS_LIST = os.path.join(LOGS, "ingest-movies-ambiguous-%s.txt")

# And what a dry run WOULD have renamed. A library of any size prints thousands
# of those lines, and a file is where they can be read through rather than
# scrolled past.
RENAMES_LIST = os.path.join(LOGS, "ingest-movies-renames-%s.txt")

# And how close the folders in the first two lists came - what TMDb was asked,
# what it offered, and why none of it was certain. A dry run only: it is what
# says whether the two lists above are the right length, and the answer is only
# worth having before anything has been renamed.
NEAR_MISS_LIST = os.path.join(LOGS, "ingest-movies-nearmisses-%s.txt")

# And the folders holding one film under several of its own titles, which is
# the one outcome nothing else records: no name changed, so the rename list is
# silent about them, and they are not a problem, so the other two are too.
ALIAS_LIST = os.path.join(LOGS, "ingest-movies-othertitles-%s.txt")

# And the renames held back because their target was already there - per folder,
# like the rest, since the fix for each is made in that folder.
CONFLICTS_LIST = os.path.join(LOGS, "ingest-movies-conflicts-%s.txt")

# And the films kept in more than one folder. One file for the whole run rather
# than one per folder: the two copies are as likely to be in two of the folders
# given as in one.
DUPLICATES_LIST = os.path.join(LOGS, "ingest-movies-duplicates.txt")

# And the subtitles a -s run found out of step with their film, or could not
# test at all: the worklist of a dry run, and under -w the record of what was
# deleted.
SUBTITLES_LIST = os.path.join(LOGS, "ingest-movies-subtitles-%s.txt")

# And the films a -sw run has finished, by id, which every -s run after it
# skips: the ffsubsync passes are what a run over a library spends its hours
# on. One file for every folder, appended to rather than replaced - a film is
# known by its id however it has since been moved or renamed.
SUBTITLES_DONE = os.path.join(LOGS, "ingest-movies-subtitles-done.txt")

# And the (old) originals a -d run kept because the improved copy failed its
# check, with the reason: the worklist of a dry run, and under -w the record
# of what was not dropped.
BACKUPS_LIST = os.path.join(LOGS, "ingest-movies-backups-%s.txt")

# And the commentary tracks a -n run named, or would name, and the films it
# left alone with the reason for each.
COMMENTARY_NAMES_LIST = os.path.join(LOGS,
                                     "ingest-movies-commentarynames-%s.txt")

# And the two lists of a -a run, one for the whole run rather than per folder.
COMMENTARY_ORPHANS_LIST = os.path.join(LOGS, "commentaryOrphans.txt")
UNFIXED_MOVIES_LIST = os.path.join(LOGS, "unfixedMovies.txt")


def _tag_lists(id_list: bool, write: bool) -> tuple[tuple, tuple]:
    """The lists a -t or -i run can write: (per folder, for the whole run).
    Under -i only the conflicts and duplicates, and the near misses only on a
    dry run - the same choices :func:`_tags_only` makes."""
    if id_list:
        return (CONFLICTS_LIST,), (DUPLICATES_LIST,)
    per_folder = (CONFLICTS_LIST, UNMATCHED_LIST, AMBIGUOUS_LIST, RENAMES_LIST,
                  ALIAS_LIST) + (() if write else (NEAR_MISS_LIST,))
    return per_folder, (DUPLICATES_LIST,)


def _may_overwrite(script_dir: str, names: list, per_folder: tuple,
                   shared: tuple = ()) -> bool:
    """Asked before a phase that writes lists runs at all: whether the ones an
    earlier run left for these folders may be replaced."""
    return overwrite.confirm_overwrite(
        [commands.logs_file(script_dir, pattern % name)
         for name in names for pattern in per_folder]
        + [commands.logs_file(script_dir, path) for path in shared])


def _preview_log(write: bool):
    """How a mode that dry-runs by default says what it found: a dry run's
    account of what it would change is its result, so -q leaves it standing;
    under -w it is a run's progress like any other."""
    if write or runlog.verbosity() >= runlog.NORMAL:
        return log
    return runlog.result


def _tags_only(program: str, script_dir: str, roots: list, names: list,
               write: bool, id_list: str) -> int:
    """The naming phase on its own: the id, the editions and a split film's
    stacking token, and not one thing else.

    A dry run unless asked otherwise, because this is the phase whose whole
    effect is the names - there is no output to inspect afterwards and compare,
    only the library it already renamed. Everything the full run sets up first -
    the RAM scratch, the whisper model, the ffmpeg it picked - belongs to work
    this mode does not do, so none of it is built.

    Two modes share this, and what they write is what tells them apart. -t is
    the pass that has nothing to go on but TMDb: it tags what it can and writes
    down everything it could not, one set of lists per folder, for someone to
    read and fill in. -i is the pass that reads a filled-in list back, and it
    writes none of those lists - they are -t's, and a run that rewrote them
    from a partial answer would lose the question. The conflicts and the
    duplicates are written by both, being a record of the run and not a
    question. What -i shows is what those hand-written ids would do, on
    screen, and -iw is what carries it out.

    Under -t every folder given is tagged in turn, each with a list of its own
    named after it. Under -i the one file someone named holds them all and is
    read once for every folder.
    """
    log = _preview_log(write)
    # First, being about what was typed rather than about the environment: a -i
    # file that cannot be read STOPS the run, the way a -f one does. Read as an
    # empty list it would throw away every id in the file someone meant and put
    # the whole library back through the lookups that already failed on it,
    # which is the one outcome -i exists to avoid.
    blank: list = []
    ids = tmdbworklists.read_id_list(id_list, blank) if id_list else {}
    if ids is None:
        sys.stderr.write('The id list "%s" cannot be read.\nNothing was '
                         "changed.\n" % id_list)
        return 1

    if not os.environ.get("tmdbApiKey"):
        sys.stderr.write("tmdbApiKey is not set, so there is nothing to tag "
                         "with.\n")
        return 1
    if tooldeps.require_tools(program, ["curl"]):
        return 1

    if id_list:
        log("Read %d hand-written id(s) from %s" % (len(ids), id_list)
            + (", and %d row(s) still blank" % len(blank) if blank else ""))

    long_names = tmdblookup.LongNames()
    imdb = imdbdata.prepare(imdbdata.directory(script_dir), log)
    log("Phase: tagging movies with IMDb ids (Plex/Jellyfin naming)"
        + ("" if write else " - DRY RUN, nothing will be renamed"))
    # Every folder's unnamed films together, for the one file -i named. Only
    # that mode collects them: without -i each folder's are written as its own
    # folder is finished.
    shared: list = []
    shared_suggestions: dict = {}
    # Every film folder the walk considered, across all the folders given: a row
    # in the id list is checked against the whole run rather than against each
    # folder in turn, or the one that named a film in the second library would
    # be called missing by the first.
    seen: set | None = set() if id_list else None
    # Every folder's id across all the folders given, since the same film kept
    # twice is as likely to be on two disks as in two corners of one.
    tagged: dict = {}
    proposal_reasons: list[ailistproposals.Reason] = []
    editions_tally = modelmeter.Tally()
    editions_spans = modelmeter.Spans()
    model_meter = (modelmeter.Spans(), modelmeter.Tally())
    for root, name in zip(roots, names, strict=True):
        if len(roots) > 1:
            log('Tagging "%s"' % root)
        unmatched: list = []
        suggestions: dict = {}
        ambiguous: list | None = None if id_list else []
        planned: list | None = None if id_list else []
        alias_titles: list | None = None if id_list else []
        near_misses: list | None = None if id_list or write else []
        skips = safety.RunSkipLog()
        # Recursive here and only here: this mode is pointed at a library, where
        # a full ingest is pointed at the folder that holds the films.
        tmdblookup.tag_plex_ids(root, log, skips, dry_run=not write, ids=ids,
                                unmatched=unmatched, recursive=True,
                                ambiguous=ambiguous, planned=planned,
                                near_misses=near_misses,
                                aliases=alias_titles, seen=seen,
                                skip=set(blank), long_names=long_names,
                                imdb=imdb, tagged=tagged,
                                suggestions=suggestions,
                                model_meter=model_meter)
        # Under -i as well: this is not one of -t's worklists but a record of
        # what the run did, and a -iw run refuses renames like any other.
        if skips.skips:
            listing = commands.logs_file(script_dir, CONFLICTS_LIST % name)
            if tmdbworklists.write_conflict_list(listing, skips.skips, root, log):
                log('%d rename(s) in "%s" were held back, the name already '
                    'taken - listed in "%s"' % (len(skips.skips), root, listing))
        if id_list:
            shared += unmatched
            shared_suggestions.update(suggestions)
            continue
        if unmatched:
            listing = commands.logs_file(script_dir, UNMATCHED_LIST % name)
            if tmdbworklists.write_id_list(listing, unmatched, None, log,
                                           suggestions=suggestions):
                suggested = sum(1 for one in unmatched if one in suggestions)
                if suggested:
                    log('%d film(s) in "%s" could not be identified (%d with '
                        'model suggestions) - listed in "%s" to review and '
                        'fill in' % (len(unmatched), root, suggested, listing))
                else:
                    log('%d film(s) in "%s" could not be identified - listed '
                        'in "%s" to fill in by hand'
                        % (len(unmatched), root, listing))
        if ambiguous:
            suggestions = aieditions.suggest_for_ambiguous(
                ambiguous, log=log, tally=editions_tally,
                spans=editions_spans)
            listing = commands.logs_file(script_dir, AMBIGUOUS_LIST % name)
            if tmdbworklists.write_ambiguous_list(
                    listing, ambiguous, root, log, suggestions=suggestions):
                log('%d folder(s) in "%s" hold more than one film - listed in '
                    '"%s"' % (len(ambiguous), root, listing))
        if planned:
            listing = commands.logs_file(script_dir, RENAMES_LIST % name)
            if tmdbworklists.write_rename_list(listing, planned, root, log):
                log('%d rename(s) in "%s" would be made - listed in "%s"'
                    % (len(planned), root, listing))
        if alias_titles:
            listing = commands.logs_file(script_dir, ALIAS_LIST % name)
            if tmdbworklists.write_alias_list(listing, alias_titles, root, log):
                log('%d folder(s) in "%s" hold one film under several of its '
                    'titles - listed in "%s"'
                    % (len(alias_titles), root, listing))
        if near_misses:
            listing = commands.logs_file(script_dir, NEAR_MISS_LIST % name)
            if tmdbworklists.write_near_miss_list(listing, near_misses, root, log):
                log('%d folder(s) in "%s" were left alone - what was asked and '
                    'what came back is in "%s"'
                    % (len(near_misses), root, listing))
        proposal_reasons.extend(ailistproposals.reasons_from_tagging(
            unmatched=unmatched,
            ambiguous=ambiguous or (),
            near_misses=near_misses or (),
            skips=skips.skips,
            root=root,
        ))

    _report_long_names(long_names)
    if editions_tally.requests:
        log("Ambiguous-editions model over the run: "
            + modelmeter.rate_line("all", editions_spans.seconds,
                                   editions_tally))
    duplicates = tmdblookup.duplicate_films(tagged)
    if duplicates:
        listing = commands.logs_file(script_dir, DUPLICATES_LIST)
        if tmdbworklists.write_duplicate_list(listing, duplicates, log):
            log('WARNING: %d film(s) are kept in more than one folder - listed '
                'in "%s"' % (len(duplicates), listing))

    # A row someone filled in that names no folder here. Said per row, and the
    # run carries on to the next: the other ids are somebody's afternoon of
    # looking things up, and one stale line is not a reason to drop them. A row
    # still BLANK is not this - those are simply the ones still to do.
    stale = sorted(set(ids) - (seen or set())) if id_list else []
    if stale:
        sys.stderr.write(
            "\nERROR: %d row(s) in %s carry an id but name no film folder "
            "that is here.\nThe id was not applied to anything. Check the "
            "name against the library, or\ndrop the row:\n"
            % (len(stale), id_list))
        for base in stale:
            sys.stderr.write('  "%s"\t%s\n' % (base, ids[base]))
        errorlog.record("error", "%d row(s) in %s carry an id but name no film "
                        "folder that is here: %s"
                        % (len(stale), id_list, ", ".join(stale[:20])),
                        files=[id_list], stack=False)

    # The ids already in the file are written back beside what is still unnamed:
    # they are the only record anywhere of a lookup someone did by hand, and
    # dropping them would un-identify the film on the very next run. Only -iw
    # rewrites it, because -i is read while the file is being filled in and a
    # dry run has no business editing the document it was handed.
    if id_list and write:
        if tmdbworklists.write_id_list(id_list, shared, ids, log,
                                       suggestions=shared_suggestions) and shared:
            log('%d film(s) could not be identified - listed in "%s" to fill '
                "in by hand" % (len(shared), id_list))

    # Once, at the end, rather than a line per film: a row left blank was never
    # asked about, so there is nothing per film to say about it.
    if id_list:
        unasked = len(set(blank) & (seen or set()))
        if unasked:
            log("%d film(s) had no id filled in and were not asked about"
                % unasked)

    if proposal_reasons:
        ailistproposals.propose(proposal_reasons, script_dir, log=log)
    if model_meter[1].requests > 1:
        log("Model time over the run (film identify):\n    %s"
            % modelmeter.rate_line(aitmdb.PURPOSE, model_meter[0].seconds,
                                   model_meter[1]))

    if not write:
        log("Dry run: nothing was renamed. Pass -w to carry these out.")
    return 0


def _subtitles_only(program: str, script_dir: str, roots: list, names: list,
                    write: bool, wanted: tuple | None = None) -> int:
    """The subtitle phase on its own, and a test of the subtitles already there.

    Every ``<movie>.xx.srt`` beside a film anywhere under each folder given is
    put to the test a downloaded one is kept by - the alignment ffsubsync finds
    has to stand out from every other offset - and, like -t, this is a DRY RUN
    unless asked otherwise: a subtitle thrown out is gone. The dry run tests a
    copy, says what each would come to and lists the ones out of step; -w syncs
    the ones in step, deletes the rest, and then downloads what that film is
    missing the way a full ingest does, which puts each download to the same
    test, before going on to the next. A subtitle thrown out here is therefore
    fetched again in the same run. Each film is announced with its place in the
    folder, so one nothing is done to is named all the same.

    Nothing else the full run does is set up: no RAM scratch, no whisper, no
    renaming, and no commentary - its transcripts are named after their track
    and are never one of the sidecars tested.
    """
    if wanted is None:
        wanted = languages.spoken_languages()
    log = _preview_log(write)
    # Which ffmpeg of the ones installed, before the preflight asks whether PATH
    # can reach one.
    ffmpegselect.select_ffmpeg()
    ffmpegselect.report_ffmpeg_selection()

    # ffsubsync reads the film's speech with ffmpeg, and ffprobe says which
    # subtitle needs converting to SubRip first. pipx runs the downloads, which
    # only -w makes.
    tools = ["ffmpeg", "ffprobe", "ffsubsync"] + (["pipx"] if write else [])
    if tooldeps.require_tools(program, tools):
        return 1

    # The test IS ffsubsync's refusal, so an ffsubsync that cannot refuse has
    # nothing to test with: every subtitle would pass, and -w would call a
    # library of wrong ones in step. The refusal below says so itself, so the
    # probe's own warning about it would only say it twice.
    ffsubsync_quality = _settle_ffsubsync_quality(judged="a subtitle",
                                                  say_unchecked=False)
    if ffsubsync_quality == "no":
        sys.stderr.write("This ffsubsync cannot refuse an alignment, so every "
                         "subtitle would pass the test.\nUpgrade ffsubsync. "
                         "Nothing was changed.\n")
        return 1

    providers = subtitlefiles.providers_to_ask() if write else ()
    download = bool(providers)
    if write and subtitlefiles.missing_login_warning(providers):
        # Said once here rather than once per film and language.
        log(subtitlefiles.missing_login_warning(providers)
            + ("" if download else ", the subtitles already here are only "
               "tested"))
    _warn_without_subcleaner()

    done = donelog.DoneLog(commands.logs_file(script_dir, SUBTITLES_DONE))
    totals = {"kept": 0, "discarded": 0, "untested": 0}
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as meter_dir:
        ads_meter = os.path.join(meter_dir, "subtitleAds.meter")
        with aisubtitleads.metering(ads_meter):
            for root, name in zip(roots, names, strict=True):
                log('Phase: testing the subtitles already beside the films in "%s"'
                    % root + (" and downloading the missing" if download else "")
                    + ("" if write else " - DRY RUN, nothing will be changed"))
                verdicts = subtitlefiles.check_subs(
                    root, rules.MAX_SYNC_OFFSET, rules.MAX_SYNC_QUALITY_OFFSET,
                    ffsubsync_quality, write, log, providers or None, done,
                    wanted=wanted)
                for verdict, found in verdicts.items():
                    totals[verdict] += len(found)
                _write_subtitle_list(commands.logs_file(script_dir,
                                                        SUBTITLES_LIST % name),
                                     root, verdicts, write)

        log(_subtitle_totals(totals))
        _report_subtitle_ads_usage(ads_meter)
    if not write:
        # What -w would do to THESE subtitles: syncing the ones in step and
        # throwing out the rest are each only promised where there are some.
        steps = []
        if totals["kept"]:
            steps.append("sync the subtitles in step")
        if totals["discarded"]:
            steps.append("throw out the ones out of step")
        steps.append("download what is missing")
        log("Dry run: nothing was changed. Pass -w to %s."
            % (", ".join(steps[:-1]) + " and " + steps[-1] if len(steps) > 1
               else steps[0]))
    return 0


def _subtitle_totals(totals: dict) -> str:
    """The -s run's closing count. The in-step and out-of-step figures are
    always given, a zero being the answer to the question the run was asked;
    the untested one only when some could not be tested, and a run that found
    no subtitle at all says that rather than three zeros."""
    if not any(totals.values()):
        return "No subtitle found beside any film"
    line = "%d subtitle(s) in step, %d out of step" % (totals["kept"],
                                                      totals["discarded"])
    if totals["untested"]:
        line += ", %d could not be tested" % totals["untested"]
    return line


def _drop_backups(program: str, script_dir: str, roots: list, names: list,
                  write: bool, kept: tuple, items=None,
                  backups_list: str = "") -> int:
    """The drop-backups sweep: the "(old)" originals kept beside the improved
    copies, asked the three things the copy was asked by, and dropped where it
    stands up to them.

    A dry run unless -w: the answer for each original is the check's - dropped
    or not, and why not. With -w the copy that passes is tagged first, so a
    later run does not remux the film again, and only then is the original
    dropped: a tag that cannot be written keeps the original, since it is what
    would then stand in for it.

    ``items`` and ``backups_list`` are another command's walker and list
    (ingest-series'), where it runs this sweep over its own files.
    """
    tools = ["mkvmerge", "ffprobe"] + (["mkvpropedit"] if write else [])
    if tooldeps.require_tools(program, tools):
        return 1
    log = _preview_log(write)
    dropped = 0
    held_back = 0
    for root, name in zip(roots, names, strict=True):
        log('Phase: checking the "(old)" originals kept beside the improved '
            'copies in "%s"' % root
            + ("" if write else " - DRY RUN, nothing will be changed"))
        held: list = []
        candidates = convertphase.drop_candidates([root], items)
        if not candidates:
            log("  No (old) original kept beside an improved copy")
        for movie, old in candidates:
            place = "./" + os.path.relpath(old, root)
            reason = convertphase.backup_is_whole(movie, old, kept)
            if not reason and write:
                failure = convertphase.mark_ingested(movie)
                if failure:
                    reason = "the ingested tag could not be written: " + failure
            if reason:
                log("  %s - %s, %s"
                    % (place, "kept" if write else "would be kept", reason))
                held.append((place, reason))
                held_back += 1
            else:
                if write:
                    safety.remove_quietly(old)
                log("  %s - %s" % (place, "dropped" if write
                                   else "would be dropped"))
                dropped += 1
        _write_backup_list(commands.logs_file(script_dir, (backups_list
                                                           or BACKUPS_LIST)
                                              % name),
                           root, held, write)
        safety.exit_if_aborted()
    if not write:
        if dropped:
            log("Dry run: nothing was changed. Pass -w to drop the %d "
                "original%s." % (dropped, "s" if dropped != 1 else ""))
        return 0
    if dropped and held_back:
        log("Dropped %d (old) original%s; %d kept, the copy failing its "
            "check." % (dropped, "s" if dropped != 1 else "", held_back))
    elif dropped:
        log("Dropped %d (old) original%s."
            % (dropped, "s" if dropped != 1 else ""))
    elif held_back:
        log("No (old) original dropped: %d kept, the copy failing its check."
            % held_back)
    return 0


def _write_backup_list(listing: str, root: str, held: list,
                       write: bool) -> None:
    """The (old) originals one folder kept because the improved copy failed
    its check, with the reason. A folder that dropped everything, or had
    nothing to check, leaves no list - and removes the one an earlier run left,
    which would otherwise read as still standing."""
    if not held:
        try:
            os.remove(listing)
        except OSError:
            pass
        return
    with open(listing, "w", encoding="utf-8") as handle:
        handle.write("# %s, the copy failing its check:\n"
                     % ("Kept" if write else "Would be kept"))
        for place, reason in held:
            handle.write(place + "\n")
            handle.write("    " + reason + "\n")
    log('%d (old) original(s) in "%s" %s - listed in "%s"'
        % (len(held), root, "kept" if write else "would be kept", listing))


def _layout_only(program: str, script_dir: str, roots: list,
                 fragments_file: str) -> int:
    """The layout phase on its own: what a full ingest does first and what
    every later phase leans on, and nothing after it - the junk deleted, every
    video remuxed into Matroska, each loose film given a folder, the bonus
    material sorted into the folders Plex reads, the folder, movie and
    subtitle names cleaned, the subtitles moved beside their film and a
    mangled movie name conformed to its folder's. No track is touched, nothing
    is downloaded or transcribed, and no film is tagged with an id."""
    if tooldeps.require_tools(program, ["ffprobe", "mkvmerge", "mediainfo"]):
        return 1
    ramscratch.init_ram_base()
    ram_root, status = ramscratch.ram_scratch_dir("ingestMovies")
    if status != 0:
        return 1
    ramscratch.add_exit_cleanup([ram_root])
    safety.init_safety_log(os.path.join(ram_root, "safetySkips.log"))
    safety.init_abort_flag(os.path.join(ram_root, "abortRequested"))
    safety.trap_run_abort()
    bonus_meter = os.path.join(ram_root, "bonusCategoryMeter.jsonl")
    state = Run(script_dir=script_dir, ram_root=ram_root,
                skips=safety.RunSkipLog(), fragments_file=fragments_file,
                bonus_meter=bonus_meter)

    def footer() -> None:
        safety.report_safety_skips()
        _report_bonus_category_usage(bonus_meter)

    safety.set_run_footer(footer)
    try:
        for root in roots:
            log("Laying out: " + root)
            _lay_out(state, root)
            log("Phase: moving and renaming pre-existing subtitles")
            subtitlefiles.move_subs(root)
            subtitlefiles.rename_subs(root, state.skips)
            rules.cleanup(root)
            log("Phase: checking for folders without a movie")
            check_folders(root)
            safety.exit_if_aborted()
        safety.print_run_footer()
    finally:
        ramscratch.run_exit_cleanup()
    return 0


def _roles_only(program: str, roots: list) -> int:
    """The subtitle roles phase on its own: every subtitle of every film below
    each folder given measured, and its forced and SDH flags put right where
    the file says otherwise, in place with mkvpropedit. No other flag, name or
    title is touched."""
    if tooldeps.require_tools(program, ["mkvmerge", "mkvpropedit",
                                        "mkvextract", "ffprobe", "mediainfo"]):
        return 1
    changed = 0
    for root in roots:
        log('Phase: measuring the subtitle roles of the films in "%s"' % root)
        changed += rules.update_roles(root)
        safety.exit_if_aborted()
    log("Subtitle roles: %d film(s) had flags put right" % changed)
    return 0


def _ocr_only(program: str, script_dir: str, roots: list,
              wanted: tuple | None, items=None) -> int:
    """The picture-subtitle phase on its own: each main film's picture
    subtitles in the spokenLanguages setting's languages read into the
    "<movie>.xx.srt" sidecars it has none of, by seconv. The sidecars are left
    beside the films rather than muxed in; a full ingest muxes them in."""
    if not subtitleocr.available():
        sys.stderr.write("seconv is not installed, so there is no OCR engine "
                         "to read picture subtitles with.\n")
        return 1
    ffmpegselect.select_ffmpeg()
    ffmpegselect.report_ffmpeg_selection()
    if tooldeps.require_tools(program, ["ffmpeg", "ffprobe", "mkvmerge",
                                        "mediainfo"]):
        return 1
    ramscratch.init_ram_base()
    ram_root, status = ramscratch.ram_scratch_dir("ingestMovies")
    if status != 0:
        return 1
    ramscratch.add_exit_cleanup([ram_root])
    safety.init_abort_flag(os.path.join(ram_root, "abortRequested"))
    safety.trap_run_abort()
    usage = subtitleocr.Usage()
    state = Run(script_dir=script_dir, ram_root=ram_root,
                subtitle_languages=wanted, ocr_usage=usage)
    try:
        for root in roots:
            log('Phase: reading the picture subtitles of the films in "%s"'
                % root)
            for movie in (items or main_movies)(root):
                if safety.abort_requested():
                    break
                tracks = rules._identify(movie)
                if not tracks:
                    continue
                rules._object_flags(movie, tracks)
                state.read_image_subtitles(movie, os.path.splitext(movie)[0],
                                           tracks, log)
            safety.exit_if_aborted()
    finally:
        if usage.requests:
            _report_ocr_usage(usage)
        ramscratch.run_exit_cleanup()
    return 0


def _extras_chapters_only(program: str, script_dir: str, roots: list,
                          instructions: str) -> int:
    """The extras' chapters phase on its own: every bonus video below each
    folder given that has no chapters is given some worked out by the chapter
    model from what is said in it, written in place with mkvpropedit - what -A
    does beside a full ingest. -P adds instructions for the model."""
    if tooldeps.require_tools(program, tooldeps.command_tools("transcribe-audio")
                              + ["ffprobe", "mkvmerge", "mkvpropedit"]):
        return 1
    llm = chapterwork.model(program, instructions, "-O extras-chapters", log)
    if llm is None:
        return 1
    ramscratch.init_ram_base()
    ram_root, status = ramscratch.ram_scratch_dir("ingestMovies")
    if status != 0:
        return 1
    ramscratch.add_exit_cleanup([ram_root])
    safety.init_abort_flag(os.path.join(ram_root, "abortRequested"))
    safety.trap_run_abort()
    state = Run(script_dir=script_dir, ram_root=ram_root)
    try:
        for root in roots:
            films = extras(root)
            log('Phase: chaptering the %d extra(s) in "%s"'
                % (len(films), root))
            if not films:
                continue
            chaptering = lanes.ChapterLane(
                films, lambda movie, whisper, _root=root: _chapter_extra(
                    state, _root, llm, movie, whisper), log)
            chaptering.start()
            chaptering.finish()
            safety.exit_if_aborted()
    finally:
        ramscratch.run_exit_cleanup()
    return 0


def _chapters_only(program: str, roots: list) -> int:
    """The chapter phase on its own: every tagged film under each folder given
    that has no chapters, or numbered ones a named set can replace, looked up
    in the ChapterDB archive and written in place."""
    if tooldeps.require_tools(program, ["ffprobe", "curl", "mkvpropedit"]):
        return 1
    totals: dict = {}
    for root in roots:
        log('Phase: looking up chapters for the films in "%s"' % root)
        for verdict, films in _queued_chapters(root).items():
            totals[verdict] = totals.get(verdict, 0) + len(films)
        safety.exit_if_aborted()
    _report_chapters(totals)
    return 0


def _queued_chapters(root: str) -> dict:
    """One folder's chapters, looked up and written at once: the lookup,
    paced to the archive, is the producer of a queue of prepared items, and
    each film it has found a set for is written by a worker while it goes on
    to the next - so the lookup, which is what the run waits for, never
    waits for a write."""
    outcome = chapterdb.empty_outcome()
    found: list = []

    def prepared():
        for movie, verdict, existing, chosen in chapterdb.findings(root, log):
            if verdict != "found":
                outcome[verdict].append(movie)
                continue
            found.append(movie)
            yield movie, (movie, existing, chosen)

    verdicts = _apply_as_prepared(prepared(), _write_chapter_set)
    for movie, verdict in zip(found, verdicts, strict=True):
        outcome[verdict or "failed"].append(movie)
    return outcome


def _write_chapter_set(work: tuple) -> str:
    movie, existing, chosen = work
    return chapterdb.apply_set(movie, existing, chosen, log)


def _chapter_phase(root: str, ahead: dict, meter_file: str = "") -> None:
    """The full ingest's chapter lookup, which needs curl and nothing that
    would stop the rest of the run without it - asked of the pages its
    research fetched while the run did everything else."""
    if "chapters" not in ahead:
        log("Phase: looking up chapters - SKIPPED (curl is not installed)")
        return
    log("Phase: looking up chapters for films without named ones")
    ahead["chapters"].finish(log)
    outcome = chapterdb.add_chapters(root, log, ahead["chapter pages"],
                                     meter_file=meter_file)
    _report_chapters({verdict: len(films)
                      for verdict, films in outcome.items()})
    if meter_file:
        spans, tally = modelmeter.gathered(meter_file)
        if tally.requests > 1:
            log("Chapter model over the run: "
                + modelmeter.rate_line("all", spans.seconds, tally))


def extras(root: str) -> list:
    """The videos under the extras folders of ``root``, in the order they are
    walked: bonus material, never a film's main movie."""
    found: list = []
    for directory in [root] + rules._folders_below(root):
        if not rules.is_bonus_folder(directory):
            continue
        for path in rules._files_below(
                directory, matches=lambda name: name.endswith(".mkv")):
            if path not in found:
                found.append(path)
    return found


def _chapter_extra(state, root: str, llm, movie: str, whisper: bool) -> str:
    """One extra chaptered and written, and what came of it for the chapter
    lane: "done", "left", or "later" for one that is yet to be transcribed.

    The chapters are all that is kept: mkvpropedit edits a file's chapters in
    place and cannot add the transcript as a subtitle, so the transcript the
    work made is left in the scratch it is removed with."""
    label = os.path.relpath(movie, root)
    scratch = tempfile.mkdtemp(prefix="extra-chapters-", dir=state.ram_root)
    try:
        # A model served from this machine or its network may be on the card
        # whisper is using; a hosted one never is.
        on_gpu = llm.traits.local
        done = chapterwork.chapter(
            movie, scratch, llm, label, state.script_dir, log,
            allow_audio=whisper, disk=lambda: diskturn.turn(movie),
            gpu=(lambda: _gpu_claim(state, "llm", _llm_vram_mib()))
            if on_gpu else contextlib.nullcontext)
        if isinstance(done, chapterwork.Deferred):
            return "later"
        if done is None or not done.marks:
            return "left"
        chosen = chapterdb.ChapterSet(
            "", "", "", "", 0, 0.0,
            tuple((start / 1000, title) for start, title in done.marks))
        if not chapterdb.write_chapters(movie, chosen):
            log("WARNING: mkvpropedit could not write the chapters, left as "
                "it was: " + movie)
            return "left"
        log("Chapters written for the extra: " + movie)
        return "done"
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def _plex_phase(root: str, state=None, *,
                cut_entries: list | None = None,
                cut_suggestions: dict[str, list[str]] | None = None,
                meter_file: str = "") -> None:
    """The films as this run leaves them, held up against the Plex library's
    copies of them - last, once the names, tracks and chapters are final, and
    each said with what it carried over from its copy."""
    if "plex" in getattr(state, "omit_phases", frozenset()):
        log("Phase: comparing with the Plex library - OMITTED (-o plex)")
        return
    if not _has_tool("curl"):
        log("Phase: comparing with the Plex library - SKIPPED (curl is not "
            "installed)")
        return
    log("Phase: comparing with the Plex library")
    carry = getattr(state, "carry", None)
    plexphase.compare_roots([root], log,
                            keeps_for=state.carry_keeps if state else None,
                            carried=carry.plans if carry is not None else None,
                            keep_parts=getattr(state, "keep_parts",
                                               frozenset()),
                            cut_entries=cut_entries,
                            cut_suggestions=cut_suggestions,
                            meter_file=meter_file)


# How each verdict of the chapter lookup is counted in its closing line.
_CHAPTER_VERDICTS = (("added", "given chapters"),
                     ("replaced", "had numbered ones replaced"),
                     ("kept", "already named"),
                     ("unmatched", "with no set that fits"),
                     ("untagged", "untagged"), ("failed", "failed"))


def _report_chapters(totals: dict) -> None:
    """The chapter lookup's closing count: only the verdicts some film came
    to, and a run that found no film at all says that rather than six
    zeros."""
    parts = [(totals[verdict], said)
             for verdict, said in _CHAPTER_VERDICTS if totals.get(verdict)]
    if not parts:
        log("Chapters: no film found")
        return
    log("Chapters: " + ", ".join(
        ("%d film(s) %s" if index == 0 else "%d %s") % part
        for index, part in enumerate(parts)))


def _write_subtitle_list(listing: str, root: str, verdicts: dict,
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


def _film_id_tag(movie: str) -> str:
    """The ``{tmdb-...}`` or ``{imdb-...}`` tag on ``movie`` or its folder,
    or "" when neither carries one."""
    for candidate in (os.path.basename(os.path.dirname(movie)),
                      os.path.splitext(os.path.basename(movie))[0]):
        _base, tag = plexnames.untagged_base(candidate)
        if tag:
            return tag
    return ""


def _make_dvdcompare_site(script_dir: str, log_fn,
                          usage: aicommentarynames.Usage | None,
                          film_tags: dict[tuple[str, str], str]) -> dvdcompare.Site:
    """A dvdcompare.net site whose ambiguous disc-page picks fall back to the
    commentary-names model when it is enabled and configured."""
    def choose_page(fitting, title: str, year: str, kind: str) -> tuple[str, str]:
        if not aicommentarynames.enabled():
            return "", ""
        models, _why = llmroster.optional(llmroster.COMMENTARY_NAMES)
        if not models:
            return "", ""
        tag = film_tags.get((title, year), "")
        info = tmdbidentify.film_info(title, year, tag)
        return aicommentarynames.pick_page(
            fitting, title, year, kind,
            tmdb_id=info.tmdb, imdb_id=info.imdb, aliases=info.aliases,
            models=models, usage=usage, log=log_fn)

    return dvdcompare.Site(dvdcompare.directory(script_dir), log_fn,
                           choose_page=choose_page)


def _commentary_names(roots: list, names: list, write: bool, lookup,
                      fragments_file: str, script_dir: str,
                      queued: bool = False, *,
                      site: dvdcompare.Site | None = None,
                      usage: aicommentarynames.Usage | None = None,
                      film_tags: dict[tuple[str, str], str] | None = None,
                      whisper: dict | None = None,
                      whisper_provider=None) -> int:
    """The commentary naming phase on its own: a film whose commentary tracks
    are only numbered has them named after who is speaking in each, read from
    the disc database - and nothing else is done.

    A DRY RUN unless asked otherwise, like -t: a name put on the wrong track is
    what this phase must never do, and the dry run is where its refusals are
    read. Every folder given leaves a list of what was named and what was left
    alone, and why. ``lookup`` is the database, asked ``(title, year, kind
    of disc)`` and answering with the film's releases or None. ``queued``
    renames each film while the database is asked about the next.
    """
    proposal_reasons: list[ailistproposals.Reason] = []
    for root, name in zip(roots, names, strict=True):
        log('Phase: naming numbered commentary tracks in "%s"' % root
            + ("" if write else " - DRY RUN, nothing will be renamed"))
        _commentary_names_in(root, name, write, lookup, fragments_file,
                             script_dir, queued,
                             proposal_reasons=proposal_reasons,
                             site=site, usage=usage,
                             film_tags=film_tags, whisper=whisper,
                             whisper_provider=whisper_provider)
        safety.exit_if_aborted()
    if proposal_reasons:
        ailistproposals.propose(proposal_reasons, script_dir,
                                log=_preview_log(write))
    if usage is not None and usage.requests:
        _report_commentary_names_usage(usage)
    if not write:
        log("Dry run: nothing was renamed. Pass -w to carry these out.")
    return 0


def _commentary_names_in(root: str, name: str, write: bool, lookup,
                         fragments_file: str, script_dir: str,
                         queued: bool = False,
                         proposal_reasons: list | None = None, *,
                         site: dvdcompare.Site | None = None,
                         usage: aicommentarynames.Usage | None = None,
                         film_tags: dict[tuple[str, str], str] | None = None,
                         whisper: dict | None = None,
                         whisper_provider=None, films=None,
                         names_list: str = "", by_show: bool = False) -> None:
    """One folder's commentary tracks named, or what would be, and its list
    written. ``films`` and ``names_list`` are another command's files - as
    ``(file, the title and year it is named for)`` - and list
    (ingest-series': its episodes, named for their show). Under ``by_show``,
    the files named for one title and year are named from their speakers'
    introductions together, in batches across them, once the last is read.

    Queued, the naming is a queue of prepared items: working out each film's
    names - the database asked at its polite pace - is the producer, and each
    film whose names are settled is renamed by a worker while the producer
    goes on to the next. The database is what the run waits for, and it is
    never kept waiting for a rename. Unqueued, each film is renamed as it is
    settled: the full ingest's way, whose research asked the database long
    before.
    """
    log = _preview_log(write)
    named: list = []
    refused: list = []
    refusal_contexts: dict[str, list[str]] = {}
    planned: list = []

    def outcome(relative: str, plan, why: str, context: list[str],
                later: bool = False):
        if plan is None:
            if why:
                log("  %sleft alone: %s"
                    % (relative + " " if later else "", why))
                if why not in _QUIET_REFUSALS:
                    refused.append((relative, why))
                    if context:
                        refusal_contexts[relative] = context
            return
        yield relative, plan

    # Under by_show, the episodes of one show left to be named from their
    # speakers' introductions wait for the show's last, and are asked about
    # together (aicommentarynames.names_from_intros).
    waiting: list[tuple[str, _IntroAsk, list[str]]] = []

    def asked():
        intros = [intro for _relative, ask, _context in waiting
                  for intro in ask.intros]
        answers = aicommentarynames.names_from_intros(
            intros, title=waiting[0][1].title, year=waiting[0][1].year,
            usage=usage, log=log)
        start = 0
        for relative, ask, context in waiting:
            part = answers[start:start + len(ask.intros)]
            start += len(ask.intros)
            plan, why = ask.finish(part)
            yield from outcome(relative, plan, why, context, later=True)
        waiting.clear()

    def plans():
        found = list(films(root) if films is not None
                     else _commentary_films(root))
        for index, (movie, base) in enumerate(found, start=1):
            log(runlog.film_header(index, len(found), root, movie))
            context: list[str] = []
            plan, why = _plan_commentary_names(
                movie, base, lookup, fragments_file,
                context_out=context if proposal_reasons is not None else None,
                site=site, usage=usage, film_tags=film_tags,
                whisper=whisper, whisper_provider=whisper_provider,
                defer=by_show)
            relative = "./" + os.path.relpath(movie, root)
            if isinstance(plan, _IntroAsk):
                if waiting and (waiting[0][1].title, waiting[0][1].year) != (
                        plan.title, plan.year):
                    yield from asked()
                log("  its commentary openings wait to be asked about with "
                    "the rest of the show's")
                waiting.append((relative, plan, context))
                continue
            yield from outcome(relative, plan, why, context)
        if waiting:
            yield from asked()

    if not write:
        named = [(relative, plan["lines"]) for relative, plan in plans()]
    elif not queued:
        for relative, plan in plans():
            failure = _carry_out_commentary_names(plan)
            if failure:
                refused.append((relative, failure))
            else:
                named.append((relative, plan["lines"]))
    else:
        def prepared():
            for relative, plan in plans():
                planned.append((relative, plan))
                yield plan["movie"], plan

        failures = _apply_as_prepared(prepared(), _carry_out_commentary_names)
        for (relative, plan), failure in zip(planned, failures, strict=True):
            if failure is None:
                refused.append((relative, "the rename was never carried out"))
            elif failure:
                refused.append((relative, failure))
            else:
                named.append((relative, plan["lines"]))
    _write_commentary_names_list(
        commands.logs_file(script_dir, (names_list or COMMENTARY_NAMES_LIST)
                           % name),
        root, named, refused, write)
    if proposal_reasons is not None and refused:
        proposal_reasons.extend(ailistproposals.reasons_from_commentary(
            refused, refusal_contexts))


def _commentary_films(root: str):
    """Every film under ``root`` whose commentaries could be named, as
    ``(movie, the folder's name without its id)``: the one film of each folder
    that is not bonus material."""
    for directory in [root] + rules._folders_below(root):
        if rules.is_bonus_folder(directory):
            continue
        base, _tag = plexnames.untagged_base(os.path.basename(
            directory.rstrip("/")))
        entries = [entry for entry in rules._names_in(directory)
                   if os.path.isfile(os.path.join(directory, entry))]
        for film in plexnames.one_film_in(base, entries):
            yield os.path.join(directory, film), base


# The reasons a film is left alone that are not worth a line in the list: it
# has nothing to name, or somebody already named it. They are still said under
# the film's header as the walk passes it.
_QUIET_REFUSALS = ("no commentary track", "a commentary track already has a name")


def _commentary_film(movie: str, base: str) -> tuple:
    """What naming a film's commentaries starts from, the database not yet
    asked: ((tracks, its commentaries, those as the naming reads them, title,
    year, kind of disc), "") - or (None, why not)."""
    tracks = rules._identify(movie)
    commentaries = [track for track in tracks
                    if track.is_audio and track.is_commentary]
    file_tracks = [commentarynames.FileCommentary(track.id, track.name)
                   for track in commentaries]
    ordered, why = commentarynames.order_file_commentaries(file_tracks)
    if not ordered:
        return None, why

    year = plexnames.year_of(base)
    title = plexnames.untitled_base(base, year).strip()
    video = next((track for track in tracks if track.is_video), None)
    width, _x, height = (video.dimensions if video else "").partition("x")
    kind = commentarynames.disc_format(width, height)
    return (tracks, commentaries, file_tracks, title, year, kind), ""


def _commentary_questions(root: str, lookup,
                          film_tags: dict[tuple[str, str], str] | None = None) -> None:
    """Every film under ``root`` with commentaries to name asked about, and
    nothing else done: the full ingest's research, on a thread of its own."""
    for movie, base in _commentary_films(root):
        if safety.abort_requested():
            return
        film, _why = _commentary_film(movie, base)
        if film is not None and film[5]:
            if film_tags is not None:
                tag = _film_id_tag(movie)
                if tag:
                    film_tags[(film[3], film[4])] = tag
            lookup(*film[3:])


def _srt_opening_excerpt(srt: str, limit: int = 200) -> str:
    """Spoken opening lines of an SRT transcript, stripped of cue numbers and
    timestamps, for list-proposal context."""
    words: list[str] = []
    for raw in (srt or "").splitlines():
        line = raw.strip()
        if not line or line.isdigit() or "-->" in line:
            continue
        words.append(line)
        if sum(len(part) + 1 for part in words) >= limit:
            break
    text = " ".join(words)
    return text[:limit]


def _commentary_refusal_context(releases, kind: str,
                                transcripts: dict) -> list[str]:
    """Brief listed commentary descriptions and transcript openings explaining
    why commentary naming refused a film."""
    notes: list[str] = []
    if releases:
        seen_descriptions: set[str] = set()
        for release in releases:
            for disc in getattr(release, "discs", ()):
                if kind and getattr(disc, "format", "") != kind:
                    continue
                for description in getattr(disc, "commentaries", ()):
                    if description and description not in seen_descriptions:
                        seen_descriptions.add(description)
                        notes.append("listed: %s" % description)
                        if len(notes) >= 3:
                            break
                if len(notes) >= 3:
                    break
            if len(notes) >= 3:
                break
    for track_id, srt in list(transcripts.items())[:3]:
        excerpt = _srt_opening_excerpt(srt)
        if excerpt:
            notes.append("transcript (%s): %s" % (track_id, excerpt))
    return notes


def _plan_commentary_names(movie: str, base: str, lookup,
                           fragments_file: str,
                           context_out: list[str] | None = None, *,
                           site: dvdcompare.Site | None = None,
                           usage: aicommentarynames.Usage | None = None,
                           film_tags: dict[tuple[str, str], str] | None = None,
                           fallback=None,
                           intro_namer=None,
                           transcribe_opening=None,
                           extract_subtitle=None,
                           whisper: dict | None = None,
                           whisper_provider=None,
                           defer: bool = False) -> tuple:
    """How one film's commentary tracks are to be named, said and not yet
    done: (the plan, "") - the renames as lines, and what carries them out -
    or (None, why not). Under ``defer``, a film left to be named from its
    speakers' introductions is not asked about yet: its :class:`_IntroAsk`
    stands in the plan's place."""
    tracks = rules._identify(movie)
    commentaries = [track for track in tracks
                    if track.is_audio and track.is_commentary]
    file_tracks = [commentarynames.FileCommentary(track.id, track.name)
                   for track in commentaries]
    ordered, order_why = commentarynames.order_file_commentaries(file_tracks)

    year = plexnames.year_of(base)
    title = plexnames.untitled_base(base, year).strip()
    video = next((track for track in tracks if track.is_video), None)
    width, _x, height = (video.dimensions if video else "").partition("x")
    kind = commentarynames.disc_format(width, height)

    stem = os.path.splitext(movie)[0]
    directory = os.path.dirname(movie) or "."
    entries = rules._names_in(directory)
    movie_stem = os.path.basename(stem)

    if not ordered:
        groups = commentarynames.generic_groups(tracks, entries, movie_stem)
        if not groups or (intro_namer is None
                          and not aicommentarynames.available()):
            return None, order_why
        return _plan_commentary_names_from_intro(
            movie, tracks, groups, entries, movie_stem, fragments_file,
            title=title, year=year, fallback_reason=order_why,
            usage=usage, intro_namer=intro_namer,
            transcribe_opening=transcribe_opening,
            extract_subtitle=extract_subtitle,
            whisper=whisper, whisper_provider=whisper_provider, defer=defer)

    if film_tags is not None:
        tag = _film_id_tag(movie)
        if tag:
            film_tags[(title, year)] = tag
    releases = lookup(title, year, kind) if kind else None
    site_notes = (site.page_notes(title, year, kind)
                  if site is not None and kind else ())

    if fallback is None:
        def _fallback(ordered, candidates, texts, film_title):
            return aicommentarynames.match_tracks(
                ordered, candidates, texts, film_title,
                year=year, disc_kind=kind, usage=usage, log=log)
        fallback = _fallback

    transcripts = _commentary_transcripts(stem, file_tracks)
    decision = commentarynames.decide(
        file_tracks, releases, kind, transcripts, title,
        fallback=fallback)
    notes = tuple(note for note in (*site_notes, decision.model_note) if note)
    if decision.names:
        return _commentary_rename_plan(movie, tracks, commentaries,
                                       list(decision.names), fragments_file,
                                       decision.source, model_notes=notes)

    reason = decision.reason
    if notes:
        reason = "%s; %s" % (reason, "; ".join(notes))
    groups = commentarynames.generic_groups(tracks, entries, movie_stem)
    if groups and (intro_namer is not None or aicommentarynames.available()):
        def settled(intro_plan, intro_why) -> tuple:
            if intro_plan is not None:
                return intro_plan, ""
            if context_out is not None and intro_why not in _QUIET_REFUSALS:
                context_out.extend(_commentary_refusal_context(
                    releases, kind, transcripts))
            return None, intro_why

        intro_plan, intro_why = _plan_commentary_names_from_intro(
            movie, tracks, groups, entries, movie_stem, fragments_file,
            title=title, year=year, fallback_reason=reason,
            prior_notes=notes, usage=usage, intro_namer=intro_namer,
            transcribe_opening=transcribe_opening,
            extract_subtitle=extract_subtitle,
            whisper=whisper, whisper_provider=whisper_provider, defer=defer)
        if isinstance(intro_plan, _IntroAsk):
            finish = intro_plan.finish
            intro_plan.finish = lambda answers: settled(*finish(answers))
            return intro_plan, ""
        return settled(intro_plan, intro_why)
    if context_out is not None and decision.reason not in _QUIET_REFUSALS:
        context_out.extend(_commentary_refusal_context(
            releases, kind, transcripts))
    return None, reason


def _sidecar_text_rank(filename: str) -> tuple[int, str]:
    """Sort key preferring English text sidecar subtitles over other languages
    so equivalent translations are analysed once from the clearest source."""
    lowered = filename.lower()
    if ".en." in lowered or ".eng." in lowered or "(en)" in lowered:
        return (0, filename)
    return (1, filename)


def _embedded_subtitle_rank(track) -> tuple[int, str]:
    """Sort key preferring English embedded text subtitle tracks."""
    lang = (getattr(track, "language", "") or "").lower()
    name = (getattr(track, "name", "") or "").lower()
    if lang in ("en", "eng") or "(en)" in name or "english" in name:
        return (0, str(track.id))
    return (1, str(track.id))


def _extract_embedded_subtitle(movie: str, track_id: str) -> str:
    """Extract one embedded text subtitle track from ``movie`` and return its
    text, or ``""`` when extraction fails."""
    scratch = tempfile.mkdtemp(prefix="ingest-movies-subintro-")
    try:
        target = os.path.join(scratch, "track.sub")
        failure = rules._run_capture(
            ["mkvextract", movie, "tracks", "%s:%s" % (track_id, target)])
        if failure or not os.path.isfile(target):
            return ""
        with open(target, encoding="utf-8", errors="replace") as handle:
            return handle.read()
    except OSError:
        return ""
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def _plan_commentary_names_from_intro(
        movie: str, tracks: list,
        groups: list[commentarynames.CommentaryGroup],
        entries: list[str], movie_stem: str, fragments_file: str, *,
        title: str, year: str, fallback_reason: str,
        prior_notes: tuple[str, ...] = (),
        usage: aicommentarynames.Usage | None = None,
        intro_namer=None, transcribe_opening=None, extract_subtitle=None,
        whisper: dict | None = None, whisper_provider=None,
        defer: bool = False) -> tuple:
    """Name generically labelled commentary groups (``Commentary`` /
    ``Commentary N``) from speaker introductions in their first 5 minutes.

    Each :class:`commentarynames.CommentaryGroup` bundles equivalent audio,
    embedded subtitle (all languages) and sidecar subtitle (all languages)
    surfaces so the opening 5 minutes are obtained and analysed **once** per
    group and the resolved name is applied to every surface in the group.

    The film's groups are asked about together
    (:func:`aicommentarynames.names_from_intros`), or, given ``intro_namer``,
    one at a time through it. Under ``defer``, they are not asked yet: an
    :class:`_IntroAsk` is returned in the plan's place.
    """
    directory = os.path.dirname(movie) or "."
    by_id = {track.id: track for track in tracks}
    types = [track.type for track in tracks]
    position_by_id = {track.id: pos for pos, track in enumerate(tracks, start=1)}
    extract = extract_subtitle or _extract_embedded_subtitle

    openings: dict[str, str] = {}
    need_audio: list[tuple[commentarynames.CommentaryGroup,
                           commentarydetection.AudioTrack]] = []

    for group in groups:
        opening = ""
        text_sidecars = [
            name for name in group.sidecars
            if name.rsplit(".", 1)[-1].lower()
            in commentarynames.TEXT_SUBTITLE_EXTENSIONS
        ]
        for filename in sorted(text_sidecars, key=_sidecar_text_rank):
            try:
                with open(os.path.join(directory, filename),
                          encoding="utf-8", errors="replace") as handle:
                    raw = handle.read()
            except OSError:
                continue
            opening = commentarynames.opening_subtitle_text(
                raw, limit=commentarynames.INTRO_SAMPLE_SECONDS)
            if opening:
                break

        if not opening and group.subtitle_ids:
            text_subs = [
                by_id[tid] for tid in group.subtitle_ids
                if tid in by_id
                and subtitletracks.subtitle_form(by_id[tid].codec) == "text"
            ]
            for sub in sorted(text_subs, key=_embedded_subtitle_rank):
                raw = extract(movie, sub.id)
                opening = commentarynames.opening_subtitle_text(
                    raw, limit=commentarynames.INTRO_SAMPLE_SECONDS)
                if opening:
                    break

        if opening:
            openings[group.key] = opening
        elif group.audio_ids:
            audio_id = group.audio_ids[0]
            track = by_id.get(audio_id)
            if track is not None:
                need_audio.append((
                    group,
                    commentarydetection.AudioTrack(
                        track.id,
                        rules.audio_stream_index(position_by_id[track.id],
                                                 types),
                        track.channels,
                        "" if track.name == "null" else track.name,
                        track.is_commentary,
                        track.visual_impaired == "true"),
                ))

    if need_audio:
        audio_tracks = [audio for _group, audio in need_audio]
        measures: dict[str, commentarydetection.Measure] = {}
        probe_why = ""
        if transcribe_opening is not None:
            measures, probe_why = transcribe_opening(movie, audio_tracks)
        else:
            settled = whisper or (whisper_provider() if whisper_provider else None)
            if settled:
                measures, probe_why = commentarydetection.probe_opening(
                    movie, audio_tracks, settled,
                    seconds=commentarynames.INTRO_SAMPLE_SECONDS)
        if probe_why:
            log("  WARNING: could not transcribe commentary opening: "
                + probe_why)
        for group, audio in need_audio:
            heard = measures.get(audio.id)
            if heard and heard.text.strip():
                openings[group.key] = commentarynames.opening_subtitle_text(
                    heard.text, limit=commentarynames.INTRO_SAMPLE_SECONDS)

    asked = [(group, openings[group.key]) for group in groups
             if openings.get(group.key)]

    def finish(answers: list[tuple[str, str]]) -> tuple:
        resolved: list[tuple[commentarynames.CommentaryGroup, str]] = []
        notes = list(prior_notes)
        for (group, _opening), (new_name, note) in zip(asked, answers,
                                                        strict=True):
            if note:
                notes.append(note)
            if new_name:
                resolved.append((group, new_name))

        if not resolved:
            new_notes = notes[len(prior_notes):]
            reason = fallback_reason
            if new_notes:
                reason = "%s; %s" % (reason, "; ".join(new_notes))
            return None, reason

        return _commentary_group_rename_plan(
            movie, tracks, resolved, movie_stem, fragments_file,
            source="opening introduction", model_notes=tuple(notes))

    if intro_namer is not None:
        return finish([intro_namer(opening, title=title, year=year,
                                   track_name=group.label)
                       for group, opening in asked])
    intros = [aicommentarynames.Intro(
        opening, group.label, movie_stem if defer else "")
        for group, opening in asked]
    if defer and intros:
        return _IntroAsk(title, year, intros, finish), ""
    return finish(aicommentarynames.names_from_intros(
        intros, title=title, year=year, usage=usage, log=log))


@dataclasses.dataclass
class _IntroAsk:
    """A film's generically named commentary groups whose openings are read
    and whose names are not yet asked for: asked about together with the
    other episodes of its show (``title`` and ``year``), then ``finish``
    turns each intro's ``(name, note)`` into ``(the plan, "")`` or
    ``(None, why not)``, as :func:`_plan_commentary_names` answers."""

    title: str
    year: str
    intros: list[aicommentarynames.Intro]
    finish: Callable[[list[tuple[str, str]]], tuple]


def _commentary_group_rename_plan(
        movie: str, tracks: list,
        resolved: list[tuple[commentarynames.CommentaryGroup, str]],
        movie_stem: str, fragments_file: str, *, source: str,
        say: bool = True,
        model_notes: tuple[str, ...] = ()) -> tuple:
    """Build a rename plan that applies each resolved group name across all
    audio tracks, embedded commentary subtitles (preserving language markers)
    and sidecar files in the group."""
    by_id = {track.id: track for track in tracks}
    audio_new: dict[str, str] = {}
    subtitle_new: dict[str, str] = {}
    sidecars: list[tuple[str, str]] = []
    seen_sidecars: set[str] = set()

    def clean(name: str) -> str:
        return rules.rename(name.replace("/", "").replace("&", "and"),
                            fragments_file)

    for group, new_name in resolved:
        old_audio_names: dict[str, str] = {}
        for aid in group.audio_ids:
            if aid in by_id:
                audio_new[aid] = new_name
                old_audio_names[aid] = by_id[aid].name
        for sid in group.subtitle_ids:
            track = by_id.get(sid)
            if track is None:
                continue
            marker = commentarynames._LANGUAGE_MARKER.search(track.name)
            renamed = new_name + (marker.group(0) if marker else "")
            if renamed != track.name:
                subtitle_new[sid] = renamed
        for old_sc, new_sc in commentarynames.group_sidecar_renames(
                group.sidecars, movie_stem, new_name, clean,
                old_audio_names=old_audio_names):
            if old_sc not in seen_sidecars:
                sidecars.append((old_sc, new_sc))
                seen_sidecars.add(old_sc)

    lines = ['track %s "%s" -> "%s"' % (tid, by_id[tid].name, name)
             for tid, name in audio_new.items()]
    lines += ['subtitle track %s "%s" -> "%s"'
              % (track.id, track.name, subtitle_new[track.id])
              for track in tracks if track.id in subtitle_new]
    lines += ['"%s" -> "%s"' % pair for pair in sidecars]
    lines.append("(listed by: %s)" % source)
    for note in model_notes:
        lines.append("(%s)" % note)
    if say:
        for line in lines:
            log("  " + line)

    arguments = []
    for position, track in enumerate(tracks, start=1):
        if track.id in audio_new:
            arguments += ["--edit", "track:%d" % position,
                          "--set", "name=" + audio_new[track.id],
                          "--set", "flag-commentary=1"]
        elif track.id in subtitle_new:
            arguments += ["--edit", "track:%d" % position,
                          "--set", "name=" + subtitle_new[track.id]]
    return {"movie": movie, "lines": lines, "arguments": arguments,
            "sidecars": sidecars}, ""


def _commentary_rename_plan(movie: str, tracks: list, commentaries: list,
                            renames: list, fragments_file: str, source: str,
                            say: bool = True,
                            model_notes: tuple[str, ...] = ()) -> tuple:
    """The commentary tracks ``renames`` names, as ``(track id, name)``, each
    with its transcripts' subtitle tracks and sidecars: (the plan, "") or
    (None, why not). ``source`` is who listed the names; ``say`` whether the
    renames are said as they are planned; ``model_notes`` any model decisions
    that settled the disc page or track order."""
    stem = os.path.splitext(movie)[0]
    new = dict(renames)
    old = {track.id: track.name for track in commentaries}
    subtitles, why = commentarynames.subtitle_renames(
        tracks, [(old[track_id], name) for track_id, name in renames])
    if why:
        if model_notes:
            why = "%s; %s" % (why, "; ".join(model_notes))
        return None, why

    def clean(name: str) -> str:
        return rules.rename(name.replace("/", "").replace("&", "and"),
                            fragments_file)

    directory = os.path.dirname(movie)
    sidecars = commentarynames.sidecar_renames(
        rules._names_in(directory), os.path.basename(stem),
        [(track_id, old[track_id], name) for track_id, name in renames],
        clean)

    lines = ['track %s "%s" -> "%s"' % (track_id, old[track_id], name)
             for track_id, name in renames]
    subtitle_names = dict(subtitles)
    lines += ['subtitle track %s "%s" -> "%s"'
              % (track.id, track.name, subtitle_names[track.id])
              for track in tracks if track.id in subtitle_names]
    lines += ['"%s" -> "%s"' % pair for pair in sidecars]
    lines.append("(listed by: %s)" % source)
    for note in model_notes:
        lines.append("(%s)" % note)
    if say:
        for line in lines:
            log("  " + line)

    arguments = []
    for position, track in enumerate(tracks, start=1):
        if track.id in new:
            arguments += ["--edit", "track:%d" % position,
                          "--set", "name=" + new[track.id],
                          "--set", "flag-commentary=1"]
        elif track.id in subtitle_names:
            arguments += ["--edit", "track:%d" % position,
                          "--set", "name=" + subtitle_names[track.id]]
    return {"movie": movie, "lines": lines, "arguments": arguments,
            "sidecars": sidecars}, ""


def _carry_out_commentary_names(plan: dict) -> str:
    """The renames a plan says, made: "" when they were, and why not when
    mkvpropedit could not make them."""
    movie = plan["movie"]
    if plan["arguments"]:
        try:
            original = os.stat(movie).st_mtime
        except OSError:
            original = None
        failure = rules.propedit_tracks(movie, plan["arguments"])
        filmrecord.forget(movie)
        if failure:
            return "mkvpropedit could not rename the tracks: " + \
                failure.replace("\n", " | ")
        if original is not None:
            try:
                os.utime(movie, (original, original))
            except OSError:
                pass
    else:
        filmrecord.forget(movie)
    directory = os.path.dirname(movie)
    skips = safety.RunSkipLog()
    for old_name, new_name in plan["sidecars"]:
        if not safety.safe_rename(os.path.join(directory, old_name),
                                  os.path.join(directory, new_name), skips):
            log('  WARNING: sidecar not renamed, "%s" is in the way: %s'
                % (new_name, old_name))
    return ""


# The workers carrying out what a paced lookup has prepared. One is plenty: a
# rename or a chapter write takes a moment, the lookup seconds a film. The
# buffer is kept generous so a run of films the lookup settles from its kept
# pages never has it wait on the worker.
APPLY_JOBS = 1
APPLY_BUFFER_FACTOR = 8


def _apply_as_prepared(prepared, target) -> list:
    """Every ``(label, work)`` the ``prepared`` generator yields handed to
    ``target`` in a worker, while the generator goes on preparing the next -
    the queue, with the preparation as its producer. ``target``'s
    answers come back in the order prepared, None for one whose worker never
    answered: it was stopped, or died. Each label is the film the worker
    writes to, and what this process read of it is forgotten."""
    results = tempfile.mkdtemp(prefix="ingest-movies-results-")
    count = [0]
    labels: list = []

    def items():
        for label, work in prepared:
            count[0] += 1
            labels.append(label)
            yield (label, count[0] - 1, work, results), 1

    try:
        try:
            workerpool.run(items(), APPLY_JOBS, _in_apply_worker,
                           lambda item: (target, item), prepared=True,
                           buffer_factor=APPLY_BUFFER_FACTOR, log=log)
        finally:
            for label in labels:
                filmrecord.forget(label)
        answers: list = []
        for index in range(count[0]):
            try:
                with open(os.path.join(results, "%d.json" % index),
                          encoding="utf-8") as handle:
                    answers.append(json.load(handle))
            except (OSError, ValueError):
                answers.append(None)
        return answers
    finally:
        shutil.rmtree(results, ignore_errors=True)


def _in_apply_worker(target, item: tuple) -> None:
    """One prepared item carried out, in a worker PROCESS, its answer left
    where :func:`_apply_as_prepared` reads it back."""
    safety.trap_worker_abort()
    _label, index, work, results = item
    answer = target(work)
    path = os.path.join(results, "%d.json" % index)
    with open(path + ".part", "w", encoding="utf-8") as handle:
        json.dump(answer, handle)
    os.replace(path + ".part", path)


def _commentary_transcripts(stem: str, tracks: list) -> dict:
    """Each commentary track's transcript beside the film, as text: every
    ``.srt`` the transcription wrote for that track, in every language, run
    together. A track with none is left out."""
    directory, _name = os.path.split(stem)
    entries = sorted(rules._names_in(directory or "."))
    found = {}
    for track in tracks:
        _where, prefix = commentarytranscription.split_prefixes(
            commentarytranscription.commentary_prefixes(stem, track.id))
        texts = []
        for entry in entries:
            if not (entry.startswith(prefix) and entry.endswith(".srt")):
                continue
            try:
                with open(os.path.join(directory or ".", entry),
                          encoding="utf-8", errors="replace") as handle:
                    texts.append(handle.read())
            except OSError:
                continue
        if texts:
            found[track.id] = "\n\n".join(texts)
    return found


def _write_commentary_names_list(listing: str, root: str, named: list,
                                 refused: list, write: bool) -> None:
    """What one folder's commentary naming did, or would do, and every film it
    left alone with the reason. A folder with nothing to say of either leaves
    no list - and removes one an earlier run left."""
    if not named and not refused:
        try:
            os.remove(listing)
        except OSError:
            pass
        return
    with open(listing, "w", encoding="utf-8") as handle:
        if named:
            handle.write("# %s:\n" % ("Named" if write else "Would be named"))
            for movie, lines in named:
                handle.write(movie + "\n")
                for line in lines:
                    handle.write("    " + line + "\n")
        if refused:
            handle.write("# Left alone:\n")
            for movie, why in refused:
                handle.write("%s\n    %s\n" % (movie, why))
    log('%d film(s) in "%s" %s and %d left alone - listed in "%s"'
        % (len(named), root, "named" if write else "would be named",
           len(refused), listing))


def _sidecar_too_small(prefix, movie: str, durations: dict) -> bool:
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


def _write_commentary_orphans(script_dir: str, orphans: list) -> None:
    """The transcripts a -a run found that name a track their film no longer
    numbers a commentary for, one absolute path per line. An empty run writes
    nothing, so a run with nothing to report leaves no file behind."""
    if not orphans:
        return
    path = commands.logs_file(script_dir, COMMENTARY_ORPHANS_LIST)
    with open(path, "w", encoding="utf-8") as handle:
        for orphan in orphans:
            handle.write(orphan + "\n")
    log("Commentary transcript(s) with no matching track in the film, "
        "written to %s" % path)


def _report_long_names(long_names: tmdblookup.LongNames) -> None:
    """The file name limit's closing lines on stderr. Its WARNING section - names
    cut to fit, the rename still made - is left out under -q; its ERROR section -
    folders left unrenamed - never is."""
    warning = False
    refused: list[str] = []
    for line in long_names.report():
        # A section opens on an unindented line; the lines under it are indented.
        if not line.startswith(" "):
            warning = line.startswith("WARNING:")
        if warning:
            runlog.say(line + "\n", sys.stderr)
        else:
            sys.stderr.write(line + "\n")
            refused.append(line)
    if refused:
        errorlog.record("error", refused[0][len("ERROR: "):],
                        files=[folder for folder, _name, _why in long_names.refused],
                        stack=False)


def _report_unfixed_movies(movies: list) -> None:
    """The movies a transcription was skipped for because their name carried no
    dot before its extension, named on stderr at the end of a full ingest. The
    full run has no logs/ folder of its own to leave them in - the screen is
    where the rest of its end-of-run report goes - and an empty list prints
    nothing, so a run with nothing to report is silent."""
    if not movies:
        return
    sys.stderr.write(
        "\nLeft untranscribed: no dot before the extension in the name, so the\n"
        "film's stem could not be read. Conform the name to the folder's or\n"
        "fix it by hand, then run the ingest again.\n")
    for movie in movies:
        sys.stderr.write("  " + movie + "\n")


def _detect_commentaries(state, root: str) -> None:
    """Every film still to be improved, its suspect audio tracks listened to
    (see :mod:`medialib.lib.commentarydetection`), and each one found to be a
    commentary flagged and named "Commentary N" in place - a header edit, so
    the remux, the transcription and the commentary naming after it take it
    for the commentary it is. A track only one signal fires on may be judged by
    a language model (:mod:`medialib.lib.aicommentary`), which can also flag a
    confident audio description for the visually impaired. A commentary the
    file flags but leaves unnamed is numbered the same way, so its transcript
    is too. A film already improved was looked at by the run that improved it,
    and is not listened to again."""
    for movie in items_of(state, root):
        if safety.abort_requested():
            return
        tracks = rules._identify(movie)
        types = [track.type for track in tracks]
        audio = [commentarydetection.AudioTrack(
                     track.id, rules.audio_stream_index(position, types),
                     track.channels,
                     "" if track.name == "null" else track.name,
                     track.is_commentary, track.visual_impaired == "true")
                 for position, track in enumerate(tracks, start=1)
                 if track.is_audio]
        track_languages = {
            track.id: languages.track_language(track.language,
                                               track.language_ietf)
            for track in tracks if track.is_audio}
        found, descriptions = _listen_for_commentaries(
            state, movie, audio, track_languages)
        unnamed = commentarydetection.unnamed(audio)
        if unnamed and not found and not descriptions:
            log("Numbering the commentaries the file does not name: " + movie)
        if found or unnamed or descriptions:
            _flag_commentaries(movie, tracks,
                               commentarydetection.commentary_names(
                                   audio, found + unnamed),
                               descriptions)


def _listen_for_commentaries(state, movie: str, audio: list,
                             track_languages: dict | None = None
                             ) -> tuple[list[str], list[str]]:
    """The ids of the film's suspect audio tracks that are commentaries and
    those that are audio descriptions, each verdict said, and an unsure one
    kept for the end of the run."""
    suspects = commentarydetection.suspects(audio)
    if not suspects:
        return [], []
    while state.whisper_said:
        log(state.whisper_said.pop(0))
    log("Listening for commentaries: " + movie)
    measures, why = commentarydetection.probe(movie, audio[0], suspects,
                                              state.whisper)
    if why:
        log("  WARNING: could not listen to the audio tracks, left as "
            "they are: " + why)
        return [], []
    track_languages = track_languages or {}
    film = os.path.splitext(os.path.basename(movie))[0]
    usage = getattr(state, "commentary_judge_usage", None)
    main_sample = aicommentary.TrackSample(
        audio[0].name, track_languages.get(audio[0].id, ""),
        measures[audio[0].id])
    found: list[str] = []
    descriptions: list[str] = []
    for track in suspects:
        said = "audio track %s (%s)" % (track.id, track.name or "no name")
        verdict = commentarydetection.judge(measures[audio[0].id],
                                            measures[track.id])
        if verdict.kind == commentarydetection.COMMENTARY:
            found.append(track.id)
            log("  A commentary: %s - %s" % (said, verdict.why))
        elif verdict.kind == commentarydetection.UNSURE:
            suspect_sample = aicommentary.TrackSample(
                track.name, track_languages.get(track.id, ""),
                measures[track.id])
            opinion = aicommentary.judge(
                main_sample, suspect_sample, film=film, why=verdict.why,
                usage=usage)
            acted = opinion.acted_kind if opinion is not None else ""
            if acted == "commentary" and opinion is not None:
                found.append(track.id)
                log("  A commentary (per model): %s - %s; %s"
                    % (said, verdict.why, opinion.describe()))
            elif acted == "description" and opinion is not None:
                descriptions.append(track.id)
                log("  An audio description (per model): %s - %s; %s"
                    % (said, verdict.why, opinion.describe()))
            else:
                note = ("%s; %s" % (verdict.why, opinion.describe())
                        if opinion is not None else verdict.why)
                log("  Maybe a commentary, left as it is: %s - %s"
                    % (said, note))
                state.unsure_commentaries.append(
                    "%s: %s - %s" % (movie, said, note))
        else:
            log("  Not a commentary: %s - %s" % (said, verdict.why))
    return found, descriptions


def _flag_commentaries(movie: str, tracks: list, names: dict,
                       descriptions: list | tuple = ()) -> None:
    """The tracks ``names`` holds flagged as commentaries and given its
    names, and those in ``descriptions`` flagged for the visually impaired,
    in place, the film's time stamp kept."""
    described = set(descriptions)
    arguments = []
    for position, track in enumerate(tracks, start=1):
        if track.id in names:
            arguments += ["--edit", "track:%d" % position,
                          "--set", "name=" + names[track.id],
                          "--set", "flag-commentary=1"]
            log('  track %s "%s" -> "%s"'
                % (track.id, "" if track.name == "null" else track.name,
                   names[track.id]))
        elif track.id in described:
            arguments += ["--edit", "track:%d" % position,
                          "--set", "flag-visual-impaired=1"]
            log('  track %s "%s" -> flag-visual-impaired=1'
                % (track.id, "" if track.name == "null" else track.name))
    try:
        original = os.stat(movie).st_mtime
    except OSError:
        original = None
    failure = rules.propedit_tracks(movie, arguments)
    filmrecord.forget(movie)
    if failure:
        log("  WARNING: mkvpropedit could not flag the tracks: "
            + failure.replace("\n", " | "))
        return
    if original is not None:
        try:
            os.utime(movie, (original, original))
        except OSError:
            pass


def _report_commentary_judge_usage(usage: aicommentary.Usage) -> None:
    """The language model's account over the run for judging ambiguous audio
    tracks: only where it judged more than one, since one track's line already
    said it all."""
    if len(usage.spans.all()) > 1:
        log("Model time over the run (commentary judgement):\n    %s"
            % usage.line())


def _report_ocr_usage(usage: subtitleocr.Usage) -> None:
    """The vision model's account over the run, the way generate-chapters
    closes a run of several files: only where it read more than one
    subtitle, since one subtitle's line already said it all."""
    if len(usage.spans.all()) > 1:
        log("Model time over the run (subtitle OCR):\n    %s" % usage.line())


def _report_subtitle_ads_usage(meter_file: str) -> None:
    """The subtitle-advert model's account over the run, when it was asked."""
    spans, tally = modelmeter.gathered(meter_file)
    if tally.requests:
        log("Model time over the run (subtitle adverts):\n    %s"
            % modelmeter.rate_line(aisubtitleads.PURPOSE, spans.seconds, tally))


def _report_bonus_category_usage(meter_file: str) -> None:
    """The light model's account over the run for unmatched extras, when any
    request was made."""
    if not meter_file:
        return
    spans, tally = modelmeter.gathered(meter_file)
    if tally.requests:
        log("Model time over the run (bonus categories):\n    %s"
            % modelmeter.rate_line(aibonuscategory.PURPOSE, spans.seconds,
                                   tally))


def _report_commentary_names_usage(usage: aicommentarynames.Usage) -> None:
    """The commentary-naming model's account over the run."""
    if usage.requests:
        log("Model time over the run (commentary names):\n    %s"
            % usage.line())


def _report_unsure_commentaries(lines: list) -> None:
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


def _write_unfixed_movies(script_dir: str, movies: list) -> None:
    """The movies a -a run left untranscribed because their name carried no dot
    before its extension, one absolute path per line. An empty run writes
    nothing, so a run with nothing to report leaves no file behind."""
    if not movies:
        return
    path = commands.logs_file(script_dir, UNFIXED_MOVIES_LIST)
    with open(path, "w", encoding="utf-8") as handle:
        for movie in movies:
            handle.write(movie + "\n")
    log("Movie(s) left untranscribed - no dot before the extension in the "
        "name, written to %s" % path)


def _commentary_only(program: str, script_dir: str, roots: list,
                     fragments_file: str) -> int:
    """The commentary transcription phase on its own.

    What runs is exactly what the full run runs for this phase - the walk of
    every folder given, the track test, the check for a transcript already
    beside the film and the queue drained over the whisper workers - and what
    does not is everything the full run runs around it: no subtitle
    downloading, no renaming of titles, no lossless transcoding, no
    improved copies and no tagging. The one exception is conforming a
    mangled movie's name to its folder's spelling, which IS done: a movie
    whose name never got the dot before its mkv has no stem a transcript
    can be named from, and it must be
    put right or reported before anything is transcribed. A
    transcript that is written is written next to the film, and a second run
    over the same library finds every commentary already has its sidecar and
    does nothing, the way the phase does inside a full ingest.

    A transcript already beside a film is skipped, except one too small to be
    the film's real transcript: a real one runs to the order of a kilobyte per
    minute of film, and a sidecar under half of that is the one an older run
    wrote forcing a non-English commentary through the English model. That one
    is discarded and the commentary is transcribed for real.

    A transcript an older run numbered for a track that no longer stands where
    it numbered it is renumbered to the track's own number rather than
    transcribed a second time, when the name still says which commentary it is
    of - and once renumbered it is judged by the size rule like any other
    sidecar.

    A transcript that names a track its film no longer numbers a commentary for
    is one the film has outlived; the walk reports every one it finds, and the
    run leaves them in a file rather than losing them or acting on them.

    A movie whose name carries no dot before its extension has no stem a
    transcript can be named from: built from the empty stem it would be written
    in the library's root rather than the film's folder. The ones whose name
    can be restored to the folder's spelling are conformed before the walk, and
    the ones that cannot are left untranscribed and left in a file at the end,
    the same way the orphaned transcripts are.

    The transcription is the whole of the run, so its tools are the gate on it:
    without ffsubsync and pipx there is no subtitle worth writing, and there is
    nothing else to fall back to, so the warning they leave is the run.
    """
    # Which ffmpeg of the ones installed, before the preflight asks whether PATH
    # can reach one.
    ffmpegselect.select_ffmpeg()
    ffmpegselect.report_ffmpeg_selection()

    # The phase reads the tracks with mkvmerge, extracts with ffmpeg and probes
    # with ffprobe; mkvpropedit and mediainfo belong to the phases this run does
    # not do, and asking for them would refuse a host that is perfectly set up
    # for what was asked.
    if tooldeps.require_tools(program, ["ffmpeg", "ffprobe", "mkvmerge"]):
        return 1

    if not _settle_subtitle_work(commentary_only=True):
        # This run has no other phase to go on to, so say that it is over.
        log("Commentary-only has no other phase to run - nothing was done.")
        return 0
    # A transcript is judged by its own tight offset and never by the
    # confidence, so what a confidence-blind ffsubsync costs the downloads is
    # nothing this run would feel.
    ffsubsync_quality = _settle_ffsubsync_quality(judged="")

    ramscratch.init_ram_base()
    ram_root, status = ramscratch.ram_scratch_dir("ingestMovies")
    if status != 0:
        return 1
    ramscratch.add_exit_cleanup([ram_root])

    safety.init_abort_flag(os.path.join(ram_root, "abortRequested"))
    safety.trap_run_abort()

    # Done once, before anything is queued, so every worker inherits the
    # answer instead of probing the GPU again.
    from medialib.lib import whisper as whisper_lib
    whisper = whisper_lib.init_whisper_model(str(runlog.cpu_count()),
                                             ram_root, log)

    state = Run(script_dir=script_dir, ram_root=ram_root,
                skips=safety.RunSkipLog(), fragments_file=fragments_file,
                whisper=whisper, whisper_said=[],
                ffsubsync_quality=ffsubsync_quality,
                long_names=tmdblookup.LongNames())
    jobs = whisper["jobs"]

    # The transcripts the walk finds that name a track their film no longer
    # numbers a commentary for, gathered across every folder and left in a
    # file at the end: the -a run is the one that reports them, and it is the
    # whole of this run.
    orphans: list[str] = []
    # And the movies the walk could not transcribe because their name carried
    # no dot before its extension, gathered the same way: conformed before the
    # walk where the folder's spelling gave the answer, reported where it did
    # not.
    unfixed: list[str] = []
    try:
        for root in roots:
            if len(roots) > 1:
                log('Transcribing commentary in "%s"' % root)
            # A mangled name put right before the walk reads the tracks, so the
            # film is transcribed under the name its folder spells it rather
            # than left with no stem to read.
            rules.conform_movie_names(root, state.skips)
            # Fresh per root: the movie paths handed down are relative to this
            # root, so a cache keyed on them is only valid for it.
            durations: dict[str, int] = {}
            root_orphans: list[str] = []
            root_unfixed: list[str] = []
            commentarytranscription.export_commentary(
                root, rules.read_track_info, rules.is_bonus_folder,
                lambda name: rules.rename(name, state.fragments_file),
                rules.audio_stream_index, state.ram_root, state.whisper,
                log,
                lambda producer: _drain_commentary(state, producer, jobs),
                rules.MAX_WHISPER_SYNC_OFFSET, state.ffsubsync_quality,
                lambda prefix, movie, _durations=durations: _sidecar_too_small(
                    prefix, movie, _durations),
                same_commentary_name=rules._same_commentary,
                orphans=root_orphans, unfixed=root_unfixed)
            for relative in root_orphans:
                orphans.append(os.path.normpath(
                    os.path.join(root, relative)))
            for relative in root_unfixed:
                unfixed.append(os.path.normpath(
                    os.path.join(root, relative)))
            safety.exit_if_aborted()
    finally:
        ramscratch.run_exit_cleanup()
    _write_commentary_orphans(script_dir, orphans)
    _write_unfixed_movies(script_dir, unfixed)
    return workerpool.exit_status(0)


def _without_shows(roots: list, names: list) -> tuple[list, list, list]:
    """(the roots that are not a show, their names, the shows below them).

    A root that is itself a show is dropped, said so; the shows below one
    that is not are kept to hold out of every walk."""
    kept_roots, kept_names, shows = [], [], []
    for root, name in zip(roots, names, strict=True):
        if seriesfolders.looks_like_series(root):
            log('"%s" holds a show, not films - skipped. ingest-series is the '
                "command for it." % root)
            shows.append(root)
            continue
        kept_roots.append(root)
        kept_names.append(name)
        shows.extend(seriesfolders.series_folders(root))
    return kept_roots, kept_names, shows


def _report_shows(shows: list) -> None:
    """The shows a run passed over, listed once at its end."""
    if not shows:
        return
    log("%d folder(s) hold a show rather than films and were left alone - "
        "ingest-series is the command for them:" % len(shows))
    for show in shows:
        log("  " + show)


def _capitalise(text: str) -> str:
    """The first character upper-cased, the rest untouched."""
    return text[:1].upper() + text[1:]


def _resolve_roots(declaration, arguments: list):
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
        name = _capitalise(name) if name not in ("", "/") else "root"
        if name in names:
            sys.stderr.write(
                '\nError: two of the folders given are both named "%s":\n'
                "  %s\n  %s\n"
                "Their lists would be written to one file, and the second would "
                "replace the\nfirst. Rename one, or tag them in separate runs "
                "from separate folders.\nNothing was changed.\n"
                % (name, roots[names.index(name)], absolute))
            return None, None
        roots.append(absolute)
        names.append(name)
    return roots, names


def _settle_subtitle_work(commentary_only: bool = False) -> bool:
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
    missing = [name for name in ("ffsubsync", "pipx") if not _has_tool(name)]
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


def _warn_without_subcleaner() -> None:
    """Said once at the start: without subcleaner a subtitle keeps the adverts
    it came with, and the run goes on."""
    if tooldeps.preflight_skipped() or subtitleads.available():
        return
    log("WARNING: subcleaner not installed - subtitles keep the adverts they "
        "came with.")
    log("         To enable it: %s."
        % tooldeps.tool_note(subtitleads.TOOL).split("|", 1)[1])


def _warn_without_seconv() -> None:
    """Said once at the start: without seconv a film's picture subtitles stay
    pictures, and the run goes on."""
    if tooldeps.preflight_skipped() or subtitleocr.available():
        return
    log("WARNING: seconv not installed - picture subtitles are not read into "
        "text.")
    log("         To enable it: %s."
        % tooldeps.tool_note(subtitleocr.TOOL).split("|", 1)[1])


def _tool_help(name: str) -> str:
    """A tool's help page, or "" if it will not print one."""
    try:
        done = subprocess.run([name, "--help"], stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True)
    except OSError:
        return ""
    return done.stdout or ""


def _settle_ffsubsync_quality(judged: str = "a downloaded subtitle",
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
    if not _has_tool("ffsubsync"):
        return "no"
    if "--skip-sync-on-low-quality" not in (_tool_help("ffsubsync") or ""):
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


def _lay_out(state, root: str, omit: frozenset = frozenset(),
            remux_ahead: bool = False) -> set:
    """The layout phases of a full ingest, which -O layout runs on their own:
    the junk gone, every video a Matroska file, each film in a folder of its
    own, the bonus material in the folders Plex reads, and the names cleaned.
    Answers the films named as remuxes before the cleaning takes the word out
    of their names.

    ``remux_ahead`` is the full ingest, whose improve remux writes each main
    movie into Matroska as part of the one copy it makes: those are left as
    they are, and only the rest is muxed - once the layout has said which
    files the main movies are."""
    if "junk" in omit:
        log("Phase: cleaning up junk files - OMITTED (-o junk)")
    else:
        log("Phase: cleaning up junk files")
        rules.cleanup(root)
    if not remux_ahead:
        log("Phase: muxing non-Matroska videos into Matroska")
        rules.mkv_mux(root)
    # Before the cleaning takes the word out of the names: the films are known
    # again at the end by what the renames keep.
    named_remuxes = (convertphase.named_remuxes(root)
                     if getattr(state, "convert_remuxes", False) else set())
    log("Phase: sorting loose movies into subfolders")
    rules.movies_into_subfolders(root)
    log("Phase: normalising file extensions to lower case")
    safety.lower_case_extensions(root, state.skips)
    log("Phase: sorting bonus material into Plex folders")
    rules.extras_into_subfolders(
        root, state.skips,
        script_dir=state.script_dir,
        meter_file=getattr(state, "bonus_meter", ""))

    # Repeated until the names stop changing: some changes around parentheses
    # induce new double spaces, so a pass can create work for the next.
    log("Phase: cleaning up names")
    fixedpoint.until_stable(lambda: rules.rename_folders(
        root, state.fragments_file, state.skips), MAX_RENAME_PASSES)
    fixedpoint.until_stable(lambda: rules.rename_movies(
        root, state.fragments_file, state.skips), MAX_RENAME_PASSES)

    # Once the names have settled, a movie whose name never got the dot before
    # its mkv can be conformed to the spelling its folder spells it - where the
    # folder already carries the id the file is matched against. Folders that
    # gain their id from the tagging below are conformed again after it.
    log("Phase: conforming mangled movie names to their folders'")
    rules.conform_movie_names(root, state.skips)
    if remux_ahead:
        mux_all_but_main(state, root)
    return named_remuxes


def mux_all_but_main(state, root: str) -> None:
    """Every non-Matroska video muxed into Matroska except the main movies
    (ingest-series' episodes), which the improve remux writes into Matroska
    in the same copy it improves them in."""
    log("Phase: muxing non-Matroska videos into Matroska, the main movies "
        "left for the improve remux")
    rules.mkv_mux(root, leave=items_of(state, root))


def mux_what_is_left(root: str) -> None:
    """Whatever is still not Matroska once the improve remux is done - a film
    it could not read or could not write - muxed on its own, so every phase
    after it finds Matroska."""
    log("Phase: muxing into Matroska what the improve remux did not")
    rules.mkv_mux(root)


def _ingest(state, root: str, subtitle_work: bool, name: str) -> None:
    # The phases the run was told to omit: every phase entry below is
    # guarded by them, and an omitted one is said so at its place, the way
    # a phase skipped for want of its tool is.
    omit: frozenset = getattr(state, "omit_phases", frozenset())
    log("Starting ingest: " + root)

    named_remuxes = _lay_out(state, root, omit, remux_ahead=True)

    # Which film each folder is, asked once for the subtitle lane, the remux
    # and the carry-over from the Plex library: the remux keeps the language
    # TMDb says the film was made in. Asked as soon as the names have settled.
    state.imdb = (imdbdata.prepare(imdbdata.directory(state.script_dir), log)
                  if os.environ.get("tmdbApiKey") and _has_tool("curl")
                  else "")
    state.film_tags = lanes.FilmTags(root, getattr(state, "film_year_meter", ""),
                                     state.imdb)
    if os.environ.get("tmdbApiKey"):
        state.film_tags.start()
    # The library's copies looked up and measured against from now on, while
    # the phases up to the lanes run: what each film takes from its copy is
    # settled before any lane writes it.
    state.carry = None
    if _has_tool("curl") and "plex" not in omit:
        state.carry = carryphase.LibraryCarry(
            root, lambda: main_movies(root), state.film_tags, log,
            state.ram_root, getattr(state, "keep_parts", frozenset()))
        state.carry.start()

    log("Phase: moving and renaming pre-existing subtitles")
    subtitlefiles.move_subs(root)
    subtitlefiles.rename_subs(root, state.skips)

    # The subtitles' roles are measured here, before the remux, the subtitle
    # download and the sidecars' muxing, which all go by a subtitle's flags.
    if "roles" in omit:
        log("Phase: refreshing mkv tags and track flags - subtitle roles "
            "OMITTED (-o roles)")
    else:
        log("Phase: refreshing mkv tags and track flags")
    # The original flags from the film's original language where it is known
    # already - by the id the name carries, as on every run after the first;
    # the remux sets them where it is not yet.
    rules.update_tags(root, roles="roles" not in omit,
                      original_of=state.known_original_language,
                      remux_ahead=True)
    if "junk" not in omit:
        rules.cleanup(root)

    # Before anything reads which tracks are commentaries: the transcription,
    # the surround ladder that would drop one as a lesser soundtrack, and the
    # research that asks the disc database about them all go by the flag.
    if subtitle_work and "commentary" not in omit:
        log("Phase: listening for commentaries the files do not flag")
        _detect_commentaries(state, root)
    elif subtitle_work:
        log("Phase: listening for commentaries the files do not flag - "
            "OMITTED (-o commentary)")
    else:
        log("Phase: listening for commentaries the files do not flag - "
            "SKIPPED (no ffsubsync/pipx, see the warning at startup)")

    # Once the commentaries are flagged, the carry-over is settled: the names
    # it gives the commentaries are what the transcription names their
    # transcripts after, and its chapters are written before any lane opens
    # the film.
    if state.carry is not None:
        log("Phase: settling what each film carries over from the Plex "
            "library's copy")
        state.carry.settle(state.carry_keeps, state.carry_names,
                           subtitle_work)
    elif "plex" in omit:
        log("Phase: settling what each film carries over from the Plex "
            "library's copy - OMITTED (-o plex)")

    # The names have settled and every film is a Matroska file, which is all
    # the chapter archive and the disc database are asked by: they are asked
    # now, at their polite pace, on threads of their own, and the answers wait
    # for the phases at the end that use them.
    ahead = _start_research(state, root, omit)

    # The subtitles of every film TMDb can name, fetched on a thread of their
    # own while the films are transcoded, transcribed and remuxed, and finished
    # before the tagging renames any of them.
    #
    # What each lane is doing is the row's to say while they run; on a
    # terminal each lane's lines about a film come out as one block.
    locks = lanes.FilmLocks()
    row = console.LaneRow((rules.lossless_audio_target(), "whisper", "remux",
                           "subs", "chapters"))
    run_console = console.current()
    run_console.show(row.render, travels=False)
    try:
        if "subtitles" in omit:
            fetching = None
            if subtitle_work:
                log("Subtitles: not fetched (-o subtitles)")
        else:
            fetching = _start_subtitle_lane(state, root, subtitle_work,
                                            locks, row)
        try:
            _films_in_lanes(state, root, subtitle_work, locks, row,
                            fetching=fetching,
                            commentary_work=subtitle_work
                            and "commentary" not in omit)
        finally:
            if fetching is not None and safety.abort_requested():
                fetching.finish()

        # Last, once every film is the file it is going to stay: a rename
        # costs nothing to hold back, and the phases above keep the names they
        # gave.
        if fetching is not None:
            fetching.finish()
    finally:
        run_console.hide()
    mux_what_is_left(root)
    proposal_reasons: list[ailistproposals.Reason] = []
    editions_meter = (os.path.join(state.ram_root, "editionsModel.meter")
                      if getattr(state, "ram_root", "") else "")
    ambiguous: list = []
    ambiguous_suggestions: dict[str, list[str]] = {}
    if "tagging" in omit:
        log("Phase: tagging movies with IMDb ids (Plex/Jellyfin naming) - "
            "OMITTED (-o tagging)")
    else:
        log("Phase: tagging movies with IMDb ids (Plex/Jellyfin naming)")
        tag_unmatched: list = []
        tag_near_misses: list = []
        id_meter = (modelmeter.Spans(), modelmeter.Tally())
        tmdblookup.tag_plex_ids(root, log, state.skips,
                                unmatched=tag_unmatched,
                                ambiguous=ambiguous,
                                near_misses=tag_near_misses,
                                long_names=state.long_names,
                                model_meter=id_meter,
                                imdb=getattr(state, "imdb", ""),
                                meter_file=getattr(state, "film_year_meter", ""))
        proposal_reasons.extend(ailistproposals.reasons_from_tagging(
            unmatched=tag_unmatched,
            ambiguous=ambiguous,
            near_misses=tag_near_misses,
            root=root,
        ))
        if id_meter[1].requests > 1:
            log("Model time over the phase (film identify):\n    %s"
                % modelmeter.rate_line(aitmdb.PURPOSE, id_meter[0].seconds,
                                       id_meter[1]))
        if ambiguous:
            ambiguous_suggestions = aieditions.suggest_for_ambiguous(
                ambiguous, log=log, meter_file=editions_meter)

    # The tagging gave every folder its id, and a mangled name that the first
    # pass could not anchor on a tag can now be conformed. The transcription is
    # already done - what a name still mangled then was left untranscribed and
    # is reported as such - but the name is right for the phases that follow and
    # for the next run.
    log("Phase: conforming mangled movie names to their folders'")
    rules.conform_movie_names(root, state.skips)

    # Asked again, now that the tagging has given the rest of the folders the
    # title they are looked up by: what was asked before is remembered, so this
    # is only the films the tagging named.
    _research_again(ahead, root)

    # After the tagging, so a film is searched for by the id its name now
    # carries rather than by a title a remake or a namesake also answers to.
    if subtitle_work:
        if "subtitles" in omit:
            log("Phase: downloading missing subtitles - OMITTED "
                "(-o subtitles)")
        else:
            log("Phase: downloading missing subtitles")
            subtitlefiles.download_subs(
                root, subtitlefiles.providers_to_ask(),
                rules.MAX_SYNC_OFFSET, rules.MAX_SYNC_QUALITY_OFFSET,
                state.ffsubsync_quality, log,
                wanted=getattr(state, "subtitle_languages", None))
    else:
        log("Phase: downloading missing subtitles - SKIPPED (no "
            "ffsubsync/pipx, see the warning at startup)")

    # Last of the work on the films, so the research has had the whole run to
    # be asked: after the tagging, so a film is named and looked up by the
    # title TMDb gave its folder; after the transcription, whose transcripts
    # tell several commentaries apart; and after the remux, whose copy the
    # names and the chapters are written into in place rather than carried
    # through another one.
    if "commentary" in omit:
        log("Phase: naming numbered commentary tracks - OMITTED "
            "(-o commentary)")
    else:
        _commentary_name_phase(state, root, name, ahead, proposal_reasons)
    if "chapters" in omit:
        log("Phase: looking up chapters for films without named ones - "
            "OMITTED (-o chapters)")
    else:
        ram_root = getattr(state, "ram_root", "")
        meter_file = (os.path.join(ram_root, "chapterdb-model.jsonl")
                      if ram_root else "")
        _chapter_phase(root, ahead, meter_file)
    cut_entries: list = []
    cut_suggestions: dict[str, list[str]] = {}
    _plex_phase(root, state, cut_entries=cut_entries,
                cut_suggestions=cut_suggestions, meter_file=editions_meter)
    all_suggestions: dict[str, list[str]] = {
        folder: list(lines) for folder, lines in ambiguous_suggestions.items()
    }
    for folder, lines in cut_suggestions.items():
        all_suggestions.setdefault(folder, []).extend(lines)
    if all_suggestions:
        seen_folders = {entry[0] for entry in ambiguous}
        report_entries = list(ambiguous) + [
            entry for entry in cut_entries if entry[0] not in seen_folders
        ]
        listing = commands.logs_file(state.script_dir, AMBIGUOUS_LIST % name)
        if tmdbworklists.write_ambiguous_list(
                listing, report_entries, root, log,
                suggestions=all_suggestions):
            log('Ambiguous folder and edition suggestions written to "%s"'
                % listing)
    if editions_meter:
        spans, tally = modelmeter.gathered(editions_meter)
        if tally.requests:
            log("Ambiguous-editions model over the run: "
                + modelmeter.rate_line("all", spans.seconds, tally))

    # Last of all, once each film is the file it will stay: its converted copy
    # carries its tracks, names and chapters as they are now, and is written
    # beside it under the name the tagging gave it.
    if getattr(state, "convert_remuxes", False):
        log("Phase: converting the remuxes")
        convertphase.convert_remuxes(root, named_remuxes, state.ram_root,
                                     state.script_dir, log)
        safety.exit_if_aborted()

    if "junk" not in omit:
        rules.cleanup(root)
    log("Phase: checking for folders without a movie")
    check_folders(root)

    skips = getattr(state, "skips", None)
    if skips is not None and skips.skips:
        proposal_reasons.extend(
            ailistproposals.reasons_from_skips(skips.skips, root))
    if proposal_reasons:
        ailistproposals.propose(proposal_reasons, state.script_dir, log=log)

    safety.print_run_footer()
    log("Ingest complete: " + root)


def _films_in_lanes(state, root: str, subtitle_work: bool, locks,
                    row=None, fetching=None,
                    commentary_work: bool | None = None) -> None:
    """:func:`_lanes`, with -C's chapter lane running beside it: started first,
    so the extras that need only a read and the model are chaptered from the
    start, and waited for on every way out, since a chapter write cut off
    halfway would leave the extra half-written."""
    llm = getattr(state, "extras_llm", None)
    films = extras(root) if llm is not None else []
    if not films:
        _lanes(state, root, subtitle_work, locks, row, fetching,
               commentary_work)
        return
    chaptering = lanes.ChapterLane(
        films, lambda movie, whisper: _chapter_extra(state, root, llm, movie,
                                                     whisper), log, row)
    chaptering.start()
    try:
        _lanes(state, root, subtitle_work, locks, row, fetching,
               commentary_work, chaptering)
    finally:
        chaptering.finish()


def _lanes(state, root: str, subtitle_work: bool, locks, row=None,
           fetching=None, commentary_work: bool | None = None,
           chaptering=None) -> None:
    """The lossless transcode, the commentary transcription and the
    improved-copy remux, each on the part of the machine it uses and
    overlapping where that is safe (see :mod:`medialib.cli.ingest_movies_lanes`).

    ``subtitle_work`` is the subtitle work the run settled at its start;
    ``commentary_work`` is whether the transcription runs at all - the same,
    unless the run was told to omit the commentary phase - and it is what
    decides the lossless transcode's place.

    The transcode runs BESIDE the transcription only when whisper is on the
    GPU, a job's worth of cores narrower so whisper and the walk that feeds it
    keep theirs; with whisper on the CPU the two would only fight over the
    same cores, and the transcode goes first. Each film is
    remuxed by the remux lane as soon as its own transcode and transcripts are
    done and ``fetching``, the subtitle lane, has had its turn at it; a film
    the lane never got is remuxed by the walk after it, once the subtitle lane
    is finished, so the subtitles it kept are muxed in either way.
    """
    if commentary_work is None:
        commentary_work = subtitle_work
    carry = getattr(state, "carry", None)
    remux = lanes.RemuxLane(items_of(state, root), state.improve_main_movie,
                            locks, commentary_work, log, row,
                            subtitles=fetching, carry=carry)
    beside = commentary_work and state.whisper.get("device") == "cuda"
    transcoding = None
    target = rules.lossless_audio_target()
    try:
        if beside:
            log("Phase: transcoding lossless audio to %s, beside the "
                "commentary transcription (whisper is on the GPU)" % target)
            transcoding = threading.Thread(
                target=_transcode_lossless, args=(state, root),
                kwargs={"jobs": _lossless_jobs_beside_whisper(),
                        "on_done": remux.lossless_done, "exit_on_abort": False,
                        "row": row},
                name="ingest-lossless", daemon=True)
            transcoding.start()
        else:
            log("Phase: transcoding lossless audio to %s" % target)
            _transcode_lossless(state, root, on_done=remux.lossless_done,
                                row=row)

        if commentary_work:
            log("Phase: extracting and transcribing commentary tracks")
            jobs = state.whisper["jobs"]
            tracker = _CarryTracker(
                lanes.TranscriptTracker(remux.transcripts_done, row), carry)
            state.scratch_headroom = lanes.TRANSCRIBING_RAM_HEADROOM
            try:
                commentarytranscription.export_commentary(
                    root, rules.read_track_info, rules.is_bonus_folder,
                    lambda name: rules.rename(name, state.fragments_file),
                    rules.audio_stream_index, state.ram_root, state.whisper,
                    log,
                    lambda producer: _drain_commentary(
                        state, _with_carried(state, producer), jobs, tracker),
                    rules.MAX_WHISPER_SYNC_OFFSET, state.ffsubsync_quality,
                    same_commentary_name=rules._same_commentary,
                    unfixed=state.unfixed_movies,
                    film_queued=tracker.film_queued, lane="commentary")
            finally:
                state.scratch_headroom = 0
        elif subtitle_work:
            log("Phase: extracting and transcribing commentary tracks - "
                "OMITTED (-o commentary)")
        else:
            log("Phase: extracting and transcribing commentary tracks - "
                "SKIPPED (no ffsubsync/pipx, see the warning at startup)")
        # Whisper is the chapter lane's from here: the extras it had to leave
        # for want of it are transcribed while the remux goes on.
        if chaptering is not None:
            chaptering.whisper_free()
    finally:
        # Waited for on every way out: a transcode or a remux cut off halfway
        # would leave a half-written file behind the run that was making it.
        if transcoding is not None:
            transcoding.join()
        if carry is not None:
            carry.finish()
        remux.finish()
    safety.exit_if_aborted()

    # An improved copy of each film's main movie, with the original kept as
    # "<name> - old.mkv" - every one the remux lane did not get to.
    if fetching is not None:
        fetching.finish()
    log("Phase: remuxing improved main movie copies")
    improve_main_movies(state, root, skip=remux.done,
                        around=lambda movie: _film_held(locks, movie))


class _CarryTracker:
    """The whisper lane's records told to whichever is waiting for them: a
    carried commentary's to the carry-over, every other to ``tracker``."""

    def __init__(self, tracker, carry) -> None:
        self._tracker = tracker
        self._carry = carry

    def record_queued(self, record: str) -> None:
        if self._carry is None or not self._carry.owns(record):
            self._tracker.record_queued(record)

    def film_queued(self, movie: str) -> None:
        self._tracker.film_queued(movie)

    def record_done(self, record) -> None:
        if self._carry is not None and record is not None \
                and self._carry.owns(record):
            self._carry.record_done(record)
            return
        self._tracker.record_done(record)


def _with_carried(state, producer):
    """The commentary walk's records, then the carried commentaries' that
    have no transcript beside the library's copy."""
    yield from producer
    carry = getattr(state, "carry", None)
    if carry is not None:
        yield from carry.transcription_records(state.ram_root, state.whisper,
                                               log)


def _film_held(locks, movie: str):
    """A film held against the other lanes and on the disk's turn, in that
    order."""
    import contextlib

    stack = contextlib.ExitStack()
    stack.enter_context(locks.held(movie))
    stack.enter_context(diskturn.turn(movie))
    return stack


def _lossless_jobs_beside_whisper() -> int:
    """The transcode's width while whisper runs beside it: one job's worth of
    cores fewer, for whisper's own process and the walk that feeds it."""
    return max(1, (runlog.cpu_count() - CORES_PER_JOB) // CORES_PER_JOB)


def _start_subtitle_lane(state, root: str, subtitle_work: bool, locks,
                         row=None):
    """The subtitle lane started, or None when there is nothing it could
    fetch: no subtitle work, or no provider to ask."""
    if not subtitle_work:
        return None
    providers = subtitlefiles.providers_to_ask()
    if not providers:
        return None

    def download(films: list) -> list:
        return subtitlefiles.download_subs_for(
            films, providers, rules.MAX_SYNC_OFFSET,
            rules.MAX_SYNC_QUALITY_OFFSET, state.ffsubsync_quality, log,
            wanted=getattr(state, "subtitle_languages", None))

    lane = lanes.SubtitleLane(root, subtitlefiles.subtitle_movies(root),
                              download, locks, log, row,
                              film_tags=getattr(state, "film_tags", None))
    log("Subtitles: fetching ahead, on a thread of their own, for every film "
        "TMDb can name")
    lane.start()
    return lane


def _start_research(state, root: str, omit: frozenset = frozenset()) -> dict:
    """The chapter archive and the disc database asked about every film under
    ``root`` that will want them, each on a thread of its own - or neither,
    without curl to ask them with, or the phase they serve omitted: the
    thread of an omitted phase is not started.

    The chapters are remembered page by page rather than film by film: the
    remux and the lossless transcode can move a film's length by a few
    milliseconds, and the lookup, asked again at the end, has to land on the
    same pages whatever length it is handed.
    """
    if not _has_tool("curl"):
        return {}
    ahead: dict = {}
    if "chapters" not in omit:
        chapter_pages = research.Research(
            "chapter", chapterdb.ask_archive,
            keep=lambda body: body is not None)

        def fetch(path: str, params=()):
            return chapter_pages(path, tuple(params))

        ahead["chapters"] = chapter_pages
        ahead["chapter pages"] = fetch
    if "commentary" not in omit:
        said: list = []
        film_tags: dict[tuple[str, str], str] = {}
        site = _make_dvdcompare_site(
            state.script_dir, said.append,
            getattr(state, "commentary_names_usage", None), film_tags)
        ahead["names"] = research.Research("commentary name", site.releases)
        ahead["site"] = site
        ahead["film_tags"] = film_tags
        ahead["said"] = said
    if ahead:
        _research_again(ahead, root)
    return ahead


def _research_again(ahead: dict, root: str) -> None:
    """Every film under ``root`` handed to the research, again: a film already
    asked about is answered from memory, so this only reaches the ones whose
    question changed. A research the run was told to omit is not asked of at
    all - its key is not in ``ahead``."""
    if not ahead:
        return
    if "chapters" in ahead:
        ahead["chapters"].ahead(lambda: _chapter_questions(root,
                                                           ahead["chapter pages"]))
    if "names" in ahead:
        ahead["names"].ahead(lambda: _commentary_questions(
            root, ahead["names"], ahead.get("film_tags")))


def _chapter_questions(root: str, fetch) -> None:
    """Every film under ``root`` without named chapters looked up, and
    nothing written: the full ingest's research. Stops the first time the
    archive does not answer, the way the lookup itself does."""
    for movie in subtitlefiles.subtitle_movies(root):
        if safety.abort_requested():
            return
        verdict, title, existing = chapterdb.examine(movie)
        if verdict:
            continue
        _chosen, answered = chapterdb.find_set(title, existing, fetch,
                                               use_llm=False)
        if not answered:
            return


def _commentary_name_phase(state, root: str, name: str, ahead: dict,
                           proposal_reasons: list | None = None) -> None:
    """The full ingest's commentary naming: -n's, carried out rather than a
    dry run, asked of what the research learnt while the run did everything
    else."""
    if not ahead:
        log("Phase: naming numbered commentary tracks - SKIPPED (curl is not "
            "installed)")
        return
    log("Phase: naming numbered commentary tracks")
    ahead["names"].finish(log)
    _say_what_was_said(ahead)
    _commentary_names_in(root, name, True, ahead["names"],
                         state.fragments_file, state.script_dir,
                         proposal_reasons=proposal_reasons,
                         site=ahead.get("site"),
                         usage=getattr(state, "commentary_names_usage", None),
                         film_tags=ahead.get("film_tags"),
                         whisper=getattr(state, "whisper", None))
    _say_what_was_said(ahead)


def _say_what_was_said(ahead: dict) -> None:
    """What the disc database had to say while it was asked, held back so it
    is printed in the phase it belongs to rather than in whichever one the
    thread happened to be asked in."""
    while ahead["said"]:
        log(ahead["said"].pop(0))


def _transcribe_one(state, record: str, lane: str = "") -> None:
    """One queued transcription; ``lane`` names it beside the other lanes.

    On the GPU it holds a claim on it for as long as it runs, so that a model
    the chapter lane asks beside it is only started where both fit."""
    from medialib.lib import whisper as whisper_lib

    with console.about(record, lane):
        try:
            with _gpu_claim(state, "whisper",
                            whisper_lib.job_vram_mib(state.whisper)):
                commentarytranscription.transcribe_commentary(
                    record, state.whisper, rules.MAX_WHISPER_SYNC_OFFSET,
                    state.ffsubsync_quality, state.ram_root, log)
        except gputurn.GateAborted:
            return


def _gpu_claim(state, kind: str, need_mib: int | None):
    """The GPU's turn for ``kind`` work needing ``need_mib`` MiB, or nothing to
    hold where the run keeps none (no GPU, or whisper on the CPU)."""
    gate = getattr(state, "gpu_gate", None)
    if gate is None or (kind == "whisper" and not need_mib):
        return contextlib.nullcontext()
    return gate.claim(kind, need_mib, safety.abort_requested, log)


def _llm_vram_mib() -> int | None:
    """The llmVramGB setting in MiB: the GPU memory the model needs
    beside other work on this machine's card. None when unset or unreadable,
    which is that it needs all of it."""
    try:
        return int(float(os.environ.get("llmVramGB", "")) * 1024)
    except ValueError:
        return None


def _drain_commentary(state, producer, jobs: int, tracker=None) -> None:
    """The queue exportCommentary prepared, at ``jobs`` workers - a width that
    is whisper's and not the core count, one run already spanning the GPU or
    every CPU thread.

    ``producer`` yields ``(record, size)`` as it prepares the commentary, so
    the preparation runs beside the transcription rather than in front of it.
    At width one there is nothing to interleave with, so the records are
    prepared and run in this process one at a time; wider than that the queue
    keeps an adequate buffer of prepared items and gives a freed slot the next
    longest one.

    ``tracker``, when given, is told of every record as it is queued and again
    once it is done - a :class:`lanes.TranscriptTracker`, which is how the
    remux lane learns which films' transcripts are all on disk.
    """
    producer = _announcing_whisper(state, producer)
    # Beside the other lanes when a tracker follows it, and its lines then say so.
    lane = "whisper" if tracker is not None else ""
    if tracker is not None:
        producer = _told_of(tracker, producer)
    work = functools.partial(_transcribe_one, state, lane=lane)
    workerpool.map(producer, jobs, work, prepared=True, log=log,
                   on_done=None if tracker is None else tracker.record_done)


def _told_of(tracker, producer):
    """The records of ``producer``, each one told to ``tracker`` as it is
    queued."""
    for record, size in producer:
        tracker.record_queued(record)
        yield record, size


def _announcing_whisper(state, producer):
    """The records of ``producer``, with what settling whisper said printed in
    front of the first of them - the first moment it is about work this run
    will do."""
    for item in producer:
        while state.whisper_said:
            log(state.whisper_said.pop(0))
        yield item


def _transcode_lossless(state, root: str, jobs: int | None = None,
                        on_done=None, exit_on_abort: bool = True,
                        row=None) -> None:
    """Every film's tracks checked, one worker per film: usually only one
    lossless track per file, so the parallelism is at the file level.

    ``jobs`` is the width, a job per :data:`CORES_PER_JOB` cores unless the
    caller leaves some of them to other work; ``on_done`` is told of each film
    once its tracks are done. On a thread of its own the caller is the one to
    end the run on an interrupt, not this."""
    # Only the films the improve pass will remux: a conversion is made for the
    # improved copy and for nothing else, so one for a kept original, an extra
    # or a film already improved would only sit in RAM until the run ends.
    movies = items_of(state, root)
    if "audio" in getattr(state, "keep_parts", frozenset()):
        # Lossless audio stays as it is: nothing to encode, so every film is
        # ready for the remux lane at once.
        log("Keeping lossless audio as it is: nothing to transcode")
        for movie in movies:
            if on_done is not None:
                on_done(movie)
            if row is not None:
                row.done(rules.lossless_audio_target())
        return
    if jobs is None:
        jobs = runlog.jobs_per_core(CORES_PER_JOB)
    lane = ""
    if row is not None:
        lane = rules.lossless_audio_target()
        row.total(lane, len(movies))
    told = on_done

    def film_done(item: tuple) -> None:
        if row is not None:
            row.done(lane)
        if told is not None:
            told(item[0])
    # Each film goes with what the run has read of it, so its worker does not
    # probe it again.
    workerpool.map([(movie, filmrecord.of(movie)) for movie in movies], jobs,
                   functools.partial(_check_audio, root, state.ram_root,
                                     lane),
                   on_done=film_done)
    if exit_on_abort:
        safety.exit_if_aborted()


def _check_audio(root: str, ram_root: str, lane: str, item: tuple) -> None:
    """One film's tracks checked, from the record it was handed with;
    ``lane`` names it beside the other lanes."""
    movie, record = item
    filmrecord.adopt(record)
    with console.about(movie, lane):
        rules.check_audio_tracks(movie, root, ram_root)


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
