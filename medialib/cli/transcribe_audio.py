"""transcribe-audio: an input tree of audio and video, transcribed by whisper
into a mirrored tree of transcripts.

A video is transcribed from its FIRST audio track only - lifted out to the 16 kHz
mono wav whisper resamples to anyway - so whisper never sees a second track or
the video stream. An audio file is handed over as it is.

The queue is ordered LARGEST FILE FIRST, because byte size is a cheap probe-free
proxy for how much speech there is: the long transcriptions start at the front
instead of one huge file landing last and pinning a worker to the end.

Several inputs share one whisper process, which loads the model once for all
of them; a film goes alone - see :func:`_groups`.

Under -d a transcript is first written with the speakers' labels still in it,
under a name that says so (:data:`UNNAMED`), and gets its final name once its
speakers have theirs. That naming is the run's own process's
(:class:`Naming`), so whisper never waits for it: beside whisper where the
model and whisper do not compete for the card, and after the last
transcription where they would take turns on it, so the model is loaded once.
"""

import contextlib
import errno
import functools
import json
import os
import shutil
import sys
import tempfile
import threading
import time
from collections import defaultdict
from collections.abc import Mapping
from concurrent.futures import Future, ThreadPoolExecutor

from medialib.launch import launch
from medialib.lib import (
    aispeakernames,
    clioptions,
    console,
    durationcheck,
    enums,
    errorlog,
    ffmpegselect,
    gpu,
    hostmem,
    instructions,
    llmclient,
    llmroster,
    mediaprobe,
    modelserver,
    ramscratch,
    redo,
    runcontext,
    runlog,
    safety,
    toolcapture,
    tooldeps,
    transcriptparts,
    transcripttags,
    treewalk,
    whisper,
    workerpool,
)
from medialib.lib.formatting import fmt_hms
from medialib.lib.runlog import log

REDO_PARTS = (redo.TRANSCRIPTS,)

CREDITS = "transcribe an input folder of audio and video with whisper"

USAGE_HEAD = """Usage:
    {program} [options] <inputDir> <outputDir>

Audio files are transcribed as they are. Video files are transcribed from their
FIRST audio track only - the video stream and any further audio tracks are ignored.
Each input gets one transcript in <outputDir>, in the same sub-folder structure:
    <inputDir>/a/track.mp3    ->   <outputDir>/a/track.txt
    <inputDir>/b/movie.mkv    ->   <outputDir>/b/movie.txt

With -l an Opus, FLAC or MP4 audio file also gets a copy in <outputDir> with its
transcript embedded: as timed lyrics in Opus and FLAC, as a subtitle track in
.m4a and .m4b. The input is never touched.

With -d every line starts with who says it: the speakers are told apart, and
under -A a model names them from their introductions and what it can find out
about the recording - a voice it cannot name is "Speaker N". -d needs the
huggingFaceToken setting. A transcript still waiting for its names is called
<name>.speakers-unnamed.<format>; the next run finishes one a stopped run left.

The whisper model is picked for this host automatically (the GPU when whisper can
really run on it, otherwise the CPU), and so is how wide it runs, so there is
nothing to configure.

Options:"""

FORMATS = ("txt", "srt", "vtt", "tsv")

# The formats whose output is CUED, and which a batched run has to be asked to
# cut into subtitle-shaped lines rather than one block per speech run.
CUED_FORMATS = ("srt", "vtt")

# What a transcript whose speakers are not named yet has before its extension,
# and the cues kept beside it for the lyrics where its format has none.
UNNAMED = ".speakers-unnamed"
UNNAMED_CUES = UNNAMED + ".lyrics.srt"

# How often the naming beside whisper looks for a new transcript.
_LOOK_SECONDS = 0.5

OPT_SPEC = """
h |  | Print this help page.
f | <format> | Transcript format: txt, srt, vtt or tsv.
                    Default txt
l |  | Also write a copy of each Opus, FLAC, .m4a and .m4b input into the
                    output, with its transcript embedded as lyrics.
d |  | Start every line with who says it: tell the speakers apart, and
                    under -A name them. Needs huggingFaceToken.
P | <text> | With -A and -d: your own instructions for naming the
                    speakers, e.g. "first names only". Only a name the
                    model is sure of is used, whatever they say.
j | <jobs> | Run up to <jobs> transcriptions in parallel.
                    Default: what the card can hold, or one per
                    4 CPU threads on the CPU
{redo}
""".format(redo=redo.option(REDO_PARTS))

# The format has to be one whisper-ctranslate2 knows, or it would only surface as
# a per-file failure deep into the run; the parallelism feeds the pool, where a
# bad number would only show up on the first worker. Both are settled here.
# The choices are joined with an ESCAPED pipe, because the spec is a wire format
# whose fields are separated by a plain one: `\|` is how a field says "a literal
# pipe of my own", and cliSpecField unescapes it. Written with a bare pipe, the
# kind ends at the first choice and every other format is refused.
OPT_CHECKS = """
f | enum:%s | transcript format
j | posInt | job count
""" % "\\|".join(FORMATS)

OPT_VARS = ("f:fmt j:whisperJobs l:lyrics d:diarize P:instructions "
            "R:redo")
OPT_COLUMN = 20
OPT_LONG = "h:help f:format j:jobs l:lyrics d:diarize P:prompt R:redo"


def spec(program: str) -> clioptions.Spec:
    return clioptions.with_shared_options(clioptions.Spec(
        head=USAGE_HEAD.format(program=program),
        options=OPT_SPEC,
        long=OPT_LONG,
        vars=OPT_VARS,
        checks=OPT_CHECKS,
        column=OPT_COLUMN,
        credits=CREDITS,
        tail="\n",
    ))


def _is_video(name: str) -> bool:
    """The one case where a source's speech is not the file itself: a video
    container, whose first audio track has to be lifted out first."""
    return enums.lower_extension_of(name) in [
        enums.shell_lower(e) for e in enums.VIDEO_EXTENSIONS]


def _takes_lyrics(name: str) -> bool:
    """Whether an input is audio in a container a transcript can be embedded
    in; any other is only transcribed."""
    return (not _is_video(name)
            and name.lower().endswith((".opus", ".flac", ".m4a", ".m4b")))


def _input_extensions():
    return (list(enums.AUDIO_EXTENSIONS) + list(enums.LOSSLESS_AUDIO_EXTENSIONS)
            + list(enums.VIDEO_EXTENSIONS))


def _tracks(input_dir: str):
    """Every input, largest first, as paths relative to the input folder.

    Ties keep the order the walk found them in, which is what a stable sort
    over the size does.
    """
    wanted = {e.lower() for e in _input_extensions()}
    found = []
    for parent, _dirs, names in os.walk(input_dir):
        for name in names:
            full = os.path.join(parent, name)
            if not os.path.isfile(full):
                continue
            if os.path.splitext(name)[1].lstrip(".").lower() not in wanted:
                continue
            try:
                size = os.path.getsize(full)
            except OSError:
                continue
            found.append((size, os.path.relpath(full, input_dir)))
    found.sort(key=lambda item: -item[0])
    return [relative for _size, relative in found]


class Run:
    """One transcription run: the settled world its workers inherit."""

    def __init__(self, input_dir, output_dir, fmt, model, ram_root,
                 counter_dir, total, lyrics=False, diarize=False,
                 again=redo.NOTHING):
        self.input_dir = input_dir
        self.output_dir = output_dir
        self.fmt = fmt
        self.model = model
        self.ram_root = ram_root
        # The run's console: the lock every worker prints under, and the
        # count of tracks done.
        self.console = console.Console(counter_dir)
        self.failed_file = os.path.join(counter_dir, "failed")
        self.unnamed_file = os.path.join(counter_dir, "unnamed")
        self.total = total
        # What a run that transcribes settles before its workers start.
        self.longest_part = transcriptparts.MOST_SECONDS
        self.lyrics = lyrics
        self.diarize = diarize
        # Only the cued formats want their lines cut at the words: a
        # transcript that is read has no cues to spoil. Lyrics are timed, so
        # the cues are wanted whatever the format is.
        self.cued = fmt in CUED_FORMATS or lyrics
        self.again = again
        self.run_marker = os.path.join(counter_dir, "runStart")
        with open(self.run_marker, "w"):
            pass

    @property
    def whisperx(self) -> bool:
        """Whether the run's transcripts are WhisperX's."""
        return self.diarize or whisper.engine() == "whisperx"

    @property
    def cpu_retry(self) -> bool:
        """WhisperX is not probed before the run - its PyTorch is not the
        probe's ctranslate2 - so a run of it that fails on the GPU is tried
        again on the CPU."""
        return self.model.get("device") == "cuda" and self.whisperx

    def report_progress(self, label: str, failed: bool = False) -> None:
        """Increment the shared counter and print one clean progress line.

        The counter is a FILE under a lock because the workers are separate
        processes; without flock it is not taken at all and the line comes out
        unnumbered. Under -q only a <failed> line is printed, but every job
        still counts.
        """
        self.console.counted(label, self.total, always=failed)

    def record_failure(self) -> None:
        """Mark the run as having a failed transcription, in a file because the
        workers are separate processes."""
        open(self.failed_file, "w").close()

    def any_failed(self) -> bool:
        return os.path.exists(self.failed_file)

    def prepared(self, relatives):
        """Each input made ready for whisper, as ``((relative, for_whisper,
        work), size)`` for :func:`medialib.lib.workerpool.map`.

        This runs on the queue's own thread, beside the workers: lifting a
        film's audio out is minutes of ffmpeg in which a worker would leave
        the GPU idle, so it is done for the next input while whisper works on
        the last. The size is the input's, the queue's order largest first.
        """
        for relative in relatives:
            if safety.abort_requested():
                return
            ready = self._prepare(relative)
            if ready is not None:
                try:
                    size = os.path.getsize(
                        os.path.join(self.input_dir, relative))
                except OSError:
                    size = 0
                yield ready, size

    def _prepare(self, relative: str):
        """``(relative, for_whisper, work)``, or None when there is nothing
        for whisper to do: already transcribed, or no usable audio."""
        source = os.path.join(self.input_dir, relative)

        # Resume: a finished, non-empty transcript is kept where it is, so a
        # re-run - or one restarted after a Ctrl+C - does not pay for it again.
        # It is tested before anything else, since lifting a film's audio out
        # costs minutes the transcript already made unnecessary.
        if self.is_finished(relative):
            # Left by a run stopped between writing the one and removing the
            # other.
            self._drop_unnamed(relative)
            self.report_progress("already present: " + relative)
            return None

        # Every input gets a directory of its own: the extracted track lives
        # there, and it goes when the job does. The extract is named after
        # that directory, because one whisper call writes the transcripts of
        # all its inputs into one folder, by input name, and two extracts
        # called the same would overwrite each other's.
        work = tempfile.mkdtemp(prefix="whisper.", dir=self.ram_root)
        if not _is_video(relative):
            return relative, source, work
        for_whisper = os.path.join(work, os.path.basename(work) + ".track.wav")
        extracted = toolcapture.run(
            ["ffmpeg", "-nostdin", "-y", "-hide_banner",
             *toolcapture.ffmpeg_loglevel(), "-nostats",
             "-i", source, "-map", "0:a:0", "-ac", "1",
             "-ar", "16000", "-c:a", "pcm_s16le", for_whisper],
            relative,
            warning="no first audio track to transcribe: " + relative)
        if not extracted.ok:
            shutil.rmtree(work, ignore_errors=True)
            self.report_progress("skipped (no audio): " + relative)
            return None
        # A short extraction transcribes cleanly and stops early, and a
        # transcript that simply ends is the hardest kind of wrong to notice -
        # there is no gap in it to see.
        if not durationcheck.verify(relative, source, for_whisper):
            shutil.rmtree(work, ignore_errors=True)
            self.report_progress("skipped (audio extracted short): "
                                 + relative, failed=True)
            return None
        return relative, for_whisper, work

    def _transcript(self, relative: str) -> str:
        return os.path.join(self.output_dir,
                            os.path.splitext(relative)[0] + "." + self.fmt)

    def _audio_copy(self, relative: str) -> str:
        return os.path.join(self.output_dir, relative)

    def _unnamed(self, relative: str) -> str:
        """The transcript of ``relative`` while its speakers have no names."""
        return os.path.join(
            self.output_dir,
            os.path.splitext(relative)[0] + UNNAMED + "." + self.fmt)

    def _unnamed_cues(self, relative: str) -> str:
        return os.path.join(self.output_dir,
                            os.path.splitext(relative)[0] + UNNAMED_CUES)

    def _needs_cues(self, relative: str) -> bool:
        """Whether the lyrics of ``relative`` are made from cues that are not
        the transcript itself."""
        return (self.lyrics and _takes_lyrics(relative)
                and self.fmt not in CUED_FORMATS)

    def is_finished(self, relative: str) -> bool:
        """Whether the output already has all this run makes of
        ``relative``, and it is not to be made again."""
        return self._is_there(relative) and not self.again.replaces(
            redo.TRANSCRIPTS, os.path.join(self.input_dir, relative),
            self._transcript(relative), self.run_marker)

    def _is_there(self, relative: str) -> bool:
        return _has_content(self._transcript(relative)) and not (
            self.lyrics and _takes_lyrics(relative)
            and not os.path.isfile(self._audio_copy(relative)))

    def is_unnamed(self, relative: str) -> bool:
        """Whether an earlier run transcribed ``relative`` and only its
        speakers' names are missing. Where this run wants lyrics and that one
        kept no cues for them, it is transcribed again."""
        if self._is_there(relative) and _older(self._unnamed(relative),
                                               self._transcript(relative)):
            # Left over from before that transcript.
            return False
        return (not self.is_finished(relative)
                and _has_content(self._unnamed(relative))
                and (not self._needs_cues(relative)
                     or os.path.isfile(self._unnamed_cues(relative))))

    def _drop_unnamed(self, relative: str) -> None:
        for path in (self._unnamed(relative), self._unnamed_cues(relative)):
            with contextlib.suppress(OSError):
                os.remove(path)

    def _whisper(self, inputs: list, output_dir: str, plan: dict) -> list:
        """The whisper command for ``inputs``, transcribed into
        ``output_dir`` - one process, so one load of the model for them all -
        on ``plan``, the one whisper's turn was given with."""
        return whisper.command(
            inputs, output_dir, model=plan["modelMulti"], plan=plan,
            # "all" when lyrics need a timed transcript the format is not.
            output_format=("all" if self.lyrics
                           and self.fmt not in CUED_FORMATS else self.fmt),
            cued=self.cued, diarize=self.diarize)

    def _whisper_out(self, for_whisper: str, output_dir: str) -> str:
        """Where whisper writes the transcript of ``for_whisper``: named after
        the input, original extension dropped."""
        name = os.path.splitext(os.path.basename(for_whisper))[0]
        return os.path.join(output_dir, name + "." + self.fmt)

    def _embed(self, relative: str, whisper_out: str) -> None:
        """A copy of the input in the output carrying its transcript as
        lyrics. The copy appears whole, or not at all."""
        timed = (whisper_out if self.fmt in CUED_FORMATS
                 else os.path.splitext(whisper_out)[0] + ".srt")
        target = self._audio_copy(relative)
        os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
        staged = target + ".part" + os.path.splitext(target)[1]
        scratch = tempfile.mkdtemp(prefix="lyrics.", dir=self.ram_root)
        try:
            shutil.copyfile(os.path.join(self.input_dir, relative), staged)
            if transcripttags.embed_transcript(staged, timed, scratch) == 0:
                os.replace(staged, target)
                return
            runlog.warn("lyrics not embedded: " + relative)
            self.record_failure()
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
            if os.path.exists(staged):
                os.remove(staged)

    def _name_speakers(self, relative: str, transcript: str) -> None:
        """Every line of a diarized transcript started with its speaker's
        name, or ``Speaker N`` - and the cues the lyrics are made from, when
        they are a file of their own, with the same names."""
        names = aispeakernames.name_speakers(
            transcript, "A recording, transcribed.\nFile: " + relative,
            log=log)
        timed = os.path.splitext(transcript)[0] + ".srt"
        if timed != transcript and os.path.isfile(timed):
            aispeakernames.relabel_file(timed, names)

    def _keep(self, relative: str, whisper_out: str) -> None:
        """What whisper made of ``relative`` into the output: finished, or
        waiting for its speakers' names."""
        if self.diarize:
            if self._set_aside(relative, whisper_out):
                return
            self._name_speakers(relative, whisper_out)
        self._finish(relative, whisper_out)

    def _set_aside(self, relative: str, whisper_out: str) -> bool:
        """The transcript into the output under the name that says its
        speakers have none yet, for :class:`Naming`. False where the file
        system takes no name that long."""
        marked = self._unnamed(relative)
        try:
            # The cues first: where the transcript is, they are too.
            cues = os.path.splitext(whisper_out)[0] + ".srt"
            if self._needs_cues(relative) and os.path.isfile(cues):
                _move_whole(cues, self._unnamed_cues(relative))
            _move_whole(whisper_out, marked)
        except OSError as error:
            if error.errno != errno.ENAMETOOLONG:
                raise
            return False
        log("Transcribed, its speakers not named yet: " + relative)
        self.await_names(relative)
        return True

    def await_names(self, relative: str) -> None:
        """Tell the run's :class:`Naming` of a transcript to finish - through
        a file, because the workers are separate processes."""
        with open(self.unnamed_file, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(relative) + "\n")

    def name_one(self, relative: str) -> None:
        """The speakers of a transcript set aside named, and the transcript
        given its final name. An interrupt leaves it set aside for the next
        run: a model that was not let finish is not one without an answer."""
        marked = self._unnamed(relative)
        if not os.path.isfile(marked):
            # Two inputs that differ in their extension only share it.
            self.report_progress("already present: " + relative)
            return
        work = tempfile.mkdtemp(prefix="naming.", dir=self.ram_root)
        try:
            transcript = os.path.join(
                work, os.path.basename(self._transcript(relative)))
            shutil.copyfile(marked, transcript)
            cues = self._unnamed_cues(relative)
            if self._needs_cues(relative) and os.path.isfile(cues):
                shutil.copyfile(cues,
                                os.path.splitext(transcript)[0] + ".srt")
            self._name_speakers(relative, transcript)
            if runcontext.interrupted():
                return
            self._finish(relative, transcript)
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def _finish(self, relative: str, transcript: str) -> None:
        if self.lyrics and _takes_lyrics(relative):
            self._embed(relative, transcript)
        _move_whole(transcript, self._transcript(relative))
        self._drop_unnamed(relative)
        self.again.done(redo.TRANSCRIPTS,
                        os.path.join(self.input_dir, relative),
                        self._transcript(relative))
        self.report_progress("transcribed: " + relative)

    def _say_language(self, relative: str, detection) -> None:
        """The line the detection leaves behind, under -v: the language and
        the probability whisper's own output says it transcribed in. A
        detection that was not read says nothing, rather than a guess."""
        if detection is None:
            return
        language, probability = detection
        runlog.detail("%s detected (probability %.3f): %s"
                      % (language, probability, relative))

    @staticmethod
    def _detections(done) -> list:
        """The detections of one whisper call, in input order: whisper prints
        one of its own lines per input it transcribed, and the call's kept
        output is where they are."""
        return whisper.detected_languages(done.output.lines())

    def _join(self, parts: list, work: str, whisper_out: str) -> None:
        """The transcripts of a long recording's parts as the one whisper would
        have written of it whole, and the cues lyrics are made from likewise."""
        formats = {self.fmt}
        if self.lyrics and self.fmt not in CUED_FORMATS:
            formats.add("srt")
        for fmt in formats:
            texts = []
            for path, start in parts:
                stem = os.path.splitext(os.path.basename(path))[0]
                with open(os.path.join(work, stem + "." + fmt),
                          encoding="utf-8", errors="replace") as handle:
                    texts.append((handle.read(), start))
            safety.write_text(os.path.splitext(whisper_out)[0] + "." + fmt,
                              transcriptparts.joined(fmt, texts))

    def _side_by_side(self, made: dict, work: str) -> None:
        """The parts of a run's only recording through as many whisper processes
        at once as the card holds. Each works out what it hears of a part on the
        CPU before the GPU has anything to do; with two, one does that while the
        other is on the GPU.

        What a part is missing afterwards is left for the caller, which tries it
        again and reports it."""
        width = min(int(self.model.get("jobs") or 1), len(made))
        if self.total != 1 or width < 2 or self.model.get("device") != "cuda":
            return

        def run(paths: list) -> None:
            # Between two threads a stop raises in whichever waits for the card.
            with contextlib.suppress(gpu.TurnAborted), \
                    whisper.on_card(self.model, log) as now:
                toolcapture.run(self._whisper(paths, work, now), tool="whisper",
                                report=False)

        with ThreadPoolExecutor(width) as pool:
            paths = list(made)
            for done in [pool.submit(run, paths[at::width]) for at in range(width)]:
                done.result()

    def transcribe_one(self, ready: tuple) -> None:
        """One prepared input through whisper into its mirrored transcript;
        its work directory goes when it is done. One too long for whisper to
        hold goes through it in parts."""
        relative, for_whisper, work = ready
        try:
            log("Transcribing: " + relative)
            whisper_out = self._whisper_out(for_whisper, work)
            seconds = mediaprobe.seconds(for_whisper)
            parts = [(for_whisper, 0.0)]
            count = transcriptparts.count(seconds, self.longest_part)
            if self.diarize:
                # Whole or not at all: a voice is told apart within one part
                # only, and the first speaker of the next is somebody else.
                if not transcriptparts.fits_whole(
                        seconds, hostmem.available_ram_bytes()):
                    runlog.error("%s: %d hours are too long to tell the speakers "
                                 "apart in this host's memory; split it, or "
                                 "transcribe it without -d"
                                 % (relative, seconds // 3600))
                    parts = []
            elif count > 1:
                log("%d hours are transcribed in %d parts: %s"
                    % (seconds // 3600, count, relative))
                parts = transcriptparts.cut(for_whisper, seconds, count, work)
                if not parts and not safety.abort_requested():
                    runlog.error("could not be cut into parts: " + relative)
            if not parts:
                self.record_failure()
                self.report_progress("failed: " + relative, failed=True)
                return
            made = {path: self._whisper_out(path, work) for path, _start in parts}
            if self.whisperx:
                whisper.ready_whisperx(log)

            def attempt(plan=None, report=True):
                with whisper.on_card(plan or self.model, log) as now:
                    ran = toolcapture.run(
                        self._whisper([path for path, out in made.items()
                                       if not os.path.isfile(out)], work, now),
                        relative, tool="whisper", report=report,
                        # The status alone is not the evidence: whisper exits
                        # 0 after a CUDA out-of-memory error, having written
                        # nothing.
                        verify=lambda: ("" if all(map(os.path.isfile,
                                                      made.values()))
                                        else "wrote no transcript"))
                if ran.ok and (now.get(whisper.FELL_BACK)
                               or plan is not None):
                    whisper.note_fallback(self.ram_root, relative)
                return ran

            if len(parts) > 1:
                self._side_by_side(made, work)
                if safety.abort_requested():
                    return
                if all(map(os.path.isfile, made.values())):
                    self._join(parts, work, whisper_out)
                    self._keep(relative, whisper_out)
                    return
            done = attempt(report=not self.cpu_retry)
            if not done.ok and self.cpu_retry and not safety.abort_requested():
                cpu = whisper.on_the_cpu(self.model)
                runlog.warn("whisper failed on the GPU, transcribing on the "
                            "CPU instead (%s%s): %s"
                            % (cpu["modelMulti"],
                               ", which tells the speakers apart slower "
                               "than the audio plays" if self.diarize
                               else "", relative))
                done = attempt(cpu)
            if done.ok:
                detections = self._detections(done)
                self._say_language(relative, detections[0]
                                   if detections else None)
                if len(parts) > 1:
                    self._join(parts, work, whisper_out)
                self._keep(relative, whisper_out)
            else:
                self.record_failure()
                self.report_progress("failed: " + relative, failed=True)
        except gpu.TurnAborted:
            # Stopped while it waited for the GPU: not a failure.
            return
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def transcribe_group(self, group: tuple) -> None:
        """Several prepared inputs through ONE whisper process, so the model
        is loaded into memory once for them all rather than once a file.

        ``group`` is ``(label, members)`` - see :func:`_groups`. A group of
        one is :meth:`transcribe_one`. whisper-ctranslate2 transcribes its
        inputs one after the other and writes each transcript as that input
        is done; an input it cannot transcribe - a CUDA out-of-memory error
        among them - it reports and passes over, and it still exits 0. So the
        evidence is again each input's own transcript: every one that is
        there is kept, and every one that is not is tried once more in a call
        of its own, which is the call today's failure is reported from. What
        a failed group costs is that retry, never the inputs it did finish.
        """
        label, members = group
        long = [member for member in members if len(members) > 1
                and transcriptparts.count(mediaprobe.seconds(member[1]),
                                          self.longest_part) > 1]
        members = [member for member in members if member not in long]
        for member in long:
            self.transcribe_one(member)
        if len(members) == 1:
            self.transcribe_one(members[0])
        if len(members) < 2:
            return
        retry = []
        output_dir = tempfile.mkdtemp(prefix="whisper.group.",
                                      dir=self.ram_root)
        try:
            for relative, _for_whisper, _work in members:
                log("Transcribing: " + relative)
            outs = [self._whisper_out(for_whisper, output_dir)
                    for _relative, for_whisper, _work in members]
            # Not reported here: a file this call missed is tried again on
            # its own, and only that call's failure is the file's.
            if self.whisperx:
                whisper.ready_whisperx(log)
            with whisper.on_card(self.model, log) as now:
                done = toolcapture.run(
                    self._whisper([m[1] for m in members], output_dir, now),
                    label, tool="whisper", report=False,
                    verify=lambda: ("" if all(os.path.isfile(o) for o in outs)
                                    else "wrote no transcript for some files"))
            # One detection per member whisper transcribed, in member order:
            # a member it passed over printed no line, so the lines line up
            # with the members that have a transcript. (The one case they do
            # not - a member whisper transcribed but whose transcript write
            # failed - only shifts the lines of the members after it, under
            # -v, in a run that is already reporting that member.)
            languages = self._detections(done)
            index = 0
            for member, whisper_out in zip(members, outs, strict=True):
                if os.path.isfile(whisper_out):
                    self._say_language(
                        member[0], languages[index]
                        if index < len(languages) else None)
                    index += 1
                    self._keep(member[0], whisper_out)
                    if now.get(whisper.FELL_BACK):
                        whisper.note_fallback(self.ram_root, member[0])
                    shutil.rmtree(member[2], ignore_errors=True)
                else:
                    retry.append(member)
        except gpu.TurnAborted:
            _discard_group(group)
        finally:
            shutil.rmtree(output_dir, ignore_errors=True)
        for member in retry:
            if safety.abort_requested():
                # Stopped: not a failure, and not worth a second start.
                _discard(member)
                continue
            log("Retrying alone: " + member[0])
            self.transcribe_one(member)


class Naming:
    """The naming of the speakers of a run's transcripts, on threads of the
    run's own process: ``beside`` whisper, each transcript as soon as it is
    written, or all of them once :meth:`finish` says whisper is done."""

    def __init__(self, state: Run, width: int, beside: bool) -> None:
        self._state = state
        self._read = 0
        self._named: list[Future] = []
        # One at a time for the inputs that share a transcript's name.
        self._turns: dict[str, threading.Lock] = defaultdict(threading.Lock)
        self._pool = ThreadPoolExecutor(max(1, width),
                                        thread_name_prefix="speaker-names")
        self._whisper_done = threading.Event()
        self._looking: threading.Thread | None = None
        if beside:
            self._looking = threading.Thread(target=self._look, daemon=True,
                                             name="unnamed-transcripts")
            self._looking.start()

    def _look(self) -> None:
        while not self._whisper_done.wait(_LOOK_SECONDS):
            self._hand_on(self._waiting())

    def _waiting(self) -> list[str]:
        """The transcripts set aside since the last look."""
        try:
            with open(self._state.unnamed_file, "rb") as handle:
                handle.seek(self._read)
                lines = handle.read()
        except FileNotFoundError:
            return []
        # A line still being written is the next look's.
        lines = lines[:lines.rfind(b"\n") + 1]
        self._read += len(lines)
        return [json.loads(line) for line in lines.splitlines()]

    def _hand_on(self, relatives: list[str]) -> None:
        for relative in relatives:
            turn = self._turns[os.path.splitext(relative)[0]]
            self._named.append(self._pool.submit(self._name, relative, turn))

    def _name(self, relative: str, turn: threading.Lock) -> None:
        if runcontext.interrupted():
            return
        with turn, errorlog.work_item(
                os.path.join(self._state.input_dir, relative)):
            try:
                self._state.name_one(relative)
            except Exception as error:  # noqa: BLE001 - costs this one only
                runlog.record_crash(error, where=relative)
                self._state.record_failure()
                self._state.report_progress("failed: " + relative,
                                            failed=True)

    def _stop_looking(self) -> None:
        self._whisper_done.set()
        if self._looking is not None:
            self._looking.join()

    def finish(self) -> None:
        """Whisper is done: every transcript still waiting is named. Returns
        once all are."""
        self._stop_looking()
        waiting = self._waiting()
        if waiting and self._looking is None:
            runlog.say("Naming the speakers of %d transcript(s)...\n"
                       % len(waiting))
        self._hand_on(waiting)
        for future in self._named:
            future.result()

    def close(self) -> None:
        """No more of them, once the ones being named have ended."""
        self._stop_looking()
        self._pool.shutdown(cancel_futures=True)


def _names_beside(models: list[llmclient.Llm], plan: Mapping,
                  jobs: int) -> bool:
    """Whether the speakers can be named while whisper runs ``jobs`` times at
    once on ``plan``: the two do not take turns on the card."""
    if plan.get("device") != "cuda":
        return True
    return modelserver.fits_beside(
        [url for llm in models for url in (llm.url, *llm.fallbacks)],
        whisper.job_vram_mib(dict(plan)) * jobs)


def _has_content(path: str) -> bool:
    try:
        return os.path.getsize(path) > 0
    except OSError:
        return False


def _older(path: str, than: str) -> bool:
    try:
        return os.path.getmtime(path) < os.path.getmtime(than)
    except OSError:
        return False


def _move_whole(source: str, target: str) -> None:
    """``source`` moved in whole: a chapter run reading the folder as it fills
    never sees half of one."""
    os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
    # A name the disk cannot take is told apart from a failed move.
    with contextlib.suppress(FileNotFoundError):
        os.lstat(target)
    failure = safety.put_in_place(source, target)
    if failure:
        raise OSError("%s could not be written: %s" % (target, failure))


def _discard(ready: tuple) -> None:
    """An input made ready but never transcribed: its extract let go of."""
    shutil.rmtree(ready[2], ignore_errors=True)


def _discard_group(group: tuple) -> None:
    for member in group[1]:
        _discard(member)


def group_size(files: int, jobs: int) -> int:
    """How many inputs one whisper process is given: the files spread evenly
    over the workers, so a second run is not left idle while the first holds
    them all, and never more than :data:`whisper.WHISPER_GROUP_FILES`."""
    jobs = max(int(jobs), 1)
    even = -(-files // jobs)
    return max(1, min(even, whisper.WHISPER_GROUP_FILES))


def _groups(prepared, size: int):
    """The items of ``prepared`` - ``(ready, bytes)`` pairs - gathered into
    groups of up to ``size`` for one whisper process each, as
    ``((label, members), bytes)``.

    A group is handed on as soon as it is full, its sources add up to
    :data:`whisper.WHISPER_GROUP_BYTES`, or the next input would be written
    under a name already in it (whisper names a transcript after its input,
    and every input of a call writes into one folder). A source that large -
    a film - therefore goes alone and at once: its own transcription dwarfs a
    reload of the model, and holding it back for the next extraction would
    only leave the GPU idle.
    """
    members: list = []
    names: set = set()
    total = 0

    def handed():
        label = members[0][0]
        if len(members) > 1:
            label += " (+%d more)" % (len(members) - 1)
        return (label, tuple(members)), total

    for ready, size_bytes in prepared:
        name = os.path.splitext(os.path.basename(ready[1]))[0].casefold()
        if members and name in names:
            yield handed()
            members, names, total = [], set(), 0
        members.append(ready)
        names.add(name)
        total += size_bytes
        if len(members) >= size or total >= whisper.WHISPER_GROUP_BYTES:
            yield handed()
            members, names, total = [], set(), 0
    if members:
        yield handed()


def main(argv: list, program: str = "transcribe-audio",
         script_dir: str = "") -> int:
    declaration = spec(program)
    result, status = clioptions.read_command_line(declaration, argv)
    if result is None:
        return status

    paths = clioptions.path_arguments(declaration, result.positionals, 2, 2)
    if paths is None:
        return 1

    input_dir, output_dir = paths
    if not os.path.isdir(input_dir):
        clioptions.refuse_missing_dir(declaration, result.positionals[0])
        return 1

    fmt = result.values["fmt"] or "txt"
    lyrics = bool(result.values["lyrics"])
    diarize = bool(result.values["diarize"])
    if diarize and not whisper.diarize_token():
        return safety.refuse(
            "-d tells the speakers apart with a model that is fetched with\n"
            "a Hugging Face token, and the %s setting holds none\n"
            "(docs/requirements.md says how to get one).\n"
            "Nothing was changed." % whisper.TOKEN_VARIABLE, kind="config")
    if clioptions.refuse_instructions(
            declaration, result, "A" in result.given and diarize,
            "needs -A and -d"):
        return 1
    parts = redo.typed(declaration, result, REDO_PARTS)
    if parts is None:
        return 1
    if diarize and aispeakernames.enabled():
        instructions.announce([llmroster.SPEAKER_NAMES])
    # Nought stands for "not overridden": the settlement that fills it in
    # cannot run until the scratch its probe writes into exists.
    jobs = int(result.values["whisperJobs"] or 0)

    runlog.settle_flock()
    try:
        return _transcribe(program, input_dir, output_dir, fmt, jobs, lyrics,
                           diarize, redo.Redo(program, script_dir, parts,
                                              (input_dir, output_dir, fmt)))
    finally:
        # The ffmpeg pin can make the run directory before anything below
        # does, and every refusal after it must hand it back.
        ramscratch.run_exit_cleanup()


def _transcribe(program: str, input_dir: str, output_dir: str, fmt: str,
                jobs: int, lyrics: bool = False, diarize: bool = False,
                again: redo.Redo = redo.NOTHING) -> int:
    ffmpegselect.select_ffmpeg()
    ffmpegselect.report_ffmpeg_selection()
    if tooldeps.require_tools(
            program, tooldeps.command_tools("transcribe-audio")):
        return 1
    runlog.warn_uncounted_progress()

    # Nothing to transcribe? Say so and stop before the output folder is built.
    wanted = ("audio files (%s) or video files to take the first audio track "
              "from (%s)"
              % (enums.extension_list(list(enums.AUDIO_EXTENSIONS)
                                      + list(enums.LOSSLESS_AUDIO_EXTENSIONS)),
                 enums.extension_list(list(enums.VIDEO_EXTENSIONS))))
    tracks = _tracks(input_dir)
    if not tracks:
        return safety.fail_no_relevant_input(input_dir, wanted)

    os.makedirs(output_dir, exist_ok=True)

    safety.init_abort_flag()
    safety.trap_run_abort()
    ramscratch.init_ram_base()
    ram_root, status = ramscratch.ram_scratch_dir("transcribeAudio")
    if status != 0 or not ram_root:
        return safety.no_scratch()
    ramscratch.add_exit_cleanup([ram_root])

    cores = str(runlog.cpu_count())
    # Settled when it is first read, so a run that only has names to give
    # takes no turn on the GPU for whisper.
    model = whisper.LazyPlan(functools.partial(
        whisper.init_whisper_model, cores, ram_root, log,
        whisper.DIARIZE_VRAM_MIB if diarize else 0))

    started = time.time()

    def footer():
        total = int(time.time() - started)
        total = total if total > 0 else 0
        runlog.say("\nStats\n=====\n")
        runlog.say("Files:        %d\n" % len(tracks))
        runlog.say("Total time:   %d s (%s)\n" % (total, fmt_hms(total)))
        durationcheck.report()
        whisper.report_fallbacks(ram_root)

    durationcheck.init_log()
    safety.set_run_footer(footer)

    treewalk.mirror_folders(input_dir, output_dir)

    counter_dir, status = ramscratch.ram_scratch_dir(
        "transcribeAudio.progress")
    if status != 0 or not counter_dir:
        return safety.no_scratch()
    ramscratch.add_exit_cleanup([counter_dir])

    state = Run(input_dir, output_dir, fmt, model, ram_root, counter_dir,
                len(tracks), lyrics, diarize, again)
    again.announce(redo.TRANSCRIPTS, [os.path.join(input_dir, track)
                                      for track in tracks
                                      if state._is_there(track)])
    unnamed = [track for track in tracks if state.is_unnamed(track)]
    for track in unnamed:
        state.await_names(track)
    waiting = set(unnamed)
    queue = [track for track in tracks if track not in waiting]
    if unnamed:
        runlog.say("%d transcript(s) of an earlier run only need their "
                   "speakers named.\n" % len(unnamed))
    transcribes = not unnamed or any(not state.is_finished(track)
                                     for track in queue)
    jobs = int(jobs or model["jobs"]) if transcribes else 1
    # The pool is never wider than the work.
    width = min(jobs, len(queue))
    if transcribes:
        # Settled once, so that every worker cuts alike.
        state.longest_part = transcriptparts.longest_part(
            hostmem.available_ram_bytes(), max(jobs, int(model["jobs"] or 1)))
        if diarize and model["device"] != "cuda":
            runlog.warn("-d runs on the CPU: telling the speakers apart there "
                        "takes longer than the audio plays")
        runlog.say("Transcribing %d file(s) on %d worker(s)...\n"
                   % (len(queue), width))
    naming = None
    if diarize or unnamed:
        models = aispeakernames.models_asked()
        beside = not transcribes or _names_beside(models, model, width)
        if not beside:
            log("Whisper and the language model do not fit on the GPU "
                "together: the speakers are named once every file is "
                "transcribed")
        naming = Naming(state, models[0].lanes() if models else 1, beside)
    try:
        # Each worker spans all CPU threads or the GPU, which is why the width
        # is whisper's and not the core count. The workers start on the first
        # input made ready; the rest are made ready while they work. The inputs
        # go to whisper in groups, one process - one load of the model - a
        # group.
        groups = _groups(state.prepared(queue), group_size(len(queue), jobs))
        workerpool.map(groups, jobs, state.transcribe_group, prepared=True,
                       look_ahead=1, discard=_discard_group, start_after=1)
        safety.exit_if_aborted()
        if naming is not None:
            naming.finish()
            safety.exit_if_aborted()
    finally:
        if naming is not None:
            naming.close()
    again.finish()
    runlog.say("Done.\n")
    safety.print_run_footer()
    # A file that came out with no transcript, or with a short one, means
    # the run did not do what it was asked, and a caller chaining commands
    # has to see that.
    return workerpool.exit_status(
        1 if durationcheck.failures() or state.any_failed() else 0)


def cli(argv: list | None = None) -> int:
    return launch(main, __spec__.name, argv)


if __name__ == "__main__":
    sys.exit(cli())
