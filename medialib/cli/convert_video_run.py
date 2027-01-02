"""convert-video's run: what it settles at startup, and what it does per file.

The decisions - the profile tables, the quality level, the chunk plan, the
argument string, the -t test - are `medialib/cli/convert_video.py`. This is the
run around them: the per-file plan and its look-ahead, and the closing report.
What it settles once is `convert_video_startup.py`; what it asks the tools,
`convert_video_probes.py`; the Dolby Vision and HDR10+ side-work,
`convert_video_hdr.py`; and the encodes and the mux, `convert_video_encode.py`.

The order of the per-file work is the point of it. The video encode is by far the
most expensive thing here and lives in RAM until the mux writes it out, so it is
never lost to a failure of the cheap parts: if the audio, or the mux of the
subtitles, attachments, chapters and metadata, fails, the finished video is still
written to disk on its own and marked " (video only)".
"""

import concurrent.futures
import os
import shutil
import sys
import threading
import time

from medialib import commands
from medialib.cli import convert_video as rules
from medialib.cli import convert_video_chapters as chapterwork
from medialib.cli import convert_video_encode as encode
from medialib.cli import convert_video_hdr as hdr
from medialib.cli import convert_video_probes as probes
from medialib.cli import convert_video_resume as resume
from medialib.cli import convert_video_source as videosource
from medialib.cli import convert_video_startup as startup
from medialib.launch import launch
from medialib.lib import (
    aivideoprofile,
    batchplan,
    chapters,
    clioptions,
    console,
    durationcheck,
    editionchapters,
    encoderesume,
    enums,
    errorlog,
    ffmpegselect,
    finetexture,
    formatting,
    modelmeter,
    packetgaps,
    pausecontrol,
    ramscratch,
    redo,
    resolutions,
    runlog,
    safety,
    scenecuts,
    segments,
    statusline,
    tooldeps,
    upscale,
    videocrop,
    videograin,
    workerpool,
)
from medialib.lib.runlog import log

# How many files to convert are kept prepared ahead of the one encoding. Files
# the preparation passes over - up to date, or not worth converting - do not
# count, so this is two encodes' worth of slack for a preparation that runs
# long, at the cost of nothing more than their probes being done early: the
# one thing a prepared file can hold that is large, a Dolby Vision
# intermediate, has a slot of its own (Run.dv_slot).
LOOKAHEAD = 2


# --- one file -----------------------------------------------------------------

class Plan:
    """One file, prepared: everything settled about it before its encode starts.

    The file after the one encoding is prepared while that one runs, so what
    varies from file to file cannot live on the run's Settings - a chunk worker
    of the file encoding would read the NEXT file's crop and grain. Each file is
    handed a Settings of its own instead, and that copy is what its workers get.
    """

    def __init__(self, relative: str, settings) -> None:
        self.relative = relative
        # "[3/12] ", its place among the run's files, the passed-over ones
        # counted; "" for a file prepared outside a run's walk.
        self.position = ""
        self.settings = settings
        self.source = os.path.join(settings.input_dir, relative)
        self.output = rules.output_path_of(relative, settings.input_dir,
                                           settings.output_dir)
        self.directory = segments.chunk_dir_for(settings.chunk_root, relative)
        self.duration = 0.0
        # The picture's own length, which can be shorter than the container's.
        self.video_duration = 0.0
        self.replacing = False
        self.size_text = ""
        # The chunk boundaries, start to end, or [] for a file encoded whole,
        # and what each interior one was moved onto.
        self.bounds: list = []
        self.cut_kinds: list = []
        # The times of each chunk's first and last frame, None where they were
        # not read.
        self.starts: list = []
        self.lasts: list = []
        # What an earlier run left of it, to go on from.
        self.resumed: encoderesume.State | None = None
        # Whether its encode was ended and saved for a later run.
        self.saved = False
        # Overlapped per-chunk grain measurement futures started as each chunk
        # finishes encoding, collected in finish() before writing the grain.
        self.grain_pool: concurrent.futures.ThreadPoolExecutor | None = None
        self.grain_futures: dict[int, concurrent.futures.Future] = {}
        # The scratch holding a Dolby Vision intermediate, and whether this file
        # holds the run's one slot for it.
        self.scratch = ""
        self.holds_dv_slot = False
        self.source_dv_profile = ""
        # The source's HDR10+ metadata read out for the encode to be given back,
        # or "" when this file does not keep it.
        self.hdr10plus_metadata = ""
        # How many of its frames measured as top field first, bottom field first
        # and progressive, None before that or where it could not be told.
        self.fields: tuple | None = None


def chunk_bounds(duration: float, count: int) -> list:
    """Where a file of <duration> is cut for <count> chunks, from 0 to the end,
    or [] when it is encoded whole."""
    if int(duration) < 2 or count <= 1:
        return []
    # Never make sub-second chunks.
    count = min(count, int(duration))
    bounds = (["0"] + rules.equal_boundaries(duration, count)
              + ["%.3f" % duration])
    return bounds if len(bounds) > 2 else []


class _NotConverted(Exception):
    """A file dropped part-way through its preparation: interrupted, or
    ``skipped`` - refused, and counted as such."""

    def __init__(self, skipped: bool = False) -> None:
        super().__init__()
        self.skipped = skipped


class Run:
    """The run's mutable state: what the closing report is read out of."""

    # How many consecutive files the card may fail to decode before its answer
    # stops being asked of: a driver that cannot take these pictures rarely
    # starts taking them mid-run, and every question costs an ffmpeg and a
    # turn on the card.
    _NVDEC_GIVE_UP = 4

    def __init__(self, settings) -> None:
        self.settings = settings
        # -A's language model, and the lock that has one file chaptered at a
        # time: whisper fills the GPU on its own, and a local model shares it.
        self.llm = None
        self.chaptering = threading.Lock()
        # -p auto's vision model and its cumulative usage across the run.
        self.profile_llm = None
        self.profile_spans = modelmeter.Spans()
        self.profile_tally = modelmeter.Tally()
        self.start = time.time()
        self.converted = 0
        self.skipped = 0
        self.failed = 0
        self.frames = 0
        self.video_seconds = 0.0
        # A Dolby Vision intermediate is most of a film's video stream, and the
        # file prepared ahead must not hold a second one beside the encoding
        # file's: whoever converts one takes this, and the encode that is done
        # reading it hands it back.
        self.dv_slot = threading.Semaphore(1)
        # The file whose video is being encoded.
        self.encoding: Plan | None = None
        self.tally = threading.Lock()
        # Which decoder reads films' pictures, settled on the card's answer
        # for the first file asked and carried from there: how many times the
        # card said no along the way, and whether the run has said so.
        self.nvdec_reads = False
        self.nvdec_no_answers = 0
        self.nvdec_said = False

    def prepare(self, relative: str) -> "Plan | None":
        """ONE video's preparation: resume-skip an up-to-date output, ask -t
        whether it is worth converting, and settle the grain, the Dolby Vision
        mode, the crop, the HDR10+ and the chunk boundaries. None for a file
        that is not converted.
        """
        settings = rules.Settings(**self.settings.__dict__)
        plan = Plan(relative, settings)

        # A pause holds the NEXT file off too: preparing it is ffmpeg runs of
        # its own that would otherwise start up on a machine whose CPU was just
        # handed back.
        pausecontrol.wait_while_paused()

        geometry = self._worth_converting(plan)
        if geometry is None:
            return None

        # Checked between the probes, because Ctrl+C only kills the ffmpeg
        # running at that moment: the run waits for this thread on its way out,
        # and every probe started after the interrupt would run to its end.
        if safety.abort_requested():
            return None
        if plan.fields is None:
            plan.fields = videosource.interlace_counts(plan.source,
                                                       settings.decode_accel)

        if safety.abort_requested():
            return None
        # From here the plan may hold the run's one Dolby Vision slot, so every
        # way out that does not hand the plan on hands the slot back first.
        try:
            self._settle_dolby_vision(plan)
            self._note_static_hdr(plan)
            self._settle_picture(plan, geometry)
            if plan.resumed is not None:
                self._settle_resumed(plan)
        except _NotConverted as dropped:
            self._release_dv(plan)
            if dropped.skipped:
                shutil.rmtree(plan.directory, ignore_errors=True)
                self.count("skipped")
            return None
        return plan

    @staticmethod
    def _made_again(plan: Plan) -> bool:
        """Whether the output that is there already is to be made again."""
        return plan.settings.redo.replaces(redo.OUTPUT, plan.output,
                                           plan.output)

    def _worth_converting(self, plan: Plan) -> "tuple | None":
        """The source's (width, height, sar) when it is to be converted, or
        None when its output is up to date or -t finds the conversion not
        worth it. Measures the durations and, where asked for, the grain."""
        settings, relative, source = plan.settings, plan.relative, plan.source
        plan.duration = duration = videosource._media_duration(source)
        plan.video_duration = videosource._video_duration(source, duration)
        # An output already here is the out-of-date result of an earlier run, and
        # replacing it is the whole point of converting this file again. Remembered
        # now, because after the encode a file at that path is no longer
        # distinguishable from one that turned up while the encode ran.
        #
        # Up to date means as long as the source by the measure a finished
        # mux is accepted by: compared with no slack at all, an output whose
        # audio ends a few milliseconds before the source's does is "short",
        # and every rerun encodes the whole library again; compared with less
        # slack than the length check allows, an output that check let through
        # is encoded again every run. An output cut short by more still counts
        # as not done.
        plan.replacing = os.path.isfile(plan.output)
        if plan.replacing:
            out_duration = videosource._media_duration(plan.output)
            if duration > 0 and durationcheck.length_matches(
                    duration, out_duration) and not self._made_again(plan):
                if settings.redo.again(redo.CHAPTERS, plan.output) \
                        and self.llm is not None:
                    self._rechapter(plan)
                else:
                    log("Up to date, skipping: " + relative)
                self.count("skipped")
                return None

        plan.resumed, why = resume.look_for(plan)
        if why:
            self._pass_over_saved(relative, why)
            return None

        # Only mkvmerge writes a file with several cuts, and that is found out
        # here rather than after hours of encoding.
        if editionchapters.several(source) and not probes._has_tool("mkvmerge"):
            runlog.error("%s: holds several cuts, which needs mkvmerge "
                         "(mkvtoolnix) to keep: not converted" % relative)
            self.count("failed")
            return None

        # A large source (e.g. a 4K Blu-ray remux) can produce chunks plus a
        # rejoined video intermediate that exceed available RAM. Spill this
        # file's chunk scratch to disk when it will not fit in the run's RAM
        # scratch; smaller files in the same run stay in RAM.
        try:
            source_size = os.path.getsize(source)
        except OSError:
            source_size = 0
        if source_size:
            free = ramscratch.ram_dir_free_bytes(settings.chunk_root)
            if free is not None and source_size > free:
                spill, on_disk, status = ramscratch.ram_scratch_dir_for(
                    str(source_size), "convertVideo.chunks")
                if status == 0 and on_disk and spill:
                    ramscratch.add_exit_cleanup([spill])
                    settings.chunk_root = spill
                    plan.directory = segments.chunk_dir_for(spill, relative)
                    log("  Too large for RAM scratch, encoding chunks on "
                        "disk: " + relative)

        directory = plan.directory
        os.makedirs(directory, exist_ok=True)

        # Which decoder reads this file's pictures from here on, so that every
        # decode downstream of it - the probes, the chunk planning, the grain
        # measure in finish() - goes through the ladder settled for this file.
        self._settle_file_decode(plan)

        if settings.auto_video_profile:
            self._settle_auto_profile(plan)
            if safety.abort_requested():
                shutil.rmtree(directory, ignore_errors=True)
                return None
        # Before the grain is measured: whether it is measured at all depends
        # on the build the file is encoded with.
        self._settle_svt_build(plan)

        # The source's coded size, and the size it will actually be ENCODED at -
        # the same unless -r caps this one. The encoded size is what the chunk
        # planning goes by: a 2160p source scaled down to 1080p does a 1080p
        # file's worth of encoding work. Settled a second time once -c has
        # measured the file, since a crop moves it too.
        width, height, _order, sar = videosource.video_dimensions(source)
        enc_width, enc_height = resolutions.capped(width, height,
                                                   settings.max_resolution)
        # With -u the -t test judges the size the file would be enlarged to.
        # The crop is not measured yet, so this is the uncropped picture's.
        enlarged = resolutions.enlarged(width, height,
                                        settings.upscale_resolution, sar)
        if enlarged:
            enc_width, enc_height = enlarged

        # Before the grain: woven fields would be measured as some.
        if settings.deinterlace_wanted:
            self._settle_deinterlacing(plan)
        whole_frames = rules.deinterlace_filter(settings.deinterlace)

        # Film grain: measure THIS source, which is how strongly the encoder
        # denoises it. What the encode then lost is given back in finish().
        source_grain = ""
        if rules.measures_noise(settings):
            pausecontrol.wait_while_paused()
            settings.grain_level = videograin.grain_level_for(
                source, relative, videosource._media_duration,
                videosource._dimensions_line, runlog.jobs_per_core,
                rules.decode_rungs(settings), whole_frames,
                scrub=bool(settings.scrub_binary))
            source_grain = settings.grain_level

        if settings.test_source_bitrate:
            if not source_grain:
                pausecontrol.wait_while_paused()
                source_grain = videograin.source_grain_for(
                    source, relative, videosource._media_duration,
                    videosource._dimensions_line, runlog.jobs_per_core,
                    rules.decode_rungs(settings), whole_frames)
            if not rules.conversion_worthwhile(relative, width, height,
                                               enc_width, enc_height,
                                               source_grain, settings):
                shutil.rmtree(directory, ignore_errors=True)
                self.count("skipped")
                return None
        if (rules.measures_noise(settings) and not enlarged
                and resolutions.tier_of(enc_width, enc_height) == "2160p"):
            self._settle_removal(plan, width, height, whole_frames)
        return width, height, sar

    def _settle_removal(self, plan: Plan, width, height, first: str) -> None:
        """How much of the measured noise is taken out before the encode: less of
        it where that would take out fine texture instead of grain."""
        settings = plan.settings
        level = int(settings.grain_level or 0)
        if level <= finetexture.WEAK_LEVEL:
            return
        pausecontrol.wait_while_paused()
        rate = videosource.video_frame_rate(plan.source)
        if "/" in rate:
            num, den = rate.split("/", 1)
            fps = int(num) / int(den)
        else:
            fps = 0.0
        megabits = finetexture.cost(
            plan.source, plan.duration, int(width), int(height),
            rules.video_ffmpeg(settings), settings.decode_accel.split(), first,
            runlog.jobs_per_core(3), fps=fps)
        if megabits is None:
            if not safety.abort_requested():
                log("Noise removal: at full strength, what the noise costs could "
                    "not be measured: %s" % plan.relative)
            return
        chosen = finetexture.removal(level, megabits)
        settings.grain_level = str(chosen.level)
        # How much softer is in libsvtav1's levels: what the denoise leaves
        # in has to be paid for, by whichever denoised. A GPU filter ahead of
        # a software encode leaves its synthesis and rate control exactly as
        # they are, so it pays for what it keeps as always; av1Nvenc's scrub
        # is a pipeline around the encode of its own, calibrated without the
        # softer level.
        settings.softer = (0 if settings.encoder == "av1_nvenc"
                           else chosen.softer)
        if chosen.level == level:
            log("Noise removal: at full strength, the noise costs %.1f Mbit/s: %s"
                % (megabits, plan.relative))
            return
        log("Noise removal: weakened from %d to %d to keep fine texture, the noise "
            "costs only %.1f Mbit/s%s: %s"
            % (level, chosen.level, megabits,
               "" if settings.quality_given or not settings.softer
               else ", and encoded %d levels softer" % settings.softer,
               plan.relative))

    def _settle_deinterlacing(self, plan: Plan) -> None:
        """Whether -D applies to this file, and the field order it is read in."""
        settings = plan.settings
        plan.fields = fields = videosource.interlace_counts(
            plan.source, settings.decode_accel)
        settings.deinterlace = videosource.field_order_of(
            fields, settings.deinterlace_wanted)
        if settings.deinterlace:
            log("Deinterlacing, %s: %s"
                % (enums.FIELD_ORDERS[settings.deinterlace], plan.relative))
        elif not fields or not sum(fields):
            log("WARNING: %s is not deinterlaced: whether it is interlaced could "
                "not be measured. -D tff or bff does it anyway." % plan.relative)
        elif videosource.upscale_blocked_by_fields(fields):
            log("WARNING: %s is not deinterlaced: with %s it is more likely "
                "telecined film, which needs its original frames put back "
                "together." % (plan.relative,
                               videosource.upscale_blocked_by_fields(fields)))

    def _pass_over_saved(self, relative: str, why: str) -> None:
        log("Encoded in part by an earlier run, but %s. The same options and source "
            "carry on with it, and -R output starts it over. Skipping: %s"
            % (why, relative))
        self.count("skipped")

    def _settle_resumed(self, plan: Plan) -> None:
        """What is left to do of a film an earlier run saved. Raises
        :class:`_NotConverted` where an encode made now would not go on from it."""
        assert plan.resumed is not None
        why = resume.mismatch(plan)
        if safety.abort_requested():
            raise _NotConverted()
        if why:
            self._pass_over_saved(plan.relative, why)
            raise _NotConverted()
        log("Resuming %s: %d %% already encoded"
            % (plan.relative, 100 * plan.resumed.share()))

    def _settle_auto_profile(self, plan: Plan) -> None:
        """Pick this file's video profile with the vision model (-p auto) and
        re-settle the profile-dependent grain settings on ``plan.settings``."""
        settings = plan.settings
        pausecontrol.wait_while_paused()
        if safety.abort_requested():
            return
        if plan.resumed is not None:
            settings.video_profile = plan.resumed.profile
        else:
            models = [self.profile_llm] if self.profile_llm is not None else None
            settings.video_profile = aivideoprofile.classify(
                plan.source, plan.relative, plan.duration, plan.directory,
                models=models,
                decode_accel_args=settings.decode_accel,
                run_spans=self.profile_spans,
                run_tally=self.profile_tally,
                log=log,
            ).profile
        # Raises UnknownProfile for one the profile table does not have.
        rules.profile_args(rules.video_profiles(), settings.video_profile)
        settings.grain_level, settings.grain_probe_wanted = \
            startup._settle_grain(settings, settings.grain_option)

    def _settle_svt_build(self, plan: Plan) -> None:
        """Pick the SVT-AV1 build THIS file is encoded with, from the builds
        that can run the profile, and re-settle the grain for it.

        The run's own build was ranked for the run as a whole; a folder of HDR
        and SDR films has files a different build suits better. A file whose
        best build is the run's own changes nothing.
        """
        settings = plan.settings
        builds = settings.svt_builds
        if len(builds) < 2:
            return
        if rules.encoder_of(rules.profile_args(
                rules.video_profiles(), settings.video_profile)) != "libsvtav1":
            return
        hdr_source = probes.is_hdr(plan.source)
        binary = probes.svt_build_for_file(builds, hdr_source,
                                           settings.svt_fork)
        if not binary:
            return
        startup.apply_svt_build(settings, builds[binary])
        own = ffmpegselect.selected_ffmpeg()
        settings.svt_ffmpeg = "" if binary == own else binary
        if settings.svt_ffmpeg:
            log("  SVT-AV1 build for this file: %s (%s, %s source): %s"
                % (binary, probes._KIND_LABEL[builds[binary].kind],
                   "HDR" if hdr_source else "SDR", plan.relative))

    def _settle_picture(self, plan: Plan, geometry: tuple) -> None:
        """The crop, the upscale, the HDR10+ and the chunk boundaries, once the
        Dolby Vision mode is settled. Raises :class:`_NotConverted` for a file
        interrupted or refused on the way."""
        settings, relative, source = plan.settings, plan.relative, plan.source
        width, height, sar = geometry
        if safety.abort_requested():
            raise _NotConverted()

        # After the Dolby Vision decision, because a file that keeps its RPU
        # cannot be cropped, and after the -t test, so a source this run is not
        # going to convert is not measured for a crop it will never use.
        settings.crop = self._settle_crop(relative, source, settings)
        crop_width, crop_height = rules.cropped_size(width, height,
                                                     settings.crop)
        enc_width, enc_height = resolutions.capped(crop_width, crop_height,
                                                   settings.max_resolution)
        # After the crop, because it is the picture left inside the bands that
        # is enlarged, and the engine is built for exactly that frame.
        if settings.upscale_stack is not None:
            if not self._settle_upscale(plan, width, height, sar, crop_width,
                                        crop_height):
                raise _NotConverted(skipped=True)
            if settings.upscale_size:
                enc_width, enc_height = (
                    int(side) for side in settings.upscale_size.split("x"))
        # An upscaled file is not encoded as-is, so neither warning would be
        # true of it: its fields were checked to be progressive, and its pixels
        # come out square.
        if not settings.upscale_size:
            rules.warn_source_geometry(
                relative, "" if settings.deinterlace
                else videosource.interlace_verdict_of(plan.fields), sar)
        plan.size_text = self._size_text(width, height, crop_width,
                                         crop_height, enc_width, enc_height,
                                         upscaled=bool(settings.upscale_size))

        # After the crop, because whether the metadata survives it depends on
        # what the frame it describes turns into.
        if safety.abort_requested():
            raise _NotConverted()
        plan.hdr10plus_metadata = hdr.prepare_hdr10plus(
            relative, source, plan.directory, settings,
            reframed=bool(settings.crop) or (str(enc_width), str(enc_height))
            != (str(width), str(height)))

        self._settle_decoding(plan)

        # A regular batch of short clips encodes whole files in parallel (no
        # chunking). Otherwise, a hardware encode uses one chunk per NVENC
        # engine on shorter files and subdivides longer ones (20+ min) so
        # per-chunk grain measurement overlaps the encode; a software encode
        # uses the resolution-driven count that fills the CPU cores.
        whole_batch = settings.whole_file_parallel > 1
        if whole_batch:
            count = 1
        elif settings.hardware_encode:
            count = rules.nvenc_chunk_count(
                settings.nvenc_engines, plan.duration, whole_batch=False)
        else:
            count = rules.chunk_count_for(enc_width, enc_height, settings.cores)
        if not settings.hardware_encode and not whole_batch:
            # The count is the file's own: the run's summary names the policy,
            # this names the tier the file fell on and the cores it was scaled
            # to, so the number in the Chunking line below is reachable from
            # its reason.
            runlog.detail("%s: %d chunk(s) - the %s tier, scaled to %d cores"
                          % (relative, count,
                             resolutions.tier_of(enc_width, enc_height),
                             settings.cores))
        if plan.resumed is not None:
            resume.divide(plan)
        else:
            self._settle_chunks(plan, count)
        self._settle_quality_note(plan, enc_width, enc_height,
                                  "" if settings.upscale_size else sar)

    def _settle_file_decode(self, plan: Plan) -> None:
        """Which decoder reads this file's pictures.

        The ladder's top rung is the NVIDIA card's own decode units, asked
        about THIS source - which codecs, bit depths and sizes they take
        differs by generation - and the rung beneath it is whatever
        :func:`convert_video_startup._decode_accel` settled on for the machine
        (the iGPU's VAAPI, macOS VideoToolbox) or software. A yes is carried
        for the whole run: the question is as much about the machine and its
        driver as about the file, and asking it afresh per file would take a
        turn on the card - pushing the language model off a full one - over
        and over. What the promotion governs is the RUN's READS - the probes,
        the chunk planning, the grain measure - where a read that comes up
        short is read again without hardware flags at spawn time
        (:func:`grainmatch._read`, :func:`scenecuts.window_frames`). The
        encoder's own input does not ride the promotion
        (:func:`convert_video.encode_decode_args` keeps it on the machine's
        rung): a read falls back and measures again, an encode that died on
        a decoder failing mid-film costs the film."""
        settings = plan.settings
        if self.nvdec_reads:
            settings.decode_accel = probes.NVDEC_DECODE
            return
        if self.nvdec_no_answers >= self._NVDEC_GIVE_UP:
            return
        if probes.decode_ladder(plan.source, "") == probes.NVDEC_DECODE:
            self.nvdec_reads = True
            settings.decode_accel = probes.NVDEC_DECODE
            if not self.nvdec_said:
                self.nvdec_said = True
                runlog.detail("Hardware decode: films' pictures are read on "
                              "the NVIDIA card (NVDEC) wherever it answers "
                              "for them.")
        else:
            self.nvdec_no_answers += 1

    def _settle_decoding(self, plan: Plan) -> None:
        """Whether an NVENC encode is decoded on its own card, which saves the way
        through the iGPU, or as everything else is."""
        settings = plan.settings
        if not settings.hardware_encode or settings.upscale_size:
            return
        settings.nvdec = probes.nvdec_decodes(rules.video_source_for(
            plan.relative, settings.input_dir, settings.dolby_vision_source))
        if not settings.nvdec and not safety.abort_requested():
            log("Hardware decode: the NVIDIA GPU cannot decode this one, using %s: %s"
                % ("the iGPU" if rules.encode_decode_args(settings) else "software",
                   plan.relative))

    def _settle_chunks(self, plan: Plan, count: int) -> None:
        """Where the file is cut into its ``count`` chunks, each cut on a change of picture
        near it. Raises :class:`_NotConverted` when interrupted."""
        settings, relative = plan.settings, plan.relative
        plan.bounds = chunk_bounds(plan.duration, count)
        # Last, because it reads the video the encode will: the Dolby Vision
        # intermediate where there is one.
        video = rules.video_source_for(relative, settings.input_dir,
                                       settings.dolby_vision_source)
        if plan.bounds and safety.abort_requested():
            raise _NotConverted()
        late = videosource.lateness_of(video)
        if plan.bounds:
            pausecontrol.wait_while_paused()
            (plan.bounds, plan.cut_kinds, plan.starts,
             plan.lasts) = scenecuts.aligned_bounds(
                 video, plan.bounds, rules.decode_rungs(settings), late)
            if plan.starts and plan.starts[0] is not None:
                plan.starts[0] += videosource.start_shift(video)
        elif late > 0:
            # Only where the first packet says the picture starts late is it worth a
            # decode to find out exactly when.
            settings.first_frame = scenecuts.first_frame(
                video, late + scenecuts.SCENE_WINDOW, settings.decode_accel)
            if settings.first_frame is not None:
                settings.first_frame += videosource.start_shift(video)

    def _settle_quality_note(self, plan: Plan, enc_width, enc_height,
                             sar: str = "") -> None:
        """The quality level this file actually encodes at, spoken under -v when
        the resolution bias moved it off the profile's.

        The run's summary names the policy and the curve; the encode then
        applies it per file on the size that file is ENCODED at, and applies it
        in silence - the level the argument string ends up with is a local of
        that application, nowhere else to be read. Said here, where the size is
        settled and the figures are the same ones the encode will use.
        """
        settings, relative = plan.settings, plan.relative
        if settings.quality_given:
            return
        base = rules.profile_args(rules.video_profiles(),
                                  settings.video_profile)
        if not rules.video_quality_flag(base):
            return
        settled = rules.apply_video_quality(base, enc_width, enc_height,
                                            softer=settings.softer, sar=sar)
        before = rules._LEVEL.search(base)
        after = rules._LEVEL.search(settled)
        if not before or not after or before.group(2) == after.group(2):
            return
        bias = rules.quality_bias_for(enc_width, enc_height, sar)
        line = ("%s: quality %s -> %s, biased %+d for the %sx%s frame it is "
                "encoded at"
                % (relative, before.group(2), after.group(2), bias,
                   enc_width, enc_height))
        if settings.softer:
            line += " and %+d for the noise left in" % settings.softer
        if int(after.group(2)) != int(before.group(2)) + bias + settings.softer:
            ceiling = rules.video_quality_max(base)
            kind = ("maximum" if int(after.group(2)) == ceiling
                    else "minimum")
            line += ", stopped at %s, the encoder's %s" % (after.group(2),
                                                           kind)
        runlog.detail(line)

    def convert(self, plan: Plan) -> int:
        """ONE prepared video, produced in three overlapping parts and muxed.

        VIDEO is cut into chunks - one per NVENC engine for a hardware encode, or
        resolution-driven for a software one - and encoded in parallel. AUDIO is
        transcoded in software alongside it, because with hardware video work the
        CPU is otherwise idle and even for a software encode the few tracks are
        cheap. Then the MUX.
        """
        return self.start_convert(plan)()

    def start_convert(self, plan: Plan, *, show_progress: bool = True):
        """The part of :meth:`convert` the encoder is busy for: the audio
        started, the video encoded. What is left - waiting for the audio, the
        mux and the checks of what came out - is handed back as a callable that
        returns the file's status, so the run can start the NEXT file's video
        encode while it runs: none of it needs the encoder, and done in front of
        the next encode it is the encoder sitting idle between two films.
        """
        settings = plan.settings
        relative, directory = plan.relative, plan.directory
        if show_progress:
            self.encoding = plan
        if plan.resumed is not None:
            resume.link(plan)
        try:
            # The audio starts NOW so it runs alongside the video pass: with
            # hardware video decode and encode the CPU is otherwise idle, and
            # even for a software encode the few tracks are cheap, so it
            # overlaps for free instead of running afterwards. Started the way
            # every worker is, not forked: the look-ahead and the previous
            # file's mux are threads of this process.
            audio = workerpool.start_worker(
                _audio_worker, (relative, directory, settings),
                os.path.join(settings.input_dir, relative))
            # -A's chapters too: reading a subtitle or transcribing a
            # soundtrack, and the model's questions, need nothing the encoder
            # does, and what they make is only wanted at the mux.
            chaptering = self._start_chaptering(plan)

            if show_progress:
                self._encode(settings, relative, directory, plan.video_duration,
                             plan.bounds,
                             plan.size_text, scenecuts.describe(plan.cut_kinds),
                             plan.position, plan.starts, plan.lasts,
                             frozenset(at for at, part in enumerate(
                                 plan.resumed.parts) if part.file)
                             if plan.resumed is not None else frozenset())
            else:
                log("%sEncoding whole %s (%s)..." % (plan.position, relative,
                                                     plan.size_text))
                encode.encode_video_whole(relative, directory, settings)
            if pausecontrol.save_requested() and not safety.abort_requested() \
                    and not resume.encoded_whole(plan):
                plan.saved = True
                pausecontrol.end_job(audio.pid)
                resume.save(plan)
            if show_progress:
                self.encoding = None
            frames, micros, _written = rules.sum_encode_progress(directory)
        finally:
            # The intermediate has been read for the last time - everything
            # left reads the ORIGINAL. Handed back per file because it is a
            # whole film's video stream, and the file prepared ahead may be
            # waiting to convert its own.
            self._release_dv(plan)

        # Video is done: stop the row and leave it behind on its own console
        # line. The rest runs without one: its lines scroll above the next
        # file's row.
        if show_progress:
            console.hide_active()

        def tail() -> int:
            audio_status = workerpool.join(audio)
            if plan.saved:
                _close_grain_pool(plan)
                return safety.INTERRUPTED_EXIT_STATUS
            chaptered = chaptering() if chaptering is not None else None
            if safety.abort_requested():
                _close_grain_pool(plan)
                return safety.INTERRUPTED_EXIT_STATUS
            if self.finish(relative, directory, plan.duration,
                           audio_status, replacing=plan.replacing,
                           plan=plan, chaptered=chaptered) != 0:
                return 1
            resume.forget(plan)
            # Only a file that came out complete counts towards the stats: a
            # skipped or failed one did work that produced nothing, and
            # averaging it in would report a throughput the finished library
            # does not reflect.
            if chaptered is not None and chaptered.rows:
                plan.settings.redo.done(redo.CHAPTERS, plan.output)
            with self.tally:
                self.converted += 1
                self.frames += frames
                self.video_seconds += micros / 1000000
            return 0

        return tail

    def _rechapter(self, plan: Plan) -> None:
        """-R chapters for a video that is converted already."""
        log("Up to date, only its chapters are made again: " + plan.relative)
        scratch, status = ramscratch.ram_scratch_dir("convertVideo.chapters")
        if status != 0 or not scratch:
            runlog.error("%s: no scratch to make its chapters in" % plan.relative)
            return
        ramscratch.add_exit_cleanup([scratch])
        try:
            with self.chaptering:
                if not safety.abort_requested() and chapterwork.rechapter(
                        plan.output, os.path.relpath(
                            plan.output, plan.settings.output_dir),
                        scratch, self.llm, plan.settings.script_dir, log,
                        plan.settings.redo):
                    log("Chapters made again: " + plan.relative)
        except Exception as failed:  # noqa: BLE001 - only the chapters
            runlog.error("%s: keeps its chapters, making new ones failed: %s"
                         % (plan.relative, failed))
        finally:
            ramscratch.release_exit_cleanup([scratch])

    def _start_chaptering(self, plan: Plan):
        """-A's chapters for this file started on a thread of their own, and
        handed back as a callable that waits for them and returns what the mux
        is to add - None without -A, or when there is nothing to add."""
        if not plan.settings.ai_chapters or self.llm is None:
            return None
        done: list = []

        def work() -> None:
            with self.chaptering:
                if safety.abort_requested():
                    return
                try:
                    if chapters.chapter_count(plan.source) > 1 and \
                            not plan.settings.redo.wants(redo.CHAPTERS):
                        done.append(chapterwork.better_titled(
                            plan.source, plan.directory, plan.relative, log))
                        return
                    made = chapterwork.chapter(
                        plan.source, plan.directory, self.llm, plan.relative,
                        plan.settings.script_dir, log,
                        again=plan.settings.redo.wants(redo.CHAPTERS))
                    if made is not None and plan.settings.redo.wants(
                            redo.CHAPTERS) and not plan.settings.redo.keep(
                                plan.relative, chapters.rows_of(plan.source)):
                        made = None
                    done.append(made)
                except Exception as failed:  # noqa: BLE001 - only the chapters
                    # A file whose chapters could not be had is still converted.
                    runlog.error("%s: no chapters, the chaptering failed: %s"
                                 % (plan.relative, failed))

        thread = threading.Thread(target=work, name="convert-video-chapters",
                                  daemon=True)
        thread.start()

        def wait():
            thread.join()
            return done[0] if done else None

        return wait

    def count(self, field: str) -> None:
        """One more file skipped or failed: said from the look-ahead and the
        mux threads as well as the run's own, so under the tally's lock."""
        with self.tally:
            setattr(self, field, getattr(self, field) + 1)

    def _release_dv(self, plan: Plan) -> None:
        if plan.scratch:
            ramscratch.release_exit_cleanup([plan.scratch])
            plan.scratch = ""
            plan.settings.dolby_vision_source = ""
        if plan.holds_dv_slot:
            plan.holds_dv_slot = False
            self.dv_slot.release()

    def _take_dv_slot(self) -> bool:
        """The run's one Dolby Vision slot, waited for while the file encoding
        holds it; False when the run is interrupted first."""
        while not self.dv_slot.acquire(timeout=1):
            if safety.abort_requested():
                return False
        return True

    def _size_text(self, width, height, crop_width, crop_height,
                   enc_width, enc_height, upscaled: bool = False) -> str:
        """The sizes this file passes through, in the order the filters change
        them: what it arrived as, what the crop left, and what is encoded.

        Each step is named on its own rather than collapsed into one arrow,
        because the two do quite different things to a picture - a crop throws
        bands away and a scale resamples what is left - and "1920x1080 ->
        1280x536" alone does not say which of them happened, or that both did. A
        step that changes nothing is not stated.
        """
        if not width and not height:
            return "size unknown"
        text = "%sx%s" % (width or "?", height or "?")
        if (crop_width, crop_height) != (width, height):
            text += " -> cropped %sx%s" % (crop_width, crop_height)
        if (enc_width, enc_height) != (crop_width, crop_height):
            text += " -> %s%sx%s" % ("upscaled " if upscaled else "",
                                     enc_width, enc_height)
        return text

    def _settle_dolby_vision(self, plan: Plan) -> None:
        """The per-file Dolby Vision decision, which every chunk then inherits.

        A dual-layer profile 7 source is the one flavour that can be MADE
        encodable, by converting it to single-layer 8.1 first - done here, and not
        asked of the user as a separate ingest pass. Only worth it for an encoder
        that can code an RPU at all: with NVENC the result would be dropped again
        by the encode this is preparing for.

        The conversion waits for the run's Dolby Vision slot, so a file prepared
        while another encodes from its own intermediate is prepared once that
        encode is done with it, not beside it.

        Raises :class:`_NotConverted` for a Dolby Vision only file that could
        only be encoded to wrong colours.
        """
        settings = plan.settings
        settings.dolby_vision_source = ""
        profile, enhancement = videosource.dolby_vision_profile(plan.source)
        if videosource.dolby_vision_only(plan.source):
            pausecontrol.wait_while_paused()
            choice = hdr.dolby_vision_only_choice(plan.relative, profile,
                                                  settings)
            if safety.abort_requested():
                raise _NotConverted()
            if choice == hdr.LEAVE:
                raise _NotConverted(skipped=True)
            settings.dolby_vision_to_hdr10 = choice == hdr.TO_HDR10
            if choice == hdr.CARRY:
                settings.dolby_vision_mode = "1"
            else:
                settings.dolby_vision_mode = (
                    "0" if settings.dv_encoder_support else "")
            plan.source_dv_profile = profile
            return
        if (enhancement == "1" and settings.dv_encoder_support
                and self._take_dv_slot()):
            pausecontrol.wait_while_paused()
            prepared, scratch = hdr.normalise_dolby_vision(
                plan.relative, settings, settings.output_dir)
            if prepared:
                settings.dolby_vision_source = prepared
                plan.scratch = scratch
                plan.holds_dv_slot = True
                # Re-classified rather than assumed, so the mode is decided from
                # the file that will actually be encoded.
                profile, enhancement = videosource.dolby_vision_profile(
                    prepared)
            else:
                self.dv_slot.release()
        settings.dolby_vision_mode = hdr.dolby_vision_mode_for(
            plan.relative, profile, enhancement, settings)
        plan.source_dv_profile = profile

        # The conversion was preparation for an encode that carries the RPU.
        # Where that turns out to be impossible anyway, the intermediate buys
        # nothing: its base layer is the same HDR10 the source already has.
        if plan.scratch and settings.dolby_vision_mode != "1":
            self._release_dv(plan)

    def _note_static_hdr(self, plan: Plan) -> None:
        """The source's static HDR metadata, named under -v.

        A file that is not Dolby Vision and keeps no HDR10+ still carries its
        HDR the ordinary way: the colour tags and the mastering-display
        metadata, copied into the encode by the argument builder - and nothing
        else in the run says that copy happened or what it was made of. The
        figures are the source's own, read the way the argument builder reads
        them; a file without the metadata is the ordinary case and says
        nothing. A file carrying its RPU through already says it.
        """
        if runlog.verbosity() < runlog.VERBOSE:
            return
        settings = plan.settings
        if settings.dolby_vision_mode == "1":
            return
        if safety.abort_requested():
            return
        metadata = videosource.hdr_master_display(plan.source)
        if not metadata:
            return
        if safety.abort_requested():
            return
        _space, _range, transfer = videosource.video_color_space(plan.source)
        light = metadata.rpartition(" ")[2]
        runlog.detail("%s: the source's static HDR metadata is kept in the "
                      "encode - transfer %s, max CLL %s"
                      % (plan.relative, transfer, light))

    def _settle_crop(self, relative: str, source: str, settings) -> str:
        """The per-file crop -c asks for, which every chunk then inherits, or ""
        for a file that keeps its whole frame.

        Measured from the ORIGINAL rather than from a Dolby Vision intermediate:
        the two carry the same picture, and the original is the file that is
        certainly there. The one file that is never cropped is the one keeping its
        RPU, because that RPU describes where the picture sits in the frame it was
        graded in - cut the bands off and the metadata is measuring a frame that no
        longer exists, which is a worse outcome than a few coded rows of black.
        """
        if not settings.crop_wanted:
            return ""
        if settings.dolby_vision_mode == "1":
            log("Crop: not measured - this file carries its Dolby Vision RPU "
                "through the encode, and the RPU describes the uncropped frame: "
                "%s" % relative)
            return ""
        pausecontrol.wait_while_paused()
        return videocrop.crop_for(
            source, relative, videosource._media_duration,
            videosource._dimensions_line, runlog.jobs_per_core,
            rules.decode_rungs(settings))

    def _settle_upscale(self, plan: Plan, width, height, sar, crop_width,
                        crop_height) -> bool:
        """The -u decision for one file, which every chunk then inherits: False
        for a file that is not converted at all, True otherwise - with
        ``upscale_size`` set when it is enlarged, and left empty when it keeps
        its own size.

        Kept at its own size: a picture that fills the tier already, and an HDR
        one, because no upscaling network is trained on HDR and a PQ picture
        fed to one comes back with its tones wrong. Skipped: a source whose
        fields are woven and stay so, since the network would enlarge the combing into the
        picture, and one the upscaler cannot be set up for. Skipped rather than
        encoded as-is, because a finished output is never converted again, and
        these are files a later run - one that can deinterlace, or once the
        problem is fixed - should still get to.
        """
        settings = plan.settings
        relative = plan.relative
        target = resolutions.enlarged(crop_width, crop_height,
                                      settings.upscale_resolution, sar)
        if target is None:
            return True
        color_space, color_range, _transfer = videosource.video_color_space(
            plan.source)
        transfer = videosource.encoded_transfer(plan.source)
        if transfer in ("smpte2084", "arib-std-b67"):
            log("Upscale: not for an HDR source - no upscaling network is "
                "trained on HDR - so it keeps its own size: %s" % relative)
            return True
        blocked = "" if settings.deinterlace \
            else videosource.upscale_blocked_by_fields(plan.fields)
        if blocked:
            log("Upscale: skipping %s - %s, and has to be made whole frames of "
                "before it is enlarged. -D does that for an interlaced one, "
                "nothing here for a telecined one." % (relative, blocked))
            return False
        fps = videosource.video_frame_rate(plan.source)
        if not fps:
            log("Upscale: skipping %s - its frame rate could not be read, and "
                "the upscaler reads it frame by frame." % relative)
            return False

        pausecontrol.wait_while_paused()
        stack = settings.upscale_stack
        engine, problem = upscale.engine_for(stack, int(crop_width),
                                             int(crop_height))
        if not engine:
            log("Upscale: skipping %s - no TensorRT engine could be built for "
                "its %sx%s picture: %s" % (relative, crop_width, crop_height,
                                           problem))
            return False
        # Indexed here, once, so the chunks opening it in parallel read the
        # index instead of each decoding the whole film to make its own.
        index = os.path.join(plan.directory, "bestsource")
        if not upscale.index_source(stack, plan.source, index, fps):
            log("Upscale: skipping %s - the upscaler's source filter could not "
                "read it." % relative)
            return False

        settings.upscale_size = "%dx%d" % target
        settings.upscale_engine = engine
        settings.upscale_index = index
        settings.upscale_fps = fps
        settings.upscale_crop = upscale.crop_edges(settings.crop, width, height)
        settings.upscale_matrix = upscale.source_matrix(color_space, height)
        settings.upscale_range = "full" if color_range == "pc" else "limited"
        return True

    @staticmethod
    def _all_encoded(directory: str, total: int) -> bool:
        return all(os.path.isfile(encode._finished_mark(
            os.path.join(directory, "%04d.mkv" % at))) for at in range(total))

    @staticmethod
    def _show_progress(relative: str, directory: str, duration: float,
                       position: str) -> None:
        """The status row of one file's video pass, pinned from now on."""
        started = int(time.time())
        paused_at_start = pausecontrol.paused_seconds(started)
        console.current().show(
            lambda: rules.video_status_text(
                directory, duration, relative, started, paused_at_start,
                cols=statusline.state.cols, paused=pausecontrol.pause_requested(),
                paused_now=pausecontrol.paused_seconds(int(time.time())),
                now=int(time.time()), position=position), travels=False)

    def _encode(self, settings, relative: str, directory: str,
                duration: float, bounds: list, size_text: str,
                cuts: str = "", position: str = "", starts=(),
                lasts=(), encoded=frozenset()) -> int:
        """The video pass, whole or cut at <bounds>, with the status row pinned
        under it. <position> is the file's place in the run (Plan.position),
        <starts> and <lasts> the times of each chunk's first and last frame as
        far as they are known, and <encoded> the numbers of the chunks that are there
        already.

        A failing pass is deliberately not fatal: the completeness check is the
        single arbiter of whether there is a usable video, so a broken encode skips
        that ONE file instead of aborting the whole run.
        """
        self._show_progress(relative, directory, duration, position)
        if not bounds:
            log("%sEncoding whole %s (%s)..." % (position, relative,
                                                 size_text))
            encode.encode_video_whole(relative, directory, settings)
            return 0

        total = len(bounds) - 1
        log("%sChunking %s (%s) into %d parts%s..."
            % (position, relative, size_text, total,
               " (cut %s)" % cuts if cuts else ""))
        starts = list(starts) or [None] * total
        lasts = list(lasts) or [None] * total
        settings.first_frame = starts[0]
        settings.chunk_starts = starts
        cut_at = bounds
        if settings.upscale_size and starts[0]:
            # The upscaler numbers frames from the video's first one, not from
            # where the container starts.
            cut_at = ["%.3f" % max(0.0, formatting.awk_number(bound)
                                   - starts[0]) for bound in bounds]
        chunks = []
        for index in range(total):
            start, end = cut_at[index], cut_at[index + 1]
            span = "%.3f" % (formatting.awk_number(end)
                             - formatting.awk_number(start))
            chunks.append(rules.Chunk(relative, index, start, span,
                                      index == total - 1, total))

        # Overlap grain measurement with encoding: as soon as any chunk finishes,
        # measure its grain and scene cuts on a background thread without holding
        # back the next chunk's encode. finish() later combines every chunk's
        # statistics into one whole-film grain model.
        plan = (self.encoding
                if self.encoding is not None and self.encoding.relative == relative
                else None)
        on_chunk_done = None
        if (plan is not None and settings.grain_probe_wanted
                and not settings.upscale_size):
            grain_filters = encode.grain_filters_for(relative, settings)
            chunk_offsets = [
                starts[i] if starts[i] is not None
                else formatting.awk_number(bounds[i])
                for i in range(total)
            ]
            grain_pool = concurrent.futures.ThreadPoolExecutor(
                max_workers=2, thread_name_prefix="grain-chunk")
            plan.grain_pool = grain_pool
            plan.grain_futures = {}

            def submit_grain(idx: int) -> None:
                if idx in plan.grain_futures or safety.abort_requested():
                    return
                plan.grain_futures[idx] = grain_pool.submit(
                    encode.measure_chunk_grain, relative, directory, idx,
                    chunk_offsets[idx], settings, filters=grain_filters)

            for idx in sorted(encoded):
                submit_grain(idx)

            def on_chunk_done(chunk) -> None:
                mark = encode._finished_mark(
                    os.path.join(directory, "%04d.mkv" % chunk.number))
                if os.path.isfile(mark):
                    submit_grain(chunk.number)

        # -P is the worker pool width: on hardware it is capped at the card's
        # NVENC engines while extra chunks wait in the queue; on software the
        # chunk count is already sized to fill the CPU cores.
        left = [chunk for chunk in chunks if chunk.number not in encoded]
        if left:
            width = (min(len(left), max(1, settings.nvenc_engines))
                     if settings.hardware_encode else len(left))
            if on_chunk_done is None:
                _run_chunk_pool(settings, left, width)
            else:
                _run_chunk_pool(settings, left, width, on_done=on_chunk_done)
        # An interrupt must not fall through into the re-concatenation of a
        # half-encoded chunk set.
        if safety.abort_requested() or (pausecontrol.save_requested()
                                        and not self._all_encoded(directory, total)):
            _close_grain_pool(plan)
            return safety.INTERRUPTED_EXIT_STATUS
        encode.reconcat_video_only(relative, bounds, starts, lasts, duration,
                                   settings)
        return 0

    def finish(self, relative: str, directory: str, duration: float,
               audio_status: int, replacing: bool = False,
               plan: "Plan | None" = None, chaptered=None) -> int:
        """Everything after both encodes: keep or discard the video, mux the final
        file, and confirm what came out.

        From here on the finished video is never discarded because something cheap
        failed - unless the VIDEO itself is incomplete, any later failure still
        writes the encode out on its own rather than letting hours of encoding die
        with the RAM scratch. Where the encode is written is settled here too, and
        only now: the output folder and the output name are both things the encode
        can have outlived.
        """
        from medialib.lib import dolbyvision, hdr10plus
        settings = plan.settings if plan else self.settings
        hdr10plus_metadata = plan.hdr10plus_metadata if plan else ""
        source_dv_profile = plan.source_dv_profile if plan else ""

        video_duration = plan.video_duration if plan else duration
        if not rules.video_intermediate_complete(directory, video_duration):
            _close_grain_pool(plan)
            runlog.error("Video encoding failed (no complete encoded video to "
                         "keep), skipping: " + relative,
                         kind="tool-bad-output", files=[relative, directory])
            shutil.rmtree(directory, ignore_errors=True)
            return 1

        if audio_status != 0:
            _close_grain_pool(plan)
            encode.write_video_only(relative, directory,
                                    "audio encoding failed", settings)
            shutil.rmtree(directory, ignore_errors=True)
            return 1

        if settings.grain_probe_wanted and not settings.upscale_size:
            premeasured = _collect_premeasured(plan)
            encode.match_grain(relative, directory, settings,
                               premeasured=premeasured)
        else:
            _close_grain_pool(plan)

        # Written into the video before the mux rather than into the finished
        # file, so a failure here costs nothing but the HDR10+ itself.
        kept_hdr10plus = bool(hdr10plus_metadata) and hdr.restore_hdr10plus(
            relative, directory, hdr10plus_metadata, settings)

        output = place = encode.output_path_for(relative, settings, replacing)
        again = plan is not None and place == plan.output \
            and self._made_again(plan)
        if again:
            # Beside the one it replaces, which stays until this one is whole.
            output = os.path.join(os.path.dirname(place), ".redo-%d%s" % (
                os.getpid(), os.path.splitext(place)[1]))
            safety.remove_at_exit(output)
        muxed = encode.mux_final(relative, directory, settings, output,
                                 chaptered)
        # What -A added is the one part of the mux that was not already in a
        # file the tools read, so it is what is let go of first.
        if muxed != 0 and chaptered is not None:
            log("WARNING: the mux with the generated chapters failed, muxing "
                "without them: " + relative)
            safety.remove_quietly(output)
            muxed = encode.mux_final(relative, directory, settings, output)
        if muxed != 0:
            # A half-written output would only confuse the next run's resume
            # check.
            safety.remove_quietly(output)
            encode.write_video_only(relative, directory,
                                    "the final mux failed (audio, subtitles, "
                                    "attachments, chapters or metadata)",
                                    settings)
            shutil.rmtree(directory, ignore_errors=True)
            return 1

        # The video intermediate was measured against the source above, but that
        # was the picture alone: the mux is another stream copy, of a different
        # set of streams, and it reports success on what it managed to write. So
        # the FILE is measured too, and the encode is kept beside it the way a
        # failed mux keeps it - hours of encoding must not die with a container.
        if not durationcheck.verify(
                relative, os.path.join(settings.input_dir, relative), output,
                duration):
            encode.write_video_only(relative, directory,
                                    "the muxed output was not as long as "
                                    "the source", settings)
            shutil.rmtree(directory, ignore_errors=True)
            return 1

        self._warn_of_gaps(relative, output)

        # This run produced the complete file, so a failsafe left by an earlier
        # run for the same source is now just a duplicate of its video stream.
        safety.remove_quietly(rules.video_only_path_for(relative, settings.output_dir,
                                                 settings.input_dir))

        # The encoder embedded the RPU and ffmpeg derives the container's record
        # from that, but both the chunk re-join and the mux are stream copies, so
        # the cheap check that the output still SIGNALS it is worth making.
        if settings.dolby_vision_mode == "1":
            out_profile, _el = videosource.dolby_vision_profile(output)
            if out_profile:
                log("Dolby Vision preserved: profile %s -> profile %s: %s"
                    % (source_dv_profile, out_profile, relative))
            else:
                log("WARNING: Dolby Vision was encoded but the output does not "
                    "signal it: " + relative)

        # The same check for HDR10+, whose messages the mux copies along with
        # the frames they sit in front of.
        if kept_hdr10plus:
            if hdr10plus.stream_has_hdr10plus(output):
                log("HDR10+ preserved%s: %s"
                    % (" alongside Dolby Vision"
                       if settings.dolby_vision_mode == "1" else "", relative))
            else:
                log("WARNING: HDR10+ was written into the encode but the "
                    "output does not signal it: " + relative)

        # Whatever produced the record, the LEVEL in it has to describe the video
        # that is actually here: a level that overstates the file is refused by a
        # player outright, which looks like a broken file rather than metadata.
        dolbyvision.normalise_config_level(output, relative,
                                           script_dir=settings.script_dir,
                                           log=log)
        shutil.rmtree(directory, ignore_errors=True)
        if again:
            if not settings.redo.keep(
                    os.path.relpath(place, settings.output_dir),
                    chapters.rows_of(place)):
                safety.remove_quietly(output)
                return 1
            try:
                os.replace(output, place)
            except OSError as failed:
                runlog.error("%s could not be written: %s" % (relative, failed),
                             files=[place])
                return 1
            settings.redo.done(redo.OUTPUT, place)
        return 0

    def _warn_of_gaps(self, relative: str, output: str) -> None:
        """Say what the finished file lacks and its source has. The file stays:
        what is wrong with it may be a second, and the encode was hours."""
        if not durationcheck.checking():
            return
        for gap in packetgaps.added(
                output, os.path.join(self.settings.input_dir, relative)):
            said = "the output has a gap that its source does not: %s: %s" % (
                gap, relative)
            runlog.warn(said)
            errorlog.record("output-check", said, files=[output])

    def footer(self) -> None:
        """The same figures the live row showed, aggregated over every file.

        Only the files that came out COMPLETE feed the duration, frame and
        throughput figures: a resume-skipped file did no work and a failed one did
        work that produced nothing. Time spent PAUSED is taken out of the
        wall-clock every figure divides by, because during it there was nothing
        encoding to describe.
        """
        total = time.time() - self.start
        paused = pausecontrol.paused_seconds(int(time.time()))
        encoding = max(0.0, total - paused)

        # The figures are progress, which -q leaves out; the recap of files that
        # came out short is a failure, which it does not.
        out = sys.stderr
        say = runlog.say
        say("\nStats\n=====\n", out)
        say("Total time:        %.2f s (%s)\n"
            % (total, formatting.fmt_hms("%.2f" % total)), out)
        if paused > 0:
            say("Of that, paused:   %d s (%s) - left out of the figures "
                "below\n" % (paused, formatting.fmt_hms(str(paused))), out)
        say("Files converted:   %d\n" % self.converted, out)
        say("Files skipped:     %d\n" % self.skipped, out)
        say("Files failed:      %d\n" % self.failed, out)
        # A run that converted nothing has no encode to measure, and a row of
        # zeros would only read like one that went badly.
        if self.converted > 0:
            say("Total duration:    %.0f s (%s)\n"
                % (self.video_seconds,
                   formatting.fmt_hms("%.3f" % self.video_seconds)), out)
            say("Frames encoded:    %d\n" % self.frames, out)
            say("Time per file:     %.2f s\n" % (encoding / self.converted),
                out)
        if self.converted > 0 and encoding > 0:
            say("Average fps:       %.1f\n" % (self.frames / encoding), out)
            say("Real-time speedup: %sx\n" % formatting.fmt_ratio(
                "%.6f" % (self.video_seconds / encoding)), out)
        if self.profile_tally.requests:
            say("Profile model:     %s\n"
                % modelmeter.rate_line(aivideoprofile.PURPOSE,
                                       self.profile_spans.seconds,
                                       self.profile_tally), out)
        out.flush()
        durationcheck.report(out)


def _audio_worker(relative: str, directory: str, settings) -> None:
    """The audio pass, in a process of its own so it overlaps the video.

    Its own interrupt handling: an asynchronous child inherits SIGINT
    ignored, so without a handler it would survive Ctrl+C outright.
    """
    safety.trap_worker_abort()
    raise SystemExit(encode.encode_audio_all(relative, directory, settings))


def _close_grain_pool(plan: "Plan | None") -> None:
    """Shut down a plan's overlapped grain-measurement pool so no background
    thread still reads chunk files before the scratch directory is removed."""
    if plan is None or plan.grain_pool is None:
        return
    pool = plan.grain_pool
    plan.grain_pool = None
    plan.grain_futures.clear()
    pool.shutdown(wait=True, cancel_futures=True)


def _collect_premeasured(plan: "Plan | None") -> tuple:
    """Wait for any still-running per-chunk grain measurement futures on
    ``plan`` and return them in chunk order, or ``()`` if any chunk failed so
    :func:`grainmatch.match` falls back to measuring the whole file."""
    if plan is None or not plan.grain_futures:
        _close_grain_pool(plan)
        return ()
    futures = dict(plan.grain_futures)
    total = max(0, len(plan.bounds) - 1)
    try:
        if total and len(futures) < total:
            return ()
        results = []
        for idx in sorted(futures):
            got = futures[idx].result()
            if got is None:
                return ()
            results.append(got)
        return tuple(results)
    except Exception:  # noqa: BLE001 - fall back to whole-file measurement
        return ()
    finally:
        _close_grain_pool(plan)


def _run_chunk_pool(settings, chunks: list, width: int, *, on_done=None) -> None:
    workerpool.run(chunks, width, encode.encode_video_chunk,
                   lambda chunk: (settings, chunk), on_done=on_done)


# --- the run ------------------------------------------------------------------

def main(argv: list, program: str = "convert-video",
         script_dir: str = "") -> int:
    declaration = rules.spec(program)
    # -t is the one option with a side effect beyond its assignment: the flag
    # itself switches the test on, and the percentage it may carry is a second
    # value. The option parser cannot express an optional argument, so the
    # flag is declared bare and the word after it is claimed only when it is
    # a number - which is what this hook is handed.
    saving = [rules.DEFAULT_BITRATE_SAVING]

    def on_option(letter: str, value: str) -> None:
        if letter == "t" and value:
            saving[0] = value

    result, status = clioptions.read_command_line(declaration, argv, on_opt=on_option)
    if result is None:
        return status

    paths = clioptions.path_arguments(declaration, result.positionals, 2, 2)
    if paths is None:
        return 1

    script_dir = script_dir or commands.script_dir()

    settings = rules.Settings(
        script_dir=script_dir,
        input_dir=paths[0],
        output_dir=paths[1],
        cores=int(result.values["CORES"] or runlog.cpu_count()),
        # -A picks the profile per file, unless -p names one.
        video_profile=(result.values["videoProfile"]
                       or (rules.AUTO_PROFILE if "A" in result.given
                           else "av1BluRay")),
        audio_profile=result.values["audioProfile"] or "opus",
        custom_audio_bitrate=result.values["customAudioBitrate"] or "",
        downmix=result.values["audioDownmix"] or enums.DEFAULT_AUDIO_DOWNMIX,
        downmix_given="d" in result.given,
        quality=result.values["videoQuality"] or "",
        quality_given="Q" in result.given,
        max_resolution=result.values["maxVideoResolution"] or "",
        upscale_resolution=result.values["upscaleResolution"] or "",
        crop_wanted="c" in result.given,
        deinterlace_wanted=(result.values["fieldOrder"] or "").lower(),
        fast_decode=result.values["videoFastDecode"] or "",
        test_source_bitrate="t" in result.given,
        keep_tracks="k" in result.given,
        ai_chapters="A" in result.given,
        required_saving=saving[0])
    grain = result.values["videoGrain"] or ""
    engines_override = result.values["nvencEnginesOverride"] or ""

    # A -b bitrate on its own says everything opusCustom does, so let it select
    # that profile rather than rejecting the run over an -a the user never typed.
    # Only the untouched default is promoted - an explicit `-a opus -b 46` still
    # contradicts itself and is caught below.
    if ("a" not in result.given and settings.custom_audio_bitrate
            and settings.audio_profile == "opus"):
        settings.audio_profile = "opusCustom"

    # -k leaves the audio as the source has it, which is what the passthrough
    # profile already means to the audio encode: nothing is written for it.
    # An -a or -b says how the audio is to be re-encoded, which -k forbids.
    if settings.keep_tracks:
        if "a" in result.given or "b" in result.given:
            clioptions.refuse_usage(
                declaration,
                "-k keeps the source's audio exactly as it is, and -a and -b "
                "say how to re-encode\nit: give one or the other.")
            return 1
        settings.audio_profile = "passthrough"

    try:
        video_args, auto_profile = rules.resolve_video_profile(
            settings.video_profile)
        rules.profile_args(rules.audio_profiles(), settings.audio_profile)
    except rules.UnknownProfile as unknown:
        sys.stderr.write(unknown.text())
        return 1
    except rules.UserProfileError as malformed:
        # The run's own configuration is what is being refused, so the
        # refusal names the file and the line, the way the settings file's
        # does.
        sys.stderr.write(malformed.text() + "\n")
        return 1

    settings.auto_video_profile = auto_profile
    settings.grain_option = grain
    settings.svt_fork = (result.values["svtFork"] or "").lower()

    # -p auto asks a model, and a model is asked only under -A.
    if auto_profile and "A" not in result.given:
        clioptions.refuse_usage(declaration, "-p auto (a vision model picks "
                                "the profile) needs -A.")
        return 1

    # The instructions are for the model -A asks; without it there is none.
    if clioptions.refuse_instructions(declaration, result,
                                      settings.ai_chapters, "needs -A"):
        return 1
    parts = redo.typed(declaration, result, rules.REDO_PARTS)
    if parts is None or redo.refuse(declaration, parts, redo.CHAPTERS,
                                    settings.ai_chapters, "needs -A"):
        return 1
    settings.redo = redo.Redo(program, script_dir, parts, paths)

    refusal = startup._validate(settings, video_args, grain, engines_override)
    if refusal:
        clioptions.refuse_usage(declaration, refusal)
        return 1

    if not os.path.isdir(settings.input_dir):
        clioptions.refuse_missing_dir(declaration, result.positionals[0])
        return 1
    # Before the output folder is created: a re-encode written inside the input is
    # a video this script would find and re-encode again on the next run.
    if safety.require_separate_output(settings.input_dir, settings.output_dir):
        return 1

    try:
        return _settle_and_run(settings, program, video_args, grain,
                               engines_override)
    finally:
        # The ffmpeg pin and the run directory exist from here on, and every
        # refusal below them must hand them back, not only the walk's own end.
        ramscratch.run_exit_cleanup()


def _takes_profile(video_args: str):
    """The ladder's probe, with the walk spoken under -v: a build the
    one-frame encode refuses is named with the complaint that refused it.
    The run's summary says which build was settled on and what THAT build
    lacks; this says what the ones it was passed over lacked. The probe
    itself still answers only true or false."""
    def takes_profile(binary: str) -> bool:
        ok, why = probes.ffmpeg_takes_profile(binary, video_args)
        if not ok:
            runlog.detail("ffmpeg: %s passed over - %s" % (binary, why))
        return ok
    return takes_profile


def _plan_batch(settings, sources: list[str]) -> None:
    """Decide upfront whether ``sources`` is a regular batch of short clips
    better encoded whole in parallel than chunked one file at a time."""
    settings.whole_file_parallel = 0
    if not sources or settings.upscale_resolution:
        return
    sized: list[tuple[int, str]] = []
    for relative in sources:
        path = os.path.join(settings.input_dir, relative)
        try:
            size = os.path.getsize(path)
        except OSError:
            continue
        if size > 0:
            sized.append((size, path))
    if not sized:
        return
    weights = [size for size, _path in sized]
    largest_path = max(sized, key=lambda item: item[0])[1]
    if settings.hardware_encode:
        workers = settings.nvenc_engines
        max_duration = batchplan.NVENC_WHOLE_BATCH_MAX_SECONDS
    else:
        if len(sized) < 4 or settings.cores < 4:
            return
        width, height, _order, _sar = videosource.video_dimensions(largest_path)
        workers = rules.chunk_count_for(width, height, settings.cores)
        max_duration = batchplan.SVT_WHOLE_BATCH_MAX_SECONDS
    if workers <= 1 or not batchplan.is_regular_batch(weights, workers):
        return
    longest = videosource._media_duration(largest_path)
    if batchplan.should_parallelize_whole_files(
            weights, workers, longest, max_duration=max_duration):
        settings.whole_file_parallel = workers


def _settle_and_run(settings, program: str, video_args: str, grain: str,
                    engines_override: str) -> int:
    # This script asks ffmpeg for things a distribution's package is often too old
    # to do, so the shared ladder is given a probe that answers "can this build do
    # what THIS run's profile asks". An SVT-AV1 profile also ranks the builds that
    # can, for HDR sources where the run has any and for SDR ones otherwise. Any
    # other encoder has nothing to rank.
    rank = None
    if rules.encoder_of(video_args) == "libsvtav1":
        rank = probes.SvtBuildRank(probes.hdr_source_to_convert(settings),
                                   settings.svt_fork)
    ffmpegselect.select_ffmpeg(
        _takes_profile(video_args),
        prefer=rank)
    # -F is an instruction: a run told to use a kind of build that no build
    # here can run the profile on stops rather than encode on another one.
    if settings.svt_fork and not ffmpegselect.selected_preferred():
        sys.stderr.write(
            "%s: -F %s: no ffmpeg on this machine with %s can run -p %s "
            "(see docs/requirements.md for where builds are looked for).\n"
            % (program, settings.svt_fork,
               probes._KIND_LABEL[settings.svt_fork],
               settings.video_profile))
        return 1
    # -A transcribes a source with no dialogue subtitle through
    # transcribe-audio, so its tools are asked for with the rest.
    if tooldeps.require_tools(program, tooldeps.command_tools(
            "convert-video",
            *(["transcribe-audio"] if settings.ai_chapters else []))
            + (["mkvmerge"] if settings.keep_tracks else [])
            + (["mkvpropedit"] if settings.redo.wants(redo.CHAPTERS) else [])):
        return 1
    # Asked now, so a run whose model is not set up is refused before hours of
    # encoding rather than found out at the first file's mux.
    llm = None
    if settings.ai_chapters:
        llm = chapterwork.model(program, "-A", log)
        if llm is None:
            return 1
    profile_llm = None
    if settings.auto_video_profile:
        profile_llm = aivideoprofile.model(program, log)
        if profile_llm is None:
            return 1
    # Refused rather than degraded, and before the output folder exists: a run
    # that encoded the small files at their own size instead would leave outputs
    # that every later run skips as finished, upscaler or not.
    if settings.upscale_resolution:
        stack, problem = upscale.settle(startup._gpu_name())
        if stack is None:
            sys.stderr.write("%s: -u %s needs a working upscaler, and %s.\n"
                             % (program, settings.upscale_resolution, problem))
            return 1
        if settings.deinterlace_wanted and not stack.bwdif:
            sys.stderr.write("%s: -u with -D needs VapourSynth's bwdif, which "
                             "deinterlaces for the upscaler (pip install "
                             "vapoursynth-bwdif).\n" % program)
            return 1
        settings.upscale_stack = stack

    # The name patterns are deliberately the exact ones the conversion loop uses,
    # so the probe and the loop can never disagree about what counts. Asked
    # before the output folder is made, so a run with nothing to convert
    # leaves nothing behind.
    sources = probes._sources(settings.input_dir)
    if not sources:
        return safety.fail_no_relevant_input(
            settings.input_dir, "videos (%s)"
            % enums.extension_list(list(enums.VIDEO_EXTENSIONS)))
    os.makedirs(settings.output_dir, exist_ok=True)
    ramscratch.init_ram_base()

    chosen = ffmpegselect.selected_ffmpeg()
    facts = None
    if rank is not None and chosen:
        facts = rank.facts(chosen)
        settings.svt_build_note = rank.note(chosen)
        settings.svt_builds_passed = rank.passed_over(chosen)
        # Every build that can run the profile, for the per-file choice: the
        # ladder only asks the preference of the builds its probe accepted.
        settings.svt_builds = dict(rank.seen)
    startup.apply_svt_build(settings, facts)
    startup._detect_hardware(settings, engines_override)
    _plan_batch(settings, sources)
    startup._summarise(settings, video_args, grain)

    return _run_all(settings, llm, profile_llm=profile_llm)


def _run_all(settings, llm=None, profile_llm=None) -> int:
    """The walk: one file at a time, because the chunk count already saturates the
    encoder and encoding files in parallel would oversubscribe it. What runs
    beside a file's encode is everything around it that does not need the
    encoder, so the encoder is not left idle between two files:

    - the NEXT files' preparation - the probes, the -t worthwhileness test, the
      grain and crop measurements, the Dolby Vision conversion, the HDR10+
      extraction and the chunk boundaries - prepared on a thread up to
      LOOKAHEAD files ahead, passing over the files it skips as it goes;
    - the PREVIOUS file's tail - waiting for its audio, the mux and the checks of
      the muxed file - on a thread of its own while this file's video encodes.
    """
    statusline.init_status_line()

    # The pause state lives in the RAM scratch because the encoders a keypress has
    # to reach are in other processes. Armed only when nothing armed it already: a
    # wrapper that has pauses of its own owns that state, so one keypress holds
    # every layer of a run.
    if not os.environ.get("PAUSE_DIR"):
        directory, status = ramscratch.ram_scratch_dir("convertVideo.pause")
        if status == 0:
            pausecontrol.init(directory)
            ramscratch.add_exit_cleanup([directory])
    run = Run(settings)
    pausecontrol.offer_saving(lambda: resume.refusal(run.encoding))
    pausecontrol.start_pause_keys()
    if pausecontrol.pause_keys_active():
        log('Pause: press "p" to pause the video encoding (the %s freed, the '
            "encoders keep their memory and the audio keeps going) and \"r\" to "
            "carry on. Only for as long as the run lasts. Press \"i\" to save what "
            "is encoded and end the run: the same command carries on with it later."
            % ("NVENC engines are" if settings.hardware_encode
               else "CPU is"))

    chunk_root, status = ramscratch.ram_scratch_dir("convertVideo.chunks")
    if status != 0:
        return 1
    ramscratch.add_exit_cleanup([chunk_root])
    settings.chunk_root = chunk_root
    if settings.upscale_stack is not None:
        settings.upscale_script = upscale.write_script(chunk_root)

    run.llm = llm
    run.profile_llm = profile_llm
    safety.set_run_footer(run.footer)
    durationcheck.init_log()
    safety.init_abort_flag()
    safety.trap_run_abort()

    # The input tree's sub-folder layout, mirrored under the output.
    for parent, dirs, _names in os.walk(settings.input_dir):
        dirs.sort()
        for name in dirs:
            os.makedirs(os.path.join(
                settings.output_dir,
                os.path.relpath(os.path.join(parent, name),
                                settings.input_dir)), exist_ok=True)

    if settings.redo.parts:
        outputs = [rules.output_path_of(relative, settings.input_dir,
                                        settings.output_dir)
                   for relative in probes._sources(settings.input_dir)]
        settings.redo.announce(redo.CHAPTERS, outputs)
        settings.redo.announce(redo.OUTPUT, [
            output for output in outputs if os.path.isfile(output)])

    output = workerpool.HeldOutput(sys.stderr)
    sys.stderr = output

    def prepared():
        # The queue's producer, on the queue's own thread: the files
        # still to convert, each prepared - or passed over - in turn.
        output.ahead = threading.get_ident()
        sources = probes._sources(settings.input_dir)
        for number, relative in enumerate(sources, 1):
            if safety.abort_requested() or pausecontrol.save_requested():
                return
            plan = run.prepare(relative)
            if plan is not None:
                plan.position = "[%d/%d] " % (number, len(sources))
                yield plan, plan.duration

    # The previous file's mux, running beside this one's encode: at most one at
    # a time, so the RAM scratch never holds more than two files' encodes.
    muxing: threading.Thread | None = None
    crashed: list = []

    def wait_for_mux() -> None:
        # What the tail raised is raised here, in the run's own thread, the
        # way it was when the tail ran in it.
        nonlocal muxing
        if muxing is not None:
            muxing.join()
            muxing = None
        if crashed:
            raise crashed.pop()

    def mux(tail) -> None:
        # One file that cannot be finished must not cost the rest of the run:
        # it has already said what went wrong, and kept its video encode where
        # it could.
        try:
            if tail() not in (0, safety.INTERRUPTED_EXIT_STATUS):
                run.count("failed")
        except BaseException as raised:  # noqa: BLE001 - re-raised above
            crashed.append(raised)

    parallel_files = max(1, settings.whole_file_parallel)
    queue = workerpool.ahead(prepared(),
                             max(LOOKAHEAD, parallel_files * 2)
                             if parallel_files > 1 else LOOKAHEAD,
                             log=log, discard=run._release_dv)
    try:
        if parallel_files > 1:
            queue_lock = threading.Lock()
            mux_lock = threading.Lock()
            mux_futures: list[concurrent.futures.Future] = []
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=max(2, parallel_files),
                thread_name_prefix="convert-video-mux",
            ) as mux_pool:
                def encode_slot() -> None:
                    while True:
                        with queue_lock:
                            if (safety.abort_requested()
                                    or pausecontrol.save_requested()):
                                return
                            output.live(True)
                            plan = next(queue, None)
                            output.live(False)
                        if plan is None:
                            return
                        if (safety.abort_requested()
                                or pausecontrol.save_requested()):
                            run._release_dv(plan)
                            return
                        tail = run.start_convert(plan, show_progress=False)
                        if safety.abort_requested() or plan.saved:
                            tail()
                            return
                        with mux_lock:
                            mux_futures.append(mux_pool.submit(mux, tail))

                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=parallel_files,
                    thread_name_prefix="convert-video-file",
                ) as encode_pool:
                    workers = [encode_pool.submit(encode_slot)
                               for _ in range(parallel_files)]
                    for worker in workers:
                        worker.result()
                for future in mux_futures:
                    future.result()
            if crashed:
                raise crashed.pop()
        else:
            while True:
                # The look-ahead's held lines come out while the run waits on it,
                # which is also where they would have appeared had the file been
                # prepared after the one before it.
                output.live(True)
                plan = next(queue, None)
                if plan is None:
                    break
                output.live(False)
                if safety.abort_requested() or pausecontrol.save_requested():
                    run._release_dv(plan)
                    break
                tail = run.start_convert(plan)
                wait_for_mux()
                if safety.abort_requested() or plan.saved:
                    tail()
                    break
                muxing = threading.Thread(target=mux, args=(tail,),
                                          name="convert-video-mux")
                muxing.start()
            wait_for_mux()
        saving = pausecontrol.save_requested()
        if saving:
            safety.request_abort()
        # An interrupt stops the walk instead of counting every remaining
        # file as a failure. The report still goes out, covering the files
        # that did convert.
        if safety.abort_requested():
            queue.close()
            sys.stderr.write("\nEnded.\n" if saving
                             else "\nInterrupted - stopping.\n")
            safety.print_run_footer()
            return safety.INTERRUPTED_EXIT_STATUS
    finally:
        # The key means nothing to what the process does after this run.
        pausecontrol.offer_saving(None)
        # The encoders first: the waits below can be long ones, and everything
        # an interrupted encoder still does is thrown away. A second Ctrl+C
        # meanwhile would leave them running with nobody to end them.
        with safety.interrupts_held(drop=True):
            pausecontrol.kill_pausable_jobs()
        # Closed, and so waited for, before the scratch cleanup: nothing the
        # look-ahead registers may land after it. Its probes were interrupted
        # with the rest, and it checks for an interrupt between files; what it
        # had prepared and the run never reached is let go of.
        if muxing is not None:
            muxing.join()
        queue.close()
        output.live(True)
        sys.stderr = output._stream
        console.hide_active()
        pausecontrol.stop_pause_keys()
        ramscratch.run_exit_cleanup()

    settings.redo.finish()
    safety.print_run_footer()
    return workerpool.exit_status(1 if run.failed else 0)


def cli(argv: list | None = None) -> int:
    return launch(main, __spec__.name, argv)


if __name__ == "__main__":
    sys.exit(cli())
