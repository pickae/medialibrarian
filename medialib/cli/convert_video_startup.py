"""What convert-video settles once, before the first file: the options checked
against each other, the grain level, the hardware it will encode and decode
on, and the summary it opens with.

Everything here runs in the parent before any work is handed out, so a run
that cannot go ahead says why and stops before it has touched a file.
"""

import subprocess

from medialib.cli import convert_video as rules
from medialib.cli import convert_video_probes as probes
from medialib.lib import (
    codecs,
    enums,
    ffmpegselect,
    gpu,
    grainscrub,
    hostos,
    resolutions,
    runlog,
    videocrop,
    videograin,
)
from medialib.lib.runlog import log


def _validate(settings, video_args: str, grain: str,
              engines_override: str) -> str:
    """Every refusal that can be decided before a file is touched.

    All of them would otherwise fail per chunk, deep inside a parallel worker.
    """
    encoder = rules.encoder_of(rules.apply_video_quality(video_args))
    if settings.keep_tracks and settings.downmix_given:
        return ("-d is for audio that is re-encoded, and -k does not "
                "re-encode it: give one or the other.")
    if settings.audio_profile == "opusCustom" \
            and not settings.custom_audio_bitrate:
        return ("The opusCustom audio profile requires an audio bitrate: "
                "-b <kbit/s>.")
    if settings.custom_audio_bitrate and settings.audio_profile != "opusCustom":
        return ("The -b audio bitrate only applies to the opusCustom profile "
                "(got -a %s)." % settings.audio_profile)
    if settings.custom_audio_bitrate and not _positive(
            settings.custom_audio_bitrate):
        return ('The -b audio bitrate must be a positive integer in kbit/s '
                '(got "%s").' % settings.custom_audio_bitrate)

    if settings.quality:
        if not rules.video_quality_flag(video_args):
            return ("The -Q quality level only applies to the "
                    "constant-quality profiles; -p %s targets an average "
                    "bitrate instead." % settings.video_profile)
        top = rules.video_quality_max(video_args)
        if not settings.quality.isdigit() or int(settings.quality) > top:
            return ('The -Q quality level must be an integer between 0 and %d '
                    'for -p %s (got "%s").'
                    % (top, settings.video_profile, settings.quality))

    if settings.max_resolution:
        named = resolutions.named(settings.max_resolution)
        if not named or not resolutions.ceiling(named):
            return ('Cannot scale to resolution tier "%s". Valid -m tiers: %s.'
                    % (settings.max_resolution, resolutions.spellings()))
        settings.max_resolution = named

    if settings.upscale_resolution:
        named = resolutions.named(settings.upscale_resolution)
        if not named or not resolutions.ceiling(named):
            return ('Cannot upscale to resolution tier "%s". Valid -u tiers: %s.'
                    % (settings.upscale_resolution, resolutions.spellings()))
        settings.upscale_resolution = named
        cap_box = resolutions.ceiling(settings.max_resolution or "")
        upscale_box = resolutions.ceiling(named)
        if cap_box and upscale_box:
            if upscale_box[0] > cap_box[0] or upscale_box[1] > cap_box[1]:
                return ("The -u upscale tier (%s) is above the -m ceiling (%s): "
                        "a file enlarged to it would only be scaled back down."
                        % (named, settings.max_resolution))

    if settings.deinterlace_wanted not in ("", "auto", "tff", "bff"):
        return ('The -D field order must be auto, tff or bff (got "%s").'
                % settings.deinterlace_wanted)

    saving = str(settings.required_saving)
    if not (saving.isdigit() and len(saving) <= 2):
        return ('The -t saving must be a whole percentage between 0 and 99 '
                '(got "%s").' % saving)

    if engines_override and "nvenc" not in encoder:
        return ("The -e NVENC engine count only applies to the *Nvenc video "
                "profiles (got -p %s)." % settings.video_profile)
    if engines_override and not _positive(engines_override):
        return ('The -e NVENC engine count must be a positive integer '
                '(got "%s").' % engines_override)

    if settings.fast_decode and encoder != "libsvtav1":
        return ("The -f fast-decode level only applies to the AV1 software "
                "profiles (got -p %s, which encodes with %s)."
                % (settings.video_profile, encoder))
    if settings.fast_decode and settings.fast_decode not in ("1", "2"):
        return ('The -f fast-decode level must be 1 or 2 (got "%s").'
                % settings.fast_decode)
    if settings.svt_fork and encoder != "libsvtav1":
        return ("The -F SVT-AV1 build only applies to the AV1 software "
                "profiles (got -p %s, which encodes with %s)."
                % (settings.video_profile, encoder))
    if settings.svt_fork and settings.svt_fork not in probes.SVT_FORKS:
        return ('The -F SVT-AV1 build must be one of %s (got "%s").'
                % (", ".join(probes.SVT_FORKS), settings.svt_fork))
    if grain and encoder not in ("libsvtav1", "av1_nvenc"):
        return ("The -g film grain only applies to the AV1 profiles (got -p %s, "
                "which encodes with %s)." % (settings.video_profile, encoder))
    if encoder == "av1_nvenc" and grain not in ("", "0", "scrub", "film",
                                                "off"):
        return ('-p %s takes -g 0, scrub, film or off, and no level (got '
                '"%s").' % (settings.video_profile, grain))
    if grain and grain not in ("off", "scrub", "film") and not (
            grain.isdigit() and 0 <= int(grain) <= 50):
        return ('The -g film grain level must be off, film, or an integer '
                'between 0 and 50 - where 0 asks for the per-source probe '
                '(got "%s").' % grain)
    settings.encoder = encoder
    return ""


def _positive(value: str) -> bool:
    return value.isdigit() and int(value) > 0


def apply_svt_build(settings, facts) -> None:
    """Make ``settings`` encode with the SVT-AV1 build ``facts`` describes
    (None: not an SVT-AV1 run). Used for the run's own build and again for each
    file's."""
    settings.svt_av1_hdr = bool(facts) and facts.kind == "hdr"
    settings.svt_av1_essential = bool(facts) and facts.kind == "essential"
    settings.grain_level, settings.grain_probe_wanted = _settle_grain(
        settings, settings.grain_option)


def _settle_grain(settings, grain: str) -> tuple:
    """The grain decision for the whole run, as
    ``(grain_level, grain_probe_wanted)``, and the setting of
    ``grain_whole_film``: "film" asks for the measurement too, and has what
    it measures described once for the whole film rather than scene by
    scene - the reading that finds where the scenes begin, the whole encode
    once through, is then not done at all, at some loss of each scene's own
    share of the grain (:mod:`medialib.lib.grainmatch`).

    No -g leaves the profile's own default in force, an explicit level is what
    every file gets, "off" is none, and 0 is what asks for the measurement: of
    each source before its encode (videograin.py), and of what the encode lost
    of it after (grainmatch.py). An explicit -g 0 is NOT skipped on any AV1
    profile, whatever that profile's own default says. NVENC takes no grain out by
    itself, so there only "scrub" has the source measured; on the software
    profiles "scrub" asks for the same measuring as 0 - whether the taking out
    then happens on the GPU or in the encoder is the hardware's answer, not
    the flag's.
    """
    settings.grain_whole_film = grain == "film"
    if settings.encoder == "av1_nvenc":
        return "0", grain != "off"
    software_av1 = settings.encoder == "libsvtav1"
    if grain == "":
        default = videograin.grain_default_for(settings.video_profile)
        if default != "probe":
            return default, False
        return "0", software_av1
    if grain in ("0", "scrub", "film"):
        return "0", software_av1
    if grain == "off":
        return "0", False
    return grain, False


def _detect_hardware(settings, engines_override: str) -> None:
    """Whether hardware is used, decided ONCE by actually exercising ffmpeg rather
    than trusting a capability list: only a functional test reflects what this box
    can really do right now - drivers loaded, device reachable, engine present.

    Three things here: NVENC encoding on a dedicated NVIDIA GPU, only when a
    *Nvenc profile is selected; VAAPI decoding on an Intel iGPU, used whenever
    available for BOTH paths - but for the NVENC encodes of files the NVIDIA GPU can
    decode itself (Run._settle_decoding) - because hardware decode is a pure time win with no
    quality tradeoff; and the film-grain filter on the NVIDIA GPU for the software
    AV1 profiles, wherever the card answers for it (:func:`_settle_software_scrub`),
    which moves the encoder's denoise off its cores.
    """
    settings.decode_accel, said = _decode_accel()
    settings.decode_machine_accel = settings.decode_accel
    log(said)
    if "nvenc" in settings.encoder:
        log("Hardware decode: the encodes themselves on the NVIDIA GPU (NVDEC), for the "
            "files it can decode.")

    if "nvenc" not in settings.encoder:
        settings.hardware_encode = False
        settings.nvenc_engines = 1
        log("Software encode: %s on the CPU." % settings.encoder)
        _settle_software_scrub(settings)
    else:
        settings.hardware_encode = True
        if not probes.nvenc_works(settings.encoder):
            log("The %s profile needs a working %s encoder, which this machine "
                "does not provide." % (settings.video_profile,
                                       settings.encoder))
            raise SystemExit(1)
        if not probes.nvenc_tune_works(settings.encoder,
                                       rules.NVENC_TUNE_WANTED):
            settings.nvenc_tune = rules.NVENC_TUNE_FALLBACK
        if engines_override:
            settings.nvenc_engines = int(engines_override)
            log("Hardware encode: %s on NVENC across %d engine(s) (from -e)."
                % (settings.encoder, settings.nvenc_engines))
        else:
            name = _gpu_name()
            settings.nvenc_engines = rules.nvenc_engines_for(name)
            if name:
                # Where the number came from is said; how to overrule the
                # guess is what -v adds.
                log('Hardware encode: %s on NVENC across %d engine(s) (guessed '
                    'for "%s").'
                    % (settings.encoder, settings.nvenc_engines, name))
                runlog.detail("NVENC engines: guessed for the card - size the "
                              "parallelism for it with -e <count>.")
            else:
                log("WARNING: nvidia-smi is unavailable - the NVENC engine "
                    "count is a blind guess of %d." % settings.nvenc_engines)
                log("         Use -e <count> to size the parallelism for your "
                    "card.")
                log("Hardware encode: %s on NVENC across %d engine(s) (the "
                    "guess above)." % (settings.encoder, settings.nvenc_engines))
        if settings.nvenc_tune == rules.NVENC_TUNE_WANTED:
            # The profile asked for this tune and this build took it: the
            # ordinary case, whose settled arguments the summary dumps anyway.
            # What the tune buys is -v's.
            runlog.detail("NVENC tuning: -tune %s, which enables lookahead and "
                          "the temporal filter by itself."
                          % settings.nvenc_tune)
        else:
            # A deviation from the profile row, so said: without this line the
            # summary's dump of the settled arguments would carry a tune nobody
            # asked for, and say nothing.
            log("NVENC tuning: -tune %s - this ffmpeg/driver/GPU will not take "
                "-tune %s, so the profile falls back to it."
                % (settings.nvenc_tune, rules.NVENC_TUNE_WANTED))
        if settings.encoder == "av1_nvenc" and settings.grain_option in ("", "scrub"):
            try:
                settings.scrub_binary = grainscrub.settle()
            except grainscrub.Unavailable as why:
                if settings.grain_option == "scrub":
                    log("-g scrub cannot be used here: %s" % why)
                    raise SystemExit(1) from why
                log("Film grain: not taken out on the GPU (%s) - encoding "
                    "without scrubbing, and synthesising what is lost "
                    "(pass -g off for none)." % why)
        settings.nvenc_master_display = probes.encoder_takes_master_display(
            settings.encoder)

    settings.dv_encoder_support = probes.encoder_takes_dolby_vision(
        settings.encoder)


def _grain_work_possible(settings) -> bool:
    """Whether this run will have any grain to take out at all: asked before
    the filter is built and proven, so a run that can never scrub - grain
    turned off, or a profile that synthesises none by default with no -g to
    say otherwise - pays neither."""
    grain = settings.grain_option
    if grain == "off":
        return False
    if grain:
        return True
    return videograin.grain_default_for(settings.video_profile) == "probe"


def _settle_software_scrub(settings) -> None:
    """Whether a software encode's grain comes out on the GPU instead of in
    the encoder, which is what frees the encoder's cores for the coding
    itself. The card is asked for the way every piece of hardware here is -
    by exercising it: nvidia-smi for the card, and the built filter run on a
    moment of synthetic pictures. Left unset wherever any of that fails, and
    said so: the encoder denoises as it encodes, as it always has, because
    unlike -g scrub on av1Nvenc there is always the other way."""
    if settings.encoder != "libsvtav1" or not _grain_work_possible(settings):
        return
    why = ""
    if gpu.card_mib() is None:
        why = "no NVIDIA card was found"
    else:
        try:
            binary = grainscrub.settle()
            grainscrub.works(binary)
            settings.scrub_binary = binary
        except grainscrub.Unavailable as failed:
            why = str(failed)
    if why:
        log("Film grain: not taken out on the GPU (%s) - the %s encoder "
            "denoises as it encodes, as it always has." % (why,
                                                           settings.encoder))


def _decode_accel() -> tuple[str, str]:
    """The hardware DECODE flags this run uses, and the line that says so.

    A ladder of one rung per platform's own interface, each behind a probe
    that opens the device for real:

      * VAAPI on an Intel iGPU, which is the Linux case and the original one;
      * VideoToolbox on macOS, where there is no ``/dev/dri`` to walk and the
        iGPU is reached through the framework instead - and where it is worth
        reaching for on every Mac, since Apple Silicon has no discrete GPU to
        fall back on;
      * nothing, and the decoding happens on the CPU.

    Hardware decode is used wherever it is found and for both encode paths,
    because it is a pure time win with no quality tradeoff - the frames come
    back to system memory either way.

    The macOS rung is asked only on macOS: the probe costs an ffmpeg start,
    and no other platform has the framework to find.

    Above this ladder sits the NVIDIA card's own decode units, asked of per
    file where the reading matters (:func:`convert_video_probes.decode_ladder`,
    settled per run by ``Run._settle_file_decode``); what is left of the run's
    value stays the rung beneath them."""
    node = probes.intel_render_node()
    if node:
        return ("-hwaccel vaapi -hwaccel_device " + node,
                "Hardware decode: Intel iGPU via VAAPI (%s)." % node)
    if hostos.is_macos() and probes.videotoolbox_works():
        return ("-hwaccel videotoolbox",
                "Hardware decode: the GPU via VideoToolbox.")
    return ("", "Hardware decode: no usable iGPU found, decoding in software.")


def machine_decode_rung() -> str:
    """:func:`_decode_accel`'s flags without its saying: the machine's own
    decode rung, for callers that settle the ladder themselves rather than
    going through a run's startup."""
    return _decode_accel()[0]


def _gpu_name() -> str:
    try:
        done = subprocess.run(["nvidia-smi", "--query-gpu=name",
                               "--format=csv,noheader"],
                              stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL)
    except OSError:
        return ""
    lines = done.stdout.decode("utf-8", "replace").splitlines()
    return lines[0].strip() if lines else ""


def _summarise(settings, video_args: str, grain: str) -> None:
    """Restate the decisions taken, so a run is self-explanatory.

    The ingest-movies discipline (docs/output.md): a default run is told what
    is IN EFFECT - each option chosen, and why, briefly - while a knob never
    asked for stays silent and ``-v`` names those along with the ladders, the
    tables and the full reason behind a policy. What a FILE rules out - a crop
    a Dolby Vision RPU forbids, an upscale an HDR source refuses - is said
    when that file is prepared, not here.

    Which SVT-AV1 build runs is stated at every verbosity though: a build that
    silently drops the psychovisual keys produces a perfectly good encode that
    is simply not the one that was asked for, and the alternative to saying so
    is finding that out from the file.
    """
    ffmpegselect.report_ffmpeg_selection(always=True)
    if ffmpegselect.selected_full() != 1:
        log("WARNING: this ffmpeg does not accept every argument of -p %s - "
            "either it is too old for some of them, or the hardware to test "
            "them on is missing. Encoding anyway: an encoder parameter it does "
            "not recognise is dropped, so the result may not be the encode the "
            "profile describes." % settings.video_profile)

    settled = rules.apply_nvenc_tune(
        rules.apply_video_quality(video_args, given=settings.quality_given,
                                  quality=settings.quality),
        settings.nvenc_tune)
    if settings.svt_av1_hdr:
        settled = rules.svt_av1_hdr_args(settled)
        log("SVT-AV1-HDR: this ffmpeg's libsvtav1 is the HDR fork, so the "
            "profile runs on it without qm-min=0.")
        runlog.detail("SVT-AV1-HDR: the fork keeps its own minimum "
                      "quantisation matrix, and a PQ source gets its PQ "
                      "variance-boost curve. The quality levels are tuned for "
                      "mainline SVT-AV1, so sizes will not match a mainline "
                      "encode.")
    elif settings.svt_av1_essential:
        settled = rules.svt_av1_essential_args(settled)
        log("SVT-AV1-Essential: this ffmpeg's libsvtav1 is the Essential fork, "
            "so the profile runs on it without qm-min=0.")
        runlog.detail("SVT-AV1-Essential: the fork keeps its own default "
                      "minimum quantisation matrix.")
    if settings.encoder == "libsvtav1":
        if settings.svt_build_note:
            # The build chosen and why it won; the builds passed over are
            # what -v adds to that.
            log("SVT-AV1 build: %s." % settings.svt_build_note)
            if settings.svt_builds_passed:
                runlog.detail("SVT-AV1 builds passed over: %s."
                              % settings.svt_builds_passed)
        elif not settings.svt_av1_hdr and not settings.svt_av1_essential:
            log("SVT-AV1 build: mainline, the only one found.")
            runlog.detail("SVT-AV1 builds: mainline is the only one found - "
                          "SVT-AV1-HDR suits HDR sources better, "
                          "SVT-AV1-Essential SDR ones.")
    kinds = sorted({facts.kind for facts in settings.svt_builds.values()})
    if (settings.encoder == "libsvtav1" and len(kinds) > 1
            and not settings.svt_fork):
        log("SVT-AV1 build: chosen per file - SVT-AV1-HDR for HDR sources, "
            "SVT-AV1-Essential for SDR ones, mainline where those are "
            "missing.")
        runlog.detail("SVT-AV1 builds: %d (%s); a file encoded on another "
                      "build than the run's says so, and -F pins one."
                      % (len(settings.svt_builds),
                         ", ".join(probes._KIND_LABEL[kind] for kind in kinds)))
    # A profile the built-ins do not ship is the user's own: said, because the
    # rows the summary restates - the level, the encoder the hardware settles
    # on - then run on arguments the run was not built around.
    if settings.auto_video_profile:
        log("Video profile: auto -> chosen per file from sampled frames "
            "(av1BluRay or av1Animation; default fallback %s)"
            % rules.aivideoprofile.DEFAULT_PROFILE)
    elif settings.video_profile in rules.user_video_profile_names():
        log("Video profile: %s -> %s (the video-profiles file defines it)"
            % (settings.video_profile, settled))
    else:
        log("Video profile: %s -> %s" % (settings.video_profile, settled))

    # What the run leaves alone is named under -v only: a default run is told
    # what is in effect, and a knob never asked for is not part of that. One
    # row there, with the flag that turns each on.
    off = []

    if settings.crop_wanted:
        log("Crop: on (-c) - the smallest black bands any moment of a source "
            "finds come off, symmetrically.")
        runlog.detail("Crop: each source is measured at %d moments across its "
                      "whole running time.%s"
                      % (videocrop.CROP_PROBE_SAMPLES,
                         " A file keeping its Dolby Vision RPU is left whole."
                         if settings.dv_encoder_support else ""))
    else:
        off.append("crop (-c)")

    ceiling = (resolutions.ceiling(settings.max_resolution)
               if settings.max_resolution else None)
    # The validation refused a tier with no ceiling long before this, so the
    # guard is here to keep that true rather than because it can fail today.
    if ceiling:
        # With -u a smaller source is enlarged instead, which its own row says.
        log("Resolution: capped at %s (%dx%d), aspect ratio kept%s."
            % (settings.max_resolution, ceiling[0], ceiling[1],
               "" if settings.upscale_stack is not None
               else "; a smaller source keeps its own size"))
    else:
        off.append("resolution ceiling (-m)")

    if settings.upscale_stack is not None:
        target = resolutions.ceiling(settings.upscale_resolution) or (0, 0)
        log("Upscale: on (-u) - a picture smaller than %s (%dx%d) is enlarged "
            "to fill it with %s."
            % (settings.upscale_resolution, target[0], target[1],
               settings.upscale_stack.describe()))
        # What the enlargement spares is said when a file meets it; the rules
        # behind them are -v's.
        runlog.detail("Upscale: at the shape the picture is displayed at and "
                      "with square pixels; %s source is skipped, and an HDR "
                      "one keeps its own size."
                      % ("A telecined" if settings.deinterlace_wanted
                         else "An interlaced or telecined"))
    else:
        off.append("upscale (-u)")

    if settings.deinterlace_wanted:
        log("Deinterlacing: on (-D %s) - one frame for each frame of a source "
            "whose frames measure as interlaced, %s."
            % (settings.deinterlace_wanted,
               "in the field order they show"
               if settings.deinterlace_wanted == "auto"
               else enums.FIELD_ORDERS[settings.deinterlace_wanted]))
    else:
        off.append("deinterlacing (-D)")

    # Where the quality level comes from, stated because the bias is otherwise
    # invisible: the profile row above shows the unbiased level, not the one a
    # 2160p file will get. The policy is the default's; the ladder itself and
    # the way to overrule it are -v's.
    if not rules.video_quality_flag(settled):
        log("Video quality: none to set - %s targets an average bitrate, not a "
            "quality level." % settings.video_profile)
    elif settings.quality_given:
        log("Video quality: %s %s for every file (-Q), so no resolution bias "
            "is applied." % (rules.video_quality_flag(settled),
                             settings.quality))
    else:
        log("Video quality: %s, biased per file by the tier it is ENCODED "
            "at." % ("each file's chosen profile default"
                     if settings.auto_video_profile else
                     "the %s profile default above" % settings.video_profile))
        runlog.detail("Video quality: the bias ladder is %s; -Q pins the "
                      "level instead."
                      % rules.quality_bias_spellings(settings.max_resolution))

    if settings.audio_profile in rules.user_audio_profile_names():
        log("Audio profile: %s - the audio-profiles file defines it."
            % settings.audio_profile)

    _summarise_grain(settings, grain)

    if settings.fast_decode:
        log("Fast decode: level %s (-f), trading some compression for a "
            "cheaper decode." % settings.fast_decode)
    # The one encoder that has the setting; for the others it is not "off".
    elif settings.encoder == "libsvtav1":
        off.append("fast decode (-f)")

    if settings.test_source_bitrate:
        log("Bitrate test: on (-t) - each source is measured, and only one "
            "that is not already starved and whose %s encode would still be "
            "adequate on %s%% less bitrate is converted."
            % (codecs.encoder_codec(settings.encoder),
               settings.required_saving))
        runlog.detail("Bitrate test: everything else is skipped with its "
                      "figures; audio is left out of the comparison.")
    else:
        off.append("bitrate test (-t)")

    if off:
        runlog.detail("Off: %s." % ", ".join(off))

    # Dolby Vision and HDR10+ are not summarised here: whether they can be kept
    # depends on what a source carries, so each file that has either says on
    # its own line what happens to it, and a run of files without them says
    # nothing about them at all.

    if settings.keep_tracks:
        log("Other tracks: kept as the source has them (-k) - audio, "
            "subtitles, attachments, chapters and tags combined with the "
            "encode by mkvmerge")
    elif settings.audio_profile == "passthrough":
        log("Audio profile: passthrough (source audio copied through, not "
            "re-encoded)")
    elif settings.custom_audio_bitrate:
        log("Audio profile: %s (%s kbit/s Opus applied to every track, %s)"
            % (settings.audio_profile, settings.custom_audio_bitrate,
               settings.downmix + " at most"))
    else:
        log("Audio profile: %s (per-channel Opus bitrate from the shared "
            "table, %s)"
            % (settings.audio_profile,
               settings.downmix + " at most"))

    if settings.hardware_encode:
        engines = settings.nvenc_engines
        if settings.whole_file_parallel > 1:
            log("Video parallelism: hardware - %d NVENC engine(s), encoding "
                "%d whole short file(s) in parallel (no chunking)."
                % (engines, settings.whole_file_parallel))
        elif engines > 1:
            log("Video parallelism: hardware - %d NVENC engine(s), %d chunk(s) "
                "per file (up to %d on 20+ min files, %d at a time); files run "
                "one at a time."
                % (engines, engines, engines * rules.NVENC_CHUNKS_PER_ENGINE,
                   engines))
        else:
            log("Video parallelism: hardware - 1 NVENC engine, encoded whole; "
                "files run one at a time.")
        # Why the sessions are arranged so, and the memory ceiling they run
        # into, is -v's - and only where there is both more than one session
        # and a 4K encode for it to run out on.
        if engines > 1 and (not ceiling or ceiling[1] >= 2160):
            runlog.detail("Video parallelism: split encode disabled so the "
                          "engines are not also striping single frames. Note: "
                          "%d encode session(s) run at once, so GPU memory is "
                          "the ceiling on 4K sources - a driver allocation "
                          "failure there means lowering -e, not a broken "
                          "profile." % engines)
    elif settings.whole_file_parallel > 1:
        log("Video parallelism: software - encoding %d whole very short "
            "file(s) in parallel (no chunking), scaled to %d core(s)."
            % (settings.whole_file_parallel, settings.cores))
    else:
        log("Video parallelism: software - resolution-driven chunks per file, "
            "scaled to %d core(s) (files run one at a time)." % settings.cores)


# The caveat on every grain synthesis, said in full under -v only: the one
# word "lossy" travels with the default's line.
_LOSSY = ("lossy - the encoder denoises the source's grain away before "
          "encoding, and it is re-generated at playback")


def _summarise_grain(settings, grain: str) -> None:
    """What the run will do of film grain: the choice and its reason by
    default, the lossy caveat in full and the other -g spellings under -v."""
    # Where the card answers for it, the taking out is the GPU's: said beside
    # whichever policy line stands, because the policy is what -g settled and
    # the place is what this machine settled. An enlargement with -u keeps the
    # encoder's own denoise, and a source measured clean has no grain to take
    # out either way; the docs say both.
    gpu_note = (" The GPU takes the grain out ahead of the encode; the "
                "encoder denoises nothing itself."
                if settings.scrub_binary else "")
    if settings.encoder == "av1_nvenc":
        if settings.scrub_binary:
            log("Film grain: taken out on the GPU before the encode, and what was "
                "lost of the source's is synthesised, scene by scene (%s)."
                % ("-g scrub" if grain
                   else "the %s default" % settings.video_profile))
        elif settings.grain_probe_wanted:
            log("Film grain: what the encode loses of the source's is measured and "
                "synthesised, %s%s."
                % ("once for the whole film" if settings.grain_whole_film
                   else "scene by scene",
                   " (-g %s)" % ("film" if settings.grain_whole_film else "0")
                   if grain else ""))
        else:
            log("Film grain: none added (-g off).")
    elif settings.encoder != "libsvtav1":
        log("Film grain: not available with %s, none synthesised."
            % settings.encoder)
    elif settings.auto_video_profile and not grain:
        log("Film grain: settled per file from its chosen profile "
            "(av1BluRay: as much as the encode loses; av1Animation: none).")
        runlog.detail("Film grain: -g pins a level or turns it off for every "
                      "file.")
    elif settings.grain_probe_wanted:
        log("Film grain: what the encode loses of the source's is measured and "
            "synthesised, %s (%s; lossy).%s"
            % ("once for the whole film" if settings.grain_whole_film
               else "scene by scene",
               "as -g film asks" if settings.grain_whole_film
               else ("as -g 0 asks" if grain
                     else "the %s default" % settings.video_profile),
               gpu_note))
        if settings.grain_whole_film:
            runlog.detail("Film grain: described once for the whole film, "
                          "which skips the reading that finds the scenes' "
                          "boundaries - about twice as quick; each scene gets "
                          "the film's grain instead of its own.")
        else:
            runlog.detail("Film grain: %s. -g pins one level for every file, "
                          "-g off synthesises none." % _LOSSY)
    elif int(settings.grain_level or 0) > 0:
        log("Film grain: level %s for every file (%s; lossy).%s"
            % (settings.grain_level,
               "-g" if grain else "the %s default" % settings.video_profile,
               gpu_note))
        runlog.detail("Film grain: %s, regardless of source or profile."
                      % _LOSSY)
    elif not grain:
        log("Film grain: none - the %s default synthesises none."
            % settings.video_profile)
        runlog.detail("Film grain: -g 0 asks for the per-source measurement "
                      "instead.")
    else:
        log("Film grain: off (-g off), none synthesised.")
