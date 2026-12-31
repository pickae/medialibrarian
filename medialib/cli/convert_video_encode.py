"""convert-video's encodes, and the mux that puts the file together.

The video encode - whole, or one chunk of a chunked plan, or through the
upscaler - writes into the run's scratch; the audio is encoded track by
track beside it; and the mux brings both together with the source's
subtitles, attachments, chapters and metadata into the output. When the
mux fails, the finished video is still written out on its own, marked
" (video only)", because it is the expensive part and must not be lost to
the cheap ones.
"""

import contextlib
import math
import os
import shutil
from collections.abc import Sequence
from typing import NamedTuple

from medialib.cli import convert_video as rules
from medialib.cli import convert_video_chapters as chapterwork
from medialib.cli import convert_video_hdr as hdr
from medialib.cli import convert_video_source as videosource
from medialib.lib import (
    editionchapters,
    enums,
    formatting,
    gpu,
    grainmatch,
    grainscrub,
    modelserver,
    pausecontrol,
    ramscratch,
    runlog,
    safety,
    scenecuts,
    segments,
    toolcapture,
    upscale,
)
from medialib.lib.runlog import log

# --- the encodes --------------------------------------------------------------


# What one encode takes of the card, in MiB: an NVENC session at 4K, and the
# upscaler's TensorRT streams or the Dolby Vision conversion on top.
NVENC_MIB = 1024
UPSCALE_MIB = 3072
# The grain filter, and decoding on the card, beside an encode of its own, at 4K.
SCRUB_MIB = 1024
NVDEC_MIB = 1280

# How far ahead of its cut a chunk is sought to in a source whose seeks can miss
# the keyframe they need (`videosource.is_mpeg_stream`), in seconds. Longer
# than the ten between two keyframes that encoders leave at most by default.
SEEK_AHEAD_SECONDS = 15.0

# The filter that makes a video's first frame its time 0. One that starts after its
# sound can otherwise have every frame halfway between two ticks of the encoder's
# clock, and stretches of them come out a frame late.
FROM_FIRST_FRAME = "setpts=PTS-STARTPTS"


def card_job(settings, args: str) -> tuple[str, int] | None:
    """The kind of GPU job (:mod:`medialib.lib.gpu`) an encode with these
    <args> is, and what it takes of the card; None for one on the CPU."""
    need, kind = 0, ""
    if settings.upscale_size:
        need, kind = UPSCALE_MIB, gpu.UPSCALE
    elif settings.dolby_vision_to_hdr10:
        need, kind = hdr.TO_HDR10_MIB, gpu.DOLBY_VISION
    if "nvenc" in rules.encoder_of(args):
        need, kind = need + NVENC_MIB, kind or gpu.NVENC
    if rules.scrubs_grain(settings):
        # A software encode's filter is the only thing of its job on the
        # card, so it is a job of its own kind; beside an NVENC session it
        # takes its share of that one's claim.
        need += SCRUB_MIB
        kind = kind or gpu.SCRUB
    if settings.nvdec and not settings.upscale_size:
        need += NVDEC_MIB
    return (kind, need) if kind else None


def run_quiet_encode(argv: list, label: str = "",
                     tool: str = "ffmpeg",
                     card: tuple[str, int] | None = None) -> int:
    """One video encode, with the p/r keys able to stop and continue it and its
    output kept rather than shown.

    Nothing the encode prints reaches the console while it runs: libsvtav1 alone
    writes its banner and resolved configuration once per encoder instance -
    once PER CHUNK of a chunked encode - and parallel chunks would interleave
    that over the status row. An encode that fails is replayed instead, with the
    lines that say why, and kept in `logs/`; one that succeeds is never heard
    from.

    Every video encode goes through here, whole file or chunk, software or NVENC,
    which is what makes one keypress reach all of them at once. One on the
    card (<card>, :func:`card_job`) runs in its turn there.
    """
    if pausecontrol.save_requested():
        return safety.INTERRUPTED_EXIT_STATUS
    output = toolcapture.ToolOutput()
    try:
        with (modelserver.card_turn(card[0], card[1], log) if card
              else contextlib.nullcontext()):
            status = pausecontrol.run_pausable(argv, output=output)
    except gpu.TurnAborted:
        return 130
    # An encode the interrupt ended, or the saving of the run, is no failure.
    if status != 0 and not safety.abort_requested() \
            and not pausecontrol.save_requested():
        toolcapture.report_failure(toolcapture.finished(
            argv, status, output, label=label, tool=tool))
    return status


# How much before a join its keyframe is asked for, in seconds, so that a frame shown
# there is not passed over for a rounding. Far less than a frame is shown for.
_JOIN_EARLY = 0.002


def _with_joins(args: str, relative: str, settings, start: float = 0.0,
                stop: float = math.inf) -> str:
    """``args`` with a keyframe at every place between <start> and <stop> that a player
    playing one of the file's cuts jumps to; <start> is where the encode's own 0 is."""
    joins = [at - start - _JOIN_EARLY for at in editionchapters.joins(editionchapters.several(
        os.path.join(settings.input_dir, relative))) if start < at < stop]
    if not joins:
        return args
    # The others would answer with a picture that a player cannot start at.
    whole = "" if rules.encoder_of(args) == "libsvtav1" else " -forced-idr 1"
    return "%s -force_key_frames %s%s" % (
        args, ",".join("%.6f" % at for at in joins), whole)


def _encode_argv(settings, source: str, args: str, out: str, *, progress: str = "",
                 seek: Sequence[str] = (), frames: Sequence[str] = ()) -> list:
    """The command that encodes <source> with <args> into <out>, its grain taken out
    on the GPU on the way where the file's is."""
    ffmpeg = [rules.video_ffmpeg(settings), "-nostdin", "-hide_banner",
              *toolcapture.ffmpeg_loglevel(), "-nostats"]
    into = [*ffmpeg, *(["-progress", progress] if progress else []), "-y"]
    picture = ["-i", source, "-an", "-sn", "-map", "0:v:0"]
    decode = rules.encode_decode_args(settings)
    if not rules.scrubs_grain(settings):
        return [*into, *decode, *seek, *picture, *args.split(),
                *frames, "-f", "matroska", out]
    filters, args = rules.without_filters(args)
    # NVDEC outputs p010le natively for 10-bit sources; letting grainscrub unpack
    # p010le on the GPU avoids a CPU libswscale conversion on the decode side.
    p010 = settings.nvdec and not settings.dolby_vision_to_hdr10
    pipe_format = grainscrub.P010_FORMAT if p010 else grainscrub.PIXEL_FORMAT
    # Cap filter/swscale threads on the pipe ffmpegs so parallel chunks on a
    # high-core host do not oversubscribe the CPU with competing swscale pools.
    filter_threads = ["-filter_threads", "4"]
    read = [*ffmpeg, *filter_threads, *decode, *seek, *picture, *frames,
            "-vf", ",".join(filter(None, (filters, pipe_format))),
            *grainscrub.WRITE_ARGS]
    encode_threads = (filter_threads if "nvenc" in rules.encoder_of(args)
                      else [])
    return grainscrub.pipeline_argv(
        settings.scrub_binary, settings.grain_level, read,
        [*into, *encode_threads, *grainscrub.READ_ARGS, "-map", "0:v:0",
         *args.split(), "-f", "matroska", out],
        input_format="p010le" if p010 else "")


def encode_video_whole(relative: str, directory: str, settings) -> int:
    """The VIDEO of a whole file into a video-only Matroska intermediate.

    Audio, subtitles and attachments are handled separately, so this pass is pure
    video. Used for files left unchunked - a single chunk, or a clip too short to
    cut.
    """
    source = rules.video_source_for(relative, settings.input_dir,
                                    settings.dolby_vision_source)
    args = rules.build_video_args(
        rules.profile_args(rules.video_profiles(), settings.video_profile),
        source, settings)
    args = _with_joins(args, relative, settings, settings.first_frame or 0.0)
    out = os.path.join(directory, "video.mkv")
    progress = os.path.join(directory, "prog.0000")
    if settings.first_frame:
        # Encoded from 0 and written where the source has it.
        if not settings.upscale_size:
            args = rules.with_first_filter(args, FROM_FIRST_FRAME)
        args += " -output_ts_offset %.6f" % settings.first_frame
    if settings.upscale_size:
        return _mark_finished(out, run_upscaled_encode(
            settings, source, args, progress, out, 0, -1, relative))
    argv = _encode_argv(settings, source, args, out, progress=progress)
    return _mark_finished(out, run_quiet_encode(argv, relative,
                                                card=card_job(settings, args)))


def encode_one_frame(settings, source: str, args: str, out: str, label: str) -> int:
    """The first frame of <source> encoded with <args> into <out>."""
    if settings.upscale_size:
        return run_upscaled_encode(settings, source, args, os.devnull, out, 0, 1, label)
    argv = _encode_argv(settings, source, args, out, frames=("-frames:v", "1"))
    return run_quiet_encode(argv, label, card=card_job(settings, args))


def run_upscaled_encode(settings, source: str, args: str, progress: str,
                        out: str, start: int, end: int, label: str = "") -> int:
    """Frames <start> up to <end> (-1: to the last) of <source> upscaled and
    encoded into <out>.

    The upscaler reads the source itself, so there is no -ss and no trim here:
    it is handed frame numbers, and its crop and resize replace ffmpeg's filter
    chain. A failure removes what was written, because the ffmpeg at the end of
    the pipe finishes cleanly on whatever it was given, and a chunk that stopped
    a few frames short would otherwise pass for a whole one. A run that is being
    saved keeps it, and looks at how far it got.
    """
    encode = ([rules.video_ffmpeg(settings), "-nostdin", "-hide_banner",
               *toolcapture.ffmpeg_loglevel(), "-nostats", "-progress", progress,
               "-y",
               "-f", "yuv4mpegpipe", "-i", "pipe:0"] + args.split()
              + ["-f", "matroska", out])
    width, height = settings.upscale_size.split("x")
    fps_num, _sep, fps_den = settings.upscale_fps.partition("/")
    values = {"source": source, "cache": settings.upscale_index,
              "fpsnum": fps_num, "fpsden": fps_den or "1",
              "start": str(start), "end": str(end),
              "crop": settings.upscale_crop,
              "fields": settings.deinterlace or "none", "matrix": settings.upscale_matrix,
              "range": settings.upscale_range, "engine": settings.upscale_engine,
              "width": width, "height": height}
    status = run_quiet_encode(upscale.pipeline_argv(
        settings.upscale_stack, settings.upscale_script, values, encode),
        label, tool="vspipe | ffmpeg", card=card_job(settings, args))
    if status != 0 and not pausecontrol.save_requested():
        safety.remove_quietly(out)
    return status


def encode_video_chunk(settings, chunk: rules.Chunk) -> int:
    """One time-range of a source into a video-only Matroska chunk: a single
    parallel job.

    The same profile settings a whole-file encode uses, so every chunk is a
    keyframe-aligned, stream-copy-compatible piece.
    """
    safety.trap_worker_abort()
    relative, index, start, span = chunk[:4]

    source = rules.video_source_for(relative, settings.input_dir,
                                    settings.dolby_vision_source)
    directory = segments.chunk_dir_for(settings.chunk_root, relative)
    os.makedirs(directory, exist_ok=True)
    out = os.path.join(directory, "%04d.mkv" % index)

    args = rules.build_video_args(
        rules.profile_args(rules.video_profiles(), settings.video_profile),
        source, settings)
    # The encoder counts from the chunk's first frame, as it has a whole number of
    # ticks for each.
    first = settings.chunk_starts[index] if settings.chunk_starts else None
    begins = formatting.awk_number(start) if first is None else first
    args = _with_joins(args, relative, settings, begins,
                       begins + formatting.awk_number(span))
    progress = os.path.join(directory, "prog.%04d" % index)
    if settings.upscale_size:
        # The same boundaries in frames: each chunk ends at the frame the next
        # one starts at, and the last one runs to the end of the stream. The end
        # is put back to the boundary as written, millisecond for millisecond,
        # because the next chunk's first frame is worked out from that text: a
        # sum a hair either side of a half frame would round the other way.
        first = upscale.frame_at(start, settings.upscale_fps)
        end = "%.3f" % (formatting.awk_number(start)
                        + formatting.awk_number(span))
        last = (upscale.frame_at(end, settings.upscale_fps)
                if not chunk.final else -1)
        return _mark_finished(out, run_upscaled_encode(
            settings, source, args, progress, out, first, last,
            chunk.label))
    # The last chunk runs to the end of the stream rather than to the container's
    # duration, so a final frame past that rounded figure is not lost.
    if chunk.final:
        span = ""
    ahead = ""
    if videosource.is_mpeg_stream(source):
        start, span, ahead = _seek_ahead(start, span,
                                         videosource.start_shift(source))
    if not index and settings.first_frame is not None:
        args = rules.with_first_filter(args, FROM_FIRST_FRAME)
    args = rules.with_chunk_end(args, span, ahead)
    argv = _encode_argv(settings, source, args, out, progress=progress,
                        seek=scenecuts.seek_args(formatting.awk_number(start)))
    return _mark_finished(out, run_quiet_encode(argv, chunk.label,
                                                card=card_job(settings, args)))


def _seek_ahead(start: str, span: str, shift: float) -> tuple:
    """(seek, span, ahead) for a chunk from <start>, sought to early enough to
    have the keyframe it needs: <ahead> is what is to be dropped before the cut,
    "" for nothing. <shift> is `videosource.start_shift`, which counts wherever
    the reading begins at the start of the file."""
    cut = formatting.awk_number(start)
    seek = cut - SEEK_AHEAD_SECONDS
    if seek > shift + 1:
        return "%.3f" % seek, span, "%.3f" % SEEK_AHEAD_SECONDS
    if cut > shift:
        return "0", span, "%.3f" % (cut - shift)
    if span:
        span = "%.3f" % (formatting.awk_number(span) + cut - shift)
    return "0", span, ""


def _mark_finished(chunk: str, status: int) -> int:
    """<status>, that of the encode of <chunk>, noted beside it when it is a
    success."""
    if status == 0:
        with open(_finished_mark(chunk), "w"):
            pass
    return status


# How far from the source's own frame a chunk may start or stop, in seconds, and
# still be the whole of it; a frame, where a frame is shown for longer. The
# encoder's clock moves a frame by up to one tick, and a damaged source can decode
# to a few frames more or less from one seek than from another. Smaller than what
# a seek that missed its keyframe loses, which was 0.3 to 0.7 s at each cut.
CHUNK_SLACK_SECONDS = 0.1


def _finished_mark(chunk: str) -> str:
    """The file that says <chunk>'s encode ended well. A chunk has no other way
    to: one that failed or was killed leaves a video behind too."""
    return chunk + ".done"


class _Piece(NamedTuple):
    """One chunk of a file: where it is, the source time its own 0 stands for,
    and the times of the first and last frame it has to hold, each within
    <early> and <late> seconds. <owed> is False for one the source may have no
    picture for."""

    path: str
    zero: float
    first: float
    last: float
    early: float
    late: float
    owed: bool


def _pieces(directory: str, bounds: list, starts: list, lasts: list,
            duration: float, picture_start: float, settings) -> list:
    """What each chunk has to hold, out of the frames that were read round the
    cuts. Where none was, the cuts themselves say it, as closely as a whole
    encode is measured (``LENGTH_SLACK_SECONDS``); the picture of a source can
    also start after its first cut or, <duration>, end before its last."""
    slack = rules.LENGTH_SLACK_SECONDS
    cuts = [formatting.awk_number(bound) for bound in bounds]
    pieces = []
    for index, (start, last) in enumerate(zip(starts, lasts, strict=True)):
        cut = cuts[index]
        early = late = slack
        if start is None and not index:
            # Read from the start of the file, so what is missing there is
            # missing in the source.
            early = math.inf
        if start is not None:
            before = lasts[index - 1] if index else None
            early = max(CHUNK_SLACK_SECONDS,
                        start - before if before is not None else 0.0)
        if last is not None:
            late = max(CHUNK_SLACK_SECONDS, starts[index + 1] - last)
        first = max(cut, picture_start) if start is None else start
        end = min(cuts[index + 1], duration) if last is None else last
        # The first chunk and an upscaled one count from their first frame, the
        # others from the point they were sought to.
        counted = index == 0 or settings.upscale_size
        pieces.append(_Piece(
            os.path.join(directory, "%04d.mkv" % index),
            first if counted and start is not None else cut, first, end,
            early, late,
            start is not None or last is not None or end - first >= slack))
    return pieces


def _fault_of(piece: _Piece) -> str:
    """Why <piece> is not the whole of its part of the film, or ""."""
    if not piece.owed:
        return ""
    if not os.path.isfile(_finished_mark(piece.path)):
        return "its encode failed"
    length = videosource._media_duration(piece.path)
    if length <= 0:
        return "it holds no video"
    late = piece.zero + videosource.start_time(piece.path) - piece.first
    if late > piece.early:
        return "its first %.1f s are missing" % late
    short = piece.last - (piece.zero + length)
    if short > piece.late:
        return "its last %.1f s are missing" % short
    return ""


def reconcat_video_only(relative: str, bounds: list, starts: list, lasts: list,
                        duration: float, settings) -> int:
    """The chunks cut at <bounds> re-joined into the video-only intermediate,
    each at the time its first frame has in the source (<starts>). <duration> is
    the picture's own.

    The concat demuxer streams them through verbatim; because every chunk opens
    with a keyframe and the audio is no longer part of them, the join is seamless.
    Each chunk's length is stated, because the one the demuxer works out for
    itself is up to a frame too long, which adds up from join to join. It also
    starts the first chunk at 0, so a video that starts later is moved back
    to where it was.

    With its length stated, a chunk that is missing or short leaves a hole and
    not a shorter film, so each one is checked first against the frames it has
    to hold (<lasts>), and nothing is joined unless they all are whole.
    """
    directory = segments.chunk_dir_for(settings.chunk_root, relative)
    total = len(bounds) - 1
    picture_start = starts[0]
    if picture_start is None:
        picture_start = videosource.lateness_of(rules.video_source_for(
            relative, settings.input_dir, settings.dolby_vision_source))
    pieces = _pieces(directory, bounds, starts, lasts, duration, picture_start,
                     settings)
    faults = [(index, fault) for index, fault in
              enumerate(map(_fault_of, pieces), 1) if fault]
    for index, fault in faults:
        runlog.error("%s: video chunk %d of %d is not whole, %s"
                     % (relative, index, total, fault), kind="tool-bad-output",
                     files=[relative, directory])
    if faults:
        return 1

    # A chunk the source has no picture for is empty, and no part of the join.
    joined = [(piece, start) for piece, start in zip(pieces, starts, strict=True)
              if piece.owed or videosource._media_duration(piece.path) > 0]
    points = [piece.zero + videosource.start_time(piece.path)
              if start is None else start for piece, start in joined]
    listing = os.path.join(directory, "concat.txt")
    with open(listing, "w") as handle:
        for index, (piece, _start) in enumerate(joined):
            handle.write("file '%s'\n" % piece.path)
            if index < len(joined) - 1:
                handle.write("duration %.6f\n"
                             % (points[index + 1] - points[index]))

    # The status row is still live here - the video pass is not over until the
    # chunks are re-joined - and the console erases it for this line.
    log("Joining %d video chunks: %s" % (len(joined), relative))
    return toolcapture.run(
        ["ffmpeg", "-nostdin", "-hide_banner", *toolcapture.ffmpeg_loglevel(),
         "-nostats", "-y", "-safe", "0", "-f", "concat",
         "-i", listing, "-map", "0:v", "-c", "copy",
         "-output_ts_offset", "%.6f" % (points[0] if points else 0.0),
         "-f", "matroska",
         os.path.join(directory, "video.mkv")], relative).returncode


def encode_audio_all(relative: str, directory: str, settings) -> int:
    """Every audio track transcoded in parallel, one software process per track.

    There are only ever a handful, so this fans out one job each without regard to
    core count: they are cheap and, with hardware video decode and encode, run
    while the CPU is otherwise idle. A passthrough profile writes nothing here.
    Each track is downmixed to -d where it is wider. Where that keeps more than
    two channels, each track's own layout is probed beside its count, since the
    shared layout decision reads it.
    """
    import multiprocessing
    source = os.path.join(settings.input_dir, relative)
    audio_args = rules.profile_args(rules.audio_profiles(),
                                    settings.audio_profile)
    if "-c:a copy" in audio_args:
        return 0

    entries = ("stream=channels"
               + (",channel_layout"
                  if enums.AUDIO_DOWNMIXES[settings.downmix] > 2 else ""))
    text = videosource._probe(["ffprobe", "-v", "error",
                               "-select_streams", "a",
                               "-show_entries", entries,
                               "-of", "csv=p=0", source])
    tracks = []
    # The last block: some versions of ffprobe list a transport stream's streams
    # once more ahead of it, under their program.
    for line in text.rstrip().rpartition("\n\n")[2].splitlines():
        if not line.strip():
            continue
        parts = line.split(",", 1)
        tracks.append((parts[0].strip(),
                       parts[1].strip() if len(parts) > 1 else ""))
    workers = []
    for index, (channels, layout) in enumerate(tracks):
        track_args, bitrate = rules.audio_track_args(channels, settings,
                                                     layout)
        out = os.path.join(directory, "audio%02d.mka" % index)
        process = multiprocessing.Process(
            target=_encode_audio_track,
            args=(source, str(index), bitrate, track_args, out,
                  "%s (audio track %d)" % (relative, index + 1)))
        process.start()
        workers.append(process)

    status = 0
    for process in workers:
        process.join()
        if process.exitcode != 0:
            status = 1
    return status


def _encode_audio_track(source: str, index: str, bitrate: str, audio_args: str,
                        out: str, label: str = "") -> None:
    """ONE audio track to its own Matroska.

    Mapping a single audio stream carries its metadata, language and disposition
    across automatically, so the final mux keeps them.
    """
    safety.trap_worker_abort()
    shift = videosource.start_shift(source, "a:" + index)
    argv = (["ffmpeg", "-nostdin", "-hide_banner",
             *toolcapture.ffmpeg_loglevel(), "-nostats", "-y", "-i", source,
             "-map", "0:a:" + index, "-vn", "-sn"] + audio_args.split()
            + ["-b:a", bitrate + "k"]
            + (["-output_ts_offset", "%.6f" % shift] if shift else [])
            + ["-f", "matroska", out])
    raise SystemExit(toolcapture.run(argv, label).returncode)


def restore_output_folder(path: str) -> bool:
    """Recreate the folder ``path`` is about to be written into, and say whether
    that was needed.

    The output tree is mirrored from the input once, at startup, so a sub-folder
    deleted while a file was encoding is missing by the time that file comes to be
    written. Recreating it costs nothing; not recreating it costs the encode.
    """
    parent = os.path.dirname(path)
    if not parent or os.path.isdir(parent):
        return False
    try:
        os.makedirs(parent, exist_ok=True)
    except OSError:
        return False
    log("Output folder gone, recreated to write into: " + parent)
    return True


def output_path_for(relative: str, settings, replacing: bool) -> str:
    """Where this file's finished encode is written - the normal output path, or a
    " (N)" sibling of it, with its folder made sure of.

    A name that was free when the run reached this file and is taken by the time
    the encode is done belongs to a file that appeared meanwhile, from something
    other than this conversion, so the encode goes NEXT to it. ``replacing`` marks
    the one case where an existing output is written over on purpose: an
    out-of-date file from an earlier run, which is what this conversion was started
    to replace.
    """
    output = rules.output_path_of(relative, settings.input_dir,
                                  settings.output_dir)
    restore_output_folder(output)
    if replacing or not os.path.exists(output):
        return output
    sibling = safety.unique_suffix_path(output)
    log('WARNING: %s: the output name was taken during the encode - writing '
        '"%s" instead.'
        % (relative, os.path.relpath(sibling, settings.output_dir)))
    return sibling


def _placed_input(path: str) -> list:
    """An ffmpeg input whose streams keep the time they start at. ffmpeg shifts
    every input to start at 0, which would pull a track that starts later than
    the rest of the film forward."""
    start = videosource.start_time(path)
    return (["-itsoffset", "%.6f" % start] if start else []) + ["-i", path]


def _source_clock(source: str) -> list:
    """mkvmerge's option that puts the encoded video on <source>'s own clock.
    ffmpeg counts from where the source starts. So does mkvmerge, but for a
    Matroska source, whose tracks it copies at the times they state: one that
    starts late, or, to some versions of ffmpeg, before 0 by its sound's
    priming."""
    if not videosource.is_matroska(source):
        return []
    # A half rounded away from 0, as ffmpeg did when it wrote the video.
    start = videosource.start_time(source) * 1000
    offset = int(start + math.copysign(0.5, start))
    return ["--sync", "0:%d" % offset] if offset else []


def mux_final(relative: str, directory: str, settings, output: str,
              chaptered=None) -> int:
    """The final output: the encoded video, the separately encoded audio, and the
    source's subtitles, attachments, chapters and metadata, all stream-copied into
    one Matroska - by ffmpeg, or by mkvmerge with -k and for a source that holds
    several cuts, which ffmpeg would write as one mixed list of chapters.

    Input 0 is the encoded video, input 1 the original (for the parts only it
    still has), and any further inputs the encoded audio in order, or the original
    again for passthrough audio. ``chaptered``, -A's
    :class:`convert_video_chapters.Outcome`, adds the chapters worked out for a
    source that had none, and the transcript they were worked out from as a
    subtitle after the source's own.
    """
    source = os.path.join(settings.input_dir, relative)
    if settings.keep_tracks:
        return _mux_with_mkvmerge(relative, directory, source, output,
                                  chaptered)
    audio_args = rules.profile_args(rules.audio_profiles(),
                                    settings.audio_profile)
    encoded_audio = [] if "-c:a copy" in audio_args else [
        os.path.join(directory, name) for name in sorted(os.listdir(directory))
        if name.startswith("audio") and name.endswith(".mka")]
    if editionchapters.several(source):
        return _mux_with_mkvmerge(relative, directory, source, output,
                                  chaptered, encoded_audio)

    argv = ["ffmpeg", "-nostdin", "-hide_banner",
            *toolcapture.ffmpeg_loglevel(), "-nostats", "-y",
            *_placed_input(os.path.join(directory, "video.mkv")),
            "-i", source]
    maps = ["-map", "0:v"]
    next_input = 2
    if "-c:a copy" in audio_args:
        # The source once more, for its sound alone. Read beside a subtitle that
        # stays quiet or an attachment, which ffmpeg reads ahead for, the sound
        # is written long before its picture, and a player that seeks is silent.
        argv += ["-i", source]
        maps += ["-map", "%d:a?" % next_input]
        next_input += 1
    else:
        for path in encoded_audio:
            argv += _placed_input(path)
            maps += ["-map", "%d:a" % next_input]
            next_input += 1
    maps += ["-map", "1:s?"]
    chapters_from = 1
    tagged = []
    if chaptered is not None and chaptered.ffmetadata:
        argv += ["-i", chaptered.ffmetadata]
        chapters_from = next_input
        next_input += 1
    if chaptered is not None and chaptered.transcript:
        argv += ["-i", chaptered.transcript]
        maps += ["-map", "%d:s" % next_input]
        next_input += 1
        spec = "-metadata:s:s:%d" % chaptered.subtitle_index
        tagged = [spec, "title=" + chapterwork.TRANSCRIPT_TITLE]
        if chaptered.language:
            tagged += [spec, "language=" + chaptered.language]
    maps += ["-map", "1:t?"]

    log("Muxing: " + relative)
    argv += maps + ["-map_metadata", "1", "-map_chapters", str(chapters_from),
                    *tagged, "-c", "copy", "-f", "matroska", output]
    muxed = toolcapture.run(argv, relative, report=False)
    # A mux that failed on a folder that has just gone is retried, once, on the
    # folder put back: stream-copying the parts together again is minutes at
    # most, against the hours of encoding they took to produce.
    if not muxed.ok and restore_output_folder(output):
        muxed = toolcapture.run(argv, relative, report=False)
    if not muxed.ok:
        toolcapture.report_failure(muxed)
        return muxed.returncode
    # The output gets the source's modification time.
    try:
        stamp = os.stat(source)
        os.utime(output, (stamp.st_atime, stamp.st_mtime))
    except OSError:
        pass
    return 0


def _mux_with_mkvmerge(relative: str, directory: str, source: str,
                       output: str, chaptered=None, encoded_audio=()) -> int:
    """The encoded video, then every other track of the source exactly as it is
    there - audio, subtitles, attachments, chapters, tags - combined by
    mkvmerge, which keeps each track's name, language and flags where an ffmpeg
    remap would translate them. The files of ``encoded_audio``, one track each,
    stand in for the source's audio.

    Only the video comes from the encode, and only the source's video is left
    out of it, so a Dolby Vision enhancement layer muxed as a track of its own
    goes with the picture it belonged to.
    """
    argv = ["mkvmerge", "--quiet", "-o", output,
            "--no-audio", "--no-subtitles", "--no-buttons", "--no-attachments",
            "--no-chapters", "--no-track-tags", "--no-global-tags",
            *_source_clock(source), os.path.join(directory, "video.mkv")]
    for path in encoded_audio:
        argv += ["--no-chapters", "--no-global-tags", *_source_clock(source), path]
    argv += (["--no-audio"] if encoded_audio else []) + ["--no-video", source]
    # -A's chapters stand in for the source's - it had none to speak of - and
    # its transcript follows the source's subtitles.
    if chaptered is not None and chaptered.rows:
        argv[-2:-2] = ["--no-chapters"]
        argv += ["--chapters", chaptered.rows]
    if chaptered is not None and chaptered.transcript:
        argv += ["--track-name", "0:" + chapterwork.TRANSCRIPT_TITLE,
                 "--default-track-flag", "0:no"]
        if chaptered.language:
            argv += ["--language", "0:" + chaptered.language]
        argv += [chaptered.transcript]

    def written(muxed) -> bool:
        # mkvmerge exits 1 for warnings, with the file written.
        return muxed.ok or (muxed.returncode == 1 and os.path.isfile(output))

    log("Muxing: " + relative)
    muxed = toolcapture.run(argv, relative, report=False)
    # Retried once on a folder that has just gone, as the ffmpeg mux is.
    if not written(muxed) and restore_output_folder(output):
        muxed = toolcapture.run(argv, relative, report=False)
    if not written(muxed):
        toolcapture.report_failure(muxed)
        return muxed.returncode or 1
    try:
        stamp = os.stat(source)
        os.utime(output, (stamp.st_atime, stamp.st_mtime))
    except OSError:
        pass
    return 0


def grain_filters_for(relative: str, settings) -> str:
    """The filter chain ``source`` went through before encoding, stripped of
    its leading ``-vf `` flag for :mod:`medialib.lib.grainmatch`."""
    source = os.path.join(settings.input_dir, relative)
    width, height, _order, _sar = videosource.video_dimensions(source)
    return rules.video_filter_args(
        width, height, settings.max_resolution, settings.crop,
        settings.dolby_vision_to_hdr10, settings.deinterlace).removeprefix(" -vf ")


def measure_chunk_grain(relative: str, directory: str, chunk_index: int,
                        source_offset: float, settings, *,
                        filters: str | None = None,
                        lanes: int = 0) -> grainmatch.ChunkMeasurement | None:
    """Measure the grain lost in one finished video chunk immediately so the
    heavy decoding and scene-cut work overlaps the remaining chunks. Returns
    ``None`` if the chunk cannot be measured (the whole-file pass then falls
    back cleanly)."""
    chunk_path = os.path.join(directory, "%04d.mkv" % chunk_index)
    if not os.path.isfile(chunk_path):
        return None
    source = os.path.join(settings.input_dir, relative)
    chain = grain_filters_for(relative, settings) if filters is None else filters
    try:
        return grainmatch.measure_chunk(
            source, chunk_path, source_offset=source_offset, filters=chain,
            lanes=lanes, decode_accel=rules.decode_rungs(settings),
            whole_film=settings.grain_whole_film)
    except grainmatch.Failed:
        return None


def match_grain(relative: str, directory: str, settings, *,
                premeasured=()) -> bool:
    """The grain the finished video-only intermediate lost of its source,
    measured and written into it as AV1's own, in place of what the encoder
    guessed ahead of the encode (:mod:`medialib.lib.grainmatch`). The picture is
    not encoded again. True when it was; a failure leaves the encode with the
    encoder's own grain, or none from an encoder that makes none, and never costs
    it."""
    instead = ("keeping the encoder's own estimate" if settings.encoder != "av1_nvenc"
               else "so none is added")
    video = os.path.join(directory, "video.mkv")
    source = os.path.join(settings.input_dir, relative)
    filters = grain_filters_for(relative, settings)
    try:
        need = str(os.path.getsize(video))
    except OSError:
        need = ""
    scratch, _on_disk, status = ramscratch.ram_scratch_dir_for(
        need, "convertVideoGrain", settings.output_dir)
    if status != 0:
        log("WARNING: Film grain: no scratch directory could be created, "
            "%s: %s" % (instead, relative))
        return False
    ramscratch.add_exit_cleanup([scratch])
    log("Film grain: %s: %s" % (
        "applying measured grain" if premeasured else "measuring what the encode lost",
        relative))
    matched = os.path.join(scratch, "video.mkv")
    reason = ""
    try:
        found = grainmatch.match(source, video, matched, filters=filters,
                                 decode_accel=rules.decode_rungs(settings),
                                 whole_film=settings.grain_whole_film,
                                 premeasured=premeasured)
    except grainmatch.Failed as failed:
        reason = str(failed)
    else:
        if videosource._media_duration(matched) \
                < videosource._media_duration(video) - 1:
            reason = "the rewritten video came out shorter than the encode"
        else:
            failure = safety.put_in_place(matched, video)
            if failure:
                reason = "the rewritten video could not replace the encode (%s)" \
                    % failure
    ramscratch.release_exit_cleanup([scratch])
    if reason:
        if not safety.abort_requested():
            log("WARNING: Film grain: %s, %s: %s" % (reason, instead, relative))
        return False
    log("Film grain: %s, measured in %d places and %s: %s"
        % ("none was lost" if not found.share
           else "%d %% of the source's was lost" % round(100 * found.share),
           found.places,
           "given back once for the whole film"
           if settings.grain_whole_film
           else "given back in %d scene(s)" % found.scenes,
           relative))
    return True


def write_video_only(relative: str, directory: str, reason: str,
                     settings) -> bool:
    """The failsafe for a file whose VIDEO encoded fine but whose finishing steps
    did not.

    The video encode costs orders of magnitude more than everything else, so it is
    written to disk rather than thrown away with the RAM scratch when the cheap
    remaining work fails. Copied out verbatim - a plain copy, so nothing that
    already failed can make this step fail as well.
    """
    source = os.path.join(settings.input_dir, relative)
    output = rules.video_only_path_for(relative, settings.output_dir,
                                     settings.input_dir)
    log('WARNING: %s: %s - keeping the finished video encode as "%s" (no '
        "audio, subtitles, attachments, chapters or metadata)."
        % (relative, reason, os.path.relpath(output, settings.output_dir)))
    encoded = os.path.join(directory, "video.mkv")
    try:
        shutil.copy(encoded, output)
    except (OSError, shutil.Error):
        # The last thing standing between a deleted folder and hours of lost
        # encoding: put the folder back and copy once more.
        try:
            restore_output_folder(output)
            shutil.copy(encoded, output)
        except (OSError, shutil.Error):
            runlog.error("the video-only failsafe could not be written, the "
                         "video encode is lost: %s" % relative,
                         files=[relative, encoded, output])
            return False
    try:
        stamp = os.stat(source)
        os.utime(output, (stamp.st_atime, stamp.st_mtime))
    except OSError:
        pass
    return True
