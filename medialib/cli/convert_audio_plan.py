"""convert-audio's chunk plan: which long tracks are cut, and where.

The decisions it is made from - the bitrate rules, the source probes, what a
codec can take in one encode - are `medialib/cli/convert_audio.py`, and so is
the run that drives it. This is the planner the run builds once its size
settle has picked the split candidates: the cheap per-track settle, the
silencedetect window jobs every candidate's interior cuts become, and the
chunk jobs written from the midpoints those windows find. What it settles it
leaves in the run's plan files, where the encode queue picks it up.

Every rule and probe is looked up on that module when it is used, so a test
that replaces one there replaces it for the planner too.
"""

import os
import sys

from medialib.cli import convert_audio as rules
from medialib.lib import (
    durationcheck,
    formatting,
    runlog,
    safety,
    segments,
    settings,
    toolcapture,
    workerpool,
    xheaac,
)


class Planner:
    """The expansion of the split candidates into their queue jobs.

    Most tracks are never planned at all: the size settle finds no planning owed
    on them and the queue seeds itself with them. The rest are candidates, and
    they are planned together, in one pass that runs while that seed encodes -
    cheap probes first (classify: whole, skipped, or still a split candidate),
    then every candidate's interior cuts turned into small silencedetect WINDOW
    jobs and run in one flat pool, and finally the gathered midpoints turned into
    chunk jobs, which is cheap. A lone three-hour file thus spreads its search
    over its own cut windows instead of one core decoding the whole thing.
    """

    def __init__(self, state: rules.Run, jobs: int) -> None:
        self.state = state
        self.jobs = jobs

    def classify(self, track: str) -> None:
        """ONE track, cheap probes only. A whole or skipped track is fully
        resolved here; a split candidate drops just its duration, and the
        expensive boundary search is deferred to :meth:`plan_all`."""
        state = self.state
        base = segments.plan_file_for(state.plan_root, track)
        source = os.path.join(state.input_dir, track)

        if track not in state.chunked and not state.chunk_over_ceiling:
            _write_jobs(base, [track])
            return

        duration = round(formatting.awk_number(rules._probe(
            ["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
             "-of", "default=nk=1:nw=1", source])))
        self._still_candidate(track, base, source, duration)

    def plan_all(self, tracks: list) -> None:
        """EVERY candidate's plan, in one pass beside the queue.

        The queue is already encoding its seed while this runs. Whatever the size
        settle never classified is settled cheaply first, then every candidate's
        interior cuts go into ONE flat window pool - all the candidates at once
        is what fills it, since a single file has only its own cuts to give - and
        the midpoints they gather become chunk jobs.
        """
        state = self.state
        # The xHE-AAC settle has already classified every track it handed over,
        # so only a track nothing has looked at yet is classified here.
        unsettled = []
        for track in tracks:
            base = segments.plan_file_for(state.plan_root, track)
            if not (os.path.isfile(base + ".meta")
                    or os.path.isfile(base + ".jobs")):
                unsettled.append(track)
        if unsettled:
            workerpool.map(unsettled, self.jobs, self.classify)
            safety.exit_if_aborted()

        candidates, windows = self.window_jobs(tracks)
        if windows:
            workerpool.map(windows, self.jobs, _Detector().detect)
            safety.exit_if_aborted()
        # The shared seek copies have served every window probe; that RAM goes
        # back before the chunk jobs, which need only the gathered midpoints.
        for track in candidates:
            safety.remove_quietly(segments.plan_file_for(state.plan_root, track)
                    + ".seek.mka")
        for track in candidates:
            self.write_chunk_jobs_for(track)

    def _still_candidate(self, track: str, base: str, source: str,
                         duration: int) -> bool:
        """The cheap settle of one track: whole, skipped, or still a candidate.

        Writes the track's .jobs when it is settled whole or skipped and its
        .meta - just its duration - when it is not, and answers whether the
        expensive half of the plan is still owed.
        """
        state = self.state
        # Two reasons to cut a file up, and they are not the same reason. Chosen
        # by the run's decision it is worth doing: one huge file would otherwise
        # pin one core while the rest of the machine idles. Past what the encoder
        # can take in one go it is the only way to encode the file at all, which
        # is why that one survives a run that has found chunking pointless.
        worth_splitting = track in state.chunked
        if not worth_splitting and not (
                state.chunk_over_ceiling
                and rules.too_long_for_one_encode(source, duration,
                                                  state.mono, state.surround)):
            _write_jobs(base, [track])
            return False

        # Only files that would actually be RE-ENCODED gain from chunking. A
        # verbatim copy, a skipped low-bitrate file and a video whose Opus
        # soundtrack is only lifted out all stay whole - the last emphatically so,
        # since chunking it would mean encoding the very audio the lift-out exists
        # to preserve.
        threshold = state.mono_threshold if state.mono else state.threshold
        source_bitrate = rules.source_audio_bitrate(source)
        video = rules.is_video_file(track)
        if video and rules.source_audio_is_finished(
                source, source_bitrate, threshold, state.codec):
            _write_jobs(base, [track])
            return False
        if not state.transcodes(track, source_bitrate, threshold):
            _write_jobs(base, [track])
            return False

        # Up to date the way a whole file is, sidecar cover included: a track
        # settled here never reaches encode_whole, which is where that check
        # otherwise lives.
        out = state.output_path(track)
        if os.path.isfile(out) and durationcheck.length_matches(
                duration, rules._probe(
                    ["ffprobe", "-v", "quiet", "-show_entries",
                     "format=duration", "-of", "default=nk=1:nw=1", out])):
            runlog.say("Up to date, skipping: %s\n" % track)
            sys.stderr.flush()
            state._reapply_sidecar_cover(track, source, out)
            return False

        with open(base + ".meta", "w") as handle:
            handle.write(str(duration))
        return True

    def _pieces(self, duration: object) -> str:
        """The chunks a candidate of <duration> seconds is cut into: one per
        worker, but none shorter than the audioChunkMinSeconds setting."""
        return segments.chunk_count(
            duration, self.jobs,
            settings.number(segments.MIN_CHUNK_VARIABLE))

    def window_jobs(self, tracks: list) -> tuple:
        """The candidates' interior cuts, as one flat queue of window probes."""
        state = self.state
        planned = []
        for track in tracks:
            base = segments.plan_file_for(state.plan_root, track)
            if not os.path.isfile(base + ".meta"):
                continue
            with open(base + ".meta") as handle:
                duration = formatting.awk_number(handle.read())
            plan = segments.seg_plan(duration, self._pieces(duration))
            fields = plan.split() if plan else []
            count = int(fields[0]) if plan else 0
            if count < 2:
                # Too short for two chunks of the shortest length worth
                # cutting, or for any split at all: it stays whole.
                _write_jobs(base, [track])
                safety.remove_quietly(base + ".meta")
                continue
            planned.append((track, base, duration, count, float(fields[1]),
                            float(fields[2])))
        candidates = [track for track, *_rest in planned]

        # Every copy is made before any window probe runs. The probes are
        # only queued once they have a file to seek into. The copies run a
        # few at a time rather than one after another: forty long books copied
        # one by one beside a full encode queue took the better part of half an
        # hour before the first chunk job was released. The formats that seek
        # cheaply as they are get no copy at all.
        copied = [track for track in candidates
                  if not rules.seek_cheap_file(track)]
        if copied:
            workerpool.map(copied,
                           max(1, min(segments.SEEK_COPY_JOBS, self.jobs)),
                           self.seek_copy)
            safety.exit_if_aborted()

        queue = []
        for track, base, duration, count, segment, window in planned:
            seek_source = base + ".seek.mka"
            if rules.seek_cheap_file(track) or not os.path.isfile(seek_source):
                # Seek-cheap, or a copy that failed: the probes seek into the
                # source itself, which is only slower, never wrong. Only a
                # copy this pass made counts, not one an aborted run left.
                seek_source = os.path.join(state.input_dir, track)
            # One probe window per interior cut, centred on the ideal boundary and
            # widened by the same half-segment nudge window, plus a 2s guard so a
            # silence sitting on a window edge is still seen whole.
            for index in range(1, count):
                ideal = index * segment
                start = max(0.0, ideal - window - 2)
                end = min(duration, ideal + window + 2)
                queue.append(rules.UNIT.join(["%s" % seek_source,
                                              "%.6f" % start,
                                              "%.6f" % (end - start),
                                              "%s.mids.%d" % (base, index)]))
        return candidates, queue

    def join_rules(self, track: str) -> tuple:
        """(rate, priming, frame) for this track's chunks: what the encoder will
        do at the head of each piece, so the cuts can allow for it.

        (0, 0, 0) for a codec that joins wherever it is cut, and for an encoder
        that could not be asked - a file whose pieces cannot be placed is better
        left whole, which the ceiling refusal then reports if it is too long to
        encode in one go.
        """
        state = self.state
        if state.codec != "xheaac":
            return 0, 0, 0
        source = os.path.join(state.input_dir, track)
        rate = xheaac.input_sample_rate(rules.source_sample_rate(source))
        channels = 1 if state.mono else rules.output_channels(
            rules.source_channels(source), state.surround)
        preset = xheaac.exhale_preset(
            rules.resolve_bitrate(state.bitrate, state.mono, state.codec),
            channels)
        priming, frame = xheaac.encoder_timing(preset, rate, channels)
        return rate, priming, frame

    def seek_copy(self, track: str) -> None:
        """A RAM-backed, seek-cheap copy of just this candidate's audio stream.

        Containers like m4b keep a per-sample index that ffmpeg parses ENTIRELY
        into RAM on every open, even to seek a two-second window - so the interior
        probes, running in parallel, would each load that whole index and spike
        memory to jobs x (full index) for one huge file. An mp3 or a raw aac has
        no index at all, and ffmpeg reads it from the start up to every seek
        point, so the probes between them would read the file many times over.
        Stream-copying the audio once into Matroska gives a sparse cue index
        instead, so every window probe seeks into this one shared copy for almost
        no per-open RAM or reading.

        Runs in a pool, so it answers through the file system: the copy is left
        in place when it succeeded and removed when it did not, and
        :meth:`window_jobs` looks for it.
        """
        source = os.path.join(self.state.input_dir, track)
        copy = segments.plan_file_for(self.state.plan_root, track) + ".seek.mka"
        done = toolcapture.run(
            ["ffmpeg", "-nostdin", "-hide_banner",
             *toolcapture.ffmpeg_loglevel(),
             "-y", "-i", source, "-map", "0:a:0", "-c:a", "copy", copy],
            report=False)
        if done.ok and rules._non_empty(copy):
            return
        runlog.detail("    No seekable copy of %s (%s), so its silence is "
                      "found in the source itself"
                      % (track, done.failure or "it came out empty"))
        safety.remove_quietly(copy)

    def write_chunk_jobs_for(self, track: str) -> None:
        """One candidate's gathered midpoints turned into its chunk jobs.

        A track whose silence detection collapsed everything back to one piece is
        queued as a single whole-file job instead.
        """
        state = self.state
        base = segments.plan_file_for(state.plan_root, track)
        with open(base + ".meta") as handle:
            duration = handle.read().strip()

        midpoints = []
        directory = os.path.dirname(base)
        prefix = os.path.basename(base) + ".mids."
        try:
            for name in sorted(os.listdir(directory)):
                if name.startswith(prefix):
                    with open(os.path.join(directory, name)) as handle:
                        midpoints += [line for line in
                                      handle.read().split("\n") if line]
        except OSError:
            pass

        interior = segments.select_boundaries(midpoints, duration,
                                              self._pieces(duration))
        bounds = [formatting.awk_number(point)
                  for point in ["0"] + list(interior) + [duration]]
        total = len(bounds) - 1
        if total < 2:
            _write_jobs(base, [track])
            return

        # What the pieces have to obey to join without a seam. Nothing for Opus,
        # which joins wherever it is cut; a frame and a priming for xhe-aac.
        rate, priming, frame = self.join_rules(track)
        if state.codec == "xheaac" and frame <= 0:
            # Nothing said how the pieces would have to be placed, so they are
            # not cut. Too long to encode whole is then refused by name rather
            # than joined on a guess.
            _write_jobs(base, [track])
            return
        tokens = chunk_tokens(track, bounds, rate, priming, frame)
        if not tokens:
            _write_jobs(base, [track])
            return
        _write_jobs(base, tokens)
        with open(base + ".plans", "w") as handle:
            handle.write("%s\t%d\0" % (track, total))
        # -v: how many chunks, and the cut points. Each cut point is a silence
        # the planner found; total - 1 of them divide the file into total chunks.
        runlog.detail("    %s: cut into %d chunk(s), at %s"
                      % (track, total,
                         ", ".join(formatting.fmt_clock(point)
                                   for point in interior)))


def chunk_tokens(track: str, bounds: list, rate: int, priming: int,
                 frame: int) -> list:
    """The chunk jobs for <track> cut at <bounds> - the start, the interior
    cuts and the end, in seconds - or [] when the pieces cannot be placed.

    <frame> and <priming> are what the encoder needs of the pieces to join
    without a seam, both 0 for a codec that joins wherever it is cut: the
    interior cuts move onto whole frames, and every piece starts one priming
    late.
    """
    total = len(bounds) - 1
    if frame > 0:
        bounds = [bounds[0]] + [
            xheaac.align_to_frame(point, rate, frame)
            for point in bounds[1:-1]] + [bounds[-1]]
    offset = xheaac.chunk_start_offset(priming, rate) if priming else 0.0

    tokens = []
    for index in range(total):
        # Every chunk starts one priming LATE, the first included: the frame
        # the decoder plays at the head of each piece is what fills the gap,
        # so a piece that did not leave one would push the whole book along.
        start = bounds[index] + offset
        length = bounds[index + 1] - start
        if length <= 0:
            # Two boundaries closer together than the allowance between
            # them. Nothing here can be cut into pieces that join, so the
            # file is not cut at all.
            return []
        tokens.append(rules.UNIT.join([track, str(index), str(total),
                                       "%.9f" % start, "%.9f" % length]))
    return tokens


def _write_jobs(base: str, tokens: list) -> None:
    with open(base + ".jobs", "w", encoding="utf-8",
              errors="surrogateescape") as handle:
        for token in tokens:
            handle.write(token + "\0")


class _Detector:
    """The window probes, as a poolable object like the other phases."""

    def detect(self, token: str) -> None:
        rules.detect_window(token, rules.SILENCE_NOISE, rules.SILENCE_MIN_DUR)
