"""convert-video's saved films: what is kept of a film whose encode was ended with the
``i`` key, and how a later run carries on with it.

What a saved film looks like is `medialib/lib/encoderesume.py`. Carrying on, each piece
that was kept is a chunk like any other, encoded already.
"""

from __future__ import annotations

import os
import re
import shutil
from collections.abc import Sequence
from fractions import Fraction

from medialib.cli import convert_video as rules
from medialib.cli import convert_video_encode as encode
from medialib.lib import (
    encoderesume,
    formatting,
    pausecontrol,
    redo,
    runlog,
    safety,
    scenecuts,
)
from medialib.lib.encoderesume import Part, State
from medialib.lib.runlog import log

# How far before the last frame there is the source is read, in seconds, and how far
# after it for the next one: a still picture can be one frame.
_BEFORE = 3.0
_NEAR = 1.5
_FAR = 30.0

# The free memory of the moment decides this one, and it changes nothing in the picture.
_LOW_MEMORY = re.compile(r"low-memory=\d+:?")


def options_of(settings) -> dict:
    """The options that say how the video is encoded, by their letters."""
    return {
        "-p": "auto" if settings.auto_video_profile else settings.video_profile,
        "-Q": settings.quality if settings.quality_given else "",
        "-g": settings.grain_option,
        "-f": settings.fast_decode,
        "-F": settings.svt_fork,
        "-m": settings.max_resolution,
        "-u": settings.upscale_resolution,
        "-c": bool(settings.crop_wanted),
        "-S": ",".join(sorted(settings.per_scene or ())),
    }


def video_of(plan) -> str:
    """The file whose picture is encoded."""
    return rules.video_source_for(plan.relative, plan.settings.input_dir,
                                  plan.settings.dolby_vision_source)


def _shared_args(plan) -> str:
    """The encoder arguments of the film, without what its scenes have of their own."""
    return rules.shared_video_args(video_of(plan), plan.settings)


def _comparable(args: str) -> str:
    return " ".join(_LOW_MEMORY.sub("", args).replace(": ", " ").split())


# --- carrying on --------------------------------------------------------------

def look_for(plan) -> tuple[State | None, str]:
    """The saved encode of ``plan``'s film, or why it cannot be carried on with. None
    and "" where there is none, or it is to be started over."""
    if plan.settings.redo.wants(redo.OUTPUT):
        return None, ""
    folder = encoderesume.folder_for(plan.output)
    if not os.path.isdir(folder):
        return None, ""
    state = encoderesume.load(folder)
    if state is None:
        log("What was saved of it cannot be used, so it is encoded from the start: "
            + plan.relative)
        return None, ""
    if state.source != encoderesume.source_of(plan.source, plan.video_duration):
        return None, "the source has changed since"
    options = encoderesume.differing(state.options, options_of(plan.settings))
    if options:
        return None, "it was started with another " + " and ".join(options)
    return state, ""


def mismatch(plan) -> str:
    """Why an encode made now would not go on from the saved one, or "": asked once
    everything about the film is settled."""
    state = plan.resumed
    args = _shared_args(plan)
    if _comparable(args) != state.args:
        return "the encoder would now be given other settings"
    encoded = next((part for part in state.parts if part.file), None)
    if encoded is None:
        return ""
    trial = os.path.join(plan.directory, "trial.mkv")
    status = encode.encode_one_frame(plan.settings, video_of(plan),
                                     encoded.args or args, trial, plan.relative)
    made = encoderesume.header(trial) if status == 0 else ""
    safety.remove_quietly(trial)
    if safety.abort_requested() or pausecontrol.save_requested():
        return ""
    if made != encoderesume.header(os.path.join(
            encoderesume.folder_for(plan.output), encoded.file)):
        return "this ffmpeg writes a stream that cannot be joined to it"
    return ""


def divide(plan) -> None:
    """Cut ``plan``'s film where the saved encode is cut."""
    state = plan.resumed
    plan.bounds = [part.cut for part in state.parts] + [state.end]
    plan.starts = [part.first for part in state.parts]
    plan.lasts = [part.last for part in state.parts]


def link(plan) -> None:
    """Put the saved pieces where the encoder would have written them."""
    folder = os.path.abspath(encoderesume.folder_for(plan.output))
    frames = size = 0
    seconds = 0.0
    for index, part in enumerate(plan.resumed.parts):
        if not part.file:
            continue
        path = os.path.join(plan.directory, "%04d.mkv" % index)
        saved = os.path.join(folder, part.file)
        safety.remove_quietly(path)
        os.symlink(saved, path)
        encode._mark_finished(path, 0)
        frames, seconds = frames + part.frames, seconds + part.seconds
        size += os.path.getsize(saved)
    with open(rules.kept_progress_path(plan.directory), "w",
              encoding="ascii") as handle:
        handle.write("frame=%d\nout_time_us=%d\ntotal_size=%d\n"
                     % (frames, seconds * 1000000, size))


# --- saving -------------------------------------------------------------------

def encoded_whole(plan) -> bool:
    """Whether every part of the film is encoded."""
    if plan.cuts is not None:
        count = len(plan.cuts.starts)
        if not count or not plan.cuts.finals[-1]:
            return False
    else:
        count = max(0, len(plan.bounds) - 1)
    names = ["%04d.mkv" % at for at in range(count)] or ["video.mkv"]
    return all(os.path.isfile(encode._finished_mark(os.path.join(plan.directory, name)))
               for name in names)


def refusal(plan) -> str:
    """Why the film being encoded cannot be saved now, or ""."""
    if plan is None:
        return ""
    size = 0
    try:
        for entry in os.scandir(plan.directory):
            if entry.name.endswith(".mkv") and not entry.is_symlink():
                size += entry.stat().st_size
    except OSError:
        pass
    # The encoders still write what they hold.
    missing = encoderesume.room_missing(os.path.dirname(plan.output),
                                        size + size // 10)
    if not missing:
        return ""
    return ("Paused, not saved: the output folder has %s too little room for what is "
            'encoded so far. Free some and press "i" again, or press "r" to carry on.'
            % formatting.fmt_bytes(missing))


def save(plan) -> bool:
    """Keep what is encoded of ``plan``'s film beside where it will be."""
    settings = plan.settings
    parts: list[Part] = []
    bring: dict = {}
    for index, part in enumerate(_parts_of(plan)):
        whole = plan.cuts is None and not plan.bounds
        path = os.path.join(plan.directory,
                            "video.mkv" if whole else "%04d.mkv" % index)
        if part.file or not os.path.exists(path):
            parts.append(part)
            continue
        times = encoderesume.packet_times(path)
        if os.path.isfile(encode._finished_mark(path)) and times:
            part.file, part.frames = "kept", len(times)
            part.seconds = max(times) - min(times)
            bring[len(parts)] = _copier(path)
            parts.append(part)
            continue
        counted = part.first is not None and (not index or settings.upscale_size)
        zero = 0.0 if whole else part.first if counted \
            else formatting.awk_number(part.cut)
        found = encoderesume.split(part, zero or 0.0, times,
                                   lambda at: _frames_round(plan, at))
        if found is None:
            parts.append(part)
            continue
        kept, left = found
        bring[len(parts)] = _taker(path, kept.frames, whole)
        parts.append(kept)
        if left is not None:
            parts.append(left)
    state = State(
        source=encoderesume.source_of(plan.source, plan.video_duration),
        options=options_of(settings), args=_comparable(_shared_args(plan)),
        profile=settings.video_profile,
        end=plan.cuts.bounds[-1] if plan.cuts is not None
        else plan.bounds[-1] if plan.bounds else "%.3f" % plan.video_duration,
        parts=parts, rest=plan.cuts.rest if plan.cuts is not None else None)
    if not any(part.file for part in parts):
        log("Nothing of it is encoded yet, so nothing is saved: " + plan.relative)
        return False
    if not encoderesume.save(encoderesume.folder_for(plan.output), state, bring):
        runlog.error("%s: what is encoded of it could not be saved" % plan.relative,
                     files=[os.path.dirname(plan.output)])
        return False
    log("Saved %s: %d %% of it is encoded. Start the same command again to carry on."
        % (plan.relative, 100 * state.share()))
    return True


def _parts_of(plan) -> list[Part]:
    """The film as the run divided it, with what an earlier run saved of it."""
    saved = plan.resumed.parts if plan.resumed is not None else []
    if plan.cuts is not None:
        cuts = plan.cuts
        parts = [Part(cuts.bounds[at], cuts.starts[at], cuts.lasts[at],
                      cuts.finals[at], cuts.args[at])
                 for at in range(len(cuts.starts))]
    elif plan.bounds:
        total = len(plan.bounds) - 1
        parts = [Part(plan.bounds[at], plan.starts[at] if plan.starts else None,
                      plan.lasts[at] if plan.lasts else None, at == total - 1)
                 for at in range(total)]
    else:
        parts = [Part("0", plan.settings.first_frame, None, True)]
    return [saved[at] if at < len(saved) and saved[at].file else part
            for at, part in enumerate(parts)]


def _copier(path: str):
    def write(dest: str) -> bool:
        shutil.copyfile(path, dest)
        return True
    return write


def _taker(path: str, frames: int, shift: bool):
    return lambda dest: encoderesume.take(path, dest, frames, shift)


def _frames_round(plan, at: float) -> Sequence[float]:
    """When the source shows the frames before ``at`` and the one after it."""
    settings = plan.settings
    if settings.upscale_size:
        # Counted, as the upscaler counts them.
        rate = float(Fraction(settings.upscale_fps))
        zero = (plan.starts[0] if plan.starts else settings.first_frame) or 0.0
        number = round((at - zero) * rate)
        return [zero + one / rate
                for one in range(max(0, number - int(_BEFORE * rate)), number + 2)]
    times: list[float] = []
    for ahead in (_NEAR, _FAR):
        start = max(0.0, at - _BEFORE)
        times = [frame.time for frame in scenecuts.window_frames(
            video_of(plan), start, at + ahead - start, settings.decode_accel)]
        if times and max(times) > at + 0.001:
            break
    return times


def forget(plan) -> None:
    """Remove what was saved of a film that is finished."""
    encoderesume.drop(encoderesume.folder_for(plan.output))
