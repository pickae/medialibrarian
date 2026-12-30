"""The scenes only one cut has, put behind the end of another cut's picture.

One file can play a cut that has scenes of its own when their picture is stored in it
too (:mod:`medialib.lib.multicut`). A video track is one stream to a player, so what is
added has to fit the film it is added to:

1. a scene that has the film's codec, size, bit depth and dynamic range is copied. Where
   the two streams' headers are not the same ones, they are repeated at every keyframe of
   both, as a decoder otherwise reads the one stream by the headers of the other;
2. any other scene is encoded in the film's format, and so is a copied one that turned
   out not to play. The film around it is never encoded.

A stream can only be copied from a keyframe on, so a copied scene brings the frames
before it and, where the last of its frames need them, some after it. They are in the
file and in no cut.

:func:`differences` compares two pictures, :func:`add` makes the picture, and
:func:`plays_on` tries what a player does at a join: decode the added scene, and go on in
the film.
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Sequence
from typing import Any, NamedTuple

from medialib.lib import cutmap, formatting, mediaprobe, toolcapture

__all__ = ["CODECS", "Look", "NotAdded", "Picture", "Scene", "Wanted", "add",
           "differences", "encoded_wrong", "look", "plays_on"]

# How a scene is encoded for a film in each codec. The scenes are short, so quality
# comes before size. x264's stream gets a header number of its own, which leaves the
# film's headers standing.
CODECS = {
    "h264": ("-c:v", "libx264", "-preset", "slow", "-crf", "15", "-x264-params",
             "sps-id=1:repeat-headers=1:open-gop=0"),
    "hevc": ("-c:v", "libx265", "-preset", "medium", "-crf", "15", "-x265-params",
             "log-level=error:repeat-headers=1:open-gop=0"),
    "av1": ("-c:v", "libsvtav1", "-preset", "4", "-crf", "18", "-svtav1-params",
            "irefresh-type=2"),
}

# What repeats a stream's headers at every keyframe.
_REPEATED = {"h264": "h264_mp4toannexb,dump_extra=freq=keyframe",
             "hevc": "hevc_mp4toannexb,dump_extra=freq=keyframe"}

_HDR = ("smpte2084", "arib-std-b67")

# How bright the white of an SDR scene is in an HDR film, in nits.
_WHITE = 203

# How far back a keyframe is looked for before a scene, in seconds.
_BACK = 30.0

# How many frames of the film are compared behind a join, and how different they may be
# from the film read by itself, of 255.
_BEHIND = 24
_SETTLED = 2
_ALIKE = 4.0


class NotAdded(Exception):
    """Why a scene could not be added."""


class Look(NamedTuple):
    """What a stream's picture is, as far as joining goes."""

    codec: str
    width: int
    height: int
    pixels: str
    transfer: str
    primaries: str
    space: str
    # The width of a pixel against its height.
    pixel: str
    headers: str

    @property
    def hdr(self) -> bool:
        return self.transfer in _HDR


class Wanted(NamedTuple):
    """Frames ``first`` to ``end`` of the cut at ``path``, whose frames are shown at
    ``times``, counted from the first moment of the file."""

    path: str
    first: int
    end: int
    times: Any


class Scene(NamedTuple):
    """An added scene: the ``file`` it is in, ``lead`` frames of which come before it and
    ``frames`` are its own, and ``why`` it was encoded, "" for a copied one. An encoded
    one keeps what it was made from: ffmpeg's words for the ``source``, and the filters."""

    file: str
    lead: int
    frames: int
    why: str
    source: tuple[str, ...] = ()
    filters: str = ""


class Picture(NamedTuple):
    """The film's picture with the scenes behind it, at ``path``. ``times`` are those of
    all its frames, by the clock of the file, and ``places`` which of the frames, first
    and past the last, each scene has."""

    path: str
    times: Any
    places: tuple[tuple[int, int], ...]
    scenes: tuple[Scene, ...]


def look(path: str) -> Look:
    """What the picture of the file at ``path`` is."""
    said = (mediaprobe.document(
        path, "-select_streams", "v:0", "-show_data_hash", "sha256", "-show_entries",
        "stream=codec_name,width,height,pix_fmt,color_transfer,color_primaries,"
        "color_space,sample_aspect_ratio,extradata_hash").get("streams") or [{}])[0]

    def text(name: str) -> str:
        value = str(said.get(name) or "")
        return "" if value in ("unknown", "N/A") else value

    return Look(text("codec_name"), int(said.get("width") or 0),
                int(said.get("height") or 0), text("pix_fmt"), text("color_transfer"),
                text("color_primaries"), text("color_space"),
                text("sample_aspect_ratio").replace("0:1", "") or "1:1",
                text("extradata_hash"))


def differences(film: Look, scene: Look) -> list[str]:
    """What keeps the packets of a ``scene`` from following those of the ``film``."""
    return [what for what, mine, theirs in (
        ("codec", film.codec, scene.codec),
        ("size", (film.width, film.height, film.pixel),
         (scene.width, scene.height, scene.pixel)),
        ("bit depth", film.pixels, scene.pixels),
        ("dynamic range", film.transfer if film.hdr else "",
         scene.transfer if scene.hdr else "")) if mine != theirs]


# --- packets ------------------------------------------------------------------------


class _Packet(NamedTuple):
    at: float
    key: bool


def _packets(path: str, start: float, stop: float) -> list[_Packet]:
    """The picture's packets around a stretch of a file, in the order they are stored,
    from the last keyframe at or before ``start``. In the file's own time."""
    said = mediaprobe.output(
        path, "-select_streams", "v:0", "-read_intervals",
        "%.3f%%%.3f" % (max(0.0, start - _BACK), stop + _BACK / 3),
        "-show_entries", "packet=pts_time,flags", "-of", "csv=p=0")
    found = []
    for line in said.splitlines():
        at, _comma, flags = line.partition(",")
        if at and at != "N/A":
            found.append(_Packet(formatting.awk_number(at), flags.startswith("K")))
    keys = [number for number, one in enumerate(found)
            if one.key and one.at <= start + 0.0005]
    return found[keys[-1]:] if keys else []


def _complete(packets: Sequence[_Packet], last: float) -> int:
    """The packet to end with so that every frame up to ``last`` is there, and none
    shown before another that is there is left out: a gap is a frame out of time to
    whatever stores it next."""
    until = max((number for number, one in enumerate(packets)
                 if one.at <= last + 0.0005), default=0)
    shown = max(one.at for one in packets[:until + 1])
    for number in range(until + 1, len(packets)):
        if packets[number].at < shown:
            until = number
            shown = max(shown, *(one.at for one in packets[:until + 1]))
    return until


def _shown_at(path: str) -> Any:
    """When each frame of a file is shown, by the clock of the file."""
    import numpy as np

    said = mediaprobe.output(path, "-select_streams", "v:0", "-show_entries",
                             "packet=pts_time", "-of", "csv=p=0").split()
    return np.sort(np.array([formatting.awk_number(one.rstrip(",")) for one in said
                             if not one.startswith("N/A")]))


def _run(argv: Sequence[str], what: str) -> None:
    done = toolcapture.watched(argv, announce=False,
                               skipped="no multi-cut file was written",
                               stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
    if done.returncode and not (argv[0] == "mkvmerge"
                                and toolcapture.warnings_at_most(done.returncode)):
        raise NotAdded(what)


# --- the scenes -----------------------------------------------------------------------


def _clock_start(path: str) -> float:
    said = mediaprobe.document(path, "-show_entries", "format=start_time")
    return formatting.awk_number(str((said.get("format") or {}).get("start_time") or ""))


def _copied(wanted: Wanted, codec: str, repeat: bool, dest: str) -> Scene:
    """The scene's packets as they are, from the keyframe before it on. NotAdded where
    they cannot be told apart."""
    zero = _clock_start(wanted.path)
    first = float(wanted.times[wanted.first]) + zero
    last = float(wanted.times[wanted.end - 1]) + zero
    packets = _packets(wanted.path, first, last)
    if not packets:
        raise NotAdded("no keyframe was found before it")
    key = packets[0].at
    until = _complete(packets, last)
    # What is stored behind the keyframe and shown before it needs what came earlier.
    kept = sorted(one.at for one in packets[:until + 1] if one.at >= key - 0.0005)
    # The read may begin a keyframe earlier; the second filter counts what the first left.
    filters = ["noise=drop='lt(pts*tb,%.4f)'" % (key - 0.0005),
               "noise=drop='gte(n,%d)'" % len(kept)]
    filters += [_REPEATED[codec]] if repeat else []
    _run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-copyts", "-ss",
          "%.3f" % max(0.0, key - zero), "-t", "%.3f" % (kept[-1] - key + _BACK),
          "-i", wanted.path, "-map", "0:v:0", "-c", "copy",
          "-bsf:v", ",".join(filters), "-avoid_negative_ts", "make_zero", dest],
         "its picture could not be copied")
    if len(_shown_at(dest)) != len(kept):
        raise NotAdded("its picture could not be copied")
    return Scene(dest, sum(at < first - 0.0005 for at in kept),
                 wanted.end - wanted.first, "")


# What an untagged SDR scene is taken to be: the standing of SDR pictures, Rec.709.
# zimg plans no conversion out of a colorspace it is not told, so without these words
# a rip whose picture carries no tags could not be encoded into an HDR film at all.
_SDR_WORDS = (("space", "colorspace"), ("primaries", "color_primaries"),
              ("transfer", "color_trc"))


def _tagged(scene: Look) -> str:
    """The ``setparams`` forcing whatever the scene does not say of its color onto
    Rec.709; "" where it says all of it, or is an HDR picture, whose missing words are
    not guessed at."""
    if scene.hdr:
        return ""
    missing = [word for attr, word in _SDR_WORDS if not getattr(scene, attr)]
    if not missing:
        return ""
    return "setparams=%s," % ":".join("%s=bt709" % word for word in missing)


def _light(film: Look, scene: Look) -> str:
    """The filters that bring a scene to the film's dynamic range; "" where it has it.
    An SDR scene is shown as bright as SDR is, without highlights made up for it."""
    if film.hdr == scene.hdr and (not film.hdr or film.transfer == scene.transfer):
        return ""
    if film.hdr:
        return (_tagged(scene)
                + "zscale=t=linear:npl=%d,format=gbrpf32le,zscale=p=bt2020:t=%s:m=bt2020nc:"
                  "r=tv:npl=%d," % (_WHITE, film.transfer, _WHITE))
    return ("zscale=t=linear:npl=%d,format=gbrpf32le,zscale=p=bt709,"
            "tonemap=mobius,zscale=t=bt709:m=bt709:r=tv," % _WHITE)


def _fitted(film: Look, scene: Look, bars: tuple[str, str]) -> str:
    """The filters that lay a scene into the film's frame, by the pictures without the
    ``bars`` of the two, as crops."""
    if differences(film._replace(pixels="", codec="", transfer=""),
                   scene._replace(pixels="", codec="", transfer="")) == [] \
            and bars[0] == bars[1]:
        return ""
    width, height = film.width, film.height
    if bars[0]:
        width, height = (int(one) for one in bars[0].split(":")[:2])
    wide, _colon, high = film.pixel.partition(":")
    pixel = int(wide) / int(high)
    return ("%sscale=iw*sar:ih,setsar=1,"
            "scale=w='trunc(min(%d,%d*dar/%.6f)/2)*2':h='trunc(min(%d,%d*%.6f/dar)/2)*2'"
            ":flags=lanczos,pad=%d:%d:-1:-1:black,setsar=%s," % (
                "crop=%s," % bars[1] if bars[1] else "", width, height, pixel,
                height, width, pixel, film.width, film.height, film.pixel.replace(":", "/")))


def _encoded(wanted: Wanted, film: Look, scene: Look, bars: tuple[str, str], why: str,
             dest: str) -> Scene:
    """The scene encoded as the ``film`` is, its frames alone."""
    coder = CODECS.get(film.codec)
    if coder is None:
        raise NotAdded("nothing here encodes %s" % (film.codec or "its codec"))
    start = cutmap._middle_step(wanted.times) / 2
    colors = [word for name, value in (
        ("-color_trc", film.transfer), ("-color_primaries", film.primaries),
        ("-colorspace", film.space)) if value for word in (name, value)]
    count = wanted.end - wanted.first
    source = ("-ss", "%.4f" % max(0.0, float(wanted.times[wanted.first]) - start),
              "-i", wanted.path, "-map", "0:v:0", "-frames:v", str(count))
    filters = "%s%sformat=%s,setpts=PTS-STARTPTS" % (
        _light(film, scene), _fitted(film, scene, bars), film.pixels)
    _run(["ffmpeg", "-nostdin", "-v", "error", "-y", *source, "-vf", filters,
          "-fps_mode", "passthrough", *coder, *colors, dest],
         "its picture could not be encoded")
    if len(_shown_at(dest)) != count:
        raise NotAdded("its picture could not be encoded frame for frame")
    return Scene(dest, 0, count,
                 why + ("; picture carries no color tags, read as bt709"
                        if film.hdr and _tagged(scene) else ""), source, filters)


def encoded_wrong(picture: Picture, made: cutmap.Film) -> str:
    """Whether the scenes that were encoded are not in the finished file, read as
    ``made``, as they were to be: their source is put through the same filters again and
    held against them frame for frame. "" where all are. A likeness to the source itself
    would say nothing, as another dynamic range has other brightnesses."""
    import numpy as np

    crop = cutmap._shape(made.path).crop
    small = "%sscale=%d:%d:flags=area,format=gray" % (
        "crop=%s," % crop if crop else "", cutmap.WIDTH, cutmap.HEIGHT)
    for (first, end), scene in zip(picture.places, picture.scenes, strict=True):
        if not scene.why:
            continue
        done = subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", *scene.source, "-vf",
             scene.filters + "," + small, "-fps_mode", "passthrough", "-f", "rawvideo", "-"],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        size = cutmap.WIDTH * cutmap.HEIGHT
        meant = np.frombuffer(done.stdout[:len(done.stdout) // size * size],
                              np.uint8).reshape(-1, size)
        there = made.frames[first:end]
        if len(meant) != len(there):
            return "a scene encoded anew has %d frames, not %d" % (len(there), len(meant))
        apart = np.abs(there.astype(np.int16) - meant).mean(1) > _ALIKE
        if cutmap._longest_run(apart) >= min(cutmap.SWAPPED, len(apart)):
            return "%d frames of a scene encoded anew are not its own" % int(apart.sum())
    return ""


# --- the picture ------------------------------------------------------------------------


def _joined(film: str, codec: str, repeat: bool, scenes: Sequence[Scene], folder: str
            ) -> Picture:
    """The film's picture and the ``scenes`` in one video track."""
    dest = os.path.join(folder, "picture.mkv")
    first = film
    if repeat:
        first = os.path.join(folder, "film-headers.mkv")
        _run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-copyts", "-i", film, "-map",
              "0:v:0", "-c", "copy", "-bsf:v", _REPEATED[codec], first],
             "the film's headers could not be repeated")
    alone = ["--no-audio", "--no-subtitles", "--no-chapters", "--no-attachments",
             "--no-global-tags", "--no-track-tags"]
    argv = ["mkvmerge", "-q", "-o", dest, *alone, first]
    for scene in scenes:
        argv += [*alone, "+" + scene.file]
    _run(argv, "the scenes could not be joined to the film")
    if repeat:
        os.remove(first)
    times = _shown_at(dest)
    at = len(times) - sum(len(_shown_at(scene.file)) for scene in scenes)
    if at != len(_shown_at(film)):
        raise NotAdded("the joined picture does not have every frame")
    places = []
    for scene in scenes:
        places.append((at + scene.lead, at + scene.lead + scene.frames))
        at += len(_shown_at(scene.file))
    return Picture(dest, times, tuple(places), tuple(scenes))


def _grey(argv: Sequence[str]) -> Any:
    import numpy as np

    done = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", *argv, "-map", "0:v:0", "-vf",
         "scale=32:18:flags=area,format=gray", "-fps_mode", "passthrough",
         "-f", "rawvideo", "-"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL)
    return np.frombuffer(done.stdout[:len(done.stdout) // 576 * 576],
                         np.uint8).reshape(-1, 576).astype(np.int16)


def _piece_of(picture: Picture, first: int, end: int, dest: str) -> int:
    """Frames ``first`` to ``end`` of the joined picture copied to ``dest``, from the
    keyframe before them; how many frames that is."""
    zero = _clock_start(picture.path)
    wanted = Wanted(picture.path, first, end, picture.times - zero)
    scene = _copied(wanted, "", False, dest)
    return len(_shown_at(scene.file))


def plays_on(picture: Picture, scene: int, frame: int, folder: str) -> bool:
    """Whether the film decodes rightly from ``frame`` on when the decoder comes from
    the added ``scene``, as it does in a player that goes on in the film there."""
    import numpy as np

    start, stop = picture.places[scene]
    end = min(frame + _BEHIND, picture.places[0][0] - picture.scenes[0].lead)
    if end <= frame:
        return True
    before = os.path.join(folder, "before.mkv")
    after = os.path.join(folder, "after.mkv")
    listed = os.path.join(folder, "join.txt")
    try:
        _piece_of(picture, max(start, stop - 2), stop, before)
        count = _piece_of(picture, frame, end, after)
    except NotAdded:
        return False
    with open(listed, "w", encoding="utf-8") as out:
        out.write("ffconcat version 1.0\nfile before.mkv\nfile after.mkv\n")
    alone = _grey(["-i", after])
    crossed = _grey(["-f", "concat", "-safe", "0", "-i", listed])
    for path in (before, after, listed):
        os.remove(path)
    if len(alone) != count or len(crossed) < count:
        return False
    # A player empties the decoder when it leaves the scene. Here the last frames of the
    # scene can still come out between the first ones behind it.
    behind = min(count, end - frame) - _SETTLED
    return behind <= 0 or bool(
        np.abs(alone[-behind:] - crossed[-behind:]).mean(1).max() <= _ALIKE)


def add(film: str, wanted: Sequence[Wanted], returns: Sequence[int | None],
        folder: str, bars=None) -> Picture:
    """The picture of ``film`` with the ``wanted`` scenes behind it, made in ``folder``.
    ``returns`` says for each scene at which frame of the film its cut goes on after it,
    None where it ends there. ``bars`` gives the crop that takes the black bars off a
    file's picture, "" for none. NotAdded where no way gives a picture that plays."""
    mine = look(film)
    looks = {one.path: look(one.path) for one in wanted}
    bars = bars or (lambda path: cutmap._shape(path).crop)

    def why(path: str) -> str:
        found = differences(mine, looks[path])
        return " and ".join(found) + (" differ" if len(found) > 1 else " differs") \
            if found else ""

    def made(encode_all: str) -> Picture:
        scenes, repeat = [], False
        for number, one in enumerate(wanted):
            dest = os.path.join(folder, "scene%d.mkv" % number)
            theirs = looks[one.path]
            reason = why(one.path) or encode_all
            if not reason:
                again = theirs.headers != mine.headers and mine.codec in _REPEATED
                try:
                    scenes.append(_copied(one, mine.codec, again, dest))
                    repeat = repeat or again
                    continue
                except NotAdded as said:
                    reason = str(said)
            shapes = ("", "") if theirs[1:3] == mine[1:3] else (bars(film), bars(one.path))
            scenes.append(_encoded(one, mine, theirs, shapes, reason, dest))
        # x264's scenes leave the film's headers standing; the others replace them.
        repeat = repeat or (mine.codec == "hevc" and any(scene.why for scene in scenes))
        picture = _joined(film, mine.codec, repeat, scenes, folder)
        for number, frame in enumerate(returns):
            if frame is not None and not plays_on(picture, number, frame, folder):
                raise NotAdded("the film does not play on after it")
        return picture

    try:
        return made("")
    except NotAdded:
        if all(why(one.path) for one in wanted):
            raise
    return made("a copy of it does not play")
