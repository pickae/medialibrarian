"""Joining pieces of sound into one track that a player plays without a break.

A player that meets another format, layout or sample rate in the middle of a
track restarts its decoder or its sound output, or plays the rest wrongly. So
the pieces are given one format and one layout first, and as little as
possible is encoded for it:

1. pieces that are alike are copied;
2. Opus of fewer channels is widened, which leaves every sample as it was
   (:mod:`medialib.lib.opuswiden`);
3. where only pieces that may be encoded differ, those are encoded in the
   format of the rest;
4. otherwise the whole track becomes Opus, and what already is Opus is still
   copied or widened. FLAC stays FLAC.

:func:`plan` decides, :func:`build` makes the track, :func:`verify` listens
to it.

A copied piece can only start and end where a packet does. How far the track
is off by then is carried along, so that no piece starts more than half a
packet from its place however many came before it.
"""

from __future__ import annotations

import array
import bisect
import os
import subprocess
import tempfile
from collections.abc import Callable, Iterator, Sequence
from typing import NamedTuple

from medialib.lib import (
    bitrates,
    channellayout,
    coverseek,
    formatting,
    mediaprobe,
    oggopus,
    opuswiden,
    toolcapture,
)

__all__ = ["COPY", "ENCODE", "WIDEN", "NotJoined", "Piece", "Plan", "Step",
           "build", "piece", "plan", "verify"]

COPY, WIDEN, ENCODE = "copy", "widen", "encode"


class NotJoined(Exception):
    """Why a track could not be made."""


class Piece(NamedTuple):
    """A stretch of one audio track of a file."""

    path: str
    # Which of the file's audio tracks, counted from 0.
    track: int
    codec: str
    profile: str
    channels: int
    layout: str
    rate: int
    # In seconds, on the file's own clock.
    start: float
    end: float
    kbits: int = 0
    bits: int = 0
    # Whether it may be encoded in the format of the others: padding, or the
    # odd file of a book.
    loose: bool = False

    @property
    def seconds(self) -> float:
        return self.end - self.start


class Step(NamedTuple):
    """What is done with one piece."""

    piece: Piece
    way: str


class Plan(NamedTuple):
    """The format of the track, and what is done with each piece for it."""

    codec: str
    channels: int
    layout: str
    rate: int
    steps: tuple[Step, ...]


class _Format(NamedTuple):
    """A format whose packets can be joined end to end."""

    encoder: str
    # The most channels ffmpeg's encoder makes.
    channels: int
    rates: tuple[int, ...]
    # The samples of silence its encoder puts in front.
    delay: int
    # ffmpeg's name for its bare packets, to write and to read.
    muxer: str
    # kbit/s a channel, where the pieces beside it do not say.
    kbits: int
    options: tuple[str, ...] = ()


_MPEG_RATES = (16000, 22050, 24000, 32000, 44100, 48000)
_DOLBY_RATES = (32000, 44100, 48000)
_FORMATS = {
    "ac3": _Format("ac3", 6, _DOLBY_RATES, 256, "ac3", 96),
    "eac3": _Format("eac3", 6, _DOLBY_RATES, 256, "eac3", 96),
    "aac": _Format("aac", 6, (*_MPEG_RATES, 96000), 1024, "adts", 64),
    # Each packet of its own, so that it can follow another file's.
    "mp3": _Format("libmp3lame", 2, _MPEG_RATES, 1105, "mp3", 80,
                   ("-reservoir", "0", "-write_xing", "0", "-id3v2_version",
                    "0")),
}
_DOLBY = {"ac3", "eac3"}
_OPUS_RATE = 48000
_OPUS_DELAY = 312

# What is decoded before a cut that lies inside a sound, so that the decoder
# or encoder has settled when it comes to it (RFC 7845 asks for 80 ms).
_RUN_IN = 0.08
# The clocks of Matroska count in milliseconds.
_JITTER = 0.0011


# Formats that come without a container, whose length ffprobe may only have
# guessed from the bitrate.
_BARE = {"aac", "mp3"}


def _last_packet_end(path: str, track: int) -> float:
    last = mediaprobe.output(
        path, "-select_streams", "a:%d" % track, "-show_entries",
        "packet=pts_time,duration_time", "-of", "csv=p=0").split()[-1:]
    return sum(formatting.awk_number(value)
               for one in last for value in one.split(",")[:2])


def piece(path: str, track: int = 0, start: float | None = None,
          end: float | None = None, loose: bool = False) -> Piece:
    """The stretch from ``start`` to ``end`` of a file's audio track, or all
    of it. NotJoined where ffprobe finds no such track."""
    found = mediaprobe.document(
        path, "-select_streams", "a:%d" % track, "-show_entries",
        "stream=codec_name,profile,channels,channel_layout,sample_rate,"
        "start_time,duration,bit_rate,bits_per_raw_sample,bits_per_sample:"
        "format=start_time,duration,bit_rate")
    streams = found.get("streams") or []
    if not streams or not streams[0].get("channels"):
        raise NotJoined("%s has no audio track %d" % (path, track))
    about, whole = streams[0], found.get("format") or {}

    def number(name: str, *places: dict) -> float:
        for place in places or (about,):
            if value := formatting.awk_number(str(place.get(name) or "")):
                return value
        return 0.0

    first = number("start_time")
    if start is None:
        start = first
    if end is None:
        end = (first + number("duration") if number("duration")
               else number("start_time", whole) + number("duration", whole))
        if str(about.get("codec_name")) in _BARE:
            counted = _last_packet_end(path, track)
            if abs(counted - end) > 0.1 and counted:
                end = counted
    if end <= start:
        raise NotJoined("%s: nothing between %.3f and %.3f s"
                        % (path, start, end))
    return Piece(
        path, track, str(about.get("codec_name") or ""),
        str(about.get("profile") or ""), int(about["channels"]),
        str(about.get("channel_layout") or ""), int(number("sample_rate")),
        start, end, round(number("bit_rate") / 1000),
        int(number("bits_per_raw_sample") or number("bits_per_sample")),
        loose)


def _is_flac(one: Piece) -> bool:
    """Whether FLAC holds it as it is."""
    return one.codec in ("flac", "alac") or one.codec.startswith("pcm_s")


def _alike(pieces: Sequence[Piece]) -> bool:
    """Whether the packets of all of them can follow each other as they are.
    AC-3 can stand in an E-AC-3 track."""
    codecs = {one.codec for one in pieces}
    if codecs <= _DOLBY:
        profiles = {""}
    else:
        profiles = {one.profile for one in pieces}
    layouts = {channellayout.settled(one.channels, one.layout)
               for one in pieces}
    counts = {one.channels for one in pieces}
    return ((len(codecs) == 1 or codecs == _DOLBY) and len(profiles) == 1
            and len(layouts) == len(counts) == 1
            and len({one.rate for one in pieces}) == 1)


def plan(pieces: Sequence[Piece]) -> Plan:
    """The format of a track made of ``pieces``, in the order they play, and
    what is done with each."""
    if not pieces:
        raise NotJoined("nothing to join")
    first = pieces[0]
    if _alike(pieces) and (first.codec in _FORMATS or first.codec == "opus"):
        return Plan(
            "eac3" if any(one.codec == "eac3" for one in pieces)
            else first.codec, first.channels, first.layout, first.rate,
            tuple(Step(one, COPY) for one in pieces))

    channels = channellayout.common(
        (one.channels, one.layout) for one in pieces)
    layout = channellayout.NATIVE[channels]
    kept = [one for one in pieces if not one.loose] or list(pieces)
    if all(_is_flac(one) for one in kept):
        # The track itself comes out as it was; only padding is resampled.
        return Plan("flac", channels, layout, max(one.rate for one in kept),
                    tuple(Step(one, ENCODE) for one in pieces))

    codec = "eac3" if any(one.codec == "eac3" for one in kept) \
        else kept[0].codec
    form = _FORMATS.get(codec)
    if (form is not None and _alike(kept)
            and channels == kept[0].channels <= form.channels
            and kept[0].rate in form.rates
            and (codec != "aac" or kept[0].profile == "LC")):
        return Plan(codec, channels, layout, kept[0].rate, tuple(
            Step(one, COPY if _alike([*kept, one]) and one.codec in
                 (_DOLBY if codec == "eac3" else {codec}) else ENCODE)
            for one in pieces))

    return Plan("opus", channels, layout, _OPUS_RATE, tuple(
        Step(one, ENCODE if one.codec != "opus" else
             COPY if one.channels == channels else WIDEN) for one in pieces))


class _Packets(NamedTuple):
    """The packets of one piece's track."""

    # When each starts, in seconds on the clock of the piece's file.
    times: list[float]
    # How long each plays, in samples of the track.
    samples: list[int]
    data: Callable[[int], bytes]
    # Opus only: the header they came with.
    head: opuswiden.Head | None = None


def _run(argv: Sequence[str], what: str) -> None:
    result = toolcapture.run(
        ["ffmpeg", "-nostdin", "-hide_banner", *toolcapture.ffmpeg_loglevel(),
         "-y", *argv], tool="ffmpeg", report=False)
    if not result.ok:
        toolcapture.report_failure(result)
        raise NotJoined("%s: %s" % (what, result.failure))


def _packet_samples(codec: str, rate: int, seconds: float) -> int:
    if codec == "mp3":
        return 1152 if rate >= 32000 else 576
    if codec == "aac":
        return 1024
    if codec == "eac3" and seconds:
        return max(1, min(6, round(seconds * rate / 256))) * 256
    return 1536


def _read_packets(one: Piece, scratch: str) -> _Packets:
    """The packets of a whole track, copied out of its file."""
    times, seconds, sizes = [], [], []
    for line in mediaprobe.output(
            one.path, "-select_streams", "a:%d" % one.track, "-show_entries",
            "packet=pts_time,duration_time,size", "-of",
            "csv=p=0").splitlines():
        when, length, size = (line.split(",") + ["", ""])[:3]
        if not size.isdigit():
            raise NotJoined("%s: ffprobe does not say how long its packets "
                            "are" % one.path)
        if size == "0":
            # Some ffmpeg releases end a copy of Opus with an empty packet.
            continue
        times.append(formatting.awk_number(when))
        seconds.append(formatting.awk_number(length))
        sizes.append(int(size))
    source = ["-i", one.path, "-map", "0:a:%d" % one.track, "-c", "copy",
              "-map_metadata", "-1"]
    if one.codec == "opus":
        copied = os.path.join(scratch, "packets.opus")
        _run([*source, "-f", "ogg", copied], one.path)
        with open(copied, "rb") as handle:
            head, _tags, *audio = oggopus.packets(handle)
        os.remove(copied)
        audio = [packet for packet in audio if packet]
        if len(audio) != len(times):
            raise NotJoined("%s: %d packets came out of %d"
                            % (one.path, len(audio), len(times)))
        return _Packets(times, [opuswiden.packet_samples(packet)
                                for packet in audio],
                        audio.__getitem__, opuswiden.parse_head(head))

    copied = os.path.join(scratch, "packets.raw")
    framed = one.codec == "aac"
    _run([*source, "-f", "adts" if framed else "data", copied], one.path)
    with open(copied, "rb") as handle:
        body = handle.read()
    os.remove(copied)
    # An AAC packet out of an MP4 or Matroska file gets seven bytes in front;
    # one out of a bare .aac file has them already.
    header = 7 if framed and len(body) == sum(sizes) + 7 * len(sizes) else 0
    starts = [0]
    for taken in sizes:
        starts.append(starts[-1] + taken + header)
    if starts[-1] != len(body):
        raise NotJoined("%s: its packets do not add up" % one.path)
    return _Packets(times, [_packet_samples(one.codec, one.rate, length)
                            for length in seconds],
                    lambda at: body[starts[at]:starts[at + 1]])


def _decoding(one: Piece, rate: int, target: int, before: float,
              samples: int) -> tuple[list[str], str]:
    """The ffmpeg input that decodes a piece from ``before`` seconds in front
    of it, and the filters that make it ``samples`` long in the track's rate
    and layout - silent where the file has nothing."""
    first = formatting.awk_number(
        mediaprobe.value(one.path, "format=start_time"))
    # ffmpeg counts -ss from the file's own start.
    wanted = one.start - before - first
    seek = max(0.0, wanted)
    filters = ["aresample=%d:async=1:first_pts=0" % rate,
               channellayout.fitting(one.channels, one.layout, target)]
    if wanted < 0:
        filters.append("adelay=%dS:all=1" % round(-wanted * rate))
    # Nothing of the file past the piece's own end.
    ends = round((before + one.seconds) * rate)
    if ends < samples:
        filters.append("atrim=end_sample=%d" % ends)
    filters += ["apad=whole_len=%d" % samples,
                "atrim=end_sample=%d" % samples]
    return ([*coverseek.input_options(one.path, seek),
             "-ss", "%.6f" % seek, "-i", one.path], ",".join(filters))


def _bitrate(made: Plan) -> list[str]:
    if made.codec == "opus":
        return ["-b:a", "%sk" % bitrates.audio_bitrate(str(made.channels),
                                                       "normal")]
    copied = [step.piece.kbits for step in made.steps
              if step.way == COPY and step.piece.codec == made.codec
              and step.piece.kbits]
    return ["-b:a", "%dk" % (max(copied) if copied else
                             _FORMATS[made.codec].kbits * made.channels)]


def _encode_packets(one: Piece, made: Plan, late: float,
                    scratch: str) -> _Packets:
    """A piece encoded as packets, one of which starts exactly ``late``
    seconds into it."""
    form = _FORMATS.get(made.codec)
    delay = form.delay if form else _OPUS_DELAY
    size = (960 if form is None
            else _packet_samples(made.codec, made.rate, 0))
    before = round(_RUN_IN * made.rate)
    before += -(before + round(late * made.rate) + delay) % size
    lead = before / made.rate
    samples = before + round(one.seconds * made.rate) + 4 * size
    source, filters = _decoding(one, made.rate, made.channels, lead, samples)
    path = os.path.join(scratch, "encoded.mka")
    _run([*source, "-map", "0:a:%d" % one.track, "-af", filters, "-c:a",
          form.encoder if form else "libopus", *_bitrate(made),
          *(form.options if form else ()), "-f", "matroska", path], one.path)
    encoded = piece(path)._replace(codec=made.codec, rate=made.rate)
    found = _read_packets(encoded, scratch)
    os.remove(path)
    # Counted rather than read: Matroska rounds, and not every encoder's
    # delay is written down in it.
    times, at = [], -delay
    for length in found.samples:
        times.append(one.start - lead + at / made.rate)
        at += length
    return found._replace(times=times)


def _chosen(found: _Packets, one: Piece, late: float, until: float,
            rate: int) -> Iterator[tuple[int | None, int]]:
    """Which packets of a piece the track takes, each with its samples, and
    None for a stretch the file has nothing for. The track stands ``late``
    seconds after the piece's place, and goes on to ``until`` seconds after
    its start."""
    times, sizes = found.times, found.samples
    if not times:
        return
    at = bisect.bisect_left(times, one.start + late)
    if at == len(times) or (
            at and one.start + late - times[at - 1] < times[at]
            - one.start - late):
        at -= 1
    here = late
    size = sizes[at]
    while here + size / rate / 2 <= until:
        wanted = one.start + here
        near = size / rate / 2 + _JITTER
        while at < len(times) and times[at] < wanted - near:
            at += 1
        if at < len(times) and times[at] <= wanted + near:
            size = sizes[at]
            yield at, size
            at += 1
        else:
            yield None, size
        here += size / rate


def build(made: Plan, dest: str, scratch: str) -> None:
    """The track as ``dest``, in the container its name asks for. What is made
    on the way goes under ``scratch``. NotJoined where it could not be."""
    with tempfile.TemporaryDirectory(prefix="stitch.", dir=scratch) as room:
        if all(step.way == ENCODE for step in made.steps):
            _build_encoded(made, dest)
        elif made.codec == "opus":
            _build_opus(made, dest, room)
        else:
            _build_packets(made, dest, room)


def _build_encoded(made: Plan, dest: str) -> None:
    """Everything decoded, joined and encoded once: exact to the sample."""
    inputs: list[str] = []
    graph = []
    place = 0.0
    for number, step in enumerate(made.steps):
        after = place + step.piece.seconds
        source, filters = _decoding(
            step.piece, made.rate, made.channels, 0,
            round(after * made.rate) - round(place * made.rate))
        if made.codec == "flac":
            filters += ",aformat=sample_fmts=%s" % (
                "s32" if any(other.piece.bits > 16 and _is_flac(other.piece)
                             for other in made.steps) else "s16")
        inputs += source
        graph.append("[%d:a:%d]%s[p%d]" % (number, step.piece.track, filters,
                                           number))
        place = after
    graph.append("%sconcat=n=%d:v=0:a=1[out]" % (
        "".join("[p%d]" % number for number in range(len(made.steps))),
        len(made.steps)))
    form = _FORMATS.get(made.codec)
    encoder = (["flac"] if made.codec == "flac" else
               [form.encoder if form else "libopus", *_bitrate(made)])
    _run([*inputs, "-filter_complex", ";".join(graph), "-map", "[out]",
          "-map_metadata", "-1", "-c:a", *encoder, dest], dest)


def _build_opus(made: Plan, dest: str, room: str) -> None:
    target: opuswiden.Head | None = None
    audio: list[tuple[bytes, int]] = []
    # Where the track stands, in samples after its start.
    here = 0
    place = 0.0
    gains = set()
    read: dict[tuple[str, int], _Packets] = {}
    copies: dict[int, _Packets] = {}
    for number, step in enumerate(made.steps):
        if step.way == ENCODE:
            gains.add(0)
            continue
        key = (step.piece.path, step.piece.track)
        if key not in read:
            read[key] = _read_packets(step.piece, room)
        copies[number] = read[key]
        head = read[key].head
        assert head is not None
        gains.add(head.gain)
        if target is None and step.way == COPY:
            target = head
    gain = gains.pop() if len(gains) == 1 else 0
    if target is None:
        target = opuswiden.head_for(made.channels)

    for number, step in enumerate(made.steps):
        one = step.piece
        found, widen = copies.get(number), None
        if found is not None and found.head is not None:
            widen = (opuswiden.widener(found.head, target)
                     if found.head.gain == gain else None)
        if number == 0:
            # What the player drops: enough for the decoder to settle.
            run_in = _OPUS_DELAY
            if widen is not None and found is not None:
                first = max(0, bisect.bisect_right(
                    found.times, one.start - _RUN_IN + _JITTER) - 1)
                run_in = max(0, round((one.start - found.times[first])
                                      * _OPUS_RATE))
            here = -run_in
            skip = run_in
        until = place + one.seconds
        late = here / _OPUS_RATE - place

        def packets_of(found: _Packets, widen: Callable[[bytes], bytes],
                       one: Piece = one, late: float = late
                       ) -> list[tuple[bytes, int]]:
            assert target is not None
            return [(widen(found.data(at)) if at is not None
                     else opuswiden.silence(target, size), size)
                    for at, size in _chosen(found, one, late, one.seconds,
                                            _OPUS_RATE)]

        taken = None
        if widen is not None and found is not None:
            try:
                taken = packets_of(found, widen)
            except opuswiden.BadPacket:
                taken = None
        if taken is None:
            encoded = _encode_packets(one, made, late, room)
            assert encoded.head is not None
            widen = opuswiden.widener(encoded.head, target)
            if widen is None or gain:
                raise NotJoined("%s: its channels are bundled in a way that "
                                "nothing encoded can follow" % one.path)
            taken = packets_of(encoded, widen)
        audio += taken
        here += sum(size for _, size in taken)
        place = until

    joined = os.path.join(room, "joined.opus")
    with open(joined, "wb") as handle:
        oggopus.write(
            handle, target._replace(skip=skip, gain=gain).packed(),
            b"OpusTags" + b"\x08\0\0\0medialib" + b"\0\0\0\0", audio,
            end=skip + min(here, round(place * _OPUS_RATE)))
    _run(["-i", joined, "-c", "copy", "-map_metadata", "-1", dest], dest)


def _build_packets(made: Plan, dest: str, room: str) -> None:
    here = 0
    place = 0.0
    form = _FORMATS[made.codec]
    joined = os.path.join(room, "joined." + form.muxer)
    silent: _Packets | None = None
    read: dict[tuple[str, int], _Packets] = {}
    with open(joined, "wb") as handle:
        for step in made.steps:
            one = step.piece
            late = here / made.rate - place
            if step.way == COPY:
                key = (one.path, one.track)
                if key not in read:
                    read[key] = _read_packets(one, room)
                found = read[key]
            else:
                found = _encode_packets(one, made, late, room)
            for at, size in _chosen(found, one, late, one.seconds, made.rate):
                if at is not None:
                    handle.write(found.data(at))
                else:
                    if silent is None:
                        silent = _silent_packets(made, room)
                    handle.write(silent.data(3))
                here += size
            place += one.seconds
    reader = "aac" if form.muxer == "adts" else form.muxer
    _run(["-f", reader, "-i", joined, "-c", "copy", "-map_metadata", "-1",
          dest], dest)


def _silent_packets(made: Plan, room: str) -> _Packets:
    """Some silence in the track's own format."""
    form = _FORMATS[made.codec]
    path = os.path.join(room, "silence.mka")
    _run(["-f", "lavfi", "-i", "anullsrc=cl=%s:r=%d" % (made.layout,
                                                       made.rate),
          "-t", "0.5", "-c:a", form.encoder, *_bitrate(made), *form.options,
          path], "silence")
    return _read_packets(piece(path), room)


# How the joins are listened to: this much of the sound at this rate, looked
# for this far to either side.
_LISTEN_RATE = 4000
_LISTEN_SECONDS = 0.5
_LISTEN_REACH = 0.1
# Quieter than this, there is nothing to compare.
_QUIET = 60.0


def _heard(path: str, track: int, start: float, seconds: float) -> array.array:
    first = formatting.awk_number(mediaprobe.value(path, "format=start_time"))
    skipped = max(0.0, start - first)
    try:
        raw = subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error",
             *coverseek.input_options(path, skipped), "-ss", "%.6f" % skipped,
             "-i", path, "-map", "0:a:%d" % track, "-af",
             "aresample=%d:async=1:first_pts=0" % _LISTEN_RATE, "-ac", "1",
             "-t", "%.6f" % seconds, "-f", "s16le", "-"],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, check=False).stdout
    except OSError:
        raw = b""
    return array.array("h", raw[:len(raw) // 2 * 2])


def _offset(source: array.array, joined: array.array) -> float | None:
    """How many seconds later the ``source`` sound comes in ``joined`` than it
    should, which holds :data:`_LISTEN_REACH` more on either side. None where
    it is not in there, nan where it is too quiet to tell."""
    count = len(source)
    if not count or (sum(v * v for v in source) / count) ** 0.5 < _QUIET:
        return float("nan")
    energy = sum(value * value for value in source) ** 0.5
    scores = []
    for lag in range(len(joined) - count + 1):
        window = joined[lag:lag + count]
        size = sum(value * value for value in window) ** 0.5
        scores.append(sum(map(int.__mul__, source, window)) / (energy * size)
                      if size else 0.0)
    best = max(scores, default=0.0)
    if best < 0.7:
        return None
    middle = round(_LISTEN_REACH * _LISTEN_RATE)
    return min((lag - middle for lag, score in enumerate(scores)
                if score > best - 0.005), key=abs) / _LISTEN_RATE


def verify(made: Plan, path: str) -> list[str]:
    """What is wrong with the track at ``path``: its format, its length, holes
    in it, and pieces that are not where they belong. Nothing, for a good
    one."""
    try:
        whole = piece(path)
    except NotJoined as error:
        return [str(error)]
    wrong = []
    layout = channellayout.settled(whole.channels, whole.layout)
    if (whole.codec, layout) != (
            made.codec, channellayout.settled(made.channels, made.layout)):
        wrong.append("it is %s %s, not %s %s" % (
            whole.codec, whole.layout, made.codec, made.layout))
    times = []
    for line in mediaprobe.output(
            path, "-select_streams", "a:0", "-show_entries",
            "packet=pts_time,duration_time", "-of", "csv=p=0").splitlines():
        when, lasting = (line.split(",") + [""])[:2]
        times.append((formatting.awk_number(when),
                      formatting.awk_number(lasting)))
    for (at, length), (after, _) in zip(times, times[1:], strict=False):
        # ffmpeg 8.0 does not say how long the first packet is.
        if length and abs(at + length - after) > 0.003:
            wrong.append("a hole of %.3f s at %.3f s"
                         % (after - at - length, at + length))
    wanted = sum(step.piece.seconds for step in made.steps)
    if times and abs(times[-1][0] + times[-1][1] - wanted) > 0.1:
        wrong.append("it ends at %.3f s, not %.3f s"
                     % (times[-1][0] + times[-1][1], wanted))

    place = 0.0
    for step in made.steps:
        one = step.piece
        # Past what the join itself may cost, and where there is a sound. A decoder that
        # has just begun can give another one, so a single place says nothing.
        nowhere = False
        for into in (0.1, one.seconds / 2, one.seconds * 0.9):
            if into < _LISTEN_REACH or \
                    into + _LISTEN_SECONDS + _LISTEN_REACH > one.seconds:
                continue
            off = _offset(
                _heard(one.path, one.track, one.start + into,
                       _LISTEN_SECONDS),
                _heard(path, 0, place + into - _LISTEN_REACH,
                       _LISTEN_SECONDS + 2 * _LISTEN_REACH))
            if off is None:
                nowhere = True
                continue
            if off != off:
                continue
            nowhere = False
            if abs(off) > 0.025:
                wrong.append("the piece at %.3f s is %.0f ms off"
                             % (place, off * 1000))
            break
        if nowhere:
            wrong.append("the piece at %.3f s is not in its place" % place)
        place += one.seconds
    return wrong
