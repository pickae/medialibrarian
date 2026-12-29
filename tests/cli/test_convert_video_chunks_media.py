"""Tier D for the chunked video pass: every source frame is encoded exactly once.

The chunks are cut by time and re-joined with a stream copy, so a frame both
sides of a seam claim is encoded twice and the joined video runs long - by one
frame per seam, which puts the sound a frame further out of step at each one and
makes a frame-exact consumer such as HDR10+ reinjection refuse the file.

Which frames a cut selects is ffmpeg's decision, not this code's, so it can
only be pinned against real video. The late-starting source is the case that
first showed it: an AAC track's priming leaves the video starting a few
milliseconds after the container does, and a -t measured from the chunk's first
frame then reaches past the cut. The 25 fps source puts a frame EXACTLY on every
cut, which is where the two ends of a seam must agree on which side it falls.

The frames' TIMES are compared with the source's as they are, not relative to
the first frame: the sound is muxed against the source's times, so a picture
that is early throughout is as wrong as one that drifts.
"""

import os
import re
import shutil
import subprocess
import sys

import pytest

from medialib.cli import convert_video as rules
from medialib.cli import convert_video_encode as encode
from medialib.cli import convert_video_run as run_module
from medialib.cli import convert_video_source as videosource
from medialib.lib import editionchapters, scenecuts, segments
from tests import multicut

pytestmark = [
    pytest.mark.media,
    pytest.mark.skipif(shutil.which("ffmpeg") is None
                       or shutil.which("ffprobe") is None,
                       reason="tier D needs a real ffmpeg and ffprobe"),
]


def _run(argv):
    return subprocess.run(argv, check=True, capture_output=True, text=True,
                          stdin=subprocess.DEVNULL).stdout


def _start_late(path, seconds):
    """The video of <path> moved <seconds> after its sound. How far an encoder
    leaves it behind its priming differs between ffmpeg versions."""
    late = path.with_name("late.mkv")
    _run(["ffmpeg", "-v", "error", "-y", "-itsoffset", str(seconds),
          "-i", str(path), "-i", str(path), "-map", "0:v", "-map", "1:a",
          "-c", "copy", str(late)])
    os.replace(late, path)


def _source(path, rate, with_audio):
    argv = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=%s" % rate]
    if with_audio:
        argv += ["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000",
                 "-c:a", "aac"]
    argv += ["-t", "3", "-c:v", "libx264", "-g", "12", "-f", "matroska",
             str(path)]
    _run(argv)
    if with_audio:
        _start_late(path, LATE)
    return path


def _probe(path, entries):
    return subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", entries, "-of", "default=nk=1:nw=1", str(path)],
        check=True, capture_output=True, text=True).stdout.strip()


def _frames(path):
    # Some versions list a transport stream's streams under their program too.
    return int(_probe(path, "stream=nb_read_frames").split()[0])


# What an AAC track's priming leaves the video behind by at 48 kHz.
LATE = 0.021

SOURCES = {
    # 23.976 fps with an AAC track in front of it: the video starts late.
    "late": ("24000/1001", True),
    # 25 fps from zero: a frame lands exactly on each cut of a 3 s clip.
    "on the cut": ("25", False),
}


@pytest.fixture(scope="module", params=sorted(SOURCES))
def chunked(request, tmp_path_factory, monkeypatch_module):
    rate, with_audio = SOURCES[request.param]
    root = tmp_path_factory.mktemp("chunks")
    source_dir = root / "in"
    source_dir.mkdir()
    source = _source(source_dir / "clip.mkv", rate, with_audio)

    monkeypatch_module.setattr(run_module, "log", lambda *a, **k: None)
    settings = rules.Settings(input_dir=str(source_dir),
                              output_dir=str(root / "out"),
                              chunk_root=str(root / "work"),
                              video_profile="x265Fast")
    directory = segments.chunk_dir_for(settings.chunk_root, "clip.mkv")
    os.makedirs(directory, exist_ok=True)
    duration = videosource._media_duration(str(source))
    run_module.Run(settings)._encode(settings, "clip.mkv", directory, duration,
                                     run_module.chunk_bounds(duration, 3), "")
    return request.param, source, directory


@pytest.fixture(scope="module")
def monkeypatch_module():
    patch = pytest.MonkeyPatch()
    yield patch
    patch.undo()


def test_the_late_source_really_starts_late(chunked):
    name, source, _directory = chunked
    start = float(_probe(source, "stream=start_time"))
    if name == "late":
        assert start > 0
    else:
        assert start == 0


def test_it_was_really_cut_into_three(chunked):
    _name, _source_path, directory = chunked
    for index in range(3):
        assert os.path.getsize(os.path.join(directory, "%04d.mkv" % index)) > 0


def test_the_joined_video_has_exactly_the_sources_frames(chunked):
    _name, source, directory = chunked
    assert _frames(os.path.join(directory, "video.mkv")) == _frames(source)


def test_the_chunks_add_up_to_the_source(chunked):
    """The same claim chunk by chunk, so a failure says which seam."""
    _name, source, directory = chunked
    counts = [_frames(os.path.join(directory, "%04d.mkv" % index))
              for index in range(3)]
    assert sum(counts) == _frames(source), counts


# --- the times ----------------------------------------------------------------

CHUNKS = 21
SECONDS = 63

# rate, how late the video starts, the filters that thin its frames out, and how
# far off a frame may be.
TIMED = {
    "23.976": ("24000/1001", 0, "", 0.002),
    "25": ("25", 0, "", 0.002),
    "29.97": ("30000/1001", 0, "", 0.002),
    "59.94": ("60000/1001", 0, "", 0.002),
    "late by half a frame": ("24000/1001", LATE, "", 0.002),
    "late by many frames": ("25", 0.5, "", 0.002),
    # Half a second and half a frame, so every frame of the first chunk would
    # be on the edge between two ticks if it were encoded from 0.
    "late, on the edge": ("24000/1001", 0.521, "", 0.002),
    "variable": ("30", 0, "select='not(mod(n,2))+gt(mod(n,150),75)'", 1 / 30),
}


def _times(path):
    """Every frame's time, counted from where the container starts."""
    start = _run(["ffprobe", "-v", "error", "-show_entries",
                  "format=start_time", "-of", "default=nk=1:nw=1", str(path)])
    text = _run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                 "-show_entries", "frame=pts_time", "-of",
                 "default=nk=1:nw=1", str(path)])
    return float(start), [float(line) for line in text.split()]


def _joined(root, rate, late, thinned, read=True):
    """(source, joined video, finished file) of a clip whose picture changes
    every 1.55 s, so most cuts land on a change and some find none. ``read``
    False encodes it as if no frame round a cut could be read."""
    (root / "in").mkdir()
    source = root / "in" / "clip.mkv"
    filters = ["negate=enable='lt(mod(t,3.1),1.55)'"]
    _run(["ffmpeg", "-v", "error", "-y",
          "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=%s" % rate,
          *(["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000",
             "-c:a", "libopus"] if late else []),
          "-vf", ",".join(filters + ([thinned] if thinned else [])),
          "-fps_mode", "vfr", "-t", str(SECONDS), "-c:v", "libx264",
          "-preset", "ultrafast", "-g", "48", str(source)])
    if late:
        _start_late(source, late)
    settings = rules.Settings(input_dir=str(root / "in"),
                              output_dir=str(root / "out"),
                              chunk_root=str(root / "work"),
                              video_profile="x265Fast")
    directory = segments.chunk_dir_for(settings.chunk_root, "clip.mkv")
    os.makedirs(directory, exist_ok=True)
    os.makedirs(settings.output_dir, exist_ok=True)
    duration = videosource._media_duration(str(source))
    bounds = run_module.chunk_bounds(duration, CHUNKS)
    starts = lasts = []
    if read:
        bounds, kinds, starts, lasts = scenecuts.aligned_bounds(str(source), bounds)
        assert len(kinds) == CHUNKS - 1 and "scene" in kinds
    run_module.Run(settings)._encode(settings, "clip.mkv", directory, duration,
                                     bounds, "", starts=starts,
                                     lasts=lasts)
    assert encode.encode_audio_all("clip.mkv", directory, settings) == 0
    output = os.path.join(settings.output_dir, "clip.mkv")
    assert encode.mux_final("clip.mkv", directory, settings, output) == 0
    return source, os.path.join(directory, "video.mkv"), output


def _worst(path, source):
    """How far off the frame furthest from its time in <source> is."""
    start, wanted = _times(source)
    _start, got = _times(path)
    assert len(got) == len(wanted)
    return max(abs(one - (other - start))
               for one, other in zip(got, wanted, strict=True))


@pytest.mark.parametrize("name", sorted(TIMED))
def test_every_frame_keeps_the_sources_time(name, tmp_path,
                                            monkeypatch_module):
    monkeypatch_module.setattr(run_module, "log", lambda *a, **k: None)
    rate, late, thinned, allowed = TIMED[name]
    source, joined, output = _joined(tmp_path, rate, late, thinned)
    assert {"join": _worst(joined, source) <= allowed + 1e-6,
            "finished file": _worst(output, source) <= allowed + 1e-6} == {
                "join": True, "finished file": True}


def test_cuts_that_could_not_be_read_do_not_add_up(tmp_path,
                                                   monkeypatch_module):
    monkeypatch_module.setattr(run_module, "log", lambda *a, **k: None)
    source, joined, _output = _joined(tmp_path, "24000/1001", 0, "",
                                      read=False)
    assert _worst(joined, source) <= 1001 / 24000 + 0.002


def test_sound_that_starts_late_is_muxed_where_it_was(tmp_path):
    (tmp_path / "in").mkdir()
    (tmp_path / "work").mkdir()
    source = tmp_path / "in" / "clip.mkv"
    _run(["ffmpeg", "-v", "error", "-y",
          "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=25:duration=3",
          "-itsoffset", "0.7", "-f", "lavfi", "-i", "sine=duration=2",
          "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "flac",
          str(source)])
    settings = rules.Settings(input_dir=str(tmp_path / "in"),
                              output_dir=str(tmp_path),
                              video_profile="x265Fast")
    directory = str(tmp_path / "work")
    assert encode.encode_video_whole("clip.mkv", directory, settings) == 0
    assert encode.encode_audio_all("clip.mkv", directory, settings) == 0
    output = str(tmp_path / "clip.mkv")
    assert encode.mux_final("clip.mkv", directory, settings, output) == 0
    start = _run(["ffprobe", "-v", "error", "-select_streams", "a:0",
                  "-show_entries", "stream=start_time", "-of",
                  "default=nk=1:nw=1", output])
    assert float(start) == pytest.approx(0.7, abs=0.01)


def _sound_ahead(path):
    """How far, in seconds, the sound in <path> runs ahead of the picture, in
    the order its packets are written."""
    picture = ahead = 0.0
    for line in _run(["ffprobe", "-v", "error", "-show_entries",
                      "packet=codec_type,pts_time", "-of", "csv=p=0",
                      str(path)]).splitlines():
        kind, when = line.split(",")[:2]
        if kind == "video":
            picture = max(picture, float(when))
        elif kind == "audio":
            ahead = max(ahead, float(when) - picture)
    return ahead


@pytest.mark.parametrize("sparse", ["subtitles", "attachment"])
def test_copied_sound_is_written_beside_its_picture(sparse, tmp_path):
    (tmp_path / "in").mkdir()
    (tmp_path / "work").mkdir()
    source = tmp_path / "in" / "clip.mkv"
    argv = ["ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=25:duration=40",
            "-f", "lavfi", "-i", "sine=duration=40"]
    if sparse == "subtitles":
        lines = tmp_path / "lines.srt"
        lines.write_text("1\n00:00:01,000 --> 00:00:02,000\none\n\n"
                         "2\n00:00:38,000 --> 00:00:39,000\ntwo\n")
        argv += ["-i", str(lines), "-map", "2"]
    else:
        font = tmp_path / "font.ttf"
        font.write_text("font")
        argv += ["-attach", str(font), "-metadata:s:t", "mimetype=font/ttf"]
    _run([*argv, "-map", "0", "-map", "1", "-c:v", "libx264",
          "-preset", "ultrafast", "-c:a", "flac", str(source)])
    picture = tmp_path / "work" / "video.mkv"
    _run(["ffmpeg", "-v", "error", "-y", "-i", str(source), "-map", "0:v",
          "-c", "copy", str(picture)])
    settings = rules.Settings(input_dir=str(tmp_path / "in"),
                              output_dir=str(tmp_path),
                              audio_profile="passthrough")
    output = tmp_path / "clip.mkv"
    assert encode.mux_final("clip.mkv", str(tmp_path / "work"), settings,
                            str(output)) == 0

    def tracks(path):
        return sorted(_run(["ffprobe", "-v", "error", "-show_entries",
                            "stream=codec_type", "-of", "csv=p=0",
                            str(path)]).split())
    assert tracks(output) == tracks(source)
    assert _sound_ahead(output) < 1


# --- a chunk that is not whole ------------------------------------------------

# An ffmpeg that spoils one chunk, by its number, and is the real one otherwise.
SPOILER = """#!/usr/bin/env bash
last="${@: -1}"
case "$last" in
*/%(chunk)s.mkv)
    %(ffmpeg)s "${@:1:$#-1}" -frames:v 5 "$last"
    exit %(status)d ;;
esac
exec %(ffmpeg)s "$@"
"""


def _convert(root, *options, spoil=None):
    """The command itself on root/in, and what it printed."""
    env = dict(os.environ, ramScratchBase=str(root), HOME=str(root))
    if spoil:
        chunk, status = spoil
        stub = root / "bin" / "ffmpeg"
        stub.parent.mkdir()
        stub.write_text(SPOILER % {"chunk": chunk, "status": status,
                                   "ffmpeg": shutil.which("ffmpeg")})
        stub.chmod(0o755)
        env["PATH"] = "%s:%s" % (stub.parent, env["PATH"])
    ran = subprocess.run(
        [sys.executable, "-c",
         "import sys; from medialib.cli.convert_video_run import cli; "
         "sys.argv[0] = 'convert-video'; sys.exit(cli())",
         "-p", "x265Fast", *options, str(root / "in"), str(root / "out")],
        env=env, cwd=root, capture_output=True, text=True,
        stdin=subprocess.DEVNULL)
    return ran.returncode, ran.stdout + ran.stderr


def _clip(path, seconds, *extra):
    path.parent.mkdir()
    _run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
          "testsrc2=size=160x120:rate=25", "-f", "lavfi", "-i", "sine",
          "-t", str(seconds), "-c:v", "libx264", "-preset", "ultrafast",
          *extra, str(path)])
    return path


@pytest.mark.parametrize("status", [1, 0], ids=["died", "short"])
@pytest.mark.parametrize("chunk", ["0000", "0005", "0011"])
def test_a_file_with_a_broken_chunk_fails(chunk, status, tmp_path):
    source = _clip(tmp_path / "in" / "clip.mkv", 30)
    before = source.read_bytes()
    _code, said = _convert(tmp_path, "-j", "64", spoil=(chunk, status))
    assert "into 12 parts" in said
    assert "video chunk %d of 12 is not whole" % (int(chunk) + 1) in said
    assert "Video encoding failed" in said
    assert re.search(r"Files failed: +1", said)
    assert not list((tmp_path / "out").rglob("*.mkv"))
    assert source.read_bytes() == before


def test_a_picture_that_ends_before_the_sound_is_whole(tmp_path):
    """Its last chunks have no picture to hold, and are no failure."""
    source = tmp_path / "in" / "clip.mkv"
    _clip(source, 30, "-vf", "trim=end=14")
    _code, said = _convert(tmp_path, "-j", "64")
    assert re.search(r"Files converted: +1", said), said
    assert _frames(tmp_path / "out" / "clip.mkv") == _frames(source) == 350


def test_a_picture_that_starts_after_the_first_cut_is_whole(tmp_path):
    source = _clip(tmp_path / "in" / "clip.mkv", 24)
    _start_late(source, 6)
    _code, said = _convert(tmp_path, "-j", "64")
    assert re.search(r"Files converted: +1", said), said
    assert _worst(tmp_path / "out" / "clip.mkv", source) <= 0.002 + 1e-6


def test_a_source_whose_first_shot_cannot_be_decoded_is_whole(tmp_path):
    """Nothing can be shown until the second keyframe: the source's own loss,
    and not the first chunk's."""
    whole = _clip(tmp_path / "made" / "clip.mkv", 30, "-g", "39",
                  "-sc_threshold", "0")
    source = tmp_path / "in" / "clip.mkv"
    source.parent.mkdir()
    _run(["ffmpeg", "-v", "error", "-y", "-i", str(whole), "-map", "0", "-c",
          "copy", "-bsf:v", "noise=drop=eq(n\\,0)", str(source)])
    _code, said = _convert(tmp_path, "-j", "64")
    assert re.search(r"Files converted: +1", said), said
    assert _worst(tmp_path / "out" / "clip.mkv", source) <= 0.002 + 1e-6


@pytest.mark.parametrize("codec", [["-c:v", "libx264", "-g", "250"],
                                   ["-c:v", "mpeg2video", "-g", "12"]],
                         ids=["h264", "mpeg2"])
def test_a_transport_stream_keeps_every_frame(codec, tmp_path):
    """It has no index, so a seek can land after the keyframe it needs, and its
    picture starts a few milliseconds after its sound."""
    source = tmp_path / "in" / "clip.ts"
    source.parent.mkdir()
    _run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
          "testsrc2=size=160x120:rate=25", "-f", "lavfi", "-i", "sine",
          "-t", "80", *codec, "-c:a", "mp2", str(source)])
    _code, said = _convert(tmp_path, "-j", "20")
    assert "Chunking" in said and re.search(r"Files converted: +1", said), said
    output = tmp_path / "out" / "clip.mkv"
    assert _frames(output) == 2000
    assert _worst(output, source) <= 0.002 + 1e-6


@pytest.mark.parametrize("group", ["5", "25"])
@pytest.mark.parametrize("jobs", ["1", "20"], ids=["whole", "chunked"])
def test_a_file_whose_seek_to_its_start_skips_frames_keeps_them(
        jobs, group, tmp_path):
    """A seek to 0 in an FLV with B-frames lands on a later keyframe."""
    source = tmp_path / "in" / "clip.flv"
    source.parent.mkdir()
    _run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
          "testsrc2=size=1280x720:rate=25", "-f", "lavfi", "-i", "sine",
          "-t", "12", "-c:v", "libx264", "-preset", "ultrafast", "-bf", "2",
          "-b:v", "12M", "-g", group, "-sc_threshold", "0", "-c:a", "aac",
          str(source)])
    _code, said = _convert(tmp_path, "-j", jobs)
    assert ("Chunking" in said) == (jobs == "20"), said
    assert re.search(r"Files converted: +1", said), said
    output = tmp_path / "out" / "clip.mkv"
    assert _frames(output) == 300
    # FLV writes its times in whole milliseconds, and the sound may start up
    # to its priming apart.
    assert _sync(output) == pytest.approx(_sync(source), abs=0.025)


# --- a file encoded whole, and -k ---------------------------------------------

def _sync(path):
    """How long after its sound a file's picture starts."""
    first = [float(_run(["ffprobe", "-v", "error", "-select_streams", kind,
                         "-show_entries", "frame=pts_time", "-read_intervals",
                         "%+1", "-of", "default=nk=1:nw=1",
                         str(path)]).split()[0]) for kind in ("v:0", "a:0")]
    return first[0] - first[1]


@pytest.mark.parametrize("jobs", ["1", "64"], ids=["whole", "chunked"])
@pytest.mark.parametrize("options", [[], ["-k"]], ids=["", "k"])
@pytest.mark.parametrize("codec", ["aac", "libopus"])
@pytest.mark.parametrize("late", [0, 0.021, 0.5])
def test_the_picture_keeps_its_place_beside_the_sound(late, codec, options,
                                                      jobs, tmp_path):
    source = tmp_path / "in" / "clip.mkv"
    source.parent.mkdir()
    _run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
          "testsrc2=size=160x120:rate=24000/1001", "-f", "lavfi", "-i",
          "sine=sample_rate=48000", "-t", "8", "-c:v", "libx264", "-preset",
          "ultrafast", "-c:a", codec, str(source)])
    if late:
        _start_late(source, late)
    _code, said = _convert(tmp_path, "-j", jobs, *options)
    assert re.search(r"Files converted: +1", said), said
    # A re-encoded sound track starts up to its own priming apart from the
    # source's.
    assert _sync(tmp_path / "out" / "clip.mkv") == pytest.approx(
        _sync(source), abs=0.002 if options else 0.008)


# How the container is written, and which of its tracks starts late.
LATE_SOURCES = {
    "mkv": ["-c", "copy"],
    "ts": ["-c", "copy"],
    "mpg": ["-c:v", "mpeg2video", "-c:a", "mp2"],
    "mp4": ["-c", "copy"],
}


@pytest.mark.skipif(shutil.which("mkvmerge") is None, reason="needs mkvmerge")
@pytest.mark.parametrize("options", [[], ["-k"]], ids=["", "k"])
@pytest.mark.parametrize("container", sorted(LATE_SOURCES))
@pytest.mark.parametrize("delays", [(0.8, 0.8), (0.5, 0), (0, 0.7)],
                         ids=["all", "picture", "sound"])
def test_a_late_start_leaves_picture_and_sound_together(
        delays, container, options, tmp_path, request):
    if options and container == "mp4" and delays[1] > delays[0]:
        request.node.add_marker(pytest.mark.xfail(
            strict=True, reason="mkvmerge moves the sound of an MP4 it reads "
                                "without its video to 0"))
    made = _clip(tmp_path / "made" / "clip.mkv", 30, "-c:a", "aac")
    source = tmp_path / "in" / ("clip." + container)
    source.parent.mkdir()
    _run(["ffmpeg", "-v", "error", "-y",
          "-itsoffset", str(delays[0]), "-i", str(made),
          "-itsoffset", str(delays[1]), "-i", str(made),
          "-map", "0:v", "-map", "1:a", *LATE_SOURCES[container],
          str(source)])
    _code, said = _convert(tmp_path, "-j", "64", *options)
    assert re.search(r"Files converted: +1", said), said
    # mkvmerge leaves an MP4's edit list unread, and with it up to an AAC
    # track's priming.
    allowed = 0.022 if options and container == "mp4" else 0.008
    assert _sync(tmp_path / "out" / "clip.mkv") == pytest.approx(
        _sync(source), abs=allowed)
    assert _frames(tmp_path / "out" / "clip.mkv") == _frames(source)


# --- a film that holds several cuts --------------------------------------------

def _starts(path):
    """When each track of a file starts, as the file itself says it."""
    return [float(_run(["ffprobe", "-v", "error", "-select_streams", kind,
                        "-show_entries", "packet=pts_time", "-read_intervals",
                        "%+#1", "-of", "default=nk=1:nw=1",
                        str(path)]).split()[0])
            for kind in ("v:0", "a:0", "a:1", "s:0")]


@pytest.mark.skipif(shutil.which("mkvmerge") is None, reason="needs mkvmerge")
@pytest.mark.parametrize("jobs", ["1", "64"], ids=["whole", "chunked"])
@pytest.mark.parametrize("options", [[], ["-k"]], ids=["", "k"])
@pytest.mark.parametrize("picture, sound", [(1.5, 1.5), (0.5, 0), (0, 0.7)],
                         ids=["all late", "picture late", "sound late"])
def test_a_film_of_several_cuts_keeps_every_track_where_its_chapters_are(
        picture, sound, options, jobs, tmp_path):
    """The cuts are times on the file's own clock, so a track that moves plays
    another moment than the chapter names."""
    plain = multicut.build(tmp_path / "plain" / "film.mkv")
    source = tmp_path / "in" / "film.mkv"
    source.parent.mkdir()
    _run(["mkvmerge", "-q", "-o", str(source),
          *("--sync 0:%d --sync 1:%d --sync 2:%d --sync 3:%d" % (
              picture * 1000, sound * 1000, sound * 1000, sound * 1000)).split(),
          plain])
    _code, said = _convert(tmp_path, "-j", jobs, *options)
    assert re.search(r"Files converted: +1", said), said
    assert ("Chunking" in said) == (jobs == "64"), said
    output = tmp_path / "out" / "film.mkv"
    assert editionchapters.several(str(output)) \
        == editionchapters.several(str(source)) != ()
    # An encoder's priming may lie before the sound.
    assert _starts(output) == pytest.approx(_starts(source), abs=0.022)
    # mkvmerge writes a Matroska source's times as they are, not from 0.
    assert _times(output)[1] == pytest.approx(_times(source)[1], abs=0.002)


@pytest.mark.skipif(shutil.which("mkvmerge") is None, reason="needs mkvmerge")
@pytest.mark.parametrize("jobs", ["1", "64"], ids=["whole", "chunked"])
@pytest.mark.parametrize("profile", ["x265Fast", "av1Fast"])
def test_a_player_can_start_where_a_cut_goes_on(profile, jobs, tmp_path):
    source = tmp_path / "in" / "film.mkv"
    source.parent.mkdir()
    os.replace(multicut.build(tmp_path / "plain" / "film.mkv"), source)
    _code, said = _convert(tmp_path, "-j", jobs, "-p", profile)
    assert re.search(r"Files converted: +1", said), said
    keys = [float(line.split(",")[0]) for line in _run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "packet=pts_time,flags", "-of", "csv=p=0",
         str(tmp_path / "out" / "film.mkv")]).split() if ",K" in line]
    # The shorter cut goes from 4 s to its own scene at 12 s, and from there to 8 s.
    for join in (8.0, 12.0):
        assert min(abs(key - join) for key in keys) < 0.005, keys
