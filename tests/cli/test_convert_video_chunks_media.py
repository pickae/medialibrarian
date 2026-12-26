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
import shutil
import subprocess

import pytest

from medialib.cli import convert_video as rules
from medialib.cli import convert_video_encode as encode
from medialib.cli import convert_video_run as run_module
from medialib.cli import convert_video_source as videosource
from medialib.lib import scenecuts, segments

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
    return int(_probe(path, "stream=nb_read_frames"))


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
    starts = []
    if read:
        bounds, kinds, starts = scenecuts.aligned_bounds(str(source), bounds)
        assert len(kinds) == CHUNKS - 1 and "scene" in kinds
    run_module.Run(settings)._encode(settings, "clip.mkv", directory, duration,
                                     bounds, "", starts=starts)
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
