"""-R chapters on real files: convert-audio and convert-video give a file that
has chapters new ones, the old ones kept as text, and touch nothing else. The
model and whisper are stood in for; the encoders and the containers are real.
-R output encodes a finished file again, over the one that is there.
"""

from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
import types

import pytest

from medialib.cli import convert_audio, convert_video_chapters, convert_video_run
from medialib.lib import aichapters, chapters, editionchapters, llmclient, redo
from tests import multicut

pytestmark = [
    pytest.mark.media,
    pytest.mark.skipif(any(shutil.which(tool) is None for tool in
                           ("ffmpeg", "ffprobe", "mkvmerge", "mkvpropedit")),
                       reason="tier D needs ffmpeg, ffprobe and mkvtoolnix"),
]

OLD = ["CHAPTER01=00:00:00.000", "CHAPTER01NAME=Old one",
       "CHAPTER02=00:00:15.000", "CHAPTER02NAME=Old two"]
NEW = ["CHAPTER01=00:00:00.000", "CHAPTER01NAME=New one",
       "CHAPTER02=00:00:20.000", "CHAPTER02NAME=New two"]
MARKS = ((0, "New one"), (20000, "New two"))
TRANSCRIPT = "".join("%d\n00:00:%02d,000 --> 00:00:%02d,000\nWords.\n\n"
                     % (number, number * 5, number * 5 + 4)
                     for number in range(1, 7))


def _ffmpeg(*argv):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *map(str, argv)],
                   check=True, stdin=subprocess.DEVNULL)


def _old_marks(tmp_path):
    path = tmp_path / "old.ffmetadata"
    path.write_text(chapters.ffmetadata_chapters(OLD, "", 40000))
    return path


def _replaced(home):
    return [path.read_text().splitlines()
            for path in sorted(home.rglob("*.chapters.txt"))]


def _sound(path):
    """The audio packets' own checksum: whether the sound is still the same."""
    return subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-i", str(path), "-map", "0:a",
         "-c", "copy", "-f", "md5", "-"], check=True, capture_output=True,
        stdin=subprocess.DEVNULL).stdout


@pytest.fixture
def model(monkeypatch):
    """The chapter model's answer, and what whisper was asked to transcribe."""
    said = types.SimpleNamespace(marks=list(MARKS), transcribed=[])
    llm = llmclient.Llm(api="openai", url="http://127.0.0.1:9", model="stub")
    monkeypatch.setattr(aichapters, "model", lambda *_a, **_k: llm)
    monkeypatch.setattr(aichapters, "too_short", lambda _ms: False)
    monkeypatch.setattr(aichapters, "generate", lambda *_a, **_k: said.marks)

    def transcribe(files, _stage, made, _script_dir):
        for relative, _path in files:
            said.transcribed.append(relative)
            target = os.path.join(made, os.path.splitext(relative)[0] + ".srt")
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with open(target, "w", encoding="utf-8") as handle:
                handle.write(TRANSCRIPT)

    monkeypatch.setattr(aichapters, "transcribe", transcribe)
    return said


@pytest.mark.parametrize("codec", ["opus", "aac"])
def test_convert_audio(tmp_path, model, monkeypatch, codec):
    monkeypatch.setenv("SKIP_TOOL_PREFLIGHT", "1")
    source, out, home = tmp_path / "in", tmp_path / "out", tmp_path / "home"
    source.mkdir()
    _ffmpeg("-f", "lavfi", "-i", "anoisesrc=d=40:c=pink:r=48000",
            "-i", _old_marks(tmp_path), "-map_chapters", "1", "-c:a",
            "aac", "-b:a", "192k", source / "show.m4b")

    def run(*options):
        here = os.getcwd()
        try:
            assert convert_audio.main(
                ["-e", codec, *options, str(source), str(out)],
                script_dir=str(home)) == 0
        finally:
            os.chdir(here)
        return next(out.glob("show.*"))

    made = run("-A")
    assert chapters.rows_of(str(made)) == OLD
    sound = _sound(made)
    model.marks = []
    assert chapters.rows_of(str(run("-A", "-R", "chapters"))) == OLD
    assert _replaced(home) == []
    model.marks = list(MARKS)
    model.transcribed.clear()
    made = run("-A", "-R", "chapters")
    assert chapters.carries_chapters(str(made), NEW)
    assert _sound(made) == sound
    assert _replaced(home) == [OLD]
    # The transcript went into the output, and is read back out of it.
    assert model.transcribed == ["show" + made.suffix]
    model.transcribed.clear()
    run("-A", "-R", "chapters")
    assert model.transcribed == []
    # A chapter file beside the source is the user's, and wins.
    (source / "show.chapters.txt").write_text("\n".join(OLD) + "\n")
    assert chapters.carries_chapters(str(run("-A", "-R", "chapters")), OLD)


@pytest.fixture
def film(tmp_path):
    made = tmp_path / "in/film.mkv"
    made.parent.mkdir()
    subtitle = tmp_path / "words.srt"
    subtitle.write_text(TRANSCRIPT)
    _ffmpeg("-f", "lavfi", "-i", "testsrc=d=40:s=128x72:r=5", "-f", "lavfi",
            "-i", "anoisesrc=d=40:c=pink:r=48000", "-i", subtitle,
            "-i", _old_marks(tmp_path), "-map", "0", "-map", "1", "-map", "2",
            "-map_chapters", "3", "-c:v", "libx264", "-preset", "ultrafast",
            "-c:a", "libopus", "-c:s", "srt", made)
    return made


def test_a_finished_video_is_chaptered_in_place(tmp_path, model, film):
    home = tmp_path / "home"
    os.utime(film, (1_000_000_000, 1_000_000_000))
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    again = redo.Redo("convert-video", str(home), ["chapters"])

    def rechapter(movie):
        return convert_video_chapters.rechapter(
            str(movie), "film.mkv", str(scratch), None, str(home),
            lambda _line: None, again)

    model.marks = []
    assert not rechapter(film)
    assert chapters.rows_of(str(film)) == OLD
    model.marks = list(MARKS)
    sound = _sound(film)
    assert rechapter(film)
    assert chapters.carries_chapters(str(film), NEW)
    assert _sound(film) == sound
    assert os.stat(film).st_mtime == 1_000_000_000
    assert _replaced(home) == [OLD]
    assert not again.again("output", str(film))


def test_a_film_of_several_cuts_keeps_them(tmp_path, model):
    movie = tmp_path / "film.mkv"
    multicut.write_skeleton(movie, multicut.CUTS)
    before = movie.read_bytes()
    assert not convert_video_chapters.rechapter(
        str(movie), "film.mkv", str(tmp_path), None, "", lambda _line: None,
        redo.Redo("convert-video", str(tmp_path / "home"), ["chapters"]))
    assert movie.read_bytes() == before
    assert editionchapters.several(str(movie))


def test_convert_video_does_not_encode_a_finished_one_again(
        tmp_path, model, film, monkeypatch):
    out, home = tmp_path / "out", tmp_path / "home"
    out.mkdir()
    shutil.copy2(film, out / "film.mkv")
    monkeypatch.setenv("SKIP_TOOL_PREFLIGHT", "1")
    monkeypatch.setattr(convert_video_run.Run, "start_convert",
                        lambda *_a: pytest.fail("it was encoded again"))

    def run(*options):
        assert convert_video_run.main(
            ["-A", "-p", "x265Fast", *options, str(film.parent), str(out)],
            script_dir=str(home)) == 0

    before = (out / "film.mkv").read_bytes()
    run()
    assert (out / "film.mkv").read_bytes() == before
    run("-R", "chapters")
    assert chapters.carries_chapters(str(out / "film.mkv"), NEW)
    assert chapters.rows_of(str(film)) == OLD
    assert _replaced(home) == [OLD]


@pytest.mark.parametrize("found", [True, False])
def test_a_video_encoded_now_gets_new_ones(tmp_path, model, film, monkeypatch,
                                           found):
    home = tmp_path / "home"
    monkeypatch.setenv("SKIP_TOOL_PREFLIGHT", "1")
    model.marks = list(MARKS) if found else []
    assert convert_video_run.main(
        ["-A", "-p", "x265Fast", "-R", "chapters", str(film.parent),
         str(tmp_path / "out")], script_dir=str(home)) == 0
    made = str(tmp_path / "out/film.mkv")
    assert chapters.carries_chapters(made, NEW if found else OLD)
    assert _replaced(home) == ([OLD] if found else [])
    assert chapters.rows_of(str(film)) == OLD


def _again(sandbox, command, source, out, *options, expect=0):
    done = sandbox.run(command, *options, source, out, timeout=600)
    assert done.returncode == expect, done.stdout + done.stderr
    return done.stdout + done.stderr


def _left(folder):
    return sorted(path.name for path in folder.iterdir())


def test_r_output_encodes_a_finished_audio_file_again(tmp_path, sandbox):
    """Over the one that is there, whose own chapters are written down."""
    source, out = tmp_path / "in", tmp_path / "out"
    source.mkdir()
    _ffmpeg("-f", "lavfi", "-i", "anoisesrc=d=40:c=pink:r=48000", "-c:a",
            "flac", source / "show.flac")
    _again(sandbox, "convert-audio", source, out)
    made = out / "show.opus"
    _ffmpeg("-i", made, "-i", _old_marks(tmp_path), "-map", "0:a",
            "-map_chapters", "1", "-c", "copy", tmp_path / "marked.opus")
    shutil.copy(tmp_path / "marked.opus", made)
    before = made.read_bytes()
    _again(sandbox, "convert-audio", source, out)
    assert made.read_bytes() == before
    log = _again(sandbox, "convert-audio", source, out, "-R", "output")
    assert "Output made again (-R): 1." in log
    assert _left(out) == ["show.opus"]
    assert chapters.rows_of(str(made)) == []
    assert _replaced(pathlib.Path(os.environ["CLI_SCRIPT_DIR"])) == [OLD]
    # A source that cannot be read any more takes nothing away.
    before = made.read_bytes()
    (source / "show.flac").write_bytes(b"not audio")
    sandbox.run("convert-audio", "-R", "output", source, out, timeout=600)
    assert made.read_bytes() == before and _left(out) == ["show.opus"]


def test_r_output_encodes_a_finished_video_again(tmp_path, sandbox, film):
    out = tmp_path / "out"
    options = ("-p", "x265Fast")
    _again(sandbox, "convert-video", film.parent, out, *options)
    made = out / "film.mkv"
    subprocess.run(["mkvpropedit", "-q", made, "--edit", "info", "--set",
                    "title=The earlier one"], check=True)
    before = made.read_bytes()
    _again(sandbox, "convert-video", film.parent, out, *options)
    assert made.read_bytes() == before
    log = _again(sandbox, "convert-video", film.parent, out, *options, "-R",
                 "output")
    assert "Output made again (-R): 1." in log
    assert _left(out) == ["film.mkv"]
    assert b"The earlier one" not in made.read_bytes()
    assert chapters.rows_of(str(made)) == OLD
