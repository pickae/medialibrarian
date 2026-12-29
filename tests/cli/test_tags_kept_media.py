"""The tags of a recording are still there after converting, splitting and joining."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from medialib.lib import chapters, tagcarry

pytestmark = pytest.mark.media

BOOK = {"artist": "A Writer", "album": "A Book", "composer": "A Reader",
        "date": "2020", "audible_asin": "B0TESTTEST", "subtitle": "In Two Parts",
        "language": "English"}
ENCODERS = {"m4b": ("aac", "-f", "mp4", "-movflags", "use_metadata_tags"),
            "mp3": ("libmp3lame",), "flac": ("flac",), "opus": ("libopus",)}


def _record(path, seconds=4, **tags) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    encoder, *more = ENCODERS[os.path.splitext(path)[1][1:]]
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
         "sine=frequency=300:sample_rate=48000:duration=%d" % seconds,
         *(word for name, text in {**BOOK, **tags}.items()
           for word in ("-metadata", "%s=%s" % (name, text))),
         "-b:a", "128k", "-c:a", encoder, *more, path], check=True)


def _run(module, *arguments):
    done = subprocess.run([sys.executable, "-m", "medialib.cli." + module,
                           "-x", "coverSearch=off", "-x", "audibleChapters=off",
                           *map(str, arguments)], capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    return done.stdout + done.stderr


def _only(folder):
    files = [os.path.join(at, name) for at, _dirs, names in os.walk(folder)
             for name in names]
    assert len(files) == 1, files
    return files[0]


def _kept(path, **more):
    tags = tagcarry.tags_of(path)
    wanted = {**BOOK, **more}
    assert {name: tags.get(name) for name in wanted} == wanted


@pytest.mark.parametrize("codec", ["opus", "aac"])
@pytest.mark.parametrize("source", sorted(ENCODERS))
def test_converting_keeps_the_tags(tmp_path, source, codec):
    _record(str(tmp_path / "in" / ("a." + source)), title="A Book")
    _run("convert_audio", "-e", codec, "-b", "24", tmp_path / "in", tmp_path / "out")
    _kept(_only(tmp_path / "out"), title="A Book")


@pytest.mark.parametrize("source", ["mp3", "flac", "opus"])
def test_a_joined_book_has_the_tags_its_files_share(tmp_path, source):
    for number in (1, 2):
        _record(str(tmp_path / "in" / "A Book" / ("%02d.%s" % (number, source))),
                title="Part %d" % number, track=str(number))
    _run("concat_audio", tmp_path / "in", tmp_path / "out")
    made = _only(tmp_path / "out")
    _kept(made, title="A Book")


def test_new_chapters_leave_the_tags_of_an_m4b(tmp_path):
    _record(str(tmp_path / "in" / "a.m4b"), title="A Book")
    _run("convert_audio", "-e", "aac", "-b", "24", tmp_path / "in", tmp_path / "out")
    made = _only(tmp_path / "out")
    rows = ["CHAPTER01=00:00:00.000", "CHAPTER01NAME=One",
            "CHAPTER02=00:00:02.000", "CHAPTER02NAME=Two"]
    assert chapters.write_chapters(made, rows, str(tmp_path)) == 0
    assert chapters.rows_of(made) == rows
    _kept(made, title="A Book")
