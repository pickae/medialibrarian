"""Every command that hands chapters on makes their titles better under -A, by
the one step they share (medialib.lib.chapterimprove): real files, and a
stand-in for the model that puts one misread title right."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys

import pytest

from medialib import commands
from medialib.lib import chapters, runcontext
from tests.modelstandin import MODEL, Switcher

pytestmark = [pytest.mark.media, pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("mkvmerge"),
    reason="needs ffmpeg and mkvmerge")]

READ = ["Chapter One Salt", "Chaptr Two Rope", "Chapter Three Sand"]
RIGHT = ["Chapter One Salt", "Chapter Two Rope", "Chapter Three Sand"]

@pytest.fixture
def model():
    server = Switcher(holds=MODEL).start()
    server.answer = json.dumps({"titles": [{"id": 2, "title": RIGHT[1]}]})
    yield server
    server.close()


def _made(path, *source, chaptered=True):
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-f", "lavfi", "-i",
                    "anoisesrc=d=6:r=48000", *source, str(path)], check=True)
    if chaptered:
        rows = [row for at, title in enumerate(READ, 1) for row in (
            "CHAPTER%02d=00:00:%02d.000" % (at, (at - 1) * 2),
            "CHAPTER%02dNAME=%s" % (at, title))]
        assert chapters.write_chapters(str(path), rows, str(path.parent)) == 0


def _titles(tmp_path, model, command, *options):
    environment = dict(os.environ, llmUrl=model.url + "/v1", llmModel=MODEL)
    # The tests allow models everywhere; here only -A does.
    environment.pop(runcontext.AI_VARIABLE, None)
    done = subprocess.run(
        [sys.executable, "-m", commands.module_for(command), *options, "-x",
         "coverSearch=off", str(tmp_path / "in"), str(tmp_path / "out")],
        capture_output=True, text=True, stdin=subprocess.DEVNULL,
        env=environment)
    said = done.stdout + done.stderr
    assert done.returncode == 0, said
    made = [path for path in (tmp_path / "out").rglob("*")
            if path.suffix in (".opus", ".mkv", ".m4b")]
    assert len(made) == 1, said
    return [title for _start, title in
            chapters._row_chapters(chapters.rows_of(str(made[0])))]


@pytest.mark.parametrize("ai,titles", [((), READ), (("-A",), RIGHT)])
def test_convert_audio(tmp_path, model, ai, titles):
    (tmp_path / "in").mkdir()
    _made(tmp_path / "in/talk.m4b", "-c:a", "aac", "-b:a", "192k")
    assert _titles(tmp_path, model, "convert-audio", *ai) == titles


@pytest.mark.parametrize("ai,titles", [((), READ), (("-A",), RIGHT)])
def test_convert_and_concat(tmp_path, model, ai, titles):
    book = tmp_path / "in/Book"
    book.mkdir(parents=True)
    for number, title in enumerate(READ, 1):
        _made(book / ("%02d %s.mp3" % (number, title)), "-b:a", "192k", "-metadata",
              "title=" + title, chaptered=False)
    assert _titles(tmp_path, model, "convert-and-concat", *ai) == titles


@pytest.mark.parametrize("ai,titles", [((), READ), (("-A",), RIGHT)])
def test_convert_video(tmp_path, model, ai, titles):
    (tmp_path / "in").mkdir()
    _made(tmp_path / "in/film.mkv", "-f", "lavfi", "-i",
          "testsrc2=size=320x240:rate=24:d=6", "-c:v", "libx264", "-c:a", "flac")
    assert _titles(tmp_path, model, "convert-video", *ai) == titles
