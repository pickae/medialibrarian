"""-O add-chapters and -O improve-chapters on real recordings, with a stub for
what the model answers: which files each looks at, what is written, and that
the books given to concat-audio stay as they are."""

from __future__ import annotations

import contextlib
import shutil
import subprocess

import pytest

from medialib import commands
from medialib.cli import concat_audio, generate_chapters
from medialib.lib import (
    aichapters,
    aicontents,
    chapterimprove,
    chapterphases,
    chapters,
    llmroster,
    ramscratch,
)

pytestmark = [pytest.mark.media, pytest.mark.skipif(
    not shutil.which("ffmpeg"), reason="needs ffmpeg")]

ROWS = ["CHAPTER01=00:00:00.000", "CHAPTER01NAME=Part One Salt",
        "CHAPTER02=00:00:02.000", "CHAPTER02NAME=Part Two Rope"]


class _Model:
    local = True

    def serving(self, _log):
        return contextlib.nullcontext(self)

    def describe(self):
        return "stub"

    def ask(self, *_a):
        return ""


@pytest.fixture
def books(tmp_path, monkeypatch):
    folder = tmp_path / "in" / "shelf"
    folder.mkdir(parents=True)
    for name in ("Has.opus", "Has.m4b", "None.mp3"):
        subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-f", "lavfi", "-i",
                        "sine=duration=4", str(folder / name)], check=True)
        if name.startswith("Has"):
            assert chapters.write_chapters(str(folder / name), ROWS,
                                           str(tmp_path)) == 0
    (folder / "None.srt").write_text("1\n00:00:00,000 --> 00:00:04,000\nwords\n")
    monkeypatch.setattr(llmroster, "require", lambda *_a: _Model())
    monkeypatch.setattr(aichapters, "model", lambda *_a: _Model())
    monkeypatch.setattr(aichapters, "too_short", lambda *_a: False)
    monkeypatch.setattr(aichapters, "generate", lambda *_a, **_k: [
        (0, "Sand"), (2000, "Ice")])
    monkeypatch.setattr(chapterimprove, "improved", lambda titles, *_a, **_k: [
        title.split(" ", 2)[2] for title in titles])
    return tmp_path / "in"


def _titles(path):
    return [row.split("=")[1] for row in chapters.rows_of(str(path))[1::2]]


@pytest.mark.parametrize("phases,has,none", [
    ("improve-chapters", ["Salt", "Rope"], []),
    ("add-chapters", ["Part One Salt", "Part Two Rope"], ["Sand", "Ice"]),
    ("add-chapters,improve-chapters", ["Salt", "Rope"], ["Sand", "Ice"])])
def test_generate_chapters(books, tmp_path, phases, has, none):
    (books / "shelf/Has.m4b").unlink()
    assert generate_chapters.main(["-A", "-w", "-O", phases, str(books),
                                   str(tmp_path / "out")]) == 0
    assert _titles(books / "shelf/Has.opus") == has
    assert _titles(books / "shelf/None.mp3") == none


def test_numbered_chapters_get_the_names_that_are_heard_or_found(
        books, tmp_path, monkeypatch):
    path = books / "shelf/Has.opus"
    for other in ("Has.m4b", "None.mp3", "None.srt"):
        (books / "shelf" / other).unlink()
    numbered = ["CHAPTER01=00:00:00.000", "CHAPTER01NAME=Chapter 1",
                "CHAPTER02=00:00:02.000", "CHAPTER02NAME=Chapter 2"]
    assert chapters.write_chapters(str(path), numbered, str(tmp_path)) == 0
    path.with_suffix(".srt").write_text(
        "1\n00:00:00,000 --> 00:00:01,000\nChapter one. The salt.\n\n"
        "2\n00:00:02,000 --> 00:00:03,000\nIt was late.\n")
    monkeypatch.setattr(_Model, "ask", lambda *_a: (
        '{"titles": [{"id": 1, "title": "The Salt"}]}'))
    monkeypatch.setattr(llmroster, "optional", lambda *_a: ([_Model()], ""))
    # Asked straight, without the ladder a real model is asked through.
    monkeypatch.setattr(chapterimprove, "asking", lambda models, _meter: (
        contextlib.nullcontext(models[0].ask)))
    searched = []

    def contents(_folder, _name, rows, *_a, heard, **_k):
        searched.append((rows[1::2], heard))
        return aicontents.renamed(rows, ["Chapter 1: The Salt", "Chapter 2: The Rope"])
    monkeypatch.setattr(aicontents, "book_titles", contents)
    monkeypatch.setattr(chapterimprove, "improved", lambda titles, *_a, **_k: titles)
    assert generate_chapters.main(["-A", "-w", "-O", "improve-chapters", str(books),
                                   str(tmp_path / "out")]) == 0
    assert searched == [(["CHAPTER01NAME=Chapter 1: The Salt",
                          "CHAPTER02NAME=Chapter 2"], [0])]
    assert _titles(path) == ["Chapter 1: The Salt", "Chapter 2: The Rope"]


def test_concat_audio_writes_the_changed_books_beside(books, tmp_path, monkeypatch):
    def child(_name, argv, script_dir=""):
        # Another process in a run, with scratch folders of its own.
        with monkeypatch.context() as patch:
            patch.setattr(ramscratch, "run_exit_cleanup", lambda *_a: None)
            return subprocess.CompletedProcess(
                argv, generate_chapters.main(["-A", *argv]))
    monkeypatch.setattr(commands, "run_command", child)
    before = {path.name: path.read_bytes() for path in (books / "shelf").iterdir()}
    out = tmp_path / "out"
    argv = ["-A", "-O", "improve-chapters", str(books), str(out)]
    assert concat_audio.main(argv) == 0
    assert sorted(path.name for path in out.rglob("*.*")) == ["Has.m4b", "Has.opus"]
    for name in ("Has.m4b", "Has.opus"):
        assert _titles(out / "shelf" / name) == ["Salt", "Rope"]
    assert concat_audio.main(["-A", "-O", ",".join(chapterphases.PHASES),
                              str(books), str(out)]) == 0
    assert _titles(out / "shelf/None.mp3") == ["Sand", "Ice"]
    assert {path.name: path.read_bytes()
            for path in (books / "shelf").iterdir()} == before


@pytest.mark.parametrize("option", ["-p", "-u", "-k"])
def test_joining_and_o_do_not_go_together(books, tmp_path, option, capsys):
    assert concat_audio.main(["-A", option, "-O", "add-chapters", str(books),
                              str(tmp_path / "out")]) == 1
    assert "-O joins nothing" in capsys.readouterr().err
