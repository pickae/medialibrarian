"""Archives, encodes and joins sharing one queue, with real files: what fails
costs only its own book, and an interrupt leaves nothing behind."""

import json
import os
import shutil
import signal
import subprocess
import sys
import time
import zipfile

import pytest

pytestmark = pytest.mark.media


def _track(path, seconds=4, kbits=192):
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i",
         "anoisesrc=r=48000:a=0.3", "-t", str(seconds), "-b:a",
         "%dk" % kbits, str(path)], check=True)
    return path


def _pack(folder, archive):
    archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, "w") as packed:
        for path in sorted(folder.rglob("*")):
            packed.write(path, os.path.join(
                folder.name, path.relative_to(folder)))


def _argv(tmp_path, *options):
    return [sys.executable, "-m", "medialib.cli.convert_and_concat", *options,
            str(tmp_path / "in"), str(tmp_path / "out")]


def _run(tmp_path, *options, expect=0):
    done = subprocess.run(_argv(tmp_path, *options), capture_output=True,
                          text=True)
    log = done.stdout + done.stderr
    assert done.returncode == expect, log
    return log


def _made(tmp_path):
    out = tmp_path / "out"
    return sorted(str(path.relative_to(out)) for path in out.rglob("*.opus"))


def _probe(path):
    return json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-show_format", "-show_chapters", "-of",
         "json", str(path)], check=True, capture_output=True).stdout)


def test_a_track_that_cannot_be_read_costs_only_its_book(
        tmp_path, private_workspace):
    for name in ("Alpha", "Bravo", "Charlie"):
        for number in (1, 2):
            _track(tmp_path / "in" / name / ("%d.mp3" % number))
    (tmp_path / "in" / "Bravo" / "2.mp3").write_bytes(b"no sound" * 9000)
    log = _run(tmp_path, expect=1)
    assert _made(tmp_path) == ["Alpha.opus", "Charlie.opus"]
    assert "1 subfolder(s) produced no file:\n  Bravo - 1 of its 2 files " \
        "could not be converted (2.mp3)" in log, log
    assert not list(private_workspace.iterdir())


def test_a_broken_archive_costs_only_its_book(tmp_path, private_workspace):
    _track(tmp_path / "in" / "Alpha" / "1.mp3")
    _track(tmp_path / "pack" / "Charlie" / "1.mp3")
    _pack(tmp_path / "pack" / "Charlie", tmp_path / "in" / "Charlie.zip")
    whole = (tmp_path / "in" / "Charlie.zip").read_bytes()
    (tmp_path / "in" / "Bravo.zip").write_bytes(whole[:len(whole) // 2])
    log = _run(tmp_path, expect=1)
    assert _made(tmp_path) == ["Alpha.opus", "Charlie.opus"]
    assert "could not unpack, skipping: Bravo.zip" in log, log
    assert "Bravo - its archive could not be unpacked" in log, log
    assert not list(private_workspace.iterdir())


def test_an_archives_files_are_prepared_like_the_others(tmp_path,
                                                        private_workspace):
    """Two archives and a folder in two subfolders: files that differ are made
    alike, and what lies beside a track reaches its book."""
    book = tmp_path / "pack" / "Bravo"
    _track(book / "Disc 1" / "1.MP3", kbits=64)
    _track(book / "Disc 2" / "1.m4a", kbits=64)
    (book / "Disc 1" / "1.chapters.txt").write_text(
        "CHAPTER01=00:00:00.000\nCHAPTER01NAME=Opening\n"
        "CHAPTER02=00:00:02.000\nCHAPTER02NAME=Second part\n")
    _pack(book, tmp_path / "in" / "One" / "Bravo.zip")
    _track(tmp_path / "pack" / "Delta" / "1.mp3")
    _pack(tmp_path / "pack" / "Delta", tmp_path / "in" / "Two" / "Delta.zip")
    _track(tmp_path / "in" / "One" / "Alpha" / "1.mp3")
    _run(tmp_path, "-s")
    assert _made(tmp_path) == ["One/Alpha.opus", "One/Bravo.opus",
                               "Two/Delta.opus"]
    made = _probe(tmp_path / "out" / "One" / "Bravo.opus")
    assert abs(float(made["format"]["duration"]) - 8) < .3
    assert [chapter.get("tags", {}).get("title") for chapter
            in made["chapters"]][:2] == ["Opening", "Second part"]
    assert not list(private_workspace.iterdir())


def test_an_interrupt_leaves_whole_books_and_no_scratch(tmp_path,
                                                        private_workspace):
    noise = _track(tmp_path / "noise.mp3", 900)
    for name in ("Alpha", "Bravo", "Charlie", "Delta"):
        (tmp_path / "in" / name).mkdir(parents=True)
        for number in (1, 2):
            shutil.copyfile(noise, tmp_path / "in" / name
                            / ("%d.mp3" % number))
    run = subprocess.Popen(_argv(tmp_path), stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True,
                           start_new_session=True)
    try:
        for line in run.stdout:
            if line.startswith("[1"):
                break
        time.sleep(.5)
        # The terminal's own Ctrl+C: to the command and all it started.
        os.killpg(run.pid, signal.SIGINT)
        said = run.communicate(timeout=60)[0]
    finally:
        if run.poll() is None:
            os.killpg(run.pid, signal.SIGKILL)
    assert run.returncode == 130, said
    assert "Traceback" not in said, said
    for name in _made(tmp_path):
        length = _probe(tmp_path / "out" / name)["format"]["duration"]
        assert abs(float(length) - 1800) < 1
    assert not list(private_workspace.iterdir())
