"""-wO multicut on real files: one file made of the cuts of an invented film, played
back edition by edition, and the cuts' own files left exactly as they were."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time

import pytest

from medialib.cli import ingest_movies_multicut as phase
from medialib.lib import cutmap, editionchapters, multicut
from tests.cli.test_ingest_movies_multicut_media import FILM, FPS, RATE, A, B, C, _encoded, _scene

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

pytestmark = [pytest.mark.media, pytest.mark.skipif(
    np is None or not all(map(shutil.which, ("ffmpeg", "mkvmerge", "mkvpropedit", "mediainfo"))),
    reason="needs numpy, ffmpeg, mkvtoolnix and mediainfo")]

LONG, SHORT = FILM + " {edition-Extended}.mkv", FILM + ".mkv"
MADE = FILM + " {edition-Multi-Cut}.mkv"
D, E = (_scene(number, seconds) if np else None for number, seconds in ((5, 20), (6, 40)))


def _commented(path, scenes):
    """A commentary added to the file: its own noise, as long as the film."""
    seconds = sum(len(scene[0]) for scene in scenes) // FPS
    sound = _scene(77, seconds)[1]
    raw, whole = str(path) + ".f32", str(path) + ".whole.mkv"
    sound.tofile(raw)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-f", "f32le", "-ar",
         str(RATE), "-ac", "1", "-i", raw, "-map", "0", "-map", "1", "-c", "copy",
         "-c:a:1", "ac3", "-b:a:1", "192k", "-metadata:s:a:1", "language=eng",
         "-metadata:s:a:1", "title=Commentary: Director", "-disposition:a:1", "comment",
         whole], check=True)
    os.replace(whole, path)
    os.remove(raw)


@pytest.fixture(scope="module")
def sources(tmp_path_factory):
    """Two scenes left out, by another master in another codec, with a commentary of
    its own and other sound where the film goes on after the first of them."""
    film = tmp_path_factory.mktemp("films") / FILM
    film.mkdir()
    _encoded(film / LONG, (A, B, C, D, E), "-vf", "scale=640:360:flags=neighbor",
             "-c:v", "libx264", "-pix_fmt", "yuv420p")
    # Open GOPs do not matter: the picture is copied whole.
    after = (C[0], np.concatenate([_scene(8, 10)[1], C[1][10 * RATE:]]))
    _encoded(film / SHORT, (A, after, E), "-vf",
             "scale=480:270:flags=neighbor,lutyuv=y=val*0.8+5,pad=480:360:0:45:black",
             "-c:v", "mpeg2video", "-q:v", "4", "-pix_fmt", "yuv420p")
    _commented(film / SHORT, (A, C, E))
    marks = "".join("CHAPTER%02d=00:0%d:%02d.000\nCHAPTER%02dNAME=%s\n" % (
        at, seconds // 60, seconds % 60, at, name) for at, (seconds, name) in enumerate(
            ((0, "Harbour"), (50, "Storm"), (100, "Salt")), 1))
    (film / "marks.txt").write_text(marks)
    # A film whose first frame and sound come a little after 0.
    late = str(film / "late.mkv")
    subprocess.run(["mkvmerge", "-q", "-o", late, "--sync", "0:125", "--sync", "1:125",
                    str(film / LONG)], check=True)
    os.replace(late, film / LONG)
    subprocess.run(["mkvpropedit", "-q", str(film / LONG), "--chapters",
                    str(film / "marks.txt")], check=True)
    os.remove(film / "marks.txt")
    return film


@pytest.fixture
def folder(sources, tmp_path):
    root = tmp_path / "films"
    shutil.copytree(sources, root / FILM)
    return root


def _command(folder, tmp_path, *options):
    return ([sys.executable, "-m", "medialib.cli.ingest_movies", *options, str(folder)],
            dict(os.environ, XDG_DATA_HOME=str(tmp_path / "data"), HOME=str(tmp_path)))


def _run(folder, tmp_path, options="-wO"):
    argv, env = _command(folder, tmp_path, options, "multicut")
    # Yes to the question whether an earlier run's list may be replaced.
    done = subprocess.run(argv, capture_output=True, text=True, input="y\n", env=env)
    return done.returncode, done.stdout + done.stderr


def _state(folder):
    return {path.name: (path.stat().st_size, path.stat().st_mtime_ns,
                        hashlib.sha256(path.read_bytes()).hexdigest())
            for path in (folder / FILM).iterdir()}


def test_the_dry_run_writes_nothing(folder, tmp_path):
    before = _state(folder)
    status, said = _run(folder, tmp_path, "-O")
    assert status == 0 and "could be one file" in said
    assert _state(folder) == before


def test_one_file_plays_both_cuts(folder, tmp_path):
    before = _state(folder)
    status, said = _run(folder, tmp_path)
    assert status == 0, said
    after = _state(folder)
    assert "plays as separate cuts in mpv; Plex shows one long film" in said
    assert {name: after[name] for name in before} == before
    assert set(after) == {*before, MADE}

    made = str(folder / FILM / MADE)
    extended, shorter = editionchapters.editions(made)
    assert (extended.name, extended.default, shorter.name) == ("Extended", True, "Shorter cut")
    assert extended.seconds == pytest.approx(170.125, abs=0.05)
    assert shorter.seconds == pytest.approx(135.125, abs=0.05)
    # The second chapter begins in the scene that was left out.
    assert [(round(at), name) for at, name in shorter.played_marks()] == [
        (0, "Harbour"), (45, "Storm"), (85, "Salt")]

    tracks = json.loads(subprocess.run(
        ["mkvmerge", "-J", made], capture_output=True, text=True, check=True).stdout)["tracks"]
    names = [track["properties"].get("track_name", "") for track in tracks]
    assert [track["type"] for track in tracks] == ["video", "audio", "audio", "audio"]
    assert "Commentary: Director (other cut, padded)" in names
    assert "(Shorter Cut, padded)" in names
    assert [track["properties"]["default_track"] for track in tracks[2:]] == [False, False]
    assert not [name for name in os.listdir(folder / FILM) if name.startswith(".")]

    # A second run does nothing.
    status, said = _run(folder, tmp_path)
    assert status == 0, said
    assert "already written, and its cuts are unchanged" in said
    assert _state(folder) == after
    # With a cut changed it is made again.
    os.utime(folder / FILM / SHORT)
    status, said = _run(folder, tmp_path)
    assert status == 0 and "written: " + MADE in said


def test_a_file_of_that_name_is_left_alone(folder, tmp_path):
    shutil.copy(folder / FILM / SHORT, folder / FILM / MADE)
    before = _state(folder)
    status, said = _run(folder, tmp_path)
    assert status == 0 and "is already there and was not made by this command" in said
    assert _state(folder) == before


def test_a_file_that_is_not_right_is_not_kept(folder, tmp_path, monkeypatch):
    """A range that begins one second late."""
    before = _state(folder)
    plays = phase._plays

    def late(pairs, added=None):
        whole, other = plays(pairs, added)
        atoms = [atom._replace(start=atom.start + 1, end=atom.end + 1)
                 if at == 1 else atom for at, atom in enumerate(other.atoms)]
        return [whole, other._replace(atoms=tuple(atoms))]
    monkeypatch.setattr(phase, "_plays", late)
    said: list[str] = []
    phase.report(str(folder), "films", str(tmp_path), said.append, library=False, write=True)
    assert any("the finished file is not right" in line for line in said), said
    assert _state(folder) == before


def test_one_frame_too_many_is_found(folder):
    files = [str(folder / FILM / name) for name in (SHORT, LONG)]
    _said, pairs = phase._mapped(files)
    whole, other = phase._plays(pairs)
    longest, found = pairs[0].longest, pairs[0].found
    times = longest.times

    def shown(first, end):
        return editionchapters.Edition(other.name, False, True, tuple(
            editionchapters.Chapter(multicut.edge(times, one), multicut.edge(times, two), "")
            for one, two in ((first, end), *other.frames[1:])))
    first, end = other.frames[0]
    for edition, why in ((shown(first, end), ""), (shown(first, end + 1), "it plays")):
        at = multicut._shown(edition, times)
        assert multicut._picture_wrong(longest, at, pairs[0].film, found).startswith(why)
        assert bool(multicut._picture_wrong(longest, at, pairs[0].film, found)) == bool(why)
    assert isinstance(longest, cutmap.Film) and whole.frames == ((0, len(times)),)


def test_stopped_half_way(folder, tmp_path):
    before = _state(folder)
    argv, env = _command(folder, tmp_path, "-wO", "multicut")
    with subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, env=env,
                          start_new_session=True) as run:
        assert run.stdout is not None
        for line in run.stdout:
            if "checking every frame" in line:
                break
        else:
            pytest.fail("it ended before it was stopped")
        os.killpg(run.pid, signal.SIGINT)
        run.stdout.read()
    time.sleep(0.1)
    assert _state(folder) == before
