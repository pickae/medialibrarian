"""A film renamed after its tags were refreshed: its title and video track
name follow the new file name, written into the file it already is."""

import json
import os
import shutil
import subprocess

import pytest

from medialib.cli import ingest_movies as im
from medialib.cli import ingest_movies_mux as muxphase
from medialib.cli import ingest_movies_phases as phasemodes
from medialib.lib import filmrecord

pytestmark = [
    pytest.mark.media,
    pytest.mark.skipif(
        any(shutil.which(tool) is None
            for tool in ("ffmpeg", "mkvmerge", "mkvpropedit")),
        reason="the title is read and written with the real tools")]

OLD = "A Film 2020 WEB-GROUP"
NEW = "A Film: Subtitle (2020) {imdb-tt0000001}"


def _film(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-f", "lavfi", "-i",
                    "testsrc2=s=64x64:d=1", "-metadata", "title=" + OLD,
                    "-metadata:s:v", "title=" + OLD, str(path)], check=True)
    os.utime(path, (1_000_000_000, 1_000_000_000))
    return path


def _titles(path):
    done = subprocess.run(["mkvmerge", "-J", str(path)], check=True,
                          capture_output=True)
    document = json.loads(done.stdout)
    return (document["container"]["properties"].get("title"),
            document["tracks"][0]["properties"].get("track_name"))


@pytest.fixture(autouse=True)
def _fresh_records():
    filmrecord.reset()
    yield
    filmrecord.reset()


def test_a_renamed_film_is_given_its_new_name_in_place(tmp_path):
    film = _film(tmp_path / NEW / (NEW + ".mkv"))
    before = film.stat()
    muxphase.retitle(str(tmp_path))
    after = film.stat()
    assert _titles(film) == (NEW, NEW)
    assert (after.st_ino, after.st_mtime) == (before.st_ino, before.st_mtime)


def test_a_film_with_its_name_for_a_title_is_not_written_to(
        tmp_path, monkeypatch):
    _film(tmp_path / OLD / (OLD + ".mkv"))
    calls = []
    monkeypatch.setattr(im, "_run", lambda argv: calls.append(argv) or 0)
    muxphase.retitle(str(tmp_path))
    assert calls == []


def test_the_kept_original_and_the_extras_keep_theirs(tmp_path):
    kept = [_film(tmp_path / NEW / (NEW + " (old).mkv")),
            _film(tmp_path / NEW / "Featurettes" / "Making Of.mkv")]
    muxphase.retitle(str(tmp_path))
    assert [_titles(path) for path in kept] == [(OLD, OLD)] * 2


@pytest.mark.parametrize("write", [True, False])
def test_the_tagging_on_its_own_titles_what_it_renames(
        tmp_path, monkeypatch, write):
    monkeypatch.setenv("tmdbApiKey", "stub")
    monkeypatch.setattr(phasemodes.imdbdata, "prepare", lambda *_a: "")
    library = tmp_path / "lib"
    film = _film(library / "A Film (2020)" / "A Film (2020).mkv")
    # Named already, so not one this run renames.
    other = _film(library / NEW / (NEW + ".mkv"))
    ids = tmp_path / "ids.tsv"
    ids.write_text("A Film (2020)\ttt0000002\n", encoding="utf-8")
    assert phasemodes._tags_only("ingest-movies", str(tmp_path / "logs"),
                                 [str(library)], ["lib"], write,
                                 str(ids)) == 0
    named = "A Film (2020) {imdb-tt0000002}"
    if write:
        assert _titles(library / named / (named + ".mkv")) == (named, named)
    else:
        assert _titles(film) == (OLD, OLD)
    assert _titles(other) == (OLD, OLD)
