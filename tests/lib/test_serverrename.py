"""Tests for medialib.lib.serverrename: which folders under a path are renamed,
and that no file is lost doing it."""

import os
import pathlib

import pytest

from medialib.lib import servernames, serverrename

pytestmark = pytest.mark.fs

T = "Moss (1999) {imdb-tt0000001}"
SQUARE = "Moss (1999) [imdbid-tt0000001]"


@pytest.fixture
def library(tmp_path):
    root = tmp_path / "library"
    root.mkdir()

    def make(*paths):
        for path in paths:
            file = root / path
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(path)
        return root
    return make


def _tree(root):
    return {path.relative_to(root).as_posix(): path.read_text()
            for path in sorted(root.rglob("*")) if path.is_file()}


def _run(tmp_path, folders):
    return serverrename.carry_out(folders, lambda name: str(tmp_path / name))


def _planned(folders):
    return [(os.path.basename(old), os.path.basename(new))
            for old, new in serverrename.expected(folders)]


def _versions(folder=T):
    return ["%s/%s%s" % (folder, T, end) for end in (
        ".mkv", " {edition-DC}.mkv", " {edition-DC}.en.srt")]


@pytest.mark.parametrize("below", ["", "Films", "Films/" + T])
def test_a_film_is_found_from_the_library_down(library, tmp_path, below):
    root = library(*("Films/" + path for path in _versions()))
    before = _tree(root)
    folders = serverrename.plan([str(root / below)], servernames.JELLYFIN)
    assert _tree(root) == before
    moved = _run(tmp_path, folders)
    assert not moved.failed
    assert _tree(root) == {
        "Films/%s/%s%s" % (T, T, end): before["Films/%s/%s%s" % (T, T, was)]
        for end, was in ((".mkv", ".mkv"), (" - DC.mkv", " {edition-DC}.mkv"),
                         (" - DC.en.srt", " {edition-DC}.en.srt"))}
    assert serverrename.plan([str(root / below)], servernames.JELLYFIN) == []


def test_each_rename_is_written_down(library, tmp_path):
    root = library(*_versions())
    moved = _run(tmp_path, serverrename.plan([str(root)], servernames.JELLYFIN))
    (log,) = tmp_path.glob("videoserver-sync-renames-*.tsv")
    assert [tuple(line.split("\t")) for line in log.read_text().splitlines()] \
        == list(moved.done)


def test_the_folder_goes_last_and_a_file_is_followed_through_both(library, tmp_path):
    root = library(*_versions("Moss (1999)"))
    folders = serverrename.plan([str(root)], servernames.JELLYFIN)
    steps = serverrename.expected(folders)
    was = str(root / "Moss (1999)" / (T + " {edition-DC}.mkv"))
    now = str(root / T / (T + " - DC.mkv"))
    assert steps[-1][0] == str(root / "Moss (1999)")
    assert serverrename.now_at(was, steps) == now
    assert list(_run(tmp_path, folders).done) == steps
    assert pathlib.Path(now).is_file()


def test_a_file_is_renamed_alone_and_the_others_are_named(library, tmp_path):
    root = library(*_versions("Moss (1999)"))
    folder = root / "Moss (1999)"
    (one,) = serverrename.plan([str(folder / (T + " {edition-DC}.mkv"))],
                               servernames.JELLYFIN)
    assert _planned([one]) == [(T + " {edition-DC}.en.srt", T + " - DC.en.srt"),
                               (T + " {edition-DC}.mkv", T + " - DC.mkv")]
    assert one.beside == ["Moss (1999)"]


def test_a_path_in_another_is_not_renamed_twice(library, tmp_path):
    root = library(*_versions())
    assert len(serverrename.plan([str(root), str(root / T), str(root / T / (
        T + ".mkv"))], servernames.JELLYFIN)) == 1


def test_a_name_that_is_taken_keeps_the_file_and_the_folder(library, tmp_path):
    root = library(*_versions("Moss (1999)"))
    folders = serverrename.plan([str(root)], servernames.JELLYFIN)
    # Came to be there after the plan was made.
    taken = root / "Moss (1999)" / (T + " - DC.mkv")
    taken.write_text("another")
    moved = _run(tmp_path, folders)
    assert [os.path.basename(path) for path, _why in moved.failed] == [
        T + " {edition-DC}.mkv"]
    assert "there already" in moved.failed[0][1]
    assert taken.read_text() == "another"
    assert (root / "Moss (1999)" / (T + " {edition-DC}.mkv")).is_file()


def test_a_name_another_file_gives_up_can_be_taken(library, tmp_path):
    root = library("F/a.mkv", "F/b.mkv")
    moved = _run(tmp_path, [serverrename.Folder(
        str(root / "F"), servernames.Renames("F", [("a.mkv", "b.mkv"),
                                                   ("b.mkv", "c.mkv")]))])
    assert not moved.failed
    assert _tree(root) == {"F/b.mkv": "F/a.mkv", "F/c.mkv": "F/b.mkv"}


def test_plex_gets_its_brackets_on_films_and_shows_and_its_extras(library, tmp_path):
    show = "Show (2005) [tvdbid-5]"
    root = library("Films/%s/%s.mkv" % (SQUARE, SQUARE), "Films/%s/clips/a.mkv" % SQUARE,
                   *("TV/%s/Season 01/Show S01E0%d Title.mkv" % (show, n) for n in (1, 2)),
                   "TV/%s/Season 01/extras/b.mkv" % show, "TV/%s/Extra/c.mkv" % show)
    moved = _run(tmp_path, serverrename.plan([str(root)], servernames.PLEX))
    assert not moved.failed
    assert sorted(_tree(root)) == sorted([
        "Films/%s/Other/a.mkv" % T, "Films/%s/%s.mkv" % (T, T),
        "TV/Show (2005) {tvdb-5}/Other/c.mkv",
        "TV/Show (2005) {tvdb-5}/Season 01/Other/b.mkv",
        *("TV/Show (2005) {tvdb-5}/Season 01/Show S01E0%d Title.mkv" % n
          for n in (1, 2))])
    assert serverrename.plan([str(root)], servernames.PLEX) == []


def test_the_shows_of_plex_are_left_alone_for_jellyfin(library):
    root = library(*("Show (2005) {tvdb-5}/Season 01/Show (2005) - s01e0%d - A.mkv" % n
                     for n in (1, 2)))
    assert serverrename.plan([str(root)], servernames.JELLYFIN) == []


def test_a_shelf_of_loose_films_and_a_disc_are_left_alone(library):
    root = library("Films/Moss (1999).mkv", "Films/Reed (2001).mkv",
                   "Films/Fern (2003)/BDMV/STREAM/00001.m2ts")
    for layout in (servernames.JELLYFIN, servernames.PLEX):
        assert serverrename.plan([str(root)], layout) == []


def test_a_folder_with_another_film_in_it_is_pointed_out(library):
    root = library(*_versions(), T + "/Reed (2001).mkv")
    (one,) = serverrename.plan([str(root)], servernames.JELLYFIN)
    assert one.renames.why and serverrename.expected([one]) == []


def test_extras_whose_new_folder_is_there_already_are_pointed_out(library):
    root = library(T + "/" + T + ".mkv", T + "/clips/a.mkv", T + "/extras/a.mkv")
    (one,) = serverrename.plan([str(root)], servernames.PLEX)
    assert _planned([one]) == [("clips", "Other")]
    assert '"extras" is not read' in one.renames.notes[0]
