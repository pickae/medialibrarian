"""Tests for medialib.lib.treewalk - every entry below a directory, in find's
order, without following a link and without stopping at a folder it cannot
list."""

import os
import sys

import pytest

from medialib.lib import treewalk


def _walk(top):
    return [os.path.relpath(entry.path, top).replace(os.sep, "/")
            for entry in treewalk.entries_below(str(top))]


def test_a_subdirectory_is_descended_into_where_it_stands(tmp_path):
    """One entry per folder, so readdir order cannot hide the answer: the
    folder's own contents come straight after it."""
    (tmp_path / "a" / "b").mkdir(parents=True)
    (tmp_path / "a" / "b" / "film.mkv").write_text("")
    assert _walk(tmp_path) == ["a", "a/b", "a/b/film.mkv"]


def test_every_kind_of_entry_is_yielded(tmp_path):
    (tmp_path / "folder").mkdir()
    (tmp_path / "file").write_text("")
    assert sorted(_walk(tmp_path)) == ["file", "folder"]


def test_a_top_that_cannot_be_listed_yields_nothing(tmp_path):
    assert _walk(tmp_path / "missing") == []


@pytest.mark.skipif(sys.platform == "win32",
                    reason="making a symlink needs a privilege the CI "
                           "account does not have")
def test_a_link_is_yielded_but_not_followed(tmp_path):
    (tmp_path / "real").mkdir()
    (tmp_path / "real" / "inside").write_text("")
    os.symlink(tmp_path / "real", tmp_path / "link")
    assert sorted(_walk(tmp_path)) == ["link", "real", "real/inside"]


@pytest.mark.skipif(sys.platform == "win32" or os.geteuid() == 0,
                    reason="a folder its owner cannot list is POSIX's, and "
                           "root lists it anyway")
def test_a_folder_it_cannot_list_is_yielded_and_passed_over(tmp_path):
    """lost+found on an ext4 drive is root's alone."""
    closed = tmp_path / "lost+found"
    closed.mkdir()
    (closed / "hidden").write_text("")
    (tmp_path / "film.mkv").write_text("")
    closed.chmod(0o000)
    try:
        assert sorted(_walk(tmp_path)) == ["film.mkv", "lost+found"]
    finally:
        closed.chmod(0o700)


def test_the_entry_just_handed_over_may_be_removed(tmp_path):
    for name in ("a", "b", "c"):
        (tmp_path / name).write_text("")
    seen = []
    for entry in treewalk.entries_below(str(tmp_path)):
        seen.append(entry.name)
        os.unlink(entry.path)
    assert sorted(seen) == ["a", "b", "c"]


def _frames():
    frame, count = sys._getframe(), 0
    while frame is not None:
        frame, count = frame.f_back, count + 1
    return count


def test_a_tree_deeper_than_the_recursion_limit(tmp_path, monkeypatch):
    """The limit is lowered rather than the tree deepened past it: a path
    a thousand folders deep is longer than macOS's PATH_MAX."""
    depth = 60
    monkeypatch.chdir(tmp_path)
    os.makedirs(os.path.join(*["d"] * depth))
    limit = sys.getrecursionlimit()
    sys.setrecursionlimit(_frames() + 20)
    try:
        count = sum(1 for _ in treewalk.entries_below("."))
    finally:
        sys.setrecursionlimit(limit)
    assert count == depth


def test_mirror_folders_lays_the_output_out_like_the_input(tmp_path):
    source = tmp_path / "in"
    (source / "a" / "b").mkdir(parents=True)
    (source / "c").mkdir()
    (source / "a" / "file.txt").write_text("x")
    treewalk.mirror_folders(str(source), str(tmp_path / "out"))
    made = sorted(os.path.relpath(parent, tmp_path / "out")
                  for parent, _dirs, _files in os.walk(tmp_path / "out"))
    assert made == [".", "a", os.path.join("a", "b"), "c"]
    assert not (tmp_path / "out" / "a" / "file.txt").exists()


@pytest.mark.fs
class TestHoldingOutDiscs:
    """The inside of a disc folder, passed over by every walk that asks while
    an ingest holds discs out: the disc is kept as it came."""

    @pytest.fixture
    def disc(self, tmp_path):
        folder = tmp_path / "Films" / "Nightfall Harbour (1987)"
        (folder / "VIDEO_TS").mkdir(parents=True)
        (folder / "VIDEO_TS" / "VTS_01_1.VOB").write_bytes(b"x")
        (folder / "AUDIO_TS").mkdir()
        (tmp_path / "Films" / "Other" / "Certificate").mkdir(parents=True)
        return folder

    def test_the_structure_is_inside_and_the_disc_s_folder_is_not(self, disc):
        assert treewalk.is_disc_root(str(disc))
        assert treewalk.in_disc_structure(str(disc / "VIDEO_TS" / "x.VOB"))
        assert treewalk.in_disc_structure(str(disc / "AUDIO_TS"))
        assert not treewalk.in_disc_structure(str(disc))
        # a CERTIFICATE folder counts only beside a disc's structure
        assert not treewalk.in_disc_structure(
            str(disc.parent / "Other" / "Certificate"))

    def test_held_out_only_while_asked(self, disc):
        inside = str(disc / "VIDEO_TS")
        assert not treewalk.is_held_out(inside)
        with treewalk.holding_out_discs():
            assert treewalk.is_held_out(inside)
            listed = {entry.name for entry in
                      treewalk.entries_below(str(disc.parent))}
        assert not treewalk.is_held_out(inside)
        assert "VTS_01_1.VOB" not in listed
        assert "Nightfall Harbour (1987)" in listed
