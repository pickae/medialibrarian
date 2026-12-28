"""The stand-in a dry run works on: the names and sizes of a library, and
what became of each file."""

from __future__ import annotations

import os

import pytest

from medialib.lib import standin
from medialib.lib.standin import Change


@pytest.fixture
def library(tmp_path):
    root = tmp_path / "library"
    for name in ("Show/1/01.mkv", "Show/1/02.mkv", "Show/2/01.mkv",
                 "Show/2/sample.mkv", "Show/note.txt"):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
    return root


@pytest.fixture
def double(library, tmp_path):
    return standin.build(str(library), str(tmp_path / "scratch"))


def _move(double, old, new):
    target = os.path.join(double.root, new)
    os.makedirs(os.path.dirname(target), exist_ok=True)
    os.rename(os.path.join(double.root, old), target)


def test_it_has_the_names_and_sizes_and_nothing_in_the_files(library, double):
    assert os.path.basename(double.root) == "library"
    copy = os.path.join(double.root, "Show/1/01.mkv")
    assert os.path.getsize(copy) == len("Show/1/01.mkv")
    with open(copy, "rb") as handle:
        assert not any(handle.read())
    assert double.changes() == []


def test_a_moved_and_a_deleted_file_are_said_and_the_library_is_untouched(
        library, double):
    _move(double, "Show/2/01.mkv", "Show/Season 02/s02e01.mkv")
    os.remove(os.path.join(double.root, "Show/2/sample.mkv"))
    assert double.changes() == [
        Change("Show/2/01.mkv", "Show/Season 02/s02e01.mkv"),
        Change("Show/2/sample.mkv", "")]
    assert (library / "Show/2/sample.mkv").exists()


def test_a_folder_that_went_whole_is_one_change(double):
    _move(double, "Show/1", "Show/Season 01")
    assert double.changes() == [Change("Show/1/", "Show/Season 01/")]


def test_a_folder_merged_into_another_is_its_files(double):
    _move(double, "Show/2/sample.mkv", "Show/1/sample.mkv")
    _move(double, "Show/2/01.mkv", "Show/1/03.mkv")
    assert double.changes() == [
        Change("Show/2/01.mkv", "Show/1/03.mkv"),
        Change("Show/2/sample.mkv", "Show/1/sample.mkv")]


def test_the_contents_are_read_from_the_library(library, double):
    _move(double, "Show/1/01.mkv", "Show/1/s01e01.mkv")
    moved = os.path.join(double.root, "Show/1/s01e01.mkv")
    assert standin.source_of(moved) == moved
    assert not standin.is_standing()
    with double.standing():
        assert standin.is_standing()
        assert standin.source_of(moved) == str(library / "Show/1/01.mkv")
        standin.remark(moved, "because")
    assert double.changes() == [
        Change("Show/1/01.mkv", "Show/1/s01e01.mkv", "because")]


def test_a_folder_that_went_all_but_a_few_is_one_change_beside_theirs(double):
    _move(double, "Show/1/02.mkv", "Show/Specials/x.mkv")
    _move(double, "Show/2/01.mkv", "Show/Season 02/01.mkv")
    _move(double, "Show/2/sample.mkv", "Show/Season 02/sample.mkv")
    _move(double, "Show/note.txt", "Show/Season 02/note.txt")
    assert double.changes() == [
        Change("Show/1/02.mkv", "Show/Specials/x.mkv"),
        Change("Show/2/", "Show/Season 02/"),
        Change("Show/note.txt", "Show/Season 02/note.txt")]


def test_files_that_went_into_a_folder_of_their_own_are_no_folder_s_move(
        double):
    _move(double, "Show/1/01.mkv", "Show/1/Season 01/01.mkv")
    _move(double, "Show/1/02.mkv", "Show/1/Season 01/02.mkv")
    assert double.changes() == [
        Change("Show/1/01.mkv", "Show/1/Season 01/01.mkv"),
        Change("Show/1/02.mkv", "Show/1/Season 01/02.mkv")]
