"""Beginning in the middle of a long recording that has a cover."""

from __future__ import annotations

import pytest

from medialib.lib import coverseek, ffmpegselect, mediaprobe

LATE = 60000.0
OPTION = ["-dts_delta_threshold", "100000"]


@pytest.fixture
def book(tmp_path, monkeypatch):
    """A recording, and what is said of it and of the ffmpeg in use."""
    said = {"version": "9.1", "attached": "0\n1\n", "asked": 0}

    def output(*_args, **_kwargs):
        said["asked"] += 1
        return said["attached"]

    monkeypatch.setattr(ffmpegselect, "ffmpeg_version",
                        lambda _binary: said["version"])
    monkeypatch.setattr(mediaprobe, "output", output)
    coverseek._affected.cache_clear()
    coverseek._probed.cache_clear()
    path = tmp_path / "book.opus"
    path.write_bytes(b"sound")
    yield str(path), said
    coverseek._affected.cache_clear()
    coverseek._probed.cache_clear()


@pytest.mark.parametrize("version", [
    "9.1", "n9.1.2", "9.2-dev", "10.0", "N-129461-ga2c031c450-20261202", ""])
def test_a_build_that_times_unread_streams_is_told(book, version):
    path, said = book
    said["version"] = version
    assert coverseek.input_options(path, LATE) == OPTION


@pytest.mark.parametrize("version", [
    "7.1.1", "8.0.1-3ubuntu2", "n8.1.4", "9.0", "9.0.3"])
def test_an_earlier_release_is_left_alone(book, version):
    path, said = book
    said["version"] = version
    assert coverseek.input_options(path, LATE) == []


def test_nothing_is_asked_about_the_first_thirteen_hours(book):
    path, said = book
    assert coverseek.input_options(path, 47000.0) == []
    assert said["asked"] == 0


def test_a_recording_without_a_cover_is_left_alone(book):
    path, said = book
    said["attached"] = "0\n"
    assert coverseek.input_options(path, LATE) == []


def test_a_file_that_is_not_there_is_left_alone(book):
    path, _said = book
    assert coverseek.input_options(path + ".gone", LATE) == []


def test_a_recording_is_looked_at_once(book):
    path, said = book
    for place in (LATE, LATE + 100, LATE + 200):
        coverseek.input_options(path, place)
    assert said["asked"] == 1
