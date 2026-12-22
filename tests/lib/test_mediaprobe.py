"""What ffprobe says about a media file (medialib/lib/mediaprobe.py)."""

from __future__ import annotations

import json
import os

import pytest

from medialib.lib import mediaprobe, toolcapture


@pytest.fixture
def says(monkeypatch):
    """ffprobe answering as told; the list is of what it was run with."""
    asked: list[list[str]] = []

    def answering(text):
        def stdout_of(argv, errors="strict"):
            asked.append(argv)
            return text
        monkeypatch.setattr(toolcapture, "stdout_of", stdout_of)
        return asked
    return answering


def test_the_file_is_named_from_the_root(says):
    asked = says("")
    mediaprobe.output(os.path.join("Name: a", "b.flac"), "-show_format")
    assert asked == [["ffprobe", "-v", "quiet", "-show_format",
                      os.path.abspath(os.path.join("Name: a", "b.flac"))]]


@pytest.mark.parametrize("printed, value", [
    ("flac\naac\n", "flac"), ("48000", "48000"), ("", "")])
def test_a_value_is_the_first_answer(says, printed, value):
    asked = says(printed)
    assert mediaprobe.value("a.mka", "stream=codec_name", "a:0") == value
    assert asked[0][3:5] == ["-select_streams", "a:0"]


@pytest.mark.parametrize("printed, seconds", [
    ("12.5\n", 12.5), ("N/A\n", 0), ("", 0)])
def test_the_length(says, printed, seconds):
    says(printed)
    assert mediaprobe.seconds("a.mka") == seconds


@pytest.mark.parametrize("printed, document", [
    (json.dumps({"streams": []}), {"streams": []}),
    ("", {}), ("not json", {}), ("[1]", {})])
def test_a_document(says, printed, document):
    says(printed)
    assert mediaprobe.document("a.mka", "-show_streams") == document
