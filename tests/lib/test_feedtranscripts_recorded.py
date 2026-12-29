"""Speech-recognition captions as YouTube writes them, which say every line two
or three times. In `tests/data/captions` the timing and the markup are real and
the words are placeholders."""

from __future__ import annotations

import shutil

import pytest

from medialib.lib import feedtranscripts
from tests import blackbox

pytestmark = pytest.mark.fs

_FIXTURES = blackbox.DATA / "captions"


def test_every_line_is_kept_once(tmp_path):
    shutil.copy(_FIXTURES / "speechRecognition.vtt", tmp_path / "talk.en-orig.vtt")
    kept = feedtranscripts.choose(str(tmp_path / "talk.opus"), ["en"])
    assert kept == (str(tmp_path / "talk.srt"), "en-orig")
    assert (tmp_path / "talk.srt").read_text(encoding="utf-8") \
        == (_FIXTURES / "speechRecognition.srt").read_text(encoding="utf-8")
