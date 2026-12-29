"""A styled ASS subtitle as plain SubRip: karaoke timed by the syllable, a
translation under it, and signs placed on the picture. In
`tests/data/assSubtitles` the timing and the markup are real and the words are
placeholders."""

from __future__ import annotations

import pytest

from medialib.lib import speakersubtitles
from tests import blackbox

pytestmark = pytest.mark.pure

_FIXTURES = blackbox.DATA / "assSubtitles"


def test_the_words_are_left_without_their_markup():
    styled = (_FIXTURES / "karaokeAndSigns.ass").read_text(encoding="utf-8")
    assert speakersubtitles.subrip_text(styled) \
        == (_FIXTURES / "karaokeAndSigns.srt").read_text(encoding="utf-8")
