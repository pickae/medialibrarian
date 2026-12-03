"""Tests for medialib.lib.subtiming - two copies of a film put in sync by
their subtitles' cue starts."""

import random

import pytest

from medialib.lib import plexcompare as pc
from medialib.lib import subtiming

pytestmark = pytest.mark.pure

LENGTH = 5900.0


def _dialogue(seed=1):
    """Cue starts a film's subtitle might have: a line every few seconds."""
    picked = random.Random(seed)
    starts, at = [], 5.0
    while at < LENGTH - 5:
        starts.append(round(at, 3))
        at += picked.uniform(1.5, 7.0)
    return starts


def _other_source(starts, seed=2):
    """The same lines from another subtitle: some split or dropped, each
    start a few frames off."""
    picked = random.Random(seed)
    kept = []
    for start in starts:
        if picked.random() < 0.15:
            continue
        kept.append(start + picked.uniform(-0.06, 0.06))
        if picked.random() < 0.1:
            kept.append(start + picked.uniform(1.0, 2.0))
    return kept


class TestFit:

    def test_logos_in_front_are_the_start(self):
        old = _dialogue()
        new = [start + 21.6 for start in _other_source(old)]
        timing = subtiming.fit(new, old, LENGTH + 21.6, LENGTH)
        assert timing.start == pytest.approx(21.6, abs=0.1)
        assert timing.speed == pytest.approx(1.0, abs=1e-4)

    def test_another_speed_is_found(self):
        """A PAL copy against the film's 23.976: the new copy is slower."""
        speed = 25 / (24000 / 1001)
        old = _dialogue()
        new = [2.0 + start * speed for start in _other_source(old)]
        timing = subtiming.fit(new, old, LENGTH * speed, LENGTH)
        assert timing.speed == pytest.approx(speed, abs=1e-4)
        assert timing.to_new(3000.0) == pytest.approx(2.0 + 3000.0 * speed,
                                                      abs=0.2)

    def test_two_different_films_do_not_fit(self):
        assert subtiming.fit(_dialogue(1), _dialogue(7), LENGTH, LENGTH) is None

    def test_too_few_cues_do_not_fit(self):
        old = _dialogue()[::40]
        assert subtiming.fit(old, old, LENGTH, LENGTH) is None


def test_only_the_full_subtitles_beside_it_are_read(tmp_path):
    for name in ("Film.en.srt", "Film.en.forced.srt", "Film.fr.sdh.srt",
                 "Film.de.srt", "Film.Commentary 1.en.srt", "Other.it.srt"):
        (tmp_path / name).write_text("")
    found = subtiming._sidecars(str(tmp_path / "Film.mkv"))
    assert found == {"en": str(tmp_path / "Film.en.srt"),
                     "de": str(tmp_path / "Film.de.srt")}


def test_no_shared_language_says_so(tmp_path, monkeypatch):
    monkeypatch.setattr(subtiming, "_embedded", lambda _movie: {})
    (tmp_path / "new").mkdir()
    (tmp_path / "old").mkdir()
    (tmp_path / "new" / "Film.en.srt").write_text("")
    (tmp_path / "old" / "Film.fr.srt").write_text("")

    def profile(where):
        return pc.Profile(str(tmp_path / where / "Film.mkv"), LENGTH, 1920,
                          1080, "SDR", (), (), (), 0, False, "")

    assert subtiming.timing_between(profile("new"), profile("old")) == (
        None, "nor do they share a subtitle language")
