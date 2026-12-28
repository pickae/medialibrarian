"""The change of quality a stretch of film gets, and that the film stays as large as it
was: pure arithmetic, and the scoring with its encodes stood in for."""

from __future__ import annotations

import os
import random

import pytest

from medialib.lib import encodescore, scenequality
from medialib.lib.scenequality import Film, Look

pytestmark = pytest.mark.pure


def _looks(scores, rates, halves=6.0):
    share = 2 ** (-scenequality.HARDER / halves)
    return [(Look(score, rate), Look(score - 1, rate * share))
            for score, rate in zip(scores, rates, strict=True)]


@pytest.mark.parametrize("score,change", [
    (40.0, 0), (39.5, -2), (38.0, -3), (30.0, -3), (40.6, 2), (43.0, 5), (40.1, 0)])
def test_a_stretch_moves_towards_the_film_s_middle(score, change):
    assert scenequality.change_for(score, 40.0) == change


def test_how_the_size_follows_the_level():
    assert scenequality.halving([(100, 50), (300, 150)]) == pytest.approx(5)
    # The large moments count for more.
    assert scenequality.halving([(1000, 500), (10, 9)]) < 6
    assert scenequality.halving([(100, 100)]) == scenequality.halving([(0, 0)]) == 100


@pytest.mark.parametrize("changes,rates,halves,step", [
    ([0, 0], [1, 1], 6, 0),
    ([5, 5], [1, 1], 6, 0),
    ([-3, 3], [1, 1], 6, 1),
    ([-3, 5], [10, 1], 6, 3),
])
def test_the_film_s_step(changes, rates, halves, step):
    assert scenequality.film_step(changes, rates, halves) == step

    def size(by):
        return sum(rate * 2 ** (-(change + by) / halves)
                   for change, rate in zip(changes, rates, strict=True)) / sum(rates)
    assert size(step) <= scenequality.AIM + 1e-9
    assert not step or size(step - 1) > scenequality.AIM


class TestTheAccount:
    def test_hard_scenes_at_the_end_move_the_later_ones_up(self):
        """The moments that speak for the film missed how much of it is hard."""
        film = Film(_looks([40] * 20, [1.0] * 20))
        assert film.step == 0
        changes = [film.settle([Look(40, 1.0)], 20) for _ in range(5)]
        changes += [film.settle([Look(38, 4.0)], 20) for _ in range(20)]
        assert changes[:5] == [0] * 5
        assert changes[5] == -3 and changes[-1] == -1
        # As far as two steps go.
        assert film.extra == scenequality.MOST_EXTRA
        assert film.growth < 2 ** (1.5 / 6)

    def test_the_step_is_taken_back(self):
        film = Film(_looks([40] * 20, [1.0] * 20))
        film.settle([Look(38, 1.0)], 20)
        assert film.extra == 1
        while film.growth > 1:
            film.settle([Look(41, 1.0)], 20)
        assert film.extra == 0

    def test_a_stretch_that_could_not_be_scored_is_the_middle_one(self):
        film = Film(_looks([38, 40, 40, 42], [5, 1, 1, 1]))
        assert film.step > 0
        assert film.settle([], 20) == film.step
        assert film.growth == 1.0

    def test_films_stay_about_as_large(self):
        """Films put together at random: hard scenes are large ones, in runs."""
        chance = random.Random(7)
        over = 0
        for _ in range(300):
            halves = chance.uniform(4, 12)
            scenes, score = [], 40.0
            for _ in range(150):
                score = 40 + 0.7 * (score - 40) + chance.gauss(0, 0.8)
                scenes.append((score, 2 ** ((40 - score) / 2 + chance.gauss(0, 0.5))))
            film = Film(_looks(*zip(*scenes[::8], strict=True), halves=halves))
            changes = [film.settle([Look(*one)], 25) for one in scenes]
            size = (sum(rate * 2 ** (-change / halves) for change, (_, rate)
                        in zip(changes, scenes, strict=True))
                    / sum(rate for _, rate in scenes))
            over += size > 1.05
        assert over <= 3


class TestTheScorer:
    def test_both_sides_are_filtered_alike_and_nothing_is_left(self, tmp_path,
                                                               monkeypatch):
        seen = {}

        def encode(source, stretch, args, dest, ffmpeg):
            seen.update(args=args, stretch=stretch)
            return encodescore.Encoded(dest, 4800)

        def score(source, stretch, path, before, ffmpeg):
            seen["before"] = before
            return [40.0, 41.0, 30.0]
        monkeypatch.setattr(encodescore, "encode", encode)
        monkeypatch.setattr(encodescore, "score", score)
        scorer = scenequality.Scorer("film.mkv", 24.0, lambda by: "-crf %d" % (30 + by),
                                     "crop=8:8", str(tmp_path))
        assert scorer.look(12.5, 24, 5) == Look(40.0, 2400.0)
        assert seen["before"] == "hqdn3d=4,crop=8:8"
        assert seen["args"] == "-crf 35 -vf hqdn3d=4,crop=8:8"
        assert seen["stretch"] == (12.5, 48)
        scorer.look(12.5)
        assert seen["before"] == "crop=8:8"
        assert os.listdir(tmp_path) == []

    def test_a_moment_that_cannot_be_encoded_says_nothing(self, tmp_path, monkeypatch):
        monkeypatch.setattr(encodescore, "encode", lambda *_a: None)
        scorer = scenequality.Scorer("film.mkv", 24.0, lambda by: "", "", str(tmp_path))
        assert scorer.look(1.0) is None and os.listdir(tmp_path) == []
