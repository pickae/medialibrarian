"""The pure tests of medialib/lib/ratecurves.py.

The curves are made up so that the answer is known in advance: an encoder whose
files are a fixed factor larger at every score has exactly that factor as its
BD-rate.
"""

from __future__ import annotations

import pytest

from medialib.lib import ratecurves

pytestmark = pytest.mark.pure


def _curve(factor=1.0, qualities=range(20, 100, 10)):
    """Score rises with quality, size with score; <factor> scales the size at
    every score."""
    return [ratecurves.Point(q, factor * (0.05 + 0.01 * q), float(q))
            for q in qualities]


class TestTheBdRate:
    def test_the_same_curve_costs_nothing(self):
        assert ratecurves.bd_rate(_curve(), _curve()) == pytest.approx(0)

    @pytest.mark.parametrize("factor", [0.8, 1.05, 1.3])
    def test_a_constant_factor_is_its_own_rate(self, factor):
        assert ratecurves.bd_rate(_curve(factor), _curve()) == pytest.approx(
            factor - 1)

    def test_curves_that_never_meet_in_score_are_not_compared(self):
        low = _curve(qualities=range(0, 30, 10))
        high = _curve(qualities=range(50, 90, 10))
        assert ratecurves.bd_rate(low, high) is None


class TestTheCurves:
    def test_bits_are_summed_before_dividing(self):
        """A large crop weighs what it costs."""
        rows = [("cpu", "5", 60, 100, 100, 70.0),
                ("cpu", "5", 60, 900, 100, 60.0)]
        (point,) = ratecurves.curves(rows)[("cpu", "5")]
        assert point == ratecurves.Point(60, 5.0, 65.0)

    def test_points_are_in_quality_order(self):
        rows = [("gpu", "turbo", q, 10, 10, float(q)) for q in (80, 20, 50)]
        assert [p.quality for p in ratecurves.curves(rows)[("gpu", "turbo")]] == [
            20, 50, 80]


class TestTheLevelForAScore:
    # A CRF: the higher, the worse.
    POINTS = (ratecurves.Point(18, 3.0, 46.0), ratecurves.Point(24, 2.0, 43.0),
              ratecurves.Point(30, 1.0, 41.0))

    @pytest.mark.parametrize("score, level", [(43, 24), (44.5, 21), (42, 27)])
    def test_between_two_levels_it_is_read_off(self, score, level):
        assert ratecurves.level_for_score(self.POINTS, score) == pytest.approx(level)

    def test_past_the_end_it_is_carried_on(self):
        assert ratecurves.level_for_score(self.POINTS, 40) == pytest.approx(33)
