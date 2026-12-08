"""medialib/lib/releaseyear.py: which four-digit numbers can be a release year,
and the readings a name with one is asked under."""

import datetime

import pytest

from medialib.lib import releaseyear

pytestmark = pytest.mark.pure

TODAY = datetime.date(2026, 12, 8)


class TestPlausible:
    @pytest.mark.parametrize("year", ["1888", "1999", "2026", "2027"])
    def test_a_year_a_work_can_have(self, year):
        assert releaseyear.plausible(year, TODAY)

    @pytest.mark.parametrize("year", ["1887", "2028", "2049", "2099", "199",
                                      "19999", "20x5", ""])
    def test_one_it_cannot(self, year):
        assert not releaseyear.plausible(year, TODAY)


class TestAsRead:
    def test_a_plausible_year_is_kept(self):
        assert releaseyear.as_read("Moss Harbour", "2005", TODAY) == (
            "Moss Harbour", "2005")

    def test_an_implausible_one_is_the_end_of_the_title(self):
        assert releaseyear.as_read("Moss Harbour", "2099", TODAY) == (
            "Moss Harbour 2099", "")

    def test_no_year_is_left_alone(self):
        assert releaseyear.as_read("Moss Harbour", "", TODAY) == (
            "Moss Harbour", "")


class TestReadings:
    def test_a_plausible_year_is_asked_three_ways_in_order(self):
        assert releaseyear.readings("Moss Harbour", "2019", TODAY) == [
            ("Moss Harbour", "2019"), ("Moss Harbour 2019", ""),
            ("Moss Harbour", "")]

    def test_an_implausible_one_only_as_part_of_the_title(self):
        assert releaseyear.readings("Moss Harbour", "2099", TODAY) == [
            ("Moss Harbour 2099", "")]

    def test_an_undated_title_only_as_itself(self):
        assert releaseyear.readings("Moss Harbour", "", TODAY) == [
            ("Moss Harbour", "")]
