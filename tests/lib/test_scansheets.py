"""Which scanned sheets show two facing pages - medialib.lib.scansheets."""

from __future__ import annotations

import pytest

from medialib.lib import scansheets

pytestmark = pytest.mark.pure

WIDE, HIGH = 240, 30


def _ink(*printed: tuple[int, int], rows: int = HIGH,
         crossed: int = 0) -> bytes:
    """Print in these columns of the first ``rows`` rows, and across the whole
    of the first ``crossed``."""
    return b"".join(bytes(
        200 if row < crossed or (row < rows and any(
            start <= column < end for start, end in printed)) else 0
        for column in range(WIDE)) for row in range(HIGH))


class TestSheet:
    def test_two_pages_with_a_fold(self):
        found = scansheets.sheet(_ink((20, 110), (119, 121), (130, 220)), 1.4)
        assert found.band == pytest.approx((110 / WIDE, 130 / WIDE))
        assert found.fold == pytest.approx(0.5)
        assert found.printed_twice

    def test_a_watermark_can_run_across_both(self):
        found = scansheets.sheet(_ink((20, 110), (130, 220), crossed=5), 1.4)
        assert found.printed_twice and found.fold is None

    def test_the_gap_between_columns_is_narrow(self):
        assert not scansheets.sheet(_ink((20, 116), (124, 220)), 1.4).printed_twice

    def test_a_blank_side_is_not_print(self):
        found = scansheets.sheet(_ink((130, 220)), 1.4)
        assert found.band == (0, 130 / WIDE) and not found.printed_twice

    def test_a_wider_band_off_the_middle_is_not_the_one(self):
        found = scansheets.sheet(_ink((20, 112), (129, 141), (175, 220)), 1.4)
        assert found.band == pytest.approx((112 / WIDE, 129 / WIDE))

    @pytest.mark.parametrize("ink,shape", [
        (_ink((20, 220)), 1.4), (_ink((20, 110), (130, 220)), 0.7),
        (_ink((20, 110), (130, 220)), 2.5), (b"", 1.4)],
        ids=["print all over", "upright", "a strip", "not measured"])
    def test_what_cannot_be_two_pages(self, ink, shape):
        assert scansheets.sheet(ink, shape) is None

    def test_the_other_way_up(self):
        found = scansheets.sheet(_ink((20, 100), (118, 120), (130, 220)), 1.4)
        turned = scansheets.sheet(_ink((20, 110), (120, 122), (140, 220)), 1.4)
        over = found.turned_over()
        assert over.band == pytest.approx(turned.band)
        assert over[2:] == pytest.approx(turned[2:])


PRINTED = scansheets.Sheet(1.4, (0.46, 0.54), None, 0.7, 0.7)
FOLDED = PRINTED._replace(fold=0.51)
BLANK = scansheets.Sheet(1.4, (0.0, 0.48), None, 0.0, 0.7)


def _never(_some):
    raise AssertionError("this is settled")


class TestCuts:
    def test_folds_in_one_place_settle_it_for_all(self):
        sheets = {2: FOLDED, 3: PRINTED, 4: FOLDED, 5: FOLDED, 6: BLANK}
        assert scansheets.cuts(sheets, _never) == {
            2: 0.51, 3: 0.51, 4: 0.51, 5: 0.51, 6: 0.48}

    def test_lines_here_and_there_do_not(self):
        sheets = {number: PRINTED._replace(fold=fold) for number, fold in
                  enumerate((0.42, 0.47, 0.52, 0.58), 1)}
        assert scansheets.cuts(sheets) == {}

    def test_nothing_settles_it_stays(self):
        sheets = dict.fromkeys(range(1, 9), PRINTED)
        assert scansheets.cuts(sheets, lambda _some: []) == {}

    def test_nobody_is_asked_about_blank_sheets(self):
        assert scansheets.cuts({1: BLANK, 2: BLANK}, _never) == {}

    def test_most_of_those_asked_about_speak_for_all(self):
        asked = []

        def proof(some):
            asked.append(list(some))
            return some[1:]
        sheets = {**dict.fromkeys(range(1, 41), PRINTED), 41: BLANK}
        assert set(scansheets.cuts(sheets, proof, _never)) == set(sheets)
        assert len(asked) == 1 and len(asked[0]) == 8

    def test_a_lone_one_speaks_for_itself(self):
        sheets = {4: FOLDED._replace(fold=0.47), 9: BLANK}
        assert scansheets.cuts(sheets, lambda _some: [], lambda some: some) == {
            4: 0.47}
        assert scansheets.cuts({4: PRINTED}, lambda some: some) == {4: 0.5}

    def test_a_sheet_of_another_shape_is_something_else(self):
        sheets = {**dict.fromkeys(range(1, 6), FOLDED),
                  6: PRINTED._replace(shape=1.8)}
        assert 6 not in scansheets.cuts(sheets)


def _table(*words: tuple[str, int, int]) -> str:
    rows = ["level\tpage", "1\t1\t0\t0\t0\t0\t0\t0\t3000\t300\t-1\t"]
    rows += ["5\t1\t1\t1\t1\t1\t%d\t%d\t60\t30\t90\t%s" % (left, top, said)
             for said, left, top in words]
    return "\n".join(rows)


class TestFollow:
    @pytest.mark.parametrize("words", [
        (("14", 200, 50), ("The", 700, 50), ("15", 2700, 60)),
        (("-14-", 700, 50), ("(15)", 2200, 50), ("1", 300, 200))])
    def test_page_numbers(self, words):
        assert scansheets.follow(_table(*words), 0.5)

    @pytest.mark.parametrize("words", [
        (("14", 200, 50), ("16", 2700, 50)),
        (("15", 200, 50), ("14", 2700, 50)),
        (("14", 200, 50), ("15", 2700, 250)),
        (("14", 200, 50), ("15", 900, 50)),
        (("1", 200, 50), ("2", 900, 50), ("3", 1700, 50), ("4", 2500, 50)),
        (("1944", 200, 50), ("1945", 2700, 50)), ()],
        ids=["a gap", "backwards", "not in line", "on one side", "a table",
             "years", "nothing"])
    def test_other_numbers(self, words):
        assert not scansheets.follow(_table(*words), 0.5)
