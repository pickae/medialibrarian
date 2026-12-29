"""What is published about a film's cuts, held against what was measured."""

from __future__ import annotations

import pytest

from medialib.lib import cutresearch
from medialib.lib.dvdcompare import ListedCut

pytestmark = pytest.mark.pure


@pytest.mark.parametrize("seconds,name", [(7000, "Extended"), (6402.5, "Theatrical"),
                                          (6410, ""), (5000, "")])
def test_a_length_names_a_cut(seconds, name):
    listed = [ListedCut("Extended", 6998), ListedCut("Theatrical", 6400),
              ListedCut("theatrical", 6401), ListedCut("", 6410),
              ListedCut("Unrated", 5001), ListedCut("Festival Cut", 4999)]
    assert cutresearch.name_by_length(seconds, listed) == name


@pytest.mark.parametrize("measured,published,said,contradicts", [
    ((3, 708), (3, 720), "measured: 3 scenes, 11 min 48 s; documented: 3 scenes, about "
     "12 min 00 s; agrees", False),
    ((1, 20), (0, 70), "measured: 1 scene, 20 s; documented: about 1 min 10 s; agrees", False),
    ((3, 708), (3, 300), "measured: 3 scenes, 11 min 48 s; documented: 3 scenes, about "
     "5 min 00 s; DOES NOT AGREE", True),
    ((3, 708), (3, 0), "", False)])
def test_the_two_lengths_are_compared(measured, published, said, contradicts):
    assert cutresearch.agreement(measured, published) == (said, contradicts)
