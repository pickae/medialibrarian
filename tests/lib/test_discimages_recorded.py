"""What MakeMKV says of a real disc that holds a film in two cuts.

`tests/data/discInfo/filmInTwoCuts.txt` has its disc, title and stream lines; the
film's name is invented."""

from __future__ import annotations

import pytest

from medialib.lib import discimages
from tests import blackbox

pytestmark = pytest.mark.pure


@pytest.fixture
def disc():
    return discimages.parse_info((blackbox.DATA / "discInfo" / "filmInTwoCuts.txt")
                                 .read_text(encoding="utf-8"))


def test_the_disc_is_read(disc):
    assert (disc.name, disc.volume) == ("Moss Harbour", "MOSS_HARBOUR")
    film = max(disc.titles, key=lambda title: title.seconds)
    assert (film.seconds, film.chapters, film.height) == (10256, 28, 2160)
    assert film.source == "00391.mpls"


def test_the_longer_cut_is_the_film_and_the_shorter_a_version_of_it(disc):
    planned = discimages.plan([disc])
    assert not planned.refused
    sources = {title.index: title.source for title in disc.titles}
    assert [(sources[pick.title], pick.role) for pick in planned.picks] == [
        ("00391.mpls", "main"), ("00389.mpls", "version"), ("00105.mpls", "extra")]
