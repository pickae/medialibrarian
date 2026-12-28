"""Tests for medialib.lib.filmids: which films TMDb is asked about."""

import pytest

from medialib.lib import filmids, webqueue
from medialib.lib.filmmatch import Film

pytestmark = pytest.mark.pure


class _Match:
    def __init__(self, tmdb=""):
        self.tmdb, self.imdb = tmdb, ""
        self.tag = "{tmdb-%s}" % tmdb if tmdb else ""


@pytest.fixture(autouse=True)
def _key(monkeypatch):
    monkeypatch.setenv("tmdbApiKey", "k")


def test_only_what_titles_do_not_settle_is_asked_about():
    asked = []

    def identify(title, year):
        asked.append(title)
        return _Match("671" if title == "The Stone of Wisdom" else "")

    films = [Film("The Stone of Wisdom", "2001"), Film("Lantern", "2007"),
             Film("Not There", "1990"), Film("Asked Before", "1990"),
             Film("Has An Id", "1990", tmdb="8")]
    ids = filmids.looked_up(films, [Film("The Stone of Sorcery", "2001", tmdb="671"),
                                    Film("Lantern", "2007")],
                            {"Asked Before (1990)": ("", "")}, identify)
    assert asked == ["The Stone of Wisdom", "Not There"]
    assert ids == {"Asked Before (1990)": ("", ""), "Not There (1990)": ("", ""),
                   "The Stone of Wisdom (2001)": ("671", "")}
    assert [filmids.with_ids(film, ids).tmdb for film in films] == [
        "671", "", "", "", "8"]


def test_a_film_tmdb_did_not_answer_about_is_asked_about_again():
    def identify(_title, _year):
        raise webqueue.NoAnswer("TMDb did not answer")
    assert filmids.looked_up([Film("Not There", "1990")], [], {}, identify) == {}


def test_without_a_key_nothing_is_asked(monkeypatch):
    monkeypatch.delenv("tmdbApiKey")
    assert filmids.looked_up([Film("Not There", "1990")], [], {},
                             lambda *a: 1 / 0) == {}
