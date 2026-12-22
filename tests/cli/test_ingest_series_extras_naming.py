"""A show's extras whose file names say nothing named after what they are -
medialib.cli.ingest_series_extras. The file probe and the model are stood
in for."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

from medialib.cli import ingest_extras
from medialib.cli import ingest_movies_state as runstate
from medialib.cli import ingest_series as rules
from medialib.cli import ingest_series_extras as seriesextras
from medialib.lib import aidiscextras, safety
from medialib.lib.discimages import Title

pytestmark = pytest.mark.fs


def _touch(path, content: bytes = b"x") -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(content)
    return str(path)


def _state(tmp_path):
    return runstate.State(script_dir=str(tmp_path / "data"),
                           fragments_file="", skips=safety.RunSkipLog())


@pytest.fixture
def show(tmp_path):
    folder = tmp_path / "Shows" / "Harbour Watch (2005)"
    for number in (1, 2):
        _touch(folder / "Season 01" / (
            "Harbour Watch (2005) - s01e%02d.mkv" % number), b"e" * 50)
    return folder


@pytest.fixture
def model(monkeypatch):
    stand_in = SimpleNamespace(names={}, asked=[])

    def probe(path, index=0):
        return Title(index, source=os.path.basename(path), seconds=300,
                     size=os.path.getsize(path), height=1080)

    def name_titles(film, year, kind, disc_names, titles, listing=(),
                    on_answer=None, subject="Film", **_more):
        stand_in.asked.append((film, year, kind, subject,
                               sorted(title.source for title in titles)))
        if on_answer:
            on_answer()
        return {title.key: stand_in.names[title.source] for title in titles
                if title.source in stand_in.names}

    monkeypatch.setattr(ingest_extras, "probe", probe)
    monkeypatch.setattr(aidiscextras, "enabled", lambda: True)
    monkeypatch.setattr(aidiscextras, "name_titles", name_titles)
    return stand_in


class TestFinding:
    def test_the_show_s_and_the_seasons_extras_are_found_apart(self, show):
        season = _touch(show / "Season 01" / "Featurettes" / "title_t03.mkv")
        whole = _touch(show / "Extras" / "Harbour Watch (2005)_t07.mkv")
        _touch(show / "Season 01" / "Featurettes" / "Making Waves.mkv")
        found = seriesextras.generic_extras(str(show.parent))
        assert found == {(str(show), 1): [season], (str(show), None): [whole]}


class TestNaming:
    def test_the_model_names_a_season_s_extras_together(self, tmp_path, show,
                                                        model):
        _touch(show / "Season 01" / "Featurettes" / "Extra 01.mkv", b"one")
        _touch(show / "Season 01" / "Featurettes" / "Extra 02.mkv", b"two")
        model.names = {"Extra 01.mkv": "Inside The Harbour"}
        assert seriesextras.name_extras(_state(tmp_path), str(show.parent)) == 1
        assert sorted(os.listdir(show / "Season 01" / "Featurettes")) == [
            "Extra 02.mkv", "Inside The Harbour.mkv"]
        assert model.asked == [("Harbour Watch, season 1", "2005", "bluray",
                                "Show", ["Extra 01.mkv", "Extra 02.mkv"])]
        # what it did not know is not asked about again
        seriesextras.name_extras(_state(tmp_path), str(show.parent))
        assert len(model.asked) == 1

    def test_a_renamed_extra_is_sorted_by_its_new_name(self, tmp_path, show,
                                                       model):
        _touch(show / "Season 01" / "Featurettes" / "title_t03.mkv")
        model.names = {"title_t03.mkv": "Season One Trailer"}
        state = _state(tmp_path)
        seriesextras.name_extras(state, str(show.parent))
        rules.extras_sorted(str(show), state.skips)
        assert os.listdir(show / "Season 01" / "Trailers") == [
            "Season One Trailer.mkv"]
