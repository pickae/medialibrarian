"""ingest-series -A: episode names no rule can read, read by a model and held
to the catalogue - medialib.cli.ingest_series_names. The model and TMDb are
stood in for; every show is invented."""

import json
import os

import pytest

from medialib.cli import ingest_series_names as seriesreading
from medialib.cli import ingest_series_run as run
from medialib.lib import (
    aiepisodes,
    aiworkname,
    llmroster,
    tmdbclient,
    tvdbclient,
)
from medialib.lib.safety import SkipLog

pytestmark = pytest.mark.fs


def _touch(root, *paths):
    for path in paths:
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"x")


def _files(root):
    return sorted(os.path.relpath(os.path.join(parent, name), root)
                  .replace(os.sep, "/")
                  for parent, _dirs, names in os.walk(root) for name in names)


def _row(file, episode, **more):
    return {"file": file, "title": "Moss Harbour", "year": 2005, "season": 1,
            "episodes": [episode], "confidence": "high", **more}


@pytest.fixture
def model(monkeypatch):
    """TMDb answering for Moss Harbour (2005), and a model whose reply a case
    sets."""
    answers = {
        "/tv/123": {"id": 123, "name": "Moss Harbour",
                    "first_air_date": "2005-03-01",
                    "seasons": [{"season_number": 1, "episode_count": 3}],
                    "external_ids": {}},
        "/tv/123/season/1": {"episodes": [
            {"episode_number": 2, "name": "The Tide"}]},
    }

    def curl(url, params):
        path = url[len(tmdbclient._BASE):]
        if path == "/search/tv":
            hit = dict(params).get("query") == "Moss Harbour"
            return json.dumps({"results": [
                {"id": 123, "name": "Moss Harbour"}] if hit else []})
        return json.dumps(answers.get(path, {"results": []}))

    asked = []
    reply = {"text": ""}

    def ask(task, purpose, instructions, question, log=None, into=None):
        asked.append(question)
        return reply["text"]

    monkeypatch.setenv("tmdbApiKey", "k")
    monkeypatch.delenv("tvdbApiKey", raising=False)
    monkeypatch.setenv("mediaServerNaming", "plex")
    monkeypatch.setenv(aiepisodes.SWITCH_VARIABLE, "on")
    monkeypatch.setattr(tmdbclient, "_curl", curl)
    monkeypatch.setattr(llmroster, "optional", lambda _task: (["model"], ""))
    monkeypatch.setattr(aiworkname, "ask", ask)
    tvdbclient.reset()
    aiepisodes._show_answer.cache_clear()

    def answer(value):
        reply["text"] = json.dumps(value)
        return asked
    return answer


class TestReading:
    def test_a_loose_episode_and_its_sidecar_are_placed(self, tmp_path, model):
        _touch(tmp_path, "mh pt2.mkv", "mh pt2.en.srt")
        model({"files": [_row(1, 2)]})
        assert seriesreading.read_names(str(tmp_path), SkipLog()) == 1
        folder = "Moss Harbour (2005)/Season 01/Moss Harbour (2005) - s01e02"
        assert _files(tmp_path) == [folder + ".en.srt", folder + ".mkv"]

    @pytest.mark.parametrize("row", [
        _row(1, 9), _row(1, 2, season=4), _row(1, 2, confidence="low"),
        _row(1, 2, title="Another Pier"), _row(2, 2), _row(1, 0),
    ])
    def test_what_is_unsure_or_unconfirmed_stays(self, tmp_path, model, row):
        _touch(tmp_path, "mh pt2.mkv")
        model({"files": [row]})
        assert seriesreading.read_names(str(tmp_path), SkipLog()) == 0
        assert _files(tmp_path) == ["mh pt2.mkv"]

    @pytest.mark.parametrize("title", ["Moss Harbour XL", "The Tide"])
    def test_a_show_s_own_folder_says_which_show_it_is(self, tmp_path, model,
                                                       title):
        _touch(tmp_path, "Moss Harbour/Season 01/Moss Harbour S01E01.mkv",
               "Moss Harbour/K/MH XL K 2.mkv")
        model({"files": [_row(1, 2, title=title,
                              year=2009)]})
        assert seriesreading.read_names(str(tmp_path), SkipLog()) == 1
        assert _files(tmp_path) == [
            "Moss Harbour/Season 01/Moss Harbour (2005) - s01e02.mkv",
            "Moss Harbour/Season 01/Moss Harbour S01E01.mkv"]

    def test_a_season_the_name_gives_overrules_the_model(self, tmp_path,
                                                         model):
        _touch(tmp_path, "mh S14 K 2.mkv")
        model({"files": [_row(1, 2)]})
        assert seriesreading.read_names(str(tmp_path), SkipLog()) == 0
        assert _files(tmp_path) == ["mh S14 K 2.mkv"]

    def test_only_what_no_rule_reads_is_asked_about(self, tmp_path, model):
        _touch(tmp_path, "Moss Harbour S01E01.mkv", "S01E03.mkv", "mh 2.mkv",
               "Moss Harbour/Season 01/Episode 1.mkv",
               "Moss Harbour/Season 01/The Tide.mkv",
               "Moss Harbour/K/Series K 4.mkv",
               "Moss Harbour/Featurettes/Making of.mkv")
        groups = seriesreading.unread(str(tmp_path / "Moss Harbour"))
        assert [group.names for group in groups] == [
            ["The Tide.mkv"], ["Series K 4.mkv"]]
        (tmp_path / "Moss Harbour").rename(tmp_path.parent / "aside")
        groups = seriesreading.unread(str(tmp_path))
        assert [group.names for group in groups] == [["S01E03.mkv", "mh 2.mkv"]]

    def test_another_shows_episode_is_not_named_into_a_show(
            self, tmp_path, model):
        show = tmp_path / "Other Pier"
        _touch(show, "Season 01/Other Pier S01E01.mkv", "Season 01/x.mkv")
        model({"files": [_row(1, 2)]})
        assert seriesreading.read_names(str(show), SkipLog()) == 0

    def test_a_longer_title_is_not_taken_for_the_shorter_show(
            self, tmp_path, model):
        """The catalogue would confirm the shorter one as well."""
        _touch(tmp_path, "Moss Harbour XL/Season 01/Moss Harbour XL S01E01.mkv",
               "Moss Harbour XL ser1 tide.mkv")
        model({"files": [_row(1, 2)]})
        assert seriesreading.read_names(str(tmp_path), SkipLog()) == 0
        assert "Moss Harbour XL ser1 tide.mkv" in _files(tmp_path)

    def test_the_fullest_title_the_name_starts_with_is_asked_first(self):
        named = aiworkname.WorkName(("Moss Harbour", "Mooshafen",
                                     "Moss Harbour XL"))
        assert seriesreading._fullest_first(
            "moss.harbour.xl.ser1.mkv", named).titles == (
                "Moss Harbour XL", "Moss Harbour", "Mooshafen")

    def test_an_episode_joins_its_shows_folder(self, tmp_path, model):
        _touch(tmp_path, "Moss Harbour/Season 01/Moss Harbour S01E01.mkv",
               "Moss Harbour ser1 tide.mkv")
        model({"files": [_row(1, 2)]})
        assert seriesreading.read_names(str(tmp_path), SkipLog()) == 1
        assert ("Moss Harbour/Season 01/Moss Harbour (2005) - s01e02.mkv"
                in _files(tmp_path))

    def test_nothing_is_asked_when_off(self, tmp_path, model, monkeypatch):
        monkeypatch.setenv(aiepisodes.SWITCH_VARIABLE, "off")
        _touch(tmp_path, "mh pt2.mkv")
        asked = model({"files": [_row(1, 2)]})
        assert seriesreading.read_names(str(tmp_path), SkipLog()) == 0
        assert asked == []


class TestAShowNoCatalogueKnowsByName:
    def test_is_looked_up_under_the_models_title(self, tmp_path, model):
        show = tmp_path / "Mooshafen"
        _touch(show, "Season 01/Mooshafen S01E02.mkv")
        asked = model({"title": "Moss Harbour", "year": 2005,
                       "confidence": "high"})
        run.tag_shows(str(tmp_path), True, lambda _line: None, SkipLog())
        assert _files(tmp_path) == [
            "Moss Harbour (2005) {tmdb-123}/Season 01/"
            "Moss Harbour (2005) - s01e02 - The Tide.mkv"]
        assert len(asked) == 1

    def test_is_left_where_the_episodes_do_not_fit(self, tmp_path, model):
        _touch(tmp_path / "Mooshafen", "Season 01/Mooshafen S01E08.mkv")
        model({"title": "Moss Harbour", "year": 2005, "confidence": "high"})
        lists = run.tag_shows(str(tmp_path), True, lambda _line: None, SkipLog())
        assert lists["unmatched"] == ["Mooshafen"]
