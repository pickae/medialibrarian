"""Naming a disc image's titles with a web-searching language model -
medialib.lib.aidiscextras."""

from __future__ import annotations

import contextlib
import json

import pytest

from medialib.lib import aidiscextras, llmclient
from medialib.lib.aidiscextras import Asked

pytestmark = pytest.mark.pure


class _Model:
    model = ""

    def __init__(self, answer, can_search: bool = True) -> None:
        self.answer = answer
        self.can_search = can_search
        self.name = "stand-in"
        self.asked: list[tuple[str, str]] = []
        self.purpose = ""

    def searching(self, purpose: str = ""):
        self.purpose = purpose
        return self if self.can_search else None

    @contextlib.contextmanager
    def serving(self, log, *, announce=True):
        yield self

    def ask(self, system: str, prompt: str, tally=None, images=()):
        self.asked.append((system, prompt))
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


TITLES = [Asked("1:3", "extra", 519, 2, 900_000_000, "00012.mpls",
                "harbour.iso", ("eng",), ("eng", "deu")),
          Asked("1:4", "version", 7900, 30, 33_000_000_000, "00801.mpls")]


def _answer(*titles) -> str:
    return json.dumps({"titles": list(titles), "release": "", "source": ""})


class TestTheAnswer:
    def test_a_sure_name_for_a_title_asked_about_is_taken(self):
        answer = _answer({"key": "1:3", "name": "Harbour  Lights",
                          "confidence": "high"})
        assert aidiscextras.parse_answer(answer, ["1:3"]) == {
            "1:3": "Harbour Lights"}

    @pytest.mark.parametrize("entry", [
        {"key": "1:3", "name": "Harbour Lights", "confidence": "low"},
        {"key": "1:3", "name": "Harbour Lights"},
        {"key": "1:9", "name": "Harbour Lights", "confidence": "high"},
        {"key": "1:3", "name": "  ", "confidence": "high"},
        {"key": "1:3", "name": 7, "confidence": "high"},
        "not an object",
    ])
    def test_anything_else_is_not(self, entry):
        assert aidiscextras.parse_answer(_answer(entry), ["1:3"]) == {}

    def test_a_title_named_twice_keeps_its_first_name(self):
        answer = _answer({"key": "1:3", "name": "One", "confidence": "high"},
                         {"key": "1:3", "name": "Two", "confidence": "high"})
        assert aidiscextras.parse_answer(answer, ["1:3"]) == {"1:3": "One"}

    def test_no_json_is_no_names(self):
        assert aidiscextras.parse_answer("I could not find it", ["1:3"]) == {}


class TestAsking:
    def test_the_prompt_says_what_is_known(self):
        text = aidiscextras.prompt("Nightfall Harbour", "1987", "bluray",
                                   ["NIGHTFALL_HARBOUR"], TITLES,
                                   ["Theatrical trailer (2:50)"])
        assert "Nightfall Harbour (1987)" in text
        assert "Blu-ray" in text
        assert "key 1:3: an extra, 8:39, 2 chapter(s), 0.9 GB, plays " \
               "00012.mpls on harbour.iso; audio eng; subtitles eng, deu" in text
        assert "key 1:4: another cut of the film, 2:11:40" in text
        assert "- Theatrical trailer (2:50)" in text

    def test_the_sure_names_come_back(self):
        model = _Model(_answer({"key": "1:4", "name": "Director's Cut",
                                "confidence": "high"}))
        names = aidiscextras.name_titles(
            "Nightfall Harbour", "1987", "bluray", [], TITLES,
            searchers=[model], log=lambda _line: None)
        assert names == {"1:4": "Director's Cut"}
        assert model.purpose == aidiscextras.PURPOSE

    def test_a_model_that_cannot_search_is_not_asked(self):
        model = _Model(_answer(), can_search=False)
        assert aidiscextras.name_titles(
            "F", "", "dvd", [], TITLES, searchers=[model],
            log=lambda _line: None) == {}
        assert not model.asked

    def test_a_failing_model_is_no_names(self):
        model = _Model(llmclient.LlmError("down"))
        assert aidiscextras.name_titles(
            "F", "", "dvd", [], TITLES, searchers=[model],
            log=lambda _line: None) == {}

    def test_the_setting_turns_it_off(self, monkeypatch):
        monkeypatch.setenv(aidiscextras.SWITCH_VARIABLE, "off")
        model = _Model(_answer())
        assert aidiscextras.name_titles("F", "", "dvd", [], TITLES,
                                        searchers=[model]) == {}
        assert not model.asked

    def test_without_minus_a_no_model_is_asked(self):
        assert aidiscextras.name_titles("F", "", "dvd", [], TITLES) == {}
