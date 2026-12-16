"""Asking a model which paper a PDF is - medialib.lib.aipaper."""

from __future__ import annotations

import contextlib
import json

import pytest

from medialib.lib import aipaper, llmclient
from medialib.lib.papers import Creator
from medialib.lib.papersources import Kept

pytestmark = pytest.mark.fs

ANSWER = {"title": "Slow Tides", "authors": ["Ilse Voss", "Tam"],
          "date": "May 2019", "doi": "https://doi.org/10.1234/Tide",
          "arxiv": "", "type": "journalArticle", "venue": "Journal of Tides",
          "url": "https://example.org/tides", "confidence": "high"}


def _parse(**changed):
    return aipaper.parse_answer(json.dumps({**ANSWER, **changed}))


class _Model:
    name = "a model"

    def __init__(self, answer, local=True):
        self.answer = answer
        self.local = local
        self.asked = []

    @contextlib.contextmanager
    def serving(self, _log):
        yield self

    def sees_images(self):
        return True

    def searching(self, _purpose):
        return self

    def ask(self, _system, user, _tally, images=()):
        self.asked.append(user)
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


class TestItsAnswer:
    def test_a_sure_one_is_a_paper(self):
        paper = _parse()
        assert paper.creators == [Creator("Ilse", "Voss"), Creator("", "Tam")]
        assert (paper.date, paper.doi) == ("2019-05", "10.1234/tide")
        assert paper.fields == {"publicationTitle": "Journal of Tides"}

    @pytest.mark.parametrize("changed", [
        {"confidence": "unsure"}, {"confidence": None}, {"title": ""},
        {"authors": []}, {"authors": "Ilse Voss"}])
    def test_any_other_is_none(self, changed):
        assert _parse(**changed) is None

    def test_what_is_not_json_is_none(self):
        assert aipaper.parse_answer("I could not find it.") is None

    def test_a_type_and_an_address_it_made_up_are_dropped(self):
        paper = _parse(type="scroll", url="file:///etc/passwd")
        assert (paper.item_type, paper.url) == ("document", "")


class TestAsking:
    def ask(self, monkeypatch, *models, switch="on", text="Slow Tides"):
        monkeypatch.setenv(aipaper.SWITCH_VARIABLE, switch)
        return aipaper.identify("a.pdf", text, searchers=models,
                                log=lambda _line: None)

    def test_the_next_model_is_asked_where_one_fails(self, monkeypatch):
        down = _Model(llmclient.LlmError("down"))
        found = self.ask(monkeypatch, down, _Model(json.dumps(ANSWER)))
        assert down.asked and found.title == "Slow Tides"

    def test_the_setting_turns_it_off(self, monkeypatch):
        model = _Model(json.dumps(ANSWER))
        assert self.ask(monkeypatch, model, switch="off") is None
        assert not model.asked

    def test_a_page_without_text_is_not_asked_about(self, monkeypatch):
        model = _Model(json.dumps(ANSWER))
        assert self.ask(monkeypatch, model, text=" \n") is None
        assert not model.asked

    def test_only_the_opening_is_sent(self, monkeypatch):
        model = _Model(json.dumps(ANSWER))
        self.ask(monkeypatch, model, text="tide " * 5000)
        assert len(model.asked[0]) < 3500


class TestWhatIsKept:
    """A second run writes what the first one showed."""

    def test_a_paper_named_is_not_asked_for_again(self, monkeypatch, tmp_path):
        monkeypatch.setenv(aipaper.SWITCH_VARIABLE, "on")
        model = _Model(json.dumps(ANSWER))
        first, second = (aipaper.identify(
            "a.pdf", "Slow Tides", searchers=[model], kept=Kept(str(tmp_path)),
            log=lambda _line: None) for _ in range(2))
        assert first == second and len(model.asked) == 1

    def test_one_it_was_unsure_of_is(self, monkeypatch, tmp_path):
        monkeypatch.setenv(aipaper.SWITCH_VARIABLE, "on")
        model = _Model(json.dumps({**ANSWER, "confidence": "unsure"}))
        for _ in range(2):
            aipaper.identify("a.pdf", "Slow Tides", searchers=[model],
                             kept=Kept(str(tmp_path)), log=lambda _line: None)
        assert len(model.asked) == 2

    def test_a_page_read_once_is_not_read_again(self, monkeypatch, tmp_path):
        monkeypatch.setenv(aipaper.READ_SWITCH_VARIABLE, "on")
        (tmp_path / "1.jpg").write_bytes(b"page")
        model = _Model(json.dumps(TestReadingAPage.SEEN))
        for _ in range(2):
            assert aipaper.read_page(
                "a.pdf", [str(tmp_path / "1.jpg")], lookers=[model],
                kept=Kept(str(tmp_path / "kept")))
        assert len(model.asked) == 1


class TestReadingAPage:
    SEEN = {"is_paper": True, "title": "Slow Tides",
            "authors": ["Ilse Voss", ""], "doi": "10.1234/Tide", "arxiv": ""}

    @pytest.fixture(autouse=True)
    def page(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        (tmp_path / "1.jpg").touch()

    def read(self, monkeypatch, *models, switch="on", **more):
        monkeypatch.setenv(aipaper.READ_SWITCH_VARIABLE, switch)
        return aipaper.read_page("a.pdf", ["1.jpg"], lookers=models,
                                 log=lambda _line: None, **more)

    def test_what_is_printed_comes_back(self, monkeypatch):
        assert self.read(monkeypatch, _Model(json.dumps(self.SEEN))) == (
            aipaper.Reading(True, "Slow Tides", ("Ilse Voss",),
                            "10.1234/tide"))

    @pytest.mark.parametrize("answer", ["It is a paper.", "{}", "[]",
                                        '{"is_paper": "yes"}'])
    def test_an_answer_of_another_shape_is_none(self, monkeypatch, answer):
        assert self.read(monkeypatch, _Model(answer)) is None

    def test_the_setting_turns_it_off(self, monkeypatch):
        model = _Model(json.dumps(self.SEEN))
        assert self.read(monkeypatch, model, switch="off") is None
        assert not model.asked

    def test_what_may_be_private_stays_on_the_machine(self, monkeypatch):
        hosted = _Model(json.dumps(self.SEEN), local=False)
        assert self.read(monkeypatch, hosted, private=True) is None
        assert not hosted.asked
        assert self.read(monkeypatch, hosted, _Model(json.dumps(self.SEEN)),
                         private=True)
