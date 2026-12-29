"""Asking a model which paper a PDF is - medialib.lib.aipaper."""

from __future__ import annotations

import contextlib
import json

import pytest

from medialib.lib import aipaper, llmclient, llmroster, runcontext
from medialib.lib.papers import Creator, Paper
from medialib.lib.papersources import Kept
from medialib.lib.zotero import Collection, Item, Library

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

    def lanes(self):
        return 1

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

    def test_the_address_given_is_sent_before_the_text(self, monkeypatch):
        monkeypatch.setenv(aipaper.SWITCH_VARIABLE, "on")
        model = _Model(json.dumps(ANSWER))
        aipaper.identify("a.pdf", "Slow Tides", searchers=[model],
                         address="https://example.org/tides",
                         log=lambda _line: None)
        before, _, _ = model.asked[0].partition("## Text")
        assert "https://example.org/tides" in before

    def test_the_links_are_sent_where_there_is_no_address(self):
        links = ["https://example.org/waves"]
        assert links[0] in aipaper.prompt("a.pdf", "Slow Tides", links=links)
        assert links[0] not in aipaper.prompt(
            "a.pdf", "Slow Tides", "https://example.org/tides", links=links)

    def test_what_the_metadata_states_is_sent(self):
        assert "Ilse Voss - Slow Tides" in aipaper.prompt(
            "a.pdf", "text", stated="Ilse Voss - Slow Tides")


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


class TestChoosingCollections:
    @staticmethod
    def _library():
        return Library(
            items=[
                Item("I1", "journalArticle",
                     {"title": "Tidal Resonance in Basins", "date": "2019",
                      "publicationTitle": "Coastal Engineering"},
                     collections=["C2"], tags=[("tides", 0)]),
                Item("I2", "journalArticle",
                     {"title": "Deep Attention Models", "date": "2023"},
                     collections=["C3"]),
            ],
            collections=[
                Collection("C1", "Oceanography"),
                Collection("C2", "Tides", parent="C1"),
                Collection("C3", "Machine Learning"),
            ],
        )

    PAPER = Paper("Slow Tides", [Creator("Ilse", "Voss")], "2021-07",
                  "journalArticle", abstract="We model ocean tides.")

    def test_listing_shows_hierarchy_and_contents(self):
        folders, text = aipaper.folder_listing(self._library())
        assert [path for _k, path in folders] == [
            "Machine Learning", "Oceanography", "Oceanography / Tides"]
        assert "Deep Attention Models (2023)" in text
        assert "Tidal Resonance in Basins (2019) - Coastal Engineering [tides]" in text
        assert "(empty)" in text

    def test_parse_collections_validates_indices_paths_and_confidence(self):
        folders = [("C3", "Machine Learning"), ("C1", "Oceanography"),
                   ("C2", "Oceanography / Tides")]
        assert aipaper.parse_collections(
            '{"folders": [3, 1, 3, 99, true], "confidence": "high"}',
            folders) == ["C2", "C3"]
        assert aipaper.parse_collections(
            '{"folders": ["Oceanography / Tides"], "confidence": "high"}',
            folders) == ["C2"]
        assert aipaper.parse_collections(
            '{"folders": [3], "confidence": "medium"}', folders) == []
        assert aipaper.parse_collections(
            '{"folders": [], "confidence": "high"}', folders) == []
        assert aipaper.parse_collections("not json", folders) is None

    PAPER_ML = Paper("Sparse Attention", [Creator("Ada", "Lin")], "2024",
                     "conferencePaper", abstract="Fast transformers.")

    def test_collection_batch_prompt_lists_folders_once(self):
        _folders, listing = aipaper.folder_listing(self._library())
        text = aipaper.collection_batch_prompt(
            [(self.PAPER, ""), (self.PAPER_ML, "opening words")], listing)
        assert "1. Title: Slow Tides" in text
        assert "2. Title: Sparse Attention" in text
        assert text.count("## Zotero folders and what is already in them") == 1
        assert text.count("Oceanography / Tides") == 1

    def test_parse_collections_batch(self):
        folders = [("C3", "Machine Learning"), ("C1", "Oceanography"),
                   ("C2", "Oceanography / Tides")]
        answer = json.dumps({"items": [
            {"paper": 1, "folders": [3, 99], "confidence": "high"},
            {"paper": 2, "folders": ["Machine Learning"], "confidence": "medium"},
            {"paper": 3, "folders": ["Machine Learning"], "confidence": "high"},
            {"paper": 0, "folders": [1], "confidence": "high"},
            {"paper": 9, "folders": [1], "confidence": "high"},
            {"paper": True, "folders": [1], "confidence": "high"},
        ]})
        assert aipaper.parse_collections_batch(answer, 4, folders) == [
            ["C2"], [], ["C3"], []]
        assert aipaper.parse_collections_batch("not json", 2, folders) is None
        assert aipaper.parse_collections_batch('{"items": {}}', 2, folders) is None

    def test_choose_collections_batch_batches_and_caches(self, monkeypatch, tmp_path):
        monkeypatch.setenv(aipaper.COLLECTION_SWITCH_VARIABLE, "on")
        monkeypatch.setenv(llmroster.PAPER_COLLECTION_BATCH_VARIABLE, "10")
        model = _Model(json.dumps({"items": [
            {"paper": 1, "folders": [3], "confidence": "high"},
            {"paper": 2, "folders": [1], "confidence": "high"},
        ]}))
        kept = Kept(str(tmp_path))
        lib = self._library()
        items = [(self.PAPER, ""), (self.PAPER_ML, "")]
        first = aipaper.choose_collections_batch(
            items, lib, models=[model], kept=kept, log=lambda _l: None)
        second = aipaper.choose_collections_batch(
            items, lib, models=[model], kept=kept, log=lambda _l: None)
        assert first == [["C2"], ["C3"]]
        assert second == [["C2"], ["C3"]]
        assert len(model.asked) == 1
        assert aipaper.choose_collections_batch(
            items[:1], lib, models=[model], kept=kept,
            log=lambda _l: None) == [["C2"]]
        assert len(model.asked) == 1

    def test_another_text_of_the_user_s_is_another_question(
            self, monkeypatch, tmp_path):
        monkeypatch.setenv(aipaper.COLLECTION_SWITCH_VARIABLE, "on")
        systems = []

        class Listening(_Model):
            def ask(self, system, *args, **options):
                systems.append(system)
                return super().ask(system, *args, **options)
        model = Listening(json.dumps({"items": [
            {"paper": 1, "folders": [3], "confidence": "high"}]}))
        kept = Kept(str(tmp_path))
        for text in ("", "Surveys go into {Tides}.", "Surveys go into {Tides}.",
                     "Surveys go nowhere."):
            runcontext.settle(runcontext.INSTRUCTIONS_VARIABLE, text)
            assert aipaper.choose_collections_batch(
                [(self.PAPER, "")], self._library(), models=[model], kept=kept,
                log=lambda _l: None) == [["C2"]]
        plain, first, second = systems
        assert plain == aipaper.COLLECTION_BATCH_SYSTEM
        assert "Surveys go into {Tides}." in first
        assert "Surveys go nowhere." in second

    def test_choose_collections_batch_empty_or_disabled(self, monkeypatch):
        model = _Model('{"items": []}')
        monkeypatch.setenv(aipaper.COLLECTION_SWITCH_VARIABLE, "on")
        assert aipaper.choose_collections_batch(
            [], self._library(), models=[model]) == []
        assert aipaper.choose_collections_batch(
            [(self.PAPER, "")], Library([]), models=[model]) == [[]]
        monkeypatch.setenv(aipaper.COLLECTION_SWITCH_VARIABLE, "off")
        assert aipaper.choose_collections_batch(
            [(self.PAPER, ""), (self.PAPER_ML, "")], self._library(),
            models=[model]) == [[], []]
        assert not model.asked


class TestFindingDate:
    ITEM = Item("I1", "journalArticle",
                {"title": "Slow Tides", "date": "2021",
                 "publicationTitle": "Journal of Tides",
                 "DOI": "10.1234/tide"},
                creators=[Creator("Ilse", "Voss")])

    @pytest.mark.parametrize("current,candidate,expected", [
        ("", "2021", "2021"),
        ("", "2021-07-05", "2021-07-05"),
        ("2021", "2021-07", "2021-07"),
        ("2021", "2021-07-05", "2021-07-05"),
        ("2021-07", "2021-07-05", "2021-07-05"),
        ("2021", "2021", ""),
        ("2021", "2022-03-01", ""),
        ("2021-07", "2021-08-05", ""),
        ("2021-07-05", "2021-07", ""),
    ])
    def test_fuller_date(self, current, candidate, expected):
        assert aipaper.fuller_date(current, candidate) == expected

    def test_find_date_asks_and_caches(self, monkeypatch, tmp_path):
        monkeypatch.setenv(aipaper.DATE_SWITCH_VARIABLE, "on")
        model = _Model('{"date": "2021-07-05", "confidence": "high"}')
        kept = Kept(str(tmp_path))
        first = aipaper.find_date(self.ITEM, current="2021",
                                  searchers=[model], kept=kept,
                                  log=lambda _l: None)
        second = aipaper.find_date(self.ITEM, current="2021",
                                   searchers=[model], kept=kept,
                                   log=lambda _l: None)
        assert first == "2021-07-05" and second == "2021-07-05"
        assert len(model.asked) == 1
        assert "Current partial date: 2021" in model.asked[0]

    def test_find_date_rejects_unsure_or_contradicting(self, monkeypatch):
        monkeypatch.setenv(aipaper.DATE_SWITCH_VARIABLE, "on")
        unsure = _Model('{"date": "2021-07-05", "confidence": "unsure"}')
        wrong_year = _Model('{"date": "2022-07-05", "confidence": "high"}')
        assert aipaper.find_date(self.ITEM, current="2021",
                                 searchers=[unsure], log=lambda _l: None) == ""
        assert aipaper.find_date(self.ITEM, current="2021",
                                 searchers=[wrong_year],
                                 log=lambda _l: None) == ""

    def test_find_date_respects_setting(self, monkeypatch):
        monkeypatch.setenv(aipaper.DATE_SWITCH_VARIABLE, "off")
        model = _Model('{"date": "2021-07-05", "confidence": "high"}')
        assert aipaper.find_date(self.ITEM, searchers=[model]) == ""
        assert not model.asked
