"""Tests for :mod:`medialib.lib.aidocumentads`."""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from pathlib import Path

import pytest

from medialib.lib import (
    aidocumentads,
    llmclient,
    llmroster,
    modelmeter,
    pdfobjects,
    pdfocr,
    pdfpages,
    settings,
    tooldeps,
)

pytestmark = pytest.mark.pure


class _FakeBound:
    def __init__(self, name: str, answers, *, sees: bool = True,
                 context_window: int = 0) -> None:
        self.name = name
        self.model = name
        self._answers = list(answers)
        self._sees = sees
        self.context_window = context_window
        self.calls: list[dict] = []

    def sees_images(self) -> bool:
        return self._sees

    def lanes(self) -> int:
        return 1

    def ask_pictures(self, system, group_prompt, alone_prompt, images, tally,
                     *, objects=False):
        self.calls.append({
            "system": system,
            "group_prompt": group_prompt,
            "alone_prompt": alone_prompt,
            "images": list(images),
            "objects": objects,
        })
        tally.add(0.1, 42, 100)
        next_item = self._answers.pop(0)
        if isinstance(next_item, Exception):
            raise next_item
        return next_item


class _FakeLlm:
    def __init__(self, bound: _FakeBound) -> None:
        self.name = bound.name
        self._bound = bound

    @contextmanager
    def serving(self, _log):
        yield self._bound


class TestPromptsAndRanges:
    def test_system_prompt_uses_shared_ad_criteria(self):
        lower = aidocumentads.SYSTEM.lower()
        assert "small thumbnails" in lower
        assert "towards the end" in lower
        assert "different color scheme" in lower

    def test_group_and_page_prompts(self):
        gp = aidocumentads.group_prompt(range(1, 5), 20, doc_name="manual")
        assert "pages 1-4 in that order out of a total 20 of manual" in gp
        assert "Image 1 to Image 4" in gp
        pp = aidocumentads.page_prompt(20, 20, doc_name="manual")
        assert "page 20 out of a total 20 of manual" in pp


class TestParseVerdict:
    @pytest.mark.parametrize("answer,expected", [
        ('{"verdict": "ad", "confidence": "high", "why": "backlist grid"}', True),
        ('{"verdict": "ad", "confidence": "medium", "why": "maybe promo"}', False),
        ('{"verdict": "ad", "confidence": "low", "why": "guess"}', False),
        ('{"verdict": "book", "confidence": "high", "why": "body text"}', False),
        ('{"verdict": "unsure", "confidence": "high", "why": "ambiguous"}', False),
        ("not json", False),
    ])
    def test_parse_verdict_requires_high_confidence(self, answer, expected):
        should_drop, _why = aidocumentads.parse_verdict(answer)
        assert should_drop is expected


class TestAreAds:
    def test_batches_and_merges_tally(self, tmp_path, monkeypatch):
        monkeypatch.setattr(llmroster, "batch_size", lambda *_a: 2)
        pages = [str(tmp_path / f"p{i}.jpg") for i in range(1, 4)]
        for p in pages:
            Path(p).write_bytes(b"\xff\xd8\xff")
        bound = _FakeBound("vision", [
            [
                json.dumps({"verdict": "book", "confidence": "high", "why": "text"}),
                json.dumps({"verdict": "ad", "confidence": "high", "why": "promo"}),
            ],
            [
                json.dumps({"verdict": "ad", "confidence": "medium", "why": "maybe"}),
            ],
        ])
        tally = modelmeter.Tally()
        verdicts = aidocumentads.are_ads(
            pages, doc_name="doc", models=[_FakeLlm(bound)], tally=tally,
            prepare=lambda path, _dest: path,
        )
        assert verdicts == [False, True, False]
        assert len(bound.calls) == 2
        assert tally.requests == 2
        assert tally.tokens == 84

    def test_switch_off_skips_models(self, tmp_path, monkeypatch):
        monkeypatch.setenv(aidocumentads.SWITCH_VARIABLE, "off")
        settings.load()
        bound = _FakeBound("vision", [])
        verdicts = aidocumentads.are_ads(
            [str(tmp_path / "p1.jpg"), str(tmp_path / "p2.jpg")],
            models=[_FakeLlm(bound)],
            prepare=lambda path, _dest: path,
        )
        assert verdicts == [False, False]
        assert bound.calls == []

    def test_falls_back_to_next_model_on_error(self, tmp_path, monkeypatch):
        monkeypatch.setattr(llmroster, "batch_size", lambda *_a: 4)
        pages = [str(tmp_path / "p1.jpg"), str(tmp_path / "p2.jpg")]
        broken = _FakeBound("broken", [llmclient.LlmError("down")])
        backup = _FakeBound("backup", [[
            json.dumps({"verdict": "book", "confidence": "high", "why": "ok"}),
            json.dumps({"verdict": "ad", "confidence": "high", "why": "ad"}),
        ]])
        verdicts = aidocumentads.are_ads(
            pages, models=[_FakeLlm(broken), _FakeLlm(backup)],
            prepare=lambda path, _dest: path,
        )
        assert verdicts == [False, True]


@pytest.mark.fs
class TestFilters:
    def test_filter_image_ads_drops_confirmed_and_guards_all_flagged(self):
        pages = ["p1.jpg", "p2.jpg", "p3.jpg"]
        kept, dropped = aidocumentads.filter_image_ads(
            pages, doc_name="doc", check_ads=lambda *_a, **_k: [False, True, False],
        )
        assert kept == ["p1.jpg", "p3.jpg"]
        assert dropped == 1

        # All flagged -> keep all
        kept_all, dropped_all = aidocumentads.filter_image_ads(
            pages, doc_name="doc", check_ads=lambda *_a, **_k: [True, True, True],
        )
        assert kept_all == pages
        assert dropped_all == 0

        # Single page -> never checked
        called = []
        kept_one, dropped_one = aidocumentads.filter_image_ads(
            ["only.jpg"], doc_name="doc",
            check_ads=lambda *_a, **_k: called.append(True) or [True],
        )
        assert kept_one == ["only.jpg"] and dropped_one == 0 and not called

    @pytest.fixture
    def book(self, tmp_path, monkeypatch):
        """A PDF of three pages, how many of them can be drawn, and what was
        kept of it."""
        self.pages, self.drawn, self.kept = 3, 3, []
        self.withdrawn: list[str] = []
        self.said: list[str] = []
        monkeypatch.setattr(aidocumentads, "_log", self.said.append)
        monkeypatch.setattr(aidocumentads, "_detail", self.said.append)
        monkeypatch.setattr(pdfocr, "is_signed", lambda path: "signed" in path)
        monkeypatch.setattr(tooldeps, "tool_present", lambda _tool: True)
        monkeypatch.setattr(pdfpages, "count", lambda _path: self.pages)
        monkeypatch.setattr(pdfpages, "draw", lambda _path, folder, _side: [
            os.path.join(folder, "page-%d.jpg" % number)
            for number in range(1, self.drawn + 1)])

        def keep(_src, dest, kept):
            self.kept.append(list(kept))
            Path(dest).write_bytes(b"trimmed")
            return self.withdrawn

        monkeypatch.setattr(pdfpages, "keep", keep)
        self.scratch = tmp_path / "scratch"
        self.scratch.mkdir()
        return str(tmp_path / "book.pdf")

    def _checked(self, src, *verdicts):
        return aidocumentads.filter_pdf_ads(
            src, str(self.scratch), doc_name="book",
            check_ads=lambda *_a, **_k: list(verdicts))

    def test_ad_pages_of_a_pdf_go(self, book):
        self.withdrawn = ["PDF/A-2b"]
        result = self._checked(book, False, True, False)
        assert result == (str(self.scratch / "trimmed.pdf"), (2,), "")
        assert self.kept == [[1, 3]]
        assert os.listdir(self.scratch) == ["trimmed.pdf"]
        assert len(self.said) == 1 and "PDF/A-2b" in self.said[0]

    def test_every_page_an_ad_keeps_them_all(self, book):
        assert self._checked(book, True, True, True) == (book, (), "")
        assert self.kept == []

    @pytest.mark.parametrize("drawn", [2, 0, 4])
    def test_a_page_that_cannot_be_drawn_keeps_them_all(self, book, drawn):
        self.drawn = drawn
        result = self._checked(book, *[True] + [False] * (drawn - 1))
        assert result.path == book and not result.dropped
        assert "%d of its 3" % drawn in result.unchecked
        assert self.kept == [] and result.unchecked in self.said[0]

    def test_a_pdf_that_cannot_be_opened_is_said(self, book):
        self.pages = 0
        result = self._checked(book, True)
        assert result.path == book and "password" in result.unchecked
        assert result.unchecked in self.said[0]

    def test_a_single_page_is_not_checked_and_nothing_said(self, book):
        self.pages = 1
        assert self._checked(book, True) == (book, (), "")
        assert self.said == []

    def test_a_signed_pdf_is_never_changed(self, book):
        signed = book.replace("book", "signed")
        result = self._checked(signed, False, True, False)
        assert result.path == signed and "signed" in result.unchecked

    def test_one_that_cannot_be_written_stays(self, book, monkeypatch):
        def fails(*_a):
            raise pdfobjects.PdfError("qpdf could not write it")

        monkeypatch.setattr(pdfpages, "keep", fails)
        assert self._checked(book, False, True, False) == (book, (), "")
        assert "qpdf could not write it" in self.said[0]
