"""Tests for :mod:`medialib.lib.aidocumentads`."""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from pathlib import Path

import pytest

from medialib.lib import (
    aiads,
    aidocumentads,
    llmroster,
    modelmeter,
    pdfobjects,
    pdfocr,
    pdfpages,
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
                     *, objects=False, reask=None):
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


def _judged(*ads):
    return [aiads.Verdict("ad" if ad else "book", "high") for ad in ads]


def test_a_document_needs_a_sure_verdict():
    verdicts = [aiads.Verdict("ad", "medium"), aiads.Verdict("ad", "high"),
                aiads.Verdict("book", "high")]
    assert aiads.to_drop(verdicts, aidocumentads.KIND,
                         paths=["1.jpg", "2.jpg", "3.jpg"]) == {1}


def test_what_the_check_used_is_counted(tmp_path, monkeypatch):
    monkeypatch.setattr(llmroster, "batch_size", lambda *_a: 2)
    pages = [str(tmp_path / ("p%d.jpg" % number)) for number in (1, 2, 3)]
    answer = json.dumps({"verdict": "book", "confidence": "high"})
    bound = _FakeBound("vision", [[answer, answer], [answer]])
    tally = modelmeter.Tally()
    aidocumentads.verdicts(pages, models=[_FakeLlm(bound)], tally=tally,
                           prepare=lambda path, _dest: path)
    assert (tally.requests, tally.tokens) == (2, 84)


@pytest.mark.fs
class TestFilters:
    def test_filter_image_ads_drops_confirmed_and_guards_all_flagged(self):
        pages = ["p1.jpg", "p2.jpg", "p3.jpg"]
        kept, dropped = aidocumentads.filter_image_ads(
            pages, doc_name="doc", check_ads=lambda *_a, **_k: _judged(False, True, False),
        )
        assert kept == ["p1.jpg", "p3.jpg"]
        assert dropped == 1

        # All flagged -> keep all
        kept_all, dropped_all = aidocumentads.filter_image_ads(
            pages, doc_name="doc", check_ads=lambda *_a, **_k: _judged(True, True, True),
        )
        assert kept_all == pages
        assert dropped_all == 0

        # The named cover stays, whatever the model took it for.
        assert aidocumentads.filter_image_ads(
            ["cover.jpg", "p2.jpg", "p3.jpg", "p4.jpg"], doc_name="doc",
            check_ads=lambda *_a, **_k: _judged(True, True, False, False),
        ) == (["cover.jpg", "p3.jpg", "p4.jpg"], 1)

        # Most pages flagged -> a brochure, or a model that is wrong
        assert aidocumentads.filter_image_ads(
            pages, doc_name="doc",
            check_ads=lambda *_a, **_k: _judged(True, True, False),
        ) == (pages, 0)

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
            check_ads=lambda *_a, **_k: _judged(*verdicts))

    def test_ad_pages_of_a_pdf_go(self, book):
        self.withdrawn = ["PDF/A-2b"]
        result = self._checked(book, False, True, False)
        assert result == (str(self.scratch / "trimmed.pdf"), (2,), "", ())
        assert self.kept == [[1, 3]]
        assert os.listdir(self.scratch) == ["trimmed.pdf"]
        assert len(self.said) == 1 and "PDF/A-2b" in self.said[0]

    def test_every_page_an_ad_keeps_them_all(self, book):
        assert self._checked(book, True, True, True) == (book, (), "", ())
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
        assert self._checked(book, True) == (book, (), "", ())
        assert self.said == []

    def test_pages_without_a_verdict_are_named(self, book):
        def answer(*verdicts):
            return aidocumentads.filter_pdf_ads(
                book, str(self.scratch), doc_name="book",
                check_ads=lambda *_a, **_k: list(verdicts))
        (ad, page) = _judged(True, False)
        assert answer(None, page, None).unjudged == (1, 3)
        assert answer(None, ad, page)[1:] == ((2,), "", (1,))
        result = answer(None, None, None)
        assert result.path == book and "no model" in result.unchecked

    def test_a_signed_pdf_is_never_changed(self, book):
        signed = book.replace("book", "signed")
        result = self._checked(signed, False, True, False)
        assert result.path == signed and "signed" in result.unchecked

    def test_one_that_cannot_be_written_stays(self, book, monkeypatch):
        def fails(*_a):
            raise pdfobjects.PdfError("qpdf could not write it")

        monkeypatch.setattr(pdfpages, "keep", fails)
        result = self._checked(book, False, True, False)
        assert result.path == book and not result.dropped
        assert "qpdf could not write it" in self.said[0]
        assert "qpdf could not write it" in result.unchecked
