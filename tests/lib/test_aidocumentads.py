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
    pdfocr,
    settings,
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

    @pytest.mark.parametrize("pages,expected", [
        ([], ""),
        ([1], "1"),
        ([1, 2, 3], "1-3"),
        ([1, 2, 4, 6, 7, 8], "1-2,4,6-8"),
        ([3, 1, 2, 2], "1-3"),
    ])
    def test_format_page_ranges(self, pages, expected):
        assert aidocumentads.format_page_ranges(pages) == expected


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

    def test_filter_pdf_ads_rewrites_and_respects_guards(self, tmp_path, monkeypatch):
        monkeypatch.setattr(pdfocr, "is_signed", lambda path: "signed" in path)
        src = str(tmp_path / "book.pdf")
        Path(src).write_bytes(b"%PDF-1.7")
        scratch = str(tmp_path / "scratch")
        os.mkdir(scratch)

        rewritten = []

        def fake_render(_pdf, dest_dir):
            out = []
            for i in range(1, 4):
                p = os.path.join(dest_dir, f"page-{i}.jpg")
                Path(p).write_bytes(b"x")
                out.append(p)
            return out

        def fake_rewrite(in_pdf, out_pdf, kept):
            rewritten.append((in_pdf, out_pdf, list(kept)))
            Path(out_pdf).write_bytes(b"trimmed")
            return True

        result, dropped = aidocumentads.filter_pdf_ads(
            src, scratch, doc_name="book",
            check_ads=lambda *_a, **_k: [False, False, True],
            render=fake_render, rewrite=fake_rewrite,
        )
        assert dropped == 1
        assert result == os.path.join(scratch, "trimmed.pdf")
        assert rewritten == [(src, result, [1, 2])]

        # Signed PDF is never modified
        signed = str(tmp_path / "signed.pdf")
        Path(signed).write_bytes(b"%PDF-1.7")
        res_signed, drop_signed = aidocumentads.filter_pdf_ads(
            signed, scratch, doc_name="signed",
            check_ads=lambda *_a, **_k: [False, True, False],
            render=fake_render, rewrite=fake_rewrite,
        )
        assert res_signed == signed and drop_signed == 0

        # Rewrite failure falls back to original PDF
        res_fail, drop_fail = aidocumentads.filter_pdf_ads(
            src, scratch, doc_name="book",
            check_ads=lambda *_a, **_k: [False, True, False],
            render=fake_render, rewrite=lambda *_a: False,
        )
        assert res_fail == src and drop_fail == 0
