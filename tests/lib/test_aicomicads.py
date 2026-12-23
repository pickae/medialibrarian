"""Tests for :mod:`medialib.lib.aicomicads` and :func:`convert_comics.apply_book_phases`."""

from __future__ import annotations

import json
import os
from contextlib import contextmanager

import pytest

from medialib.cli import convert_comics as cc
from medialib.lib import aicomicads, settings
from medialib.lib.comicchapters import ComicChapter

pytestmark = pytest.mark.pure


class _FakeBound:
    """Minimal stand-in for a serving :class:`llmclient.Llm`."""

    def __init__(self, name: str, answers, *, sees: bool = True,
                 context_window: int = 0) -> None:
        self.name = name
        self.model = name
        self._answers = list(answers)
        self._sees = sees
        self.context_window = context_window
        self.calls: list[dict] = []

    def lanes(self):
        return 1

    def sees_images(self) -> bool:
        return self._sees

    def ask_pictures(self, system, group_prompt, alone_prompt, images, tally,
                     *, objects=False):
        self.calls.append({
            "system": system,
            "group_prompt": group_prompt,
            "alone_prompt": alone_prompt,
            "images": list(images),
            "objects": objects,
        })
        tally.requests += 1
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


class TestPromptAndChapters:
    def test_system_prompt_covers_requested_ad_patterns(self):
        lower = aicomicads.SYSTEM.lower()
        assert "small thumbnails" in lower
        assert "ongoing series" in lower
        assert "towards the end" in lower
        assert "different color scheme" in lower
        assert "art style" in lower
        assert "distributed the file online" in lower or "distributor" in lower

    def test_group_prompt_gives_contiguous_range_and_total(self):
        text = aicomicads.group_prompt(range(1, 9), 48, book_name="Asterix 01.cbz")
        assert "You are looking at pages 1-8 in that order out of a total 48" in text
        assert "Asterix 01.cbz" in text
        assert "Image 1 to Image 8" in text

    def test_group_prompt_handles_non_contiguous_pages(self):
        text = aicomicads.group_prompt([3, 6, 8], 48)
        assert "You are looking at pages 3, 6, 8 in that order out of a total 48" in text
        assert "Image 1 to Image 3" in text

    def test_chapter_overlap_single_and_spanning(self):
        chapters = [
            ComicChapter(0, "Opening"),
            ComicChapter(20, "The Return"),
            ComicChapter(40, "Finale"),
        ]
        spanning = aicomicads.chapter_overlap(range(17, 25), 48, chapters)
        assert "3 chapters" in spanning
        assert (
            'pages 17-20 (Images 1-4): Chapter 1 "Opening" '
            '(pages 1-20; includes the end of this chapter)'
        ) in spanning
        assert 'pages 21-24 (Images 5-8): Chapter 2 "The Return" (pages 21-40)' in spanning

        single = aicomicads.chapter_overlap([20], 48, chapters)
        assert 'page 20 is in Chapter 1 "Opening" (pages 1-20; end of this chapter)' in single

        assert aicomicads.chapter_overlap(range(1, 9), 48, []) == ""

    def test_prompts_embed_chapter_overlap_when_present(self):
        chapters = [ComicChapter(0, "Part One"), ComicChapter(10, "Part Two")]
        gp = aicomicads.group_prompt([9, 10, 11, 12], 20, chapters=chapters)
        assert 'Chapter 1 "Part One"' in gp
        assert 'Chapter 2 "Part Two"' in gp
        pp = aicomicads.page_prompt(10, 20, chapters=chapters)
        assert 'Chapter 1 "Part One"' in pp
        assert "end of this chapter" in pp


class TestParseVerdict:
    @pytest.mark.parametrize("answer,expected", [
        ('{"verdict": "ad", "confidence": "high", "why": "series cover grid"}', True),
        ('{"verdict": "ad", "confidence": "medium", "why": "scanlator banner"}', True),
        ('{"verdict": "ad", "confidence": "low", "why": "maybe"}', False),
        ('{"verdict": "ad", "confidence": 0.75, "why": "non-string"}', False),
        ('{"verdict": "ad", "why": "missing confidence"}', False),
        ('{"verdict": "book", "confidence": "high", "why": "story panels"}', False),
        ('{"verdict": "unsure", "confidence": "high", "why": "ambiguous"}', False),
        ("not json at all", False),
    ])
    def test_parse_verdict(self, answer, expected):
        should_drop, _why = aicomicads.parse_verdict(answer)
        assert should_drop is expected


class TestAreAds:
    def test_batches_pages_with_range_and_chapters_and_fallback(self, tmp_path, monkeypatch):
        monkeypatch.setenv("comicAdsLlm", "on")
        monkeypatch.setenv("comicAdsBatch", "3")
        settings.load()

        paths = []
        for idx in range(1, 6):
            p = tmp_path / ("%02d.avif" % idx)
            p.write_bytes(b"fake")
            paths.append(str(p))

        chapters = [ComicChapter(0, "Issue 1"), ComicChapter(3, "Issue 2")]
        bound1 = _FakeBound("vision-1", [
            [
                json.dumps({"verdict": "book", "confidence": "high", "why": "cover"}),
                json.dumps({"verdict": "book", "confidence": "high", "why": "story"}),
                "",  # page 3 unanswered -> should fall back to model 2
            ],
            [
                json.dumps({"verdict": "book", "confidence": "high", "why": "story"}),
                json.dumps({"verdict": "ad", "confidence": "high", "why": "uploader banner"}),
            ],
        ])
        bound2 = _FakeBound("vision-2", [
            [json.dumps({"verdict": "ad", "confidence": "medium", "why": "series thumbnail grid"})],
        ])

        verdicts = aicomicads.are_ads(
            paths,
            book_name="Album.cbz",
            chapters=chapters,
            models=[_FakeLlm(bound1), _FakeLlm(bound2)],
            prepare=lambda src, _dest: src,
        )
        assert verdicts == [False, False, True, False, True]
        assert len(bound1.calls) == 2
        assert "pages 1-3 in that order out of a total 5" in bound1.calls[0]["group_prompt"]
        assert 'Chapter 1 "Issue 1"' in bound1.calls[0]["group_prompt"]
        assert "pages 4-5 in that order out of a total 5" in bound1.calls[1]["group_prompt"]
        assert 'Chapter 2 "Issue 2"' in bound1.calls[1]["group_prompt"]
        assert len(bound2.calls) == 1
        assert "page 3" in bound2.calls[0]["group_prompt"]

    def test_off_setting_skips_model(self, tmp_path, monkeypatch):
        monkeypatch.setenv("comicAdsLlm", "off")
        settings.load()
        p = tmp_path / "01.avif"
        p.write_bytes(b"fake")
        bound = _FakeBound("vision-1", [])
        assert aicomicads.are_ads([str(p)], models=[_FakeLlm(bound)]) == [False]
        assert bound.calls == []


class TestDropAdPages:
    def _drop(self, monkeypatch, book, verdicts):
        """The book through the ``ads`` phase, each page judged as told; the
        pages in the order they were shown."""
        shown: list = []

        def judged(pages, **_kwargs):
            shown.extend(os.path.basename(page) for page in pages)
            return verdicts

        monkeypatch.setattr(cc.aicomicads, "resolve_models", lambda: ["model"])
        monkeypatch.setattr(cc.aicomicads, "are_ads", judged)
        result = cc.apply_book_phases(str(book), "Book.cbz", ("ads",))
        return shown, result.ads_dropped

    def test_pages_are_judged_in_reading_order(self, tmp_path, monkeypatch):
        for name, data in (("page_10.avif", b"ten"), ("page_2.avif", b"two"),
                           ("page_1.avif", b"one")):
            (tmp_path / name).write_bytes(data)
        shown, dropped = self._drop(monkeypatch, tmp_path,
                                    [False, False, True])
        assert shown == ["page_1.avif", "page_2.avif", "page_10.avif"]
        assert dropped == 1
        assert [(tmp_path / name).read_bytes()
                for name in sorted(os.listdir(tmp_path))] == [b"one", b"two"]

    def test_a_book_of_nothing_but_ads_keeps_its_pages(self, tmp_path,
                                                       monkeypatch):
        for name in ("page_1.avif", "page_2.avif"):
            (tmp_path / name).write_bytes(b"data")
        _shown, dropped = self._drop(monkeypatch, tmp_path, [True, True])
        assert dropped == 0
        assert len(os.listdir(tmp_path)) == 2

    def test_the_model_is_told_the_folder_the_book_is_in(self, tmp_path,
                                                         monkeypatch):
        (tmp_path / "page_1.avif").write_bytes(b"one")
        told = []
        monkeypatch.setattr(cc.aicomicads, "resolve_models", lambda: ["model"])
        monkeypatch.setattr(
            cc.aicomicads, "are_ads",
            lambda pages, *, book_name, **_kw:
                told.append(book_name) or [False] * len(pages))
        for source_path in ("/comics/Ember Coast/05.cbz", "05.cbz", ""):
            cc.apply_book_phases(str(tmp_path), "05.cbz", ("ads",),
                                 source_path=source_path)
        assert told == ["Ember Coast/05.cbz", "05.cbz", "05.cbz"]
