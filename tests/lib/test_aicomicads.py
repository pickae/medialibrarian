"""Tests for :mod:`medialib.lib.aicomicads` and :func:`convert_comics.apply_book_phases`."""

from __future__ import annotations

import json
import os
from contextlib import contextmanager

import pytest

from medialib.cli import convert_comics as cc
from medialib.lib import aiads, aicomicads, settings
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
                     *, objects=False, reask=None):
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


class TestChapters:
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


class TestVerdicts:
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

        verdicts = aicomicads.verdicts(
            paths,
            book_name="Album.cbz",
            chapters=chapters,
            models=[_FakeLlm(bound1), _FakeLlm(bound2)],
            prepare=lambda src, _dest: src,
        )
        assert [verdict.verdict for verdict in verdicts] == [
            "book", "book", "ad", "book", "ad"]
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
        assert aicomicads.verdicts([str(p)], models=[_FakeLlm(bound)]) == [None]
        assert bound.calls == []


def _judged(*ads):
    return [aiads.Verdict("ad" if ad else "book", "high") for ad in ads]


class TestDropAdPages:
    def _drop(self, monkeypatch, book, verdicts):
        """The book through the ``ads`` phase, each page judged as told; the
        pages in the order they were shown."""
        shown: list = []

        def judged(pages, **_kwargs):
            shown.extend(os.path.basename(page) for page in pages)
            return _judged(*verdicts)

        monkeypatch.setattr(cc.aiads, "models_for", lambda _kind: ["model"])
        monkeypatch.setattr(cc.aicomicads, "verdicts", judged)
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
        monkeypatch.setattr(cc.aiads, "models_for", lambda _kind: ["model"])
        monkeypatch.setattr(
            cc.aicomicads, "verdicts",
            lambda pages, *, book_name, **_kw:
                told.append(book_name) or _judged(*[False] * len(pages)))
        for source_path in ("/comics/Ember Coast/05.cbz", "05.cbz", ""):
            cc.apply_book_phases(str(tmp_path), "05.cbz", ("ads",),
                                 source_path=source_path)
        assert told == ["Ember Coast/05.cbz", "05.cbz", "05.cbz"]
