"""Tests for looking at a comic's pages once for ads and chapters -
medialib.lib.aicomicscan.

What is pinned: a page is dropped only as a confident ad and starts something
only as a "book" or "chapter"; a request holds no more pages than either
task's setting allows; an unanswered page is kept, asked of the next model,
and leaves the book without chapters when none answers.
"""

from __future__ import annotations

import contextlib
import json
import threading

import pytest

from medialib.lib import (
    aicomicads,
    aicomicscan,
    llmclient,
    llmroster,
    modelmeter,
    runcontext,
)
from medialib.lib.aicomicchapters import PageRead

pytestmark = pytest.mark.pure


def _answer(page, title="", confidence="high", why=""):
    return json.dumps({"page": page, "title": title,
                       "confidence": confidence, "why": why})


class _Vision:
    """Answers each picture by its file's stem; None for one not listed."""

    harness = None
    context_tokens = None
    name = model = "vision-stub"

    def __init__(self, answers):
        self.answers = answers
        self.asked = []

    @contextlib.contextmanager
    def serving(self, _log):
        yield self

    def lanes(self):
        return 1

    def sees_images(self):
        return True

    def ask_pictures(self, system, group, alone, images, tally, *,
                     objects=False):
        assert system.startswith(aicomicscan.SYSTEM) and objects
        self.told = system
        assert len(alone) == len(images)
        self.asked.append(group)
        tally.requests += 1
        return [self.answers.get(int(path.rsplit("/", 1)[-1].split(".")[0]))
                for path in images]


def _pages(tmp_path, count):
    paths = []
    for page in range(1, count + 1):
        path = tmp_path / ("%d.avif" % page)
        path.write_bytes(b"page")
        paths.append(path.as_posix())
    return paths


def _scan(paths, *models, **more):
    return aicomicscan.scan_pages(paths, book_name="Ember Coast.cbz",
                                  models=models,
                                  prepare=lambda path, _dest: path, **more)


def _dropped(verdicts):
    """Whether each page goes, as an ad the comic check is sure enough of."""
    return [verdict is not None and verdict.is_confident_ad(
        allow_medium=aicomicads.KIND.allow_medium) for verdict in verdicts]


@pytest.mark.parametrize("answer,ad,read", [
    (_answer("ad", why="a series list"), True, PageRead()),
    (_answer("ad", confidence="medium"), True, PageRead()),
    (_answer("ad", confidence="low"), False, PageRead()),
    ('{"page": "ad"}', False, PageRead()),
    (_answer("book", "Ember Coast 1"), False,
     PageRead("book", "Ember Coast 1", True)),
    (_answer("chapter", "Part Two", "low"), False,
     PageRead("chapter", "Part Two", False)),
    (_answer("story"), False, PageRead()),
    ("no json", False, PageRead()),
])
def test_parse_page(answer, ad, read):
    verdict, starts = aicomicscan.parse_page(answer)
    assert (_dropped([verdict]), starts) == ([ad], read)


def test_one_look_gives_ads_and_starts(tmp_path, monkeypatch):
    monkeypatch.setenv("comicAdsBatch", "4")
    monkeypatch.setenv("comicChapterBatch", "2")
    model = _Vision({1: _answer("book", "One"), 2: _answer("story"),
                     3: _answer("chapter", "Two"), 4: _answer("ad")})
    meter = tmp_path / "scan.meter"
    scan = _scan(_pages(tmp_path, 4), model, meter_file=str(meter))
    assert _dropped(scan.verdicts) == [False, False, False, True]
    assert scan.reads == [PageRead("book", "One", True), PageRead(),
                          PageRead("chapter", "Two", True), PageRead()]
    assert len(model.asked) == 2
    assert "pages 3-4 of 4 of Ember Coast.cbz" in model.asked[1]
    assert modelmeter.gathered(str(meter))[1].requests == 2


def test_an_unanswered_page_goes_to_the_next_model(tmp_path):
    first = _Vision({1: _answer("book", "One"), 3: _answer("ad")})
    second = _Vision({2: _answer("ad")})
    scan = _scan(_pages(tmp_path, 3), first, second)
    assert _dropped(scan.verdicts) == [False, True, True]
    assert scan.reads is not None
    assert "page 2 of 3" in second.asked[0]


def test_a_page_nobody_answers_is_kept_and_leaves_no_chapters(tmp_path):
    scan = _scan(_pages(tmp_path, 3),
                 _Vision({1: _answer("book", "One"), 3: _answer("ad")}))
    assert _dropped(scan.verdicts) == [False, False, True]
    assert scan.reads is None


def test_the_requests_fill_the_models_lanes(tmp_path, monkeypatch):
    monkeypatch.setenv("comicAdsBatch", "1")
    together = threading.Barrier(3, timeout=10)

    class _Wide(_Vision):
        def lanes(self):
            return 3

        def ask_pictures(self, *args, **kwargs):
            # Passed only by three requests under way at once.
            together.wait()
            return super().ask_pictures(*args, **kwargs)

    scan = _scan(_pages(tmp_path, 3), _Wide(
        {1: _answer("book", "One"), 2: _answer("story"), 3: _answer("ad")}))
    assert _dropped(scan.verdicts) == [False, False, True]


def test_a_model_that_fails_is_no_ads(tmp_path):
    class _Broken(_Vision):
        def ask_pictures(self, *_args, **_kwargs):
            raise llmclient.LlmError("gone")

    assert _scan(_pages(tmp_path, 2), _Broken({})) == \
        aicomicscan.Scan([None, None], None)


def test_the_user_s_instructions_may_save_a_page_and_not_lose_one(tmp_path):
    vision = _Vision({1: _answer("story"), 2: _answer("story")})

    def look():
        aicomicscan.scan_pages(_pages(tmp_path, 2), models=[vision],
                               prepare=lambda path, _dest: path)
        return vision.told

    assert look() == aicomicscan.SYSTEM
    runcontext.settle(runcontext.INSTRUCTIONS_VARIABLE, "Title them 'Issue 3'.")
    told = look()
    assert "Title them 'Issue 3'." in told
    assert told.index("Title them") < told.index("On ads, the user's instructions")
    assert llmroster.COMIC_ADS.instructed in told
