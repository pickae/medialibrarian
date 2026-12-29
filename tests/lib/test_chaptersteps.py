"""The steps that name a recording's chapters: which run without a model, and
what each hands to the next."""

import contextlib
import json

import pytest

from medialib.lib import (
    aicontents,
    audiblechapters,
    chapterimprove,
    chapteropenings,
    chapters,
    chaptersteps,
    llmroster,
    runcontext,
)

pytestmark = pytest.mark.pure

ROWS = ["CHAPTER01=00:00:00.000", "CHAPTER01NAME=Chapter 1",
        "CHAPTER02=00:01:00.000", "CHAPTER02NAME=Chapter 2",
        "CHAPTER03=00:02:00.000", "CHAPTER03NAME=Chapter 3"]


def _titles(rows):
    return [title for _start, title in chapters._row_chapters(rows)]


@pytest.fixture
def steps(monkeypatch):
    """Each step names one chapter: Audible the first, the reader the second and
    the web the third."""
    said = []

    def audible(rows, _audio, _tracks=()):
        return aicontents.renamed(rows, ["Salt", "Chapter 2", "Chapter 3"])

    def listen(rows, *_a, **_k):
        said.append(("listen", _titles(rows)))
        return {1: "Chapter two. Rope."}

    def contents(_folder, _name, rows, *_a, heard, **_k):
        said.append(("contents", _titles(rows), heard))
        return aicontents.renamed(rows, [*_titles(rows)[:2], "Sand"])
    monkeypatch.setattr(audiblechapters, "named_rows", audible)
    monkeypatch.setattr(chapteropenings, "listen", listen)
    monkeypatch.setattr(aicontents, "book_titles", contents)
    monkeypatch.setattr(chapterimprove, "asking", lambda *_a: contextlib.nullcontext(
        lambda *_a: json.dumps({"titles": [{"id": 1, "title": "Rope"}]})))
    monkeypatch.setattr(chapterimprove, "improved_rows", lambda rows, *_a, **_k: rows)
    monkeypatch.setattr(llmroster, "optional", lambda _task: (
        [object()] if runcontext.get(runcontext.AI_VARIABLE) else [], ""))
    return said


def _made():
    return _titles(chaptersteps.improved(
        chaptersteps.prepared(ROWS, "/x/a.opus"), "/x/a.opus", "a", "/x"))


def test_with_a_model_each_step_names_what_is_left(steps, monkeypatch):
    monkeypatch.setenv(runcontext.AI_VARIABLE, "1")
    assert _made() == ["Salt", "Chapter 2: Rope", "Sand"]
    assert steps == [("listen", ["Salt", "Chapter 2", "Chapter 3"]),
                     ("contents", ["Salt", "Chapter 2: Rope", "Chapter 3"], [1])]


def test_without_one_only_audible_is_asked(steps, monkeypatch):
    monkeypatch.delenv(runcontext.AI_VARIABLE, raising=False)
    assert _made() == ["Salt", "Chapter 2", "Chapter 3"]
    assert steps == []


def test_nothing_is_listened_to_where_no_model_could_use_it(steps, monkeypatch):
    monkeypatch.setenv(runcontext.AI_VARIABLE, "1")
    monkeypatch.setattr(llmroster, "optional", lambda _task: ([], "none is set"))
    _made()
    assert [step[0] for step in steps] == ["contents"]


def test_a_step_that_breaks_costs_only_itself(steps, monkeypatch):
    def broken(*_a, **_k):
        raise ValueError("no")
    monkeypatch.setenv(runcontext.AI_VARIABLE, "1")
    monkeypatch.setattr(audiblechapters, "named_rows", broken)
    assert _made() == ["Chapter 1", "Chapter 2: Rope", "Sand"]


def test_numbers_alone_are_looked_up_without_names_to_go_by(steps, monkeypatch):
    monkeypatch.setenv(runcontext.AI_VARIABLE, "1")
    monkeypatch.setattr(audiblechapters, "named_rows", lambda rows, *_a: rows)
    monkeypatch.setattr(chapteropenings, "listen", lambda *_a: {})
    _made()
    assert steps == [("contents", ["Chapter 1", "Chapter 2", "Chapter 3"], None)]


@pytest.mark.parametrize("title", ["ch0 ", "", "The Whole Book"])
def test_titles_that_are_all_the_same_are_counted(steps, monkeypatch, title):
    """With or without a model, and before the steps look for names."""
    rows = aicontents.renamed(ROWS, [title] * 3)
    monkeypatch.setattr(audiblechapters, "named_rows", lambda rows, *_a: rows)
    monkeypatch.delenv(runcontext.AI_VARIABLE, raising=False)
    ready = chaptersteps.prepared(rows, "/x/a.opus")
    assert _titles(chaptersteps.improved(ready, "/x/a.opus", "a", "/x")) == ["1", "2", "3"]
    monkeypatch.setenv(runcontext.AI_VARIABLE, "1")
    chaptersteps.prepared(rows, "/x/a.opus")
    assert steps == [("listen", ["1", "2", "3"])]
