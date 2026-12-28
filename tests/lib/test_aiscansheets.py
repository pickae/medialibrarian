"""Asking a model whether a sheet shows two pages - medialib.lib.aiscansheets."""

from __future__ import annotations

import pytest

from medialib.lib import aiscansheets, llmpages, llmroster


@pytest.mark.pure
@pytest.mark.parametrize("answer,two", [
    ('{"shows": "two pages", "why": "a fold"}', True),
    ('```json\n{"shows": "two pages"}\n```', True),
    ('{"shows": "one page", "why": "a table"}', False),
    ('{"shows": "unsure"}', False), ("two pages", False), ("", False)])
def test_only_a_clear_yes_is_one(answer, two):
    assert aiscansheets.says_two(answer) is two


@pytest.mark.pure
def test_each_sheet_is_asked_about_alone(monkeypatch):
    seen = {}

    def ask(paths, **told):
        seen.update(told, paths=paths)
        return llmpages.Look(['{"shows": "two pages"}', ""], {0, 1})
    monkeypatch.setattr(llmroster, "optional", lambda _task: (["one"], ""))
    monkeypatch.setattr(llmpages, "ask", ask)
    assert aiscansheets.facing_pages(["a", "b"], "scratch") == [True, False]
    assert seen["batch"](None) == 1 and seen["scratch"] == "scratch"


@pytest.mark.pure
def test_without_a_model_no_sheet_is_two_pages(monkeypatch):
    monkeypatch.setattr(llmroster, "optional", lambda _task: ([], "none"))
    assert aiscansheets.facing_pages(["a", "b"], "scratch") == [False, False]
