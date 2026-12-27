"""Tests for medialib.lib.aititles - chapter titles without what they all
announce.

What is pinned: the announcement is cut in any language, but only as it stands
at the front or the end of a title; titles of more than one kind, titles that
are nothing else and lists where few titles announce anything stay as they are;
no model is asked where the setting or the user's own instructions say so.
"""

from __future__ import annotations

import contextlib
import json

import pytest

from medialib.lib import aititles, runcontext

pytestmark = pytest.mark.pure


@pytest.mark.parametrize("title,announced,left", [
    ("Chapter Three: The Ferry", "Chapter Three", "The Ferry"),
    ("Drittes Kapitel Die Fähre", "drittes  kapitel", "Die Fähre"),
    ("Chapitre premier la mer", "Chapitre premier", "La mer"),
    ("第三章 秋の嵐", "第三章", "秋の嵐"),
    ("第三章秋の嵐", "第三章", "秋の嵐"),
    ("The Ferry (Part 3)", "(Part 3)", "The Ferry"),
    ("Chapter Three", "Chapter Three", ""),
    ("The Ferry", "", "The Ferry"),
    ("The Ferry", "Chapter Three", "The Ferry"),
    ('Harbour Tales #3: "The Ferry"', "Harbour Tales #3", "The Ferry"),
    ('3: "Salt" and "Rope"', "3", '"Salt" and "Rope"'),
    ("7. The Ferry", "7", "The Ferry"),
    ("Partners in Salt", "Part", "Partners in Salt"),
    ("Part 3: What now?", "Part 3", "What now?")])
def test_only_the_announcement_goes(title, announced, left):
    assert aititles.shortened(title, announced) == left


def _answer(*marks):
    return json.dumps({"titles": [
        {"id": number, "announces": words, "kind": kind}
        for number, (words, kind) in enumerate(marks, 1)]})


NOTHING = ("", "")


@pytest.mark.parametrize("titles,marks,settled", [
    (["Opening", "Chapter One: Salt", "Chapter Two: Rope", "Credits"],
     [NOTHING, ("Chapter One", "chapter"), ("Chapter Two", "chapter"), NOTHING],
     None),
    (["Opening", "Chapter One: Salt", "Chapter Two: Rope", "Chapter Three: Sand"],
     [NOTHING, ("Chapter One", "chapter"), ("Chapter Two", "chapter"),
      ("Chapter Three", "Chapter")], ["Opening", "Salt", "Rope", "Sand"]),
    (["Series 1: Salt", "Episode 1: Rope", "Episode 2: Sand", "Series 2: Ice"],
     [("Series 1", "series"), ("Episode 1", "episode"), ("Episode 2", "episode"),
      ("Series 2", "series")], None),
    (["Kapitel Eins", "Kapitel Zwei", "Kapitel Drei"],
     [("Kapitel Eins", "kapitel"), ("Kapitel Zwei", "kapitel"),
      ("Kapitel Drei", "kapitel")], None),
    (["1 Salt", "2 Rope", "Kapitel Drei"],
     [("1", "number"), ("2", "number"), NOTHING], ["Salt", "Rope", "Kapitel Drei"]),
    (["Part 1: Salt", "Part 2: Salt", "Part 3: Rope"],
     [("Part 1", "part"), ("Part 2", "part"), ("Part 3", "part")], None),
    (["Harbour Tales Volume 9", "Case 1: Salt", "Case 2: Rope", "Case 3: Sand"],
     [("Volume 9", "volume"), ("Case 1", "case"), ("Case 2", "case"),
      ("Case 3", "case")], ["Harbour Tales Volume 9", "Salt", "Rope", "Sand"]),
    (["7. Salt", "8. Rope", "9. Sand"], [("7.", ""), ("8.", "number"), ("9.", "")],
     ["Salt", "Rope", "Sand"]),
    (["Harbour Tales #1: Salt", "Harbour Tales #2: Rope", "Night Boat #1: Sand",
      "Night Boat #2: Ice"],
     [("Harbour Tales #1", "harbour tales"), ("Harbour Tales #2", "harbour tales"),
      ("Night Boat #1", "night boat"), ("Night Boat #2", "night boat")], None),
], ids=["half of them", "one kind", "series and episodes", "nothing else",
        "numbers", "same names", "a kind of one title", "a kind left out",
        "two works"])
def test_what_becomes_of_a_list(titles, marks, settled):
    assert aititles.settled(titles, _answer(*marks))[0] == settled


@pytest.mark.parametrize("answer", [
    "", "no json", '{"titles": []}', '{"titles": ["a", "b", "c"]}',
    _answer(NOTHING)])
def test_an_unusable_answer_changes_nothing(answer):
    assert aititles.settled(["1 a", "2 b", "3 c"], answer)[0] is None


class _Model:
    name = "stub"
    model = ""

    def __init__(self, answer):
        self.answer = answer
        self.asked = []

    @contextlib.contextmanager
    def serving(self, _log):
        yield self

    def ask(self, _system, prompt, _tally=None):
        self.asked.append(prompt)
        return self.answer


TITLES = ["Part 1: Salt", "Part 2: Rope", "Part 3: Sand"]
MARKED = _answer(("Part 1", "part"), ("Part 2", "part"), ("Part 3", "part"))


def test_a_model_is_shown_the_whole_list():
    model = _Model(MARKED)
    assert aititles.plain(TITLES, models=[model]) == ["Salt", "Rope", "Sand"]
    assert "[1] Part 1: Salt\n[2] Part 2: Rope\n[3] Part 3: Sand\n" in model.asked[0]


@pytest.mark.parametrize("reason", ["off", "instructions", "short"])
def test_when_none_is_asked(monkeypatch, reason):
    model = _Model(MARKED)
    titles = TITLES
    if reason == "off":
        monkeypatch.setenv(aititles.SWITCH_VARIABLE, "off")
    elif reason == "instructions":
        runcontext.settle(runcontext.INSTRUCTIONS_VARIABLE, "Number them.")
    else:
        titles = TITLES[:2]
    assert aititles.plain(titles, models=[model]) == titles
    assert model.asked == []
