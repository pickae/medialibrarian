"""Tests for medialib.lib.chapterimprove - the titles of chapters a work has
already made better.

What is pinned: a model's repair is taken only where the list itself bears it
out, the user's instructions may ask for more, and the starts never change.
"""

from __future__ import annotations

import contextlib
import json

import pytest

from medialib.lib import aititles, chapterimprove, instructions, runcontext

pytestmark = pytest.mark.pure

READ = ["Kapitel Eins: Salz", "Kapitl Zwei: Seil", "Kapitel Drei: Der Hafen",
        "Kapitel Vier: Hafn", "Kapitel 5: Duellierclub"]


@pytest.mark.parametrize("index,new,taken", [
    (1, "Kapitel Zwei: Seil", True),
    (3, "Kapitel Vier: Hafen", True),
    (4, "KAPITEL 5 - Duellierclub", True),
    (4, "Kapitel 5: Duellclub", False),
    (4, "Kapitel 6: Duellierclub", False),
    (4, "Duellierclub", False),
    (0, "Kapitel Eins: Salz und Seil", False),
    (0, "Chapter One: Salt", False),
    (0, "...", False)],
    ids=["a word others have", "one another has", "case and marks",
         "its own spelling", "another number", "a word lost", "a word made up",
         "translated", "nothing"])
def test_only_what_the_list_bears_out(index, new, taken):
    assert chapterimprove.supported(READ, index, new) is taken


def _answer(**titles):
    return json.dumps({"titles": [{"id": int(key[1:]), "title": title}
                                  for key, title in titles.items()]})


@pytest.mark.parametrize("answer", [
    "", "no json", '{"titles": 3}', '{"titles": ["a"]}', _answer(t9="Kapitel Neun"),
    _answer(t0="Kapitel Null"), _answer(t2="")])
def test_an_unusable_answer_changes_nothing(answer):
    assert chapterimprove.settled(READ, answer) == READ


def test_most_of_a_list_is_never_wrong():
    small = ["salt and rope", "rope and sand", "sand and salt", "Ice"]
    three = _answer(t1="Salt and Rope", t2="Rope and Sand", t3="Sand and Salt")
    assert chapterimprove.settled(small, three) == small
    assert chapterimprove.settled(small, three, free=True)[0] == "Salt and Rope"


class _Model:
    """Answers each system prompt with what it was given for it."""

    name, model = "stub", ""

    def __init__(self, **answers):
        self.answers = answers
        self.asked = []

    @contextlib.contextmanager
    def serving(self, _log):
        yield self

    def ask(self, system, prompt, _tally=None):
        kind = ("cut" if system == aititles.SYSTEM else
                "repair" if system == chapterimprove.SYSTEM else "instructed")
        self.asked.append((kind, system, prompt))
        return self.answers.get(kind, "")


CUT = json.dumps({"titles": [
    {"id": at, "announces": title.split(":")[0].replace("Kapitl", "Kapitel"),
     "kind": "kapitel"} for at, title in enumerate(READ, 1)]})


def test_titles_are_repaired_and_then_cut():
    model = _Model(repair=_answer(t2="Kapitel Zwei: Seil"), cut=CUT)
    assert chapterimprove.improved(READ, "Tales of Salt", models=[model]) == [
        "Salz", "Seil", "Der Hafen", "Hafn", "Duellierclub"]
    repair, cut = model.asked
    assert (repair[0], cut[0]) == ("repair", "cut")
    assert "The work: Tales of Salt\n" in repair[2] and "[2] Kapitl Zwei" in repair[2]
    assert "[2] Kapitel Zwei" in cut[2]


def test_the_rows_of_a_chapter_file_keep_their_starts():
    rows = [row for at, title in enumerate(READ, 1) for row in (
        "CHAPTER%02d=00:0%d:00.000" % (at, at), "CHAPTER%02dNAME=%s" % (at, title))]
    made = chapterimprove.improved_rows(rows, models=[_Model(cut=CUT)])
    assert made[::2] == rows[::2] and made[9] == "CHAPTER05NAME=Duellierclub"


def test_instructions_may_reword_every_title():
    runcontext.settle(runcontext.INSTRUCTIONS_VARIABLE, "Titles in English.")
    assert instructions.given()
    model = _Model(instructed=_answer(t1="Salt", t2="Rope"), cut=CUT)
    assert chapterimprove.improved(["Salz", "Seil"], models=[model]) == ["Salt", "Rope"]
    (kind, system, _prompt), = model.asked
    assert kind == "instructed" and "Titles in English." in system


@pytest.mark.parametrize("reason", ["off", "short", "no model"])
def test_when_none_is_asked(monkeypatch, reason):
    model = _Model(cut=CUT)
    if reason == "off":
        monkeypatch.setenv(aititles.SWITCH_VARIABLE, "off")
    titles = READ[:2] if reason == "short" else READ
    assert chapterimprove.improved(
        titles, models=[] if reason == "no model" else [model]) == titles
    assert model.asked == []
