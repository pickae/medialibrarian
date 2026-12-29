"""The last look at a document's headings - medialib.lib.headinglook."""

from __future__ import annotations

import pytest

from medialib.lib import headinglook
from medialib.lib.headinglook import Shown

pytestmark = pytest.mark.pure

_BOOK = [Shown("1 Mud", 1, 3, True), Shown("Slow Mud", 2, 4, False),
         Shown("2 Sand", 1, 9, True), Shown("Loose Sand", 3, 10, False),
         Shown("Epilogue", 2, 20, False)]


def test_the_model_is_shown_the_list_and_which_levels_are_in_doubt():
    prompt, doubtful = headinglook.request(_BOOK)
    assert doubtful == [1, 4]
    assert prompt.endswith("1|3|1|1 Mud\n2|4|2?|Slow Mud\n3|9|1|2 Sand\n"
                           "5|20|2?|Epilogue")


def test_only_a_level_in_doubt_changes_and_by_no_more_than_one():
    told = "1|2\n2|2\n4|1\n5|1\n9|1\nsome words"
    assert headinglook.levels(_BOOK, lambda _prompt: told) == [1, 2, 1, 3, 1]
    assert headinglook.levels(_BOOK, lambda _prompt: "2|4\n5|0") == [1, 2, 1, 3, 2]


def test_an_answer_in_the_form_of_the_list_is_understood():
    assert headinglook.levels(_BOOK, lambda _prompt: "5|20|1")[4] == 1


def test_without_an_answer_all_stays():
    assert headinglook.levels(_BOOK, lambda _prompt: None) == [1, 2, 1, 3, 2]


@pytest.mark.parametrize("found", [
    [], [Shown("Mud", 1, 1, False)],
    [Shown("1 Mud", 1, 1, True), Shown("1.1 Slow Mud", 2, 1, True)],
    [Shown("Mud", 1, at, False) for at in range(500)]])
def test_nothing_is_asked_without_a_doubt_or_about_too_many(found):
    def ask(_prompt):
        raise AssertionError
    assert headinglook.levels(found, ask) == [one.level for one in found]


def test_under_parts_the_sections_are_seen_too():
    found = [Shown("Part I The Shore", 1, 1, True), Shown("Mud", 2, 2, False),
             Shown("Sand", 3, 9, False)]
    assert headinglook.request(found)[1] == [1, 2]


def test_what_stands_before_a_first_section_is_its_chapter():
    found = [Shown("1 Mud", 1, 1, True), Shown("Sand", 2, 5, False),
             Shown("2.1 Loose Sand", 2, 6, True)]
    assert headinglook.settled(found)[1] == Shown("Sand", 1, 5, True)


def test_what_comes_back_has_the_level_it_was_given_most():
    found = [Shown(title, level, 1, False) for title, level in (
        ("Mud", 1), ("Exercises 1", 2), ("Sand", 1), ("Exercises 2", 1),
        ("Silt", 1), ("Exercises 3", 2))]
    assert [(one.level, one.sure) for one in headinglook.settled(found)] == [
        (1, False), (2, True)] * 3


def test_what_the_user_asks_for_changes_any_bookmark():
    said = []

    def ask(prompt, shown):
        said.append((prompt, shown))
        return "2|0\n4|2\n5|7\n9|1\n3|9|1|2 Sand"
    assert headinglook.steered(_BOOK, ask) == [1, 0, 1, 2, 2]
    (_prompt, shown), = said
    assert shown.startswith("1|3|1|1 Mud\n2|4|2|Slow Mud\n")
    assert headinglook.steered(_BOOK, lambda *_asked: None) == [1, 2, 1, 3, 2]


def test_a_long_list_is_gone_through_in_parts():
    found = [Shown("Mud", 1, at, False) for at in range(250)]
    told = iter(["1|0\n121|0", "121|2", "250|0"])
    levels = headinglook.steered(found, lambda *_asked: next(told))
    assert (levels[0], levels[120], levels[249]) == (0, 2, 0)
    assert levels.count(1) == 247
