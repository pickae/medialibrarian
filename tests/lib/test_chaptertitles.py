"""Tests for medialib.lib.chaptertitles."""

import pytest

from medialib.lib import chaptertitles


@pytest.mark.parametrize("value, title", [
    ("  The \n  Storm ", "The Storm"), (1984, "1984"), ("", ""), (None, ""),
    (True, ""), (["The Storm"], ""), ("x" * 20, "x" * 20), ("x" * 21, ""),
    ("Chapter 4: The Storm", "Chapter 4: The Storm")])
def test_a_title_is_one_line_and_not_too_long(value, title):
    assert chaptertitles.clean(value, 20) == title


@pytest.mark.parametrize("value, title", [
    ("Chapter 4: The Storm", "The Storm"), ("Kapitel 12 - Heimweh", "Heimweh"),
    ("“The Storm”", "The Storm"), ("3. The Storm", "The Storm"),
    ("1984 again", "1984 again")])
def test_the_number_in_front_can_go(value, title):
    assert chaptertitles.clean(value, 40, unnumbered=True) == title


def test_a_long_title_can_be_cut_at_a_word():
    assert chaptertitles.clean("The storm, and after", 12, shorten=True) \
        == "The storm…"


@pytest.mark.parametrize("value, title", [
    ("The Ferry &amp; the Pier&#8212;Night", "The Ferry & the Pier—Night"),
    ("Q&A; R&notes", "Q&A; R&notes"), ("a\x00\u202eb\u200b", "ab"),
    ("The\u2028Storm\x1b", "The Storm"), ("Cafe\u0301", "Café"),
    ("Half \ud83d", "Half"), ("\u200b", ""),
    ("Why? 1/2: \"Go!\"", "Why? 1/2: \"Go!\"")])
def test_only_what_can_be_seen_is_kept(value, title):
    assert chaptertitles.clean(value, 40) == title


def test_a_list_in_capitals_is_written_as_others_are():
    assert chaptertitles.calmed([
        "THE FERRY OF THE NIGHT", "PART II: THE SAND-STORM", "WHAT O’BRIEN’S DOG SAID",
        "I'LL GO WITH", "", "7", "Rope"]) == [
        "The Ferry of the Night", "Part II: The Sand-Storm", "What O’Brien’s Dog Said",
        "I'll Go With", "", "7", "Rope"]


@pytest.mark.parametrize("titles", [
    ["NASA", "The Ferry", "The Pier", "USA", "UNO", "Rope"], ["NASA", "USA"],
    ["第一章", "第二章", "第三章"], []])
def test_a_few_in_capitals_are_names(titles):
    assert chaptertitles.calmed(titles) == titles
