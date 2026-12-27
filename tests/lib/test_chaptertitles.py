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
