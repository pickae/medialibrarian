"""What a numbered heading looks like - medialib.lib.headings."""

from __future__ import annotations

import pytest

from medialib.lib import headings
from medialib.lib.headings import CHAPTER, PART, SECTION

pytestmark = pytest.mark.pure


@pytest.mark.parametrize("line,named,parts,title,style", [
    ("4 Mud and Sand", None, ("4",), "Mud and Sand", "arabic"),
    ("4. Mud and Sand", None, ("4",), "Mud and Sand", "arabic"),
    ("4.2 The Estuary", None, ("4", "2"), "The Estuary", "arabic"),
    ("IV Mud", None, ("IV",), "Mud", "Roman"),
    ("A.1 Tables", None, ("A", "1"), "Tables", "arabic"),
    ("Chapter 4", CHAPTER, ("4",), "", "arabic"),
    ("CHAPTER IV: MUD", CHAPTER, ("IV",), "MUD", "Roman"),
    ("Kapitel 4 Schlick", CHAPTER, ("4",), "Schlick", "arabic"),
    ("Deel II – Slib", PART, ("II",), "Slib", "Roman"),
    ("§ 12 Schlick", SECTION, ("12",), "Schlick", "arabic"),
])
def test_what_a_heading_s_number_says(line, named, parts, title, style):
    found = headings.numbered(line)
    assert found == (named, parts, title)
    assert found.kind == (named, len(parts), style)


@pytest.mark.parametrize("line", [
    "Mud and Sand", "Chapter 4 shows how mud settles", "4 grains of sand",
    "A Slow Tide", "Part of the Shore", "Chapters", "1984", "Partial Tides",
    "Section 2.1 describes the shore", "Chapter Introduction"])
def test_a_line_without_one(line):
    assert headings.numbered(line) is None


def test_the_level_most_of_a_kind_were_given():
    assert headings.agreed([("a", 2), ("a", 1), ("a", 2), ("b", 3), ("b", 1)]) \
        == {"a": 2, "b": 1}
