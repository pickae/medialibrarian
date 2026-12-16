"""What a scanned document is made of - medialib.lib.pdfstructure."""

from __future__ import annotations

import pytest

from medialib.lib import pdfstructure
from medialib.lib.pdftextlayer import Box, Line, Page, Word

pytestmark = pytest.mark.pure

_BODY = "the slow turning of the tides over the mud"


def _page(*lines: tuple[int, str] | tuple[int, str, int],
          left: int = 100) -> Page:
    """A page of lines given as (top, text) or (top, text, height)."""
    made = []
    for top, text, *more in lines:
        high = more[0] if more else 20
        words, at = [], left
        for word in text.split():
            words.append(Word(word, Box(at, top, at + 10 * len(word), top + high)))
            at += 10 * len(word) + 10
        made.append(Line(Box(left, top, at - 10, top + high), words))
    return Page(800, 1000, 100, made)


def _body(*lines) -> Page:
    return _page(*lines, *((400 + 25 * at, _BODY) for at in range(4)))


class TestPageNumbers:
    def test_they_count_on_where_one_is_missing(self):
        found = pdfstructure.study({
            1: _body((960, "117")), 2: _body(), 3: _body((960, "- 119 -"))}, 4)
        assert found.labels == {1: "117", 2: "118", 3: "119", 4: "120"}
        assert (1, 4) not in found.edges and (1, 0) in found.edges

    def test_roman_ones(self):
        found = pdfstructure.study(
            {1: _body((960, "iii")), 2: _body((960, "iv"))}, 2)
        assert found.labels == {1: "iii", 2: "iv"}

    def test_a_number_no_other_page_bears_out_is_none(self):
        found = pdfstructure.study({1: _body((960, "1984")), 2: _body()}, 2)
        assert found.labels == {}

    def test_a_raised_figure_is_none(self):
        found = pdfstructure.study({1: _body((10, "Mud 12 ²"), (960, "²"))}, 1)
        assert found.labels == {}

    def test_not_the_section_s_in_a_running_head(self):
        found = pdfstructure.study({
            1: _body((10, "1 Mud"), (960, "41")),
            2: _body((10, "2 Sand"), (960, "42")),
            3: _body((10, "3 Silt"))}, 3)
        assert found.labels[3] == "43"


class TestRunningHeads:
    def test_a_line_that_comes_back_at_the_edge(self):
        pages = {number: _body((10, "Annals of Mud %d" % number))
                 for number in (1, 2, 3)}
        assert pdfstructure.study(pages, 3).edges == {(1, 0), (2, 0), (3, 0)}

    def test_one_that_names_a_section(self):
        found = pdfstructure.study(
            {1: _body((10, "3 METHODS"), (300, "3 Methods"))}, 1)
        assert found.edges == {(1, 0)}
        assert [one.text for one in found.headings] == ["3 Methods"]


class TestHeadings:
    def test_unasked_the_numbered_the_usual_and_the_large(self):
        found = pdfstructure.study({1: _body(
            (110, "On Tides", 40), (200, "Abstract"), (240, "2 Field Sites"),
            (280, "2.1 The Estuary"), (320, "a plain line"))}, 1)
        assert [(one.level, one.text) for one in found.headings] == [
            (1, "On Tides"), (1, "Abstract"), (1, "2 Field Sites"),
            (2, "2.1 The Estuary")]

    def test_the_model_chooses_among_the_lines_that_could_be_one(self):
        asked = []

        def choose(lines):
            asked.extend(line.text for line in lines)
            return {0: 1, 1: 3}
        found = pdfstructure.study({1: _body(
            (110, "On Tides", 40), (300, "Why Mud", 30), (340, _BODY))}, 1, choose)
        assert asked == ["On Tides", "Why Mud"]
        # No level is left out on the way down.
        assert [one.level for one in found.headings] == [1, 2]

    def test_a_model_that_cannot_say_leaves_it_to_the_rules(self):
        found = pdfstructure.study({1: _body((200, "Abstract"))}, 1,
                                   lambda _lines: None)
        assert [one.text for one in found.headings] == ["Abstract"]

    def test_one_over_two_lines_is_one(self):
        found = pdfstructure.study({1: _body(
            (110, "The Slow Tur-", 40), (155, "ning of Tides", 40))}, 1)
        assert [one.text for one in found.headings] == ["The Slow Turning of Tides"]


class TestContents:
    def _study(self, *lines):
        pages = {1: _page(*lines, (960, "1")), **{
            number: _body((110, title, 40), (960, str(number)))
            for number, title in ((2, "Mud"), (3, "Sand"), (4, "Silt"))}}
        return pdfstructure.study(pages, 4)

    def test_each_line_names_its_page(self):
        found = self._study((200, "On Mud . . . 2"), (240, "On Sand 3-4"),
                            (280, "On Silt 4"))
        assert [(one.title, one.target) for one in found.contents] == [
            ("On Mud", 2), ("On Sand", 3), ("On Silt", 4)]

    def test_numbers_in_a_column_of_their_own(self):
        left = _page((200, "On Mud 2026"), (240, "On Sand"), (280, "On Silt"))
        right = _page((200, "2"), (240, "3"), (280, "4"), left=500)
        lines = [*left.lines, *right.lines]
        pages = {1: left._replace(lines=lines), **{
            number: _body((960, str(number))) for number in (2, 3, 4)}}
        found = pdfstructure.study(pages, 4)
        assert [(one.title, one.target) for one in found.contents] == [
            ("On Mud 2026", 2), ("On Sand", 3), ("On Silt", 4)]

    def test_numbers_that_do_not_go_up_are_no_contents(self):
        assert self._study((200, "Mud 4"), (240, "Sand 3"), (280, "Silt 2"),
                           (320, "Clay 4")).contents == []


@pytest.mark.parametrize("word,address", [
    ("(doi:10.1234/tides.2011.042).", "https://doi.org/10.1234/tides.2011.042"),
    ("10.1234/a(b)c", "https://doi.org/10.1234/a(b)c"),
    ("www.example.org/mud,", "https://www.example.org/mud"),
    ("https://example.org", "https://example.org"),
    ("mud@example.org;", "mailto:mud@example.org"),
    ("10.5", ""), ("tides", "")])
def test_addresses(word, address):
    assert pdfstructure._address(word) == address


def test_a_paragraph_ends_at_a_gap_or_an_indent():
    page = _page((100, _BODY), (125, _BODY), (190, _BODY))
    page = page._replace(lines=[*page.lines, *_page(
        (215, _BODY), left=130).lines])
    assert pdfstructure._paragraphs(page, dict.fromkeys(range(4), "P")) == [
        [0, 1], [2], [3]]


def test_labels_are_told_in_ranges():
    assert pdfstructure._label_ranges({1: "i", 2: "ii", 3: "1", 4: "2"}) == [
        0, {"/S": "/r", "/St": 1}, 2, {"/S": "/D", "/St": 1}]
