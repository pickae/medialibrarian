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
            for number, title in ((2, "On Mud"), (3, "On Sand"), (4, "On Silt"))}}
        return pdfstructure.study(pages, 4)

    def test_each_line_names_its_page(self):
        found = self._study((200, "On Mud . . . 2"), (240, "On Sand 3-4"),
                            (280, "On Silt 4"))
        assert [(one.title, one.target) for one in found.contents] == [
            ("On Mud", 2), ("On Sand", 3), ("On Silt", 4)]

    def test_numbers_in_a_column_of_their_own(self):
        left = _page((150, "Contents"), (200, "On Mud 2026"), (240, "On Sand"), (280, "On Silt"))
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

    def test_a_page_whose_lines_only_end_in_numbers_is_none(self):
        pages = {1: _page((200, "Tide 2"), (240, "Tide 3"), (280, "Tide 4"),
                          (320, "Tide 5"), (960, "1")),
                 **{number: _body((110, "Mud", 40), (960, str(number)))
                    for number in range(2, 6)}}
        assert pdfstructure.study(pages, 5).contents == []


class TestBookmarks:
    """The printed contents and the headings, as one."""

    def _marks(self, contents, *pages, choose=None):
        """``contents`` on page 1 as (indent, text), and the headings of each
        page after it."""
        lines = [line for at, (indent, text) in enumerate(contents)
                 for line in _page((200 + 40 * at, text), left=100 + indent).lines]
        first = _page((150, "Contents"), (960, "1"))
        book = {1: first._replace(lines=[*first.lines, *lines]), **{
            number: _body(*((110 + 60 * at, *line) for at, line in enumerate(some)),
                          (960, str(number)))
            for number, some in enumerate(pages, 2)}}
        found = pdfstructure.study(book, len(book), choose)
        return [(mark.level, mark.text, mark.page) for mark in found.bookmarks
                if mark.text != "Contents"]

    def test_the_contents_keep_their_levels_by_number(self):
        assert self._marks(
            [(0, "Part I The Shore"), (0, "1 Mud 2"), (0, "1.1 Slow Mud 2"),
             (0, "2 Sand 3"), (0, "2.1 Loose Sand 4")],
            [("Part I The Shore", 40), ("1 Mud", 30), ("1.1 Slow Mud", 24)],
            [("2 Sand", 30)], [("2.1 Loose Sand", 24)]) == [
            (1, "Part I The Shore", 2), (2, "1 Mud", 2), (3, "1.1 Slow Mud", 2),
            (2, "2 Sand", 3), (3, "2.1 Loose Sand", 4)]

    def test_and_by_how_far_in_they_begin(self):
        assert self._marks(
            [(0, "Mud 2"), (60, "Slow Mud 3"), (0, "Sand 4"), (60, "Loose Sand 5")],
            [("Mud", 40)], [("Slow Mud", 30)], [("Sand", 40)], [("Loose Sand", 30)]
        ) == [(1, "Mud", 2), (2, "Slow Mud", 3), (1, "Sand", 4),
              (2, "Loose Sand", 5)]

    def test_a_chapter_whose_number_was_not_read_is_one_by_what_follows(self):
        assert [level for level, _text, _page in self._marks(
            [(0, "1 Mud 2"), (30, "1.1 Slow Mud 2"), (30, "Sand 3"),
             (30, "2.1 Loose Sand 3")],
            [("1 Mud", 40), ("1.1 Slow Mud", 30)],
            [("Sand", 40), ("2.1 Loose Sand", 30)])] == [1, 2, 1, 2]

    def test_a_heading_the_contents_leave_out_is_added(self):
        assert self._marks(
            [(0, "1 Mud 2"), (0, "2 Sand 3"), (0, "3 Silt 4")],
            [("1 Mud", 40)], [("2 Sand", 40), ("2.1 Loose Sand", 24)],
            [("3 Silt", 40)], [("Epilogue", 40)]) == [
            (1, "1 Mud", 2), (1, "2 Sand", 3), (2, "2.1 Loose Sand", 3),
            (1, "3 Silt", 4), (1, "Epilogue", 5)]

    def test_but_not_an_exercise_numbered_like_a_section(self):
        marks = self._marks(
            [(0, "1 Mud 2"), (0, "1.1 Slow Mud 2"), (0, "2 Sand 3")],
            [("1 Mud", 40), ("1.1 Slow Mud", 30), ("1.1 Show that mud is slow", 20)],
            [("2 Sand", 40)], choose=lambda lines: {at: 1 for at in range(len(lines))})
        assert [text for _level, text, _page in marks] == [
            "1 Mud", "1.1 Slow Mud", "2 Sand"]

    def test_a_title_no_larger_than_the_text_is_found_on_its_page(self):
        assert self._marks(
            [(0, "Mud 2"), (0, "Sand 3"), (0, "The Long Silt 4")],
            [("Mud",)], [("Sand",)], [("The Long Silt",)]) == [
            (1, "Mud", 2), (1, "Sand", 3), (1, "The Long Silt", 4)]

    @pytest.mark.parametrize("number", ["9", "2", "S", "l4"])
    def test_a_page_number_that_was_misread_is_made_good_by_the_heading(self, number):
        assert self._marks(
            [(0, "Mud . . . . . 2"), (0, "Sand . . . . . 3"),
             (0, "Silt . . . . . " + number), (0, "Clay . . . . . 5"),
             (0, "Peat . . . . . 6")],
            [("Mud", 40)], [("Sand", 40)], [("Silt", 40)], [("Clay", 40)],
            [("Peat", 40)])[2] == (1, "Silt", 4)

    def test_or_lies_between_those_around_it(self):
        assert self._marks(
            [(0, "Mud . . . . . 2"), (0, "Sand . . . . . 3"),
             (0, "Silt . . . . . 99"), (0, "Clay . . . . . 5")],
            [("Mud", 40)], [("Sand", 40)], [], [("Clay", 40)])[2] == (1, "Silt", 4)

    def test_a_title_over_two_lines_of_the_contents_is_one(self):
        assert self._marks(
            [(0, "1 The Slow Turning of"), (30, "Tides 2"), (0, "2 Sand 3"),
             (0, "3 Silt 4")],
            [("1 The Slow Turning of Tides", 40)], [("2 Sand", 40)],
            [("3 Silt", 40)])[0] == (1, "1 The Slow Turning of Tides", 2)

    def test_the_last_look_sees_which_levels_are_in_doubt(self):
        shown = []

        def look(found):
            shown.extend(found)
            return [1 if one.title == "Epilogue" else one.level for one in found]
        found = pdfstructure.study(
            {1: _body((110, "1 Mud", 40), (300, "1.1 Slow Mud", 30)),
             2: _body((110, "Epilogue", 40))}, 2,
            lambda _lines: {0: 1, 1: 2, 2: 2}, look)
        assert [(one.title, one.level, one.page, one.sure) for one in shown] == [
            ("1 Mud", 1, 1, True), ("1.1 Slow Mud", 2, 1, True),
            ("Epilogue", 2, 2, False)]
        assert [mark.level for mark in found.bookmarks] == [1, 2, 1]
        assert [heading.level for heading in found.headings] == [1, 2, 1]

    def test_one_level_for_all_headings_numbered_alike(self):
        found = pdfstructure.study(
            {number: _body((110, "Chapter %d" % number, 40), (300, "%d.1 Mud" % number))
             for number in (1, 2, 3)}, 3,
            lambda lines: {at: 2 if at == 2 else 1 + at % 2
                           for at in range(len(lines))})
        assert [mark.level for mark in found.bookmarks] == [1, 2] * 3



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


def test_a_bookmark_taken_out_leaves_the_heading():
    page = _body((110, "1 Mud", 40), (200, "1.1 Slow Mud"), (300, "2 Sand", 40))
    shown = []

    def steer(found):
        shown.extend((one.level, one.title) for one in found)
        return [1, 0, 1]
    found = pdfstructure.study({1: page}, 1, steer=steer)
    assert shown == [(1, "1 Mud"), (2, "1.1 Slow Mud"), (1, "2 Sand")]
    assert [mark.text for mark in found.bookmarks] == ["1 Mud", "2 Sand"]
    assert len(found.headings) == 3
