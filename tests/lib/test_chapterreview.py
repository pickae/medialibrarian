"""The last look at a chapter list: what an answer may change, and what the
rule decides without one."""

import pytest

from medialib.lib import chapterreview
from medialib.lib.chapterreview import Start

pytestmark = pytest.mark.pure

_END, _LEAST = 1000, 100


def _starts(*places):
    return [Start(place, "At %d" % place) for place in places]


def _look(starts, answer, log=lambda line: None, **options):
    asked = []

    def ask(prompt):
        asked.append(prompt)
        return answer

    found = chapterreview.look(
        starts, _END, _LEAST, ask, place=str, length=str,
        clean=lambda title: title if isinstance(title, str) else "",
        intro="A thing.", log=log, **options)
    assert len(asked) == 1
    return [(start.place, start.title) for start in found], asked[0]


def _kept(*ids):
    return [{"id": "C%d" % number, "title": title} for number, title in ids]


@pytest.mark.parametrize("starts, expected", [
    # The first episode, not the short introduction before it, from its place.
    (_starts(0, 50, 400), [(0, "At 50"), (400, "At 400")]),
    # Only once: the first segment of that episode does not replace it.
    (_starts(0, 40, 90, 400), [(0, "At 40"), (400, "At 400")]),
    # What announces the same thing twice is one.
    ([Start(0, "One"), Start(50, "one "), Start(400, "Two")],
     [(0, "One"), (400, "Two")]),
    # Further on, the earlier of two stays.
    (_starts(0, 400, 450), [(0, "At 0"), (400, "At 400")]),
    # And one too near the end is none.
    (_starts(0, 400, 950), [(0, "At 0"), (400, "At 400")]),
    (_starts(0, 100, 900), [(0, "At 0"), (100, "At 100"), (900, "At 900")]),
    (_starts(0), [(0, "At 0")]),
    ([], []),
])
def test_the_rule_without_an_answer(starts, expected):
    assert [(start.place, start.title) for start
            in chapterreview.apart(starts, _END, _LEAST)] == expected


def test_no_answer_and_a_useless_one_leave_it_to_the_rule():
    expected = [(0, "At 50"), (400, "At 400")]
    for answer in (None, [], ["junk"], _kept((9, "X"), (1, "")),
                   [{"id": "nope", "title": "X"}]):
        assert _look(_starts(0, 50, 400), answer)[0] == expected


def test_the_answer_chooses_between_two_that_are_too_close():
    starts = _starts(0, 400, 450, 700)
    said = []
    found, prompt = _look(starts, _kept((1, "At 0"), (3, "Better"), (4, "At 700")),
                          said.append)
    assert found == [(0, "At 0"), (450, "Better"), (700, "At 700")]
    assert "[C2 400, runs 50, TOO CLOSE] At 400\n" in prompt
    assert "[C4 700, runs 300] At 700\n" in prompt
    assert "    review: 400: 'At 400' left out" in said


def test_keeping_both_does_not_get_round_the_shortest_length():
    assert _look(_starts(0, 400, 450), _kept((1, "A"), (2, "B"), (3, "C")))[0] \
        == [(0, "A"), (400, "B")]


def test_a_start_of_its_own_stays_though_the_answer_forgets_it():
    assert _look(_starts(0, 300, 600), _kept((2, "New")))[0] \
        == [(0, "At 0"), (300, "New"), (600, "At 600")]


def test_a_run_it_names_none_of_is_left_to_the_rule():
    assert _look(_starts(0, 400, 450, 700), _kept((1, "A"), (4, "D")))[0] \
        == [(0, "A"), (400, "At 400"), (700, "D")]


def test_two_runs_are_settled_apart():
    assert _look(_starts(0, 50, 150, 200, 600), _kept((2, "B"), (4, "D"), (5, "E")))[0] \
        == [(0, "B"), (200, "D"), (600, "E")]


def test_no_answer_can_invent_a_place():
    for ids in (["C0"], ["C5"], ["200"], ["C-1"], [None], [True], ["C2", "C2"]):
        found, _ = _look(_starts(0, 300, 600),
                         [{"id": one, "title": "Made up", "start": 200}
                          for one in ids])
        assert [place for place, _ in found] == [0, 300, 600]


def test_the_shortest_length_is_only_spoken_of_where_it_matters():
    starts = _starts(0, 300, 600)
    assert "TOO CLOSE" not in _look(starts, None)[1]
    noted = [*starts[:2], Start(600, "Last", "unsure")]
    prompt = _look(noted, None, rules="- A rule.\n", asked="Please.\n")[1]
    assert "] Last (unsure)\n" in prompt
    assert prompt.index(chapterreview.RULES) < prompt.index("- A rule.") \
        < prompt.index("Please.") < prompt.index("Answer with JSON")


class TestWhatOpensAPart:
    """A start with a shortest length of its own."""

    PART = Start(400, "Part 2", least=20)

    @pytest.mark.parametrize("starts, expected", [
        # What is too close before it gives way, and what follows it may be near.
        ([Start(0, "A"), Start(350, "Scores"), PART, Start(430, "B")],
         [(0, "A"), (400, "Part 2"), (430, "B")]),
        # Not nearer than its own length.
        ([Start(0, "A"), PART, Start(410, "B")], [(0, "A"), (400, "Part 2")]),
        # A short beginning of the whole gives way as it does to any start.
        ([Start(350, "A"), PART, Start(600, "B")], [(350, "Part 2"), (600, "B")]),
    ])
    def test_the_rule_without_an_answer(self, starts, expected):
        assert [(start.place, start.title) for start
                in chapterreview.apart(starts, _END, _LEAST)] == expected

    def test_only_what_is_before_it_is_too_close(self):
        starts = [Start(0, "A"), Start(350, "Scores"), self.PART, Start(430, "B")]
        assert chapterreview.close(starts, _END, _LEAST) == {1}

    def test_its_title_is_for_no_other(self):
        starts = [Start(0, "A"), self.PART, Start(600, "B")]
        found, _ = _look(starts, _kept((3, "Part 2: B")))
        assert found[2] == (600, "B")

    def test_it_stays_and_keeps_its_title(self):
        starts = [Start(0, "A"), Start(350, "Scores"), self.PART, Start(430, "B")]
        found, _ = _look(starts, _kept((1, "A"), (3, "Other"), (4, "C")))
        assert found == [(0, "A"), (400, "Part 2"), (430, "C")]
        found, _ = _look(starts, _kept((1, "A"), (3, "Other"), (4, "C")),
                         asked="Mine.")
        assert found == [(0, "A"), (400, "Other"), (430, "C")]


@pytest.mark.parametrize("one,other,yes", [
    ("1 | Salt", "SALT", True), ("Ro pe", "2. Rope", True),
    ("Tide Tales 3: Salt", "Salt", True), ("", "Salt", True),
    ("Salt", "Rope", False), ("Ash", "Splashes", False),
    ("Chapter 1", "Chapter 2", False), ("1", "2", False)])
def test_titles_that_can_name_the_same(one, other, yes):
    assert chapterreview.alike(one, other) is yes


def test_a_table_of_contents_and_the_titles_found():
    assert chapterreview.matched(
        ["Chapter 1 ... 9", "Chapter 10 ... 80", "Salt", "Rope"],
        ["Chapter 1", "", "Chapter 10", "Rope, a tale", "Rope"]) == {
            0: 0, 1: 2, 3: 4}


def test_a_misread_title_is_found_between_its_neighbours():
    assert chapterreview.matched(
        ["Case 1: The salt road 9", "Case 2: Sand hunters 17", "Case 3: Low tide 33"],
        ["Case 1: The salt road", "Case 2: Hand hunters", "Case 3: Low tide"]) == {
            0: 0, 1: 1, 2: 2}
    # Another number is another chapter, and so is a title out of order.
    assert chapterreview.matched(
        ["Case 1: The salt road", "Case 2: Sand hunters"],
        ["Case 2: Hand hunters", "Case 1: The salt road", "Case 3: Hand hunters"]
    ) == {0: 1}


@pytest.mark.parametrize("lines,titles", [
    (["1. Salt", "2. Rope", "A short one: Sand"],
     ["Salt", "Rope", "A short one: Sand"]),
    (["Salt ..... 9", "Rope 57"], ["Salt", "Rope"]),
    (["1: Salt? 9", "2: Rope (part 10) 57", "3: Sand! ... 80"],
     ["Salt?", "Rope (part 10)", "Sand!"]),
    (["3 | Salt, 9", "4 | Rope, 57"], ["Salt", "Rope"]),
    (["Chapter 1", "Chapter 2"], ["Chapter 1", "Chapter 2"]),
    (["20 leagues", "Salt", "Rope"], ["20 leagues", "Salt", "Rope"])])
def test_the_titles_in_a_table_of_contents(lines, titles):
    assert chapterreview.unnumbered(lines) == titles
