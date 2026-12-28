"""medialib/lib/aiworkname.py: a work's name read out of a model's answer, and
held to the catalogue."""

import json

import pytest

from medialib.lib import aiworkname

pytestmark = pytest.mark.pure


def test_a_sure_answer_gives_its_titles_and_year():
    named = aiworkname.parse(json.dumps({
        "title": " Moss Harbour ", "other_titles": ["Mooshafen", 3, ""],
        "year": 2005, "confidence": "HIGH", "reason": "a  translation"}))
    assert named == aiworkname.WorkName(
        ("Moss Harbour", "Mooshafen"), "2005", "a translation")


@pytest.mark.parametrize("answer", [
    "no idea", "[]", '{"title": null}', '{"title": "Moss Harbour"}',
    '{"title": "Moss Harbour", "confidence": "medium"}',
    '{"title": "", "other_titles": ["Mooshafen"], "confidence": "high"}',
])
def test_an_unsure_or_empty_answer_is_none(answer):
    assert aiworkname.parse(answer) is None


def test_each_title_is_looked_up_with_its_year_and_then_without():
    asked = []

    def look(title, year):
        asked.append((title, year))
        return "found" if (title, year) == ("Mooshafen", "") else None

    named = aiworkname.WorkName(("Moss Harbour", "Mooshafen", "Third"), "2005")
    assert aiworkname.confirmed(named, look) == "found"
    assert asked == [("Moss Harbour", "2005"), ("Moss Harbour", ""),
                     ("Mooshafen", "2005"), ("Mooshafen", "")]
    assert aiworkname.confirmed(named, lambda title, year: None) is None


def test_a_long_file_list_is_cut_and_said_so():
    text = aiworkname.request("Folder", ["%03d.mkv" % n for n in range(50)])
    assert "- 039.mkv" in text and "- 040.mkv" not in text
    assert "... and 10 more" in text
