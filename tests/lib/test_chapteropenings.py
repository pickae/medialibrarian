"""The names of numbered chapters, taken from what is said where they start."""

import json

import pytest

from medialib.lib import aititles, chapteropenings, chapters

pytestmark = pytest.mark.pure


def _rows(*titles):
    rows = []
    for number, title in enumerate(titles, 1):
        rows += ["CHAPTER%02d=%02d:00:00.000" % (number, number - 1),
                 "CHAPTER%02dNAME=%s" % (number, title)]
    return rows


def _titles(rows):
    return [title for _start, title in chapters._row_chapters(rows)]


def _answer(**names):
    return lambda _system, _request: json.dumps({"titles": [
        {"id": int(key[1:]), "title": name} for key, name in names.items()]})


@pytest.mark.parametrize("name, said", [
    ("The Ferry", "Chapter twelve, the ferry. It was late."),
    ("Der Leuchtturm-Wärter", "Zwölftes Kapitel. Der Leuchtturmwärter. Es war spät."),
    ("At Marrow and Slotts", "Chapter 4 At Marrow and Slocks Life went on.")])
def test_a_name_that_was_heard_is_borne_out(name, said):
    assert chapteropenings.borne_out(name, said)


@pytest.mark.parametrize("name", ["The Lighthouse", "The Ferry at Midnight", "..."])
def test_a_name_that_was_not_is_not(name):
    assert not chapteropenings.borne_out(name, "Chapter twelve, the ferry. It was late.")


def test_the_names_that_are_read_out_go_behind_the_numbers():
    rows = _rows("Chapter 1", "Chapter 2", "Epilogue")
    made = chapteropenings.named_rows(
        rows, {0: "Chapter one. The ferry. It was late.",
               1: "Chapter two. They had waited all night."},
        ask=_answer(n1="The Ferry", n2="A Long Wait"))
    assert _titles(made) == ["Chapter 1: The Ferry", "Chapter 2", "Epilogue"]


def test_a_number_is_no_name():
    rows = _rows("1", "2")
    assert chapteropenings.named_rows(
        rows, {0: "Chapter 1", 1: "Chapter 2"},
        ask=_answer(n1="Chapter 1", n2="Chapter 2")) == rows


def test_a_motto_is_no_name_where_the_other_chapters_have_none():
    """Of two works, the first names one chapter of four, and the second each."""
    rows = _rows("1", "2", "3", "4", "A Second Work", "1", "2")
    said = {at: "The sea is wide. The ferry." for at in (0, 1, 2, 3, 5, 6)}
    made = chapteropenings.named_rows(
        rows, said, ask=_answer(n2="The Sea Is Wide", n5="The Ferry", n6="The Sea"))
    assert _titles(made) == ["1", "2", "3", "4", "A Second Work", "1: The Ferry",
                             "2: The Sea"]


@pytest.mark.parametrize("answer", ["", "no idea", '{"titles": [{"id": 9, "title": "x"}, 3]}'])
def test_an_unusable_answer_changes_nothing(answer):
    rows = _rows("1", "2")
    assert chapteropenings.named_rows(
        rows, {0: "x", 1: "y"}, ask=lambda _system, _request: answer) == rows


@pytest.mark.fs
class TestListening:

    @pytest.fixture(autouse=True)
    def _on(self, monkeypatch):
        monkeypatch.setenv(aititles.SWITCH_VARIABLE, "on")
        monkeypatch.setattr(chapters, "duration_ms", lambda _path: 3 * 3600 * 1000)

    def test_a_transcript_that_is_there_is_used(self, tmp_path, monkeypatch):
        monkeypatch.setattr(chapteropenings, "_transcribed",
                            lambda *_args: pytest.fail("transcribed again"))
        said = tmp_path / "book.srt"
        said.write_text(
            "1\n00:00:01,000 --> 00:00:03,000\nChapter one.\n\n"
            "2\n00:00:04,000 --> 00:00:06,000\nThe ferry.\n\n"
            "3\n00:20:00,000 --> 00:20:02,000\nMuch later.\n\n"
            "4\n01:00:01,000 --> 01:00:03,000\nChapter two.\n")
        assert chapteropenings.listen(_rows("1", "2"), "book.m4b", str(said)) == {
            0: "Chapter one. The ferry.", 1: "Chapter two."}

    def test_only_the_numbered_chapters_are_listened_to(self, monkeypatch):
        asked = []
        monkeypatch.setattr(chapteropenings.tooldeps, "tool_present", lambda _tool: True)
        monkeypatch.setattr(
            chapteropenings, "_transcribed",
            lambda _source, spans, _dir: asked.extend(spans) or ["said"] * len(spans))
        found = chapteropenings.listen(_rows("1", "The Pier", "3"), "book.m4b")
        assert found == {0: "said", 2: "said"}
        assert asked == [(0, 3600_000), (7200_000, 10800_000)]

    @pytest.mark.parametrize("titles", [("The Ferry", "The Pier"), ("1", "The Pier")])
    def test_a_book_with_names_is_not(self, monkeypatch, titles):
        monkeypatch.setattr(chapteropenings, "_transcribed",
                            lambda *_args: pytest.fail("listened"))
        assert chapteropenings.listen(_rows(*titles), "book.m4b") == {}


def test_a_recording_that_cannot_be_heard_is_said(monkeypatch, capsys):
    monkeypatch.setattr(chapters, "duration_ms", lambda _path: 0)
    monkeypatch.setattr(chapteropenings.tooldeps, "tool_present", lambda _tool: True)
    monkeypatch.setattr(chapteropenings, "_transcribed", lambda *_a: [])
    assert chapteropenings.listen(_rows("Chapter 1", "Chapter 2"), "/x/gone.m4b") == {}
    assert "Nothing could be heard" in capsys.readouterr().err
