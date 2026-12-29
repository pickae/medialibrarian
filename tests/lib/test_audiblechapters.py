"""The names of numbered chapters, from the list Audible has for the recording."""

import json

import pytest

from medialib.lib import audiblechapters, chapters
from medialib.lib.webfetch import Reply

pytestmark = pytest.mark.pure

NUMBER = "B0TESTBOOK"
GONE = Reply(None, "404", True)
# A jingle of 1.5 s first and one of 3 s last; "Book One" has a second to itself.
LIST = [(0, "Opening Credits"), (31500, "Book One"), (32500, "Chapter 1"),
        (91500, "The Ferry.mp3")]
STARTS = [0, 30000, 90000]
LENGTH = 120000


def _answer(entries=LIST, length=LENGTH + 4500):
    return json.dumps({
        "brandIntroDurationMs": 1500, "brandOutroDurationMs": 3000,
        "runtimeLengthMs": length,
        "chapters": [{"startOffsetMs": at, "title": title} for at, title in entries]})


def _rows(*titles, starts=STARTS):
    rows = []
    for number, (start, title) in enumerate(zip(starts, titles, strict=True), 1):
        rows += ["CHAPTER%02d=00:%02d:%02d.000" % (
            number, start // 60000, start // 1000 % 60),
                 "CHAPTER%02dNAME=%s" % (number, title)]
    return rows


def _named(rows, reply=None, tags=None, length=LENGTH, asked=None):
    def fetch(number, store):
        if asked is not None:
            asked.append((number, store))
        return reply or Reply(_answer().encode())
    made = audiblechapters.named_rows(
        rows, "/x/book.opus", fetch=fetch, duration=lambda _path: length,
        probe=lambda _path: {"audible_asin": NUMBER} if tags is None else tags)
    return [title for _start, title in chapters._row_chapters(made)]


NUMBERED = ["Chapter 1", "Chapter 2", "Chapter 3"]


def test_numbered_chapters_take_the_names_and_a_heading_goes_in_front():
    assert _named(_rows(*NUMBERED)) == [
        "Opening Credits", "Book One: Chapter 1", "The Ferry"]


def test_a_name_that_is_there_stays():
    assert _named(_rows("Chapter 1", "Salt", "Chapter 3")) == [
        "Opening Credits", "Salt", "The Ferry"]


def test_a_recording_without_the_jingle_fits_too():
    entries = [(max(0, at - 1500), title) for at, title in LIST]
    assert _named(_rows(*NUMBERED), Reply(_answer(entries, LENGTH).encode()))[2] \
        == "The Ferry"


@pytest.mark.parametrize("starts, length", [
    (STARTS, LENGTH + 60000),            # another length
    ([0, 30000, 80000], LENGTH),         # a chapter somewhere else
])
def test_the_list_of_another_recording_is_not_taken(starts, length):
    assert _named(_rows(*NUMBERED, starts=starts), length=length) == NUMBERED


def test_a_recording_divided_otherwise_is_not_named():
    assert _named(_rows("Chapter 1", "Chapter 2", starts=[0, 30000])) == [
        "Chapter 1", "Chapter 2"]


@pytest.mark.parametrize("text", ["", "[]", "{}", '{"chapters": 1}', '{"chapters": []}',
                                  '{"chapters": [{"title": "a"}]}'])
def test_an_answer_that_is_no_list(text):
    assert audiblechapters.parsed(text) is None


def test_a_list_of_numbers_alone_changes_nothing():
    entries = [(0, "Chapter 0"), (31500, "Chapter 1"), (91500, "Chapter 2")]
    assert _named(_rows(*NUMBERED), Reply(_answer(entries).encode())) == NUMBERED


def test_the_stores_are_asked_in_turn_until_one_has_it():
    asked = []

    def fetch(number, store):
        asked.append(store)
        return Reply(_answer().encode()) if store == "ca" else GONE
    assert audiblechapters.published(NUMBER, fetch)
    assert asked == ["us", "uk", "ca"]


def test_a_site_that_does_not_answer_is_asked_once():
    asked = []
    assert _named(_rows(*NUMBERED), Reply(None, "no network"), asked=asked) == NUMBERED
    assert len(asked) == 1


@pytest.mark.parametrize("titles, tags, off", [
    (["Salt", "Rope", "Sand"], None, False), (NUMBERED, {}, False),
    (NUMBERED, None, True)])
def test_nothing_is_asked_without_need(titles, tags, off, monkeypatch):
    if off:
        monkeypatch.setenv(audiblechapters.SWITCH_VARIABLE, "off")
    asked = []
    assert _named(_rows(*titles), tags=tags, asked=asked) == titles
    assert not asked


@pytest.mark.parametrize("tags, audio, tracks, number", [
    ({"asin": "b0testbook"}, "/x/a.m4b", (), NUMBER),
    ({"asin": "no number"}, "/x/a.m4b", (), ""),
    ({}, "/x/A Book [B0TESTBOOK].m4b", (), NUMBER),
    ({}, "/x/A Book [dQw4w9WgXcQ].m4b", (), ""),
    ({}, "/tmp/Book.opus", ("/x/A Book [B0TESTBOOK]/01.mp3",), NUMBER)])
def test_where_the_number_is_found(tags, audio, tracks, number):
    assert audiblechapters.asin(audio, tracks, lambda _path: tags) == number
