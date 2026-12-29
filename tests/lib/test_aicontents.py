"""Tests for asking a language model to search the web for a book's table of
contents - medialib.lib.aicontents.

The model is a stand-in that records what it was told and answers with
titles. What is pinned: only a book whose chapter names are numbers is asked
about; the model is told the book and its chapters as they stand; its titles
are taken only when there is one for every chapter; and what it was asked is
counted.
"""

import contextlib
import json

import pytest

from medialib.lib import aicontents, llmclient, modelmeter, onlinecover, runcontext

pytestmark = pytest.mark.pure


class _Model:
    """A model that can search, answering ``answer`` - or raising it."""

    model = ""

    def __init__(self, answer, can_search=True):
        self.answer = answer
        self.can_search = can_search
        self.asked = []
        self.purpose = ""
        self.name = "stand-in"

    def searching(self, purpose=""):
        self.purpose = purpose
        return self if self.can_search else None

    @contextlib.contextmanager
    def serving(self, log, *, announce=True):
        yield self

    def ask(self, system, prompt, tally=None, images=()):
        self.asked.append((system, prompt))
        if isinstance(self.answer, Exception):
            raise self.answer
        if tally is not None:
            tally.add(2.0, 40, 900)
        return self.answer


def _rows(*names):
    """OGM rows, a chapter every ten minutes, named ``names``."""
    lines = []
    for number, name in enumerate(names, 1):
        lines.append("CHAPTER%02d=00:%02d:00.000" % (number, (number - 1) * 10))
        lines.append("CHAPTER%02dNAME=%s" % (number, name))
    return lines


def _names(lines):
    return [line.partition("=")[2] for line in lines if line.split("=")[0].endswith("NAME")]


def _book(tmp_path, count=3):
    folder = tmp_path / "Ann Mirelle" / "The Quiet Orchard"
    folder.mkdir(parents=True)
    tracks = []
    for number in range(1, count + 1):
        track = folder / ("%02d.mp3" % number)
        track.write_bytes(b"x")
        tracks.append(str(track))
    return folder, tracks


def _tags(_path):
    return {"album": "The Quiet Orchard", "artist": "Ann Mirelle"}


def _ask(tmp_path, model, lines, **kwargs):
    folder, tracks = _book(tmp_path, len(_names(lines)))
    subject = onlinecover.subject_for(folder.name, 1800,
                                      tag_titles=["The Quiet Orchard"],
                                      tag_creators=["Ann Mirelle"])
    return aicontents.book_titles(
        str(folder), "The Quiet Orchard", lines, tracks, "", subject=subject,
        seconds=1800.0, searchers=[model], probe=_tags, **kwargs)


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    monkeypatch.setenv(aicontents.SWITCH_VARIABLE, "on")


@pytest.mark.parametrize("name", ["01", "Track 02", "CD1 - 03", "Track02",
                                  "Kapitel IV", "Chapter 3 of 40", "Teil 2", ""])
def test_a_name_that_only_numbers_says_nothing(name):
    assert aicontents.says_nothing(name)


@pytest.mark.parametrize("name", ["The Gate", "Prologue", "The 12 Lanterns",
                                  "Civic Hall", "Mid"])
def test_a_name_with_words_of_its_own_says_something(name):
    assert not aicontents.says_nothing(name)


def test_a_book_numbered_but_for_its_ends_is_numbered():
    assert aicontents.numbered(["Prologue", "02", "03", "04", "05", "06",
                                "07", "Epilogue"])
    assert not aicontents.numbered(["Prologue", "02", "The Gate", "Epilogue"])
    assert not aicontents.numbered(["01"])


def test_titles_for_every_chapter_name_them(tmp_path):
    model = _Model('{"chapters": ["The Gate", "The Orchard", "The Well"], '
                   '"source": "https://example.test/contents"}')
    lines = _ask(tmp_path, model, _rows("01", "02", "03"))
    assert _names(lines) == ["The Gate", "The Orchard", "The Well"]
    assert lines[0] == "CHAPTER01=00:00:00.000"
    assert model.purpose == aicontents.PURPOSE


@pytest.mark.parametrize("answer", [
    '{"chapters": ["The Gate", "The Orchard"]}',
    '{"chapters": ["The Gate", "The Orchard", "The Well", "The Wall"]}',
    '{"chapters": []}',
    '{"chapters": ["", "", ""]}',
    '{"chapters": ["The ladder gave way…", "It was late...", "\'Who is there?…\'"]}',
    "I could not find it.",
])
def test_anything_but_a_title_for_every_chapter_keeps_the_numbers(tmp_path, answer):
    rows = _rows("01", "02", "03")
    assert _ask(tmp_path, _Model(answer), rows) == rows


def test_an_entry_of_first_words_keeps_its_number(tmp_path):
    model = _Model(json.dumps({"chapters": [
        "The Gate", "The ladder gave way…", "It was late...", "The Well",
        "'Who is there?…'", "", "'Come in!' said he."]}))
    assert _names(_ask(tmp_path, model, _rows(*"1234567"))) == [
        "The Gate", "2", "3", "The Well", "5", "6", "7"]


def test_a_single_name_may_break_off(tmp_path):
    model = _Model(json.dumps({"chapters": ["The Gate", "And Then…", "The Well"]}))
    assert _names(_ask(tmp_path, model, _rows("1", "2", "3"))) == [
        "The Gate", "And Then…", "The Well"]


_TEXTS = {0: "Chapter one. The Gate. It was late.",
          1: "The ladder gave way with a loud noise. Nobody came.",
          2: "They rowed on, and nobody spoke.",
          3: "By noon the rain had stopped. It was late."}


def test_entries_that_the_text_runs_on_from_are_not_taken():
    assert aicontents.without_first_words(
        ["The Gate", "The ladder gave way", "They rowed on", "By noon the rain"],
        _TEXTS) == ["The Gate", "", "", ""]


@pytest.mark.parametrize("names", [
    # One or two that are found in the text are no such list.
    ["The Gate", "The ladder gave way", "The Chair", "Later"],
    # Names that break off, but are not in the text.
    ["The Gate…", "The Noise…", "The Chair…", "Later…"]])
def test_a_list_the_text_says_nothing_against_is_taken_whole(names):
    assert aicontents.without_first_words(names, _TEXTS) == names


def test_text_without_any_breaks_shows_nothing():
    names = ["The Gate", "The Door", "The Chair"]
    assert aicontents.without_first_words(names, {
        at: "chapter %d %s it was late" % (at, name.lower())
        for at, name in enumerate(names)}) == names


def test_what_is_heard_is_held_against_the_list(tmp_path):
    model = _Model(json.dumps({"chapters": [
        "The Gate", "The ladder gave way", "They rowed on", "By noon the rain"]}))
    rows = _rows("1", "2", "3", "4")
    assert _names(_ask(tmp_path, model, rows, openings=_TEXTS)) == [
        "The Gate", "2", "3", "4"]


def test_named_chapters_are_not_asked_about(tmp_path):
    model = _Model('{"chapters": ["a", "b", "c"]}')
    rows = _rows("The Gate", "The Orchard", "03")
    assert _ask(tmp_path, model, rows) == rows
    assert model.asked == []


def test_the_setting_off_asks_no_model(tmp_path, monkeypatch):
    monkeypatch.setenv(aicontents.SWITCH_VARIABLE, "off")
    model = _Model('{"chapters": ["a", "b", "c"]}')
    rows = _rows("01", "02", "03")
    assert _ask(tmp_path, model, rows) == rows
    assert model.asked == []


def test_a_model_that_cannot_search_is_not_asked(tmp_path):
    model = _Model('{"chapters": ["a", "b", "c"]}', can_search=False)
    rows = _rows("01", "02", "03")
    assert _ask(tmp_path, model, rows) == rows
    assert model.asked == []


def test_a_failing_model_hands_on_to_the_next(tmp_path):
    folder, tracks = _book(tmp_path)
    failing = _Model(llmclient.LlmError("refused"))
    answering = _Model('{"chapters": ["A", "B", "C"]}')
    subject = onlinecover.subject_for(folder.name, 1800)
    lines = aicontents.book_titles(
        str(folder), "Book", _rows("01", "02", "03"), tracks, "",
        subject=subject, seconds=1800.0, searchers=[failing, answering],
        probe=_tags)
    assert _names(lines) == ["A", "B", "C"]


def test_the_model_is_told_the_book_and_its_chapters(tmp_path):
    model = _Model('{"chapters": []}')
    _ask(tmp_path, model, _rows("01", "02", "03"))
    _system, prompt = model.asked[0]
    assert "The Quiet Orchard" in prompt and "Ann Mirelle" in prompt
    assert "01.mp3" in prompt
    assert "The book has 3 chapters" in prompt
    assert "exactly 3 titles" in prompt
    assert "2. at 10:00 (10:00 long): 02" in prompt
    assert "3. at 20:00 (10:00 long): 03" in prompt


def test_what_the_model_was_asked_is_recorded(tmp_path):
    meter = tmp_path / "contents.meter"
    _ask(tmp_path, _Model('{"chapters": []}'), _rows("01", "02", "03"),
         meter_file=str(meter))
    _spans, tally = modelmeter.gathered(str(meter))
    assert tally.requests == 1
    assert tally.tokens == 40


def test_the_user_s_instructions_go_with_the_question(tmp_path):
    told = []
    for text in ("", "leave out the subtitles"):
        runcontext.settle(runcontext.INSTRUCTIONS_VARIABLE, text)
        model = _Model('{"chapters": ["A", "B", "C"]}')
        lines = _ask(tmp_path / (text or "none"), model, _rows("01", "02", "03"))
        assert _names(lines) == ["A", "B", "C"]
        told.append(model.asked[0][0])
    assert told[0] == aicontents.SYSTEM
    assert told[1].startswith(aicontents.SYSTEM + "\n\n")
    assert "leave out the subtitles" in told[1]


def test_instructions_do_not_change_where_chapters_start(tmp_path):
    runcontext.settle(runcontext.INSTRUCTIONS_VARIABLE, "two parts only")
    rows = _rows("01", "02", "03")
    model = _Model('{"chapters": ["One", "Two"]}')
    assert _ask(tmp_path, model, rows) == rows


# --- filling in what was not heard ---------------------------------------------

_HEARD = ("Chapter 1: The Gate", "Chapter 2", "Chapter 3: The Well", "Chapter 4: The Hill")


def _filled(tmp_path, *found, **kwargs):
    return _names(_ask(tmp_path, _Model(json.dumps({"chapters": list(found)})),
                       _rows(*_HEARD), heard=(2, 3), **kwargs))


def test_missing_names_are_filled_and_heard_ones_spelt_as_printed(tmp_path):
    assert _filled(tmp_path, "The Gates", "The Path", "The Wells", "On the Hill") == [
        "Chapter 1: The Gate", "Chapter 2: The Path", "Chapter 3: The Wells",
        "Chapter 4: On the Hill"]


def test_a_table_of_contents_that_disagrees_is_not_used(tmp_path):
    assert _filled(tmp_path, "Morning", "The Path", "Noon", "Evening") == list(_HEARD)


@pytest.mark.parametrize("found, names", [
    # The recording has credits that the book has not.
    (["The Gate", "The Path", "The Well"],
     ["Chapter 1", "Chapter 2: The Gate", "Chapter 3: The Path", "Chapter 4: The Well",
      "Chapter 5"]),
    # An entry without a name keeps its place.
    (["The Gate", "", "The Well"],
     ["Chapter 1", "Chapter 2: The Gate", "Chapter 3", "Chapter 4: The Well",
      "Chapter 5"]),
    # The book has more between two names than the recording.
    (["The Gate", "The Path", "The Ford", "The Well"],
     ["Chapter 1", "Chapter 2: The Gate", "Chapter 3", "Chapter 4: The Well",
      "Chapter 5"]),
    (["Foreword", "The Gate", "Chapter 2: The Path", "The Well", "The Hill"],
     ["Chapter 1: Foreword", "Chapter 2: The Gate", "Chapter 3: The Path",
      "Chapter 4: The Well", "Chapter 5: The Hill"])])
def test_a_table_of_contents_is_lined_up_by_the_names_in_it(found, names):
    assert aicontents.filled(["Chapter 1", "Chapter 2: The Gate", "Chapter 3",
                              "Chapter 4: The Well", "Chapter 5"], found, ()) == names


def test_without_filling_a_book_with_names_is_not_asked_about(tmp_path):
    model = _Model("")
    assert _names(_ask(tmp_path, model, _rows(*_HEARD))) == list(_HEARD)


def test_a_shelf_of_books_is_not_looked_up(tmp_path):
    model = _Model("")
    names = ["Chapter %d" % number for number in range(1, aicontents.MOST_CHAPTERS + 2)]
    assert _names(_ask(tmp_path, model, _rows(*names))) == names
    assert not model.asked


@pytest.mark.parametrize("title", [
    "Chapter 12", "12", "Kapitel IV", "Track 03",
    "Harbour Tales: Part Two: Chapter 5"])
def test_a_title_that_only_numbers_is_bare(title):
    assert aicontents.bare(title)


@pytest.mark.parametrize("title", ["Chapter 12: The Ferry", "Prologue", ""])
def test_a_title_with_a_name_is_not(title):
    assert not aicontents.bare(title)


def test_a_collection_divides_where_its_numbers_begin_again():
    names = ["Credits", "The Quiet Orchard, read by Ann Mirelle", "Chapter 1",
             "Chapter 2: The Gate", "The Salt Road, read by Ann Mirelle", "Preface",
             "Chapter 1", "Chapter 2"]
    assert aicontents.works(names) == [range(4), range(4, 8)]


def test_a_collection_divides_where_its_titles_name_another_work():
    names = ["%s: Part %s: Chapter %d" % (work, part, number)
             for work in ("The Quiet Orchard", "The Salt Road")
             for part in ("One", "Two") for number in (1, 2)]
    assert aicontents.works(names) == [range(4), range(4, 8)]


def _chapters(label, *numbers):
    return ["%s %s: Scene %s" % (label, number, number) for number in numbers]


@pytest.mark.parametrize("tale", [
    ["Stave One: The Knock", "Stave Two: The First Visitor", "Stave Three: The End of It"],
    ["Stave I", "Stave II", "Stave III"],
    ["Stave 1", "Stave 2", "Stave 3"],
    ["Chapter One", "Chapter Two", "Chapter Three"],
    ["Kapitel Eins", "Kapitel Zwei", "Kapitel Drei", "Kapitel Vier", "Kapitel Fünf"],
    ["I", "II", "III", "IV"],
    ["Chapitre Un", "Chapitre Deux", "Chapitre Trois"],
    ["Stave One", "Stave Two", "Stave Three", "Interlude", "Stave Four"]])
def test_a_work_whose_numbers_are_no_digits_is_one_of_its_own(tale):
    names = ["The Quiet Orchard, read by A. Reader", "Chapter 1", "Chapter 2", "Chapter 3",
             "The Thaw at Hobb Lane, read by B. Reader", *tale,
             "The Copper Weir at Dunmere, read by C. Reader", "Preface",
             "Chapter 1", "Chapter 2", "Chapter 3"]
    end = 5 + len(tale)
    assert aicontents.works(names) == [range(4), range(4, end), range(end, len(names))]


def test_works_of_a_single_chapter_stand_apart():
    names = ["The Gate", "Chapter 1", "The Well", "Chapter 1",
             "The Thaw at Hobb Lane", *_chapters("Chapter", "One", "Two", "Three"),
             "The Copper Weir at Dunmere", "Chapter 1"]
    assert aicontents.works(names) == [range(2), range(2, 4), range(4, 8), range(8, 10)]


_SPELT = ("One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten",
          "Eleven", "Twelve", "Thirteen", "Fourteen", "Fifteen", "Sixteen", "Seventeen",
          "Eighteen", "Nineteen", "Twenty", "Twenty-One", "Twenty Two", "Twenty-Three")
_GERMAN = ("Eins", "Zwei", "Drei", "Vier", "Fünf", "Sechs", "Sieben", "Acht", "Neun",
           "Zehn", "Elf", "Zwölf", "Dreizehn", "Vierzehn", "Fünfzehn", "Sechzehn",
           "Siebzehn", "Achtzehn", "Neunzehn", "Zwanzig", "Einundzwanzig",
           "Zweiundzwanzig", "Dreiundzwanzig")


@pytest.mark.parametrize("label, numbers", [
    ("Chapter ", _SPELT), ("", _SPELT), ("Kapitel ", _GERMAN)])
def test_works_with_spelt_numbers_divide_where_those_begin_again(label, numbers):
    novel = ["%s%s: The Gate" % (label, number) for number in numbers]
    names = ["The Quiet Orchard", *novel, "The Copper Weir at Dunmere", *novel]
    assert aicontents.works(names) == [range(24), range(24, 48)]


@pytest.mark.parametrize("numbers", [("1", "2", "3"), ("One", "Two", "Three"),
                                     ("I", "II", "III")])
@pytest.mark.parametrize("books", [("Book One", "Book Two", "Book Three"),
                                   ("Part I", "Part II", "Part III"),
                                   ("Part 1", "Part 2", "Part 3"),
                                   ("Book One: The Gate", "Book Two: The Well",
                                    "Book Three: The Hill")])
def test_the_books_of_a_novel_divide_with_their_chapters(books, numbers):
    names = [name for book in books for name in (book, *_chapters("Chapter", *numbers))]
    assert aicontents.works(names) == [range(4), range(4, 8), range(8, 12)]


@pytest.mark.parametrize("names", [
    # Chapters that count on through the parts.
    ["Part One", *_chapters("Chapter", 1, 2, 3), "Part Two", *_chapters("Chapter", 4, 5, 6),
     "Part Three", *_chapters("Chapter", 7, 8)],
    ["Part I", *_chapters("Chapter", "I", "II", "III"), "Part II",
     *_chapters("Chapter", "IV", "V", "VI")],
    # Something with numbers of its own among them, or after them.
    [*_chapters("Chapter", 1, 2, 3), *_chapters("Day", "One", "Two", "Three"),
     *_chapters("Chapter", 4, 5)],
    [*_chapters("Chapter", "One", "Two", "Three"), *_chapters("Day", "One", "Two", "Three"),
     *_chapters("Chapter", "Four", "Five")],
    [*_chapters("Chapter", 1, 2, 3), "Epilogue", "Appendix I", "Appendix II", "Appendix III"],
    # Several chapters of a part, each with its name in front.
    ["Part One: The Gate", "Part One: The Well", "Part Two", "Part Three", "Part Four"]])
def test_a_list_numbered_straight_through_is_one_work(names):
    assert aicontents.works(names) == [range(len(names))]


def test_each_work_of_a_collection_is_looked_up_with_its_own_list(tmp_path, monkeypatch):
    monkeypatch.setattr(aicontents, "MOST_CHAPTERS", 5)
    model = _Model(json.dumps({"chapters": ["The Gate", "The Path", "The Well"]}))
    rows = _rows("Chapter 1: The Gate", "Chapter 2", "Chapter 3: The Well",
                 "Chapter 1", "Chapter 2", "Chapter 3")
    assert _names(_ask(tmp_path, model, rows, heard=(0, 2))) == [
        "Chapter 1: The Gate", "Chapter 2: The Path", "Chapter 3: The Well",
        "Chapter 1", "Chapter 2", "Chapter 3"]
    [(_system, request)] = model.asked
    assert "entries 1 to 3 of a collection" in request
