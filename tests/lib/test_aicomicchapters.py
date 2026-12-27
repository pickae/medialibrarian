"""Tests for finding a long comic's chapters - medialib.lib.aicomicchapters.

The vision model is a stand-in that answers each page by its file name; the
searching model one that records what it was told. What is pinned:
- a page's answer is read as a start only for "book" or "chapter", and as
  sure only at medium or high confidence;
- without research, sure book starts win over chapter starts, close starts
  merge, and the first page always starts a chapter;
- the research is told every start read, sure or not, and its answer is
  taken only on listed pages, each with a title; it is given
  RESEARCH_ITEMS items' time;
- no searching model, the setting off, or an unusable answer falls back to
  the read step's own starts; a page left unanswered is no chapters at all.
"""

from __future__ import annotations

import contextlib
import json
import pathlib

import pytest

from medialib.lib import aicomicchapters as acc
from medialib.lib import (
    comicchapters,
    llmclient,
    llmrequest,
    llmroster,
    modelmeter,
    runcontext,
)
from medialib.lib.aicomicchapters import PageRead
from medialib.lib.comicchapters import ComicChapter

pytestmark = pytest.mark.pure


class _Vision:
    """A vision stand-in: a page named ``*_book_Title`` starts a book,
    ``*_chap_Title`` a chapter, ``*_unsure_Title`` a book it is unsure of,
    ``*_mute`` is never answered; any other page starts nothing."""

    harness = None
    context_tokens = None
    name = model = "vision-stub"
    ask_pictures = llmclient.Llm.ask_pictures

    def __init__(self):
        self.requests = 0

    @contextlib.contextmanager
    def serving(self, _log):
        yield self

    def lanes(self):
        return 1

    def sees_images(self):
        return True

    @staticmethod
    def _verdict(path: str):
        stem = pathlib.Path(path).stem
        parts = stem.split("_", 2)
        kind = parts[1] if len(parts) > 1 else ""
        title = parts[2].replace("-", " ") if len(parts) > 2 else ""
        if kind == "mute":
            return None
        if kind in ("book", "chap", "unsure"):
            return {"starts": "chapter" if kind == "chap" else "book",
                    "title": title,
                    "confidence": "low" if kind == "unsure" else "high"}
        return {"starts": "no", "title": "", "confidence": "high"}

    def ask(self, system, prompt, tally=None, images=(), **_kwargs):
        self.requests += 1
        if tally is not None:
            tally.add(0.5, 25, 400)
        verdicts = [self._verdict(path) for path in images]
        if any(verdict is None for verdict in verdicts):
            raise llmclient.LlmError("no answer")
        if len(verdicts) == 1:
            return json.dumps(verdicts[0])
        return json.dumps(verdicts)


class _Searcher:
    """A searching stand-in answering ``answer``, or unable to search."""

    model = ""

    def __init__(self, answer, can_search=True):
        self.answer = answer
        self.can_search = can_search
        self.asked: list[tuple[str, str]] = []
        self.name = "searcher-stub"

    def searching(self, purpose=""):
        self.purpose = purpose
        return self if self.can_search else None

    @contextlib.contextmanager
    def serving(self, log, *, announce=True):
        yield self

    def ask(self, system, prompt, tally=None, images=()):
        self.asked.append((system, prompt))
        if tally is not None:
            tally.add(2.0, 40, 900)
        return self.answer


def _pages(tmp_path, count: int, named: dict[int, str]):
    """``count`` pages, page N (from 1) named ``NNN<named[N]>.avif``."""
    paths = []
    for number in range(1, count + 1):
        page = tmp_path / ("%03d%s.avif" % (number, named.get(number, "")))
        page.write_bytes(b"x")
        paths.append(str(page))
    return paths


def _as_is(path, _dest):
    return path


class TestParsePage:
    @pytest.mark.parametrize("answer, read", [
        ('{"starts": "book", "title": "Ember Coast #1", "confidence": "high"}',
         PageRead("book", "Ember Coast #1", True)),
        ('{"starts": "Chapter", "title": " Part  Two ", "confidence": 0.7}',
         PageRead("chapter", "Part Two", True)),
        ('{"starts": "book", "title": "x", "confidence": "low"}',
         PageRead("book", "x", False)),
        ('{"starts": "no", "title": "", "confidence": "high"}', PageRead()),
        ("not json", PageRead()),
        ('{"starts": "intro", "title": "A word before", "confidence": "high"}',
         PageRead("intro", "A word before", True)),
        ('{"starts": "contents", "title": "", "confidence": "high", "entries": '
         '["1. Salt", " ", "2.  Rope"]}',
         PageRead(entries=("1. Salt", "2. Rope"))),
        ('{"starts": "contents", "entries": "Salt"}', PageRead()),
    ])
    def test_reads(self, answer, read):
        assert acc.parse_page(answer) == read


class TestPickStarts:
    def test_an_anthology_keeps_its_books_only(self):
        reads = [PageRead()] * 60
        reads[0] = PageRead("book", "Ember Coast #1", True)
        reads[10] = PageRead("chapter", "Interlude", True)
        reads[30] = PageRead("book", "Ember Coast #2", True)
        assert acc.pick_starts(reads, 60) == [
            ComicChapter(0, "Ember Coast #1"), ComicChapter(30, "Ember Coast #2")]

    def test_one_book_keeps_its_chapters(self):
        reads = [PageRead()] * 40
        reads[12] = PageRead("chapter", "Two", True)
        reads[25] = PageRead("chapter", "Three", True)
        assert acc.pick_starts(reads, 40) == [
            ComicChapter(0, ""), ComicChapter(12, "Two"),
            ComicChapter(25, "Three")]

    def test_close_starts_merge_and_unsure_ones_do_not_count(self):
        reads = [PageRead()] * 40
        reads[20] = PageRead("book", "", True)
        reads[22] = PageRead("book", "Second Tide", True)
        reads[30] = PageRead("book", "Maybe", False)
        assert acc.pick_starts(reads, 40) == [
            ComicChapter(0, ""), ComicChapter(20, "Second Tide")]

    def test_nothing_found_is_no_chapters(self):
        assert acc.pick_starts([PageRead()] * 20, 20) == []

    @pytest.mark.parametrize("starts,found", [
        ({1: "book Tide Tales", 2: "intro A word before", 4: "chapter Salt",
          30: "chapter Rope"}, {1: "A word before", 4: "Salt", 30: "Rope"}),
        ({1: "book Tide Tales", 5: "intro A word before", 9: "book Salt",
          30: "book Rope"}, {1: "A word before", 9: "Salt", 30: "Rope"}),
        ({1: "book Tide Tales", 4: "chapter Salt", 30: "chapter Rope"},
         {1: "Salt", 30: "Rope"}),
        ({1: "book Tide Tales", 9: "book Salt", 40: "book Rope",
          72: "chapter Sand", 104: "chapter Foam"},
         {1: "Tide Tales", 9: "Salt", 40: "Rope", 72: "Sand", 104: "Foam"}),
        ({1: "book Tide Tales", 9: "chapter Salt", 40: "book Tide Tales 2",
          72: "chapter Rope"},
         {1: "Tide Tales", 9: "Salt", 40: "Tide Tales 2", 72: "Rope"}),
        ({1: "book Tide Tales", 3: "contents 1. Salt, 2. Rope, Short: Sand",
          5: "intro A word before", 9: "book 1 | SALT", 30: "chapter Low tide",
          40: "book 2 | Ro pe", 42: "chapter Rope", 72: "chapter Sand",
          75: "book Sand - my dear", 110: "chapter The making of"},
         {1: "A word before", 9: "Salt", 40: "Rope", 72: "Short: Sand"}),
        ({1: "book Tide Tales", 3: "contents A word before, Salt, Rope",
          5: "intro A word before Salt", 9: "book Tide: Salt", 30: "book Low",
          40: "chapter Rope"}, {1: "A word before", 9: "Salt", 40: "Rope"}),
        ({1: "book Tide Tales", 3: "contents 1. Salt, 2. Rope, 3. Sand",
          9: "chapter Salt", 40: "book Rope", 72: "book Foam"},
         {1: "Tide Tales", 9: "Salt", 40: "Rope", 72: "Foam"}),
        ({1: "book Tide Tales", 3: "book Tide - Tales", 5: "intro A word before",
          15: "book Salt", 60: "book Rope"},
         {1: "A word before", 15: "Salt", 60: "Rope"}),
        ({1: "chapter Salt", 4: "chapter Rope", 7: "chapter Sand"},
         {1: "Salt", 4: "Rope", 7: "Sand"}),
        ({1: "book Tide 1", 3: "chapter Salt", 41: "book Tide 2",
          43: "chapter Rope", 81: "book Tide 3", 84: "chapter Sand"},
         {1: "Tide 1", 41: "Tide 2", 81: "Tide 3"}),
        ({1: "book Tide 1", 2: "intro A word before", 41: "book Tide 2",
          81: "book Tide 3"},
         {1: "Tide 1", 2: "A word before", 41: "Tide 2", 81: "Tide 3"}),
        ({1: "book Tide Tales", 5: "intro A word before", 7: "chapter Tide 1",
          8: "chapter Salt", 40: "book Tide 2", 41: "book Rope", 80: "book Tide 3",
          81: "chapter Sand", 118: "intro About us"},
         {1: "A word before", 7: "Tide 1", 40: "Tide 2: Rope",
          80: "Tide 3: Sand"}),
        ({1: "book Tide 1", 60: "book Tide 2", 62: "book Tide 2: Rope"},
         {1: "Tide 1", 60: "Tide 2: Rope"}),
        ({1: "book Tide 1", 60: "book Tide 2", 120: "book Tide"},
         {1: "Tide 1", 60: "Tide 2"})],
        ids=["an intro close before the first", "an intro after the cover",
             "a short cover part", "read as books and as chapters",
             "one book among chapters", "all the contents found",
             "the introduction among the contents",
             "one of the contents not found", "a title page before the intro",
             "strips of three pages", "an omnibus",
             "an editorial in the first issue",
             "an introduction to an omnibus",
             "a cover and its title page", "a back cover"])
    def test_the_list(self, starts, found):
        reads = [PageRead()] * 120
        for page, said in starts.items():
            kind, title = said.split(" ", 1)
            reads[page - 1] = PageRead(entries=tuple(title.split(", "))) \
                if kind == "contents" else PageRead(kind, title, True)
        assert {chapter.first_page + 1: chapter.title
                for chapter in acc.pick_starts(reads, 120)} == found


class TestSettled:
    reads = [PageRead()] * 50

    def setup_method(self):
        self.reads = [PageRead()] * 50
        self.reads[0] = PageRead("book", "EC 1", True)
        self.reads[2] = PageRead("chapter", "inner title", True)
        self.reads[24] = PageRead("book", "", False)

    def _answer(self, chapters):
        return json.dumps({"chapters": chapters, "source": "a contents page"})

    def test_takes_listed_pages_with_titles(self):
        chapters, why = acc.settled_chapters(self._answer(
            [{"page": 3, "title": "Ember Coast #1: Salt"},
             {"page": 25, "title": "Ember Coast #2: Rope"}]), self.reads, 50)
        assert chapters == [ComicChapter(0, "Ember Coast #1: Salt"),
                            ComicChapter(24, "Ember Coast #2: Rope")]
        assert why == "a contents page"

    @pytest.mark.parametrize(("cover", "opening"), [
        ("EC 1", "EC 1"), ("", comicchapters.OPENING_TITLE)])
    def test_a_late_first_chapter_keeps_its_page(self, cover, opening):
        self.reads[0] = PageRead("book", cover, True)
        self.reads[40] = PageRead("chapter", "", True)
        chapters, _why = acc.settled_chapters(self._answer(
            [{"page": 25, "title": "Salt"}, {"page": 41, "title": "Rope"}]),
            self.reads, 50)
        assert chapters == [ComicChapter(0, opening), ComicChapter(24, "Salt"),
                            ComicChapter(40, "Rope")]

    @pytest.mark.parametrize("chapters", [
        [{"page": 1, "title": "A"}, {"page": 13, "title": "not listed"}],
        [{"page": 1, "title": "A"}, {"page": 25, "title": ""}],
        [{"page": 1, "title": "A"}],
        [],
        [{"page": "one", "title": "A"}, {"page": 25, "title": "B"}],
    ])
    def test_refuses_what_it_cannot_take(self, chapters):
        assert acc.settled_chapters(self._answer(chapters), self.reads,
                                    50)[0] is None

    def test_the_prompt_lists_every_start_read(self):
        prompt = acc.contents_prompt("Ember Coast Omnibus.cbz", 50, self.reads)
        assert "Its name: Ember Coast Omnibus.cbz" in prompt
        assert "50 pages." in prompt
        assert '- page 1: book start, sure, 2 page(s) to the next; title read: "EC 1"' \
            in prompt
        assert "- page 25: book start, unsure, 26 page(s) to the next; " \
               "title read: (none)" in prompt
        assert "table of contents" not in prompt

    def test_the_prompt_has_the_printed_table_of_contents(self):
        self.reads[1] = PageRead(entries=("1. Salt 9", "2. Rope 57"))
        prompt = acc.contents_prompt("Ember Coast.cbz", 50, self.reads)
        assert "- page 2: 1. Salt 9\n- page 2: 2. Rope 57\n" in prompt
        assert "- page 2: " not in prompt.split("## The starts")[1]

    def test_a_start_listed_twice_begins_on_its_first_page(self):
        self.reads[22] = PageRead("book", "Rope", True)
        self.reads[24] = PageRead("chapter", "ROPE!", True)
        chapters, _why = acc.settled_chapters(self._answer(
            [{"page": 1, "title": "Salt"}, {"page": 25, "title": "Rope"}]),
            self.reads, 50)
        assert chapters == [ComicChapter(0, "Salt"), ComicChapter(22, "Rope")]

    @pytest.mark.parametrize("cover", [[], [{"page": 1, "title": "EC"}]])
    def test_the_cover_belongs_to_the_introduction(self, cover):
        self.reads[4] = PageRead("intro", "A word before", True)
        chapters, _why = acc.settled_chapters(self._answer(
            [*cover, {"page": 5, "title": "A word before"},
             {"page": 25, "title": "Rope"}]), self.reads, 50)
        assert chapters == [ComicChapter(0, "A word before"),
                            ComicChapter(24, "Rope")]


class TestFind:
    named = {1: "_book_Ember-Coast-1", 9: "_unsure_Ember-Coast-2",
             17: "_book_Ember-Coast-3"}

    def test_the_research_settles_the_chapters(self, tmp_path):
        paths = _pages(tmp_path, 24, self.named)
        searcher = _Searcher(json.dumps({"chapters": [
            {"page": 1, "title": "Ember Coast #1"},
            {"page": 9, "title": "Ember Coast #2"},
            {"page": 17, "title": "Ember Coast #3"}]}))
        vision_meter = tmp_path / "vision.meter"
        research_meter = tmp_path / "research.meter"

        chapters = acc.find_comic_chapters(
            paths, book_name="Ember Coast Omnibus.cbz", models=[_Vision()],
            searchers=[searcher], meter_file=str(vision_meter),
            contents_meter_file=str(research_meter), prepare=_as_is)

        assert chapters == [ComicChapter(0, "Ember Coast #1"),
                            ComicChapter(8, "Ember Coast #2"),
                            ComicChapter(16, "Ember Coast #3")]
        assert searcher.purpose == acc.CONTENTS_PURPOSE
        system, prompt = searcher.asked[0]
        assert system == acc.CONTENTS_SYSTEM
        assert "page 9: book start, unsure" in prompt
        assert modelmeter.gathered(str(vision_meter))[1].requests == 3
        assert modelmeter.gathered(str(research_meter))[1].requests == 1

    def test_the_research_has_three_items_time(self, tmp_path, monkeypatch):
        monkeypatch.setattr(llmroster, "item_seconds", lambda: 100.0)
        left = []

        class _Timed(_Searcher):
            def ask(self, system, prompt, tally=None, images=()):
                left.append(llmrequest._seconds_left())
                return super().ask(system, prompt, tally, images)

        acc.find_comic_chapters(
            _pages(tmp_path, 24, self.named), models=[_Vision()],
            searchers=[_Timed("")], prepare=_as_is)
        # A hair over the full time is the clock not having ticked yet: on
        # Windows it often has not, and the deadline's float arithmetic can
        # then round the time left to a shade above it.
        assert 100 * acc.RESEARCH_ITEMS - 30 < left[0] \
            <= 100 * acc.RESEARCH_ITEMS + 1e-6

    def test_a_model_that_cannot_search_settles_them_too(self, tmp_path):
        model = _Searcher(json.dumps({"chapters": [
            {"page": 1, "title": "One"}, {"page": 9, "title": "Two"}]}),
            can_search=False)
        assert acc.find_comic_chapters(
            _pages(tmp_path, 24, self.named), models=[_Vision()],
            searchers=[model], prepare=_as_is) == [
                ComicChapter(0, "One"), ComicChapter(8, "Two")]
        assert len(model.asked) == 1

    @pytest.mark.parametrize("second,titles", [
        ({"chapters": [{"page": 1, "title": "One"}, {"page": 9, "title": "Two"}]},
         ["One", "Two"]),
        ({"chapters": []}, ["Ember Coast 1", "Ember Coast 3"])])
    def test_an_unusable_last_look_is_taken_once_more(self, tmp_path, second, titles):
        class _Unsure(_Searcher):
            def ask(self, system, prompt, tally=None, images=()):
                self.answer = json.dumps(second if self.asked else {"chapters": []})
                return super().ask(system, prompt, tally, images)

        model = _Unsure("")
        found = acc.find_comic_chapters(
            _pages(tmp_path, 24, self.named), models=[_Vision()],
            searchers=[model], prepare=_as_is)
        assert [chapter.title for chapter in found] == titles
        assert len(model.asked) == 2

    def test_a_table_of_contents_found_in_full_leaves_nothing_to_ask(
            self, tmp_path):
        reads = [PageRead()] * 24
        reads[1] = PageRead(entries=("One", "Two"))
        reads[3] = PageRead("chapter", "One", True)
        reads[12] = PageRead("book", "Two", True)
        model = _Searcher("{}")
        assert acc.find_comic_chapters(
            _pages(tmp_path, 24, {}), models=[], reads=reads,
            searchers=[model]) == [ComicChapter(0, "One"), ComicChapter(12, "Two")]
        assert model.asked == []

    @pytest.mark.parametrize("read,settled", [
        ("One salt road", True), ("ONE: salt road!", True),
        ("One malt road", False)])
    def test_a_title_read_two_ways_is_asked_about(self, read, settled):
        reads = [PageRead()] * 24
        reads[1] = PageRead(entries=("One salt road", "Two"))
        reads[3] = PageRead("chapter", read, True)
        reads[12] = PageRead("book", "Two", True)
        assert acc.settled_by_contents(reads, 24) is settled
        assert acc.pick_starts(reads, 24) == [
            ComicChapter(0, "One salt road"), ComicChapter(12, "Two")]

    def test_the_user_s_instructions_reach_both_steps(self, tmp_path):
        runcontext.settle(runcontext.INSTRUCTIONS_VARIABLE, "Title them 'Part 1'.")
        told = []

        class _Told(_Vision):
            def ask(self, system, prompt, tally=None, images=(), **more):
                told.append(system)
                return super().ask(system, prompt, tally, images, **more)

        model = _Searcher("{}")
        acc.find_comic_chapters(_pages(tmp_path, 24, self.named),
                                models=[_Told()], searchers=[model],
                                prepare=_as_is)
        assert [system.count("Title them 'Part 1'.")
                for system in (told[0], model.asked[0][0])] == [1, 1]

    def test_and_go_before_the_table_of_contents(self, tmp_path):
        runcontext.settle(runcontext.INSTRUCTIONS_VARIABLE, "Title them 'Part 1'.")
        reads = [PageRead()] * 24
        reads[1] = PageRead(entries=("One", "Two"))
        reads[3] = PageRead("chapter", "One", True)
        reads[12] = PageRead("book", "Two", True)
        model = _Searcher(json.dumps({"chapters": [
            {"page": 4, "title": "Part 1"}, {"page": 13, "title": "Part 2"}]}))
        assert acc.find_comic_chapters(
            _pages(tmp_path, 24, {}), models=[], reads=reads,
            searchers=[model]) == [ComicChapter(0, "Part 1"),
                                   ComicChapter(12, "Part 2")]

    def test_without_an_answer_the_sure_starts_stand(self, tmp_path):
        paths = _pages(tmp_path, 24, self.named)
        chapters = acc.find_comic_chapters(
            paths, models=[_Vision()],
            searchers=[_Searcher("", can_search=False)], prepare=_as_is)
        assert chapters == [ComicChapter(0, "Ember Coast 1"),
                            ComicChapter(16, "Ember Coast 3")]

    def test_research_switched_off_is_not_asked(self, tmp_path, monkeypatch):
        monkeypatch.setenv(acc.CONTENTS_VARIABLE, "off")
        paths = _pages(tmp_path, 24, self.named)
        searcher = _Searcher("{}")
        chapters = acc.find_comic_chapters(
            paths, models=[_Vision()], searchers=[searcher], prepare=_as_is)
        assert searcher.asked == []
        assert len(chapters) == 2

    def test_an_unusable_answer_falls_back(self, tmp_path):
        paths = _pages(tmp_path, 24, self.named)
        chapters = acc.find_comic_chapters(
            paths, models=[_Vision()],
            searchers=[_Searcher('{"chapters": [{"page": 5, "title": "x"}, '
                                 '{"page": 9, "title": "y"}]}')],
            prepare=_as_is)
        assert [chapter.first_page for chapter in chapters] == [0, 16]

    def test_a_page_left_unanswered_is_no_chapters(self, tmp_path,
                                                   monkeypatch):
        monkeypatch.setenv("comicChapterBatch", "4")
        paths = _pages(tmp_path, 24, {**self.named, 12: "_mute"})
        searcher = _Searcher("{}")
        assert acc.find_comic_chapters(
            paths, models=[_Vision()], searchers=[searcher],
            prepare=_as_is) == []
        assert searcher.asked == []

    def test_pages_already_read_are_not_looked_at_again(self, tmp_path):
        vision = _Vision()
        reads = [PageRead()] * 24
        reads[0] = PageRead("book", "One", True)
        reads[12] = PageRead("book", "Two", True)
        chapters = acc.find_comic_chapters(
            _pages(tmp_path, 24, {}), models=[vision], reads=reads,
            searchers=[_Searcher("", can_search=False)], prepare=_as_is)
        assert chapters == [ComicChapter(0, "One"), ComicChapter(12, "Two")]
        assert vision.requests == 0

    def test_no_vision_model_is_no_chapters(self, tmp_path):
        assert acc.find_comic_chapters(
            _pages(tmp_path, 24, self.named), models=[],
            prepare=_as_is) == []

    def test_without_a_switch_given_no_model_is_asked(self, tmp_path,
                                                      monkeypatch):
        monkeypatch.setenv(acc.SWITCH_VARIABLE, "off")
        assert acc.find_comic_chapters(
            _pages(tmp_path, 24, self.named), prepare=_as_is) == []


class TestAccount:
    def test_tells_the_folders_siblings_metadata_and_output(self, tmp_path):
        shelf = tmp_path / "Harbour Press" / "Ember Coast"
        shelf.mkdir(parents=True)
        for name in ("Ember Coast Omnibus 1.cbz", "Ember Coast Omnibus 2.cbr",
                     "Ember Coast Omnibus 10.cb7", "notes.txt"):
            (shelf / name).write_bytes(b"x")
        sections = acc.account(
            str(shelf / "Ember Coast Omnibus 1.cbz"), "Omnibus 1.cbz",
            {"Series": "Ember Coast", "Writer": "Ione Varga"})
        text = "\n\n".join(sections)
        assert "Its name: Ember Coast Omnibus 1.cbz" in text
        assert "Harbour Press / Ember Coast" in text
        # Comics only, in natural order, the book itself left out.
        assert ("- Ember Coast Omnibus 2.cbr (1 B)\n"
                "- Ember Coast Omnibus 10.cb7 (1 B)" in text)
        assert "Its size: 1 B" in text
        assert "notes.txt" not in text and "- Ember Coast Omnibus 1.cbz" \
            not in text
        assert "- Series: Ember Coast\n- Writer: Ione Varga" in text
        assert "It is written out as: Omnibus 1.cbz" in text

    def test_says_none_where_there_is_nothing(self, tmp_path):
        text = "\n\n".join(acc.account(str(tmp_path / "Lone.cbz"), "", {}))
        assert "The other comics beside it:\n(none)" in text
        assert "From its ComicInfo.xml:\n(none)" in text

    def test_many_siblings_are_counted(self, tmp_path):
        for number in range(acc.MAX_SIBLINGS + 5):
            (tmp_path / ("Issue %d.cbz" % number)).write_bytes(b"x")
        text = "\n\n".join(acc.account(str(tmp_path / "Issue 0.cbz"), "", {}))
        assert "- ... and 4 more" in text

    def test_a_pdf_is_told_its_document_info(self, tmp_path):
        book = tmp_path / "Ember Coast.pdf"
        book.write_bytes(b"%PDF")
        text = "\n\n".join(acc.account(
            str(book), "", {}, pdf_info=lambda path: {"Title": "Ember Coast",
                                                      "Author": "Ione Varga"}))
        assert ("From its PDF document info:\n- Title: Ember Coast\n"
                "- Author: Ione Varga" in text)

    def test_an_archive_is_not_asked_for_document_info(self, tmp_path):
        def unwanted(path):
            raise AssertionError("asked for %s" % path)
        text = "\n\n".join(acc.account(str(tmp_path / "Lone.cbz"), "", {},
                                        pdf_info=unwanted))
        assert "PDF document info" not in text

    def test_a_missing_file_has_no_size(self, tmp_path):
        text = "\n\n".join(acc.account(str(tmp_path / "Gone.cbz"), "", {}))
        assert "Its size: ?" in text

    def test_the_research_is_told_the_account(self, tmp_path):
        paths = _pages(tmp_path, 24, TestFind.named)
        searcher = _Searcher("{}")
        acc.find_comic_chapters(
            paths, models=[_Vision()], searchers=[searcher], prepare=_as_is,
            account=["## The metadata inside it\n\n- Series: Ember Coast"])
        assert "- Series: Ember Coast" in searcher.asked[0][1]


@pytest.mark.parametrize("pages, wanted", [(100, False), (101, True)])
def test_the_cutoff_is_more_than_the_setting(monkeypatch, pages, wanted):
    monkeypatch.delenv(acc.MIN_PAGES_VARIABLE, raising=False)
    assert acc.wanted(pages) is wanted
