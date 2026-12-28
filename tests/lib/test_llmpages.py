"""Tests for medialib.lib.llmpages: the loop that shows pages to a model."""

import contextlib
import subprocess

import pytest

from medialib.lib import llmclient, llmpages


class _Model:
    """A model that answers each page as ``answers`` says, by file content."""

    def __init__(self, name, answers=None, *, sees=True, error=""):
        self.name = self.model = name
        self.answers = answers
        self.sees = sees
        self.error = error
        self.shown = []

    @contextlib.contextmanager
    def serving(self, _log):
        if self.error:
            raise llmclient.LlmError(self.error)
        yield self

    def sees_images(self):
        return self.sees

    def lanes(self):
        return 1

    def ask_pictures(self, system, group, alone, pictures, tally, *, objects):
        assert objects
        pages = []
        for picture in pictures:
            with open(picture) as handle:
                pages.append(handle.read())
        self.shown.append((system, group, alone, pages))
        if tally is not None:
            tally.add(0.1, 1, 1)
        return [self.answers(page) if self.answers else "yes" for page in pages]


@pytest.fixture
def pages(tmp_path):
    paths = []
    for number in range(1, 6):
        path = tmp_path / ("%d.jpg" % number)
        path.write_text(str(number))
        paths.append(str(path))
    return paths


def _copy(path, dest):
    with open(path) as source, open(dest, "w") as target:
        target.write(source.read())
    return dest


def _ask(pages, models, **changes):
    told = []
    look = llmpages.ask(pages, **{
        "models": models, "system": "S", "group": lambda n: "g%s" % list(n),
        "alone": lambda n: ["a%d" % at for at in n], "batch": lambda _llm: 2,
        "prepare": _copy, "purpose": "pages",
        "failed": lambda model, error, left: told.append(
            (model, str(error), list(left))),
        "unanswered": lambda at, model: told.append((model, at)),
        "unprepared": lambda at: told.append(at), **changes})
    return look, told


def test_the_pages_are_asked_in_batches(pages, tmp_path):
    model = _Model("one")
    look, told = _ask(pages, [model])
    assert look == (["yes"] * 5, {0, 1, 2, 3, 4})
    assert model.shown == [("S", "g[1, 2]", ["a1", "a2"], ["1", "2"]),
                           ("S", "g[3, 4]", ["a3", "a4"], ["3", "4"]),
                           ("S", "g[5]", ["a5"], ["5"])]
    assert told == []
    # What was made for the model is gone, the pages are not.
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "%d.jpg" % number for number in range(1, 6)]


def test_a_page_without_an_answer_is_asked_of_the_next_model(pages):
    first = _Model("one", lambda page: "" if page == "3" else "first")
    second = _Model("two", lambda _page: "second")
    look, told = _ask(pages, [first, second])
    assert look.answers == ["first", "first", "second", "first", "first"]
    assert [shown[3] for shown in second.shown] == [["3"]]
    assert told == [("one", 2)]


def test_a_page_left_is_asked_about_once_more(pages):
    said = {"3": iter(["", "third"]), "5": iter(["", "", "never"])}
    model = _Model("one", lambda page: next(said[page]) if page in said else "yes")
    look, _told = _ask(pages, [_Model("out", error="down"), model], twice=True)
    assert look.answers == ["yes", "yes", "third", "yes", ""]
    assert [shown[3] for shown in model.shown[3:]] == [["3", "5"]]


def test_a_model_that_fails_or_sees_nothing_is_passed_over(pages):
    broken, blind = _Model("one", error="gone"), _Model("two", sees=False)
    look, told = _ask(pages, [broken, blind])
    assert look == ([""] * 5, {0, 1, 2, 3, 4})
    assert told == [("one", "gone", [0, 1, 2, 3, 4])]
    look, told = _ask(pages, [blind])
    assert look == ([""] * 5, set())
    assert told == []


def test_a_page_that_cannot_be_made_ready_is_said_once(pages):
    def prepare(path, dest):
        return "" if path.endswith("2.jpg") else _copy(path, dest)

    broken = _Model("one", error="gone")
    look, told = _ask(pages, [broken, _Model("two"), _Model("three")],
                      prepare=prepare)
    assert look == (["yes", "", "yes", "yes", "yes"], {0, 2, 3, 4})
    assert told == [("one", "gone", [0, 1, 2, 3, 4]), 1]


@pytest.mark.parametrize("content, readable", [
    (b"\x89PNG\r\n", True), (b"\xff\xd8\xff\xe0", True), (b"GIF89a", True),
    (b"RIFF\0\0\0\0WEBP", True), (b"\0\0\0\x1cftypavif", False), (b"", False)])
def test_a_picture_that_cannot_be_converted(tmp_path, monkeypatch, content,
                                            readable):
    def broken(*_args, **_kwargs):
        raise subprocess.TimeoutExpired("magick", 120)

    monkeypatch.setattr(llmpages.subprocess, "run", broken)
    page = tmp_path / "page"
    page.write_bytes(content)
    dest = str(tmp_path / "page.jpg")
    assert llmpages.is_direct_picture(str(page)) is readable
    assert llmpages.prepared(str(page), dest,
                             original=llmpages.ALWAYS) == str(page)
    assert llmpages.prepared(str(page), dest, original=llmpages.NEVER) == ""
    assert llmpages.prepared(str(page), dest, original=llmpages.IF_READABLE) \
        == (str(page) if readable else "")


@pytest.mark.parametrize("numbers, said", [
    ([5], "page 5"), (range(1, 9), "pages 1-8"), ([3, 6, 8], "pages 3, 6, 8")])
def test_the_span_of_some_pages(numbers, said):
    assert llmpages.span(numbers) == said
