"""Tests for the user's own instructions (-P) in the steps that look up names
and tags: the finished prompt goes out with the text after it where there is
one, and as it is where there is none."""

import contextlib
import json

import pytest

from medialib.lib import (
    aibooktags,
    aicommentarynames,
    aidiscextras,
    aispeakernames,
    commentarynames,
    instructions,
    llmbatch,
    llmroster,
    runcontext,
)

pytestmark = pytest.mark.pure

ODD = '100% of {them} %s "first names only" — 東京'

SRT = ("1\n00:00:05,000 --> 00:00:09,000\nHi, I'm director Wenna Castellane.\n"
       "\n2\n00:00:10,000 --> 00:00:14,000\nAnd I'm Oriel Pask.\n")
VOICES = "[SPEAKER_00]: I'm Wenna.\n[SPEAKER_01]: And I'm Oriel.\n"


class _Model:
    """Answers nothing of use and keeps the system prompts it was sent."""

    model = name = "stand-in"
    context_tokens = 200_000

    def __init__(self) -> None:
        self.systems: list[str] = []

    def searching(self, _purpose=""):
        return self

    def lanes(self) -> int:
        return 1

    @contextlib.contextmanager
    def serving(self, *_args, **_more):
        yield self

    def ask(self, system, _prompt, *_args, **_more):
        self.systems.append(system)
        return "{}"


def _tags(model, tmp_path):
    joined = tmp_path / "book.opus"
    joined.write_bytes(b"")
    aibooktags.tag_book(str(joined), str(tmp_path), "A Book", [], 60,
                        searchers=[model], probe=lambda _path: {})


def _speakers(model, tmp_path):
    path = tmp_path / "talk.txt"
    path.write_text(VOICES, encoding="utf-8")
    aispeakernames.voices(str(path), "talk", models=[model])


def _one_intro(model, _tmp_path):
    aicommentarynames.name_from_intro(SRT, title="Nightfall Harbour",
                                      models=[model])


def _extras(model, _tmp_path):
    aidiscextras.name_titles(
        "Nightfall Harbour", "1987", "bluray", [],
        [aidiscextras.Asked("f:1", "extra", 90)], searchers=[model])


ASKS = [
    (llmroster.BOOK_TAGS, aibooktags.SYSTEM, _tags),
    (llmroster.SPEAKER_NAMES, aispeakernames.SYSTEM, _speakers),
    (llmroster.COMMENTARY_NAMES, aicommentarynames.INTRO_SYSTEM, _one_intro),
    (llmroster.DISC_EXTRAS, aidiscextras.SYSTEM, _extras),
]


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    for module in (aibooktags, aicommentarynames, aidiscextras,
                   aispeakernames):
        monkeypatch.setenv(module.SWITCH_VARIABLE, "on")


@pytest.mark.parametrize("task,system,ask", ASKS,
                         ids=[task.name for task, *_rest in ASKS])
def test_the_text_follows_the_prompt_and_nothing_does_without_it(
        task, system, ask, tmp_path):
    plain = _Model()
    ask(plain, tmp_path)
    assert plain.systems == [system]
    runcontext.settle(runcontext.INSTRUCTIONS_VARIABLE, ODD)
    steered = _Model()
    ask(steered, tmp_path)
    assert steered.systems == [system + "\n\n" + instructions.section(task)]
    assert ODD in steered.systems[0]


def test_several_commentaries_at_once_get_it_too(monkeypatch):
    monkeypatch.setenv("commentaryNamesBatch", "4")
    runcontext.settle(runcontext.INSTRUCTIONS_VARIABLE, ODD)
    model = _Model()
    aicommentarynames.names_from_intros(
        [aicommentarynames.Intro(SRT, "Commentary 1", "Nightfall Harbour")] * 2,
        title="Nightfall Harbour", models=[model])
    assert model.systems[0].startswith(aicommentarynames.INTROS_SYSTEM)
    assert all(ODD in system for system in model.systems)


def test_choosing_among_a_disc_s_listings_never_gets_it():
    runcontext.settle(runcontext.INSTRUCTIONS_VARIABLE, ODD)
    model = _Model()
    aicommentarynames.match_tracks(
        [commentarynames.FileCommentary("2", "Commentary 1"),
         commentarynames.FileCommentary("3", "Commentary 2")],
        [(("Commentary by the director", "Commentary by the cast"),
          ["Region A"])],
        [SRT, SRT], "Nightfall Harbour", models=[model])
    assert model.systems == [aicommentarynames.TRACKS_SYSTEM]


def test_a_name_is_still_only_a_name():
    """The guards on an answer hold whatever the text asks for."""
    runcontext.settle(runcontext.INSTRUCTIONS_VARIABLE, "add their role")
    answer = json.dumps({"speakers": [
        {"label": "SPEAKER_00", "name": "Wenna", "confidence": "medium"},
        {"label": "SPEAKER_01", "name": "x" * 500, "confidence": "high"}]})
    assert aispeakernames.parse_answer(
        answer, ["SPEAKER_00", "SPEAKER_01"]) == {}


class TestTheRoomTheyTake:
    BATCHING = llmbatch.Batching("aSetting", item_tokens=100, answer_tokens=0,
                                 base_tokens=1000)

    def test_a_long_text_leaves_room_for_fewer_items(self):
        assert llmbatch.fit(self.BATCHING, 2000) == 10
        assert llmbatch.fit(self.BATCHING, 2000, extra_tokens=500) == 5
        assert llmbatch.fit(self.BATCHING, 2000, extra_tokens=5000) == 1

    def test_only_where_the_task_is_given_it(self):
        assert instructions.tokens(llmroster.COMMENTARY_NAMES) == 0
        runcontext.settle(runcontext.INSTRUCTIONS_VARIABLE, "x" * 1000)
        assert instructions.tokens(llmroster.COMMENTARY_NAMES) > 500
        assert instructions.tokens(llmroster.BONUS_CATEGORY) == 0


def test_another_text_is_another_question():
    task = llmroster.DISC_EXTRAS
    assert instructions.mark(task) == ""
    marks = set()
    for text in ("in German", "in French", "in German"):
        runcontext.settle(runcontext.INSTRUCTIONS_VARIABLE, text)
        marks.add(instructions.mark(task))
    assert len(marks) == 2 and "" not in marks
    assert instructions.mark(llmroster.BONUS_CATEGORY) == ""
