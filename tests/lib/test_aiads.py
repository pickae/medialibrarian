"""Tests for judging which pages or images are advertisements -
medialib.lib.aiads.

What is pinned: an answer that cannot be read is asked again for that page
alone, then of the next model; what goes and what stays; the guards against a
model that misjudged the whole work.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json

import pytest

from medialib.lib import aiads, llmclient, llmroster, runcontext

pytestmark = pytest.mark.pure

PAGES = aiads.Kind(
    task=llmroster.DOCUMENT_ADS, switch="documentAdsLlm", purpose="ads",
    what="leaflet", unit="page", role="You look at leaflets.",
    keep=("the text",))
IMAGES = dataclasses.replace(PAGES, unit="image")

AD = {"verdict": "ad", "confidence": "high", "why": "a shop"}
BOOK = {"verdict": "book", "confidence": "high", "why": "text"}
BAD = {"verdict": "ad", "confidence": "sure"}


class _Model:
    """Answers a group with ``together`` and a page shown alone with what
    ``alone`` holds for its number; keeps the pages of each request."""

    harness = context_tokens = None
    ask_pictures = llmclient.Llm.ask_pictures

    def __init__(self, name, together, alone=None):
        self.name = self.model = name
        self.together, self.one = together, alone or {}
        self.asked = []

    @contextlib.contextmanager
    def serving(self, _log):
        yield self

    def lanes(self):
        return 1

    def sees_images(self):
        return True

    def ask(self, _system, _prompt, _tally=None, images=(), **_options):
        pages = [int(path.rpartition("/")[2].split(".")[0]) for path in images]
        self.asked.append(pages)
        answer = (self.together(pages) if len(pages) > 1
                  else self.one.get(pages[0], BAD))
        if isinstance(answer, Exception):
            raise answer
        return json.dumps(answer)


@pytest.fixture
def pages(tmp_path, monkeypatch):
    monkeypatch.setattr(llmroster, "batch_size", lambda *_a: 8)
    paths = []
    for number in range(1, 9):
        path = tmp_path / ("%d.jpg" % number)
        path.write_bytes(b"\xff\xd8\xff\xe0")
        paths.append(path.as_posix())
    return paths


def _judge(paths, *models, kind=PAGES, **more):
    return aiads.judge(paths, kind, models=models,
                       prepare=lambda path, _dest: path, **more)


def _said(judged):
    return [verdict and verdict.verdict for verdict in judged.verdicts]


def _third_unreadable(shown):
    return [BAD if page == 3 else BOOK for page in shown]


def test_one_unreadable_verdict_is_asked_again_alone(pages):
    model = _Model("one", _third_unreadable, {3: AD})
    assert _said(_judge(pages, model)) == ["book"] * 2 + ["ad"] + ["book"] * 5
    assert model.asked == [[1, 2, 3, 4, 5, 6, 7, 8], [3]]


def test_a_verdict_still_unreadable_goes_to_the_next_model(pages):
    first = _Model("one", _third_unreadable)
    second = _Model("two", None, {3: AD})
    assert _said(_judge(pages, first, second))[2] == "ad"
    assert first.asked[1:] == [[3]] and second.asked == [[3]]


def test_one_no_model_can_judge_has_no_verdict_and_stays(pages):
    judged = _judge(pages, _Model("one", _third_unreadable))
    assert judged.looked and judged.verdicts[2] is None
    assert aiads.to_drop(judged.verdicts, PAGES, paths=pages) == set()


def test_without_a_model_nothing_is_looked_at(pages, monkeypatch):
    assert _judge(pages) == ([None] * 8, False)
    monkeypatch.setenv(PAGES.switch, "off")
    model = _Model("one", _third_unreadable)
    assert _judge(pages, model) == ([None] * 8, False)
    assert aiads.models_for(PAGES) == [] == model.asked


def test_a_picture_a_server_may_refuse_is_shown_on_its_own(pages):
    with open(pages[1], "wb") as handle:
        handle.write(b"<svg/>")
    model = _Model("one", lambda shown: [BOOK] * len(shown),
                   {2: llmclient.LlmError("not a picture")})
    judged = _judge(pages, model, kind=IMAGES)
    assert model.asked == [[1, 3, 4, 5, 6, 7, 8], [2]]
    assert _said(judged) == ["book", None] + ["book"] * 6


def test_the_context_of_the_pages_is_told():
    told = aiads.group_prompt(PAGES, [2, 3], 9, "Pumps", "In part 1.")
    assert told.startswith("You are looking at pages 2-3 in that order out of "
                           "a total 9 of Pumps, shown as Image 1 to Image 2."
                           "\n\nIn part 1.\n\nAnswer with a JSON array only")
    assert aiads.page_prompt(PAGES, 9, 9).startswith(
        "You are looking at page 9 out of a total 9.\n\nAnswer with JSON only")


def _drop(kind, *said, protected=()):
    return aiads.to_drop(
        [said_one and aiads.Verdict(*said_one) for said_one in said], kind,
        paths=["%d.jpg" % at for at in range(len(said))], protected=protected)


SURE, LIKELY, KEPT = ("ad", "high"), ("ad", "medium"), ("book", "high")


@pytest.mark.parametrize("kind, said, dropped", [
    (PAGES, (SURE, LIKELY, KEPT, None, ("unsure", "high")), {0}),
    (dataclasses.replace(PAGES, allow_medium=True), (SURE, LIKELY, KEPT), {0, 1}),
    # Every page an ad: the model misjudged the work.
    (PAGES, (SURE, SURE), set()),
    # An e-book may hold nothing but advertising images.
    (IMAGES, (SURE, SURE), {0, 1}),
    (dataclasses.replace(PAGES, max_share=0.5), (SURE, SURE, KEPT), set()),
    (dataclasses.replace(PAGES, max_share=0.5), (SURE, SURE, KEPT, KEPT), {0, 1}),
    (PAGES, (), set()),
])
def test_what_goes(kind, said, dropped):
    assert _drop(kind, *said) == dropped


def test_a_protected_page_stays_and_does_not_hide_a_misjudged_work():
    assert _drop(PAGES, SURE, SURE, KEPT, protected=[0]) == {1}
    assert _drop(PAGES, SURE, SURE, protected=[0]) == set()


def test_the_user_s_instructions_may_save_a_page_and_not_lose_one(pages):
    told = []

    class Listening(_Model):
        def ask(self, system, *args, **options):
            told.append(system)
            return super().ask(system, *args, **options)

    model = Listening("one", lambda shown: [BOOK] * len(shown))
    _judge(pages, model)
    runcontext.settle(runcontext.INSTRUCTIONS_VARIABLE, "Keep the maps.")
    _judge(pages, model)
    plain, steered = told
    assert plain == aiads.system_prompt(PAGES)
    assert steered.startswith(plain) and steered.endswith(aiads.INSTRUCTED)
    assert "Keep the maps." in steered
