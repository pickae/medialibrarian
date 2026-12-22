"""Asking a ladder of models (medialib/lib/llmladder.py)."""

from __future__ import annotations

import contextlib

import pytest

from medialib.lib import llmclient, llmladder, modelmeter


class _Llm:
    """A model that says ``answer``, or fails with it."""

    def __init__(self, name, answer, *, searcher=None, sees=True, serves=""):
        self.name = name
        self.model = serves
        self.answer = answer
        self.searcher = searcher
        self.sees = sees
        self.asked = 0

    def searching(self, purpose=""):
        return self.searcher

    def sees_images(self):
        return self.sees

    @contextlib.contextmanager
    def serving(self, log):
        yield self

    def ask(self, system, request, tally=None, images=()):
        self.asked += 1
        if isinstance(self.answer, Exception):
            raise self.answer
        tally.add(0.1, 5, 50)
        return self.answer


def _ask(*models, **kwargs):
    failures = []
    given = llmladder.ask(
        models, "system", "request", modelmeter.Usage(), "purpose",
        lambda name, error: failures.append((name, str(error))), **kwargs)
    return given, failures


class TestTheFirstAnswer:
    def test_the_next_is_asked_where_one_fails(self):
        last = _Llm("third", "no")
        given, failures = _ask(
            _Llm("first", llmclient.LlmError("down")),
            _Llm("second", "yes", serves="the-model"), last)
        assert given == ("yes", "second", "the-model", False)
        assert failures == [("first", "down")]
        assert last.asked == 0

    def test_a_model_without_eyes_is_passed_over(self):
        blind = _Llm("blind", "yes", sees=False)
        given, failures = _ask(blind, _Llm("seeing", "a cat"),
                               images=["a.jpg"])
        assert given.model == "seeing" and blind.asked == 0
        assert failures == []

    def test_only_those_that_search(self):
        plain = _Llm("plain", "yes")
        given, _failures = _ask(
            plain, _Llm("web", "no", searcher=_Llm("web", "found")),
            search=llmladder.ONLY)
        assert given.text == "found" and plain.asked == 0

    def test_the_search_where_there_is_one(self):
        assert _ask(_Llm("web", "no", searcher=_Llm("web", "found")),
                    search=llmladder.FIRST)[0].text == "found"
        assert _ask(_Llm("plain", "yes"),
                    search=llmladder.FIRST)[0].text == "yes"


class TestNoAnswer:
    @pytest.mark.parametrize("errors, not_now", [
        ([llmclient.NoServerError("none")], True),
        ([llmclient.NoServerError("none"), llmclient.LlmError("too long")],
         False),
        ([], False),
    ])
    def test_whether_a_smaller_question_may_fare_better(self, errors, not_now):
        given, failures = _ask(*[_Llm("m", error) for error in errors])
        assert not given and given.not_now is not_now
        assert len(failures) == len(errors)


class TestTheAccount:
    def test_said_recorded_and_added(self, tmp_path):
        said, run = [], modelmeter.Usage()
        meter = tmp_path / "meter"
        with pytest.raises(KeyError), llmladder.metered(
                "purpose", said.append, str(meter), run, indent="  ") as used:
            used.tally.add(1.0, 10)
            raise KeyError
        assert len(said) == 1 and said[0].startswith("  purpose")
        assert run.requests == 1
        assert modelmeter.gathered(str(meter))[1].requests == 1

    def test_nothing_asked_is_nothing_said(self, tmp_path):
        said = []
        with llmladder.metered("purpose", said.append,
                               str(tmp_path / "meter")):
            pass
        assert said == [] and not (tmp_path / "meter").exists()
