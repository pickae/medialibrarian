"""Tests for medialib.lib.chapterphases - the two words every -O for chapters
takes."""

from __future__ import annotations

import pytest

from medialib.cli import concat_audio, generate_chapters
from medialib.lib import chapterphases, chapters, clioptions, runcontext

pytestmark = pytest.mark.pure

SPECS = [module.spec("command") for module in (generate_chapters, concat_audio)]


@pytest.fixture(autouse=True)
def allowed(monkeypatch):
    monkeypatch.setenv(runcontext.AI_VARIABLE, "1")


def _typed(spec, *argv, alone=False):
    result = clioptions.parse(spec, [*argv, "in", "out"])
    return chapterphases.typed(spec, result, result.values["onlyPhases"],
                               alone=alone)


@pytest.mark.parametrize("spec", SPECS)
@pytest.mark.parametrize("argv,phases", [
    ((), set()), (("-O", "add-chapters"), {"add-chapters"}),
    (("--only", "improve-chapters,add-chapters"), set(chapterphases.PHASES))])
def test_the_phases_named(spec, argv, phases):
    assert _typed(spec, *argv) == phases


@pytest.mark.parametrize("spec", SPECS)
@pytest.mark.parametrize("phases,ai,said", [
    ("improve-chapters", False, "only under -A"),
    ("titles", True, "must be one of: add-chapters, improve-chapters"),
    ("", True, "needs the phases")])
def test_what_is_refused(spec, phases, ai, said, capsys, monkeypatch):
    if not ai:
        monkeypatch.delenv(runcontext.AI_VARIABLE)
    assert _typed(spec, "-O", phases) is None
    assert said in capsys.readouterr().err


@pytest.mark.parametrize("count,has", [(0, False), (1, False), (2, True)])
def test_one_chapter_for_the_whole_is_none(monkeypatch, count, has):
    monkeypatch.setattr(chapters, "chapter_count", lambda _path: count)
    assert chapterphases.has_chapters("a.opus") is has


@pytest.mark.parametrize("phases,taken", [
    ("improve-chapters", {"improve-chapters"}), ("add-chapters", None),
    ("add-chapters,improve-chapters", None)])
def test_what_runs_without_a_model(phases, taken, monkeypatch):
    monkeypatch.delenv(runcontext.AI_VARIABLE)
    assert _typed(SPECS[0], "-O", phases, alone=True) == taken
