"""Focused tests for new deterministic pre-filters and optional -A judges."""

import contextlib

from medialib.lib import (
    aicensus,
    aicleannames,
    aicuetitles,
    aipaperdedup,
)


class _StubLlm:
    def __init__(self, reply: str):
        self._reply = reply
        self.name = "stub-llm"
        self.model = "stub-llm"
        self.calls = 0

    def lanes(self):
        return 1

    @contextlib.contextmanager
    def serving(self, *_args, **_kwargs):
        yield self

    def ask(self, system: str, prompt: str, *_args, **_kwargs) -> str:
        self.calls += 1
        return self._reply


def test_aicleannames_ambiguity_and_review():
    assert aicleannames.is_ambiguous("The Long Movie Title (2020).mkv", "The.mkv")
    assert not aicleannames.is_ambiguous("Movie.2020.1080p.mkv", "Movie 2020.mkv")

    stub = _StubLlm(
        '[{"id": 1, "choice": "keep_original", "confidence": "high", '
        '"reason": "title lost"}]'
    )
    decisions = aicleannames.review(
        [
            aicleannames.RenameProposal("Very Important Title.mkv", "V.mkv"),
            aicleannames.RenameProposal("Normal Name.mkv", "Normal Name.mkv"),
        ],
        models=[stub],
    )
    assert stub.calls == 1
    assert decisions == {"Very Important Title.mkv": "Very Important Title.mkv"}


def test_aicuetitles_skips_clean_and_tidies_messy():
    clean = ["Opening Credits", "Main Theme"]
    stub = _StubLlm("[]")
    assert aicuetitles.tidy_titles(clean, models=[stub]) == clean
    assert stub.calls == 0

    stub2 = _StubLlm(
        '[{"id": 1, "choice": "Opening Credits", "confidence": "high"},'
        ' {"id": 2, "choice": "Main Theme", "confidence": "high"}]'
    )
    out = aicuetitles.tidy_titles(["OPENING_CREDITS", "MAIN_THEME"], models=[stub2])
    assert stub2.calls == 1
    assert out == ["Opening Credits", "Main Theme"]


def test_aipaperdedup_and_aicensus():
    stub_dedup = _StubLlm(
        '[{"id": 1, "choice": "duplicate", "confidence": "high", "reason": "preprint"}]'
    )
    pair = aipaperdedup.PaperPair(
        key="p1", left_title="Attention Is All You Need",
        right_title="Attention Is All You Need (arXiv)",
    )
    assert aipaperdedup.judge_pairs([pair], models=[stub_dedup]) == {"p1": "duplicate"}

    stub_census = _StubLlm(
        '[{"id": 1, "choice": "ebook", "confidence": "high", "reason": "kindle"}]'
    )
    assert aicensus.classify_extensions(
        {"kfx": ["Book.kfx"]}, models=[stub_census]
    ) == {"kfx": "ebook"}
