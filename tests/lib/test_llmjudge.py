"""Tests for medialib.lib.llmjudge."""

import contextlib

from medialib.lib import llmjudge, llmroster


class _FakeLlm:
    def __init__(self, reply: str):
        self._reply = reply
        self.name = "fake-llm"
        self.model = "fake-llm"
        self.calls = 0

    def lanes(self):
        return 1

    @contextlib.contextmanager
    def serving(self, *_args, **_kwargs):
        yield self

    def ask(self, system: str, prompt: str, *_args, **_kwargs) -> str:
        self.calls += 1
        return self._reply


def test_confidence_and_choice_helpers():
    assert llmjudge.is_confident("high", "high")
    assert not llmjudge.is_confident("medium", "high")
    assert llmjudge.is_confident("medium", "medium")
    assert llmjudge.normalize_choice("  Trailers ", ("Trailers", "Shorts")) == "Trailers"
    assert llmjudge.normalize_choice("none", ("Trailers", "Shorts")) == ""
    assert llmjudge.normalize_choice("bogus", ("Trailers", "Shorts")) == ""


def test_ask_items_parses_valid_and_skips_invalid():
    fake = _FakeLlm(
        '[{"id": 1, "choice": "accept", "confidence": "high", "reason": "ok"},'
        ' {"id": 2, "choice": "invalid", "confidence": "high"},'
        ' {"id": 99, "choice": "accept", "confidence": "high"}]'
    )
    verdicts = llmjudge.ask_items(
        llmroster.BONUS_CATEGORY,
        "system",
        ["a", "b"],
        render_item=lambda idx, item: "%d. %s" % (idx, item),
        choices=("accept", "keep_original"),
        models=[fake],
    )
    assert fake.calls == 1
    assert set(verdicts.keys()) == {1}
    assert verdicts[1].choice == "accept"
    assert verdicts[1].confidence == "high"


def test_ask_items_chunks_by_batch_size_and_context_window():
    replies = [
        '[{"id": 1, "choice": "accept", "confidence": "high"},'
        ' {"id": 2, "choice": "keep_original", "confidence": "high"}]',
        '[{"id": 3, "choice": "accept", "confidence": "medium"}]',
    ]

    class _ChunkedLlm(_FakeLlm):
        def __init__(self):
            super().__init__("")
            self.context_tokens = 1900  # fits 2 items under default batching
            self.prompts = []

        def ask(self, system: str, prompt: str, *_args, **_kwargs) -> str:
            self.prompts.append(prompt)
            out = replies[self.calls]
            self.calls += 1
            return out

    fake = _ChunkedLlm()
    verdicts = llmjudge.ask_items(
        llmroster.CLEAN_NAMES,
        "system",
        ["a", "b", "c"],
        render_item=lambda idx, item: "%d. %s" % (idx, item),
        choices=("accept", "keep_original"),
        preamble="HEADER",
        models=[fake],
    )
    assert fake.calls == 2
    assert all(p.startswith("HEADER\n") for p in fake.prompts)
    assert verdicts[1].choice == "accept"
    assert verdicts[2].choice == "keep_original"
    assert verdicts[3].choice == "accept"
    assert verdicts[3].confidence == "medium"
