"""Tests for how many items one model request asks about -
medialib.lib.llmbatch, and the batching tasks of medialib.lib.llmroster.

What is pinned: a task's setting is the size where the window has room; a
smaller window, or a higher reasoning effort, lowers it; Claude counts at its
default effort; a setting that is not a whole number of at least 1 falls
back to the shipped default; a setting larger than a model's window still
fits it; a task that does not batch asks one item a request; every batching
task's setting is registered and shipped.
"""

import pytest

from medialib.lib import llmbatch, llmclient, llmroster, settings

pytestmark = pytest.mark.pure

_SETTING = "coverSearchBatch"
_TEN = llmbatch.Batching(_SETTING, item_tokens=100, answer_tokens=100,
                         base_tokens=1000)


@pytest.fixture(autouse=True)
def _ten(monkeypatch):
    monkeypatch.setenv(_SETTING, "10")


def _local(context: int, effort: str = "") -> llmclient.Llm:
    llm = llmclient.build({"url": "http://localhost:8081/v1", "model": "m",
                           "context": str(context)}, "local")
    llm.effort = effort
    return llm


class TestSize:
    def test_a_wide_window_takes_the_setting(self):
        assert llmbatch.size(_TEN, _local(100000)) == 10

    def test_a_narrow_window_takes_fewer(self):
        # 2,000 left after the base, 200 an item.
        assert llmbatch.size(_TEN, _local(3000)) == 10
        assert llmbatch.size(_TEN, _local(2000)) == 5

    def test_a_window_smaller_than_the_base_still_asks_one(self):
        assert llmbatch.size(_TEN, _local(500)) == 1

    @pytest.mark.parametrize("effort, expected", [
        ("", 5), ("low", 4), ("medium", 3), ("high", 2), ("max", 2)])
    def test_harder_thinking_takes_fewer(self, effort, expected):
        assert llmbatch.size(_TEN, _local(2000, effort)) == expected

    def test_claude_counts_at_its_default_effort(self):
        claude = llmclient.build({"api": "anthropic", "model": "claude-opus-5-5",
                                  "context": "2000"}, "claude")
        assert llmbatch.size(_TEN, claude) == llmbatch.size(
            _TEN, _local(2000, "medium"))

    def test_the_answers_must_fit_the_output_limit(self):
        many = llmbatch.Batching(_SETTING, item_tokens=1, answer_tokens=1000,
                                 base_tokens=0)
        assert llmbatch.fit(many, 10**7) == llmbatch.OUTPUT_TOKENS // 1000

    def test_no_model_takes_the_setting(self):
        assert llmbatch.size(_TEN) == 10

    @pytest.mark.parametrize("text", ["0", "-3", "2.5", "many", ""])
    def test_a_setting_that_is_no_size_takes_the_shipped_one(self, monkeypatch,
                                                             text):
        monkeypatch.setenv(_SETTING, text)
        assert llmbatch.most(_TEN) == int(settings.shipped()[_SETTING])

    def test_one_asks_one_item_a_request(self, monkeypatch):
        monkeypatch.setenv(_SETTING, "1")
        assert llmbatch.size(_TEN, _local(100000)) == 1

    def test_split_keeps_the_order(self):
        assert llmbatch.split([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]
        assert llmbatch.split([1, 2], 0) == [[1], [2]]


class TestSpread:
    @pytest.mark.parametrize("total, count, lanes, sizes", [
        (10, 8, 4, [3, 3, 2, 2]),        # the lanes allow: fewer each
        (40, 8, 2, [8, 8, 8, 8, 8]),     # they do not: more requests
        (9, 4, 1, [3, 3, 3]),            # one lane: as few as fit, evened out
        (3, 8, 8, [1, 1, 1]),            # never an empty request
        (0, 8, 4, []),
    ])
    def test_sizes(self, total, count, lanes, sizes):
        shared = llmbatch.spread(list(range(total)), count, lanes)
        assert [len(batch) for batch in shared] == sizes
        assert [item for batch in shared for item in batch] == list(range(total))


class TestTheWindowSizesTheRequestsSentAtOnce:
    """From the setting to the requests: 40 items, 4 at once, a setting of
    10 an item at 200 tokens each and a 1,000-token prompt."""

    _LOCAL = {"llmUrl": "http://localhost:11434/v1/", "llmModel": "m"}

    def _requests(self, environment):
        llm = llmclient.from_environment(environment)
        count = llmbatch.size(_TEN, llm)
        return [len(batch) for batch in llmbatch.spread(list(range(40)), count, 4)]

    def test_the_shipped_window_holds_the_setting(self):
        assert self._requests(self._LOCAL) == [10, 10, 10, 10]

    def test_a_smaller_window_set_sends_more_smaller_requests(self):
        # 1,000 left after the prompt: 5 items a request.
        assert self._requests(dict(self._LOCAL, llmContext="2000")) == [5] * 8


class TestTasks:
    def test_a_setting_larger_than_the_window_still_fits(self, monkeypatch):
        monkeypatch.setenv(llmroster.COVER_SEARCH_BATCH_VARIABLE, "40")
        assert 1 <= llmroster.batch_size(llmroster.COVER_SEARCH,
                                         _local(16000, "medium")) < 20

    def test_a_task_that_does_not_batch_asks_one(self):
        assert llmroster.batch_size(llmroster.BOOK_LANGUAGE, _local(100000)) == 1

    def test_every_batching_task_s_setting_is_registered_and_shipped(self):
        names = {setting.name for setting in settings.SETTINGS}
        for task in llmroster.TASKS.values():
            if task.batching is not None:
                assert task.batching.setting in names
                assert int(settings.shipped()[task.batching.setting]) >= 1

    def test_ocr_keeps_its_measured_groups(self, monkeypatch):
        monkeypatch.delenv(llmroster.SUBTITLE_OCR_BATCH_VARIABLE, raising=False)
        for context, expected in ((4096, 16), (2048, 8), (512, 2)):
            assert llmroster.batch_size(llmroster.SUBTITLE_OCR,
                                        _local(context)) == expected
