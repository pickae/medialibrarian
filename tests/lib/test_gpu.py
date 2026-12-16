"""Tests for medialib.lib.gpu - whose turn it is on the GPU.

What is pinned: the model and a job never run together, in one process or in
several, unless the settings say both fit; jobs of any kind share the card
where they fit and wait where they do not; jobs go first, but not for ever;
a process that died holds nothing; a run told to stop stops waiting; and a
claim is never taken inside the other kind's.
"""

import os
import subprocess
import sys
import threading
import time

import pytest

from medialib.lib import gpu

pytestmark = pytest.mark.stubbed

CARD = 32000


@pytest.fixture(autouse=True)
def card(monkeypatch):
    monkeypatch.setattr(gpu, "_card", [CARD])
    monkeypatch.setattr(gpu, "POLL_SECONDS", 0.01)
    monkeypatch.delenv(gpu.MODEL_GB_VARIABLE, raising=False)


class _Held:
    """A claim held on a thread of its own until :meth:`end`."""

    def __init__(self, kind, need=None):
        self.started = threading.Event()
        self._end = threading.Event()
        self._thread = threading.Thread(target=self._hold, args=(kind, need),
                                        daemon=True)
        self._thread.start()

    def _hold(self, kind, need):
        with gpu.claim(kind, need):
            self.started.set()
            self._end.wait(30)

    def runs(self, seconds=0.2):
        return self.started.wait(seconds)

    def end(self):
        self._end.set()
        self._thread.join(10)


@pytest.fixture
def hold():
    held = []

    def make(*args):
        held.append(_Held(*args))
        return held[-1]
    yield make
    for one in held:
        one.end()


class TestTheTwoKinds:
    def test_one_kind_runs_side_by_side(self, hold):
        assert hold(gpu.MODEL).runs(5)
        assert hold(gpu.MODEL).runs(5)

    @pytest.mark.parametrize("first, then", [(gpu.MODEL, gpu.WHISPER),
                                             (gpu.WHISPER, gpu.MODEL)])
    def test_the_other_waits_for_it(self, hold, first, then):
        # What the model needs is not said, so it takes the whole card.
        need = {gpu.MODEL: None, gpu.WHISPER: 1000}
        holder = hold(first, need[first])
        assert holder.runs(5)
        waiting = hold(then, need[then])
        assert not waiting.runs()
        holder.end()
        assert waiting.runs(5)

    def test_whisper_waiting_goes_before_a_later_request(self, hold):
        asking = hold(gpu.MODEL)
        assert asking.runs(5)
        whisper = hold(gpu.WHISPER, 9000)
        assert not whisper.runs()
        later = hold(gpu.MODEL)
        assert not later.runs()
        asking.end()
        assert whisper.runs(5)
        assert not later.runs()
        whisper.end()
        assert later.runs(5)

    def test_a_request_that_waited_long_goes_before_more_whisper(
            self, hold, monkeypatch):
        monkeypatch.setattr(gpu, "PATIENCE_SECONDS", 0.1)
        running = hold(gpu.WHISPER, 9000)
        assert running.runs(5)
        request = hold(gpu.MODEL)
        assert not request.runs()
        more = hold(gpu.WHISPER, 9000)
        assert not more.runs()
        running.end()
        assert request.runs(5)
        request.end()
        assert more.runs(5)

    def test_a_plan_is_settled_alone(self, hold):
        running = hold(gpu.WHISPER, 9000)
        assert running.runs(5)
        settling = hold(gpu.WHISPER)
        assert not settling.runs()
        running.end()
        assert settling.runs(5)
        assert not hold(gpu.WHISPER, 9000).runs()


class TestJobsOfAnyKind:
    def test_any_kind_but_the_models_is_a_job(self):
        assert gpu.is_job(gpu.WHISPER) and gpu.is_job(gpu.AV1GPU)
        assert not gpu.is_job(gpu.MODEL)

    @pytest.mark.parametrize("first, then", [(gpu.MODEL, gpu.AV1GPU),
                                             (gpu.AV1GPU, gpu.MODEL)])
    def test_the_model_and_an_encoder_take_turns(self, hold, first, then):
        need = {gpu.MODEL: None, gpu.AV1GPU: 6000}
        holder = hold(first, need[first])
        assert holder.runs(5)
        waiting = hold(then, need[then])
        assert not waiting.runs()
        holder.end()
        assert waiting.runs(5)

    def test_jobs_of_two_kinds_share_it_where_they_fit(self, hold):
        assert hold(gpu.WHISPER, 8000).runs(5)
        assert hold(gpu.AV1GPU, 6000).runs(5)

    def test_a_job_that_does_not_fit_beside_another_waits(self, hold):
        holder = hold(gpu.WHISPER, CARD - gpu.DESKTOP_MIB - 1000)
        assert holder.runs(5)
        waiting = hold(gpu.AV1GPU, 6000)
        assert not waiting.runs()
        holder.end()
        assert waiting.runs(5)

    def test_one_that_takes_the_card_alone_is_waited_for(self, hold):
        holder = hold(gpu.AV1GPU, 6000)
        assert holder.runs(5)
        waiting = hold(gpu.WHISPER)
        assert not waiting.runs()
        holder.end()
        assert waiting.runs(5)

    def test_the_held_job_is_named(self):
        assert gpu.held_job() == ""
        with gpu.claim(gpu.AV1GPU, 6000):
            assert gpu.held_job() == gpu.AV1GPU
        with gpu.claim(gpu.MODEL):
            assert gpu.held_job() == ""

    def test_a_waiting_job_of_any_kind_is_wanted(self, hold):
        assert not gpu.job_wanted()
        holder = hold(gpu.AV1GPU, 6000)
        assert holder.runs(5)
        assert gpu.job_wanted()

    def test_a_waiting_request_names_the_jobs_it_waits_for(self, hold):
        assert hold(gpu.AV1GPU, 6000).runs(5)
        lines = []
        waiting = threading.Thread(target=lambda: _claim_briefly(lines),
                                   daemon=True)
        waiting.start()
        deadline = time.time() + 5
        while not lines and time.time() < deadline:
            time.sleep(0.01)
        assert lines == ["Waiting for the GPU: av1gpu is using it"]


def _claim_briefly(lines):
    with gpu.claim(gpu.MODEL, None, say=lines.append):
        pass


class TestBothOnTheCard:
    def test_they_share_it_where_both_fit(self, hold):
        assert hold(gpu.MODEL, 12 * 1024).runs(5)
        assert hold(gpu.WHISPER, 10000).runs(5)
        # The model is there once, however many ask it; whisper runs add up.
        assert hold(gpu.MODEL, 12 * 1024).runs(5)
        assert not hold(gpu.MODEL, 25 * 1024).runs()

    def test_whispers_share_leaves_the_model_its_room(self, monkeypatch):
        monkeypatch.setattr(gpu, "free_mib", lambda: 31000)
        assert gpu.budget_mib() == 31000
        monkeypatch.setenv(gpu.MODEL_GB_VARIABLE, "12")
        assert gpu.budget_mib() == CARD - gpu.DESKTOP_MIB - 12 * 1024


class TestAClaim:
    def test_the_same_kind_again_goes_on_at_once(self):
        with gpu.claim(gpu.WHISPER), gpu.claim(gpu.WHISPER) as waited:
            assert waited == 0.0
        assert not gpu.held(gpu.WHISPER)

    def test_the_other_kind_inside_it_is_an_error(self):
        with gpu.claim(gpu.WHISPER), pytest.raises(RuntimeError), \
                gpu.claim(gpu.MODEL):
            pass

    def test_work_without_its_turn_is_refused(self):
        with pytest.raises(RuntimeError):
            gpu.require(gpu.WHISPER)

    def test_it_is_let_go_of_when_the_work_fails(self, hold):
        with pytest.raises(ValueError), gpu.claim(gpu.WHISPER):
            raise ValueError
        assert not gpu.wanted(gpu.WHISPER)
        assert hold(gpu.MODEL).runs(5)

    def test_a_run_told_to_stop_stops_waiting(self, hold):
        assert hold(gpu.WHISPER).runs(5)
        with pytest.raises(gpu.TurnAborted), \
                gpu.claim(gpu.MODEL, abort=lambda: True):
            pass
        assert not gpu.wanted(gpu.MODEL)

    def test_how_long_it_waited_is_said(self, hold):
        holder = hold(gpu.WHISPER)
        assert holder.runs(5)
        threading.Timer(0.3, holder.end).start()
        lines = []
        with gpu.claim(gpu.MODEL, say=lines.append) as waited:
            assert waited >= 0.2
        assert lines == ["Waiting for the GPU: whisper is using it"]

    def test_without_a_card_nothing_waits(self, hold, monkeypatch):
        monkeypatch.setattr(gpu, "_card", [None])
        assert hold(gpu.MODEL).runs(5)
        assert hold(gpu.WHISPER).runs(5)


_HOLDER = """
import sys
from medialib.lib import gpu
gpu._card[:] = [32000]
with gpu.claim(sys.argv[1]):
    print("held", flush=True)
    sys.stdin.read()
"""


class TestAnotherProcess:
    @pytest.fixture
    def elsewhere(self):
        other = subprocess.Popen([sys.executable, "-c", _HOLDER, gpu.MODEL],
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        assert other.stdout.readline().strip() == b"held"
        with other:
            yield other
            other.kill()

    def test_it_is_waited_for(self, hold, elsewhere):
        waiting = hold(gpu.WHISPER)
        assert not waiting.runs()
        elsewhere.stdin.close()
        assert waiting.runs(10)

    def test_one_that_was_killed_holds_nothing(self, hold, elsewhere):
        waiting = hold(gpu.WHISPER)
        assert not waiting.runs()
        elsewhere.kill()
        # Not waited for: it is a zombie, as one whose parent is busy is.
        assert waiting.runs(10)

    def test_a_number_given_to_a_later_process_is_not_the_old_one(self):
        assert gpu.is_running(os.getpid(), gpu.process_stamp(os.getpid()))
        assert not gpu.is_running(os.getpid(), "1")

    def test_many_at_once_never_mix(self, tmp_path):
        """Both kinds from several processes: what each saw of the other."""
        script = """
import os, sys, time
from medialib.lib import gpu
gpu._card[:] = [32000]
gpu.POLL_SECONDS = 0.005
kind, folder = sys.argv[1:]
other = gpu.MODEL if kind == gpu.WHISPER else gpu.WHISPER
mine = os.path.join(folder, "%s.%d" % (kind, os.getpid()))
for _ in range(15):
    with gpu.claim(kind, 100 if kind == gpu.WHISPER else None):
        open(mine, "w").close()
        time.sleep(0.002)
        if any(name.startswith(other) for name in os.listdir(folder)):
            sys.exit("both on the card")
        os.remove(mine)
"""
        running = [subprocess.Popen(
            [sys.executable, "-c", script, kind, str(tmp_path)])
            for kind in (gpu.MODEL, gpu.WHISPER) * 3]
        deadline = time.monotonic() + 60
        assert [one.wait(max(1, deadline - time.monotonic()))
                for one in running] == [0] * 6
