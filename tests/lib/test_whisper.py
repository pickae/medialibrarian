"""Tests for medialib.lib.whisper - the device, compute type and models this
host can actually transcribe with.

What is pinned here: the model table's invariant, the probe-and-init
settlement driven through the shared tool stub, which models each settlement
probes and in what order, and the host-tool edge cases - an absent ffmpeg, an
absent pipx.
"""

import os
import pickle
import shutil
from types import SimpleNamespace

import pytest

from medialib.lib import whisper
from tests import blackbox

pytestmark = pytest.mark.stubbed

_TOOLSTUB = blackbox.TOOLSTUB

_GPU_LINE = "GPU 0: NVIDIA GeForce RTX 5090"
_PLUMBING = ("bash", "awk", "cat", "grep", "head")


def _flag(call, name):
    return call[call.index(name) + 1]


def _tools(calls):
    """Which tool each call ran, in order."""
    return [call[0] for call in calls]


def _probed(calls):
    """The models the transcription probes were asked to run, in order."""
    return [_flag(call, "--model") for call in calls if call[0] == "pipx"]


def _nvidia_stdout(vram, gpu=True):
    lines = [vram]
    if gpu:
        lines.append(_GPU_LINE)
    return "\n".join(lines) + "\n"


@pytest.fixture()
def w(tmp_path, monkeypatch):
    """A PATH holding only the named stubs and their plumbing, plus the knobs
    that decide what each tool prints and with which per-call status it exits.
    """
    bin_dir = tmp_path / "bin"
    out_dir = tmp_path / "out"
    state_dir = tmp_path / "state"
    ram_dir = tmp_path / "ram"
    for d in (bin_dir, out_dir, state_dir, ram_dir):
        d.mkdir()
    for tool in _PLUMBING:
        (bin_dir / tool).symlink_to(shutil.which(tool))
    record = tmp_path / "calls"

    def install(name):
        shutil.copyfile(_TOOLSTUB, str(bin_dir / name))
        os.chmod(str(bin_dir / name), 0o755)

    def say(name, text):
        (out_dir / name).write_text(text)

    def rc(name, codes):
        (out_dir / (name + ".rc")).write_text(codes + "\n")

    def calls():
        if not record.exists():
            return []
        return [line.rstrip("\n").split("\t")[1:]
                for line in record.read_text().splitlines() if line]

    def clear():
        if record.exists():
            record.unlink()

    monkeypatch.setenv("PATH", str(bin_dir))
    monkeypatch.setenv("TOOLSTUB_LOG", str(record))
    monkeypatch.setenv("TOOLSTUB_OUT", str(out_dir))
    monkeypatch.setenv("TOOLSTUB_STATE", str(state_dir))
    return SimpleNamespace(install=install, say=say, rc=rc, calls=calls,
                           clear=clear, bin_dir=bin_dir, ram=str(ram_dir),
                           tmp_path=tmp_path)


class TestConstants:
    def test_a_slot_is_never_dearer_than_the_run_it_widens(self):
        """Every row's fixed cost outweighs a slot's by a wide margin, which is
        why the plan fills slots before it starts a second run."""
        for _model, _multi, fixed, per_slot in whisper.WHISPER_GPU_MODELS:
            assert fixed > per_slot * 4


class TestMultilingual:
    @pytest.mark.parametrize("model,expected", [
        ("large-v3", True),
        ("large-v3-turbo", True),
        ("base", True),
        ("medium", True),
        ("medium.en", False),
        ("large-v3.en", False),
        ("distil-large-v3.5", False),
        ("en", True),
        ("x.en.y", True),
        ("distil-", False),
        ("my-distil-x", True),
    ])
    def test_each_name(self, model, expected):
        assert whisper.whisper_is_multilingual(model) is expected


@pytest.mark.usefixtures("whispers_turn")
class TestWorks:
    def test_a_combo_both_tools_accept(self, w):
        w.install("ffmpeg")
        w.install("pipx")
        w.rc("ffmpeg", "0")
        w.rc("pipx", "0")
        status = whisper.whisper_works("cuda", "float16", "large-v3", w.ram, "8")
        assert status == 0
        audio, probe = w.calls()
        # whisper is asked to transcribe the clip ffmpeg made, in the scratch
        assert audio[-1] in probe
        assert os.path.dirname(audio[-1]) == w.ram
        assert _flag(probe, "--output_dir") == w.ram

    def test_the_combo_is_passed_through(self, w):
        w.install("ffmpeg")
        w.install("pipx")
        w.rc("ffmpeg", "0")
        w.rc("pipx", "0")
        status = whisper.whisper_works("cpu", "int8", "base.en", w.ram, "32")
        assert status == 0
        probe = w.calls()[-1]
        assert _flag(probe, "--model") == "base.en"
        assert _flag(probe, "--device") == "cpu"
        assert _flag(probe, "--compute_type") == "int8"
        assert _flag(probe, "--threads") == "32"

    def test_when_the_audio_cannot_be_made_whisper_is_never_asked(self, w):
        w.install("ffmpeg")
        w.install("pipx")
        w.rc("ffmpeg", "7")
        w.rc("pipx", "0")
        status = whisper.whisper_works("cuda", "float16", "large-v3", w.ram, "8")
        assert status == 1
        assert _tools(w.calls()) == ["ffmpeg"]

    def test_and_so_when_the_transcription_fails(self, w):
        w.install("ffmpeg")
        w.install("pipx")
        w.rc("ffmpeg", "0")
        w.rc("pipx", "7")
        status = whisper.whisper_works("cuda", "float16", "large-v3", w.ram, "8")
        assert status == 7
        assert _tools(w.calls()) == ["ffmpeg", "pipx"]

    def test_a_missing_ffmpeg_is_a_failed_probe_not_a_crash(self, w):
        w.install("pipx")
        status = whisper.whisper_works("cuda", "float16", "large-v3", w.ram, "8")
        assert status == 1
        assert w.calls() == []

    def test_a_missing_pipx_answers_the_shells_own_127(self, w):
        w.install("ffmpeg")
        w.rc("ffmpeg", "0")
        status = whisper.whisper_works("cuda", "float16", "large-v3", w.ram, "8")
        assert status == 127
        assert _tools(w.calls()) == ["ffmpeg"]


class TestPlan:
    """settleGpuPlan: how many runs at once and how many batch slots each, for
    a card of a given size. A slot is the cheap parallelism and a run the dear
    one, so the slots are filled first and a second run only taken when both
    can still be filled half way."""

    LARGE_V3 = (4122, 349)

    @pytest.mark.parametrize("free,expected", [
        # The cards this is sized for, by the free VRAM each leaves a desktop.
        ("30800", (2, 16)),   # 32 GB: two runs, both full
        ("22900", (2, 16)),   # 24 GB: still two
        ("14900", (1, 16)),   # 16 GB: one full run beats two narrow ones
        ("10900", (1, 14)),   # 12 GB: one run, as wide as it fits
        ("7000", (1, 5)),     #  8 GB: narrower still
        ("5671", (1, 2)),     # the narrowest batched run there is
        ("5670", (0, 0)),     # and a MiB below it, nothing
    ])
    def test_the_plan_for_a_card(self, free, expected):
        assert whisper.settle_gpu_plan(free, *self.LARGE_V3) == expected

    def test_a_second_run_is_passed_over_when_it_would_starve_both(self):
        """14900 MiB holds two runs of six slots, and one of sixteen. The
        second run is not worth twelve of the slots it costs."""
        fixed, per_slot = self.LARGE_V3
        usable = 14900 * whisper.WHISPER_VRAM_SHARE // 100
        assert (usable // 2 - fixed) // per_slot == 6
        assert whisper.settle_gpu_plan("14900", fixed, per_slot) == (1, 16)

    def test_a_plan_never_claims_more_than_its_share(self):
        for free in range(1200, 40000, 97):
            for _m, _multi, fixed, per_slot in whisper.WHISPER_GPU_MODELS:
                jobs, slots = whisper.settle_gpu_plan(str(free), fixed,
                                                      per_slot)
                claimed = jobs * (fixed + slots * per_slot)
                assert claimed <= free * whisper.WHISPER_VRAM_SHARE // 100

    @pytest.mark.parametrize("free", ["", "N/A", None])
    def test_a_figure_the_arithmetic_cannot_read_is_no_room(self, free):
        assert whisper.settle_gpu_plan(free, *self.LARGE_V3) == (0, 0)

    def test_a_model_with_no_slot_cost_is_no_room_either(self):
        """A row whose costs were never measured must not divide by zero."""
        assert whisper.settle_gpu_plan("30800", 4122, 0) == (0, 0)


class TestSettlement:
    def _run(self, w, logs, cores, nvidia=None, ffmpeg=None, pipx=None,
             install=()):
        for tool in install:
            w.install(tool)
        if nvidia is not None:
            w.say("nvidia-smi", nvidia)
        if ffmpeg is not None:
            w.rc("ffmpeg", ffmpeg)
        if pipx is not None:
            w.rc("pipx", pipx)
        answer = whisper.init_whisper_model(cores, w.ram, logs.append)
        return answer, w.calls()

    def test_no_nvidia_smii_at_all(self, w):
        logs = []
        answer, calls = self._run(w, logs, "8")
        assert calls == []
        assert answer == {"device": "cpu", "computeType": "int8",
                          "model": "base.en", "modelMulti": "base",
                          "threads": "4", "jobs": 2,
                          "batchSlots": whisper.cpu_batch_slots()}
        assert logs == [
            "No GPU found: the model settles on the CPU",
            "Transcribing on the CPU (int8, 4 threads) with base.en, 2 at a time, "
            "4 batch slots each",
            "Non-English work (detection, foreign transcripts, translations) "
            "runs on base",
        ]

    def test_and_so_does_an_nvidia_smii_with_no_gpu(self, w):
        logs = []
        answer, calls = self._run(w, logs, "8", nvidia="0\n", install=("nvidia-smi",))
        assert _tools(calls) == ["nvidia-smi"]
        assert answer["device"] == "cpu"
        assert "No GPU found: the model settles on the CPU" in logs
        assert logs[0] == "No GPU found: the model settles on the CPU"

    def test_the_line_is_not_said_when_a_gpu_was_there(self, w):
        """A GPU that could not run whisper already says why: the line belongs
        to the host with no GPU at all."""
        logs = []
        self._run(
            w, logs, "8", nvidia=_nvidia_stdout("1198"),
            install=("nvidia-smi",))
        assert "No GPU found: the model settles on the CPU" not in logs

    def test_a_card_that_holds_large_v3_twice_over(self, w):
        logs = []
        answer, calls = self._run(
            w, logs, "8", nvidia=_nvidia_stdout("30800"),
            ffmpeg="0 0 0 0 0 0", pipx="0 0 0 0 0 0",
            install=("nvidia-smi", "ffmpeg", "pipx"))
        assert answer == {"device": "cuda", "computeType": "float16",
                          "model": "large-v3", "modelMulti": "large-v3",
                          "threads": "4", "jobs": 2,
                          "batchSlots": whisper.batch_slots(),
                          "whisperxThreads": "4"}
        assert logs == [
            "GPU found with 30800 MiB free, looking for the best whisper model "
            "it can run ...",
            "Transcribing on the GPU (cuda, float16) with large-v3, 2 at a "
            "time, 16 batch slots each",
        ]
        assert _probed(calls) == ["large-v3"]
        probe = calls[-1]
        assert (_flag(probe, "--device"), _flag(probe, "--compute_type")) \
            == ("cuda", "float16")

    def test_a_card_that_holds_it_once_runs_one_wide_batch(self, w):
        """The slots are worth more than a second run, so a card that cannot
        fill two gives all of them to one."""
        logs = []
        answer, _ = self._run(
            w, logs, "8", nvidia=_nvidia_stdout("14900"),
            ffmpeg="0 0 0 0 0 0", pipx="0 0 0 0 0 0",
            install=("nvidia-smi", "ffmpeg", "pipx"))
        assert answer["model"] == "large-v3"
        assert (answer["jobs"], answer["batchSlots"]) == (1, 16)

    @pytest.mark.parametrize("cores, free, threads", [
        ("32", "30800", "16"),   # two runs, sixteen cores each
        ("64", "30800", "16"),   # capped
        ("8", "14900", "8"),     # one run, all of them
    ])
    def test_a_whisperx_run_gets_its_share_of_the_cores(self, w, cores, free,
                                                        threads):
        answer, _ = self._run(
            w, [], cores, nvidia=_nvidia_stdout(free),
            ffmpeg="0 0 0 0 0 0", pipx="0 0 0 0 0 0",
            install=("nvidia-smi", "ffmpeg", "pipx"))
        assert answer["whisperxThreads"] == threads
        assert answer["threads"] == "4"

    def test_a_card_that_cannot_fill_even_one_narrows_the_batch(self, w):
        logs = []
        answer, _ = self._run(
            w, logs, "8", nvidia=_nvidia_stdout("10900"),
            ffmpeg="0 0 0 0 0 0", pipx="0 0 0 0 0 0",
            install=("nvidia-smi", "ffmpeg", "pipx"))
        assert answer["model"] == "large-v3"
        assert (answer["jobs"], answer["batchSlots"]) == (1, 14)

    def test_the_narrowest_large_v3_a_card_can_hold(self, w):
        logs = []
        answer, _ = self._run(
            w, logs, "8", nvidia=_nvidia_stdout("5671"),
            ffmpeg="0 0 0 0 0 0", pipx="0 0 0 0 0 0",
            install=("nvidia-smi", "ffmpeg", "pipx"))
        assert answer["model"] == "large-v3"
        assert (answer["jobs"], answer["batchSlots"]) == (
            1, whisper.WHISPER_BATCH_MIN_SLOTS)

    def test_but_one_mib_less_cannot_hold_it(self, w):
        logs = []
        answer, calls = self._run(
            w, logs, "8", nvidia=_nvidia_stdout("5670"),
            ffmpeg="0 0 0 0 0 0", pipx="0 0 0 0 0 0",
            install=("nvidia-smi", "ffmpeg", "pipx"))
        assert answer["model"] == "large-v3-turbo"
        assert answer["modelMulti"] == "large-v3-turbo"
        assert _probed(calls) == ["large-v3-turbo"]

    def test_an_english_only_winner_gets_its_counterpart_probed(self, w):
        # 4000 MiB rules large-v3 out, and the probe refuses turbo, which
        # leaves the first English-only row to win and have its counterpart
        # asked for as well.
        logs = []
        answer, calls = self._run(
            w, logs, "8", nvidia=_nvidia_stdout("4000"),
            ffmpeg="0 0 0 0 0 0", pipx="7 0 0",
            install=("nvidia-smi", "ffmpeg", "pipx"))
        assert answer["model"] == "distil-large-v3.5"
        assert answer["modelMulti"] == "medium"
        assert "Non-English work (detection, foreign transcripts, translations) " \
            "runs on medium" in logs
        assert _probed(calls) == ["large-v3-turbo", "distil-large-v3.5",
                                  "medium"]

    def test_the_smaller_english_only_rows_settle_the_same_way(self, w):
        logs = []
        answer, calls = self._run(
            w, logs, "8", nvidia=_nvidia_stdout("1400"),
            ffmpeg="0 0 0 0 0 0", pipx="0 0",
            install=("nvidia-smi", "ffmpeg", "pipx"))
        assert answer["model"] == "base.en"
        assert answer["modelMulti"] == "base"
        assert _probed(calls)[-1] == "base"

    def test_a_card_that_holds_nothing_falls_back_with_a_warning(self, w):
        logs = []
        answer, calls = self._run(
            w, logs, "8", nvidia=_nvidia_stdout("1198"),
            install=("nvidia-smi",))
        assert answer["device"] == "cpu"
        assert "WARNING: only 1198 MiB of the GPU is free, too little for " \
            "whisper (the smallest model needs 1199 MiB), falling back to " \
            "the CPU" in logs
        assert _tools(calls) == ["nvidia-smi", "nvidia-smi"]

    def test_a_card_with_room_that_runs_nothing_blames_its_libraries(self, w):
        logs = []
        answer, _ = self._run(
            w, logs, "8", nvidia=_nvidia_stdout("40000"),
            ffmpeg="0 0 0 0 0 0", pipx="1 1 1 1 1 1",
            install=("nvidia-smi", "ffmpeg", "pipx"))
        assert answer["device"] == "cpu"
        assert "WARNING: the GPU cannot run whisper at all (missing CUDA " \
            "libraries?), falling back to the CPU" in logs

    def test_the_card_is_cleared_in_whispers_turn_and_then_measured(
            self, w, monkeypatch):
        order = []

        def clear(log, need_mib=None):
            assert whisper.gpu.held(whisper.gpu.WHISPER)
            order.append("cleared")

        monkeypatch.setattr(whisper.modelserver, "clear_card", clear)
        answer, _calls = self._run(
            w, [], "8", nvidia=_nvidia_stdout("30800"),
            ffmpeg="0 0 0 0 0 0", pipx="0 0 0 0 0 0",
            install=("nvidia-smi", "ffmpeg", "pipx"))
        assert order == ["cleared"]
        assert answer["model"] == "large-v3"

    def test_a_host_with_no_gpu_clears_nothing(self, w, monkeypatch):
        monkeypatch.setattr(whisper.modelserver, "clear_card",
                            lambda *a, **k: pytest.fail("cleared"))
        self._run(w, [], "8")

    def test_the_cpu_on_a_card_whisper_fits_is_a_fallback(self, w,
                                                          monkeypatch):
        monkeypatch.setattr(whisper.gpu, "_card", [32000])
        answer, _calls = self._run(w, [], "8", nvidia=_nvidia_stdout("900"),
                                   install=("nvidia-smi",))
        assert answer["device"] == "cpu"
        assert answer[whisper.FELL_BACK] is True

    def test_a_memory_query_that_prints_nothing_is_zero(self, w):
        logs = []
        answer, _ = self._run(
            w, logs, "8", nvidia=_nvidia_stdout(""),
            install=("nvidia-smi",))
        assert answer["device"] == "cpu"
        assert "GPU found with 0 MiB free" in logs[0]

    def test_a_figure_the_arithmetic_cannot_read_is_zero_too(self, w):
        logs = []
        answer, _ = self._run(
            w, logs, "8", nvidia=_nvidia_stdout("N/A"),
            install=("nvidia-smi",))
        assert answer["device"] == "cpu"
        assert "GPU found with 0 MiB free" in logs[0]

    def test_a_failing_probe_moves_on_to_the_next_smaller(self, w):
        logs = []
        answer, calls = self._run(
            w, logs, "32", nvidia=_nvidia_stdout("12000"),
            ffmpeg="0 0 0 0 0 0", pipx="1 0",
            install=("nvidia-smi", "ffmpeg", "pipx"))
        assert answer["model"] == "large-v3-turbo"
        assert "WARNING: the GPU cannot run whisper on large-v3, trying a " \
            "smaller model" in logs
        assert _probed(calls) == ["large-v3", "large-v3-turbo"]

    def test_and_so_does_the_probe_audio_failing(self, w):
        logs = []
        answer, calls = self._run(
            w, logs, "8", nvidia=_nvidia_stdout("12000"),
            ffmpeg="7 0 0 0 0 0", pipx="0 0 0 0 0 0",
            install=("nvidia-smi", "ffmpeg", "pipx"))
        assert answer["model"] == "large-v3-turbo"
        # large-v3: ffmpeg fails (7), so pipx is never asked for it.
        assert _tools(calls).count("ffmpeg") == 2
        assert _probed(calls) == ["large-v3-turbo"]

    def test_a_counterpart_the_gpu_cannot_run_falls_back_to_base(self, w):
        logs = []
        answer, calls = self._run(
            w, logs, "8", nvidia=_nvidia_stdout("4000"),
            ffmpeg="0 0 0 0 0 0", pipx="7 0 7",
            install=("nvidia-smi", "ffmpeg", "pipx"))
        assert answer["model"] == "distil-large-v3.5"
        assert answer["modelMulti"] == "base"
        assert "WARNING: the GPU cannot run whisper on medium, falling back " \
            "to base for the non-English work" in logs
        assert _probed(calls)[-1] == "medium"


class TestThreadCap:
    """whisper's CPU throughput is memory-bandwidth bound: a run does not get
    faster with more intra-threads and in practice runs slower with them, so the
    count is capped at 4 - whisper's own default - however many cores there are.
    """

    @pytest.mark.parametrize("cores,expected", [
        ("16", "4"), ("32", "4"), ("4", "4"), ("2", "2"), ("1", "1"),
    ])
    def test_the_cap(self, w, cores, expected):
        answer = whisper.init_whisper_model(cores, w.ram, lambda _: None)
        assert answer["threads"] == expected

    @pytest.mark.parametrize("cores", ["", "x", None])
    def test_a_count_that_is_not_a_number_reads_as_none(self, w, cores):
        """The shell caps inside `$(( ))`, which reads a word it cannot parse
        as 0 rather than failing the run."""
        answer = whisper.init_whisper_model(cores, w.ram, lambda _: None)
        assert answer["threads"] == "0"


class TestDetectedLanguages:
    """whisper-ctranslate2's own line for a detection, as it prints it: one
    per input it transcribes, before the transcript."""

    @pytest.mark.parametrize("name,probability", [
        ("English", "0.998765"),
        ("Dutch", "0.987654"),
        ("Mandarin", "1.0"),
    ])
    def test_a_whisper_line_parses_to_its_parts(self, name, probability):
        assert whisper.detected_languages(
            ["Detected language '%s' with probability %s"
             % (name, probability)]) == [(name, float(probability))]

    def test_the_order_is_the_order_the_inputs_were_transcribed(self):
        lines = [
            "Detected language 'English' with probability 0.99",
            "  0%|          | 0.0/60.0 [00:00<?, ?s/s]",
            "Detected language 'Dutch' with probability 0.97",
            "[... 4 line(s) not kept ...]",
            "Detected language 'Turkish' with probability 0.91",
        ]
        assert whisper.detected_languages(lines) == [
            ("English", 0.99), ("Dutch", 0.97), ("Turkish", 0.91)]

    def test_a_line_whisper_does_not_say_is_no_detection(self):
        assert whisper.detected_languages(
            ["Transcribing input/track.mp3",
             "Transcription results written to 'out' directory"]) == []


class TestCpuJobs:
    """The CPU is kept busy with whole runs, as many 4-thread ones as the
    logical cores hold."""

    @pytest.mark.parametrize("cores,expected", [
        ("32", 8), ("16", 4), ("8", 2), ("7", 1), ("4", 1), ("2", 1),
        ("1", 1), ("x", 1), (None, 1),
    ])
    def test_one_run_per_four_threads(self, w, cores, expected):
        answer = whisper.init_whisper_model(cores, w.ram, lambda _: None)
        assert answer["jobs"] == expected
        assert answer["batchSlots"] == whisper.cpu_batch_slots()


class TestOnTheCard:
    """Every whisper process is started inside one of these."""

    PLAN = {"device": "cuda", "computeType": "float16", "model": "large-v3",
            "modelMulti": "large-v3", "threads": "4", "jobs": 1,
            "batchSlots": 16}

    @pytest.fixture
    def cleared(self, monkeypatch):
        asked = []
        monkeypatch.setattr(whisper.modelserver, "clear_card",
                            lambda log, need=None: asked.append(need))
        return asked

    def test_the_gpu_is_refused_without_its_turn(self):
        with pytest.raises(RuntimeError):
            whisper.launcher("cuda")
        assert whisper.launcher("cpu") == list(whisper.WHISPER_COMMAND)

    def test_it_clears_the_card_and_hands_the_plan_on(self, cleared,
                                                      monkeypatch):
        monkeypatch.setattr(whisper.gpu, "free_mib", lambda: 30000)
        with whisper.on_card(self.PLAN, print) as plan:
            assert plan == self.PLAN
            assert whisper.launcher("cuda")
        assert cleared == [whisper.job_vram_mib(self.PLAN)]

    def test_a_fuller_card_narrows_the_plan(self, cleared, monkeypatch):
        monkeypatch.setattr(whisper.gpu, "free_mib", lambda: 7000)
        said = []
        with whisper.on_card(self.PLAN, said.append) as plan:
            assert (plan["device"], plan["model"]) == ("cuda", "large-v3")
            assert plan["batchSlots"] < 16
        assert "only 7000 MiB" in said[0]

    def test_a_full_card_is_the_cpu_s_and_says_so(self, cleared, monkeypatch):
        monkeypatch.setattr(whisper.gpu, "free_mib", lambda: 300)
        with whisper.on_card(self.PLAN, lambda line: None) as plan:
            assert plan["device"] == "cpu"
            assert plan[whisper.FELL_BACK] is True

    def test_a_cpu_plan_takes_no_turn(self, cleared):
        with whisper.on_card({"device": "cpu"}, print):
            assert not whisper.gpu.held(whisper.gpu.WHISPER)
        assert cleared == []


def _settled():
    return {"model": "m", "jobs": 2}


class TestTheLazyPlan:
    def test_it_is_settled_once_and_when_first_read(self):
        settled = []
        plan = whisper.LazyPlan(lambda: settled.append(1) or {"jobs": 2})
        assert plan and settled == []
        assert (plan["jobs"], plan.get("model")) == (2, None)
        assert settled == [1]

    def test_a_worker_is_handed_what_was_settled(self):
        plan = whisper.LazyPlan(_settled)
        assert isinstance(pickle.loads(pickle.dumps(plan)), whisper.LazyPlan)
        assert plan["jobs"] == 2
        assert pickle.loads(pickle.dumps(plan)) == _settled()


class TestTheFallbackReport:
    def test_each_transcript_is_named_once(self, tmp_path, monkeypatch):
        said = []
        monkeypatch.setattr(whisper.runlog, "warn", said.append)
        whisper.report_fallbacks(str(tmp_path))
        assert said == []
        for name in ("a.srt", "b.srt", "a.srt"):
            whisper.note_fallback(str(tmp_path), name)
        whisper.report_fallbacks(str(tmp_path))
        assert said[0].startswith("2 transcript(s)")
        assert said[0].count("a.srt") == 1
