"""The argv one transcription is started with - medialib.lib.whisper.command.

What is pinned: whisper-ctranslate2 is the default engine and keeps the flags
its callers have always given it; WhisperX is picked by the whisperEngine
setting or by asking for speakers, always batches, refuses line flags on a
translation, and is never handed the diarization token on its command line;
and a diarizing run is billed for the card.
"""

import pytest

from medialib.lib import whisper

pytestmark = [pytest.mark.pure, pytest.mark.usefixtures("whispers_turn")]

GPU = {"device": "cuda", "computeType": "float16", "model": "large-v3",
       "modelMulti": "large-v3", "threads": "4", "jobs": 2, "batchSlots": 16}
CPU = {"device": "cpu", "computeType": "int8", "model": "base.en",
       "modelMulti": "base", "threads": "4", "jobs": 1, "batchSlots": 0}


def _flag(argv, name):
    return argv[argv.index(name) + 1]


def _command(plan=GPU, **kwargs):
    kwargs.setdefault("output_format", "srt")
    return whisper.command(["in.wav"], "out", model=plan["model"], plan=plan,
                           **kwargs)


@pytest.fixture(autouse=True)
def _default_engine(monkeypatch):
    monkeypatch.delenv(whisper.ENGINE_VARIABLE, raising=False)
    monkeypatch.setenv(whisper.TOKEN_VARIABLE, "hf_secret_token")


class TestTheDefaultEngine:
    def test_is_whisper_ctranslate2(self):
        argv = _command()
        assert tuple(argv[:3]) == whisper.WHISPER_COMMAND
        assert argv[3] == "in.wav"

    def test_a_batched_cued_run_is_cut_at_the_words(self):
        argv = _command(cued=True)
        assert _flag(argv, "--batched") == "True"
        assert _flag(argv, "--batch_size") == "16"
        assert _flag(argv, "--word_timestamps") == "True"
        assert _flag(argv, "--max_line_width") == str(whisper.WHISPER_LINE_WIDTH)

    def test_a_transcript_that_is_read_has_no_line_flags(self):
        argv = _command(output_format="txt")
        assert "--word_timestamps" not in argv
        assert "--max_line_width" not in argv

    def test_an_unbatched_plan_asks_for_no_batch(self):
        argv = _command(CPU, cued=True)
        for flag in ("--batched", "--batch_size", "--word_timestamps"):
            assert flag not in argv

    def test_quiet_keeps_the_transcript_out_of_the_output(self):
        assert _flag(_command(quiet=True), "--verbose") == "False"
        assert "--verbose" not in _command()


class TestWhisperX:
    def test_speakers_are_always_its(self):
        argv = _command(diarize=True)
        assert tuple(argv[:len(whisper.WHISPERX_COMMAND)]) == whisper.WHISPERX_COMMAND
        assert "--diarize" in argv

    def test_the_setting_picks_it_without_speakers(self, monkeypatch):
        monkeypatch.setenv(whisper.ENGINE_VARIABLE, "whisperx")
        argv = _command()
        assert tuple(argv[:len(whisper.WHISPERX_COMMAND)]) == whisper.WHISPERX_COMMAND
        assert "--diarize" not in argv

    def test_it_runs_on_a_python_it_installs_on(self):
        # WhisperX installs on no Python past 3.13; the system one may be newer
        command = whisper.WHISPERX_COMMAND
        assert _flag(list(command), "--python") == whisper.WHISPERX_PYTHON
        assert "--fetch-missing-python" in command
        with open(command[-1]) as helper:
            header = helper.read()
        assert 'requires-python = ">=3.10,<3.14"' in header
        major, minor = map(int, whisper.WHISPERX_PYTHON.split("."))
        assert (3, 10) <= (major, minor) < (3, 14)

    def test_on_the_gpu_it_takes_its_share_of_the_cores(self):
        gpu = dict(GPU, whisperxThreads="16")
        assert _flag(_command(gpu, diarize=True), "--threads") == "16"
        # whisper-ctranslate2 keeps the CPU width either way
        assert _flag(_command(gpu), "--threads") == "4"

    def test_on_the_cpu_it_keeps_the_cpu_width(self):
        moved = whisper.on_the_cpu(dict(GPU, whisperxThreads="16"))
        assert _flag(_command(moved, diarize=True), "--threads") == "4"

    def test_it_always_batches(self):
        assert _flag(_command(CPU, diarize=True), "--batch_size") == "1"
        assert _flag(_command(diarize=True), "--batch_size") == "16"
        assert "--batched" not in _command(diarize=True)

    def test_a_translation_gets_no_line_flags(self):
        argv = _command(diarize=True, cued=True, task="translate",
                        language="nl")
        assert "--max_line_width" not in argv
        assert _flag(argv, "--task") == "translate"
        assert _flag(_command(diarize=True, cued=True),
                     "--max_line_count") == str(whisper.WHISPER_LINE_COUNT)

    def test_the_token_never_reaches_the_command_line(self):
        argv = _command(diarize=True)
        assert "hf_secret_token" not in " ".join(argv)
        assert "--hf_token" not in argv


class TestTheEngineSetting:
    def test_an_unknown_engine_is_the_default(self, monkeypatch, capsys):
        monkeypatch.setenv(whisper.ENGINE_VARIABLE, "whisper.cpp-typo")
        assert whisper.engine() == "whisper-ctranslate2"
        assert "whisperEngine" in capsys.readouterr().err

    def test_case_does_not_matter(self, monkeypatch):
        monkeypatch.setenv(whisper.ENGINE_VARIABLE, "WhisperX")
        assert whisper.engine() == "whisperx"


class TestTheCard:
    """A diarizing run's later phases load only after its whisper model is
    gone: the run holds the larger of the two, never their sum."""

    def test_a_large_model_run_costs_what_it_did(self):
        plain = whisper.job_vram_mib(GPU)
        assert plain > whisper.DIARIZE_VRAM_MIB
        assert whisper.job_vram_mib(
            dict(GPU, floorMib=whisper.DIARIZE_VRAM_MIB)) == plain

    def test_a_small_model_run_costs_the_floor(self):
        small = dict(GPU, model="base.en", modelMulti="base", batchSlots=1)
        assert whisper.job_vram_mib(small) < whisper.DIARIZE_VRAM_MIB
        assert whisper.job_vram_mib(
            dict(small, floorMib=whisper.DIARIZE_VRAM_MIB)) == (
            whisper.DIARIZE_VRAM_MIB)

    def test_the_floor_never_narrows_a_large_model_plan(self, monkeypatch):
        monkeypatch.setattr(whisper, "WHISPER_VRAM_SHARE", 100)
        fixed, per_slot = 4122, 349
        assert whisper.settle_gpu_plan("12000", fixed, per_slot,
                                       whisper.DIARIZE_VRAM_MIB) == (
            whisper.settle_gpu_plan("12000", fixed, per_slot))

    def test_the_floor_holds_off_a_run_the_card_cannot_hold(self, monkeypatch):
        monkeypatch.setattr(whisper, "WHISPER_VRAM_SHARE", 100)
        floor = whisper.DIARIZE_VRAM_MIB
        # base fits twice over by its own costs, the floor only once
        free = str(floor * 3 // 2)
        assert whisper.settle_gpu_plan(free, 907, 56)[0] == 2
        assert whisper.settle_gpu_plan(free, 907, 56, floor)[0] == 1
        assert whisper.settle_gpu_plan(str(floor - 1), 907, 56, floor) == (0, 0)

    def test_the_cpu_owes_nothing(self):
        assert whisper.job_vram_mib(whisper.on_the_cpu(
            dict(GPU, floorMib=whisper.DIARIZE_VRAM_MIB))) == 0
