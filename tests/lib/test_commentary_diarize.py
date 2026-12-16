"""Whether a commentary's transcript tells its speakers apart -
medialib.lib.commentarytranscription.diarize - and what `transcribe-audio -d`
does without the token that needs.

What is pinned: commentaries are diarized by default, but only with a token;
without one they are transcribed as before and that is said once, not once a
track; the setting turns it off; a diarizing run is billed for the card; the
speakers are told apart on the GPU only - on the CPU they are left out, which
is said once, and a GPU run that fails with them is made without them before
the CPU is tried; a commentary named for one person is transcribed without
telling speakers apart; and `transcribe-audio -d` with no token is refused
before anything is made.
"""

import contextlib

import pytest

from medialib.cli import transcribe_audio
from medialib.lib import commentarytranscription as ct
from medialib.lib import runlog, whisper

pytestmark = pytest.mark.pure


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setattr(ct, "_DIARIZE_SAID", False)
    monkeypatch.setattr(ct, "_DIARIZE_CPU_SAID", False)
    monkeypatch.setattr(ct, "_DIARIZE_BROKEN", False)
    monkeypatch.delenv(ct.DIARIZE_VARIABLE, raising=False)
    monkeypatch.delenv(whisper.TOKEN_VARIABLE, raising=False)


def test_on_by_default_with_a_token(monkeypatch):
    monkeypatch.setenv(whisper.TOKEN_VARIABLE, "hf_x")
    assert ct.diarize() is True
    assert ct.diarize_mib() == whisper.DIARIZE_VRAM_MIB


def test_the_setting_turns_it_off(monkeypatch):
    monkeypatch.setenv(whisper.TOKEN_VARIABLE, "hf_x")
    monkeypatch.setenv(ct.DIARIZE_VARIABLE, "off")
    assert ct.diarize() is False
    assert ct.diarize_mib() == 0


def test_without_a_token_it_is_said_once(monkeypatch):
    said = []
    monkeypatch.setattr(runlog, "warn", lambda *message: said.append(message))
    assert ct.diarize() is False
    assert ct.diarize() is False
    assert len(said) == 1
    assert whisper.TOKEN_VARIABLE in " ".join(map(str, said[0]))


def test_a_process_that_found_it_broken_stops_asking(monkeypatch):
    monkeypatch.setenv(whisper.TOKEN_VARIABLE, "hf_x")
    monkeypatch.setattr(ct, "_DIARIZE_BROKEN", True)
    assert ct.diarize() is False


GPU = {"device": "cuda", "model": "large-v3", "modelMulti": "large-v3"}
CPU = {"device": "cpu", "model": "base.en", "modelMulti": "base"}


def test_on_the_gpu_the_speakers_are_told_apart(monkeypatch):
    monkeypatch.setenv(whisper.TOKEN_VARIABLE, "hf_x")
    assert ct._speakers_here(GPU) is True


def test_on_the_cpu_they_are_left_out_and_that_is_said_once(monkeypatch):
    monkeypatch.setenv(whisper.TOKEN_VARIABLE, "hf_x")
    said = []
    monkeypatch.setattr(runlog, "warn", lambda *message: said.append(message))
    assert ct._speakers_here(CPU) is False
    assert ct._speakers_here(CPU) is False
    assert len(said) == 1
    assert "CPU" in " ".join(map(str, said[0]))


def test_with_diarization_off_the_cpu_says_nothing(monkeypatch):
    monkeypatch.setenv(ct.DIARIZE_VARIABLE, "off")
    said = []
    monkeypatch.setattr(runlog, "warn", lambda *message: said.append(message))
    assert ct._speakers_here(CPU) is False
    assert said == []


def _anywhere(monkeypatch, outcomes, speakers=True):
    """``_transcribe_anywhere`` on the GPU plan, its GPU attempts answering
    ``outcomes`` in turn and the CPU run making the transcript: what it
    returned, and each run's (device, speakers)."""
    runs = []

    def attempt(_mka, _out, _srt, plan, _model, _task, _lang, diarize):
        runs.append((plan["device"], diarize))
        return outcomes.pop(0) if plan["device"] == "cuda" else "made"

    @contextlib.contextmanager
    def on_card(plan, _log):
        yield plan

    monkeypatch.setattr(ct, "_whisper_attempt", attempt)
    monkeypatch.setattr(whisper, "on_card", on_card)
    monkeypatch.setattr(whisper, "on_the_cpu", lambda plan: CPU)
    made = ct._transcribe_anywhere("a.mka", "out", "out/a.srt", GPU, True,
                                   "transcribe", "en", "a.srt",
                                   lambda line: None, speakers)
    return made, runs


def test_a_gpu_run_that_fails_with_speakers_is_made_there_without(
        monkeypatch):
    made, runs = _anywhere(monkeypatch, ["failed", "made"])
    assert made == (True, False, False)
    assert runs == [("cuda", True), ("cuda", False)]
    assert ct._DIARIZE_BROKEN is True


def test_running_out_of_memory_does_not_mark_diarization_broken(monkeypatch):
    made, runs = _anywhere(monkeypatch, ["out-of-memory", "out-of-memory",
                                         "made"])
    assert made == (True, False, False)
    assert runs == [("cuda", True), ("cuda", True), ("cuda", False)]
    assert ct._DIARIZE_BROKEN is False


def test_the_cpu_fallback_never_tells_the_speakers_apart(monkeypatch):
    made, runs = _anywhere(monkeypatch, ["failed", "failed"])
    assert made == (True, False, True)
    assert runs == [("cuda", True), ("cuda", False), ("cpu", False)]


def test_a_gpu_run_that_makes_it_keeps_its_speakers(monkeypatch):
    made, runs = _anywhere(monkeypatch, ["made"])
    assert made == (True, True, False)
    assert runs == [("cuda", True)]


def test_transcribe_audio_d_without_a_token_is_refused(tmp_path, capsys):
    source = tmp_path / "in"
    source.mkdir()
    (source / "talk.mp3").touch()
    assert transcribe_audio.main(["-d", str(source),
                                  str(tmp_path / "out")]) == 1
    error = capsys.readouterr().err
    assert whisper.TOKEN_VARIABLE in error
    assert "Nothing was changed" in error
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("name, one", [
    ("Film (1999) {imdb-tt0000001}.4 Commentary by film historian Jane Doe",
     True),
    ("Film.2 Audio commentary by Dr. Jane Doe", True),
    ("Film.2 Commentary by director Jane Doe and writer John Roe", False),
    ("Film.2 Commentary by Jane Doe & John Roe", False),
    ("Film.2 Commentary by Jane Doe, John Roe", False),
    ("Film.2 Commentary by Jane Doe with John Roe", False),
    ("Film.2 Commentary by the cast", False),
    ("Film.2 Commentary by the filmmakers", False),
    ("Film.2 Commentary with director Jane Doe", False),
    ("Film.2 Commentary", False),
    ("Film.2 Director's commentary", False),
])
def test_a_commentary_named_for_one_person_is_taken_for_one(name, one):
    assert ct._one_person("/films/Film/%s.en.srt" % name) is one


def _speakers_asked(monkeypatch, tmp_path, name):
    """What ``transcribe_commentary`` asks ``_transcribe_anywhere`` for, with
    speakers told apart, for a commentary output named ``name``."""
    asked = []

    def anywhere(*args):
        asked.append(args[-1])
        return False, False, False

    monkeypatch.setattr(ct, "_speakers_here", lambda plan: True)
    monkeypatch.setattr(ct, "_transcribe_anywhere", anywhere)
    srt = str(tmp_path / ("%s.en.srt" % name))
    ct.transcribe_commentary(
        "\x1f".join([str(tmp_path / "a.mka"), srt, "transcribe", "en", srt]),
        GPU, "10", "no", str(tmp_path), lambda line: None)
    return asked


def test_one_named_speaker_is_transcribed_without_telling_them_apart(
        monkeypatch, tmp_path):
    assert _speakers_asked(
        monkeypatch, tmp_path,
        "Film.4 Commentary by film historian Jane Doe") == [False]


def test_several_named_speakers_are_told_apart(monkeypatch, tmp_path):
    assert _speakers_asked(
        monkeypatch, tmp_path,
        "Film.2 Commentary by Jane Doe and John Roe") == [True]
