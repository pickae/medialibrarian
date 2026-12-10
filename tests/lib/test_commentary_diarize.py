"""Whether a commentary's transcript tells its speakers apart -
medialib.lib.commentarytranscription.diarize - and what `transcribe-audio -d`
does without the token that needs.

What is pinned: commentaries are diarized by default, but only with a token;
without one they are transcribed as before and that is said once, not once a
track; the setting turns it off; a diarizing run is billed for the card; and
`transcribe-audio -d` with no token is refused before anything is made.
"""

import pytest

from medialib.cli import transcribe_audio
from medialib.lib import commentarytranscription as ct
from medialib.lib import runlog, whisper

pytestmark = pytest.mark.pure


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setattr(ct, "_DIARIZE_SAID", False)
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
