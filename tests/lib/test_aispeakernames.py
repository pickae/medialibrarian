"""Tests for medialib.lib.aispeakernames: who says each line of a transcript
that tells its speakers apart.

What is pinned: the labels are read wherever WhisperX writes them (a plain
line, a cue, a tsv's text column), in the order the voices are first heard;
every label becomes a name the model is sure of or ``Speaker N``; the guard
lets through only "high" confidence names of labels the transcript has; the
prompt carries the opening and a sample of each voice; and without a model,
or with the switch off, the voices are still numbered.
"""

import json
from contextlib import contextmanager

import pytest

from medialib.lib import aispeakernames, llmclient

pytestmark = pytest.mark.pure

TXT = ("[SPEAKER_01]: Hi, I'm Wenna Castellane, I directed this film.\n"
       "[SPEAKER_00]: And I'm Oriel Pask, I played the ferryman.\n"
       "[SPEAKER_01]: We shot this scene in one night.\n"
       "A line nobody was put down to.\n"
       "[SPEAKER_02]: Thanks, Wenna.\n")

SRT = ("1\n00:00:01,000 --> 00:00:03,000\n[SPEAKER_00]: Hello there.\n\n"
       "2\n00:00:03,000 --> 00:00:05,000\n[SPEAKER_01]: Hi.\n")

TSV = ("start\tend\ttext\n"
       "1000\t3000\t[SPEAKER_00]: Hello there.\n"
       "3000\t5000\t[SPEAKER_01]: Hi.\n")


def _model(name="speaker-model"):
    return llmclient.Llm(url="http://localhost:9/v1", model=name, name=name,
                         api="openai")


def _answering(monkeypatch, model, *answers):
    asked = []

    @contextmanager
    def serve(detail=None):
        yield model

    def ask(system, prompt, tally=None, **_kwargs):
        asked.append(prompt)
        return answers[len(asked) - 1]

    monkeypatch.setattr(model, "serving", serve)
    monkeypatch.setattr(model, "searching", lambda purpose: None)
    monkeypatch.setattr(model, "ask", ask)
    return asked


def _answer(*entries):
    return json.dumps({"speakers": [
        {"label": label, "name": name, "confidence": confidence, "why": "x"}
        for label, name, confidence in entries]})


class TestLabels:
    def test_in_the_order_the_voices_are_first_heard(self):
        assert aispeakernames.labels(TXT) == ["SPEAKER_01", "SPEAKER_00",
                                              "SPEAKER_02"]

    @pytest.mark.parametrize("text", [SRT, TSV])
    def test_read_in_cues_and_tsv_columns_too(self, text):
        assert aispeakernames.labels(text) == ["SPEAKER_00", "SPEAKER_01"]

    def test_a_transcript_without_them_has_none(self):
        assert aispeakernames.labels("Just one voice.\n") == []


class TestRelabel:
    def test_a_named_voice_gets_its_name_the_rest_a_number(self):
        out = aispeakernames.relabel(TXT, {"SPEAKER_00": "Oriel Pask"})
        assert out.splitlines() == [
            "Speaker 1: Hi, I'm Wenna Castellane, I directed this film.",
            "Oriel Pask: And I'm Oriel Pask, I played the ferryman.",
            "Speaker 1: We shot this scene in one night.",
            "A line nobody was put down to.",
            "Speaker 3: Thanks, Wenna.",
        ]

    def test_a_cue_keeps_its_timing(self):
        out = aispeakernames.relabel(SRT, {})
        assert "00:00:01,000 --> 00:00:03,000\nSpeaker 1: Hello there." in out
        assert "[SPEAKER" not in out

    def test_a_tsv_keeps_its_columns(self):
        out = aispeakernames.relabel(TSV, {"SPEAKER_01": "Tamsin Voller"})
        assert "3000\t5000\tTamsin Voller: Hi." in out


    def test_every_voice_named_the_same_person_loses_its_labels(self):
        out = aispeakernames.relabel(SRT, {"SPEAKER_00": "Oriel Pask",
                                           "SPEAKER_01": "Oriel Pask"})
        assert "00:00:01,000 --> 00:00:03,000\nHello there." in out
        assert "\nHi.\n" in out
        assert "Oriel Pask" not in out and "[SPEAKER" not in out

    def test_a_single_voice_loses_its_label(self):
        out = aispeakernames.relabel("[SPEAKER_00]: Hello.\n"
                                     "[SPEAKER_00]: Again.\n", {})
        assert out == "Hello.\nAgain.\n"


class TestTheGuard:
    LABELS = ["SPEAKER_00", "SPEAKER_01"]

    def test_only_a_high_confidence_name_is_taken(self):
        names = aispeakernames.parse_answer(_answer(
            ("SPEAKER_00", "Oriel Pask", "high"),
            ("SPEAKER_01", "Tamsin Voller", "medium")), self.LABELS)
        assert names == {"SPEAKER_00": "Oriel Pask"}

    def test_a_label_the_transcript_lacks_is_dropped(self):
        assert aispeakernames.parse_answer(_answer(
            ("SPEAKER_07", "Oriel Pask", "high")), self.LABELS) == {}

    @pytest.mark.parametrize("name", [
        None, "", "Speaker 2", "SPEAKER_01", "unknown", "Narrator",
        "Oriel: the ferryman", "[Oriel]", "x" * 61, 42])
    def test_what_is_no_name_is_dropped(self, name):
        assert aispeakernames.parse_answer(_answer(
            ("SPEAKER_00", name, "high")), self.LABELS) == {}

    def test_two_labels_may_be_one_person(self):
        names = aispeakernames.parse_answer(_answer(
            ("SPEAKER_00", "Oriel Pask", "high"),
            ("SPEAKER_01", "Oriel Pask", "high")), self.LABELS)
        assert names == {"SPEAKER_00": "Oriel Pask",
                         "SPEAKER_01": "Oriel Pask"}

    @pytest.mark.parametrize("answer", ["not json", '{"speakers": 3}', "[]"])
    def test_an_answer_that_cannot_be_read_names_no_one(self, answer):
        assert aispeakernames.parse_answer(answer, self.LABELS) == {}


class TestThePrompt:
    def test_it_says_what_the_recording_is_and_every_label(self):
        prompt = aispeakernames.speaker_prompt(TXT, "File: harbour/ep1.mp3")
        assert "File: harbour/ep1.mp3" in prompt
        assert "SPEAKER_01: Hi, I'm Wenna Castellane" in prompt
        for label in ("SPEAKER_00", "SPEAKER_01", "SPEAKER_02"):
            assert label in prompt

    def test_a_long_transcript_is_cut_to_its_opening_and_samples(self):
        long = "".join("[SPEAKER_00]: line %d of a long talk.\n" % index
                       for index in range(3000))
        prompt = aispeakernames.speaker_prompt(long, "")
        assert len(prompt) < aispeakernames.OPENING_CHARS + 3000
        assert "(3000 lines in all)" in prompt
        assert "line 2" in prompt


class TestNameSpeakers:
    def test_the_model_s_names_land_in_the_file(self, tmp_path, monkeypatch):
        monkeypatch.setenv(aispeakernames.SWITCH_VARIABLE, "on")
        path = tmp_path / "ep1.txt"
        path.write_bytes(TXT.encode())
        model = _model()
        asked = _answering(monkeypatch, model, _answer(
            ("SPEAKER_01", "Wenna Castellane", "high"),
            ("SPEAKER_00", "Oriel Pask", "high")))
        names = aispeakernames.name_speakers(str(path), "File: ep1.mp3",
                                             models=[model], log=lambda _: None)
        assert names == {"SPEAKER_01": "Wenna Castellane",
                         "SPEAKER_00": "Oriel Pask"}
        assert len(asked) == 1
        lines = path.read_bytes().decode().splitlines()
        assert lines[0].startswith("Wenna Castellane: Hi,")
        assert lines[1].startswith("Oriel Pask: And")
        assert lines[4] == "Speaker 3: Thanks, Wenna."

    def test_without_a_model_the_voices_are_numbered(self, tmp_path,
                                                     monkeypatch):
        path = tmp_path / "ep1.srt"
        path.write_bytes(SRT.encode())
        assert aispeakernames.name_speakers(str(path), "", models=[],
                                            log=lambda _: None) == {}
        text = path.read_bytes().decode()
        assert "Speaker 1: Hello there." in text
        assert "Speaker 2: Hi." in text

    def test_the_switch_off_asks_no_model(self, tmp_path, monkeypatch):
        monkeypatch.setenv(aispeakernames.SWITCH_VARIABLE, "off")
        path = tmp_path / "ep1.txt"
        path.write_bytes(TXT.encode())
        model = _model()
        asked = _answering(monkeypatch, model)
        aispeakernames.name_speakers(str(path), "", models=[model],
                                     log=lambda _: None)
        assert asked == []
        assert path.read_bytes().decode().startswith("Speaker 1: Hi,")

    def test_one_voice_is_left_as_it_is(self, tmp_path):
        path = tmp_path / "ep1.txt"
        path.write_bytes(b"Just one voice.\n")
        aispeakernames.name_speakers(str(path), "", models=[],
                                     log=lambda _: None)
        assert path.read_bytes() == b"Just one voice.\n"

    def test_a_single_voice_asks_no_model_and_loses_its_label(
            self, tmp_path, monkeypatch):
        monkeypatch.setenv(aispeakernames.SWITCH_VARIABLE, "on")
        path = tmp_path / "ep1.txt"
        path.write_bytes(b"[SPEAKER_00]: Hello.\n[SPEAKER_00]: Again.\n")
        model = _model()
        asked = _answering(monkeypatch, model)
        aispeakernames.name_speakers(str(path), "", models=[model],
                                     log=lambda _: None)
        assert asked == []
        assert path.read_bytes() == b"Hello.\nAgain.\n"

    def test_another_format_of_the_run_takes_the_same_names(self, tmp_path):
        path = tmp_path / "ep1.srt"
        path.write_bytes(SRT.encode())
        aispeakernames.relabel_file(str(path), {"SPEAKER_01": "Oriel Pask"})
        text = path.read_bytes().decode()
        assert "Speaker 1: Hello there." in text
        assert "Oriel Pask: Hi." in text
