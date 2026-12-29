"""When `transcribe-audio -d -A` names the speakers: beside whisper where the
model and whisper do not compete for the card, after the last transcription
where they do, and first thing in a run that finds transcripts an earlier one
left without names.

The runs are whole ones, each a process with its workers, against the model
server and the card of tests/modelstandin.py.
"""

from __future__ import annotations

import os
import signal
import sys
import threading

import pytest

from medialib.cli import transcribe_audio
from medialib.lib import aispeakernames, runcontext, whisper
from medialib.lib import gpu as turns
from tests import blackbox, modelstandin

pytestmark = pytest.mark.stubbed

NAMED = ["Jane Doe: Hello.", "John Roe: Hi."]


@pytest.fixture
def machine(sandbox, tmp_path):
    """The 32 GB card the model fills. Every whisper run and every request to
    the model is a line in ``events``."""
    sandbox.card = tmp_path / "card"
    sandbox.card.write_text("")
    sandbox.events = tmp_path / "events"
    sandbox.events.write_text("")
    sandbox.with_tool("ffmpeg", 'out="${!#}"; [[ "$out" == "-" ]] || : > "$out"')
    modelstandin.card_tools(sandbox, sandbox.card, sandbox.events)
    sandbox.server = modelstandin.Switcher(None, sandbox.card)
    writing = threading.Lock()

    def asked():
        with writing, open(sandbox.events, "a") as handle:
            handle.write("asked\n")
    sandbox.server.on_request = asked
    sandbox.server.start()

    sandbox.source = tmp_path / "in"
    sandbox.out = tmp_path / "out"
    # The same name in every folder, so no two share a whisper process; the
    # sizes put them in this order.
    for size, folder in enumerate(("last", "second", "first"), start=1):
        (sandbox.source / folder).mkdir(parents=True)
        (sandbox.source / folder / "talk.mp3").write_bytes(b"x" * size)

    sandbox.env = {name: value for name, value in os.environ.items()
                   if name not in ("ABORT_FLAG", "ABORT_FLAG_OWNER",
                                   runcontext.AI_VARIABLE)}
    sandbox.env |= {"llmUrl": sandbox.server.url + "/v1",
                    "llmModel": modelstandin.MODEL,
                    "llmTraits": "local,tools", "huggingFaceToken": "hf_x"}

    def transcribe(*args, expect=0):
        done = sandbox.run("transcribe-audio", *args, sandbox.source,
                           sandbox.out, env=sandbox.env, timeout=120)
        assert done.returncode == expect, done.stdout + done.stderr
        return done.stdout + done.stderr
    sandbox.transcribe = transcribe
    yield sandbox
    sandbox.server.close()


def _files(out) -> list[str]:
    return [name for name in blackbox.tree_of(out) if "." in name]


FINISHED = ["first/talk.txt", "last/talk.txt", "second/talk.txt"]
UNNAMED = ["first/talk.speakers-unnamed.txt", "last/talk.speakers-unnamed.txt",
           "second/talk.speakers-unnamed.txt"]


def _spoken(path) -> list[str]:
    return [line for line in path.read_text().splitlines() if ": " in line]


@pytest.mark.parametrize("jobs", ["1", "2"])
def test_where_they_share_the_card_every_file_is_transcribed_first(machine,
                                                                   jobs):
    # A film whose audio takes a while to lift out: whisper is idle meanwhile,
    # and a request would get its turn.
    (machine.source / "last" / "talk.mp3").rename(
        machine.source / "last" / "talk.mkv")
    machine.with_tool("ffmpeg", 'out="${!#}"; '
                      '[[ "$out" == *.track.wav ]] && sleep 3; '
                      '[[ "$out" == "-" ]] || : > "$out"')
    machine.transcribe("-d", "-A", "-j", jobs)
    events = machine.events.read_text().splitlines()
    assert events[-3:] == ["asked"] * 3, events
    # The trial of the model, and the files in groups after it.
    assert len(events) >= 6 and set(events[:-3]) == {"cuda large-v3"}, events
    assert machine.server.loads == 1
    assert _files(machine.out) == FINISHED
    assert _spoken(machine.out / "first" / "talk.txt") == NAMED


# A card with room for both, and a whisper that keeps its last file waiting
# until the model has been asked about an earlier one: only a run that names
# the speakers meanwhile gets that far in time.
_ROOMY_SMI = """
case "$*" in
    -L) echo "GPU 0: a card" ;;
    *memory.total*) echo 98304 ;;
    *memory.free*) echo 78000 ;;
esac
"""
_PATIENT_WHISPER = r"""
if [[ "$*" == */last/* ]]; then
    for _ in $(seq 300); do
        grep -q asked "%(events)s" && break
        sleep 0.1
    done
    grep -q asked "%(events)s" && echo beside >> "%(events)s" \
        || echo alone >> "%(events)s"
fi
exec "%(whisper)s" "$@"
"""


@pytest.mark.parametrize("jobs", ["1", "2"])
def test_where_both_fit_the_speakers_are_named_meanwhile(machine, jobs):
    roomy = machine.bin / "whisper-itself"
    os.rename(machine.bin / "pipx", roomy)
    # It runs whatever the model holds: the card has room for both.
    roomy.write_text(roomy.read_text().replace(str(machine.card), "/dev/null"))
    machine.with_tool("pipx", _PATIENT_WHISPER % {"events": machine.events,
                                                  "whisper": roomy})
    machine.with_tool("nvidia-smi", _ROOMY_SMI)
    machine.env["llmVramGB"] = "20"
    machine.transcribe("-d", "-A", "-j", jobs)
    events = machine.events.read_text().splitlines()
    assert "beside" in events and "alone" not in events, events
    assert machine.server.loads == 1
    assert _files(machine.out) == FINISHED
    assert _spoken(machine.out / "last" / "talk.txt") == NAMED


def test_a_stopped_run_is_finished_by_the_next(machine):
    asked, answer = threading.Event(), threading.Event()
    count_it = machine.server.on_request

    def hold():
        asked.set()
        answer.wait(60)
    machine.server.on_request = hold
    running = blackbox.start("transcribe-audio", "-d", "-A", machine.source,
                             machine.out, cwd=machine.work, path=machine.path,
                             env=machine.env)
    try:
        assert asked.wait(60)
        running.send_signal(signal.SIGTERM)
        # The answer is held back until the run knows that it was stopped.
        said = ""
        for line in running.stdout:
            said += line
            if "Interrupted" in line:
                break
        answer.set()
        said += running.communicate(timeout=60)[0]
    finally:
        answer.set()
        running.kill()
        running.wait()
    assert running.returncode != 0, said
    # The answer that came after the stop is not used either.
    assert _files(machine.out) == UNNAMED, said
    assert "[SPEAKER_00]: Hello." in (
        machine.out / "first" / "talk.speakers-unnamed.txt").read_text()

    machine.server.on_request = count_it
    machine.events.write_text("")
    said = machine.transcribe("-d", "-A")
    assert machine.events.read_text().splitlines() == ["asked"] * 3
    assert "3 transcript(s) of an earlier run" in said
    assert _files(machine.out) == FINISHED
    assert _spoken(machine.out / "second" / "talk.txt") == NAMED


def test_only_what_is_missing_is_transcribed(machine):
    """One file finished, one waiting for its names, one not begun."""
    (machine.out / "first").mkdir(parents=True)
    (machine.out / "first" / "talk.txt").write_text("Kept: as it is.\n")
    (machine.out / "second").mkdir()
    (machine.out / "second" / "talk.speakers-unnamed.txt").write_text(
        "[SPEAKER_00]: Hello.\n[SPEAKER_01]: Hi.\n")
    machine.transcribe("-d", "-A")
    assert machine.events.read_text().splitlines() == \
        ["cuda large-v3"] * 2 + ["asked"] * 2
    assert _files(machine.out) == FINISHED
    assert (machine.out / "first" / "talk.txt").read_text() \
        == "Kept: as it is.\n"
    assert _spoken(machine.out / "second" / "talk.txt") == NAMED


def test_without_a_model_the_voices_are_numbered(machine):
    machine.transcribe("-d")
    assert "asked" not in machine.events.read_text()
    assert _files(machine.out) == FINISHED
    assert _spoken(machine.out / "first" / "talk.txt") == [
        "Speaker 1: Hello.", "Speaker 2: Hi."]


def test_a_model_that_fails_leaves_numbered_voices(machine):
    machine.server.close()
    machine.env["llmRetries"] = "0"
    machine.transcribe("-d", "-A")
    assert _files(machine.out) == FINISHED
    assert _spoken(machine.out / "first" / "talk.txt") == [
        "Speaker 1: Hello.", "Speaker 2: Hi."]


# --- one transcript --------------------------------------------------------------

LABELLED = "[SPEAKER_00]: Hello.\n[SPEAKER_01]: Hi.\n"


@pytest.fixture
def run(tmp_path, monkeypatch):
    """A Run writing txt with lyrics, and what was embedded."""
    folders = [tmp_path / name for name in ("in", "out", "ram", "counter")]
    for folder in folders:
        folder.mkdir()
    source, out, ram, counter = map(str, folders)
    state = transcribe_audio.Run(source, out, "txt", {"device": "cpu"}, ram,
                                 counter, 0, lyrics=True, diarize=True)
    state.embedded = []

    def embed(target, transcript, scratch):
        with open(transcript) as handle:
            state.embedded.append(handle.read())
        return 0
    monkeypatch.setattr(transcribe_audio.transcripttags, "embed_transcript",
                        embed)
    return state


def _transcribed(run, relative="talk.opus"):
    """``relative`` as whisper leaves it: the text, and cues beside it."""
    open(os.path.join(run.input_dir, relative), "w").close()
    stem = os.path.join(run.ram_root, os.path.splitext(relative)[0])
    for ending in (".txt", ".srt"):
        with open(stem + ending, "w") as handle:
            handle.write(LABELLED)
    run._keep(relative, stem + ".txt")


class TestATranscriptSetAside:
    def test_it_waits_with_the_cues_of_its_lyrics(self, run):
        _transcribed(run)
        assert sorted(os.listdir(run.output_dir)) == [
            "talk.speakers-unnamed.lyrics.srt", "talk.speakers-unnamed.txt"]
        assert run.is_unnamed("talk.opus")
        assert not run.is_finished("talk.opus")

    def test_naming_it_embeds_the_named_cues_and_clears_up(self, run):
        _transcribed(run)
        run.name_one("talk.opus")
        assert sorted(os.listdir(run.output_dir)) == ["talk.opus", "talk.txt"]
        assert run.embedded == ["Speaker 1: Hello.\nSpeaker 2: Hi.\n"]
        assert run.is_finished("talk.opus")
        assert os.listdir(run.ram_root) == []

    def test_without_cues_lyrics_need_it_transcribed_again(self, run):
        _transcribed(run)
        os.remove(run._unnamed_cues("talk.opus"))
        assert not run.is_unnamed("talk.opus")
        run.lyrics = False
        assert run.is_unnamed("talk.opus")

    def test_an_interrupt_leaves_it_waiting(self, run, monkeypatch):
        _transcribed(run)
        monkeypatch.setattr(runcontext, "interrupted", lambda: True)
        run.name_one("talk.opus")
        assert run.is_unnamed("talk.opus")
        with open(run._unnamed("talk.opus")) as handle:
            assert handle.read() == LABELLED

    def test_one_beside_its_finished_transcript_is_removed(self, run):
        run.lyrics = False
        _transcribed(run)
        with open(run._transcript("talk.opus"), "w") as handle:
            handle.write("Jane Doe: Hello.\n")
        assert run._prepare("talk.opus") is None
        assert os.listdir(run.output_dir) == ["talk.txt"]

    @pytest.mark.skipif(sys.platform == "win32", reason="another limit")
    def test_a_name_with_no_room_for_the_mark_is_named_at_once(self, run):
        stem = "n" * 240
        _transcribed(run, stem + ".opus")
        assert sorted(os.listdir(run.output_dir)) == [
            stem + ".opus", stem + ".txt"]
        assert run.embedded == ["Speaker 1: Hello.\nSpeaker 2: Hi.\n"]

    def test_one_that_breaks_costs_only_itself(self, run, monkeypatch):
        for name in ("bad.opus", "good.opus"):
            _transcribed(run, name)
        name_speakers = aispeakernames.name_speakers

        def breaking(path, about, **kwargs):
            if "bad" in path:
                raise OSError("no space left")
            return name_speakers(path, about, **kwargs)
        monkeypatch.setattr(aispeakernames, "name_speakers", breaking)
        naming = transcribe_audio.Naming(run, 1, beside=False)
        naming.finish()
        naming.close()
        assert run.is_unnamed("bad.opus") and run.is_finished("good.opus")
        assert run.any_failed()


class TestWhetherTheyFit:
    PLAN = {"device": "cuda", "model": "large-v3", "modelMulti": "large-v3",
            "batchSlots": 16}

    class Model:
        fallbacks = ()

        def __init__(self, url):
            self.url = url

    @pytest.fixture(autouse=True)
    def card(self, monkeypatch):
        monkeypatch.setattr(turns, "card_mib", lambda: 48 * 1024)
        monkeypatch.setenv(turns.MODEL_GB_VARIABLE, "30")

    def _beside(self, url, jobs=1, **plan):
        return transcribe_audio._names_beside(
            [self.Model(url)], {**self.PLAN, **plan}, jobs)

    def test_every_whisper_run_counts(self):
        need = whisper.job_vram_mib(self.PLAN)
        assert 30 * 1024 + need + turns.DESKTOP_MIB <= 48 * 1024 \
            < 30 * 1024 + 2 * need + turns.DESKTOP_MIB
        assert self._beside("http://localhost:8080")
        assert not self._beside("http://localhost:8080", jobs=2)

    def test_a_remote_model_is_never_in_the_way(self, monkeypatch):
        monkeypatch.delenv(turns.MODEL_GB_VARIABLE)
        assert self._beside("http://10.9.8.7:8080/v1", jobs=2)
        assert not self._beside("http://localhost:8080")

    def test_whisper_on_the_cpu_leaves_the_card_to_the_model(self,
                                                             monkeypatch):
        monkeypatch.delenv(turns.MODEL_GB_VARIABLE)
        assert self._beside("http://localhost:8080", device="cpu")
