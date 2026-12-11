"""The commentary queue's drain: who runs the queued transcriptions.

exportCommentary prepares the commentary one at a time and hands the queue to
the run to drain, so a run that hands it nothing transcribes nothing however
full the queue is. The width is whisper's rather than the core count, one run
already spanning the GPU or every CPU thread.
"""

import inspect

import pytest

from medialib.cli import ingest_movies_run as run_module
from medialib.lib import tmdblookup
from medialib.lib import whisper as whisper_lib

pytestmark = pytest.mark.pure


@pytest.fixture
def ingested(monkeypatch):
    """One ingest with every phase stubbed out, reporting the drain
    exportCommentary was handed."""
    def run():
        seen = {}
        for name in ("cleanup", "movies_into_subfolders",
                     "extras_into_subfolders"):
            monkeypatch.setattr(run_module.layoutphase, name,
                                lambda *a, **k: None)
        for name in ("mkv_mux", "update_tags"):
            monkeypatch.setattr(run_module.muxphase, name, lambda *a, **k: None)
        for name in ("rename_folders", "rename_movies"):
            monkeypatch.setattr(run_module.layoutphase, name, lambda *a, **k: 0)
        monkeypatch.setattr(run_module.safety, "lower_case_extensions",
                            lambda *a, **k: None)
        for name in ("move_subs", "rename_subs", "download_subs"):
            monkeypatch.setattr(run_module.subtitlefiles, name,
                                lambda *a, **k: None)
        monkeypatch.setattr(run_module.tmdblookup, "tag_plex_ids",
                            lambda *a, **k: None)
        for name in ("_transcode_lossless", "improve_main_movies",
                     "_start_research", "_research_again",
                     "_commentary_name_phase", "_chapter_phase",
                     "check_folders"):
            monkeypatch.setattr(run_module, name, lambda *a, **k: None)
        monkeypatch.setattr(run_module, "log", lambda *a, **k: None)

        def export_commentary(directory, read_track_info, is_bonus_folder,
                              rename, audio_stream_index, ram_root, whisper,
                              log, drain_queue, *rest, **_kw):
            seen["drain"] = drain_queue

        monkeypatch.setattr(run_module.commentarytranscription,
                            "export_commentary", export_commentary)

        state = run_module.Run(script_dir="", ram_root="/ram", skips=None,
                               fragments_file="",
                               whisper={"model": "m",
                                        "jobs": whisper_lib.WHISPER_JOBS},
                               whisper_said=[], ffsubsync_quality="yes",
                               long_names=tmdblookup.LongNames(),
                               unfixed_movies=[])
        run_module._ingest(state, "/x", True, "x")
        return seen
    return run


def test_the_width_is_whisper_s_and_not_the_core_count(ingested, monkeypatch):
    widths = []
    monkeypatch.setattr(run_module.workerpool, "map",
                        lambda producer, jobs, *a, **k: widths.append(jobs))
    ingested()["drain"](iter(()))
    assert widths == [whisper_lib.WHISPER_JOBS]


def test_every_queued_record_reaches_the_transcription(monkeypatch):
    seen = []
    monkeypatch.setattr(run_module.commentarytranscription,
                        "transcribe_commentary",
                        lambda record, *a, **_k: seen.append((record, a)))
    state = run_module.Run(script_dir="", ram_root="/ram", skips=None,
                           fragments_file="", whisper={"model": "m"},
                           whisper_said=[], ffsubsync_quality="yes")
    # Width one, so the records run in this process and no worker is forked.
    run_module._drain_commentary(state, iter([("one", 1), ("two", 2)]), 1)
    assert [record for record, _args in seen] == ["one", "two"]


def test_the_transcription_is_handed_this_run_s_settings(monkeypatch):
    """The models this run settled on and its ffsubsync answer, read by name,
    so the order the arguments travel in is not what is pinned."""
    real = inspect.signature(
        run_module.commentarytranscription.transcribe_commentary)
    seen = []
    monkeypatch.setattr(run_module.commentarytranscription,
                        "transcribe_commentary",
                        lambda *a, **k: seen.append(real.bind(*a, **k).arguments))
    state = run_module.Run(script_dir="", ram_root="/ram", skips=None,
                           fragments_file="", whisper={"model": "m"},
                           whisper_said=[], ffsubsync_quality="no")
    run_module._drain_commentary(state, iter([("one", 0)]), 1)
    [handed] = seen
    assert handed["whisper"] == {"model": "m"}
    assert handed["quality"] == "no"


def test_naming_the_speakers_holds_the_language_model_s_turn(monkeypatch):
    """While a worker asks the model who speaks, it holds an llm claim on the
    run's GPU gate - a kind whisper in another worker waits for rather than
    starting beside it or stopping the model's server under the request
    (the gate's own rules: tests/lib/test_gputurn.py)."""
    import contextlib

    real = inspect.signature(
        run_module.commentarytranscription.transcribe_commentary)
    seen = []
    monkeypatch.setattr(run_module.commentarytranscription,
                        "transcribe_commentary",
                        lambda *a, **k: seen.append(real.bind(*a, **k).arguments))
    claims = []

    class Gate:
        @contextlib.contextmanager
        def claim(self, kind, need, abort, say):
            claims.append(kind)
            yield

    state = run_module.Run(script_dir="", ram_root="/ram", skips=None,
                           fragments_file="", whisper={"model": "m"},
                           whisper_said=[], ffsubsync_quality="no",
                           gpu_gate=Gate())
    run_module._transcribe_one(state, "one")
    [handed] = seen
    with handed["llm_turn"]():
        pass
    assert claims == ["llm"]


def test_an_abort_stops_the_drain_where_it_is(monkeypatch):
    seen = []
    monkeypatch.setattr(run_module.commentarytranscription,
                        "transcribe_commentary",
                        lambda record, *a: seen.append(record))
    monkeypatch.setattr(run_module.safety, "abort_requested", lambda: True)
    state = run_module.Run(script_dir="", ram_root="/ram", skips=None,
                           fragments_file="", whisper={}, whisper_said=[],
                           ffsubsync_quality="")
    run_module._drain_commentary(
        state, iter([("one", 0), ("two", 0)]), 1)
    assert seen == []


def test_the_whisper_plan_is_said_with_the_first_commentary(monkeypatch):
    """Settling whisper is done up front, but what it found is only worth
    saying once there is a commentary to transcribe - and a folder without one
    never hears of it."""
    said = []
    monkeypatch.setattr(run_module, "log", said.append)
    monkeypatch.setattr(run_module.commentarytranscription,
                        "transcribe_commentary",
                        lambda record, *a, **_k: said.append("ran " + record))
    state = run_module.Run(script_dir="", ram_root="/ram", skips=None,
                           fragments_file="", whisper={"model": "m"},
                           whisper_said=["Transcribing on the GPU"],
                           ffsubsync_quality="yes")
    run_module._drain_commentary(state, iter(()), 1)
    assert said == []
    run_module._drain_commentary(state, iter([("one", 0), ("two", 0)]), 1)
    assert said == ["Transcribing on the GPU", "ran one", "ran two"]


def test_full_ingest_passes_undersized_check_and_collects_orphans(
        monkeypatch, tmp_path, capsys):
    for name in ("cleanup", "movies_into_subfolders",
                 "extras_into_subfolders", "conform_movie_names"):
        monkeypatch.setattr(run_module.layoutphase, name, lambda *a, **k: None)
    for name in ("mkv_mux", "update_tags"):
        monkeypatch.setattr(run_module.muxphase, name, lambda *a, **k: None)
    for name in ("rename_folders", "rename_movies"):
        monkeypatch.setattr(run_module.layoutphase, name, lambda *a, **k: 0)
    monkeypatch.setattr(run_module.safety, "lower_case_extensions",
                        lambda *a, **k: None)
    for name in ("move_subs", "rename_subs", "download_subs"):
        monkeypatch.setattr(run_module.subtitlefiles, name,
                            lambda *a, **k: None)
    monkeypatch.setattr(run_module.tmdblookup, "tag_plex_ids",
                        lambda *a, **k: None)
    for name in ("_transcode_lossless", "improve_main_movies",
                 "_start_research", "_research_again",
                 "_commentary_name_phase", "_chapter_phase", "_plex_phase",
                 "check_folders", "_start_subtitle_lane",
                 "_detect_commentaries"):
        monkeypatch.setattr(run_module, name, lambda *a, **k: None)
    monkeypatch.setattr(run_module, "log", lambda *a, **k: None)

    seen = {}

    def export_commentary(directory, *args, discard_existing=None,
                          orphans=None, **_kw):
        seen["discard_existing"] = discard_existing
        orphans.append("./Film (1999)/Film (1999) 5 Old.en.srt")

    monkeypatch.setattr(run_module.commentarytranscription,
                        "export_commentary", export_commentary)

    orphans_list: list = []
    state = run_module.Run(script_dir="", ram_root="/ram", skips=None,
                           fragments_file="",
                           whisper={"model": "m",
                                    "jobs": whisper_lib.WHISPER_JOBS},
                           whisper_said=[], ffsubsync_quality="yes",
                           long_names=tmdblookup.LongNames(),
                           unfixed_movies=[],
                           commentary_orphans=orphans_list)
    run_module._ingest(state, str(tmp_path), True, "Films")
    assert callable(seen["discard_existing"])
    assert orphans_list == [
        str(tmp_path / "Film (1999)" / "Film (1999) 5 Old.en.srt")
    ]
    run_module._report_commentary_orphans(orphans_list)
    assert "Old.en.srt" in capsys.readouterr().err


class TestWhisperTurn:
    """Whisper's turn on the GPU unloads the model this run left loaded, but
    not from under a language-model claim running beside it."""

    GPU_PLAN = {"device": "cuda", "computeType": "float16",
                "model": "large-v3-turbo", "modelMulti": "large-v3-turbo",
                "threads": "4", "jobs": 1, "batchSlots": 16}

    def _state(self, tmp_path, whisper):
        return run_module.Run(
            script_dir="", ram_root=str(tmp_path), skips=None,
            fragments_file="", whisper=whisper, whisper_said=[],
            ffsubsync_quality="yes",
            # alive stubbed: on Windows os.kill(pid, 0) sends a Ctrl-C
            gpu_gate=run_module.gputurn.Gate(str(tmp_path / "turns"),
                                             free=lambda: 30000,
                                             alive=lambda pid: True))

    def _unloads(self, monkeypatch):
        asked = []
        monkeypatch.setattr(run_module.modelserver, "stop_started",
                            lambda log, why: asked.append(why) or [])
        return asked

    def test_alone_on_the_card_it_stops_the_run_s_server(self, monkeypatch,
                                                          tmp_path):
        asked = self._unloads(monkeypatch)
        state = self._state(tmp_path, self.GPU_PLAN)
        with run_module._whisper_turn(state):
            pass
        assert asked == ["so whisper has the GPU"]

    def test_beside_a_language_model_claim_it_leaves_the_model(
            self, monkeypatch, tmp_path):
        asked = self._unloads(monkeypatch)
        state = self._state(tmp_path, self.GPU_PLAN)
        with state.gpu_gate.claim("llm", 1000), \
                run_module._whisper_turn(state):
            pass
        assert asked == []

    def test_on_the_cpu_it_leaves_the_model(self, monkeypatch, tmp_path):
        asked = self._unloads(monkeypatch)
        state = self._state(tmp_path, dict(self.GPU_PLAN, device="cpu"))
        with run_module._whisper_turn(state):
            pass
        assert asked == []

    def test_after_an_unload_it_waits_for_the_memory(self, monkeypatch,
                                                     tmp_path):
        monkeypatch.setattr(run_module.modelserver, "stop_started",
                            lambda log, why: ["http://x"])
        frees = iter([100, 200, 999999])
        monkeypatch.setattr(run_module.gputurn, "free_vram_mib",
                            lambda: next(frees))
        monkeypatch.setattr(run_module.gputurn, "POLL_SECONDS", 0)
        state = self._state(tmp_path, self.GPU_PLAN)
        with run_module._whisper_turn(state):
            pass
        assert next(frees, None) is None

    def test_out_of_memory_unloads_and_waits_for_the_room(self, monkeypatch,
                                                          tmp_path):
        asked = self._unloads(monkeypatch)
        frees = iter([100, 999999])
        monkeypatch.setattr(run_module.gputurn, "free_vram_mib",
                            lambda: next(frees))
        monkeypatch.setattr(run_module.gputurn, "POLL_SECONDS", 0)
        state = self._state(tmp_path, self.GPU_PLAN)
        assert run_module._room_for_whisper(state) is True
        assert asked == ["so whisper has the GPU"]

    def test_out_of_memory_with_no_room_in_time_says_so(self, monkeypatch,
                                                        tmp_path):
        self._unloads(monkeypatch)
        monkeypatch.setattr(run_module.gputurn, "free_vram_mib", lambda: 100)
        monkeypatch.setattr(run_module.gputurn, "POLL_SECONDS", 0)
        monkeypatch.setattr(run_module, "_OUT_OF_MEMORY_WAIT_SECONDS", 0)
        state = self._state(tmp_path, self.GPU_PLAN)
        assert run_module._room_for_whisper(state) is False

    def test_out_of_memory_beside_a_language_model_leaves_it_loaded(
            self, monkeypatch, tmp_path):
        asked = self._unloads(monkeypatch)
        monkeypatch.setattr(run_module.gputurn, "free_vram_mib",
                            lambda: 999999)
        state = self._state(tmp_path, self.GPU_PLAN)
        with state.gpu_gate.claim("llm", 1000):
            assert run_module._room_for_whisper(state) is True
        assert asked == []
