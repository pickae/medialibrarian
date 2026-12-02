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
                        lambda record, *a: seen.append((record, a)))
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
                        lambda *a: seen.append(real.bind(*a).arguments))
    state = run_module.Run(script_dir="", ram_root="/ram", skips=None,
                           fragments_file="", whisper={"model": "m"},
                           whisper_said=[], ffsubsync_quality="no")
    run_module._drain_commentary(state, iter([("one", 0)]), 1)
    [handed] = seen
    assert handed["whisper"] == {"model": "m"}
    assert handed["quality"] == "no"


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
                        lambda record, *a: said.append("ran " + record))
    state = run_module.Run(script_dir="", ram_root="/ram", skips=None,
                           fragments_file="", whisper={"model": "m"},
                           whisper_said=["Transcribing on the GPU"],
                           ffsubsync_quality="yes")
    run_module._drain_commentary(state, iter(()), 1)
    assert said == []
    run_module._drain_commentary(state, iter([("one", 0), ("two", 0)]), 1)
    assert said == ["Transcribing on the GPU", "ran one", "ran two"]
