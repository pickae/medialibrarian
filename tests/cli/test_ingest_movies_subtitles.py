"""Whether this ffsubsync can REJECT a bad alignment, and who is told.

The flag that asks for the check is a recent ffsubsync addition, so the run
probes for it once and both sync call sites - the downloaded subtitle and the
whisper transcript - are handed the answer. An older ffsubsync given a flag it
does not know fails argparse and exits non-zero, which both call sites read as a
failed sync and answer by discarding a subtitle that was perfectly good.
"""

import pytest

from medialib.cli import ingest_movies_phases as phasemodes
from medialib.cli import ingest_movies_run as run_module
from medialib.cli import ingest_movies_startup as startup
from medialib.lib import tmdblookup
from medialib.lib import whisper as whisper_lib

pytestmark = pytest.mark.pure


@pytest.fixture
def probe(monkeypatch):
    """The probe, against an ffsubsync whose help page the case writes."""
    def run(help_text=None, watchable=True, **asked):
        logs: list[str] = []
        monkeypatch.setattr(run_module.subtitlefiles, "can_measure_confidence",
                            lambda: watchable)
        monkeypatch.setattr(run_module, "log", logs.append)
        monkeypatch.setattr(startup, "log", logs.append)
        monkeypatch.setattr(startup, "has_tool",
                            lambda name: help_text is not None)
        monkeypatch.setattr(startup, "tool_help", lambda name: help_text)
        return startup.settle_ffsubsync_quality(**asked), logs
    return run


_FLAG = "  --skip-sync-on-low-quality  reject bad alignments"


def test_a_run_that_puts_nothing_to_the_confidence_is_not_warned(probe):
    """-a: a transcript is judged by its own offset, never the confidence."""
    answer, logs = probe(_FLAG, watchable=False, judged="")
    assert answer == "yes"
    assert logs == []


def test_the_warning_names_what_the_run_puts_to_the_test(probe):
    _answer, logs = probe(_FLAG, watchable=False, judged="a subtitle")
    assert "so a subtitle is believed only within" in logs[0]


def test_a_caller_with_its_own_refusal_is_not_told_twice(probe):
    answer, logs = probe("  --max-offset-seconds SECONDS",
                         say_unchecked=False)
    assert answer == "no"
    assert logs == []


@pytest.fixture
def gate(monkeypatch):
    """The subtitle-work gate, against the tools the case says are missing."""
    def run(missing, **asked):
        logs: list[str] = []
        monkeypatch.delenv("SKIP_TOOL_PREFLIGHT", raising=False)
        monkeypatch.setattr(run_module, "log", logs.append)
        monkeypatch.setattr(startup, "log", logs.append)
        monkeypatch.setattr(startup, "has_tool",
                            lambda name: name not in missing)
        return startup.settle_subtitle_work(**asked), logs
    return run


def test_the_full_ingest_is_told_what_still_runs(gate):
    settled, logs = gate(["ffsubsync", "pipx"])
    assert settled is False
    assert "Everything else" in " ".join(logs)
    assert logs[-1].strip() == ("To enable them: apt install pipx, then pipx "
                                "install ffsubsync.")


def test_the_commentary_run_is_not_promised_a_rest_it_does_not_have(gate):
    _settled, logs = gate(["ffsubsync"], commentary_only=True)
    assert "subtitle downloading" not in logs[0]
    assert "Everything else" not in " ".join(logs)
    assert logs[-1].strip() == "To enable it: pipx install ffsubsync."


def test_only_the_missing_step_is_named(gate):
    _settled, logs = gate(["pipx"])
    assert logs[-1].strip() == "To enable them: apt install pipx."


def test_an_ffsubsync_the_helper_can_watch_is_asked_for_its_confidence(probe):
    answer, logs = probe("  --skip-sync-on-low-quality  reject bad alignments")
    assert answer == "confidence"
    assert logs == []


def test_one_it_cannot_watch_falls_back_to_the_offset_limit_and_says_so(probe):
    answer, logs = probe("  --skip-sync-on-low-quality  reject bad alignments",
                         watchable=False)
    assert answer == "yes"
    assert any("cannot be asked how sure" in line for line in logs)


def test_an_older_ffsubsync_is_not_handed_a_flag_it_would_refuse(probe):
    answer, logs = probe("  --max-offset-seconds SECONDS")
    assert answer == "no"
    assert any("upgrade ffsubsync" in line for line in logs)


def test_no_ffsubsync_at_all_settles_the_same_way_and_says_nothing(probe):
    # The run has already said what a missing ffsubsync costs, once, and the
    # subtitle phases are off anyway.
    answer, logs = probe(None)
    assert answer == "no"
    assert logs == []


@pytest.fixture
def ingested(monkeypatch):
    """One ingest with every phase stubbed out, reporting what the two sync
    call sites were handed."""
    def run(quality="yes", subtitle_work=True):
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
        for name in ("move_subs", "rename_subs"):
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
        monkeypatch.setattr(startup, "log", lambda *a, **k: None)

        def download_subs(directory, providers, max_offset,
                          max_quality_offset, ffsubsync_quality, log,
                          wanted=None):
            seen["download"] = ffsubsync_quality

        def export_commentary(directory, *args, **_kw):
            seen["commentary"] = args[-1]

        monkeypatch.setattr(run_module.subtitlefiles, "download_subs",
                            download_subs)
        monkeypatch.setattr(run_module.commentarytranscription,
                            "export_commentary", export_commentary)

        state = run_module.Run(script_dir="", ram_root="", skips=None,
                               fragments_file="",
                               whisper={"jobs": whisper_lib.WHISPER_JOBS},
                               ffsubsync_quality=quality,
                               long_names=tmdblookup.LongNames(),
                               unfixed_movies=[])
        run_module._ingest(state, "/x", subtitle_work, "x")
        return seen
    return run


def test_both_sync_call_sites_are_handed_the_one_probed_answer(ingested):
    assert ingested(quality="no") == {"download": "no", "commentary": "no"}


def test_the_answer_is_the_probe_s_and_not_a_constant(ingested):
    assert ingested(quality="yes") == {"download": "yes", "commentary": "yes"}


def test_a_full_ingest_never_asks_for_the_imdb_lists(ingested, monkeypatch):
    """They are the tagging pass's: a full ingest is pointed at a download,
    and fetching most of a gigabyte to name it is not what it is for."""
    prepared = []
    monkeypatch.setattr(phasemodes.imdbdata, "prepare",
                        lambda *arguments: prepared.append(arguments) or "db")
    ingested()
    assert prepared == []


def test_download_subs_for_checks_existing_sidecars_even_without_providers(
        monkeypatch, tmp_path):
    from medialib.lib import languages, subtitlefiles

    movie = tmp_path / "Film (1999).mkv"
    movie.write_bytes(b"")
    srt = tmp_path / "Film (1999).en.srt"
    srt.write_text("1\n00:00:01,000 --> 00:00:02,000\nHi\n", encoding="utf-8")
    checked = []

    def fake_check_srt(file, path, code, *_a, **_k):
        checked.append((file, path, code))
        return "untested"

    monkeypatch.setattr(subtitlefiles, "check_srt", fake_check_srt)
    monkeypatch.setattr(subtitlefiles, "_to_subrip", lambda *a, **k: None)
    monkeypatch.setattr(subtitlefiles, "_clean_together", lambda *a, **k: None)
    untested: set = set()
    wanted = (languages.language("en"),)
    done = subtitlefiles.download_subs_for(
        [(str(movie), "")], (), "600", "60", "confidence",
        lambda _line: None, wanted=wanted,
        check_existing=True, untested_movies=untested)
    assert done == [str(movie)]
    assert checked == [(str(movie), str(srt), "en")]
    assert subtitlefiles._file_key(str(movie)) in untested


def test_download_subs_for_leaves_sidecars_an_earlier_run_tested(
        monkeypatch, tmp_path):
    """A film the done log holds for every wanted code is not tested again:
    a test that has since gone wrong would throw out sidecars it kept."""
    from medialib.lib import donelog, languages, subtitlefiles

    movie = tmp_path / "Film (1999) {imdb-tt0000001}.mkv"
    movie.write_bytes(b"")
    (tmp_path / "Film (1999) {imdb-tt0000001}.de.srt").write_text("x\n")
    checked = []
    monkeypatch.setattr(subtitlefiles, "check_srt",
                        lambda *a, **k: checked.append(a) or "discarded")
    done_log = donelog.DoneLog(str(tmp_path / "done.txt"))
    done_log.add(str(movie), ("de",))
    wanted = (languages.language("de"),)
    subtitlefiles.download_subs_for(
        [(str(movie), "")], (), "600", "60", "confidence",
        lambda _line: None, wanted=wanted, check_existing=True,
        done=done_log)
    assert checked == []


def test_download_subs_records_done_log_and_skips_untested(
        monkeypatch, tmp_path):
    from medialib.lib import donelog, languages, subtitlefiles

    good = tmp_path / "Good (1999) {imdb-tt0000001}.mkv"
    bad = tmp_path / "Bad (1999) {imdb-tt0000002}.mkv"
    good.write_bytes(b"")
    bad.write_bytes(b"")
    monkeypatch.setattr(subtitlefiles, "subtitle_movies",
                        lambda _d: [str(good), str(bad)])
    monkeypatch.setattr(subtitlefiles, "_download_missing",
                        lambda *a, **k: None)
    done_path = tmp_path / "done.txt"
    done_log = donelog.DoneLog(str(done_path))
    wanted = (languages.language("en"),)
    subtitlefiles.download_subs(
        str(tmp_path), (subtitlefiles.PROVIDERS[0],), "600", "60",
        "confidence", lambda _line: None, wanted=wanted,
        done=done_log, skip_record={subtitlefiles._file_key(str(bad))})
    assert done_log.has(str(good), ("en",))
    assert not done_log.has(str(bad), ("en",))


def test_start_subtitle_lane_runs_without_providers_when_checking_existing(
        monkeypatch):
    seen = {}

    class FakeLane:
        def __init__(self, *args, check_existing=False, **kwargs):
            seen["check_existing"] = check_existing

        def start(self):
            seen["started"] = True

    monkeypatch.setattr(run_module.subtitlefiles, "providers_to_ask",
                        lambda: ())
    monkeypatch.setattr(run_module.subtitlefiles, "subtitle_movies",
                        lambda _r: [])
    monkeypatch.setattr(run_module.lanes, "SubtitleLane", FakeLane)
    state = run_module.Run(script_dir="", ram_root="", skips=None,
                           fragments_file="", whisper={},
                           ffsubsync_quality="confidence")
    lane = run_module._start_subtitle_lane(state, "/x", True, None)
    assert isinstance(lane, FakeLane)
    assert seen == {"check_existing": True, "started": True}

    state_no = run_module.Run(script_dir="", ram_root="", skips=None,
                              fragments_file="", whisper={},
                              ffsubsync_quality="no")
    assert run_module._start_subtitle_lane(
        state_no, "/x", True, None) is None

