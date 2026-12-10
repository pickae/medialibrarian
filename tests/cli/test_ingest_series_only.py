"""The shared -O sweeps in ingest-series: inline episode extras, chapters,
commentary, layout, names, subtitles and the -w refusal. Every name is
invented."""

from __future__ import annotations

import os

import pytest

from medialib.cli import ingest_movies_commentary as commentarynaming
from medialib.cli import ingest_movies_run as movierun
from medialib.cli import ingest_only
from medialib.cli import ingest_series as rules
from medialib.cli import ingest_series_run as run
from medialib.lib import (
    aicommentarynames,
    commentarytranscription,
    ffmpegselect,
    ramscratch,
    safety,
    subtitlefiles,
    tooldeps,
)

pytestmark = pytest.mark.fs


def _touch(root, *paths):
    for path in paths:
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"x")


class TestSeriesExtrasFiles:
    def test_finds_bonus_folder_and_inline_episode_extras(self, tmp_path):
        _touch(
            tmp_path,
            "Moss Harbour (2005)/Season 01/Moss Harbour - S01E01.mkv",
            "Moss Harbour (2005)/Season 01/Moss Harbour - S01E01 (old).mkv",
            "Moss Harbour (2005)/Season 01/Moss Harbour - S01E01-deleted.mkv",
            "Moss Harbour (2005)/Season 01/Moss Harbour - S01E01-deleted (old).mkv",
            "Moss Harbour (2005)/Season 01/Featurettes/Making Of.mkv",
            "Moss Harbour (2005)/Behind The Scenes/Cast Talk.mkv",
            "Moss Harbour (2005)/Behind The Scenes/Cast Talk (old).mkv",
        )
        found = [os.path.basename(p) for p in rules.extras_files(str(tmp_path))]
        assert found == [
            "Cast Talk.mkv",
            "Making Of.mkv",
            "Moss Harbour - S01E01-deleted.mkv",
        ]


class TestIngestSeriesOnlyPhases:
    def test_write_refusal_mentions_names(self, tmp_path, capsys):
        assert run.main(["-w", str(tmp_path)]) == 1
        err = capsys.readouterr().err
        assert "tagging, subtitles, names and backups" in err

    def test_extras_chapters_walks_series_extras_including_inline(
            self, monkeypatch, tmp_path):
        captured: dict = {}

        def fake_extras(program, script_dir, roots, instructions, *, items,
                        **kwargs):
            captured["program"] = program
            captured["roots"] = roots
            captured["instructions"] = instructions
            captured["items"] = items
            return 0

        monkeypatch.setattr(ingest_only, "extras_chapters_only", fake_extras)
        assert run.main(["-A", "-O", "extras-chapters", str(tmp_path)]) == 0
        assert captured["items"] is rules.extras_files

    def test_chapters_sets_up_abort_trap_and_runs_queued_chapters(
            self, monkeypatch, tmp_path):
        _touch(tmp_path,
               "Moss Harbour (2005)/Season 01/Moss Harbour - S01E01.mkv")
        called: dict = {}
        monkeypatch.setattr(tooldeps, "require_tools", lambda *_a: 0)
        monkeypatch.setattr(safety, "trap_run_abort", lambda: None)

        def fake_queued(root, meter_file="", *, movies=None, title_of=None,
                        row_fits_for=None, log=None):
            called["root"] = root
            called["meter_file"] = meter_file
            called["movies"] = movies
            called["title_of"] = title_of
            called["row_fits_for"] = row_fits_for
            return {"added": ["ep1.mkv"], "skipped": [],
                    "missed": [], "failed": []}

        monkeypatch.setattr(ingest_only, "queued_chapters", fake_queued)
        assert run.main(["-O", "chapters", str(tmp_path)]) == 0
        assert called["root"] == str(tmp_path)
        assert called["meter_file"]
        assert [os.path.basename(p) for p in called["movies"]] == [
            "Moss Harbour - S01E01.mkv"
        ]
        assert called["title_of"] is run.show_title
        assert called["row_fits_for"] is run.row_fits_for

    def test_commentary_writes_series_orphans_and_cleans_up_ram_scratch(
            self, monkeypatch, tmp_path):
        cleaned = []
        monkeypatch.setattr(ffmpegselect, "select_ffmpeg", lambda: None)
        monkeypatch.setattr(ffmpegselect, "report_ffmpeg_selection", lambda: None)
        monkeypatch.setattr(tooldeps, "require_tools", lambda *_a: 0)
        monkeypatch.setattr(movierun, "_settle_subtitle_work",
                            lambda **_kw: True)
        monkeypatch.setattr(movierun, "_settle_ffsubsync_quality",
                            lambda **_kw: "yes")
        monkeypatch.setattr(ramscratch, "init_ram_base", lambda: None)
        scratch = tmp_path / "ram"
        scratch.mkdir()
        monkeypatch.setattr(ramscratch, "ram_scratch_dir",
                            lambda _prefix: (str(scratch), 0))
        monkeypatch.setattr(ramscratch, "add_exit_cleanup", lambda _dirs: None)
        monkeypatch.setattr(ramscratch, "run_exit_cleanup",
                            lambda: cleaned.append(True))
        monkeypatch.setattr(safety, "trap_run_abort", lambda: None)
        monkeypatch.setattr(
            "medialib.lib.whisper.init_whisper_model",
            lambda _cpus, _ram, _log, _extra=0: {"jobs": 1},
        )
        captured: dict = {}

        def fake_export(root, *args, **kwargs):
            captured["sidecar_too_small"] = args[10] if len(args) > 10 else None
            kwargs["orphans"].append("Show/Season 01/Ep01.en.srt")

        monkeypatch.setattr(commentarytranscription, "export_commentary",
                            fake_export)
        scripts = tmp_path / "scripts"
        scripts.mkdir()
        library = tmp_path / "shows"
        library.mkdir()

        assert run.main(["-O", "commentary", str(library)],
                        script_dir=str(scripts)) == 0
        assert cleaned
        assert captured["sidecar_too_small"] is not None
        orphans = (scripts / "logs" / "ingest-series"
                   / "commentaryOrphans.txt")
        assert orphans.is_file()
        assert "Ep01.en.srt" in orphans.read_text(encoding="utf-8")

    def test_layout_runs_exit_cleanup(self, monkeypatch, tmp_path):
        cleaned = []
        monkeypatch.setattr(tooldeps, "require_tools", lambda *_a: 0)
        monkeypatch.setattr(ramscratch, "init_ram_base", lambda: None)
        scratch = tmp_path / "ram"
        scratch.mkdir()
        monkeypatch.setattr(ramscratch, "ram_scratch_dir",
                            lambda _prefix: (str(scratch), 0))
        monkeypatch.setattr(ramscratch, "add_exit_cleanup", lambda _dirs: None)
        monkeypatch.setattr(ramscratch, "run_exit_cleanup",
                            lambda: cleaned.append(True))
        monkeypatch.setattr(safety, "trap_run_abort", lambda: None)
        monkeypatch.setattr(run, "_lay_out", lambda _state, _root: None)

        library = tmp_path / "shows"
        library.mkdir()
        assert run.main(["-O", "layout", str(library)]) == 0
        assert cleaned

    def test_names_sets_up_abort_trap_and_cleans_scratch(
            self, monkeypatch, tmp_path):
        trapped = []
        abort_paths = []
        monkeypatch.setattr(tooldeps, "require_tools", lambda *_a: 0)
        monkeypatch.setattr(aicommentarynames, "available", lambda: False)
        monkeypatch.setattr(safety, "init_abort_flag",
                            lambda path: abort_paths.append(path))
        monkeypatch.setattr(safety, "trap_run_abort",
                            lambda: trapped.append(True))
        monkeypatch.setattr(safety, "exit_if_aborted", lambda: None)
        monkeypatch.setattr(run, "_names_in", lambda *_a, **_kw: None)
        monkeypatch.setattr(commentarynaming, "_report_commentary_names_usage",
                            lambda _u: None)

        library = tmp_path / "shows"
        library.mkdir()
        assert run.main(["-O", "names", str(library)]) == 0
        assert trapped == [True]
        assert len(abort_paths) == 1
        assert not os.path.exists(os.path.dirname(abort_paths[0]))

    def test_subtitles_delegates_to_shared_helper_with_series_logs(
            self, monkeypatch, tmp_path):
        captured: dict = {}
        monkeypatch.setattr(ffmpegselect, "select_ffmpeg", lambda: None)
        monkeypatch.setattr(ffmpegselect, "report_ffmpeg_selection", lambda: None)
        monkeypatch.setattr(tooldeps, "require_tools", lambda *_a: 0)
        monkeypatch.setattr(movierun, "_settle_ffsubsync_quality",
                            lambda **_kw: "yes")
        monkeypatch.setattr(movierun, "_warn_without_subcleaner", lambda: None)
        monkeypatch.setattr(movierun, "_report_subtitle_ads_usage",
                            lambda _m: None)

        def fake_check(root, *_a, **_kw):
            captured["root"] = root
            return {"kept": [],
                    "discarded": ["Show/Season 01/Ep01.en.srt"],
                    "untested": []}

        monkeypatch.setattr(subtitlefiles, "check_subs", fake_check)
        scripts = tmp_path / "scripts"
        scripts.mkdir()
        library = tmp_path / "shows"
        library.mkdir()

        assert run.main(["-O", "subtitles", str(library)],
                        script_dir=str(scripts)) == 0
        assert captured["root"] == str(library)
        listing = (scripts / "logs" / "ingest-series"
                   / "ingest-series-subtitles-Shows.txt")
        assert listing.is_file()
