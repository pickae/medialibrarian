"""The subtitles-only run (-s): the subtitle phase and a test of the subtitles
already there, and nothing else.

What is pinned here is the boundary: the check runs per folder in the order
given, as a dry run unless -w is given, -w adds the download the full run does
to the same walk, and no other phase of the run touches the library.
The check itself is pinned in tests/lib/test_subtitlefiles.py.
"""

from __future__ import annotations

import io

import pytest

from medialib.cli import ingest_movies_phases as phasemodes
from medialib.cli import ingest_movies_run as run
from medialib.cli import ingest_movies_startup as startup

pytestmark = pytest.mark.fs


def _library(root, name: str, film: str = "The Movie (1999)"):
    folder = root / name / film
    folder.mkdir(parents=True)
    (folder / (film + ".mkv")).touch()
    return root / name


def _never(*_args, **_kwargs):
    raise AssertionError("a phase of the full run ran that -s refuses")


@pytest.fixture
def stubbed(monkeypatch, tmp_path):
    """Everything around the phase stood down, every other phase refused, and
    the two subtitle calls recorded in the order they were made."""
    monkeypatch.setattr(run.ffmpegselect, "select_ffmpeg", lambda: None)
    monkeypatch.setattr(run.ffmpegselect, "report_ffmpeg_selection",
                        lambda: None)
    tools: list = []
    monkeypatch.setattr(run.tooldeps, "require_tools",
                        lambda _program, specs: tools.append(specs) or 0)
    monkeypatch.setattr(startup, "settle_ffsubsync_quality",
                        lambda **_k: "confidence")
    monkeypatch.setenv("openSubtitlesUser", "u")
    monkeypatch.setenv("openSubtitlesPassword", "p")
    monkeypatch.delenv("openSubtitlesComUser", raising=False)
    monkeypatch.delenv("openSubtitlesComPassword", raising=False)
    monkeypatch.delenv("subDlApiKey", raising=False)
    monkeypatch.setattr(startup.subtitleads, "available", lambda: True)
    logs: list = []
    monkeypatch.setattr(run, "log", logs.append)
    monkeypatch.setattr(startup, "log", logs.append)
    monkeypatch.setattr(phasemodes, "log", logs.append)

    for name in ("cleanup", "movies_into_subfolders",
                 "extras_into_subfolders", "rename_folders", "rename_movies",
                 "conform_movie_names"):
        monkeypatch.setattr(run.layoutphase, name, _never)
    for name in ("mkv_mux", "update_tags"):
        monkeypatch.setattr(run.muxphase, name, _never)
    for name in ("move_subs", "rename_subs"):
        monkeypatch.setattr(run.subtitlefiles, name, _never)
    monkeypatch.setattr(run.tmdblookup, "tag_plex_ids", _never)
    monkeypatch.setattr(run.commentarytranscription, "export_commentary",
                        _never)
    monkeypatch.setattr(run.ramscratch, "ram_scratch_dir", _never)
    for name in ("_transcode_lossless", "improve_main_movies", "check_folders",
                 "_ingest"):
        monkeypatch.setattr(run, name, _never)

    calls: list = []
    dones: list = []
    wanteds: list = []
    verdicts = {"kept": [], "discarded": [], "untested": []}

    def check_subs(directory, max_offset, quality_offset, quality, write,
                   log, providers=None, done=None, wanted=None):
        calls.append(("check", directory, quality, write,
                      providers and [p.name for p in providers]))
        dones.append(done)
        wanteds.append(wanted)
        return {key: list(found) for key, found in verdicts.items()}

    def download_subs(directory, providers, max_offset, quality_offset,
                      quality, log, wanted=None):
        calls.append(("download", directory, quality))

    monkeypatch.setattr(run.subtitlefiles, "check_subs", check_subs)
    monkeypatch.setattr(run.subtitlefiles, "download_subs", download_subs)
    script = tmp_path / "script"
    return {"calls": calls, "tools": tools, "logs": logs, "dones": dones,
            "wanteds": wanteds,
            "verdicts": verdicts, "script": str(script)}


def _main(stubbed, *argv):
    return run.main(list(argv), script_dir=stubbed["script"])


class TestThePhaseRunsAndNothingElse:
    def test_the_dry_run_checks_each_folder_in_order_and_downloads_nothing(
            self, stubbed, tmp_path):
        films = _library(tmp_path, "Films")
        docs = _library(tmp_path, "Documentaries")
        assert _main(stubbed, "-O", "subtitles", str(films), str(docs)) == 0
        assert stubbed["calls"] == [
            ("check", str(films), "confidence", False, None),
            ("check", str(docs), "confidence", False, None)]
        assert any(line.startswith("Dry run: nothing was changed")
                   for line in stubbed["logs"])

    def test_w_checks_and_downloads_folder_by_folder(self, stubbed,
                                                      tmp_path):
        """One walk of each folder, handed the providers so each film is
        checked and then has what is missing downloaded - a subtitle the check
        throws out is fetched again in the same run."""
        films = _library(tmp_path, "Films")
        docs = _library(tmp_path, "Documentaries")
        assert _main(stubbed, "-wO", "subtitles", str(films), str(docs)) == 0
        asked = ["opensubtitles"]
        assert stubbed["calls"] == [
            ("check", str(films), "confidence", True, asked),
            ("check", str(docs), "confidence", True, asked)]

    def test_every_folder_shares_one_done_log_under_logs(self, stubbed,
                                                          tmp_path):
        """By id rather than per folder, so a film moved from one folder
        given to another is still known to be done."""
        films = _library(tmp_path, "Films")
        docs = _library(tmp_path, "Documentaries")
        assert _main(stubbed, "-wO", "subtitles", str(films), str(docs)) == 0
        first, second = stubbed["dones"]
        assert first is second
        assert first.path == str(tmp_path / "script" / "logs"
                                 / phasemodes.SUBTITLES_DONE)

    def test_pipx_is_asked_for_only_when_there_is_a_download(self, stubbed,
                                                             tmp_path):
        films = _library(tmp_path, "Films")
        _main(stubbed, "-O", "subtitles", str(films))
        _main(stubbed, "-wO", "subtitles", str(films))
        dry, real = stubbed["tools"]
        assert "ffsubsync" in dry and "pipx" not in dry
        assert "ffsubsync" in real and "pipx" in real

    def test_without_any_login_w_still_checks_and_says_so_once(
            self, stubbed, tmp_path, monkeypatch):
        monkeypatch.delenv("openSubtitlesPassword")
        films = _library(tmp_path, "Films")
        docs = _library(tmp_path, "Documentaries")
        assert _main(stubbed, "-wO", "subtitles", str(films), str(docs)) == 0
        assert [(call[0], call[4]) for call in stubbed["calls"]] == [
            ("check", None), ("check", None)]
        (said,) = [line for line in stubbed["logs"]
                   if "openSubtitlesUser" in line]
        assert said.startswith("WARNING: no subtitle source has its login set")
        assert said.endswith("the subtitles already here are only tested")

    def test_without_the_opensubtitles_login_the_others_are_asked(
            self, stubbed, tmp_path, monkeypatch):
        monkeypatch.delenv("openSubtitlesPassword")
        monkeypatch.setenv("subDlApiKey", "k")
        films = _library(tmp_path, "Films")
        assert _main(stubbed, "-wO", "subtitles", str(films)) == 0
        assert stubbed["calls"][0][4] == ["subdl"]
        assert [line for line in stubbed["logs"]
                if "openSubtitlesUser" in line] == [
            "WARNING: openSubtitlesUser/openSubtitlesPassword not set, "
            "OpenSubtitles skipped"]

    def test_every_login_set_asks_every_provider_in_order(
            self, stubbed, tmp_path, monkeypatch):
        monkeypatch.setenv("openSubtitlesComUser", "u")
        monkeypatch.setenv("openSubtitlesComPassword", "p")
        monkeypatch.setenv("subDlApiKey", "k")
        films = _library(tmp_path, "Films")
        assert _main(stubbed, "-wO", "subtitles", str(films)) == 0
        assert stubbed["calls"][0][4] == [
            "opensubtitles", "opensubtitlescom", "subdl"]

    def test_without_subcleaner_it_says_so_once_and_goes_on(
            self, stubbed, tmp_path, monkeypatch):
        monkeypatch.setattr(startup.subtitleads, "available", lambda: False)
        films = _library(tmp_path, "Films")
        docs = _library(tmp_path, "Documentaries")
        assert _main(stubbed, "-wO", "subtitles", str(films), str(docs)) == 0
        warning = ("WARNING: subcleaner not installed - subtitles keep the "
                   "adverts they came with.")
        assert stubbed["logs"].count(warning) == 1
        hint = stubbed["logs"][stubbed["logs"].index(warning) + 1]
        assert hint.startswith("         To enable it: git clone ")
        assert len(stubbed["calls"]) == 2

    def test_an_ffsubsync_that_cannot_refuse_has_nothing_to_test_with(
            self, stubbed, tmp_path, monkeypatch, capsys):
        monkeypatch.setattr(startup, "settle_ffsubsync_quality",
                            lambda **_k: "no")
        films = _library(tmp_path, "Films")
        assert _main(stubbed, "-wO", "subtitles", str(films)) == 1
        assert stubbed["calls"] == []
        assert "Nothing was changed." in capsys.readouterr().err

    def test_missing_tools_refuse_the_run(self, stubbed, tmp_path,
                                          monkeypatch):
        monkeypatch.setattr(run.tooldeps, "require_tools", lambda *_a: 1)
        films = _library(tmp_path, "Films")
        assert _main(stubbed, "-O", "subtitles", str(films)) == 1
        assert stubbed["calls"] == []


class TestTheList:
    def _listing(self, stubbed):
        from pathlib import Path
        return Path(stubbed["script"]) / "logs" / "ingest-movies" / \
            "ingest-movies-subtitles-Films.txt"

    def test_the_ones_out_of_step_and_untested_are_listed(self, stubbed,
                                                         tmp_path):
        films = _library(tmp_path, "Films")
        stubbed["verdicts"]["kept"] = ["/Films/a.en.srt"]
        stubbed["verdicts"]["discarded"] = ["/Films/b.de.srt"]
        stubbed["verdicts"]["untested"] = ["/Films/c.fr.srt"]
        _main(stubbed, "-O", "subtitles", str(films))
        assert self._listing(stubbed).read_text() == (
            "# Out of step with their film - would be thrown out:\n"
            "/Films/b.de.srt\n"
            "# Could not be tested - left alone:\n"
            "/Films/c.fr.srt\n")

    def test_under_w_it_says_they_were_thrown_out(self, stubbed, tmp_path):
        films = _library(tmp_path, "Films")
        stubbed["verdicts"]["discarded"] = ["/Films/b.de.srt"]
        _main(stubbed, "-wO", "subtitles", str(films))
        assert self._listing(stubbed).read_text() == (
            "# Out of step with their film - thrown out:\n"
            "/Films/b.de.srt\n")

    def test_nothing_to_list_removes_an_earlier_run_s_list(self, stubbed,
                                                           tmp_path,
                                                           monkeypatch):
        films = _library(tmp_path, "Films")
        listing = self._listing(stubbed)
        listing.parent.mkdir(parents=True)
        listing.write_text("stale\n")
        stubbed["verdicts"]["kept"] = ["/Films/a.en.srt"]
        monkeypatch.setattr("sys.stdin", io.StringIO("y\n"))
        _main(stubbed, "-O", "subtitles", str(films))
        assert not listing.exists()

    def test_an_earlier_list_is_kept_unless_the_user_says_yes(
            self, stubbed, tmp_path, monkeypatch, capsys):
        films = _library(tmp_path, "Films")
        listing = self._listing(stubbed)
        listing.parent.mkdir(parents=True)
        listing.write_text("stale\n")
        stubbed["verdicts"]["discarded"] = ["/Films/b.de.srt"]
        monkeypatch.setattr("sys.stdin", io.StringIO("n\n"))
        assert _main(stubbed, "-O", "subtitles", str(films)) == 1
        assert listing.read_text() == "stale\n"
        assert stubbed["calls"] == []
        assert "Overwrite it? [y/N]" in capsys.readouterr().err


class TestWhatItSaysAtTheEnd:
    """The closing count and the dry run's hint, cut to what was found."""

    def test_a_folder_without_subtitles_says_so_rather_than_three_zeros(
            self, stubbed, tmp_path):
        _main(stubbed, "-O", "subtitles", str(_library(tmp_path, "Films")))
        assert "No subtitle found beside any film" in stubbed["logs"]
        assert stubbed["logs"][-1] == ("Dry run: nothing was changed. Pass -w "
                                       "to download what is missing.")

    def test_all_in_step_leaves_out_the_untested_count_and_the_throwing_out(
            self, stubbed, tmp_path):
        stubbed["verdicts"]["kept"] = ["/Films/a.en.srt"]
        _main(stubbed, "-O", "subtitles", str(_library(tmp_path, "Films")))
        assert "1 subtitle(s) in step, 0 out of step" in stubbed["logs"]
        assert stubbed["logs"][-1] == (
            "Dry run: nothing was changed. Pass -w to sync the subtitles in "
            "step and download what is missing.")

    def test_every_verdict_is_counted_and_every_step_named(self, stubbed,
                                                           tmp_path):
        stubbed["verdicts"]["kept"] = ["/Films/a.en.srt"]
        stubbed["verdicts"]["discarded"] = ["/Films/b.de.srt"]
        stubbed["verdicts"]["untested"] = ["/Films/c.fr.srt"]
        _main(stubbed, "-O", "subtitles", str(_library(tmp_path, "Films")))
        assert ("1 subtitle(s) in step, 1 out of step, 1 could not be tested"
                in stubbed["logs"])
        assert stubbed["logs"][-1] == (
            "Dry run: nothing was changed. Pass -w to sync the subtitles in "
            "step, throw out the ones out of step and download what is "
            "missing.")

    def test_the_list_line_names_only_what_the_list_holds(self, stubbed,
                                                          tmp_path):
        films = _library(tmp_path, "Films")
        stubbed["verdicts"]["discarded"] = ["/Films/b.de.srt"]
        _main(stubbed, "-O", "subtitles", str(films))
        listed = [line for line in stubbed["logs"] if "listed in" in line]
        assert len(listed) == 1
        assert listed[0].startswith("1 subtitle(s) in ")
        assert '" out of step - listed in ' in listed[0]
        assert "untested" not in listed[0]


class TestTheCombosItRefuses:

    def test_w_on_its_own_points_at_sw_too(self, tmp_path, capsys):
        films = _library(tmp_path, "Films")
        assert run.main(["-w", str(films)]) == 1
        assert "-wO tagging" in capsys.readouterr().err


class TestTheLanguagesItChecksFor:
    """The check runs for the languages the ``spokenLanguages`` setting
    names, and for what it always ran for - the table's first six - where the
    setting names none."""

    def test_without_the_setting_it_checks_the_default_six(self, stubbed,
                                                           tmp_path):
        films = _library(tmp_path, "Films")
        _main(stubbed, "-O", "subtitles", str(films))
        wanted = stubbed["wanteds"][0]
        assert [row.code2 for row in wanted] \
            == ["en", "de", "fr", "nl", "es", "it"]

    def test_and_the_setting_s_when_it_is(self, stubbed, tmp_path,
                                          monkeypatch):
        films = _library(tmp_path, "Films")
        monkeypatch.setenv("spokenLanguages", "pt,ja")
        _main(stubbed, "-O", "subtitles", str(films))
        wanted = stubbed["wanteds"][0]
        assert [row.code2 for row in wanted] == ["pt", "ja"]
