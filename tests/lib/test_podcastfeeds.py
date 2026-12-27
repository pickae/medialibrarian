"""The white box for medialib/lib/podcastfeeds.py.

The feed table and the yt-dlp call it builds. What is pinned here: the exact argv
each profile assembles, the fault report a malformed table earns line for line,
the counter read-increment behaviour, the two quoting styles a rendered call can
take, and that every table the repository is responsible for parses.
"""

import glob
import io
import os
import subprocess

import pytest

from medialib import commands
from medialib.lib import podcastfeeds as pf
from tests import blackbox

pytestmark = pytest.mark.stubbed

VALID_ROW = "1\tAI/latent space\t\t40\t\thttps://example.test/latent"


# --- splitTabs / splitPodcastRow ---------------------------------------------

def test_split_tabs_keeps_every_column():
    fields = pf.split_tabs("1\tAI/x\t\t\t\thttps://example.test/a")
    assert fields == ["1", "AI/x", "", "", "", "https://example.test/a"]


def test_split_tabs_keeps_a_trailing_empty_column():
    assert pf.split_tabs("a\tb\t") == ["a", "b", ""]


def test_split_tabs_keeps_a_leading_empty_column():
    assert pf.split_tabs("\ta") == ["", "a"]


def test_split_tabs_without_a_separator():
    assert pf.split_tabs("one") == ["one"]


def test_split_podcast_row_pads_a_short_row():
    assert pf.split_podcast_row("1\tAI/x\thttps://u") == \
        ("1", "AI/x", "https://u", "", "", "")


def test_split_podcast_row_of_a_full_row():
    assert pf.split_podcast_row(VALID_ROW) == \
        ("1", "AI/latent space", "", "40", "", "https://example.test/latent")


# --- profiles ----------------------------------------------------------------

def test_youtube_audio_still_asks_for_everything_the_old_scripts_did():
    args = pf.podcast_profile_args("youtubeAudio")
    assert args == [
        "--sleep-interval", "2",
        "--sleep-request", "1",
        "--max-sleep-interval", "5",
        "--concurrent-fragments", "3",
        "--no-continue",
        "--no-overwrites",
        "--lazy-playlist",
        "--windows-filenames",
        "--convert-thumbnails", "jpg",
        "--embed-thumbnail",
        "--embed-metadata",
        "--retries", "35",
        "--fragment-retries", "35",
        "--file-access-retries", "5",
        "-i",
        "--sponsorblock-remove", "all",
        "-x",
        "-f", "251/140/bestaudio/best",
        "--extractor-args", "youtube:player-client=android",
    ]


def test_every_listed_profile_builds_an_argument_list():
    for profile in pf.PODCAST_PROFILES:
        assert pf.podcast_profile_args(profile) is not None, profile


def test_an_unknown_profile_is_refused():
    assert pf.podcast_profile_args("notAProfile") is None
    assert pf.podcast_profile_args("") is None


def test_every_youtube_profile_asks_as_the_android_client_and_asks_last():
    for profile in pf.PODCAST_PROFILES:
        if not profile.startswith("youtube"):
            continue
        args = pf.podcast_profile_args(profile)
        assert args[-2:] == ["--extractor-args", "youtube:player-client=android"]


def test_rss_names_no_youtube_client_and_no_sponsorblock():
    args = pf.podcast_profile_args("rssAudio")
    assert "player-client" not in " ".join(args)
    assert not any("sponsorblock" in arg for arg in args)
    assert "-f" in args and "bestaudio/best" in args


def test_youtube_video_marks_rather_than_cuts():
    args = pf.podcast_profile_args("youtubeVideo")
    assert "--sponsorblock-mark" in args and "--sponsorblock-remove" not in args
    assert "-x" not in args and "--merge-output-format" in args


def test_the_media_profiles_ask_for_their_own_format_preference():
    audio = pf.podcast_profile_args("youtubeAudio")
    site = pf.podcast_profile_args("siteVideo")
    assert "251/140/bestaudio/best" in audio
    assert not any("sponsorblock" in arg for arg in site)
    assert "-f" not in site
    assert "--windows-filenames" in site and "--no-overwrites" in site


def test_the_provider_decides_which_tables_may_run_together():
    assert pf.podcast_profile_provider("youtubeAudio") == "youtube"
    assert pf.podcast_profile_provider("youtubeVideo") == "youtube"
    assert pf.podcast_profile_provider("rssAudio") == "rss"
    assert pf.podcast_profile_provider("siteVideo") == "site"
    assert pf.podcast_profile_provider("otherThing") == "other"


def test_the_media_is_derived_from_the_profile():
    assert pf.podcast_profile_media("youtubeVideo") == "video"
    assert pf.podcast_profile_media("rssVideo") == "video"
    assert pf.podcast_profile_media("youtubeAudio") == "audio"
    assert pf.podcast_profile_media("siteVideo") == "video"


def test_every_profile_is_one_of_the_two():
    """What the answer feeds is a two-way branch, so a third value is a profile
    nothing knows how to finish."""
    for profile in pf.PODCAST_PROFILES:
        assert pf.podcast_profile_media(profile) in ("audio", "video"), profile


def test_the_ingest_answer_is_keyed_on_the_conversion():
    assert pf.podcast_profile_ingest("rssAudio") == "Speech -c -d mono"
    assert pf.podcast_profile_ingest("youtubeAudio") == "Music -c -b 65"


def test_a_video_profile_is_not_ingested():
    for profile in pf.PODCAST_PROFILES:
        if pf.podcast_profile_media(profile) == "video":
            assert pf.podcast_profile_ingest(profile) is None, profile


def test_rss_runs_wide_and_everything_else_one_at_a_time():
    assert pf.podcast_profile_jobs("rssAudio") == "10"
    assert pf.podcast_profile_jobs("rssVideo") == "10"
    assert pf.podcast_profile_jobs("youtubeAudio") == "1"
    assert pf.podcast_profile_jobs("siteVideo") == "1"


# --- the platform and the path it reads ---------------------------------------

def test_the_platform_can_be_forced():
    assert pf.podcast_platform("linux", "MINGW64_NT-10.0", "") == "linux"
    assert pf.podcast_platform("windows", "Linux", "") == "windows"


def test_the_emulation_layers_name_themselves():
    for uname in ("MINGW64_NT-10.0-18362", "MSYS_NT-10.0", "CYGWIN_NT-10.0"):
        assert pf.podcast_platform("", uname, "") == "windows"


def test_a_host_with_no_uname_is_named_by_its_os_variable():
    assert pf.podcast_platform("", "", "Windows_NT") == "windows"
    assert pf.podcast_platform("", "", "") == "linux"
    assert pf.podcast_platform("", "Linux", "Windows_NT") == "linux"


def test_a_linux_path_is_left_alone():
    assert pf.native_path("/mnt/phone/Podcasts", "linux", None) == \
        "/mnt/phone/Podcasts"


def test_a_drive_path_only_has_its_slashes_settled():
    assert pf.native_path("D:\\Podcasts", "windows", None) == "D:/Podcasts"


def test_cygpath_wins_when_it_answers():
    assert pf.native_path("/d/Podcasts", "windows", "X:/from/cygpath") == \
        "X:/from/cygpath"


@pytest.mark.parametrize("path,expected", [
    ("/d/Podcasts", "D:/Podcasts"),
    ("/cygdrive/d/Podcasts", "D:/Podcasts"),
    ("/d", "D:/"),
    ("/cygdrive/d", "D:/"),
    ("/D/sub", "D:/sub"),
])
def test_the_manual_fallback_covers_the_ordinary_mount_shapes(path, expected):
    assert pf.native_path(path, "windows", None) == expected
    # a cygpath that ran and printed nothing falls through too
    assert pf.native_path(path, "windows", "") == expected


def test_a_relative_path_stays_relative():
    assert pf.native_path("Podcasts/x", "windows", None) == "Podcasts/x"


# --- resolveYtdlp --------------------------------------------------------------
# The three sets are what the world materializes: present is what a name on PATH
# means to command -v (the executable bit is not tested), executable_paths what
# a slash candidate must pass [[ -x ]] for, importable which interpreter can
# `import yt_dlp`.

def test_an_explicit_answer_beats_every_guess():
    assert pf.resolve_ytdlp("/opt/yt", "linux", "/home/u", "/repo", "/w",
                            set(), set(), set()) == ["/opt/yt"]


def test_linux_consults_path_then_the_user_install():
    assert pf.resolve_ytdlp("", "linux", "/home/u", "/repo", "/w",
                            {"yt-dlp"}, set(), set()) == ["yt-dlp"]
    # a name on PATH reports present even without the executable bit
    assert pf.resolve_ytdlp("", "linux", "/home/u", "/repo", "/w",
                            {"yt-dlp"}, set(), set()) == ["yt-dlp"]
    assert pf.resolve_ytdlp("", "linux", "/home/u", "/repo", "/w",
                            set(), {"/home/u/.local/bin/yt-dlp"}, set()) == \
        ["/home/u/.local/bin/yt-dlp"]


def test_linux_prefers_a_nightly_over_the_release():
    assert pf.resolve_ytdlp("", "linux", "/home/u", "/repo", "/w",
                            {"yt-dlp-nightly", "yt-dlp"}, set(),
                            set()) == ["yt-dlp-nightly"]
    # a nightly under the user install still beats a release on PATH
    assert pf.resolve_ytdlp("", "linux", "/home/u", "/repo", "/w",
                            {"yt-dlp"}, {"/home/u/.local/bin/yt-dlp-nightly"},
                            set()) == ["/home/u/.local/bin/yt-dlp-nightly"]
    # and an explicit answer still beats the nightly
    assert pf.resolve_ytdlp("/opt/yt", "linux", "/home/u", "/repo", "/w",
                            {"yt-dlp-nightly"}, set(), set()) == ["/opt/yt"]


def test_windows_does_not_look_for_a_nightly():
    assert pf.resolve_ytdlp("", "windows", "/home/u", "/repo", "/w",
                            {"yt-dlp-nightly", "yt-dlp"}, set(),
                            set()) == ["yt-dlp"]


def test_windows_consults_the_script_home_first():
    assert pf.resolve_ytdlp("", "windows", "/home/u", "/repo", "/w",
                            set(), {"/repo/yt-dlp.exe"}, set()) == \
        ["/repo/yt-dlp.exe"]
    assert pf.resolve_ytdlp("", "windows", "/home/u", "/repo", "/w",
                            set(), {os.path.normpath("/w/./yt-dlp.exe")},
                            set()) == ["./yt-dlp.exe"]
    assert pf.resolve_ytdlp("", "windows", "/home/u", "/repo", "/w",
                            {"yt-dlp.exe"}, set(), set()) == ["yt-dlp.exe"]
    assert pf.resolve_ytdlp("", "windows", "/home/u", "/repo", "/w",
                            {"yt-dlp"}, set(), set()) == ["yt-dlp"]


def test_an_importable_module_is_the_last_resort_in_order():
    assert pf.resolve_ytdlp("", "linux", "/home/u", "/repo", "/w",
                            {"python3", "py"}, set(),
                            {"python3", "py"}) == ["python3", "-m", "yt_dlp"]
    assert pf.resolve_ytdlp("", "linux", "/home/u", "/repo", "/w",
                            {"python3", "py"}, set(),
                            {"py"}) == ["py", "-m", "yt_dlp"]
    # present but not importable is not an answer
    assert pf.resolve_ytdlp("", "linux", "/home/u", "/repo", "/w",
                            {"python3", "python", "py"}, set(),
                            {"python"}) == ["python", "-m", "yt_dlp"]
    assert pf.resolve_ytdlp("", "linux", "/home/u", "/repo", "/w",
                            {"python3", "python", "py"}, set(),
                            set()) is None


def test_a_candidate_on_path_beats_the_module():
    assert pf.resolve_ytdlp("", "linux", "/home/u", "/repo", "/w",
                            {"yt-dlp"}, set(), {"python3"}) == ["yt-dlp"]


# --- the nightly upgrade --------------------------------------------------------

def test_a_fourth_version_component_is_what_makes_it_a_nightly():
    assert pf.is_nightly_version("2026.08.30.232658")
    assert pf.is_nightly_version("  2026.08.30.232658\n")
    assert not pf.is_nightly_version("2026.08.30")
    assert not pf.is_nightly_version("")
    assert not pf.is_nightly_version("nightly")


def test_a_pipx_install_is_upgraded_by_pipx_under_its_venv_name():
    # the venv name, not the command name: --suffix parts the two
    assert pf.ytdlp_upgrade_command(
        ["yt-dlp-nightly"], "/home/u/.local/pipx/venvs/yt-dlp-nightly/bin/yt-dlp",
        True, True) == ["pipx", "upgrade", "--pip-args=--pre", "yt-dlp-nightly"]
    # the other pipx home, and the interpreter beside it does not overrule pipx
    assert pf.ytdlp_upgrade_command(
        ["yt-dlp"], "/home/u/.local/share/pipx/venvs/yt-dlp/bin/yt-dlp",
        True, True) == ["pipx", "upgrade", "--pip-args=--pre", "yt-dlp"]
    # no pipx to run it with is no upgrade, not a broken call
    assert pf.ytdlp_upgrade_command(
        ["yt-dlp"], "/home/u/.local/pipx/venvs/yt-dlp/bin/yt-dlp",
        False, True) is None


def test_a_standalone_binary_updates_itself_onto_the_nightly_line():
    assert pf.ytdlp_upgrade_command(["yt-dlp-nightly"], "/opt/bin/yt-dlp-nightly",
                                    True, False) == \
        ["yt-dlp-nightly", "-U", "--update-to", "nightly"]


def test_an_install_someone_else_owns_is_left_alone():
    # an interpreter beside it: a pip or distro install, whose yt-dlp refuses
    # to self-update anyway
    assert pf.ytdlp_upgrade_command(["yt-dlp"], "/usr/bin/yt-dlp",
                                    True, True) is None
    # and the module has no binary to upgrade at all
    assert pf.ytdlp_upgrade_command(["python3", "-m", "yt_dlp"],
                                    "/usr/bin/python3", True, True) is None


# --- the date range -------------------------------------------------------------

def test_an_empty_spec_is_no_range_at_all():
    assert pf.parse_date_range("") == ("", "")


def test_a_single_date_is_an_after():
    assert pf.parse_date_range("20260607") == ("20260607", "")


def test_a_range_sets_both_ends():
    assert pf.parse_date_range("20260607..20260707") == ("20260607", "20260707")


def test_an_open_start_sets_only_before():
    assert pf.parse_date_range("..20260707") == ("", "20260707")


def test_a_relative_date_survives_whole():
    assert pf.parse_date_range("today-2weeks") == ("today-2weeks", "")


def test_a_range_with_two_separators_cuts_at_the_first_one():
    # ${spec%%..*} strips the longest ".." suffix, which starts at the FIRST ..,
    # and ${spec#*..} the shortest prefix, which ends at the first: the spec is
    # cut at the first .. and the leftover "b..c" can never be a date, so the
    # flagged end is the one before it.
    err = io.StringIO()
    assert pf.parse_date_range("a..b..c", err) is None
    assert 'Not a date: "a".' in err.getvalue()
    err = io.StringIO()
    assert pf.parse_date_range("20260607..x..y", err) is None
    assert 'Not a date: "x..y".' in err.getvalue()


def test_a_date_that_is_not_one_is_refused_with_the_two_line_message():
    err = io.StringIO()
    assert pf.parse_date_range("last tuesday", err) is None
    assert err.getvalue() == (
        'Not a date: "last tuesday". Expected YYYYMMDD or a relative date '
        'like "today-2weeks",\n'
        "optionally as a range: <after>..<before>, ..<before> or <after>..\n")


@pytest.mark.parametrize("value", [
    "20260607", "now", "today", "yesterday",
    "+3days", "-1week", "now+1second", "today-2weeks", "-2weeks",
])
def test_the_date_shapes_yt_dlp_accepts(value):
    assert pf.is_ytdlp_date(value)


@pytest.mark.parametrize("value", [
    "2026-06-07", "2026067", "202606071", "2026060", "day", "today-2weeks-",
    "yesterday+5months", "+", "2026060a", "now-",
])
def test_the_shapes_it_does_not(value):
    assert not pf.is_ytdlp_date(value)


# --- building the call -----------------------------------------------------------

def _call(**kwargs):
    return pf.podcast_call(
        "/library", "/library/archive.log", "AI/latent space", "",
        "40", "", "https://example.test/latent",
        ytdlp_command=["yt-dlp"], **kwargs)


def test_the_call_starts_with_the_resolved_tool_and_the_output_path():
    call = _call()
    assert call[0] == "yt-dlp"
    assert call[1:3] == ["-o",
                         "/library/AI/latent space/%(upload_date)s "
                         "%(title)s.%(ext)s"]
    assert call[-1] == "https://example.test/latent"
    assert "--dateafter" not in call and "--datebefore" not in call
    assert "--no-warnings" not in call and "--no-quiet" not in call
    assert "--print" in call
    assert f"after_move:{pf.PODCAST_EPISODE_MARKER}%(filepath)s" in call


def test_the_printed_path_is_asked_for_in_utf8():
    # Read back as UTF-8 and stat'ed; in the ANSI code page a title with a
    # curly quote or a fullwidth character names no file and counts 0 B.
    call = _call()
    index = call.index("--encoding")
    assert call[index + 1] == "utf-8"


def test_a_trailing_slash_is_settled_before_the_path_is_built():
    call = pf.podcast_call("/library/", "/library/archive.log", "Misc/", "",
                           "", "", "https://u", ytdlp_command=["yt-dlp"])
    assert call[2] == "/library/Misc/" + pf.PODCAST_DEFAULT_TEMPLATE


def test_an_empty_playlist_end_falls_back_to_the_default():
    call = pf.podcast_call("/library", "a.log", "x", "", "", "", "https://u",
                           ytdlp_command=["yt-dlp"])
    assert call[3:5] == ["--playlist-end", "20"]


def test_unlimited_asks_for_no_playlist_end_at_all():
    call = pf.podcast_call("/library", "a.log", "x", "", "0", "", "https://u",
                           ytdlp_command=["yt-dlp"])
    assert "--playlist-end" not in call


def test_a_date_range_reaches_every_feed():
    call = _call(date_after="20260607", date_before="20260707")
    joined = " ".join(call)
    assert "--dateafter 20260607 --datebefore 20260707" in joined


def test_extra_args_land_between_the_archive_and_the_url():
    call = pf.podcast_call("/library", "a.log", "x", "", "20",
                           "--playlist-reverse --retries 3", "https://u",
                           ytdlp_command=["yt-dlp"])
    assert call[-4:] == ["--playlist-reverse", "--retries", "3", "https://u"]


def test_verbose_asks_for_the_firehose(monkeypatch):
    monkeypatch.setenv("LOG_VERBOSITY", "verbose")
    call = _call()
    assert "--no-quiet" in call and "--verbose" in call


def test_an_unknown_profile_refuses_the_call():
    assert _call(profile="nope") is None
    assert _call(profile="") is not None  # the default, not a refusal


def test_sponsorblock_unset_keeps_the_flags():
    assert "--sponsorblock-remove" in " ".join(_call())
    assert "--sponsorblock-remove" in " ".join(_call(sponsorblock="all"))


def test_sponsorblock_settled_absent_takes_flag_and_value_out():
    call = _call(sponsorblock="")
    assert "--sponsorblock-remove" not in call
    call = pf.podcast_call("/library", "a.log", "x", "", "", "", "https://u",
                           ytdlp_command=["yt-dlp"], profile="youtubeVideo",
                           sponsorblock="")
    assert "--sponsorblock-mark" not in call


def test_the_settled_ffmpeg_is_named_to_the_tool_that_muxes_with_it():
    call = _call(ffmpeg_location="/opt/ffmpeg/bin")
    assert "--ffmpeg-location" in call
    assert call[call.index("--ffmpeg-location") + 1] == "/opt/ffmpeg/bin"


def test_no_location_leaves_yt_dlp_to_find_its_own():
    assert "--ffmpeg-location" not in _call()
    assert "--ffmpeg-location" not in _call(ffmpeg_location="")


def test_a_feed_can_still_name_a_build_of_its_own():
    """yt-dlp keeps the last one it is given, so the row's has to come after."""
    call = pf.podcast_call("/library", "a.log", "x", "", "",
                           "--ffmpeg-location /usr/bin", "https://u",
                           ytdlp_command=["yt-dlp"],
                           ffmpeg_location="/opt/ffmpeg/bin")
    assert call.index("/usr/bin") > call.index("/opt/ffmpeg/bin")


def test_a_feed_s_own_no_sponsorblock_is_a_different_option():
    call = pf.podcast_call("/library", "a.log", "x", "", "",
                           "--no-sponsorblock", "https://u",
                           ytdlp_command=["yt-dlp"], sponsorblock="")
    assert "--no-sponsorblock" in call


def _site_call(extra, **kwargs):
    return pf.podcast_call("/library", "a.log", "x", "", "", extra, "https://u",
                           ytdlp_command=["yt-dlp"], profile="siteVideo", **kwargs)


@pytest.mark.parametrize("extra", [
    "--sponsorblock-remove all", "--sponsorblock-mark=all"])
def test_a_call_asking_for_sponsorblock_reports_where_it_ran(extra):
    for call in (_site_call(extra), _call()):
        asked = call.index("after_move:__sponsorblock__"
                           "%(sponsorblock_chapters&1|0)s%(filepath)s")
        assert call[asked - 1] == "--print"


def test_no_other_row_reports_sponsorblock():
    for call in (_call(sponsorblock=""), _site_call(""),
                 _site_call("--sponsorblock-remove all --no-sponsorblock"),
                 _site_call("--sponsorblock-remove all", sponsorblock="")):
        assert not any(pf.PODCAST_SPONSORBLOCK_MARKER in arg for arg in call)


# --- one line per episode ---------------------------------------------------------

def _episode_line(tmp_path, name, size):
    (tmp_path / name).write_bytes(b"\0" * size)
    return f"{pf.PODCAST_EPISODE_MARKER}{tmp_path / name}"


def test_one_line_per_episode_and_the_counter_behind_it(tmp_path, capsys):
    line = _episode_line(tmp_path, "ep1.opus", 10)
    stream = "\n".join(
        ["[download] noise nobody wants", line, "ERROR: Video unavailable"]) + "\n"
    rc = pf.report_episodes(stream, str(tmp_path / "counter"),
                            str(tmp_path / "manifest"), "AI/latent space")
    out = capsys.readouterr().err
    assert rc == 0
    assert out == ("[   1] ok   AI/latent space | ep1.opus | 10 B\n"
                   "[   2] FAIL AI/latent space | Video unavailable | -\n")
    assert (tmp_path / "counter").read_text() == "2\n"
    assert (tmp_path / "manifest").read_text() == f"{tmp_path / 'ep1.opus'}\n"


def test_the_episode_lines_are_kept_in_the_info_log(tmp_path, capsys):
    from medialib.lib import runlog
    stream = f"{_episode_line(tmp_path, 'ep1.opus', 10)}\nERROR: Video unavailable\n"
    pf.report_episodes(stream, str(tmp_path / "counter"),
                       str(tmp_path / "manifest"), "AI/x")
    capsys.readouterr()
    with open(runlog.info_file(), encoding="utf-8") as handle:
        kept = handle.read()
    assert "[   1] ok   AI/x | ep1.opus | 10 B\n" in kept
    assert "[   2] FAIL AI/x | Video unavailable | -\n" in kept


def test_sponsorblock_s_answers_are_kept_and_none_is_an_episode(
        tmp_path, capsys):
    manifest = str(tmp_path / "feed1")
    assert pf.sponsorblock_answers(manifest) == {}
    pf.report_episodes(
        "__sponsorblock__1/l/1 done.mkv\n__sponsorblock__0/l/failed.mkv\n",
        str(tmp_path / "counter"), manifest, "AI/x")
    assert capsys.readouterr().err == ""
    assert pf.sponsorblock_answers(manifest) == {
        "/l/1 done.mkv": True, "/l/failed.mkv": False}
    assert pf.podcast_download_stats(str(tmp_path)) == (0, 0)
    assert pf.manifest_paths(manifest) == []


def test_the_numbering_carries_on_across_feeds(tmp_path, capsys):
    (tmp_path / "counter").write_text("5\n")
    pf.report_episodes(
        f"{_episode_line(tmp_path, 'e.opus', 10)}\n",
        str(tmp_path / "counter"), str(tmp_path / "manifest"), "AI/x")
    assert capsys.readouterr().err == \
        "[   6] ok   AI/x | e.opus | 10 B\n"


def test_the_counter_read_takes_the_whole_first_line(tmp_path, capsys):
    # read -r n with a single variable takes the whole line: a second line
    # never reaches the arithmetic, neither does a second field - a stale "7 8"
    # is not 7 (the shell's arithmetic would die on it with a syntax error) but
    # a non-number, and a non-number counts from one.
    for stale in ("7\n999\n", "  7\n"):
        (tmp_path / "counter").write_text(stale)
        pf.report_episodes(
            f"{_episode_line(tmp_path, 'e.opus', 10)}\n",
            str(tmp_path / "counter"), str(tmp_path / "manifest"), "AI/x")
        assert capsys.readouterr().err == \
            "[   8] ok   AI/x | e.opus | 10 B\n", stale
        capsys.readouterr()
    (tmp_path / "counter").write_text("7 8\n")
    pf.report_episodes(
        f"{_episode_line(tmp_path, 'e.opus', 10)}\n",
        str(tmp_path / "counter"), str(tmp_path / "manifest"), "AI/x")
    assert capsys.readouterr().err == \
        "[   1] ok   AI/x | e.opus | 10 B\n"


def test_a_vanished_episode_measures_zero(tmp_path, capsys):
    pf.report_episodes(
        f"{pf.PODCAST_EPISODE_MARKER}{tmp_path / 'gone.opus'}\n",
        str(tmp_path / "counter"), str(tmp_path / "manifest"), "AI/x")
    assert capsys.readouterr().err == \
        "[   1] ok   AI/x | gone.opus | 0 B\n"


def test_everything_else_is_kept_rather_than_printed(tmp_path, capsys):
    from medialib.lib.toolcapture import ToolOutput
    output = ToolOutput()
    pf.report_episodes("[download] noise nobody wants\n",
                       str(tmp_path / "counter"), str(tmp_path / "manifest"),
                       "AI/x", output=output)
    assert capsys.readouterr().err == ""
    assert output.lines() == ["[download] noise nobody wants"]


def test_quiet_counts_an_episode_without_printing_it(tmp_path, capsys,
                                                     monkeypatch):
    monkeypatch.setenv("LOG_VERBOSITY", "quiet")
    counter = tmp_path / "counter"
    pf.report_episodes(
        f"{pf.PODCAST_EPISODE_MARKER}{tmp_path / 'gone.opus'}\n",
        str(counter), str(tmp_path / "manifest"), "AI/x")
    assert capsys.readouterr().err == ""
    assert counter.read_text() == "1\n"


def test_a_final_line_without_its_newline_is_not_read(tmp_path, capsys):
    pf.report_episodes(_episode_line(tmp_path, "e.opus", 10),
                       str(tmp_path / "counter"), str(tmp_path / "manifest"),
                       "AI/x")
    assert capsys.readouterr().err == ""
    assert not (tmp_path / "manifest").exists()


def test_the_carriage_return_does_not_reach_the_path(tmp_path, capsys):
    line = _episode_line(tmp_path, "crlf.opus", 4)
    pf.report_episodes(line + "\r\n", str(tmp_path / "counter"),
                       str(tmp_path / "manifest"), "AI/x")
    assert capsys.readouterr().err == \
        "[   1] ok   AI/x | crlf.opus | 4 B\n"
    assert (tmp_path / "manifest").read_text() == f"{tmp_path / 'crlf.opus'}\n"


def test_an_error_without_its_space_keeps_the_prefix(tmp_path, capsys):
    pf.report_episodes("ERROR:Video unavailable\n", str(tmp_path / "counter"),
                       str(tmp_path / "manifest"), "AI/x")
    assert "ERROR:Video unavailable" in capsys.readouterr().err


def test_the_flock_branch_prints_the_same_lines(tmp_path, capsys):
    line = _episode_line(tmp_path, "e.opus", 10)
    pf.report_episodes(line + "\n", str(tmp_path / "counter"),
                       str(tmp_path / "manifest"), "AI/x", have_flock=True)
    assert capsys.readouterr().err == \
        "[   1] ok   AI/x | e.opus | 10 B\n"
    assert (tmp_path / "counter").read_text() == "1\n"


# --- the bot block -----------------------------------------------------------------

BOT_LINE = ("ERROR: [youtube+GetPOT] abc: "
            "Sign in to confirm you\u2019re not a bot. "
            "Use --cookies-from-browser or --cookies for the authentication.")


def test_the_bot_block_stops_the_feed_saying_so(tmp_path, capsys):
    flag = tmp_path / "blocked.youtube"
    line = _episode_line(tmp_path, "ep1.opus", 10)
    stream = BOT_LINE + "\n" + line + "\n"
    rc = pf.report_episodes(stream, str(tmp_path / "counter"),
                            str(tmp_path / "manifest"), "AI/x",
                            block_flag=str(flag), provider="youtube")
    err = capsys.readouterr().err
    assert rc == 0
    assert err.startswith(
        f"[   1] STOP AI/x | {BOT_LINE[len('ERROR: '):]} | -\n")
    assert flag.exists()
    assert "WARNING: youtube answered" in err
    # nothing after the block is read: the episode never made the manifest
    assert not (tmp_path / "manifest").exists()
    assert (tmp_path / "counter").read_text() == "1\n"


@pytest.mark.parametrize("line", [
    "ERROR: [youtube] a: Sign in to confirm you're not a bot.",
    "ERROR: [youtube] a: Sign in to confirm you are not a bot.",
    "ERROR: [youtube] a: sign in to confirm you're not a bot",
])
def test_the_block_is_recognised_however_it_is_worded(line):
    assert pf.is_bot_block(line)


def test_the_age_gate_shares_the_first_fragment_and_not_the_second():
    assert not pf.is_bot_block(
        "ERROR: [youtube] zzz: Sign in to confirm your age. "
        "This video may be inappropriate for some users.")
    assert not pf.is_bot_block("ERROR: some other failure")


def test_the_age_gate_fails_alone_and_the_feed_carries_on(tmp_path, capsys):
    flag = tmp_path / "blocked.youtube"
    line = _episode_line(tmp_path, "ep1.opus", 10)
    stream = ("ERROR: [youtube] zzz: Sign in to confirm your age.\n"
              + line + "\n")
    pf.report_episodes(stream, str(tmp_path / "counter"),
                       str(tmp_path / "manifest"), "AI/x",
                       block_flag=str(flag), provider="youtube")
    out = capsys.readouterr().err
    assert not flag.exists()
    assert "FAIL" in out and "ok" in out


def test_without_a_block_flag_the_block_line_is_just_a_failure(
        tmp_path, capsys):
    line = _episode_line(tmp_path, "ep1.opus", 10)
    stream = BOT_LINE + "\n" + line + "\n"
    pf.report_episodes(stream, str(tmp_path / "counter"),
                       str(tmp_path / "manifest"), "AI/x")
    out = capsys.readouterr().err
    assert "FAIL" in out and "STOP" not in out
    assert (tmp_path / "manifest").exists()  # it carried on


def test_a_flag_that_cannot_be_written_still_stops_the_run(tmp_path,
                                                           capsys):
    stream = BOT_LINE + "\n"
    pf.report_episodes(stream, str(tmp_path / "counter"),
                       str(tmp_path / "manifest"), "AI/x",
                       block_flag=str(tmp_path / "no" / "such" / "dir" / "f"),
                       provider="youtube")
    err = capsys.readouterr().err
    assert "STOP" in err and "WARNING: youtube answered" in err


def test_the_warning_says_what_to_do(capsys):
    pf.podcast_bot_block_warning("youtube")
    err = capsys.readouterr().err
    assert err.splitlines() == [
        'WARNING: youtube answered "Sign in to confirm you are not a bot".',
        "         Every further request would be refused the same way and would only",
        "         confirm the pattern that got this address blocked, so the youtube feeds",
        "         are being stopped here. Feeds from other providers are unaffected.",
        "         What helps: wait, come back from a different address, or pass cookies -",
        "         https://github.com/yt-dlp/yt-dlp/wiki/Extractors#exporting-youtube-cookies",
    ]


# --- the Cloudflare challenge ------------------------------------------------------

CF_LINE = ('ERROR: [generic] Got HTTP Error 403 caused by Cloudflare anti-bot '
           'challenge; try again with  --extractor-args "generic:impersonate"')

CF_NO_DEPENDENCY = (
    'ERROR: [generic] Got HTTP Error 403 caused by Cloudflare anti-bot '
    'challenge; see  https://github.com/yt-dlp/yt-dlp#impersonation  for how '
    'to install the required impersonation dependency, and try again with  '
    '--extractor-args "generic:impersonate"')


@pytest.mark.parametrize("line", [CF_LINE, CF_NO_DEPENDENCY])
def test_the_challenge_is_recognised_with_and_without_the_install_advice(line):
    assert pf.is_cloudflare_challenge(line)


@pytest.mark.parametrize("line", [
    "ERROR: [generic] a: HTTP Error 403: Forbidden",
    "ERROR: [generic] a: Got HTTP Error 403 caused by Cloudflare anti-bot "
    "challenge; try again with  --extractor-args \"example:something\"",
    BOT_LINE,
])
def test_a_line_that_does_not_ask_for_this_argument_is_not_the_challenge(line):
    assert not pf.is_cloudflare_challenge(line)


def test_only_the_line_without_a_target_asks_for_the_dependency():
    assert pf.cloudflare_wants_dependency(CF_NO_DEPENDENCY)
    assert not pf.cloudflare_wants_dependency(CF_LINE)


def test_the_retry_adds_the_argument_before_the_url():
    call = ["yt-dlp", "-x", "https://example.test/feed"]
    assert pf.podcast_impersonate_retry(call) == [
        "yt-dlp", "-x", "--extractor-args", "generic:impersonate",
        "https://example.test/feed"]


def test_a_youtube_extractor_argument_names_another_extractor_and_stays():
    call = pf.podcast_call("/out", "/a.log", "AI", "", "", "",
                           "https://example.test/f",
                           ytdlp_command=["yt-dlp"], profile="youtubeAudio")
    retry = pf.podcast_impersonate_retry(call)
    assert retry is not None
    assert "youtube:player-client=android" in retry
    assert retry[-3:] == ["--extractor-args", "generic:impersonate",
                          "https://example.test/f"]


@pytest.mark.parametrize("extra", [
    "--extractor-args generic:impersonate=safari",
    "--extractor-args=generic:impersonate",
])
def test_a_row_that_already_impersonates_is_not_retried(extra):
    call = pf.podcast_call("/out", "/a.log", "AI", "", "", extra,
                           "https://example.test/f",
                           ytdlp_command=["yt-dlp"], profile="rssAudio")
    assert pf.podcast_impersonate_retry(call) is None


def test_the_dependency_warning_says_what_to_install(capsys):
    pf.podcast_impersonate_dependency_warning()
    err = capsys.readouterr().err
    assert "Cloudflare anti-bot challenge" in err
    assert "generic:impersonate" in err
    assert "https://github.com/yt-dlp/yt-dlp#impersonation" in err


# --- what the run downloaded ----------------------------------------------------------

def test_the_stats_are_read_off_the_disk(tmp_path):
    (tmp_path / "one.opus").write_bytes(b"\0" * 10)
    (tmp_path / "two.opus").write_bytes(b"\0" * 5)
    manifests = tmp_path / "manifests"
    manifests.mkdir()
    (manifests / "feed1").write_text(f"{tmp_path / 'one.opus'}\n")
    (manifests / "feed2").write_text(f"{tmp_path / 'two.opus'}\n")
    assert pf.podcast_download_stats(str(manifests)) == (2, 15)


def test_a_vanished_file_is_still_a_file(tmp_path):
    (tmp_path / "one.opus").write_bytes(b"\0" * 10)
    manifests = tmp_path / "manifests2"
    manifests.mkdir()
    (manifests / "feed1").write_text(
        f"{tmp_path / 'one.opus'}\n{tmp_path / 'gone.opus'}\n")
    assert pf.podcast_download_stats(str(manifests)) == (2, 10)


def test_a_run_that_fetched_nothing_counts_nothing(tmp_path):
    assert pf.podcast_download_stats(str(tmp_path / "neverWritten")) == (0, 0)


def test_dotfiles_and_subdirectories_are_not_manifests(tmp_path):
    (tmp_path / "one.opus").write_bytes(b"\0" * 10)
    manifests = tmp_path / "m"
    manifests.mkdir()
    (manifests / "feed").write_text(f"{tmp_path / 'one.opus'}\n")
    (manifests / ".hidden").write_text(f"{tmp_path / 'one.opus'}\n")
    (manifests / "subdir").mkdir()
    (manifests / "subdir" / "feed").write_text(f"{tmp_path / 'one.opus'}\n")
    assert pf.podcast_download_stats(str(manifests)) == (1, 10)


def test_a_manifest_line_without_its_newline_still_counts(tmp_path):
    (tmp_path / "one.opus").write_bytes(b"\0" * 10)
    manifests = tmp_path / "m"
    manifests.mkdir()
    (manifests / "feed").write_text(str(tmp_path / "one.opus"))  # no \n
    assert pf.podcast_download_stats(str(manifests)) == (1, 10)


def test_the_stats_skip_blank_and_cr_lines(tmp_path):
    (tmp_path / "one.opus").write_bytes(b"\0" * 10)
    manifests = tmp_path / "m"
    manifests.mkdir()
    (manifests / "feed").write_text(f"\r\n{tmp_path / 'one.opus'}\r\n\n")
    assert pf.podcast_download_stats(str(manifests)) == (1, 10)


# --- the table reader -------------------------------------------------------------------

def _read(content, tmp_path, name="table.tsv"):
    table = tmp_path / name
    table.write_text(content)
    err = io.StringIO()
    return pf.read_podcast_table(str(table), err), err


def test_a_well_formed_table_is_accepted(tmp_path):
    (rows, profile, jobs, _ingest, status), _err = _read(
        "# a comment, and the blank line below, are grouping - not rows\n"
        "\n"
        "1\tAI/latent space\t\t40\t\thttps://example.test/latent\n"
        "0\tMisc/paused\t\t\t\thttps://example.test/paused\n"
        "1\tMisc/Some Host\t%(title)s.%(ext)s\t\t--no-sponsorblock"
        "\thttps://example.test/host\n", tmp_path)
    assert status == 0 and profile == "youtubeAudio" and jobs == "1"
    assert len(rows) == 3
    assert pf.split_podcast_row(rows[1]) == \
        ("0", "Misc/paused", "", "", "", "https://example.test/paused")
    assert pf.split_podcast_row(rows[2])[2] == "%(title)s.%(ext)s"
    assert pf.split_podcast_row(rows[2])[4] == "--no-sponsorblock"


def test_a_crlf_row_does_not_carry_the_cr_into_the_url(tmp_path):
    (rows, _profile, _jobs, _ingest, status), _err = _read(
        "1\tAI/crlf\t\t\t\thttps://example.test/crlf\r\n", tmp_path)
    assert status == 0
    assert pf.split_podcast_row(rows[0])[5] == "https://example.test/crlf"


def test_a_table_with_no_trailing_newline_is_read_whole(tmp_path):
    (rows, _profile, _jobs, _ingest, status), _err = _read(VALID_ROW, tmp_path)
    assert status == 0 and rows == [VALID_ROW]


def test_a_missing_table_is_refused(tmp_path):
    err = io.StringIO()
    rows, profile, jobs, _ingest, status = pf.read_podcast_table(
        str(tmp_path / "nope.tsv"), err)
    assert (rows, profile, jobs, _ingest, status) == \
        ([], "youtubeAudio", "", "", 1)
    assert err.getvalue() == f"Podcast table not found: {tmp_path / 'nope.tsv'}\n"


def test_the_refusal_names_every_fault_at_once(tmp_path):
    (rows, _profile, _jobs, _ingest, status), err = _read(
        "1\tAI/ok\t\t\t\thttps://example.test/ok\n"
        "2\tAI/bad-active\t\t\t\thttps://example.test/bad\n"
        "1\tAI/too-few-columns\thttps://example.test/short\n"
        "1\tAI/bad-url\t\t\t\tnot-a-url\n"
        "1\t/absolute\t\t\t\thttps://example.test/abs\n"
        "1\tAI/bad-end\t\tmany\t\thttps://example.test/end\n"
        "1\tAI/all-of-it\t\t0\t\thttps://example.test/all\n",
        tmp_path, "bad.tsv")
    out = err.getvalue()
    assert status == 1
    for fault in ('line 2: active is "2", expected 0 or 1',
                  "line 3: 2 tab(s), expected 5 - the columns are "
                  "active subdir nameTemplate playlistEnd extraArgs url",
                  'line 4: url "not-a-url" is not an http(s) address',
                  'line 5: subdir "/absolute" must stay under the output root',
                  'line 6: playlistEnd is "many", expected a number, '
                  "0 for all of them, or nothing"):
        assert fault in out, fault
    assert "line 7" not in out  # playlistEnd 0 is a valid row
    assert "5 line(s) are malformed" in out
    # the refused rows are still returned as they were read - a row with a
    # field fault is among them, only a wrong tab count drops its row
    assert len(rows) == 6


def test_a_single_line_can_earn_two_faults(tmp_path):
    err = io.StringIO()
    table = tmp_path / "t.tsv"
    table.write_text("1\t/a..b\t\t\t\tnot-a-url\n")
    _rows, _profile, _jobs, _ingest, status = pf.read_podcast_table(str(table), err)
    assert status == 1
    assert 'subdir "/a..b" must stay under the output root' in err.getvalue()
    assert 'url "not-a-url" is not an http(s) address' in err.getvalue()
    assert "2 line(s) are malformed" in err.getvalue()


def test_a_template_that_climbs_out_of_the_root_is_a_fault(tmp_path):
    """The name half of the same path the subdir column is kept inside. Only
    subdir was checked, so this row wrote wherever it liked."""
    (_rows, _profile, _jobs, _ingest, status), err = _read(
        "1\tAI/ok\t../../%(title)s.%(ext)s\t\t\thttps://example.test/a\n",
        tmp_path)
    assert status == 1
    assert ('nameTemplate "../../%(title)s.%(ext)s" must stay under the '
            "output root") in err.getvalue()


def test_an_absolute_template_is_a_fault_too(tmp_path):
    (_rows, _profile, _jobs, _ingest, status), err = _read(
        "1\tAI/ok\t/tmp/%(title)s.%(ext)s\t\t\thttps://example.test/a\n",
        tmp_path)
    assert status == 1
    assert "nameTemplate" in err.getvalue()


def test_a_template_field_with_a_format_spec_is_still_allowed(tmp_path):
    """The check must not cost the column what it is for."""
    (_rows, _profile, _jobs, _ingest, status), err = _read(
        "1\tAI/ok\t%(upload_date>%Y-%m-%d)s %(title)s.%(ext)s\t\t\t"
        "https://example.test/a\n", tmp_path)
    assert status == 0, err.getvalue()


@pytest.mark.parametrize("argument", [
    "-o", "--output", "-P", "--paths", "--exec", "--exec-before-download",
    "--config-location",
])
def test_the_options_a_row_may_not_carry(argument, tmp_path):
    """Four decide where a download is written and would take it out of the
    output root; three run something else, which is not a feed's to ask for."""
    (_rows, _profile, _jobs, _ingest, status), err = _read(
        f"1\tAI/ok\t\t\t{argument} x\thttps://example.test/a\n", tmp_path)
    assert status == 1
    assert f'extraArgs may not carry "{argument}"' in err.getvalue()


def test_the_equals_form_is_the_same_option(tmp_path):
    (_rows, _profile, _jobs, _ingest, status), err = _read(
        "1\tAI/ok\t\t\t--paths=/elsewhere\thttps://example.test/a\n",
        tmp_path)
    assert status == 1
    assert 'may not carry "--paths=/elsewhere"' in err.getvalue()


def test_the_arguments_a_row_is_meant_to_carry_still_pass(tmp_path):
    (_rows, _profile, _jobs, _ingest, status), err = _read(
        "1\tAI/ok\t\t\t--no-sponsorblock --write-subs\t"
        "https://example.test/a\n", tmp_path)
    assert status == 0, err.getvalue()


def test_directives_set_the_profile_and_the_width(tmp_path):
    (rows, profile, jobs, _ingest, status), _err = _read(
        "#!profile rssAudio\n#!jobs 4\n"
        "1\tRSS/a\t\t\t\thttps://example.test/a\n", tmp_path)
    assert (status, profile, jobs) == (0, "rssAudio", "4")
    assert rows == ["1\tRSS/a\t\t\t\thttps://example.test/a"]


def test_a_table_that_says_nothing_about_width_gets_its_profiles_width(tmp_path):
    (_rows, profile, jobs, _ingest, status), _err = _read(
        "#!profile rssAudio\n1\tRSS/a\t\t\t\thttps://example.test/a\n",
        tmp_path)
    assert (status, profile, jobs) == (0, "rssAudio", "10")


def test_a_table_with_no_directive_keeps_the_old_behaviour(tmp_path):
    (_rows, profile, jobs, _ingest, status), _err = _read(
        "1\tYT/a\t\t\t\thttps://example.test/a\n", tmp_path)
    assert (status, profile, jobs) == (0, "youtubeAudio", "1")


def test_a_mistyped_directive_is_a_fault_not_a_comment(tmp_path):
    err = io.StringIO()
    table = tmp_path / "t.tsv"
    table.write_text("#!profil rssAudio\n"
                     "#!profile notAProfile\n"
                     "#!jobs many\n"
                     "1\tRSS/a\t\t\t\thttps://example.test/a\n")
    _rows, _profile, _jobs, _ingest, status = pf.read_podcast_table(str(table), err)
    out = err.getvalue()
    assert status == 1
    assert 'unknown directive "#!profil" - the directives are ' \
        "profile, jobs and ingest" in out
    assert 'unknown profile "notAProfile" - one of: ' in out
    assert 'jobs is "many", expected a positive number' in out


def test_a_directive_with_the_wrong_shape_is_a_fault(tmp_path):
    for line in ("#!profile\n", "#!profile rssAudio extra\n",
                 "#!Profile rssAudio\n", "#!profile \n"):
        err = io.StringIO()
        table = tmp_path / "t.tsv"
        table.write_text(line)
        _rows, _profile, _jobs, _ingest, status = pf.read_podcast_table(str(table), err)
        assert status == 1, line
        assert "#!<name> <value>" in err.getvalue() or \
            'unknown directive "#!Profile"' in err.getvalue(), line


def test_a_table_with_no_ingest_line_reads_an_empty_one(tmp_path):
    (rows, _profile, _jobs, _ingest, status), _err = _read(VALID_ROW + "\n",
                                                           tmp_path)
    assert status == 0 and rows == [VALID_ROW]
    assert _ingest == ""


def test_the_ingest_line_is_the_convert_audio_arguments_of_the_rest_of_it(
        tmp_path):
    """The value is not one token: the arguments carry their own options, and
    what the line names is what the table hands back, not a guess at it."""
    (rows, profile, _jobs, ingest, status), _err = _read(
        "#!profile rssAudio\n"
        "#!ingest -c -b 128 -m\n"
        + VALID_ROW + "\n", tmp_path)
    assert status == 0 and rows == [VALID_ROW]
    assert profile == "rssAudio"
    assert ingest == "-c -b 128 -m"


def test_an_ingest_line_with_no_value_is_a_fault(tmp_path):
    """Bare like the other directives: it is the generic shape fault, and the
    table's arguments stay unset."""
    (rows, _profile, _jobs, _ingest, status), err = _read(
        "#!ingest\n" + VALID_ROW + "\n", tmp_path)
    assert status == 1 and rows == [VALID_ROW] and _ingest == ""
    assert 'line 1: a #! directive reads "#!<name> <value>", ' \
        'not "#!ingest"' in err.getvalue()


def test_an_ingest_line_of_a_profile_that_does_not_convert_is_a_fault(
        tmp_path):
    (rows, _profile, _jobs, _ingest, status), err = _read(
        "#!profile rssVideo\n"
        "#!ingest -c -b 128\n"
        + VALID_ROW + "\n", tmp_path)
    assert status == 1 and _ingest == "-c -b 128"
    assert 'line 2: #!ingest is set, but the profile ' \
        '"rssVideo" is not one that -i converts' in err.getvalue()


def test_an_ingest_line_of_a_profile_that_does_convert_is_not_a_fault(
        tmp_path):
    (rows, _profile, _jobs, ingest, status), err = _read(
        "#!profile rssAudio\n"
        "#!ingest -c\n"
        + VALID_ROW + "\n", tmp_path)
    assert status == 0 and ingest == "-c"
    assert err.getvalue() == ""


def test_a_second_ingest_line_replaces_the_first(tmp_path):
    """A directive repeated is the last one that speaks, the way #!jobs is."""
    (_rows, _profile, _jobs, ingest, status), _err = _read(
        "#!ingest -c\n"
        "#!ingest -c -b 32\n"
        + VALID_ROW + "\n", tmp_path)
    assert status == 0
    assert ingest == "-c -b 32"


# --- rendering the call ------------------------------------------------------------------

def test_posix_quoting_only_where_needed():
    assert pf.render_call(["yt-dlp", "-o", "/a b/c", "--verbose"], "linux") == \
        "yt-dlp -o '/a b/c' --verbose"


def test_posix_quoting_escapes_a_quote():
    assert pf.quote_posix("it's") == "'it'\\''s'"
    assert pf.quote_posix("-o") == "-o"
    assert pf.quote_posix("") == "''"


def test_powershell_doubles_an_inner_quote():
    assert pf.quote_powershell("it's") == "'it''s'"
    # a backslash is safe for PowerShell, where it would be work for POSIX
    assert pf.quote_powershell("a\\b") == "a\\b"
    assert pf.quote_posix("a\\b") == "'a\\b'"


def test_powershell_needs_the_call_operator_for_a_path():
    assert pf.render_call(["./yt-dlp.exe", "-o", "D:/a b/c"], "windows") == \
        "& ./yt-dlp.exe -o 'D:/a b/c'"


def test_powershell_without_a_path_needs_no_operator():
    assert pf.render_call(["yt-dlp.exe", "-o", "D:/x"], "windows") == \
        "yt-dlp.exe -o D:/x"


def test_a_backslash_path_earns_the_operator_too():
    assert pf.render_call(["C:\\x\\yt-dlp.exe"], "windows") == \
        "& C:\\x\\yt-dlp.exe"


def test_an_empty_argv_renders_to_nothing():
    assert pf.render_call([], "linux") == ""
    assert pf.render_call([], "windows") == ""


# --- the tables the repository is responsible for ------------------------------
# They are data, and data is where a typo hides. EVERY table the repository is
# responsible for, not one named table: they are edited by hand and by the
# importer, and a check of only the first would be quietest about the ones nobody
# looks at. Responsibility is git's to decide: a table the repository's own
# .gitignore keeps out - the local ones in data/podcasts/ are one machine's
# library, not code - cannot fail the suite of a checkout that does not own it,
# and the ytdlp command checks it the day it reads it. The sample beside the
# package is always there, and a fault in it would be copied into every table
# made from it.

_REPO = str(blackbox.REPO)
_SAMPLE = os.path.join(commands.config_dir(), "podcasts.example.tsv")


def _git_ignored(path: str, root: str) -> bool:
    """Whether the repository at ``root`` keeps this file out by its own rules.

    git's answer, asked at the repository's root. A path no repository keeps
    out is not ignored: a checkout that is not one has nothing to keep it out.
    """
    try:
        return subprocess.run(["git", "-C", root, "check-ignore", "-q",
                               path]).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _checked_tables():
    found = [_SAMPLE]
    for pattern in (os.path.join(_REPO, "data", "podcasts", "*.tsv"),
                    os.path.join(_REPO, "*.tsv")):
        found += sorted(glob.glob(pattern))
    return [p for p in found
            if os.path.isfile(p) and not _git_ignored(p, _REPO)]


def test_the_sample_table_ships_with_the_repository():
    assert os.path.isfile(_SAMPLE)


@pytest.mark.parametrize("table", _checked_tables(),
                         ids=lambda p: os.path.basename(p))
def test_a_table_in_this_checkout_is_valid(table):
    faults = io.StringIO()
    _rows, _profile, _jobs, _ingest, status = pf.read_podcast_table(table,
                                                                   stderr=faults)
    assert status == 0, faults.getvalue()


def test_gitignored_tables_are_kept_out_of_the_check(tmp_path):
    """The rule the local tables once broke: what the repository's own
    .gitignore keeps out is one machine's library, and the suite checks what
    the repository is responsible for - so a table the checkout ignores
    cannot fail the suite of a checkout that does not own it."""
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / ".gitignore").write_text("data/\n", encoding="utf-8")
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "ignored.tsv").write_text("", encoding="utf-8")
    (tmp_path / "kept.tsv").write_text("", encoding="utf-8")
    assert _git_ignored(str(tmp_path / "data" / "ignored.tsv"), str(tmp_path))
    assert not _git_ignored(str(tmp_path / "kept.tsv"), str(tmp_path))


def test_no_captions_are_asked_for_unless_transcripts_are_wanted():
    assert "--write-auto-subs" not in _call()


def test_the_captions_come_before_the_rows_own_arguments():
    """So a feed whose captions are no use can still say --no-write-subs."""
    call = pf.podcast_call("/library", "a.log", "x", "", "", "--no-write-subs",
                           "https://u", ytdlp_command=["yt-dlp"],
                           profile="youtubeAudio", transcripts=("de", "en"))
    assert call.index("--write-auto-subs") < call.index("--no-write-subs")
    assert call[call.index("--sub-langs") + 1] == "de.*-orig,en.*"


def test_measured_bytes_stand_for_episodes_renamed_since(tmp_path):
    """The library copy renames episodes during the run; what they weighed
    when they arrived is what the figures say."""
    (tmp_path / "one.opus").write_bytes(b"\0" * 10)
    manifests = tmp_path / "m3"
    manifests.mkdir()
    (manifests / "feed1").write_text(f"{tmp_path / 'one.opus'}\n")
    pf.record_manifest_bytes(str(manifests / "feed1"))
    (tmp_path / "one.opus").rename(tmp_path / "renamed.opus")
    assert pf.podcast_download_stats(str(manifests)) == (1, 10)


def test_a_temp_dir_moves_the_output_root_to_the_home_path():
    # yt-dlp joins the temp path onto the output template, and an absolute
    # template would drop it: the root goes to home: and the template stays
    # relative.
    call = _call(temp_dir="/dev/shm/run/download.x")
    assert call[1:7] == ["-P", "home:/library/AI/latent space",
                         "-P", "temp:/dev/shm/run/download.x",
                         "-o", pf.PODCAST_DEFAULT_TEMPLATE]
    assert call.count("-o") == 1


def test_no_temp_dir_keeps_the_whole_path_in_the_template():
    assert "-P" not in _call()
