"""`ytdlp` as a process: the argv each feed's call ends up with, the tidy-up `-c`
does afterwards, and the SponsorBlock probe.

`yt-dlp` is a stub that records the argv it was handed, one argument per line, one
file per call. That is what makes the interesting assertions possible with no
network: the point of this wrapper is WHICH ARGUMENTS a feed's call ends up with,
and an argument list surviving intact - a folder with a space in it arriving as one
argument rather than two - is not something a dry run's printed line can prove.

The call style is pinned to `linux` rather than detected, so the assertions can
spell out the paths they expect; the translation for a Windows host is
`tests/lib/test_podcastfeeds.py`'s business.
"""

from __future__ import annotations

import os
import re
import signal
import time

import pytest

from tests import blackbox

pytestmark = pytest.mark.stubbed

# One episode per call in the folder the output template names, sized so the byte
# total is assertable; the finished path on stdout behind the marker, the way
# yt-dlp answers `--print`; noise a feed that succeeds keeps to itself; and a
# failure for one URL on purpose, so "one feed's failure is not the run's" can be
# checked, with what it says about why.
_STUB = r"""
n=$(( $(ls "$CALL_LOG" | wc -l) + 1 ))
printf '%s\n' "$@" > "$CALL_LOG/call$n"
marker=""; outTemplate=""; prev=""
for a in "$@"; do
    [[ "$prev" == "--print" ]] && marker="${a#after_move:}"
    [[ "$prev" == "-o" ]] && outTemplate="$a"
    [[ "$prev" == "-P" && "$a" == home:* ]] && home="${a#home:}"
    prev="$a"
done
[[ -n "$home" ]] && outTemplate="$home/$outTemplate"
marker="${marker%\%(filepath)s}"
for a in "$@"; do
    if [[ "$a" == *"/fails" ]]; then
        printf '[debug] Request Headers: every one of them\n'
        printf 'WARNING: the feed moved somewhere else\n'
        exit 1
    fi
done
if [[ -n "$marker" && -n "$outTemplate" ]]; then
    episode="${outTemplate%/*}/episode$n.opus"
    mkdir -p "${episode%/*}"
    printf '%*s' "$((100 * n))" '' > "$episode"
    printf '%s%s\n' "$marker" "$episode"
fi
printf '[download] noise nobody needs to see\n'
exit 0
"""

# The wall-clock window each call was inside, so overlap is a fact rather than a
# hope.
_STUB_OVERLAP = r"""
marker=""; outTemplate=""; prev=""
for a in "$@"; do
    [[ "$prev" == "--print" ]] && marker="${a#after_move:}"
    [[ "$prev" == "-o" ]] && outTemplate="$a"
    [[ "$prev" == "-P" && "$a" == home:* ]] && home="${a#home:}"
    prev="$a"
done
[[ -n "$home" ]] && outTemplate="$home/$outTemplate"
marker="${marker%\%(filepath)s}"
label="${outTemplate#"$LIBRARY/"}"; label="${label%%/*}"
printf '%s start %s\n' "$label" "$(date +%s%N)" >> "$OVERLAP_LOG"
sleep 1
printf '%s end %s\n' "$label" "$(date +%s%N)" >> "$OVERLAP_LOG"
episode="${outTemplate%/*}/e.opus"
mkdir -p "${episode%/*}"; printf 'x' > "$episode"
printf '%s%s\n' "$marker" "$episode"
exit 0
"""

_STUB_SLOW = r"""
marker=""; outTemplate=""; prev=""
for a in "$@"; do
    [[ "$prev" == "--print" ]] && marker="${a#after_move:}"
    [[ "$prev" == "-o" ]] && outTemplate="$a"
    [[ "$prev" == "-P" && "$a" == home:* ]] && home="${a#home:}"
    prev="$a"
done
[[ -n "$home" ]] && outTemplate="$home/$outTemplate"
marker="${marker%\%(filepath)s}"
episode="${outTemplate%/*}/e.opus"
mkdir -p "${episode%/*}"; printf 'x' > "$episode"
printf '%s%s\n' "$marker" "$episode"
sleep 1
exit 0
"""

# The real bot-block message, curly apostrophe and plugin-tagged extractor
# included, then the refusals that would follow for every remaining episode -
# because -i, which every feed needs so one dead episode does not end a feed,
# makes yt-dlp walk into the refusal once per episode instead of stopping.
_STUB_BLOCKED = r"""
marker=""; outTemplate=""; prev=""
for a in "$@"; do
    [[ "$prev" == "--print" ]] && marker="${a#after_move:}"
    [[ "$prev" == "-o" ]] && outTemplate="$a"
    [[ "$prev" == "-P" && "$a" == home:* ]] && home="${a#home:}"
    prev="$a"
done
[[ -n "$home" ]] && outTemplate="$home/$outTemplate"
marker="${marker%\%(filepath)s}"
label="${outTemplate%/*}"
printf '%s\n' "${label##*/}" >> "$RAN_LOG"
case "$label" in
*blocked*)
    printf 'ERROR: [youtube+GetPOT] a: Sign in to confirm you\xe2\x80\x99re not a bot.'  >&2
    printf ' Use --cookies-from-browser or --cookies for the authentication.\n' >&2
    for i in 1 2 3 4 5 6 7 8; do
        printf 'ERROR: [youtube] x%s: Sign in to confirm you\xe2\x80\x99re not a bot.\n' "$i" >&2
        sleep 0.2
    done
    ;;
*)
    episode="$label/e.opus"
    mkdir -p "$label"; printf 'x' > "$episode"
    printf '%s%s\n' "$marker" "$episode"
    ;;
esac
exit 0
"""

# The Cloudflare 403, which names its own way out: the feed whose folder says so
# is refused until the argument yt-dlp asked for is in the call. DEP_CLAUSE is
# the sentence yt-dlp adds when it has no impersonation target to offer at all.
_STUB_CLOUDFLARE = r"""
n=$(( $(ls "$CALL_LOG" | wc -l) + 1 ))
printf '%s\n' "$@" > "$CALL_LOG/call$n"
marker=""; outTemplate=""; impersonate=0; prev=""
for a in "$@"; do
    [[ "$prev" == "--extractor-args" && "$a" == "generic:impersonate" ]] && impersonate=1
    [[ "$prev" == "--print" ]] && marker="${a#after_move:}"
    [[ "$prev" == "-o" ]] && outTemplate="$a"
    [[ "$prev" == "-P" && "$a" == home:* ]] && home="${a#home:}"
    prev="$a"
done
[[ -n "$home" ]] && outTemplate="$home/$outTemplate"
marker="${marker%\%(filepath)s}"
label="${outTemplate%/*}"
if [[ "$label" == *cloudflare* && "$impersonate" == 0 ]]; then
    printf 'ERROR: [generic] Got HTTP Error 403 caused by Cloudflare anti-bot' >&2
    printf ' challenge; %s' "${DEP_CLAUSE:-}" >&2
    printf 'try again with  --extractor-args "generic:impersonate"\n' >&2
    exit 1
fi
episode="$label/e.opus"
mkdir -p "$label"; printf 'x' > "$episode"
printf '%s%s\n' "$marker" "$episode"
exit 0
"""

_DEP_CLAUSE = ("see  https://github.com/yt-dlp/yt-dlp#impersonation  for how to "
               "install the required impersonation dependency, and ")

# Exactly what yt-dlp leaves beside an episode: the thumbnail it embedded, the
# description and metadata sidecar the video profile asks for, a converted
# subtitle carrying its language between the stem and the extension, and the
# .part of a fragment it never finished. The episode's extension comes from the
# format the call asks for, so one stub serves an audio and a video table.
_STUB_LEFTOVERS = r"""
n=$(( $(ls "$CALL_LOG" | wc -l) + 1 ))
printf '%s\n' "$@" > "$CALL_LOG/call$n"
marker=""; outTemplate=""; video=0; prev=""
for a in "$@"; do
    [[ "$prev" == "--print" ]] && marker="${a#after_move:}"
    [[ "$prev" == "-o" ]] && outTemplate="$a"
    [[ "$prev" == "-P" && "$a" == home:* ]] && home="${a#home:}"
    [[ "$a" == "--merge-output-format" ]] && video=1
    prev="$a"
done
[[ -n "$home" ]] && outTemplate="$home/$outTemplate"
marker="${marker%\%(filepath)s}"
folder="${outTemplate%/*}"
mkdir -p "$folder"
if (( video )); then episode="$folder/episode$n.MP4"
else episode="$folder/episode$n.opus"; fi
stem="${episode%.*}"
printf '%*s' 100 '' > "$episode"
printf 'thumbnail\n'   > "$stem.jpg"
printf 'description\n' > "$stem.description"
printf '{"id":"x"}\n'  > "$stem.info.json"
printf 'subtitle\n'    > "$stem.en.srt"
printf 'half a fragment\n' > "$folder/episode$n.f251.part"
printf '%s%s\n' "$marker" "$episode"
exit 0
"""

# `--help` is the probe's question, and answering it must not leave a call behind:
# the counts below are one per feed. SB_HELP=0 names no flags, 1 names them in a
# page that fits in a pipe, "big" in one that does not.
# A yt-dlp whose version is a file the "pipx" beside it rewrites: that is what
# makes "the run upgraded it" an observable fact rather than a claim about the
# network. --version and --help answer before the call log, so the two probes
# do not count as feed calls.
_STUB_NIGHTLY = r"""
if [[ "${1:-}" == "--version" ]]; then cat "$VERSION_FILE"; exit 0; fi
if [[ "${1:-}" == "--help" ]]; then printf '  --sponsorblock-remove CATEGORIES\n'; exit 0; fi
""" + _STUB

_STUB_PIPX = r"""
printf '%s\n' "$@" > "$PIPX_LOG"
[[ "${PIPX_FAILS:-0}" != 0 ]] && { printf 'could not reach the index\n'; exit 1; }
printf '%s\n' "$NEW_VERSION" > "$VERSION_FILE"
printf 'upgraded package yt-dlp-nightly\n'
exit 0
"""

_STUB_SPONSORBLOCK = r"""
if [[ "${1:-}" == "--help" ]]; then
    if [[ "${SB_HELP:-0}" != 0 ]]; then
        printf '  --sponsorblock-chapter-title TEXT\n'
        printf '  --sponsorblock-mark MARKS\n'
        printf '  --sponsorblock-remove CATEGORIES\n'
        if [[ "${SB_HELP}" == big ]]; then
            for i in $(seq 1 20000); do
                printf '  --option-%s VALUE  what option %s does\n' "$i" "$i"
            done
        fi
    fi
    exit 0
fi
n=$(( $(ls "$CALL_LOG" | wc -l) + 1 ))
printf '%s\n' "$@" > "$CALL_LOG/call$n"
marker=""; outTemplate=""; prev=""
for a in "$@"; do
    [[ "$prev" == "--print" ]] && marker="${a#after_move:}"
    [[ "$prev" == "-o" ]] && outTemplate="$a"
    [[ "$prev" == "-P" && "$a" == home:* ]] && home="${a#home:}"
    prev="$a"
done
[[ -n "$home" ]] && outTemplate="$home/$outTemplate"
marker="${marker%\%(filepath)s}"
episode="${outTemplate%/*}/episode$n.opus"
mkdir -p "${episode%/*}"
printf '%*s' 100 '' > "$episode"
printf '%s%s\n' "$marker" "$episode"
exit 0
"""

_MKVMERGE = r"""
target=""; prev=""
for a in "$@"; do [[ "$prev" == "-o" ]] && target="$a"; prev="$a"; done
[[ -n "$target" ]] && printf 'matroska\n' > "$target"
printf '%s\n' "$*" >> "$MKV_LOG"
exit 0
"""

_MKVPROPEDIT = r"""
printf '%s\n' "$*" >> "$ATTACH_LOG"
exit 0
"""

# A cygpath that records what it was asked and answers with a recognisable
# conversion.
_CYGPATH_STUB = r"""
printf '%s\n' "$@" >> "$CYGPATH_LOG"
printf 'Z:/native%s\n' "${@: -1}"
"""

_TABLE = (
    "# a comment\n\n"
    "1\tAI/latent space\t\t40\t\thttps://example.test/latent\n"
    "0\tMisc/paused\t\t\t\thttps://example.test/paused\n"
    "1\tMisc/Some Host\t%(title)s.%(ext)s\t\t\thttps://example.test/host\n"
    "1\tMisc/broken\t\t\t\thttps://example.test/fails\n"
)


def _table(path, *rows, profile=""):
    text = ("#!profile %s\n" % profile) if profile else ""
    path.write_text(text + "".join(rows))
    return path


def _feed(active, folder, url, template="", days=""):
    return "%s\t%s\t%s\t%s\t\t%s\n" % (active, folder, template, days, url)


@pytest.fixture
def ytdlp(sandbox, tmp_path):
    """The stub, its call log, and a run pinned to the linux call style."""
    calls = tmp_path / "calls"
    calls.mkdir()
    # A pair, and one that answers -version: the run walks its ladder past a
    # build that will not say what it is, and past the sandbox is the host's own.
    sandbox.with_tool("ffmpeg", 'echo "ffmpeg version 7.1 stub"')
    sandbox.with_tool("ffprobe", ":")
    sandbox.with_tool("yt-dlp", _STUB)

    environment = dict(os.environ, CALL_LOG=str(calls), YTDLP="yt-dlp")

    def run(*args, expect=0, env=None, **kwargs):
        # sandbox.env read now, not captured: a fixture that adds to it - the
        # tidy-up adds two log paths - would otherwise be handing them to nobody.
        done = sandbox.run("ytdlp", "-s", "linux", *args,
                           env=env or sandbox.env, **kwargs)
        assert done.returncode == expect, done.stdout + done.stderr
        return done.stdout + done.stderr

    def argv(number=1):
        return (calls / ("call%d" % number)).read_text().splitlines()

    def clear():
        for call in calls.glob("call*"):
            call.unlink()

    sandbox.calls = calls
    sandbox.env = environment
    sandbox.ytdlp = run
    sandbox.argv = argv
    sandbox.clear = clear
    sandbox.table = _table(tmp_path / "podcasts.tsv", _TABLE)
    sandbox.library = tmp_path / "library"
    return sandbox


def _option(argv, flag):
    """The value that follows ``flag`` in a recorded argv, or None."""
    for index, argument in enumerate(argv[:-1]):
        if argument == flag:
            return argv[index + 1]
    return None


def _paths(argv):
    """Each ``-P <kind>:<path>`` of a recorded argv, by kind."""
    found = {}
    for index, argument in enumerate(argv[:-1]):
        if argument == "-P":
            kind, _, path = argv[index + 1].partition(":")
            found[kind] = path
    return found


def _output(argv):
    """Where a recorded call writes its episode: the -o template, under the
    home path when one is given."""
    template = _option(argv, "-o") or ""
    home = _paths(argv).get("home")
    return f"{home}/{template}" if home else template


class TestARunOverATable:
    """One call per ACTIVE feed, and one feed's failure is not the run's."""

    @pytest.fixture
    def run(self, ytdlp):
        log = ytdlp.ytdlp("-t", ytdlp.table, ytdlp.library,
                          ytdlp.library / "archive.log", expect=1)
        return ytdlp, log

    def test_a_run_whose_feed_failed_exits_non_zero(self, run):
        ytdlp, log = run
        assert "Misc/broken" in log, log

    def test_one_call_per_active_feed_and_the_paused_one_is_reported(self, run):
        ytdlp, log = run
        assert len(list(ytdlp.calls.glob("call*"))) == 3
        assert "Skipped 1 inactive feed" in log, log

    def test_the_closing_count_is_of_episodes_and_not_of_feeds(self, run):
        """Two feeds produced an episode and the third failed, so it is two files
        and their exact size - not the three feeds it walked."""
        _, log = run
        found = re.search(
            r"Downloaded (\d+) file\(s\), ([^,]+), in (\d+:\d{2}:\d{2})", log)
        assert found, log
        assert found.group(1) == "2"
        assert found.group(2) == "300 B"

    def test_an_episode_is_one_numbered_line(self, run):
        """Count, outcome, podcast, episode, size."""
        _, log = run
        assert re.search(
            r"\[\s*1\]\s+ok\s+AI/latent space \| episode1\.opus \| 100 B", log), \
            log

    def test_the_numbering_runs_across_the_session_and_not_per_feed(self, run):
        _, log = run
        assert re.search(r"\[\s*2\]\s+ok\s+Misc/Some Host", log), log

    def test_the_downloaders_own_output_is_silenced(self, run):
        _, log = run
        assert "noise nobody needs to see" not in log

    def test_a_failed_feed_says_why_in_the_downloaders_words(self, run):
        _, log = run
        assert "ERROR: Misc/broken: yt-dlp exited with status 1" in log, log
        assert "    | WARNING: the feed moved somewhere else" in log, log

    def test_the_manifests_are_not_left_in_the_library(self, run):
        """They are the run's own bookkeeping, not something to leave beside the
        episodes."""
        ytdlp, _ = run
        assert list(ytdlp.library.rglob("podcastManifest*")) == []

    def test_verbose_asks_the_downloader_for_more(self, ytdlp):
        ytdlp.ytdlp("-v", "-t", ytdlp.table, "-m", "latent",
                    ytdlp.library, ytdlp.library / "archive.log")
        call = (ytdlp.calls / "call1").read_text().splitlines()
        assert "--verbose" in call and "--no-quiet" in call

    def test_but_a_feed_that_succeeds_still_keeps_it_to_itself(self, ytdlp):
        log = ytdlp.ytdlp("-v", "-t", ytdlp.table, "-m", "latent",
                          ytdlp.library, ytdlp.library / "archive.log")
        assert "noise nobody needs to see" not in log

    def test_a_failed_feeds_replay_leaves_out_the_debug_lines(self, ytdlp):
        log = ytdlp.ytdlp("-v", "-t", ytdlp.table, ytdlp.library,
                          ytdlp.library / "archive.log", expect=1)
        assert "    | WARNING: the feed moved somewhere else" in log, log
        assert "Request Headers" not in log, log

    def test_quiet_prints_the_failure_but_not_the_episodes(self, ytdlp):
        log = ytdlp.ytdlp("-q", "-t", ytdlp.table, ytdlp.library,
                          ytdlp.library / "archive.log", expect=1)
        assert "ERROR: Misc/broken: yt-dlp exited with status 1" in log, log
        assert " ok " not in log, log


class TestTheCallARealRunSays:
    """-p prints a feed's call and runs nothing. Under -v a real run says it
    too, one line per feed - the RESOLVED call, down to the feed's own url -
    and only under -v: the call is how an ordinary feed is handled, not a
    result the run reports at every verbosity."""

    def test_under_v_a_real_run_says_the_call_it_runs(self, ytdlp):
        log = ytdlp.ytdlp("-v", "-t", ytdlp.table, "-m", "latent",
                          ytdlp.library, ytdlp.library / "archive.log")
        # The feed named, then the invocation it runs, on one line to the
        # feed's own url.
        assert re.search(r"AI/latent space: yt-dlp .*example\.test/latent",
                         log), log
        # And it ran it: the stub recorded the call.
        assert len(list(ytdlp.calls.glob("call*"))) == 1

    def test_without_v_the_call_it_runs_is_not_said(self, ytdlp):
        log = ytdlp.ytdlp("-t", ytdlp.table, "-m", "latent",
                          ytdlp.library, ytdlp.library / "archive.log")
        # The run happened - the stub recorded the call - but the resolved
        # call is not among what it said.
        assert len(list(ytdlp.calls.glob("call*"))) == 1
        assert re.search(r"AI/latent space: yt-dlp", log) is None, log


class TestTheArgvAFeedIsCalledWith:
    """Argument by argument, because a folder with a space in it has to arrive as
    ONE argument - which is the thing a hand-written command line gets wrong."""

    @pytest.fixture
    def run(self, ytdlp):
        ytdlp.ytdlp("-t", ytdlp.table, ytdlp.library,
                    ytdlp.library / "archive.log", expect=1)
        return ytdlp

    def test_the_output_template_arrives_as_one_argument(self, run):
        assert _output(run.argv(1)) == str(
            run.library / "AI/latent space/%(upload_date)s %(title)s.%(ext)s")

    def test_the_pieces_are_written_in_the_run_s_scratch(self, run):
        # The test scratch base is a named ramScratchBase, which is trusted
        # to be a RAM disk; the directory is gone once the feed is done.
        temp = _paths(run.argv(1))["temp"]
        assert temp.startswith(os.environ["ramScratchBase"])
        assert not os.path.exists(temp)

    def test_the_url_is_the_last_argument(self, run):
        assert run.argv(1)[-1] == "https://example.test/latent"

    def test_the_archive_file_is_passed_through(self, run):
        assert "--download-archive" in run.argv(1)

    def test_no_date_argument_means_no_date_filter(self, run):
        assert "--dateafter" not in run.argv(1)

    def test_the_output_root_is_created(self, run):
        assert run.library.is_dir()

    def test_a_feeds_own_name_template_is_not_the_default(self, run):
        assert _output(run.argv(2)) == str(
            run.library / "Misc/Some Host/%(title)s.%(ext)s")


class TestTheDateRange:
    def test_a_range_becomes_dateafter_and_datebefore(self, ytdlp):
        ytdlp.ytdlp("-t", ytdlp.table, "-m", "latent", ytdlp.library,
                    ytdlp.library / "archive.log", "20260607..20260707")
        argv = ytdlp.argv(1)
        assert _option(argv, "--dateafter") == "20260607"
        assert _option(argv, "--datebefore") == "20260707"

    def test_a_date_that_is_not_one_is_refused_before_anything_runs(self, ytdlp):
        ytdlp.ytdlp("-t", ytdlp.table, ytdlp.library,
                    ytdlp.library / "archive.log", "last tuesday", expect=2)
        assert list(ytdlp.calls.glob("call*")) == []


class TestTheArchiveFile:
    """Where the run's record of what has already been fetched is read from and
    written to: a bare NAME is the script directory's logs/ folder, and a name
    carrying a path is taken as given - both halves the same answer, so the
    archive a run leaves is the one the next run finds."""

    def test_a_bare_name_is_kept_in_the_script_directory_logs(self, ytdlp,
                                                               tmp_path):
        script = tmp_path / "script"
        ytdlp.ytdlp("-t", ytdlp.table, "-m", "latent", ytdlp.library,
                    "archive.log",
                    env=dict(ytdlp.env, CLI_SCRIPT_DIR=str(script)))
        assert _option(ytdlp.argv(1), "--download-archive") == str(
            script / "logs" / "archive.log")
        assert (script / "logs").is_dir()

    def test_a_name_with_a_path_in_it_is_taken_as_given(self, ytdlp, tmp_path):
        archive = tmp_path / "somewhere" / "archive.log"
        ytdlp.ytdlp("-t", ytdlp.table, "-m", "latent", ytdlp.library, archive)
        assert _option(ytdlp.argv(1), "--download-archive") == str(archive)


class TestTheConsolidation:
    """`-l` merges the archives it is given into the first one, and every one of
    them must be an archive. A folder that happens to end in .log is not one,
    and is refused rather than merged - whatever position it is given in."""

    def _run(self, ytdlp, *paths):
        # Not the fixture's ytdlp() call: that prefixes -s linux, and -l answers
        # to no other flag at all. The consolidation is reached before any tool.
        return ytdlp.run("ytdlp", "-l", *[str(p) for p in paths],
                         env=ytdlp.env)

    def test_a_folder_among_the_archives_is_not_merged(self, ytdlp, tmp_path):
        first = tmp_path / "a.log"
        first.write_text("ep-1\n", encoding="utf-8")
        folder = tmp_path / "b.log"
        folder.mkdir()
        done = self._run(ytdlp, first, folder)
        assert done.returncode == 1, done.stdout + done.stderr
        assert "No such file" in done.stderr
        assert first.read_text(encoding="utf-8") == "ep-1\n"

    def test_a_folder_in_the_target_position_is_refused(self, ytdlp, tmp_path):
        target = tmp_path / "out.log"
        target.mkdir()
        other = tmp_path / "c.log"
        other.write_text("ep-1\n", encoding="utf-8")
        done = self._run(ytdlp, target, other)
        assert done.returncode == 1, done.stdout + done.stderr
        assert "Not a file" in done.stderr


class TestTheFlags:
    def test_all_fetches_the_paused_feed_too(self, ytdlp):
        ytdlp.ytdlp("-t", ytdlp.table, "-a", "-m", "paused", ytdlp.library,
                    ytdlp.library / "archive.log")
        assert len(list(ytdlp.calls.glob("call*"))) == 1

    def test_a_dry_run_runs_nothing_and_prints_the_whole_call(self, ytdlp):
        log = ytdlp.ytdlp("-t", ytdlp.table, "-p", ytdlp.library,
                          ytdlp.library / "archive.log")
        assert list(ytdlp.calls.glob("call*")) == []
        assert "--sponsorblock-remove all" in log

    @pytest.mark.parametrize("system", ["windows", "linux"])
    def test_a_dry_run_renders_either_systems_call_from_one_table(self, ytdlp,
                                                                 system):
        """Which is what makes one table serve both machines, so it is checked
        rather than assumed."""
        log = ytdlp.ytdlp("-t", ytdlp.table, "-p", "-s", system, "-m", "latent",
                          ytdlp.library, ytdlp.library / "archive.log")
        assert re.search(r"'[^']*AI/latent space[^']*'", log), log

    def test_a_missing_table_is_refused(self, ytdlp, tmp_path):
        ytdlp.ytdlp("-t", tmp_path / "nope.tsv", ytdlp.library,
                    ytdlp.library / "archive.log", expect=2)


class TestTheWindowsCallStyle:
    """Every path a Windows host's yt-dlp is handed is the CONVERSION cygpath
    prints, and not the location of cygpath itself."""

    @pytest.fixture
    def converted(self, ytdlp, tmp_path):
        """A cygpath that answers, and records what it was asked."""
        asked = tmp_path / "cygpathCalls"
        ytdlp.with_tool("cygpath", _CYGPATH_STUB)
        log = ytdlp.ytdlp("-t", ytdlp.table, "-p", "-s", "windows", "-m",
                          "latent", ytdlp.library,
                          ytdlp.library / "archive.log",
                          env=dict(ytdlp.env, CYGPATH_LOG=str(asked)))
        return ytdlp, log, asked

    def test_the_conversion_is_what_the_call_carries(self, converted):
        _, log, _ = converted
        assert "Z:/native" in log, log

    def test_and_not_the_tools_own_path(self, converted):
        ytdlp, log, _ = converted
        assert str(ytdlp.bin / "cygpath") not in log, log

    def test_the_output_root_and_the_archive_are_both_converted(self, converted):
        ytdlp, log, _ = converted
        assert "Z:/native%s/AI/latent space" % ytdlp.library in log, log
        assert "Z:/native%s/archive.log" % ytdlp.library in log, log

    def test_each_path_is_asked_about_as_itself(self, converted):
        """``-m --`` and the path last: a conversion asked for with other flags
        is a different answer."""
        ytdlp, _, asked = converted
        calls = asked.read_text().splitlines()
        assert calls[:3] == ["-m", "--", str(ytdlp.library)], calls
        assert str(ytdlp.library / "archive.log") in calls, calls

    def test_without_cygpath_the_manual_shapes_stand(self, ytdlp):
        """No cygpath on the host, so the path is the one native_path works
        out for itself."""
        log = ytdlp.ytdlp("-t", ytdlp.table, "-p", "-s", "windows", "-m",
                          "latent", ytdlp.library,
                          ytdlp.library / "archive.log")
        assert "%s/AI/latent space" % ytdlp.library in log, log


class TestTheFfmpegTheDownloadsMuxThrough:
    """Every profile has yt-dlp doing ffmpeg work - extracting the audio,
    merging into mkv, embedding the thumbnail - and yt-dlp searches PATH for
    that ffmpeg itself, so the run has to name the one it settled on."""

    def test_the_settled_pair_is_named_in_every_call(self, ytdlp):
        ytdlp.ytdlp("-t", ytdlp.table, "-m", "latent", ytdlp.library,
                    ytdlp.library / "archive.log")
        assert _option(ytdlp.argv(1), "--ffmpeg-location") == str(ytdlp.bin)

    def test_the_summary_names_the_build_and_not_the_runs_symlink_to_it(self, ytdlp):
        log = ytdlp.ytdlp("-t", ytdlp.table, "-m", "latent", ytdlp.library,
                          ytdlp.library / "archive.log")
        assert "ffmpeg: %s/ffmpeg (7.1)" % ytdlp.bin in log, log

    def test_a_build_with_no_ffprobe_beside_it_is_not_named_to_yt_dlp(self, ytdlp):
        """A directory holding only ffmpeg would cost yt-dlp the ffprobe it can
        already reach: given a location it stops searching PATH for both."""
        (ytdlp.bin / "ffprobe").unlink()
        ytdlp.ytdlp("-t", ytdlp.table, "-m", "latent", ytdlp.library,
                    ytdlp.library / "archive.log")
        assert _option(ytdlp.argv(1), "--ffmpeg-location") is None

    def test_a_hand_installed_build_is_reached_when_the_one_on_path_will_not_run(
            self, ytdlp, tmp_path):
        """The case the ladder is walked for: a static build under
        ``~/.local/bin`` is on some machines the only ffmpeg that works, and
        the execute bit alone does not tell it apart from one that does not."""
        ytdlp.with_tool("ffmpeg", "exit 1")
        home = tmp_path / "home"
        local = home / ".local" / "bin"
        local.mkdir(parents=True)
        for name in ("ffmpeg", "ffprobe"):
            tool = local / name
            tool.write_text('#!/usr/bin/env bash\necho "ffmpeg version 7.2 hand"\n')
            tool.chmod(0o755)

        # The real ladder, not conftest's empty stand-in for it: the rung under
        # test is the home one, and it comes before every fixed location of
        # the host's, so what the host keeps there cannot decide the answer.
        env = dict(ytdlp.env, HOME=str(home))
        env.pop("ffmpegLadder", None)
        ytdlp.ytdlp("-t", ytdlp.table, "-m", "latent", ytdlp.library,
                    ytdlp.library / "archive.log", env=env)
        assert _option(ytdlp.argv(1), "--ffmpeg-location") == str(local)

    def test_the_other_machines_calls_are_not_given_this_ones_directory(self, ytdlp):
        """`-s windows` from Linux prints a command line to run over there, and
        this host's ffmpeg directory is not a path that exists there."""
        log = ytdlp.ytdlp("-t", ytdlp.table, "-p", "-s", "windows", "-m",
                          "latent", ytdlp.library, ytdlp.library / "archive.log")
        assert "--ffmpeg-location" not in log, log


class TestSeveralTablesAndWhatMayRunAlongsideWhat:
    """Each table brings its own profile and its own width, and the tables of ONE
    provider queue behind each other while different providers run together.
    The feeds are on hosts of their own, as YouTube's and a podcast host's
    are: two feeds on one host never start together whatever their tables."""

    @pytest.fixture
    def run(self, ytdlp, tmp_path):
        ytdlp.with_tool("yt-dlp", _STUB_OVERLAP)
        library = tmp_path / "library3"
        overlaps = tmp_path / "overlap.log"
        overlaps.write_text("")
        tables = [
            _table(tmp_path / "yt1.tsv", _feed(1, "YT1/a",
                                               "https://yt.example.test/y1")),
            _table(tmp_path / "yt2.tsv", _feed(1, "YT2/a",
                                               "https://yt.example.test/y2")),
            _table(tmp_path / "rss.tsv", _feed(1, "RSS/a",
                                               "https://rss.example.test/r1"),
                   profile="rssAudio"),
        ]
        arguments = []
        for table in tables:
            arguments += ["-t", table]
        log = ytdlp.ytdlp(*arguments, library, library / "archive.log",
                          env=dict(ytdlp.env, OVERLAP_LOG=str(overlaps),
                                   LIBRARY=str(library)))
        windows = {}
        for line in overlaps.read_text().splitlines():
            label, edge, stamp = line.split()
            windows.setdefault(label, {})[edge] = int(stamp)
        return log, windows

    def test_two_tables_of_one_provider_never_run_at_the_same_time(self, run):
        _, windows = run
        assert not _overlap(windows, "YT1", "YT2")

    def test_a_table_of_another_provider_does(self, run):
        _, windows = run
        assert _overlap(windows, "YT1", "RSS")

    def test_each_table_is_announced_with_its_own_profile(self, run):
        log, _ = run
        assert "profile rssAudio" in log
        assert "profile youtubeAudio" in log

    def test_the_width_option_lowers_how_wide_a_table_runs(self, ytdlp,
                                                           tmp_path):
        table = _table(tmp_path / "rssj.tsv",
                       _feed(1, "RSS/a", "https://example.test/r1"),
                       profile="rssAudio")
        library = tmp_path / "library4"
        log = ytdlp.ytdlp("-p", "-j", "3", "-t", table, library,
                          library / "archive.log")
        assert "profile rssAudio, 3 at a time" in log, log


def _overlap(windows, one, other):
    return (windows[one]["start"] < windows[other]["end"]
            and windows[other]["start"] < windows[one]["end"])


class TestStoppingTheRun:
    """What is asserted is the part that is this command's own doing: after the
    signal, the feeds it had not begun are NOT begun, it still reports what it
    managed, and it exits with the status that says a signal ended it rather than
    a fault."""

    @pytest.fixture
    def stopped(self, ytdlp, tmp_path):
        ytdlp.with_tool("yt-dlp", _STUB_SLOW)
        table = _table(tmp_path / "many.tsv",
                       *[_feed(1, "Slow/feed%d" % n,
                               "https://example.test/%d" % n)
                         for n in range(1, 9)])
        library = tmp_path / "library5"
        started = blackbox.start("ytdlp", "-s", "linux", "-t", table, library,
                                 library / "archive.log", cwd=ytdlp.work,
                                 path=ytdlp.path, env=ytdlp.env)
        time.sleep(3)
        started.send_signal(signal.SIGTERM)
        log, _ = started.communicate(timeout=180)
        return started.returncode, log

    def test_it_exits_with_the_signals_status(self, stopped):
        status, log = stopped
        assert status == 130, log

    def test_it_says_so_instead_of_claiming_it_finished(self, stopped):
        _, log = stopped
        assert "Interrupted" in log, log
        assert "Done:" not in log, log

    def test_it_still_reports_what_it_managed(self, stopped):
        _, log = stopped
        assert "Downloaded" in log, log

    def test_the_feeds_it_had_not_begun_are_not_begun(self, stopped):
        _, log = stopped
        started = len(re.findall(r"\] ok ", log))
        assert 0 < started < 8, log


class TestAProviderRefusingTheRun:
    """The whole reason this wrapper watches its downloader's output: yt-dlp has
    no bot-block-specific stop, and `-i` - which every feed needs so one dead
    episode does not end a feed - makes it walk into the refusal once per
    remaining episode.

    The block has to stop the provider it came from and NOTHING else: the feeds
    queued behind it, and the TABLES queued behind it, are not started, while a
    table of other providers finishes normally.
    """

    @pytest.fixture
    def run(self, ytdlp, tmp_path):
        ytdlp.with_tool("yt-dlp", _STUB_BLOCKED)
        ran = tmp_path / "ran.log"
        ran.write_text("")
        first = _table(tmp_path / "b1.tsv",
                       _feed(1, "yt-first", "https://example.test/1"),
                       _feed(1, "yt-blocked", "https://example.test/2"),
                       _feed(1, "yt-behind", "https://example.test/3"))
        second = _table(tmp_path / "b2.tsv",
                        _feed(1, "yt-nexttable", "https://example.test/4"))
        third = _table(tmp_path / "b3.tsv",
                       _feed(1, "rss-unaffected", "https://example.test/r"),
                       profile="rssAudio")
        library = tmp_path / "library6"
        log = ytdlp.ytdlp("-t", first, "-t", second, "-t", third, library,
                          library / "archive.log", expect=1,
                          env=dict(ytdlp.env, RAN_LOG=str(ran)))
        return log, ran.read_text().split()

    @pytest.mark.parametrize("feed", ["yt-first", "yt-blocked",
                                      "rss-unaffected"])
    def test_what_is_reached_before_or_despite_the_block(self, run, feed):
        _, ran = run
        assert feed in ran, ran

    @pytest.mark.parametrize("feed", ["yt-behind", "yt-nexttable"])
    def test_what_is_not_started_after_the_block(self, run, feed):
        _, ran = run
        assert feed not in ran, ran

    def test_the_blocked_feed_is_reported_as_stopped_and_not_as_failed(
            self, run):
        log, _ = run
        assert "STOP" in log, log
        assert "feed(s) failed" not in log, log

    def test_the_block_is_warned_about_where_it_happens_and_in_the_summary(
            self, run):
        log, _ = run
        assert len(re.findall("not a bot", log)) >= 2, log


class TestTheCloudflareChallenge:
    """The one refusal the run answers by itself rather than reporting.

    yt-dlp's message names the argument that gets past it, so the feed is asked
    again with that argument. The first attempt's error is therefore NOT a
    failure - it is a question the second attempt answers - and must reach
    neither the run's failure count nor its per-episode lines. Everything else
    is untouched: other feeds are not retried, and do not get the argument.
    """

    @pytest.fixture
    def run(self, ytdlp, tmp_path):
        def go(dependency=True, extra="", expect=0, verbose=False):
            ytdlp.with_tool("yt-dlp", _STUB_CLOUDFLARE)
            # One at a time, so the stub's numbered call log is not two feeds
            # racing for the same number.
            table = tmp_path / "cf.tsv"
            table.write_text(
                "#!profile rssAudio\n#!jobs 1\n"
                + "1\tRSS/cloudflare\t\t\t%s\thttps://example.test/cf\n" % extra
                + _feed(1, "RSS/plain", "https://example.test/ok"))
            library = tmp_path / "librarycf"
            environment = dict(ytdlp.env)
            if not dependency:
                environment["DEP_CLAUSE"] = _DEP_CLAUSE
            flags = ("-v",) if verbose else ()
            return ytdlp.ytdlp("-t", table, *flags, library,
                               library / "archive.log",
                               expect=expect, env=environment)
        return go

    def _calls(self, ytdlp, folder):
        """The recorded argvs whose output template names that feed."""
        found = []
        for call in sorted(ytdlp.calls.glob("call*")):
            argv = call.read_text().splitlines()
            if folder in _output(argv):
                found.append(argv)
        return found

    def test_the_feed_is_asked_again_with_the_argument_it_was_told_to_use(
            self, run, ytdlp):
        run()
        calls = self._calls(ytdlp, "RSS/cloudflare")
        assert len(calls) == 2, calls
        assert "generic:impersonate" not in calls[0]
        assert calls[1][-3:-1] == ["--extractor-args", "generic:impersonate"]

    def test_the_retry_downloads_and_the_run_never_calls_it_a_failure(
            self, run):
        log = run()
        assert "feed(s) failed" not in log, log
        assert "FAIL" not in log, log
        assert "retrying with impersonation" in log, log
        assert len(re.findall(r"\bok\b", log)) == 2, log

    def test_a_feed_that_was_not_challenged_is_called_once_and_plainly(
            self, run, ytdlp):
        run()
        calls = self._calls(ytdlp, "RSS/plain")
        assert len(calls) == 1, calls
        assert "generic:impersonate" not in calls[0]

    def test_without_an_impersonation_target_there_is_nothing_to_retry_with(
            self, run, ytdlp):
        log = run(dependency=False, expect=1)
        assert len(self._calls(ytdlp, "RSS/cloudflare")) == 1
        assert "FAIL" in log, log
        # yt-dlp's own line survives, install advice and all, and the run adds
        # only why it did not retry.
        assert "impersonation dependency" in log, log
        assert "nothing to retry with" in log, log

    def test_a_feed_already_asking_to_impersonate_is_left_to_its_own_answer(
            self, run, ytdlp):
        log = run(extra="--extractor-args generic:impersonate=safari",
                  expect=1)
        assert len(self._calls(ytdlp, "RSS/cloudflare")) == 1
        assert "FAIL" in log, log
        assert "retrying with impersonation" not in log, log

    def test_under_v_the_call_the_retry_runs_is_said_too(self, run):
        # The feed's first call is said, and so is the one it is re-asked with:
        # the only difference between the two is the impersonation argument.
        log = run(verbose=True)
        assert "retrying with impersonation" in log, log
        # -v stamps the run's lines, so the calls are said with the clock;
        # neither form is the point of the assertion.
        calls = [line for line in log.splitlines()
                 if re.match(r"(?:==> |\[\d\d:\d\d:\d\d\] )"
                             r"RSS/cloudflare: yt-dlp ", line)]
        assert len(calls) == 2, log
        assert "generic:impersonate" not in calls[0]
        assert "generic:impersonate" in calls[1]


class TestTheTidyUp:
    """`-c` is told which files the run produced, and matches leftovers on the
    episode's STEM rather than on their extension. That is what keeps a folder's
    cover art - which shares its name with no episode - and it is the whole
    difference from deleting every image in the folder."""

    @pytest.fixture
    def tidy(self, ytdlp, tmp_path):
        ytdlp.with_tool("yt-dlp", _STUB_LEFTOVERS)
        ytdlp.with_tool("mkvmerge", _MKVMERGE)
        ytdlp.with_tool("mkvpropedit", _MKVPROPEDIT)
        ytdlp.mkv_log = tmp_path / "mkvmerge.log"
        ytdlp.attach_log = tmp_path / "attach.log"
        ytdlp.mkv_log.write_text("")
        ytdlp.attach_log.write_text("")
        ytdlp.env = dict(ytdlp.env, MKV_LOG=str(ytdlp.mkv_log),
                         ATTACH_LOG=str(ytdlp.attach_log))
        ytdlp.audio_table = _table(
            tmp_path / "audio.tsv",
            _feed(1, "AI/latent space", "https://example.test/latent",
                  days="40"),
            profile="youtubeAudio")
        ytdlp.video_table = _table(
            tmp_path / "video.tsv",
            _feed(1, "Serien/Broute", "https://example.test/broute", days="40"),
            profile="youtubeVideo")
        return ytdlp

    def test_without_it_nothing_is_touched(self, tidy, tmp_path):
        """The tidy-up is a decision, not a default: a library someone else's
        tooling also reads is left exactly as the downloader wrote it."""
        library = tmp_path / "untidied"
        tidy.ytdlp("-t", tidy.audio_table, library, library / "archive.log")
        folder = library / "AI" / "latent space"
        assert (folder / "episode1.opus").is_file()
        assert (folder / "episode1.jpg").is_file()
        assert (folder / "episode1.f251.part").is_file()

    @pytest.fixture
    def tidied(self, tidy, tmp_path):
        library = tmp_path / "audio"
        folder = library / "AI" / "latent space"
        folder.mkdir(parents=True)
        # A cover belonging to the folder rather than to any episode - what the
        # blanket delete took with it - and an empty folder left by a feed that
        # has gone away, which it removed correctly.
        (folder / "folder.jpg").write_text("cover\n")
        (library / "Misc" / "gone away").mkdir(parents=True)
        tidy.clear()
        log = tidy.ytdlp("-c", "-t", tidy.audio_table, library,
                         library / "archive.log")
        return library, folder, log

    def test_the_episode_survives_and_every_leftover_goes(self, tidied):
        _, folder, _ = tidied
        assert (folder / "episode1.opus").is_file()
        for leftover in ("episode1.jpg", "episode1.description",
                         "episode1.info.json", "episode1.en.srt",
                         "episode1.f251.part"):
            assert not (folder / leftover).exists(), leftover

    def test_the_folders_own_cover_is_not_a_leftover(self, tidied):
        _, folder, _ = tidied
        assert (folder / "folder.jpg").is_file()

    def test_an_empty_folder_is_pruned_depth_first_and_the_root_kept(
            self, tidied):
        library, _, _ = tidied
        assert not (library / "Misc" / "gone away").exists()
        assert not (library / "Misc").exists()
        assert library.is_dir()

    def test_the_run_says_what_it_tidied(self, tidied):
        _, _, log = tidied
        assert "Tidied 1 episode(s)" in log, log

    @pytest.fixture
    def video(self, tidy, tmp_path):
        library = tmp_path / "video"
        tidy.clear()
        tidy.ytdlp("-c", "-t", tidy.video_table, library,
                   library / "archive.log")
        return tidy, library / "Serien" / "Broute"

    def test_a_video_becomes_a_matroska(self, video):
        _, folder = video
        assert (folder / "episode1.mkv").is_file()
        assert not (folder / "episode1.MP4").exists()
        assert not (folder / "episode1.mp4").exists()
        assert not (folder / "episode1.description").exists()

    @pytest.mark.parametrize("sidecar", ["episode1.description",
                                         "episode1.info.json"])
    def test_what_disappears_with_the_video_is_attached_into_it(self, video,
                                                                sidecar):
        tidy, _ = video
        attachments = tidy.attach_log.read_text()
        assert "--add-attachment" in attachments, attachments
        assert sidecar in attachments, attachments


class TestTheNightlyUpgrade:
    """A nightly is brought up to date before the feeds are fetched, because the
    extractor fix that is the whole reason for running one lands daily. A
    release is left alone - nobody asked for the version to move under them -
    and an upgrade that cannot happen is a warning, never the end of the run.

    The stub's version is a file, and the "pipx" beside it rewrites that file:
    an upgrade is then something the run can be shown to have done. These cases
    leave the suite-wide preflight switch OFF.
    """

    @pytest.fixture
    def nightly(self, ytdlp, tmp_path):
        # The realpath of the command has to land inside a pipx venv, because
        # that is what tells the run pipx owns this install.
        ytdlp.with_tool("yt-dlp", _STUB_NIGHTLY)
        venv = tmp_path / "pipx" / "venvs" / "yt-dlp-nightly" / "bin"
        venv.mkdir(parents=True)
        real = venv / "yt-dlp"
        real.write_text((ytdlp.bin / "yt-dlp").read_text(), encoding="ascii")
        real.chmod(0o755)
        (ytdlp.bin / "yt-dlp").unlink()
        (ytdlp.bin / "yt-dlp").symlink_to(real)
        ytdlp.with_tool("pipx", _STUB_PIPX)
        version = tmp_path / "version"
        pipx_log = tmp_path / "pipx-argv"
        table = _table(tmp_path / "n.tsv",
                       _feed(1, "AI/latent space",
                             "https://example.test/latent", days="40"))

        def run(installed, offered, *args, **extra):
            version.write_text(installed + "\n")
            library = tmp_path / ("library-%s%s" % (installed, "".join(args)))
            log = ytdlp.ytdlp(*args, "-t", table, library,
                              library / "archive.log",
                              env=dict(ytdlp.env, VERSION_FILE=str(version),
                                       NEW_VERSION=offered,
                                       PIPX_LOG=str(pipx_log),
                                       SKIP_TOOL_PREFLIGHT="", **extra))
            argv = (pipx_log.read_text().splitlines()
                    if pipx_log.exists() else None)
            pipx_log.unlink(missing_ok=True)
            return log, argv, library

        return run

    def test_a_newer_nightly_is_taken_before_the_feeds_are(self, nightly):
        log, argv, library = nightly("2026.08.30.232658", "2026.08.31.010203")
        assert "2026.08.30.232658 is a nightly" in log, log
        assert "upgraded: 2026.08.30.232658 -> 2026.08.31.010203" in log, log
        # --pre spelled out: pipx does not remember it, and without it the
        # first release to outrank the nightly walks the install back
        assert argv == ["upgrade", "--pip-args=--pre", "yt-dlp-nightly"]
        # and the run went on to do what it was called for
        assert len(list(library.rglob("episode*.opus"))) == 1

    def test_a_nightly_that_is_current_is_checked_and_left(self, nightly):
        log, argv, library = nightly("2026.08.30.232658", "2026.08.30.232658")
        assert "is a nightly" in log, log
        assert "upgraded" not in log, log
        assert argv == ["upgrade", "--pip-args=--pre", "yt-dlp-nightly"]
        assert len(list(library.rglob("episode*.opus"))) == 1

    def test_a_release_install_is_not_touched(self, nightly):
        log, argv, library = nightly("2026.06.09", "2026.08.31.010203")
        assert "is a nightly" not in log, log
        assert argv is None
        assert len(list(library.rglob("episode*.opus"))) == 1

    def test_an_upgrade_that_fails_warns_and_the_run_goes_on(self, nightly):
        log, _, library = nightly("2026.08.30.232658", "2026.08.31.010203",
                                  PIPX_FAILS="1")
        assert "the nightly upgrade failed" in log, log
        assert "could not reach the index" in log, log
        assert len(list(library.rglob("episode*.opus"))) == 1

    def test_the_check_can_be_switched_off(self, nightly):
        log, argv, library = nightly("2026.08.30.232658", "2026.08.31.010203",
                                     SKIP_YTDLP_UPGRADE="1")
        assert "is a nightly" not in log, log
        assert argv is None
        assert len(list(library.rglob("episode*.opus"))) == 1

    def test_the_check_can_be_switched_off_with_the_setting(self, nightly):
        log, argv, library = nightly("2026.08.30.232658", "2026.08.31.010203",
                                     skipYtdlpUpgrade="1")
        assert "is a nightly" not in log, log
        assert argv is None
        assert len(list(library.rglob("episode*.opus"))) == 1

    def test_the_check_can_be_switched_off_from_the_settings_file(self,
                                                                  nightly,
                                                                  tmp_path):
        settings = tmp_path / "settings"
        settings.write_text("skipYtdlpUpgrade=1\n")
        log, argv, library = nightly("2026.08.30.232658", "2026.08.31.010203",
                                     CLI_SETTINGS_FILE=str(settings))
        assert "is a nightly" not in log, log
        assert argv is None
        assert len(list(library.rglob("episode*.opus"))) == 1

    def test_a_dry_run_leaves_the_install_where_it_found_it(self, nightly):
        # -p prints the calls a run WOULD make; it must not move the install
        # that would have made them.
        log, argv, _ = nightly("2026.08.30.232658", "2026.08.31.010203", "-p")
        assert "is a nightly" not in log, log
        assert argv is None


class TestTheSponsorBlockProbe:
    """The YouTube profiles pass `--sponsorblock-remove`, which an older yt-dlp
    reads as an unknown option and fails the whole download over - not just the
    segment cutting. So the resolved command is probed at startup and, when the
    flags are not there, they are dropped - flag and value - from every feed's
    argv, and the episodes download with their sponsor segments intact instead of
    the run dying on its first feed.

    The probe is what is under test and it is answered by the stub's `--help`, so
    these runs leave the suite-wide preflight switch OFF: the stubs satisfy the
    preflight the same way they satisfy the runs.
    """

    @pytest.fixture
    def probe(self, ytdlp, tmp_path):
        ytdlp.with_tool("yt-dlp", _STUB_SPONSORBLOCK)
        table = _table(tmp_path / "sb.tsv",
                       _feed(1, "AI/latent space",
                             "https://example.test/latent", days="40"))

        def run(answer):
            ytdlp.clear()
            library = tmp_path / ("library-%s" % answer)
            log = ytdlp.ytdlp("-t", table, library, library / "archive.log",
                              env=dict(ytdlp.env, SB_HELP=str(answer),
                                       SKIP_TOOL_PREFLIGHT=""))
            return log, ytdlp.argv(1), library

        return run

    def test_without_the_flags_the_download_goes_on_and_they_come_out(
            self, probe):
        log, argv, library = probe(0)
        assert len(list(library.rglob("episode*.opus"))) == 1
        assert len(re.findall("no SponsorBlock support", log)) == 1, log
        assert "keep their sponsor" in log, log
        assert "--sponsorblock-remove" not in argv
        # The value went out with its flag rather than being orphaned behind it.
        assert "all" not in argv

    def test_the_rest_of_the_profile_is_untouched(self, probe):
        _, argv, _ = probe(0)
        assert "-x" in argv
        assert "251/140/bestaudio/best" in argv

    def test_a_run_with_no_youtube_table_is_not_warned(self, ytdlp, tmp_path):
        """Only the YouTube profiles ask for SponsorBlock, so an RSS run has no
        segment to keep that a newer yt-dlp would have cut."""
        ytdlp.with_tool("yt-dlp", _STUB_SPONSORBLOCK)
        table = _table(tmp_path / "rss.tsv",
                       _feed(1, "RSS/plain", "https://example.test/rss"),
                       profile="rssAudio")
        library = tmp_path / "library-rss"
        log = ytdlp.ytdlp("-t", table, library, library / "archive.log",
                          env=dict(ytdlp.env, SB_HELP="0",
                                   SKIP_TOOL_PREFLIGHT=""))
        assert "no SponsorBlock support" not in log, log

    def test_with_the_flags_nothing_changes(self, probe):
        log, argv, _ = probe(1)
        assert "no SponsorBlock support" not in log, log
        assert _option(argv, "--sponsorblock-remove") == "all"

    def test_a_help_page_too_big_for_a_pipe_still_reads_as_support(self, probe):
        """Piped into a reader that stops at its first match, the writes still to
        come hit a closed pipe - and a probe that took that death for its answer
        read a yt-dlp that HAS the flags as one that has not. A page larger than
        the pipe's 64 KiB meets that every run rather than only when the
        scheduler interleaves it that way."""
        log, argv, _ = probe("big")
        assert "no SponsorBlock support" not in log, log
        assert "--sponsorblock-remove" in argv


class TestConsolidatingArchives:
    """-l merges archives into the first one and does nothing else - run through
    the sandbox directly, since the fixture's own -s would be an option mixed in."""

    @pytest.fixture
    def consolidate(self, ytdlp):
        def run(*args, expect=0):
            done = ytdlp.run("ytdlp", "-l", *args, env=ytdlp.env)
            assert done.returncode == expect, done.stdout + done.stderr
            return done.stdout + done.stderr
        return run

    def test_every_line_sorted_and_deduplicated_lands_in_the_first(
            self, ytdlp, consolidate, tmp_path):
        first = tmp_path / "a.log"
        first.write_text("youtube b\nyoutube a\n")
        # A Windows machine's archive, so its lines are not kept beside the others.
        (tmp_path / "b.log").write_bytes(b"youtube c\r\nyoutube a\r\n\r\n")
        consolidate(first, tmp_path / "b.log")
        assert first.read_bytes() == b"youtube a\nyoutube b\nyoutube c\n"
        assert list(ytdlp.calls.glob("call*")) == []

    def test_a_first_file_that_is_not_there_is_created(self, consolidate,
                                                       tmp_path):
        (tmp_path / "b.log").write_text("youtube z\n")
        (tmp_path / "c.log").write_text("youtube y\nyoutube z\n")
        target = tmp_path / "new" / "a.log"
        consolidate(target, tmp_path / "b.log", tmp_path / "c.log")
        assert target.read_text() == "youtube y\nyoutube z\n"

    @pytest.mark.parametrize("case", ["one", "notLog", "missing", "option"])
    def test_anything_but_two_or_more_log_files_is_refused(self, ytdlp,
                                                           consolidate,
                                                           tmp_path, case):
        first = tmp_path / "a.log"
        first.write_text("youtube a\n")
        (tmp_path / "b.log").write_text("youtube b\n")
        (tmp_path / "b.txt").write_text("youtube b\n")
        args = {
            "one": [first],
            "notLog": [first, tmp_path / "b.txt"],
            "missing": [first, tmp_path / "nope.log"],
            "option": ["-p", first, tmp_path / "b.log"],
        }[case]
        log = consolidate(*args, expect=1)
        assert "Nothing was changed." in log
        assert first.read_text() == "youtube a\n"


class TestTheTidySummary:
    """The tidy-up's line carries the figures that are not nought: an audio run
    never remuxes, and most nights leave nothing interrupted behind."""

    def test_the_noughts_are_left_out(self):
        from medialib.cli import ytdlp_report
        assert ytdlp_report.tidy_summary(3, 0, 5, 0, 0) \
            == "Tidied 3 episode(s): 5 sidecar(s) removed"

    def test_every_figure_that_happened_is_named(self):
        from medialib.cli import ytdlp_report
        assert ytdlp_report.tidy_summary(1, 1, 1, 1, 2) == (
            "Tidied 1 episode(s): 1 remuxed into Matroska, 1 sidecar(s) "
            "removed, 1 interrupted download(s) swept, 2 empty folder(s) "
            "removed")

    def test_a_tidy_up_with_nothing_to_do_says_so(self):
        from medialib.cli import ytdlp_report
        assert ytdlp_report.tidy_summary(2, 0, 0, 0, 0) \
            == "Tidied 2 episode(s), nothing to remove"
