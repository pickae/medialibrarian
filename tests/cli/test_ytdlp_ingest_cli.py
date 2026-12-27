"""The library `ytdlp -i` builds out of a run.

`-i` is the only thing in this repo that spans three commands - `ytdlp` downloads,
`clean-folder-structure` renames what came down, `convert-audio` converts it into
the library - so what it promises can only be checked by running all three. The
dry run's routing is `test_ytdlp_cli.py`'s; what is asserted here is the tree that
exists afterwards.

`yt-dlp` is stubbed and so are the heavy media tools, so no codec is involved.
`rsync` and `jq` are not: the copy of an already-Opus file is a real rsync and the
stream probing is real jq over the stub ffprobe's output.
"""

from __future__ import annotations

import os
import shutil

import pytest

from tests import blackbox

pytestmark = pytest.mark.stubbed

# One episode per feed in the folder the output template names, with the jpg
# thumbnail a real run leaves beside it.
_STUB = r"""
marker=""; outTemplate=""; prev=""
for a in "$@"; do
    [[ "$prev" == "--print" ]] && marker="${a#after_move:}"
    [[ "$prev" == "-o" ]] && outTemplate="$a"
    [[ "$prev" == "-P" && "$a" == home:* ]] && home="${a#home:}"
    prev="$a"
done
[[ -n "$home" ]] && outTemplate="$home/$outTemplate"
marker="${marker%\%(filepath)s}"
episode="${outTemplate%/*}/20260101 An episode.opus"
mkdir -p "${episode%/*}"
printf x > "$episode"
printf x > "${episode%.opus}.jpg"
printf '%s%s\n' "$marker" "$episode"
exit 0
"""

_EPISODE = "20260101 An episode.opus"


def _table(path, row, profile=""):
    head = ("#!profile %s\n" % profile) if profile else ""
    path.write_text(head + row)
    return path


def _feed(folder, url):
    return "1\t%s\t\t\t\t%s\n" % (folder, url)


@pytest.fixture
def ingest(sandbox, tmp_path):
    """Three tables: one per conversion, so both staging folders are exercised,
    plus a second table of the same conversion as one of them - which must not
    become a third folder."""
    for tool in ("rsync", "jq"):
        if not shutil.which(tool):
            pytest.fail("%s is missing: the copy and the stream probe are real "
                        "here, not stubbed" % tool)
    sandbox.with_media_stubs()
    sandbox.with_tool("yt-dlp", _STUB)

    tables = {
        "music": _table(tmp_path / "music.tsv",
                        _feed("Podcasts/AI/anthropic",
                              "https://example.test/music")),
        "speech": _table(tmp_path / "speech.tsv",
                         _feed("Podcasts/talking",
                               "https://example.test/speech"),
                         profile="rssAudio"),
        "rss": _table(tmp_path / "rss.tsv",
                      _feed("Podcasts/history", "https://example.test/rss"),
                      profile="rssAudio"),
    }
    phone = tmp_path / "phone"
    environment = dict(os.environ, YTDLP="yt-dlp")

    def run(*table_names, expect=0):
        arguments = []
        for name in table_names or tables:
            arguments += ["-t", tables[name]]
        done = sandbox.run("ytdlp", "-s", "linux", "-i", "-c", *arguments,
                           phone, phone / "archive.log", env=environment,
                           timeout=600)
        assert done.returncode == expect, done.stdout + done.stderr
        sandbox.stderr = done.stderr
        return done.stdout + done.stderr

    sandbox.phone = phone
    sandbox.ingest = run
    return sandbox


class TestTheTreeARunLeaves:
    @pytest.fixture
    def run(self, ingest):
        return ingest, ingest.ingest()

    def test_the_raw_download_stays_in_its_staging_folder(self, run):
        """It is the only copy of what was published, and the archive says it
        will not be fetched again."""
        ingest, _ = run
        staging = ingest.phone / "Staging"
        assert (staging / "Music/Podcasts/AI/anthropic" / _EPISODE).is_file()
        assert (staging / "Speech/Podcasts/history" / _EPISODE).is_file()

    @pytest.mark.parametrize("episode", [
        "Podcasts/AI/anthropic", "Podcasts/talking", "Podcasts/history"])
    def test_every_conversion_arrives_in_the_one_library(self, run, episode):
        """At the path the feed's own sub-folder names, whichever staging folder
        it came through - which is what makes the split invisible here."""
        ingest, _ = run
        assert (ingest.phone / "Ingested" / episode / _EPISODE).is_file()

    def test_one_staging_folder_per_conversion_and_not_per_table(self, run):
        """Two tables wanting the same conversion share one, and there is no
        third: the folders are keyed on the conversion."""
        ingest, _ = run
        staging = ingest.phone / "Staging"
        assert len(list(staging.iterdir())) == 2
        assert (staging / "Speech/Podcasts/talking" / _EPISODE).is_file()
        assert (staging / "Speech/Podcasts/history" / _EPISODE).is_file()

    def test_the_embedded_thumbnail_is_cleaned_up_before_the_conversion(
            self, run):
        """The ordering is the assertion: `-c` removes it before the conversion
        reads the folder, so it is never copied into the library beside the
        episode it is already inside."""
        ingest, _ = run
        assert list((ingest.phone / "Staging").rglob("*.jpg")) == []
        assert list((ingest.phone / "Ingested").rglob("*.jpg")) == []

    def test_a_re_run_leaves_the_tree_exactly_as_it_was(self, run):
        """A nightly run has nothing new to fetch and walks the same staging tree
        again by design."""
        ingest, _ = run
        before = blackbox.tree_of(ingest.phone)
        ingest.ingest()
        assert blackbox.tree_of(ingest.phone) == before

    def test_the_profiles_own_arguments_are_what_the_run_announces(self, run):
        """A table without a #!ingest line is converted with what its profile
        names - the override is the line's, not the default's."""
        _ingest, log = run
        assert "(convert-audio -c -d mono)" in log, log
        assert "(convert-audio -c -b 65)" in log, log


class TestARunOfOneTableOverAFullStagingTree:
    """What `-i` ingests is the FOLDER and not the run, so a conversion no table
    on this command line downloads into still reaches the library."""

    @pytest.fixture
    def run(self, ingest):
        ingest.ingest()
        # Emptying the library is what makes the assertion about THIS run rather
        # than about the one that filled the staging tree.
        shutil.rmtree(ingest.phone / "Ingested")
        return ingest, ingest.ingest("speech")

    @pytest.mark.parametrize("episode", [
        "Podcasts/talking", "Podcasts/AI/anthropic"])
    def test_it_is_ingested_from_the_folder_it_is_in(self, run, episode):
        ingest, _ = run
        assert (ingest.phone / "Ingested" / episode / _EPISODE).is_file()

    def test_the_carried_over_folders_are_named_rather_than_silently_swept(
            self, run):
        _, log = run
        assert "Also converting Music" in log, log


class TestALibraryStepThatFails:
    """The downloads came down and the conversion into the library did not.
    That is a run that did not do what it was asked, and the one copy of what
    was published must still be where the next run will look for it."""

    @pytest.fixture
    def run(self, ingest):
        # A stray file where the library belongs: nothing can be converted
        # into it, and every conversion step fails.
        ingest.phone.mkdir()
        (ingest.phone / "Ingested").write_text("not a folder")
        return ingest, ingest.ingest(expect=1)

    def test_the_failed_steps_are_named_on_stderr(self, run):
        ingest, _ = run
        assert "2 step(s) of the library copy (-i) failed:" in ingest.stderr
        assert "  Music audio\n" in ingest.stderr
        assert "  Speech audio\n" in ingest.stderr

    def test_the_steps_that_worked_are_not_among_them(self, run):
        ingest, _ = run
        assert "names\n" not in ingest.stderr

    def test_it_does_not_claim_the_library_is_up_to_date(self, run):
        _, log = run
        assert "Library copy up to date" not in log

    @pytest.mark.parametrize("episode", [
        "Music/Podcasts/AI/anthropic", "Speech/Podcasts/talking",
        "Speech/Podcasts/history"])
    def test_the_downloads_are_kept_in_staging(self, run, episode):
        ingest, _ = run
        assert (ingest.phone / "Staging" / episode / _EPISODE).is_file()


class TestTheIngestLine:
    """A table's #!ingest line replaces the arguments its profile's conversion
    is run with. The staging folder the profile owns is the one it names, and a
    folder is shared, so the tables of one kind must agree on its arguments."""

    def _table(self, tmp_path, name, args):
        """name is the feed's folder and the table's file name at once."""
        table = tmp_path / name
        table.write_text("#!ingest %s\n" % args
                         + _feed(name, "https://example.test/%s" % name))
        return table

    def _run(self, ingest, tables, expect=0):
        arguments = []
        for table in tables:
            arguments += ["-t", str(table)]
        done = ingest.run("ytdlp", "-s", "linux", "-i", "-c", *arguments,
                          ingest.phone, ingest.phone / "archive.log",
                          env=dict(os.environ, YTDLP="yt-dlp"), timeout=600)
        assert done.returncode == expect, done.stdout + done.stderr
        return done.stdout + done.stderr

    def test_a_table_s_ingest_line_is_what_its_profile_runs_with(self, ingest,
                                                                 tmp_path):
        table = self._table(tmp_path, "music128", "-c -b 128")
        log = self._run(ingest, [table])
        assert "(convert-audio -c -b 128)" in log, log
        assert (ingest.phone / "Ingested" / "music128" / _EPISODE).is_file()

    def test_two_tables_of_one_kind_that_disagree_are_refused(self, ingest,
                                                              tmp_path):
        first = self._table(tmp_path, "at65", "-c -b 65")
        second = self._table(tmp_path, "at128", "-c -b 128")
        log = self._run(ingest, [first, second], expect=2)
        assert 'the "Music" staging folder is shared, so its arguments ' \
            "must agree" in log, log
        assert '"-c -b 65" in "%s"' % first in log, log
        assert '"-c -b 128" in "%s"' % second in log, log
        # The refusal is before the first download, so before the first folder:
        # nothing was made.
        assert not ingest.phone.exists()

    def test_two_tables_of_one_kind_that_agree_share_the_arguments(self,
                                                                   ingest,
                                                                   tmp_path):
        first = self._table(tmp_path, "shared", "-c -b 96")
        second = self._table(tmp_path, "shared2", "-c -b 96")
        log = self._run(ingest, [first, second])
        assert "(convert-audio -c -b 96)" in log, log
        assert (ingest.phone / "Ingested" / "shared" / _EPISODE).is_file()
        assert (ingest.phone / "Ingested" / "shared2" / _EPISODE).is_file()

    def test_a_table_that_names_no_arguments_runs_with_the_named_ones(
            self, ingest, tmp_path):
        """The folder is the conversion's, and one folder is converted with
        one set of arguments: a table that names none takes what a table of
        the same kind names."""
        named = self._table(tmp_path, "named96", "-c -b 96")
        plain = tmp_path / "plain.tsv"
        plain.write_text(_feed("plain", "https://example.test/plain"))
        log = self._run(ingest, [named, plain])
        assert "(convert-audio -c -b 96)" in log, log
        assert (ingest.phone / "Ingested" / "plain" / _EPISODE).is_file()


class TestTheYtdlpSetting:
    """The ytdlp setting names the command a run is fetched with, the way the
    old YTDLP variable did - and where the two disagree, the setting is what
    the run names."""

    def _run_with(self, ingest, tmp_path, table, settings, env_extra=None):
        ingest.with_tool("the-chosen", _STUB)
        environment = {key: value for key, value in os.environ.items()
                       if key not in ("YTDLP", "ytdlp", "skipYtdlpUpgrade",
                                      "SKIP_YTDLP_UPGRADE")}
        environment.update(env_extra or {})
        if settings is not None:
            environment["CLI_SETTINGS_FILE"] = str(settings)
        done = ingest.run("ytdlp", "-s", "linux", "-i", "-c",
                          "-t", str(table), ingest.phone,
                          ingest.phone / "archive.log",
                          env=environment, timeout=600)
        assert done.returncode == 0, done.stdout + done.stderr
        return done.stdout + done.stderr

    def test_the_setting_is_the_command_a_run_uses(self, ingest, tmp_path):
        table = tmp_path / "chosen.tsv"
        table.write_text(_feed("chosen", "https://example.test/chosen"))
        settings = tmp_path / "settings"
        settings.write_text("ytdlp=the-chosen\n")
        log = self._run_with(ingest, tmp_path, table, settings)
        assert "yt-dlp: the-chosen" in log, log

    def test_the_old_name_in_the_settings_file_is_still_read(self, ingest,
                                                             tmp_path):
        table = tmp_path / "old.tsv"
        table.write_text(_feed("old", "https://example.test/old"))
        settings = tmp_path / "settings"
        settings.write_text("YTDLP=the-chosen\n")
        log = self._run_with(ingest, tmp_path, table, settings)
        assert "yt-dlp: the-chosen" in log, log

    def test_the_setting_wins_over_the_old_name(self, ingest, tmp_path):
        table = tmp_path / "both.tsv"
        table.write_text(_feed("both", "https://example.test/both"))
        settings = tmp_path / "settings"
        settings.write_text("ytdlp=the-chosen\n")
        log = self._run_with(ingest, tmp_path, table, settings,
                             env_extra={"YTDLP": "yt-dlp"})
        assert "yt-dlp: the-chosen" in log, log
