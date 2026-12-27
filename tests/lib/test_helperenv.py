"""Which Python a helper is run by - medialib.lib.helperenv: the installed
tool's own where it holds what the helper declares, ``pipx run`` otherwise."""

import sys

import pytest

from medialib import helpers
from medialib.lib import helperenv, whisper

HELPERS = ("whisper_transcribe.py", "commentary_probe.py",
           "whisperx_transcribe.py", "subliminal_download.py")


@pytest.mark.pure
class TestWhatAHelperNeeds:
    @pytest.mark.parametrize("helper, tool", zip(HELPERS, (
        "whisper-ctranslate2", "whisper-ctranslate2", "whisperx",
        "subliminal"), strict=True))
    def test_the_tool_it_is_about_comes_first(self, helper, tool):
        """The first is the command looked for on PATH."""
        first = helperenv.requirements(helpers.path_of(helper))[0]
        assert first.split(">")[0] == tool

    @pytest.mark.parametrize("helper", HELPERS)
    def test_every_declared_requirement_can_be_read(self, helper):
        """One that cannot counts as unmet, and the installed tool would never
        be used."""
        wanted = helperenv.requirements(helpers.path_of(helper))
        held = {"whisper-ctranslate2": "0.5.9", "av": "18.1.1",
                "nvidia-cublas-cu12": "12.9.3.13", "whisperx": "3.8.6",
                "subliminal": "2.6.0"}
        assert helperenv.unmet(wanted, held) == []

    @pytest.mark.parametrize("requirement, version, met", [
        ("av<19", "18.1.1", True), ("av<19", "19.0.0", False),
        ("av<19", "19", False), ("av", "1", True), ("av", None, False),
        ("sub>=2.6,<3", "2.6.0", True), ("sub>=2.6,<3", "2.10", True),
        ("sub>=2.6,<3", "2.5.9", False), ("sub>=2.6,<3", "3.0", False),
        ("sub==2.0", "2", True), ("sub~=2.0", "2.0", False),
    ])
    def test_a_version_is_held_against_its_bounds(self, requirement, version,
                                                  met):
        held = {} if version is None else {
            requirement[:3 if requirement[0] == "s" else 2]: version}
        assert (helperenv.unmet([requirement], held) == []) is met


@pytest.mark.fs
class TestTheInstalledTool:
    """A tool "installed" beside the suite's own Python, which holds pytest."""

    @pytest.fixture
    def host(self, tmp_path, monkeypatch):
        monkeypatch.setenv("helperLadder", "%s:%s" % (tmp_path / "bin",
                                                      tmp_path / "later"))
        (tmp_path / "bin").mkdir()
        (tmp_path / "later").mkdir()
        helperenv._installed.cache_clear()
        yield tmp_path
        helperenv._installed.cache_clear()

    def _helper(self, host, *wanted):
        script = host / "helper.py"
        script.write_text("# /// script\n# requires-python = \">=3.10\"\n"
                          "# dependencies = [%s]\n# ///\n"
                          % ", ".join('"%s"' % one for one in wanted))
        return ("pipx", "run", str(script))

    def _install(self, host, rung="bin", python=sys.executable):
        script = host / rung / "pytest"
        script.write_text("#!%s\n" % python)
        script.chmod(0o755)

    def test_it_is_preferred(self, host):
        self._install(host)
        run = self._helper(host, "pytest>=1")
        assert helperenv.command(run) == [sys.executable, run[-1]]

    def test_without_it_pipx_runs_the_helper(self, host):
        run = self._helper(host, "pytest")
        assert helperenv.command(run) == list(run)

    def test_one_that_lacks_something_is_passed_over(self, host):
        self._install(host)
        run = self._helper(host, "pytest", "no-such-package-anywhere")
        assert helperenv.command(run) == list(run)

    def test_one_of_the_wrong_version_is_passed_over(self, host):
        self._install(host)
        run = self._helper(host, "pytest<1")
        assert helperenv.command(run) == list(run)

    def test_a_later_rung_that_will_do_beats_an_earlier_that_will_not(
            self, host):
        self._install(host, python="/no/such/python")
        self._install(host, rung="later")
        run = self._helper(host, "pytest")
        assert helperenv.command(run) == [sys.executable, run[-1]]

    def test_a_run_whose_path_has_none_finds_the_users_own(self, host,
                                                           monkeypatch):
        """A cron job's PATH has no ~/.local/bin."""
        monkeypatch.delenv("helperLadder")
        monkeypatch.setenv("PATH", str(host / "bin"))
        monkeypatch.setenv("HOME", str(host))
        (host / ".local" / "bin").mkdir(parents=True)
        self._install(host, rung=".local/bin")
        run = self._helper(host, "pytest")
        assert helperenv.command(run) == [sys.executable, run[-1]]

    def test_an_installed_whisperx_is_ready_without_pipx(self, host,
                                                         monkeypatch):
        self._install(host)
        run = self._helper(host, "pytest")
        monkeypatch.setattr(whisper, "WHISPERX_COMMAND",
                            ("/no/such/pipx", *run[1:]))
        monkeypatch.setattr(whisper, "_WHISPERX_READY", False)
        assert whisper.ready_whisperx(print)
