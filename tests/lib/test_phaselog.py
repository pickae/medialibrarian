"""What a run says of its phases: the four situations, each said its own way
at each verbosity."""

from __future__ import annotations

import pytest

from medialib.lib import phaselog, runlog, safety
from medialib.lib.phaselog import Phase, Status


@pytest.fixture
def lines(monkeypatch):
    """What the run says, through runlog as a command's ``log`` does."""
    said: list[str] = []
    monkeypatch.setattr(runlog, "_write_text",
                        lambda text, _stream: said.append(text))
    monkeypatch.setattr(runlog, "_info_keep", lambda *_a: None)
    return said


@pytest.fixture
def verbose(monkeypatch):
    monkeypatch.setenv("LOG_VERBOSITY", "verbose")


class TestLeftOut:
    def test_an_omitted_phase_is_not_said(self, lines):
        assert phaselog.omitted("cleaning up", "-o junk") is Status.OFF
        assert lines == []

    def test_nor_one_never_opted_in_to(self, lines):
        assert phaselog.not_opted_in("converting", "-x") is Status.OFF
        assert lines == []

    def test_under_v_both_are(self, lines, verbose):
        phaselog.omitted("cleaning up", "-o junk")
        phaselog.not_opted_in("converting", "-x")
        assert lines == ["Phase: cleaning up - OMITTED (-o junk)",
                         "Phase: converting - not opted in (-x)"]


class TestMissing:
    def test_a_missing_tool_is_said(self, lines):
        assert phaselog.missing("chapters", "curl is not installed") \
            is Status.MISSING
        assert lines == ["Phase: chapters - SKIPPED (curl is not installed)"]

    def test_but_not_under_q(self, lines, monkeypatch):
        monkeypatch.setenv("LOG_VERBOSITY", "quiet")
        phaselog.missing("chapters", "curl is not installed")
        assert lines == []


class TestKnownWork:
    def test_nothing_to_do_is_said_at_once(self, lines):
        with Phase("joining", work=[]) as phase:
            lines.append("body")
        assert phase.status is Status.IDLE
        assert lines == ["Phase: joining - nothing to do", "body"]

    def test_work_is_said_at_its_start(self, lines):
        with Phase("joining", work=2) as phase:
            runlog.log("  Joined: one")
        assert phase.status is Status.WORK
        assert lines == ["Phase: joining", "  Joined: one"]

    def test_under_v_its_end_is_said_too(self, lines, verbose):
        with Phase("joining", work=True):
            pass
        assert lines[0] == "Phase: joining"
        assert lines[1].startswith("Phase: joining - done in ")


class TestLazy:
    def test_a_phase_that_says_nothing_had_nothing_to_do(self, lines):
        with Phase("cleaning up names") as phase:
            pass
        assert phase.status is Status.IDLE
        assert lines == ["Phase: cleaning up names - nothing to do"]

    def test_its_line_waits_for_its_first(self, lines):
        with Phase("tagging") as phase:
            runlog.log("Tagging tracks: ./film.mkv")
            runlog.log("Tagging tracks: ./other.mkv")
        assert phase.status is Status.WORK
        assert lines == ["Phase: tagging", "Tagging tracks: ./film.mkv",
                         "Tagging tracks: ./other.mkv"]

    def test_a_v_line_is_not_work_without_v(self, lines):
        with Phase("sorting") as phase:
            runlog.detail("left alone: ./film.mkv")
        assert phase.status is Status.IDLE
        assert lines == ["Phase: sorting - nothing to do"]

    def test_a_silent_change_is_work(self, lines, tmp_path):
        source = tmp_path / "FILM.MKV"
        source.touch()
        with Phase("lower-casing") as phase:
            safety.safe_rename(str(source), str(tmp_path / "FILM.mkv"))
        assert phase.status is Status.WORK
        assert lines == ["Phase: lower-casing"]

    def test_a_removal_is_work_but_a_missing_file_is_not(self, lines,
                                                         tmp_path):
        with Phase("junk") as phase:
            safety.remove_quietly(str(tmp_path / "never-there"))
        assert phase.status is Status.IDLE
        junk = tmp_path / "junk.nfo"
        junk.touch()
        with Phase("junk") as phase:
            safety.remove_quietly(str(junk))
        assert phase.status is Status.WORK

    def test_under_v_it_is_said_at_once_and_its_end_tells(self, lines,
                                                          verbose):
        with Phase("sorting"):
            pass
        with Phase("tagging"):
            runlog.log("Tagging tracks: ./film.mkv")
        assert lines[:3] == ["Phase: sorting",
                             "Phase: sorting - nothing to do",
                             "Phase: tagging"]
        assert lines[3] == "Tagging tracks: ./film.mkv"
        assert lines[4].startswith("Phase: tagging - done in ")

    def test_an_inner_phase_with_work_says_the_outer_first(self, lines):
        with Phase("layout") as outer, Phase("junk", work=1):
            pass
        assert outer.status is Status.WORK
        assert lines == ["Phase: layout", "Phase: junk"]

    def test_an_idle_inner_phase_is_no_work_of_the_outer(self, lines):
        with Phase("layout") as outer, Phase("junk"):
            pass
        assert outer.status is Status.IDLE
        assert lines == ["Phase: junk - nothing to do",
                         "Phase: layout - nothing to do"]

    def test_a_line_from_another_thread_is_not_the_phase(self, lines):
        import threading

        with Phase("sorting") as phase:
            other = threading.Thread(target=runlog.log, args=("elsewhere",))
            other.start()
            other.join()
        assert phase.status is Status.IDLE
        assert lines == ["elsewhere", "Phase: sorting - nothing to do"]

    def test_an_exception_says_no_ending(self, lines):
        with pytest.raises(SystemExit), Phase("sorting"):
            raise SystemExit(1)
        assert lines == []
