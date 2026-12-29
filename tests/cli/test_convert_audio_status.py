"""convert-audio's live status row and its per-file line.

What the row is DRAWN with has its own file; this is the content convert-audio
supplies, the erase/re-pin dance around each line it prints, and the settlement a
worker process has to be handed before it can join in.
"""


import pytest

from medialib.cli import convert_audio as ca
from medialib.lib import console, statusline, workerpool

pytestmark = pytest.mark.fs

# 11647.5 audio seconds encoded in 187 wall-clock seconds -> 62.3x.
NOW = 1_800_000_000
ELAPSED = 187
ENCODED = "11647.500"


@pytest.fixture
def counters(tmp_path, monkeypatch):
    """A run 187 seconds in, 12 of 80 jobs done, on a host that has flock."""
    monkeypatch.setattr(ca.time, "time", lambda: float(NOW))
    monkeypatch.setenv("HAVE_FLOCK", "1")
    progress = tmp_path / "progress"
    duration = tmp_path / "duration"
    total = tmp_path / "total"
    progress.write_text("12\n")
    duration.write_text(ENCODED + "\n")
    total.write_text("80\n")
    made = ca.Counters(console.Console(str(tmp_path)), str(duration),
                       str(total), NOW - ELAPSED)
    made.progress = progress
    made.duration = duration
    made.total = total
    return made


@pytest.fixture
def still_loading(counters, tmp_path, monkeypatch):
    """The same run with its queue still loading: the total is not written yet,
    so nothing may claim a position in it."""
    monkeypatch.setattr(counters, "total_file", str(tmp_path / "total-later"))
    return counters


class TestStatusRow:

    def test_the_row_reports_the_position_the_audio_and_the_speed_up(
            self, counters):
        assert counters.status_text() == (
            "  encoding 12/80 jobs: elapsed 3:07  encoded 3:14:08"
            "  62.3x realtime")

    def test_the_row_offers_no_ETA(self, counters):
        """The remaining jobs are files of unknown length - a queue with two jobs
        left can hold ten seconds of work or ten hours - so extrapolating from
        the position in it would be inventing a number."""
        assert "ETA" not in counters.status_text()

    def test_without_flock_it_states_the_workload_and_claims_no_position(
            self, counters, monkeypatch):
        """The counter can lose increments without the lock, so the row says how
        much work there is rather than a position it cannot vouch for - as the
        counted prefix does for the file lines."""
        monkeypatch.setenv("HAVE_FLOCK", "")
        assert counters.status_text() == (
            "  encoding 80 jobs: elapsed 3:07  encoded 3:14:08"
            "  62.3x realtime")

    def test_a_queue_still_loading_counts_without_a_denominator(
            self, still_loading):
        """While the run is still planning, the total it would divide by does not
        exist yet, so the only honest position is the one the counter has
        counted so far."""
        assert still_loading.status_text() == (
            "  encoding 12 jobs: elapsed 3:07  encoded 3:14:08"
            "  62.3x realtime")

    def test_a_duration_caught_mid_rewrite_reads_as_zero(self, counters):
        """The counters are read live, while the workers are rewriting them, so a
        value caught mid-write must read as nothing rather than break the row."""
        counters.duration.write_text("")
        assert counters.status_text() == (
            "  encoding 12/80 jobs: elapsed 3:07  encoded 0:00"
            "  0.00x realtime")

    def test_a_queue_position_caught_mid_rewrite_reads_as_zero(self, counters):
        counters.progress.write_text("")
        assert counters.status_text() == (
            "  encoding 0/80 jobs: elapsed 3:07  encoded 3:14:08"
            "  62.3x realtime")

    def test_a_total_caught_mid_rewrite_reads_as_not_counted_yet(self,
                                                                 counters):
        """An empty total is the queue still loading, not zero jobs: a run with
        zero jobs would never draw a row."""
        open(counters.total_file, "w").close()
        assert counters.status_text() == (
            "  encoding 12 jobs: elapsed 3:07  encoded 3:14:08"
            "  62.3x realtime")

    def test_a_row_drawn_at_the_start_divides_by_no_elapsed_time(
            self, counters):
        counters.run_start_epoch = NOW
        counters.progress.write_text("1\n")
        assert counters.status_text() == (
            "  encoding 1/80 jobs: elapsed 0:00  encoded 3:14:08"
            "  0.00x realtime")


DONE_ROW = ("  encoding 80/80 jobs done: elapsed 3:07  encoded 3:14:08"
            "  62.3x realtime")


class TestEncodingDone:
    """Every job past its encoding: what is left is the chapters, covers and
    tags hung on the last outputs, so the row says its last word where the
    encoding ended and is not drawn under what follows."""

    @pytest.fixture
    def last_job(self, counters):
        """The run with every job counted and all but one past its encoding."""
        counters.progress.write_text("80\n")
        counters.console.set("past_encoding", 79)
        return counters

    def test_the_clock_and_speed_stop_where_the_last_encode_ended(
            self, last_job, monkeypatch):
        with last_job.job(), last_job.encoding():
            pass
        monkeypatch.setattr(ca.time, "time", lambda: float(NOW + 600))
        assert last_job.status_text() == DONE_ROW

    def test_the_final_row_stands_above_what_the_job_does_next(
            self, last_job, capsys, monkeypatch):
        monkeypatch.setattr(statusline.state, "row", "1")
        last_job.console.show(last_job.status_text)
        capsys.readouterr()
        with last_job.job():
            with last_job.encoding():
                pass
            last_job.console.write("==> Improving chapters\n")
        last_job.console.hide()
        assert capsys.readouterr().err == (
            "\r" + DONE_ROW + "\033[K\n"
            "\r\033[K==> Improving chapters\n")

    def test_off_a_terminal_the_final_row_is_said_once(
            self, last_job, capsys, monkeypatch):
        monkeypatch.setattr(statusline.state, "row", "")
        last_job.console.show(last_job.status_text)
        capsys.readouterr()
        with last_job.job(), last_job.encoding():
            pass
        last_job.console.tick()
        last_job.console.hide()
        assert capsys.readouterr().err == DONE_ROW + "\n"

    def test_a_job_counted_but_not_yet_encoding_keeps_the_row(
            self, last_job, monkeypatch):
        """Another job's encode may end between a job's counted line and the
        start of its own encode."""
        last_job.console.set("past_encoding", 78)
        with last_job.job(), last_job.encoding():
            pass
        monkeypatch.setattr(ca.time, "time", lambda: float(NOW + 13))
        assert last_job.status_text() == (
            "  encoding 80/80 jobs: elapsed 3:20  encoded 3:14:08"
            "  58.2x realtime")

    def test_a_last_job_with_nothing_to_encode_ends_it_too(self, last_job):
        last_job.console.set("past_encoding", 78)
        with last_job.job(), last_job.encoding():
            pass
        with last_job.job():
            assert "done" not in last_job.status_text()
        assert last_job.status_text() == DONE_ROW

    def test_a_queue_of_nothing_but_skips_never_claims_an_encode_done(
            self, last_job):
        with last_job.job():
            pass
        assert "done" not in last_job.status_text()


class TestPerFileLine:
    """What keeps the row AT THE BOTTOM while the per-file reports scroll past
    above it: every worker erases the row before printing its own line and
    re-pins it underneath afterwards."""

    def test_the_line_carries_the_queue_position(self, counters, capsys):
        counters.progress.write_text("11\n")
        counters.report_progress("track12.m4a")
        assert capsys.readouterr().err == "[12/80] Converting: track12.m4a\n"

    def test_the_line_advanced_the_shared_counter(self, counters):
        counters.progress.write_text("11\n")
        counters.report_progress("track12.m4a")
        assert counters.progress.read_text() == "12\n"

    def test_a_queue_still_loading_prints_the_count_without_a_denominator(
            self, still_loading, capsys):
        """The total is not a promise until the last file is planned, so a line
        printed before then carries the count alone."""
        still_loading.progress.write_text("11\n")
        still_loading.report_progress("track12.m4a")
        assert capsys.readouterr().err == "[12] Converting: track12.m4a\n"

    def test_the_row_is_erased_for_the_line_and_re_pinned_underneath_it(
            self, counters, capsys, monkeypatch):
        monkeypatch.setattr(statusline.state, "row", "1")
        counters.console.render = counters.status_text
        counters.console.pinned = True
        counters.progress.write_text("11\n")
        counters.report_progress("track12.m4a")
        assert capsys.readouterr().err == (
            "\r\033[K"
            "[12/80] Converting: track12.m4a\n"
            "\r  encoding 12/80 jobs: elapsed 3:07  encoded 3:14:08"
            "  62.3x realtime\033[K")

    def test_off_a_terminal_a_line_brings_no_row_with_it(self, counters,
                                                         capsys, monkeypatch):
        """Off a terminal the row is a periodic heartbeat rather than a fixed
        row, so a worker neither erases anything nor re-prints it after its own
        line: a redirected run's log gets one line per file, not two."""
        monkeypatch.setattr(statusline.state, "row", "")
        counters.progress.write_text("11\n")
        counters.report_progress("track12.m4a")
        assert capsys.readouterr().err == "[12/80] Converting: track12.m4a\n"

    def test_off_a_terminal_the_line_itself_is_unchanged(self, counters,
                                                         capsys, monkeypatch):
        monkeypatch.setattr(statusline.state, "row", "")
        counters.progress.write_text("12\n")
        counters.report_progress("track13.m4a")
        assert capsys.readouterr().err == "[13/80] Converting: track13.m4a\n"


class _Reporter:
    """A job whose whole work is saying what the row looked like where it ran."""

    def __init__(self, seen_file: str) -> None:
        self.seen_file = seen_file

    def encode(self, item: str) -> None:
        row, cols, _interval = statusline.status_geometry()
        with open(self.seen_file, "w") as seen:
            seen.write("%s %s" % (row or "-", cols))


class TestTheRowInAWorkerProcess:
    """The row is settled once, in the run's own process, and the lines that
    displace it are printed by the workers - which on any host whose start method
    is ``forkserver`` or ``spawn`` are fresh interpreters that share none of it."""

    def test_a_worker_encodes_against_the_row_the_run_settled(
            self, tmp_path, monkeypatch):
        """Without this a worker believes there is no terminal, erases nothing,
        and prints its "Converting:" line onto the end of the pinned row."""
        monkeypatch.setattr(statusline.state, "row", "1")
        monkeypatch.setattr(statusline.state, "cols", 96)
        seen = tmp_path / "seen"
        workerpool.map(["track1.m4a"], 2, _Reporter(str(seen)).encode)
        assert seen.read_text() == "1 96"

    def test_off_a_terminal_a_worker_is_handed_no_row_either(
            self, tmp_path, monkeypatch):
        monkeypatch.setattr(statusline.state, "row", "")
        monkeypatch.setattr(statusline.state, "cols", 1000)
        seen = tmp_path / "seen"
        workerpool.map(["track1.m4a"], 2, _Reporter(str(seen)).encode)
        assert seen.read_text() == "- 1000"
