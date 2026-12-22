"""The white box for medialib/lib/webqueue.py: requests to one site spaced a
gap apart, the gap drawn afresh each time within the jitter, and requests to
different sites never waiting on each other."""

import os
import subprocess
import sys
import threading

import pytest

from medialib.lib import webqueue

pytestmark = pytest.mark.pure


class _Clock:
    def __init__(self):
        self.time = 100.0
        self.slept = []

    def now(self):
        return self.time

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.time += seconds


def _pacer(clock, seconds=5.0, jitter=0.0, draws=None):
    drawn = iter(draws or [])
    return webqueue.Pacer(seconds, jitter, now=clock.now, sleep=clock.sleep,
                          draw=lambda low, high: next(drawn))


@pytest.mark.parametrize("url, host", [
    ("https://www.Example.org/a?b=c", "example.org"),
    ("http://example.org:8080/", "example.org"),
    ("https://api.themoviedb.org/3/search", "api.themoviedb.org"),
    ("example.org", "example.org"),
    ("ytsearch5:a song", ""),
    ("", ""),
])
def test_a_site_is_its_host(url, host):
    assert webqueue.host_of(url) == host


def test_the_first_request_goes_straight_out():
    clock = _Clock()
    _pacer(clock).wait("https://a.example/1")
    assert clock.slept == []


def test_each_request_after_it_waits_out_its_gap():
    clock = _Clock()
    pacer = _pacer(clock, 5.0, 2.0, draws=[0.0, 1.5, -2.0])
    for page in range(3):
        pacer.wait("https://a.example/%d" % page)
    assert clock.slept == [6.5, 3.0]


def test_another_site_is_asked_at_once():
    clock = _Clock()
    pacer = _pacer(clock, 5.0)
    pacer.wait("https://a.example/1")
    pacer.wait("https://images.a.example/cover.jpg")
    pacer.wait("https://b.example/1")
    assert clock.slept == []


def test_two_sources_asking_one_site_share_its_gap():
    clock = _Clock()
    _pacer(clock, 5.0).wait("https://a.example/search")
    _pacer(clock, 2.0).wait("https://www.a.example/page")
    assert clock.slept == [2.0]


def test_time_already_spent_is_not_waited_again():
    clock = _Clock()
    pacer = _pacer(clock, 5.0)
    pacer.wait("https://a.example/1")
    clock.time += 4.0
    pacer.wait("https://a.example/2")
    assert clock.slept == [pytest.approx(1.0)]


def test_a_request_recorded_from_elsewhere_is_waited_out():
    """A language model's fetch is only recorded, but the code's next request
    to the same site waits out its gap from it."""
    clock = _Clock()
    webqueue.record("https://a.example/what-the-model-read", at=clock.time)
    clock.time += 1.0
    _pacer(clock, 5.0).wait("https://a.example/1")
    assert clock.slept == [pytest.approx(4.0)]


def test_a_site_that_asks_for_quiet_gets_it_from_everyone():
    webqueue.rest("https://a.example/", 60)
    assert webqueue.Pacer(0).ready_in("https://www.a.example/1"
                                      ) == pytest.approx(60, abs=1)
    webqueue.rest("https://a.example/", 10 * webqueue.RETAIN)
    assert 60 < webqueue.Pacer(0).ready_in("https://a.example/"
                                           ) <= webqueue.RETAIN


def _complain(at, asked=0.0, url="https://a.example/"):
    return webqueue.complained(url, asked, at=at)


def test_a_site_that_keeps_complaining_is_left_alone_longer_each_time():
    at, rests = 100.0, []
    for _ in range(6):
        rests.append(_complain(at))
        at += rests[-1] + 1
    assert rests == [30, 120, 480, 1920, 3600, 3600]


def test_a_site_is_believed_about_how_long():
    assert _complain(100.0, asked=7.0) == 7.0
    # But not where it complains again right after what it asked for.
    assert _complain(110.0, asked=7.0) == 120.0


def test_complaints_of_requests_already_sent_count_once():
    assert _complain(100.0) == 30.0
    assert _complain(110.0) == 20.0
    assert _complain(131.0) == 120.0


def test_an_answer_after_the_rest_starts_the_count_over():
    _complain(100.0)
    webqueue.answered("https://a.example/late", at=110.0)
    assert webqueue.resting(at=110.0) == {"a.example": 20.0}
    webqueue.answered("https://a.example/", at=131.0)
    assert _complain(132.0) == 30.0


def test_a_short_rest_is_waited_out_and_a_long_one_is_not():
    clock = _Clock()
    pacer = _pacer(clock)
    _complain(clock.time, asked=20.0)
    assert pacer.ready_in("https://a.example/") == 20.0
    pacer.wait("https://a.example/1")
    assert clock.slept == [20.0]
    _complain(clock.time, asked=300.0)
    with pytest.raises(webqueue.SiteResting, match="a.example"):
        pacer.wait("https://www.a.example/2")
    pacer.wait("https://b.example/")
    assert clock.slept == [20.0]


@pytest.mark.parametrize("status,stderr,closed", [
    (22, b"curl: (22) The requested URL returned error: 429", True),
    (22, b"curl: (22) The requested URL returned error: 503", True),
    (22, b"curl: (22) The requested URL returned error: 404", False),
    (6, b"curl: (6) Could not resolve host", False),
    (0, b"", False),
])
def test_a_curls_outcome_is_heard(status, stderr, closed):
    webqueue.heard("https://a.example/", subprocess.CompletedProcess(
        [], status, b"", stderr))
    assert ("a.example" in webqueue.resting()) is closed


@pytest.mark.parametrize("stderr, gone", [
    (b"curl: (22) The requested URL returned error: 404", True),
    (b"curl: (22) The requested URL returned error: 500", False),
    (b"curl: (28) Operation timed out", False),
])
def test_a_page_that_is_not_there_is_an_answer(stderr, gone):
    assert webqueue.not_there(
        subprocess.CompletedProcess([], 22, b"", stderr)) is gone


def test_a_rest_in_the_file_is_every_process_own(tmp_path):
    path = str(tmp_path / "queue.sqlite")
    script = ("import sys; from medialib.lib import webqueue; "
              "webqueue.use(sys.argv[1]); "
              "webqueue.complained('https://a.example/', 500, at=100.0)")
    subprocess.run([sys.executable, "-c", script, path], check=True)
    webqueue.use(path)
    assert webqueue.resting(at=200.0) == {"a.example": 400.0}
    webqueue.answered("https://a.example/", at=700.0)
    assert webqueue.resting(at=200.0) == {}


def test_ready_in_says_the_wait_without_taking_a_slot():
    clock = _Clock()
    pacer = _pacer(clock, 5.0)
    assert pacer.ready_in("https://a.example/") == 0.0
    pacer.wait("https://a.example/1")
    clock.time += 2.0
    assert pacer.ready_in("https://a.example/2") == pytest.approx(3.0)
    assert pacer.ready_in("https://b.example/") == 0.0
    assert clock.slept == []


def test_a_site_leaves_the_queue_once_its_gap_cannot_matter():
    clock = _Clock()
    pacer = _pacer(clock, 5.0)
    pacer.wait("https://a.example/1")
    clock.time += webqueue.RETAIN + 1
    pacer.ready_in("https://b.example/")
    assert "a.example" not in webqueue._store()._last


def test_forget_lets_the_next_request_straight_out():
    clock = _Clock()
    pacer = _pacer(clock, 5.0)
    pacer.wait("https://a.example/1")
    webqueue.forget()
    pacer.wait("https://a.example/2")
    assert clock.slept == []


def _table(tmp_path, monkeypatch, text):
    path = tmp_path / "paces.tsv"
    path.write_text(text, encoding="utf-8")
    monkeypatch.setenv(webqueue.TABLE_VARIABLE, str(path))
    return path


def test_the_shipped_table_reads_whole():
    shipped = webqueue.read_table(webqueue.table_path())
    with open(webqueue.table_path(), encoding="utf-8") as handle:
        rows = [line for line in handle
                if line.strip() and not line.startswith("#")]
    assert len(shipped) == len(rows)
    assert shipped["*"] == webqueue.DEFAULT_PACE


def test_the_shipped_table_tells_a_liberal_site_from_a_strict_one():
    api = webqueue.pace_of("https://api.themoviedb.org/3/search/movie")
    images = webqueue.pace_of("https://is1-ssl.mzstatic.com/image/a.jpg")
    volunteers = webqueue.pace_of("http://www.dvdcompare.net/comparisons/")
    assert api.gap < images.gap < volunteers.gap
    assert api.jitter == 0


def test_a_host_takes_the_row_of_the_nearest_site_above_it(tmp_path,
                                                          monkeypatch):
    _table(tmp_path, monkeypatch,
           "*\t2\t0.5\nexample.org\t4\t1\ncovers.example.org\t1\t0\n")
    assert webqueue.pace_of("https://example.org/") == (4.0, 1.0)
    assert webqueue.pace_of("https://api.example.org/") == (4.0, 1.0)
    assert webqueue.pace_of("https://covers.example.org/1.jpg") == (1.0, 0.0)
    assert webqueue.pace_of("https://an.example.org.evil/") == (2.0, 0.5)
    assert webqueue.pace_of("https://elsewhere.example/") == (2.0, 0.5)


def test_a_row_that_cannot_be_read_is_skipped(tmp_path, monkeypatch):
    _table(tmp_path, monkeypatch,
           "# site\tgap\tjitter\n\na.example\t3\n"
           "b.example\tslow\t1\nc.example\t1\t2\nd.example\t3\t1\n")
    assert webqueue.read_table(webqueue.table_path()) == {
        "d.example": (3.0, 1.0)}
    # And without a "*" row, a site no row covers is asked at the default.
    assert webqueue.pace_of("https://a.example/") == webqueue.DEFAULT_PACE


def test_an_edited_table_is_read_again(tmp_path, monkeypatch):
    path = _table(tmp_path, monkeypatch, "a.example\t3\t0\n")
    assert webqueue.pace_of("https://a.example/").gap == 3.0
    path.write_text("a.example\t7\t0\n", encoding="utf-8")
    os.utime(str(path), (1, 1))
    assert webqueue.pace_of("https://a.example/").gap == 7.0


def test_a_pacer_given_no_pace_asks_each_site_at_its_own(tmp_path,
                                                         monkeypatch):
    _table(tmp_path, monkeypatch, "slow.example\t5\t0\nfast.example\t1\t0\n")
    clock = _Clock()
    pacer = webqueue.Pacer(now=clock.now, sleep=clock.sleep)
    for _page in range(2):
        pacer.wait("https://slow.example/")
        pacer.wait("https://fast.example/")
    assert clock.slept == [5.0]
    assert pacer.ready_in("https://slow.example/") == 5.0
    assert pacer.ready_in("https://fast.example/") == 1.0


def test_two_threads_queue_for_the_same_site():
    """Each takes a slot of its own, one gap after the one before, so the
    third waits two gaps and not one."""
    clock = _Clock()
    lock = threading.Lock()
    slept = []

    def sleep(seconds):
        with lock:
            slept.append(seconds)

    pacer = webqueue.Pacer(5.0, now=clock.now, sleep=sleep)
    threads = [threading.Thread(target=pacer.wait, args=("https://a.example/",))
               for _thread in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(slept) == [5.0, 10.0]


def test_the_queue_in_a_file_is_shared_with_another_process(tmp_path):
    """A request another process sent is in the file, and this one waits it
    out."""
    path = str(tmp_path / "queue.sqlite")
    webqueue.use(path)
    script = ("import sys; from medialib.lib import webqueue; "
              "webqueue.use(sys.argv[1]); "
              "webqueue.record('https://a.example/', at=float(sys.argv[2]))")
    clock = _Clock()
    subprocess.run([sys.executable, "-c", script, path, str(clock.time)],
                   check=True)
    pacer = _pacer(clock, 5.0)
    pacer.wait("https://a.example/1")
    pacer.wait("https://b.example/1")
    assert clock.slept == [5.0]


def test_interleave_spreads_each_site_over_the_run():
    items = ["a/1", "a/2", "a/3", "a/4", "b/1", "b/2", "c/1"]
    order = webqueue.interleave(items, lambda item: "https://%s.example/%s"
                                % tuple(item.split("/")))
    assert order == ["a/1", "b/1", "a/2", "c/1", "a/3", "b/2", "a/4"]


def test_interleave_keeps_one_sites_order():
    items = ["https://a.example/%d" % n for n in range(5)]
    assert webqueue.interleave(items, str) == items
