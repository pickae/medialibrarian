"""How a request is told to curl, and what is made of the answer."""

from __future__ import annotations

import subprocess

import pytest

from medialib.lib import webfetch, webqueue

pytestmark = pytest.mark.pure


class _Pacer:
    def __init__(self, resting: bool = False) -> None:
        self.waited: list = []
        self.resting = resting

    def wait(self, url: str) -> None:
        self.waited.append(url)
        if self.resting:
            raise webqueue.SiteResting("e.test", 60)


@pytest.fixture
def curl(monkeypatch):
    """What curl was told, and the answer it gives."""
    class Curl:
        argv: list = []
        config = ""
        answer = (0, b"body", b"")
        heard: list = []

    said = Curl()
    said.heard = []

    def run(argv, input=b"", **_kwargs):
        said.argv, said.config = argv, input.decode()
        return subprocess.CompletedProcess(argv, *said.answer)

    monkeypatch.setattr(webfetch.subprocess, "run", run)
    monkeypatch.setattr(webqueue, "heard",
                        lambda url, _done: said.heard.append(url))
    return said


def test_nothing_of_a_request_is_in_argv(curl):
    reply = webfetch.fetch("https://e.test/a", [("key", "s3cret")],
                           headers=["X-Token: t"])
    assert reply.text == "body"
    assert curl.argv == ["curl", "--config", "-"]
    assert 'data-urlencode = "key=s3cret"' in curl.config
    assert 'header = "X-Token: t"' in curl.config
    assert "\nget\n" in curl.config


def test_a_form_is_posted_in_the_body(curl):
    webfetch.fetch("https://e.test/a", [("q", "x")], method="POST")
    assert 'request = "POST"' in curl.config
    assert "\nget\n" not in curl.config


def test_a_site_is_waited_for_and_heard(curl):
    pacer = _Pacer()
    webfetch.fetch("https://e.test/a", pacer=pacer)
    assert pacer.waited == curl.heard == ["https://e.test/a"]


def test_a_server_of_the_users_own_is_neither(curl):
    webfetch.fetch("http://plex:32400/a", own=True)
    assert curl.heard == []


def test_a_resting_site_is_no_answer_and_is_not_asked(curl):
    reply = webfetch.fetch("https://e.test/a", pacer=_Pacer(resting=True))
    assert reply.body is None and reply.error and not reply.not_there
    assert curl.argv == []


@pytest.mark.parametrize("status, there", [(404, True), (500, False)])
def test_an_error_says_whether_the_thing_exists(curl, status, there):
    curl.answer = (22, b"", b"curl: (22) The requested URL returned error: %d"
                   % status)
    reply = webfetch.fetch("https://e.test/a")
    assert reply.body is None and reply.text is None
    assert str(status) in reply.error
    assert reply.not_there is there
