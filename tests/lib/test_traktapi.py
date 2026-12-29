"""Tests for medialib.lib.traktapi: signing in, keeping the login, and what is
asked again."""

import json
import os
import stat
import time

import pytest

from medialib.lib import traktapi
from medialib.lib.traktapi import Client, TraktError
from medialib.lib.webfetch import Reply

pytestmark = pytest.mark.pure

ANSWER = {"access_token": "new", "refresh_token": "next", "expires_in": 604800}


class _Site:
    """What Trakt answers, one after another; a number is an error's status."""

    def __init__(self, monkeypatch, *answers):
        self.answers = list(answers)
        self.asked = []
        monkeypatch.setattr(traktapi.webfetch, "fetch", self._fetch)

    def _fetch(self, url, params=(), *, method="GET", headers=(), data=None, **_how):
        self.asked.append((method, url, dict(params), data and json.loads(data),
                           [line for line in headers if line.startswith("Auth")]))
        answer = self.answers.pop(0)
        if isinstance(answer, int):
            return Reply(None, "curl: (22) The requested URL returned error: %d" % answer)
        return Reply(json.dumps(answer).encode())


@pytest.fixture
def path(tmp_path):
    return str(tmp_path / "medialib" / "trakt-login.json")


@pytest.fixture
def waits(monkeypatch):
    found = []
    monkeypatch.setattr(traktapi.time, "sleep", found.append)
    monkeypatch.setattr(traktapi.sys.stdin, "isatty", lambda: True, raising=False)
    return found


def _signed_in(path, days=5.0, renew="once"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"access": "old", "renew": renew,
                   "until": time.time() + days * 86400}, handle)


CODE = {"device_code": "d", "user_code": "AB12", "interval": 5, "expires_in": 600,
        "verification_url": "https://auth.trakt.tv/activate"}


def test_a_code_is_shown_and_waited_for(monkeypatch, path, waits, capsys):
    site = _Site(monkeypatch, CODE, 400, 429, ANSWER, {"x": 1})
    assert Client("app", path).get("/some") == {"x": 1}
    said = capsys.readouterr().err
    assert "https://auth.trakt.tv/activate" in said and "AB12" in said
    assert waits == [5, 5, 6]
    assert site.asked[-1][1] == "https://api.trakt.tv/some"
    assert site.asked[-1][4] == ["Authorization: Bearer new"]
    assert all(url.startswith("https://auth.trakt.tv/oauth/device/")
               for _method, url, *_ in site.asked[:-1])


@pytest.mark.skipif(os.name == "nt", reason="Windows keeps no such bits")
def test_the_login_is_its_owner_s_alone(monkeypatch, path, waits):
    _Site(monkeypatch, CODE, ANSWER, [])
    Client("app", path).get("/some")
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    assert os.listdir(os.path.dirname(path)) == ["trakt-login.json"]


@pytest.mark.parametrize("status, why", [(418, "denied"), (410, "not confirmed in time")])
def test_a_code_that_is_refused_ends_the_wait(monkeypatch, path, waits, status, why):
    _Site(monkeypatch, CODE, status)
    with pytest.raises(TraktError, match=why):
        Client("app", path).get("/some")
    assert not os.path.exists(path)


def test_an_application_trakt_does_not_know_is_named_by_its_setting(
        monkeypatch, path, waits):
    _Site(monkeypatch, 401)
    with pytest.raises(TraktError, match="traktClientId"):
        Client("app", path).get("/some")


def test_nobody_is_waited_for_without_a_terminal(monkeypatch, path):
    site = _Site(monkeypatch)
    monkeypatch.setattr(traktapi.sys.stdin, "isatty", lambda: False, raising=False)
    with pytest.raises(TraktError, match="in a terminal"):
        Client("app", path).get("/some")
    assert site.asked == []


def test_a_login_about_to_end_is_renewed_and_kept_before_it_is_used(monkeypatch, path):
    _signed_in(path, days=0.5)
    site = _Site(monkeypatch, ANSWER, 500, 500, 500)
    with pytest.raises(TraktError):
        Client("app", path).get("/some")
    assert site.asked[0][1] == "https://auth.trakt.tv/oauth/token"
    assert site.asked[0][3]["refresh_token"] == "once"
    with open(path, encoding="utf-8") as handle:
        assert json.load(handle)["renew"] == "next"


def test_a_login_another_run_renewed_is_read_again(monkeypatch, path):
    _signed_in(path, days=0.5)
    client = Client("app", path)
    client._login = client._read()
    _signed_in(path, renew="other")
    _Site(monkeypatch, 400, [])
    assert client.get("/some") == []


def test_a_login_that_lasts_does_while_it_cannot_be_renewed(monkeypatch, path):
    _signed_in(path, days=0.5)
    site = _Site(monkeypatch, 503, [])
    Client("app", path).get("/some")
    assert site.asked[-1][4] == ["Authorization: Bearer old"]


def test_a_login_trakt_ended_has_the_user_sign_in_again(monkeypatch, path, waits):
    _signed_in(path, days=-1)
    site = _Site(monkeypatch, 400, CODE, ANSWER, [])
    Client("app", path).get("/some")
    assert site.asked[-1][4] == ["Authorization: Bearer new"]


def test_a_login_that_cannot_be_read_is_an_error(monkeypatch, path):
    os.makedirs(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("{}")
    _Site(monkeypatch)
    with pytest.raises(TraktError, match="cannot be read"):
        Client("app", path).get("/some")


def test_a_list_ends_at_the_first_empty_page(monkeypatch, path):
    _signed_in(path)
    site = _Site(monkeypatch, [1, 2], [3], [])
    assert Client("app", path).pages("/list") == [1, 2, 3]
    assert [asked[2]["page"] for asked in site.asked] == [1, 2, 3]


def test_a_list_that_is_not_given_in_pages_is_read_once(monkeypatch, path):
    _signed_in(path)
    _Site(monkeypatch, [1, 2], [1, 2])
    assert Client("app", path).pages("/list") == [1, 2]


def test_a_read_is_asked_again_and_an_addition_only_where_nothing_was_added(
        monkeypatch, path):
    _signed_in(path)
    site = _Site(monkeypatch, 502, 429, ["here"], 429, {}, 502)
    client = Client("app", path)
    assert client.get("/some") == ["here"]
    assert client.post("/add", {"movies": []}) == {}
    with pytest.raises(TraktError) as error:
        client.post("/add", {"movies": []})
    assert error.value.status == 502 and site.answers == []


def test_a_login_that_is_not_accepted_says_what_to_do(monkeypatch, path):
    _signed_in(path)
    _Site(monkeypatch, 401)
    with pytest.raises(TraktError, match="Delete .* to sign in"):
        Client("app", path).get("/some")


def test_an_account_has_a_login_of_its_own(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    names = {os.path.basename(traktapi.login_file(name)) for name in ("", "Ann", "../b")}
    assert names == {"trakt-login.json", "trakt-login-ann.json", "trakt-login-.._b.json"}


def test_without_an_application_there_is_no_client(monkeypatch):
    monkeypatch.delenv("traktClientId", raising=False)
    assert traktapi.from_settings() is None
    monkeypatch.setenv("traktClientId", "app")
    assert traktapi.from_settings("ann") is not None
