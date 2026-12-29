"""Trakt's HTTP API, asked as one account: signing in, reading its lists page by
page, and adding to them.

An application is registered at Trakt once, and ``traktClientId`` is its id. The
account is signed in from a terminal: Trakt gives a short code, the user types it
on Trakt's site, and the login that comes back is kept in a file of its own
beside the settings, which only its owner can read. No password is ever asked
for here.

A login lasts some days and is renewed with a second key, which works ONCE:
Trakt gives a new one with each renewal. So a renewed login is written down
before it is used, and one that another run renewed meanwhile is read again.

Trakt gives a list in pages, and says that neither the number of pages nor the
length of one can be relied on: a list ends at the first page that is empty.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time

from medialib.lib import runlog, safety, settings, webfetch, webqueue

__all__ = ["Client", "TraktError", "from_settings", "login_file"]

_API = "https://api.trakt.tv"
_AUTH = "https://auth.trakt.tv"

_AGENT = "medialibrarian/1.0"

_PACER = webqueue.Pacer()

# The most entries Trakt gives in one page.
_PAGE = 250

# How often a request is made that Trakt was too busy for.
_ATTEMPTS = 3

# A login is renewed when it has less than this many seconds left, so that none
# ends in the middle of a run.
_RENEW_BEFORE = 24 * 3600

# Where an application without a page of its own has its users sent.
_NOWHERE = "urn:ietf:wg:oauth:2.0:oob"

# What the answers to a code that is not confirmed mean, where waiting is over.
_REFUSED = {404: "Trakt does not know the code any more",
            409: "the code was used already",
            410: "the code was not confirmed in time",
            418: "the request was denied on Trakt"}

_STATUS = re.compile(r"returned error: (\d{3})")


class TraktError(Exception):
    """Trakt could not be asked, or would not do it. ``status`` is the HTTP
    status it answered with, 0 where none came."""

    def __init__(self, message: str, status: int = 0) -> None:
        super().__init__(message)
        self.status = status


def login_file(name: str = "") -> str:
    """Where the login of an account is kept: the one named, or the one that is
    used where none is."""
    name = re.sub(r"[^\w.-]", "_", name.casefold())
    return os.path.join(settings.config_home(),
                        "trakt-login%s.json" % (name and "-" + name))


class Client:

    def __init__(self, client_id: str, path: str) -> None:
        self._client_id = client_id
        self._path = path
        self._login: dict = {}

    # --- asking

    def _send(self, address: str, params=(), method: str = "GET", body=None,
              token: str = ""):
        """One request, as the JSON it is answered with."""
        headers = ["Content-Type: application/json", "trakt-api-version: 2",
                   "trakt-api-key: " + self._client_id]
        if token:
            headers.append("Authorization: Bearer " + token)
        reply = webfetch.fetch(
            address, params, method=method, headers=headers, pacer=_PACER,
            agent=_AGENT, seconds=120,
            data=None if body is None else json.dumps(body))
        if reply.body is None:
            found = _STATUS.search(reply.error)
            raise TraktError("%s: %s" % (address, reply.error),
                             int(found.group(1)) if found else 0)
        try:
            return json.loads(reply.body)
        except ValueError as error:
            raise TraktError("%s: not an answer from Trakt (%s)"
                             % (address, error)) from error

    def _ask(self, path: str, params=(), body=None):
        """``path`` as the account. One Trakt was too busy for is asked again -
        but nothing is added twice: only where it says that it did not look."""
        token = self._token()
        for attempt in range(1, _ATTEMPTS + 1):
            try:
                return self._send(_API + path, params,
                                  "GET" if body is None else "POST", body, token)
            except TraktError as error:
                if error.status == 401:
                    raise TraktError(
                        "Trakt does not accept the login any more. Delete \"%s\" "
                        "and run this again to sign in" % self._path, 401) from error
                again = error.status == 429 or body is None and error.status >= 500
                if attempt == _ATTEMPTS or not again:
                    raise
        raise AssertionError("not reached")

    def get(self, path: str):
        return self._ask(path)

    def pages(self, path: str) -> list:
        """The whole of a list."""
        found: list = []
        last: list = []
        number = 1
        while True:
            page = self._ask(path, (("page", number), ("limit", _PAGE)))
            if not isinstance(page, list):
                raise TraktError("%s: not a list" % path)
            # The same page again is a list that is not given in pages.
            if not page or page == last:
                return found
            found += page
            last = page
            number += 1

    def post(self, path: str, body: dict) -> dict:
        reply = self._ask(path, body=body)
        return reply if isinstance(reply, dict) else {}

    def account(self) -> tuple[str, str]:
        """The account that is signed in, as (id, name)."""
        user = self.get("/users/settings").get("user") or {}
        name = str(user.get("username") or "")
        return str((user.get("ids") or {}).get("slug") or name), name

    # --- signing in

    def _token(self) -> str:
        if not self._login:
            self._login = self._read()
        if not self._login:
            self._sign_in()
        elif self._login["until"] - time.time() < _RENEW_BEFORE:
            self._renew()
        return self._login["access"]

    def _read(self) -> dict:
        if not os.path.lexists(self._path):
            return {}
        try:
            with open(self._path, encoding="utf-8") as handle:
                login = json.load(handle)
            return {"access": str(login["access"]), "renew": str(login["renew"]),
                    "until": float(login["until"])}
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise TraktError('"%s" cannot be read: %s. Delete it to sign in again'
                             % (self._path, error)) from error

    def _keep(self, answer: dict) -> None:
        try:
            login = {"access": answer["access_token"],
                     "renew": answer["refresh_token"],
                     "until": time.time() + float(answer["expires_in"])}
        except (KeyError, TypeError, ValueError) as error:
            raise TraktError("Trakt gave no login: %s" % error) from error
        self._login = login
        staged = "%s.%d.partial" % (self._path, os.getpid())
        try:
            os.makedirs(os.path.dirname(self._path), exist_ok=True)
            with open(os.open(staged, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600),
                      "w", encoding="utf-8") as handle:
                json.dump(login, handle)
            os.replace(staged, self._path)
        except OSError as error:
            safety.remove_quietly(staged)
            raise TraktError('the login cannot be kept in "%s": %s'
                             % (self._path, error)) from error

    def _renew(self) -> None:
        used = self._login["renew"]
        try:
            self._keep(self._send(_AUTH + "/oauth/token", method="POST", body={
                "refresh_token": used, "client_id": self._client_id,
                "redirect_uri": _NOWHERE, "grant_type": "refresh_token"}))
            return
        except TraktError as error:
            if error.status not in (400, 401):
                # Not refused: the login may do for as long as it lasts.
                if self._login["until"] > time.time():
                    return
                raise
        self._login = self._read()
        if not self._login or self._login["renew"] == used:
            runlog.log("Trakt: the login has ended")
            self._sign_in()

    def _sign_in(self) -> None:
        """Have the user confirm a code on Trakt's site, and keep the login."""
        if not sys.stdin.isatty():
            raise TraktError("nobody is signed in to Trakt: run this once in a "
                             "terminal")
        try:
            code = self._send(_AUTH + "/oauth/device/code", method="POST",
                              body={"client_id": self._client_id})
        except TraktError as error:
            if error.status not in (401, 403):
                raise
            raise TraktError("Trakt knows no application with the client id in "
                             "traktClientId, or has not approved it",
                             error.status) from error
        try:
            device, wait = code["device_code"], max(float(code["interval"]), 1.0)
            until = time.monotonic() + float(code["expires_in"])
            runlog.result("Trakt: open %s and enter the code %s"
                          % (code["verification_url"], code["user_code"]))
        except (KeyError, TypeError, ValueError) as error:
            raise TraktError("Trakt gave no code to sign in with: %s"
                             % error) from error
        while time.monotonic() < until:
            time.sleep(wait)
            try:
                answer = self._send(_AUTH + "/oauth/device/token", method="POST",
                                    body={"code": device,
                                          "client_id": self._client_id})
            except TraktError as error:
                if error.status in _REFUSED:
                    raise TraktError("not signed in to Trakt: %s"
                                     % _REFUSED[error.status], error.status) from error
                if error.status in (401, 403):
                    raise
                if error.status == 429:
                    wait += 1
                continue
            self._keep(answer)
            runlog.log("Trakt: signed in")
            return
        raise TraktError("not signed in to Trakt: " + _REFUSED[410])

    def forget(self) -> None:
        """Drop the login, which is not that of the account asked for."""
        safety.remove_quietly(self._path)
        self._login = {}


def from_settings(name: str = "") -> Client | None:
    """The client of the account ``name``, None where no application is set."""
    client_id = settings.value("traktClientId").strip()
    return Client(client_id, login_file(name)) if client_id else None
