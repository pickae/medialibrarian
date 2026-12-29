"""Trakt as a provider of a watch history.

It keeps every play of films and episodes with its time, takes them the same way,
and takes what its list does not hold yet. A play can be added without a day, so
nothing it is told gets a day that is not one.

Trakt does not look whether it has a play already: one sent twice is there twice.
So a request that failed is not made again in the same run. The next one reads
first, and sends what is missing.

How far something was played is left out: Trakt keeps it as a share of the length
it knows of, which need not be that of anybody's file.
"""

from __future__ import annotations

import datetime
import time
from collections.abc import Iterable, Iterator, Sequence
from typing import Any, NamedTuple

from medialib.lib import traktapi
from medialib.lib.filmmatch import Film
from medialib.lib.syncproviders import Outcome, ProviderError, Side
from medialib.lib.traktapi import TraktError
from medialib.lib.watchsync import Can, Change, State, local_day

__all__ = ["TraktSync", "open_provider"]

# The lists that are read, and where Trakt says when each last changed.
_HISTORY = {"history/movies": ("movies", "watched_at"),
            "history/episodes": ("episodes", "watched_at")}
_RATINGS = {"ratings/movies": ("movies", "rated_at"),
            "ratings/episodes": ("episodes", "rated_at")}
_WATCHLIST = {"watchlist/movies/rank/asc": ("watchlist", "updated_at"),
              "watchlist/shows/rank/asc": ("watchlist", "updated_at")}

# How long a list that did not change is taken as it was read.
_WHOLE_EVERY = 7 * 24 * 3600

# The most plays, ratings or titles in one request.
_BATCH = 100

# How a play without a day is sent, and the day it may come back with.
_NO_DAY = "unknown"
_NO_DAYS = "1970-01-01"

_FULL = 420


class _Piece(NamedTuple):
    """One thing to send: a play, a rating or a wish."""

    owner: int                  # the change or wish it is a part of
    kind: str                   # "movie", "episode" or "show"
    ids: dict
    at: tuple                   # an episode's season and number
    said: dict                  # what is said of it


class TraktSync:

    can = Can(kinds=frozenset({"movie", "episode"}), plays="all", creates=True,
              watchlist="all")
    read_only = ""

    def __init__(self, client: traktapi.Client, which: str = "") -> None:
        self._client = client
        self._which = which
        self._keep: dict = {}

    def account(self) -> str:
        try:
            slug, name = self._client.account()
            if self._which and self._which.casefold() not in (
                    slug.casefold(), name.casefold()):
                self._client.forget()
                raise ProviderError(
                    "Trakt is signed in as %s and not as %s. Run this again, and "
                    "confirm the code as %s" % (name or slug, self._which, self._which))
        except TraktError as error:
            raise ProviderError(str(error)) from error
        return slug

    # --- reading

    def read(self, kept: dict | None, whole: bool = False) -> Side:
        now = time.time()
        known = kept or {}
        if whole or now - float(known.get("full", 0)) > _WHOLE_EVERY:
            known = {"full": int(now)}
        lists = {}
        try:
            # Asked first: what changes while the lists are read is read again
            # by the next run.
            changed = self._client.get("/sync/last_activities")
            for path, (group, when) in {**_HISTORY, **_RATINGS, **_WATCHLIST}.items():
                stamp = str((changed.get(group) or {}).get(when) or "")
                had = known.get("lists", {}).get(path)
                if not (had and stamp and had["changed"] == stamp):
                    had = {"changed": stamp,
                           "items": _items(self._client.pages("/sync/" + path))}
                lists[path] = had
        except TraktError as error:
            raise ProviderError(str(error)) from error
        self._keep.update(full=known["full"], lists=lists)
        return Side(
            _states(item for path in (*_HISTORY, *_RATINGS)
                    for item in lists[path]["items"]),
            [_state(item) for path in _WATCHLIST for item in lists[path]["items"]],
            self._keep, True, copy=True)

    # --- writing

    def write(self, changes: Sequence[Change],
              wanted: Sequence[State]) -> Outcome:
        # Read again by the next run, whatever comes of this.
        self._keep["lists"] = {}
        told: list[State] = [change.target or change.source for change in changes] \
            + list(wanted)
        left: dict[int, str] = {}
        failed: dict[int, str] = {}
        plays: list[_Piece] = []
        ratings: list[_Piece] = []
        wishes: list[_Piece] = []
        for owner, state in enumerate(told):
            ids = _ids(state)
            places = _places(state)
            if not ids:
                left[owner] = "it has no id that Trakt could know it by"
            elif not places:
                left[owner] = "it has no season and number"
            elif owner >= len(changes):
                wishes.append(_Piece(owner, state.kind, ids, (), {}))
            else:
                change = changes[owner]
                for at in places:
                    plays += [_Piece(owner, state.kind, ids, at, {"watched_at": moment})
                              for moment in _moments(change)]
                    if change.rating:
                        ratings.append(_Piece(owner, state.kind, ids, at,
                                              {"rating": change.rating}))
        for path, pieces in (("/sync/history", plays), ("/sync/ratings", ratings),
                             ("/sync/watchlist", wishes)):
            for start in range(0, len(pieces), _BATCH):
                self._add(path, pieces[start:start + _BATCH], left, failed)
        return Outcome(
            len(told) - len(left.keys() | failed.keys()), 0,
            [(told[owner], why) for owner, why in failed.items()],
            [(told[owner], why) for owner, why in left.items() if owner not in failed])

    def _add(self, path: str, pieces: Sequence[_Piece], left: dict[int, str],
             failed: dict[int, str]) -> None:
        try:
            reply = self._client.post(path, _body(pieces))
        except TraktError as error:
            why = "the watchlist is as long as the account may have it" \
                if error.status == _FULL else str(error)
            failed.update((piece.owner, why) for piece in pieces)
            return
        missing = set(_missing(reply.get("not_found") or {}))
        for piece in pieces:
            kind = "movie" if piece.kind == "movie" else "show"
            if missing & {(kind, _key(piece.ids), piece.at[:depth])
                          for depth in range(len(piece.at) + 1)}:
                left[piece.owner] = "Trakt does not know it"


# --- what Trakt says -----------------------------------------------------------

def _items(entries: Iterable[dict]) -> list[dict]:
    """The entries of a list, one for each film, show or episode, with the times
    of all its plays."""
    found: dict[tuple, dict] = {}
    for entry in entries:
        episode = entry.get("episode")
        title = entry.get("show") or entry.get("movie")
        if not title or entry.get("type") == "episode" and not episode:
            continue
        ids = {scheme: value for scheme, value in (title.get("ids") or {}).items()
               if scheme in ("trakt", "tmdb", "imdb", "tvdb") and value}
        at = [episode["season"], episode["number"]] if episode else []
        kind = "episode" if episode else "show" if entry.get("show") else "movie"
        item = found.setdefault((kind, ids.get("trakt"), *at), {
            "kind": kind, "title": str(title.get("title") or ""),
            "year": str(title.get("year") or ""), "ids": ids, "at": at,
            "plays": [], "rating": 0})
        if "watched_at" in entry:
            moment = str(entry["watched_at"] or "")
            item["plays"].append("" if moment.startswith(_NO_DAYS) else moment)
        item["rating"] = int(entry.get("rating") or 0) or item["rating"]
    return list(found.values())


def _states(items: Iterable[dict]) -> list[State]:
    """What was watched and what was rated, as one for each film and episode."""
    found: dict[tuple, State] = {}
    for item in items:
        state = _state(item)
        key = state.kind, item["ids"].get("trakt"), state.at
        had = found.get(key)
        found[key] = state if had is None else had._replace(
            rating=had.rating or state.rating)
    return list(found.values())


def _state(item: dict) -> State:
    ids = item["ids"]
    moments = sorted(datetime.datetime.fromisoformat(moment).isoformat()
                     for moment in item["plays"] if moment)
    at = item["at"]
    movie = item["kind"] == "movie"
    return State(
        {"trakt": ids["trakt"]} if ids.get("trakt") else {},
        Film(item["title"], item["year"], str(ids.get("tmdb", "")),
             str(ids.get("imdb", ""))),
        watched=bool(item["plays"]),
        dates=tuple(sorted({local_day(moment) for moment in moments})),
        rating=item["rating"], kind=item["kind"], at=(*at, at[-1]) if at else (),
        show="" if movie else str(ids.get("trakt", "")),
        show_ids=(("tvdb", str(ids["tvdb"])),) if ids.get("tvdb") and not movie else (),
        last=moments[-1] if moments else "", times=len(item["plays"]))


# --- what Trakt is told ----------------------------------------------------------

def _ids(state: State) -> dict[str, Any]:
    """What Trakt is to know a film or show by: its own id where it lists it."""
    if state.item and isinstance(state.item, dict) and state.item.get("trakt"):
        return dict(state.item)
    found: dict[str, Any] = {}
    for scheme, value in (("tmdb", state.film.tmdb), ("imdb", state.film.imdb),
                          *state.show_ids):
        if scheme == "imdb" and value:
            found.setdefault(scheme, value)
        elif scheme in ("tmdb", "tvdb") and str(value).isdigit():
            found.setdefault(scheme, int(value))
    return found


def _places(state: State) -> list[tuple]:
    """The season and number of each episode a state is of; one that says nothing
    for a film or a show."""
    if state.kind != "episode":
        return [()]
    if not state.at:
        return []
    season, first, last = state.at
    return [(season, number) for number in range(first, max(first, last) + 1)]


def _moments(change: Change) -> list[str]:
    """When each play was that is to be added. A day of which no more is known is
    sent as its noon, which is that day in most places."""
    found = []
    for day in change.dates:
        last = change.source.last
        moment = datetime.datetime.fromisoformat(
            last if "T" in last and local_day(last) == day else day + "T12:00:00")
        found.append(moment.astimezone(datetime.UTC)
                     .strftime("%Y-%m-%dT%H:%M:%S.000Z"))
    return found or [_NO_DAY] * change.watched


def _body(pieces: Sequence[_Piece]) -> dict:
    """The pieces as one request. An episode played twice is in it with its show
    twice: once in a season is all an episode is looked for."""
    movies: list[dict] = []
    shows: dict[tuple, dict] = {}
    seasons: dict[tuple, dict] = {}
    times: dict[tuple, int] = {}
    for piece in pieces:
        if piece.kind == "movie":
            movies.append({"ids": piece.ids, **piece.said})
            continue
        key = _key(piece.ids)
        time_ = times[key, piece.at] = times.get((key, piece.at), 0) + 1
        show = shows.setdefault((key, time_), {"ids": piece.ids, **(
            {} if piece.at else piece.said)})
        if piece.at:
            number, episode = piece.at
            season = seasons.get((key, time_, number))
            if season is None:
                season = seasons[key, time_, number] = {"number": number, "episodes": []}
                show.setdefault("seasons", []).append(season)
            season["episodes"].append({"number": episode, **piece.said})
    return {name: found for name, found in (("movies", movies),
                                            ("shows", list(shows.values()))) if found}


def _key(ids: dict | None) -> tuple:
    return tuple(sorted((scheme, str(value)) for scheme, value in (ids or {}).items()
                        if value))


def _missing(said: dict) -> Iterator[tuple]:
    """What Trakt did not find, as (kind, ids, place): of a show the whole, a
    season or an episode. It gives each back the way it was sent."""
    for movie in said.get("movies") or ():
        yield "movie", _key(movie.get("ids")), ()
    for show in said.get("shows") or ():
        yield "show", _key(show.get("ids")), ()
    for show in (*(said.get("seasons") or ()), *(said.get("episodes") or ())):
        key = _key(show.get("ids"))
        for season in show.get("seasons") or ():
            episodes = season.get("episodes") or ()
            if not episodes:
                yield "show", key, (season["number"],)
            for episode in episodes:
                yield "show", key, (season["number"], episode["number"])


def open_provider(which: str = "", _out: str = "") -> TraktSync:
    client = traktapi.from_settings(which)
    if client is None:
        raise ProviderError(
            "Trakt cannot be reached: set traktClientId to the client id of an "
            "application, made at https://app.trakt.tv/settings/apps/api/new")
    return TraktSync(client, which)
