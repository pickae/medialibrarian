"""A Plex Media Server's movie libraries, read, marked watched and rated over
its own HTTP API.

Five calls are all it takes, so they are made with curl rather than through a
client library: the list of libraries, every film in one of them with its ids
and rating, the play history, the "scrobble" that marks one film played, and
the call that rates one. The server and its token come
from ``plexUrl`` and ``plexToken``; the token goes to curl on stdin, in a
header, so it is in neither the process table nor a URL a log might keep.
"""

from __future__ import annotations

import os
import subprocess
import time
import xml.etree.ElementTree as ET

from medialib.lib import mediaserver, tmdbclient
from medialib.lib.filmmatch import Film
from medialib.lib.mediaserver import Copy, Library, Movie, Wanted, updated

# The provider this client is, in :data:`mediaserver.PROVIDERS`.
NAME = "plex"

__all__ = ["PlexError", "Server", "Movie", "Copy", "Library", "Wanted",
           "from_environment", "local", "updated"]

# The identifier a scrobble or a rating names the library by - the one every
# Plex server answers to for its own libraries.
_LIBRARY = "com.plexapp.plugins.library"

# The server's own number for the account that owns it, which is the account
# a server's token normally belongs to - and whose plays are read, unless the
# server is told another. On a shared server, somebody else's plays are not
# this account's watching.
OWNER = "1"

# How long a library read once is trusted before it is read whole again. The
# filters a read since the last one asks with see a film added, changed,
# played or rated - and not a film removed, nor one marked unplayed, which only
# a whole read finds.
FULL_EVERY = 7 * 24 * 3600

# How far before the last read the next one reaches back, so a change made
# while the last one was running is not missed. Reading a change twice is
# harmless: a film read again replaces itself, and a day played is a set.
_OVERLAP = 3600

# The account's watchlist is not on the server: it is the account's, kept by
# plex.tv, and the films on it are named by Plex's own catalogue - which is
# also where a film not in any library is found by its TMDb id.
_DISCOVER = "https://discover.provider.plex.tv"
_METADATA = "https://metadata.provider.plex.tv"

# How many watchlist entries one request asks for.
_PAGE = 200

# The filters a film changed since a moment is asked for by - one request
# each, since Plex joins its filters with "and".
_CHANGED = ("addedAt", "updatedAt", "lastViewedAt", "lastRatedAt")


class PlexError(mediaserver.MediaServerError):
    """The server could not be asked, or gave an answer that is not one."""


class Server:
    def __init__(self, url: str, token: str, account: str = OWNER) -> None:
        self.url = url.rstrip("/")
        self.token = token
        self.account = account

    def _ask(self, path: str, params=(), method: str = "GET") -> ET.Element:
        """``path`` on the server - or, where it is a whole address, there."""
        address = path if path.startswith("https://") else self.url + path
        lines = ["url = " + tmdbclient._config_value(address), "get",
                 "request = " + tmdbclient._config_value(method),
                 "fail", "silent", "show-error", "max-time = 120",
                 'header = "Accept: application/xml"']
        if self.token:
            lines.append("header = " + tmdbclient._config_value(
                "X-Plex-Token: " + self.token))
        for key, value in params:
            lines.append("data-urlencode = "
                         + tmdbclient._config_value("%s=%s" % (key, value)))
        proc = subprocess.run(["curl", "--config", "-"],
                              input="\n".join(lines).encode("utf-8"),
                              capture_output=True)
        if proc.returncode != 0:
            raise PlexError("%s%s: %s" % (self.url, path, proc.stderr.decode(
                "utf-8", "replace").strip() or "curl exited %d"
                % proc.returncode))
        try:
            return ET.fromstring(proc.stdout) if proc.stdout.strip() \
                else ET.Element("MediaContainer")
        except ET.ParseError as error:
            raise PlexError("%s%s: not an answer from Plex (%s)"
                            % (self.url, path, error)) from error

    def movie_sections(self) -> list[tuple[str, str]]:
        """Every movie library on the server, as (key, title)."""
        return [(directory.get("key", ""), directory.get("title", ""))
                for directory in self._ask("/library/sections").iter("Directory")
                if directory.get("type") == "movie"]

    def library(self, cache: dict | None, whole: bool = False) -> Library:
        """Every film in the movie libraries, read from ``cache`` - what the
        last run kept - and what changed on the server since; or read whole,
        where ``whole`` asks for it, where there is no cache, where it is from
        another server or other libraries, or where it is older than
        :data:`FULL_EVERY`."""
        now = int(time.time())
        sections = self.movie_sections()
        if whole or not cache \
                or not mediaserver.cache_is_for(cache, NAME, self.url, sections) \
                or now - int(cache.get("full", 0)) > FULL_EVERY:
            movies = self.movies()
            wanted = self.watchlist()
            return Library(movies, mediaserver.cache(NAME, self.url, sections, now, now,
                                                     movies, wanted), True, wanted)

        since = str(int(cache["read"]) - _OVERLAP)
        by_key = {movie.key: movie
                  for movie in map(mediaserver.unpacked, cache["movies"])}
        for key, title in sections:
            for field in _CHANGED:
                for video in self._ask("/library/sections/%s/all" % key,
                                       (("type", "1"), ("includeGuids", "1"),
                                        (field + ">>", since))).iter("Video"):
                    movie = _movie(video, title)
                    known = by_key.get(movie.key)
                    by_key[movie.key] = movie._replace(film=movie.film._replace(
                        dates=known.film.dates)) if known else movie
            for rating_key, days in self._plays(key, since).items():
                played = by_key.get(rating_key)
                if played is not None:
                    by_key[rating_key] = played._replace(film=played.film._replace(
                        dates=tuple(sorted(set(played.film.dates) | days))))
        movies = list(by_key.values())
        wanted = self.watchlist([Wanted(entry["key"], mediaserver.unpacked_film(entry))
                                 for entry in cache.get("watchlist", ())])
        return Library(movies, mediaserver.cache(NAME, self.url, sections,
                                                 int(cache["full"]), now, movies, wanted),
                       False, wanted)

    def movies(self, sections=()) -> list[Movie]:
        """Every film in the movie libraries - only the ones titled in
        ``sections``, where it names any - each with the days it was played."""
        found: list[Movie] = []
        for key, title in self.movie_sections():
            if sections and title not in sections:
                continue
            container = self._ask("/library/sections/%s/all" % key,
                                  (("type", "1"), ("includeGuids", "1")))
            plays = self._plays(key)
            for video in container.iter("Video"):
                movie = _movie(video, title)
                days = plays.get(movie.key)
                found.append(movie._replace(film=movie.film._replace(
                    dates=tuple(sorted(days)))) if days else movie)
        return found

    def copies(self) -> list[Copy]:
        """Every version of every film in the movie libraries, with the files
        it is kept in."""
        found: list[Copy] = []
        for key, title in self.movie_sections():
            for video in self._ask("/library/sections/%s/all" % key,
                                   (("type", "1"), ("includeGuids", "1"))
                                   ).iter("Video"):
                movie = _movie(video, title)
                for media in video.iter("Media"):
                    found.append(Copy(movie.key, movie.film, title,
                                      video.get("editionTitle", ""),
                                      tuple(part.get("file", "") for part
                                            in media.iter("Part"))))
        return found

    def show_sections(self) -> list[tuple[str, str]]:
        """Every show library on the server, as (key, title)."""
        return [(directory.get("key", ""), directory.get("title", ""))
                for directory in self._ask("/library/sections").iter("Directory")
                if directory.get("type") == "show"]

    def rescan(self, folder: str) -> None:
        """The library holding ``folder`` asked to scan that folder again."""
        norm_folder = os.path.normcase(folder.rstrip("/\\"))
        for directory in self._ask("/library/sections").iter("Directory"):
            locations = [location.get("path", "")
                         for location in directory.iter("Location")]
            for place in locations:
                if not place:
                    continue
                norm_place = os.path.normcase(place.rstrip("/\\"))
                if norm_folder == norm_place or norm_folder.startswith(
                        (norm_place + "/", norm_place + "\\")):
                    self._ask("/library/sections/%s/refresh"
                              % directory.get("key", ""), [("path", folder)])
                    return
        raise PlexError("no library holds %s" % folder)

    def episode_copies(self) -> list[mediaserver.EpisodeCopy]:
        """Every version of every episode in the show libraries: the shows
        read once for their ids, then the episodes (type 4) with the season
        and number each is filed under and its files."""
        found: list[mediaserver.EpisodeCopy] = []
        for key, title in self.show_sections():
            shows: dict = {}
            for show in self._ask("/library/sections/%s/all" % key,
                                  (("type", "2"), ("includeGuids", "1"))
                                  ).iter("Directory"):
                ids: dict = {}
                for guid in show.iter("Guid"):
                    scheme, _, value = (guid.get("id") or "").partition("://")
                    ids.setdefault(scheme, value)
                shows[show.get("ratingKey", "")] = (ids, show.get("title", ""))
            for video in self._ask("/library/sections/%s/all" % key,
                                   (("type", "4"),)).iter("Video"):
                ids, show_title = shows.get(
                    video.get("grandparentRatingKey", ""),
                    ({}, video.get("grandparentTitle", "")))
                try:
                    season = int(video.get("parentIndex", ""))
                    episode = int(video.get("index", ""))
                except ValueError:
                    continue
                for media in video.iter("Media"):
                    found.append(mediaserver.EpisodeCopy(
                        video.get("ratingKey", ""), ids, show_title, season,
                        episode, title,
                        tuple(part.get("file", "")
                              for part in media.iter("Part"))))
        return found

    def _plays(self, section: str, since: str = "") -> dict[str, set]:
        """The days each film in a library was played to the end, by its key
        - only since the moment ``since`` names, where it names one.

        From the play history and not from a film's "last viewed": marking a
        film played - which is what this module's own :meth:`mark_played`
        does - sets that to the moment it was marked, and leaves no play in
        the history. So what the history holds is when it was watched.
        """
        days: dict[str, set] = {}
        asking = [("librarySectionID", section), ("accountID", self.account)]
        if since:
            asking.append(("viewedAt>", since))
        history = self._ask("/status/sessions/history/all", asking)
        for video in history:
            viewed = video.get("viewedAt", "")
            if video.get("type") == "movie" and viewed.isdigit() \
                    and video.get("accountID", self.account) == self.account:
                days.setdefault(video.get("ratingKey", ""), set()).add(
                    mediaserver.day_of(viewed))
        return days

    def watchlist(self, known: list | None = None) -> list[Wanted]:
        """The films on the account's watchlist - its shows left out.

        With ``known`` - the watchlist as a run read it before - only what was
        added since is read: newest first, up to the first film already
        known. A film taken off the list since is not seen that way, and is
        left for the next whole read.
        """
        known_keys = {entry.key for entry in known or ()}
        wanted: list[Wanted] = []
        start = 0
        while True:
            page = self._ask(_DISCOVER + "/library/sections/watchlist/all",
                             (("includeGuids", "1"), ("sort", "watchlistedAt:desc"),
                              ("X-Plex-Container-Start", str(start)),
                              ("X-Plex-Container-Size", str(_PAGE))))
            entries = [entry for entry in page if entry.tag in ("Video", "Directory")]
            for entry in entries:
                if entry.get("ratingKey", "") in known_keys:
                    return wanted + list(known or ())
                if entry.get("type") == "movie":
                    wanted.append(Wanted(entry.get("ratingKey", ""),
                                         _movie(entry, "").film))
            start += len(entries)
            if not entries or start >= int(page.get("totalSize", start) or start):
                return wanted + list(known or ()) if known else wanted

    def catalogue_key(self, film: Film) -> str:
        """Plex's catalogue id for a film, by its TMDb or IMDb id - "" where
        it has neither, or the catalogue does not know it."""
        for scheme, value in (("tmdb", film.tmdb), ("imdb", film.imdb)):
            if value:
                found = [video.get("ratingKey", "") for video in
                         self._ask(_METADATA + "/library/metadata/matches",
                                   (("type", "1"), ("guid", "%s://%s" % (scheme, value))))
                         if video.tag == "Video"]
                if len(found) == 1:
                    return found[0]
        return ""

    def add_to_watchlist(self, key: str) -> None:
        self._ask(_DISCOVER + "/actions/addToWatchlist", (("ratingKey", key),),
                  method="PUT")

    def mark_played(self, movie: Movie, day: str = "") -> str:
        """Mark a film played - as of now: Plex takes no day for it, so
        ``day`` is not passed on. It leaves no play in the history, so no day
        a later read would see."""
        self._ask("/:/scrobble", (("identifier", _LIBRARY), ("key", movie.key)))
        return ""

    def rate(self, movie: Movie, rating: int) -> None:
        """Give a film a rating out of 10 - Plex's five stars, halves
        included."""
        self._ask("/:/rate", (("identifier", _LIBRARY), ("key", movie.key),
                              ("rating", str(rating))), method="PUT")


def _movie(video: ET.Element, section: str) -> Movie:
    ids: dict[str, str] = {}
    for guid in video.iter("Guid"):
        scheme, _, value = (guid.get("id") or "").partition("://")
        ids.setdefault(scheme, value)
    original = video.get("originalTitle", "")
    try:
        rating = round(float(video.get("userRating", "")))
    except ValueError:
        rating = 0
    film = Film(video.get("title", ""), video.get("year", ""),
                tmdb=ids.get("tmdb", ""), imdb=ids.get("imdb", ""),
                aliases=(original,) if original else (), rating=rating)
    played = int(video.get("viewCount", "0") or 0) > 0
    return Movie(video.get("ratingKey", ""), film, played, section)


# Where a Plex Media Server answers on the machine it runs on.
LOCAL = "http://localhost:32400"


def local() -> Server:
    """The server ``plexUrl`` names, or else the one on this machine - asked
    with ``plexToken`` where it is set, and without a token where it is not,
    which a server lets through only from an address it was told to trust."""
    return Server(os.environ.get("plexUrl", "") or LOCAL,
                  os.environ.get("plexToken", ""))


def from_environment(account: str = "") -> Server | None:
    """The server ``plexUrl`` and ``plexToken`` name, read for ``account``'s
    plays - its owner's where that is "" - or None while either is unset."""
    url = os.environ.get("plexUrl", "")
    token = os.environ.get("plexToken", "")
    return Server(url, token, account or OWNER) if url and token else None
