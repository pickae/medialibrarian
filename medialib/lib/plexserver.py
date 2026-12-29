"""A Plex Media Server's films and episodes, read, marked watched and rated
over its own HTTP API.

A few calls are all it takes, so they are made with curl rather than through a
client library: the list of libraries, every item in one of them with its ids
and rating, the play history, the "scrobble" that marks one item played, and
the calls that rate one and say how far it was played. The server and its token come
from ``plexUrl`` and ``plexToken``; the token goes to curl on stdin, in a
header, so it is in neither the process table nor a URL a log might keep.

The last three readers - :meth:`Server.libraries`, :meth:`Server.library_items`
and :meth:`Server.item_extras` - are what ``content-census -p`` counts a
library with, and they read deliberately past the shapes above: every facet
Plex files a film or show under, every file each item is kept in, and every
extra attached to an item with the type Plex gives it. They read no viewing
statistics and ask for none: a census counts what a library HOLDS.
"""

from __future__ import annotations

import datetime
import os
import time
import xml.etree.ElementTree as ET
from collections.abc import Collection
from typing import NamedTuple

from medialib.lib import mediaserver, webfetch, webqueue
from medialib.lib.enums import shell_lower
from medialib.lib.filmmatch import Film
from medialib.lib.mediaserver import Copy, Library, Movie, Told, Wanted, updated

# The provider this client is, in :data:`mediaserver.PROVIDERS`.
NAME = "plex"

__all__ = ["PlexError", "Server", "Movie", "Copy", "Library", "Wanted",
           "ItemPart", "ItemMedia", "LibraryItem", "LibraryExtra",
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

_PACER = webqueue.Pacer()

# How many watchlist entries one request asks for.
_PAGE = 200

# What a library of a type holds, and the number each kind of item is asked for
# by.
_HOLDS = {"movie": "movie", "show": "episode"}
_TYPES = {"movie": "1", "show": "2", "episode": "4"}

# The filters a film changed since a moment is asked for by - one request
# each, since Plex joins its filters with "and".
_CHANGED = ("addedAt", "updatedAt", "lastViewedAt", "lastRatedAt")

# --- what a census of a library reads --------------------------------------------
# The section listing and the extras shelf as records rather than as the Film
# shapes above: counting a library needs the facets and the files it is held
# in, and none of the play history. Nothing here carries a viewing statistic -
# there is no field for one to land in.

class ItemPart(NamedTuple):
    """One file of one media - what the video report of a Plex census is a
    row per of. ``duration`` and ``size`` are 0 where the server states
    neither, which is not the same as zero of either."""

    file: str
    size: int
    duration: int      # milliseconds
    container: str


class ItemMedia(NamedTuple):
    """One version of an item as the section listing states it: the pixels,
    the codecs, the rates and the files. ``bitrate`` is the container's
    overall one in kbit/s, as Plex scans it; ``audio_bitrate`` is 0 on every
    server that does not state one."""

    duration: int          # milliseconds
    bitrate: int           # kbit/s
    width: int
    height: int
    frame_rate: str
    video_codec: str
    audio_channels: int
    audio_codec: str
    audio_bitrate: int     # kbit/s
    container: str
    parts: tuple           # of ItemPart


class LibraryItem(NamedTuple):
    """One thing a section lists: a film of a movie library, or a show or an
    episode of a show library. ``kind`` is Plex's own word for it. An
    episode's ``parent``/``parent_title`` are its show's key and title as
    the server filed them under; a film's are empty."""

    rating_key: str
    kind: str               # "movie", "show" or "episode"
    title: str
    original_title: str
    year: str
    edition: str
    content_rating: str
    studios: tuple          # of names, split off the one attribute
    ids: dict               # catalogue scheme -> id
    genres: tuple
    countries: tuple
    collections: tuple
    season: str             # an episode's season marker, as Plex states it
    episode: str            # an episode's number, as Plex states it
    parent: str
    parent_title: str
    media: tuple             # of ItemMedia


class LibraryExtra(NamedTuple):
    """One extra attached to an item - a trailer, a featurette, a deleted
    scene - with the type Plex gives it (its ``subtype``, else the name of
    its ``extraType`` number, else ""). ``file`` is "" for an extra kept
    only in Plex's own catalogue rather than on a disk this server scans."""

    rating_key: str
    title: str
    extra_type: str
    duration: int           # milliseconds
    bitrate: int            # kbit/s
    width: int
    height: int
    video_codec: str
    container: str
    file: str
    size: int


# The extra types by their number, as the API's own list spells them. A
# subtype word is preferred over the number wherever both are present.
_EXTRA_TYPES = {"1": "trailer", "2": "deletedScene", "3": "interview",
                "4": "musicVideo", "5": "behindTheScenes",
                "6": "sceneOrSample", "7": "liveMusicVideo",
                "8": "lyricMusicVideo", "9": "concert", "10": "featurette",
                "11": "short", "12": "other"}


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
        headers = ["Accept: application/xml"]
        if self.token:
            headers.append("X-Plex-Token: " + self.token)
        # The account's own part is on plex.tv, a website like any other.
        own = address is not path
        reply = webfetch.fetch(address, params, method=method, headers=headers,
                               own=own, pacer=None if own else _PACER,
                               seconds=120)
        if reply.body is None:
            raise PlexError("%s%s: %s" % (self.url, path, reply.error))
        try:
            return ET.fromstring(reply.body) if reply.body.strip() \
                else ET.Element("MediaContainer")
        except ET.ParseError as error:
            raise PlexError("%s%s: not an answer from Plex (%s)"
                            % (self.url, path, error)) from error

    def _sections(self) -> list[tuple[str, str, str]]:
        """Every library of films or shows, as (key, title, kind of item)."""
        return [(directory.get("key", ""), directory.get("title", ""),
                 _HOLDS[directory.get("type", "")])
                for directory in self._ask("/library/sections").iter("Directory")
                if directory.get("type") in _HOLDS]

    def movie_sections(self) -> list[tuple[str, str]]:
        """Every movie library on the server, as (key, title)."""
        return [(key, title) for key, title, kind in self._sections()
                if kind == "movie"]

    def library(self, cache: dict | None, whole: bool = False) -> Library:
        """Every film and episode in the libraries, read from ``cache`` - what
        the last run kept - and what changed on the server since; or read whole,
        where ``whole`` asks for it, where there is no cache, where it is from
        another server or other libraries, or where it is older than
        :data:`FULL_EVERY`."""
        now = int(time.time())
        sections = self._sections()
        if whole or not cache \
                or not mediaserver.cache_is_for(cache, NAME, self.url, sections) \
                or now - int(cache.get("full", 0)) > FULL_EVERY:
            movies = [movie for section in sections
                      for movie in self._whole(*section)]
            wanted = self.watchlist()
            return Library(movies, mediaserver.cache(NAME, self.url, sections, now, now,
                                                     movies, wanted), True, wanted)

        since = str(int(cache["read"]) - _OVERLAP)
        by_key = {movie.key: movie
                  for movie in map(mediaserver.unpacked, cache["movies"])}
        for key, title, kind in sections:
            for movie in self._changed(key, title, kind, since):
                known = by_key.get(movie.key)
                by_key[movie.key] = movie._replace(
                    last=known.last, film=movie.film._replace(
                        dates=known.film.dates)) if known else movie
            for rating_key, moments in self._plays(key, since).items():
                if rating_key in by_key:
                    by_key[rating_key] = _on(by_key[rating_key], moments)
        movies = list(by_key.values())
        wanted = self.watchlist([mediaserver.unpacked_wanted(entry)
                                 for entry in cache.get("watchlist", ())])
        return Library(movies, mediaserver.cache(NAME, self.url, sections,
                                                 int(cache["full"]), now, movies, wanted),
                       False, wanted)

    def movies(self, sections=()) -> list[Movie]:
        """Every film in the movie libraries - only the ones titled in
        ``sections``, where it names any - each with the days it was played."""
        return [movie for key, title, kind in self._sections()
                if kind == "movie" and (not sections or title in sections)
                for movie in self._whole(key, title, kind)]

    def _whole(self, key: str, title: str, kind: str) -> list[Movie]:
        """Every item of one library, with its plays."""
        plays = self._plays(key)
        return [_on(movie, plays.get(movie.key, ()))
                for movie in self._listed(key, title, kind, self._shows(key, kind))]

    def _changed(self, key: str, title: str, kind: str, since: str) -> list[Movie]:
        shows = self._shows(key, kind)
        return [movie for field in _CHANGED for movie in self._listed(
            key, title, kind, shows, ((field + ">>", since),))]

    def _listed(self, key: str, title: str, kind: str, shows: dict,
                only: tuple = ()) -> list[Movie]:
        videos = self._ask("/library/sections/%s/all" % key, (
            ("type", _TYPES[kind]), ("includeGuids", "1"), *only)).iter("Video")
        if kind == "movie":
            return [_movie(video, title) for video in videos]
        return [_episode(video, title, shows) for video in videos]

    def _shows(self, key: str, kind: str = "episode") -> dict:
        """The shows of a library by their key, each as (its catalogue ids, its
        title, its year). A library of films has none."""
        if kind != "episode":
            return {}
        return {show.get("ratingKey", ""): (_ids(show), show.get("title", ""),
                                            show.get("year", ""))
                for show in self._ask("/library/sections/%s/all" % key, (
                    ("type", _TYPES["show"]), ("includeGuids", "1"))
                                      ).iter("Directory")}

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
        return [(key, title) for key, title, kind in self._sections()
                if kind == "episode"]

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
            shows = self._shows(key)
            for video in self._ask("/library/sections/%s/all" % key,
                                   (("type", "4"),)).iter("Video"):
                ids, show_title, _year = shows.get(
                    video.get("grandparentRatingKey", ""),
                    ({}, video.get("grandparentTitle", ""), ""))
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

    # --- what a census of a library reads ------------------------------------
    # None of these ask for play history or read a field carrying any: they
    # are the reading behind ``content-census -p``, which counts what a
    # library holds and how Plex files it.

    def libraries(self) -> list[tuple[str, str, str]]:
        """Every library on the server - film, show, music or anything else -
        as (section key, title, Plex's own type word)."""
        return [(directory.get("key", ""), directory.get("title", ""),
                 directory.get("type", ""))
                for directory in self._ask("/library/sections").iter("Directory")]

    def section_named(self, name: str) -> tuple[str, str, str] | None:
        """The library ``name`` names - by its title in any case, or by its
        section key where the name is that number - as (key, title, type),
        or None when no library on this server answers to it."""
        wanted = name.strip()
        if not wanted:
            return None
        for key, title, kind in self.libraries():
            if wanted == key or shell_lower(wanted) == shell_lower(title):
                return key, title, kind
        return None

    def library_items(self, key: str, kind: str) -> list[LibraryItem]:
        """Every item a section lists: the films of a movie library, or the
        shows AND the episodes of a show library, shows first. One request
        per kind of item there is to read, each with the catalogue ids -
        which is what tells one film from another same-named one."""
        if kind == "movie":
            videos = self._ask("/library/sections/%s/all" % key, (
                ("type", "1"), ("includeGuids", "1"))).iter("Video")
            return [_item(video, "movie") for video in videos]
        directories = self._ask("/library/sections/%s/all" % key, (
            ("type", "2"), ("includeGuids", "1"))).iter("Directory")
        shows = [_item(directory, "show") for directory in directories]
        videos = self._ask("/library/sections/%s/all" % key, (
            ("type", "4"), ("includeGuids", "1"))).iter("Video")
        return shows + [_item(video, "episode") for video in videos]

    def item_extras(self, rating_key: str) -> list[LibraryExtra]:
        """The extras attached to one item, each with the type Plex gives
        it. A server that runs no extras discovery holds nothing here, and
        an extra streamed from Plex's own catalogue rather than from a scan
        has no file. An extra already seen under this item is listed once,
        however many times the server offers it."""
        found: list[LibraryExtra] = []
        seen: set = set()
        container = self._ask("/library/metadata/%s/extras" % rating_key)
        for video in container.iter("Video"):
            key = video.get("ratingKey", "")
            if not key or key in seen:
                continue
            seen.add(key)
            found.append(_extra(video))
        return found

    def _plays(self, section: str, since: str = "") -> dict[str, list]:
        """The moments each item in a library was played to the end, by its key
        - only since the moment ``since`` names, where it names one.

        From the play history and not from a film's "last viewed": marking a
        film played - which is what this module's own :meth:`tell`
        does - sets that to the moment it was marked, and leaves no play in
        the history. So what the history holds is when it was watched.
        """
        moments: dict[str, list] = {}
        asking = [("librarySectionID", section), ("accountID", self.account)]
        if since:
            asking.append(("viewedAt>", since))
        history = self._ask("/status/sessions/history/all", asking)
        for video in history:
            viewed = video.get("viewedAt", "")
            if video.get("type") in _HOLDS.values() and viewed.isdigit() \
                    and video.get("accountID", self.account) == self.account:
                moments.setdefault(video.get("ratingKey", ""), []).append(
                    int(viewed))
        return moments

    def watchlist(self, known: list | None = None) -> list[Wanted]:
        """The films and shows on the account's watchlist.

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
                if entry.get("type") in ("movie", "show"):
                    wanted.append(Wanted(
                        entry.get("ratingKey", ""), _movie(entry, "").film,
                        entry.get("type", ""), tuple(sorted(_ids(entry).items()))
                        if entry.get("type") == "show" else ()))
            start += len(entries)
            if not entries or start >= int(page.get("totalSize", start) or start):
                return wanted + list(known or ()) if known else wanted

    def catalogue_key(self, film: Film, kind: str = "movie",
                      show_ids: tuple = ()) -> str:
        """Plex's catalogue id for a film or show, by an id of its own - ""
        where it has none, or the catalogue does not know it."""
        for scheme, value in (("tmdb", film.tmdb), ("imdb", film.imdb), *show_ids):
            if value:
                found = [entry.get("ratingKey", "") for entry in
                         self._ask(_METADATA + "/library/metadata/matches",
                                   (("type", _TYPES[kind]),
                                    ("guid", "%s://%s" % (scheme, value))))
                         if entry.tag in ("Video", "Directory")]
                if len(found) == 1:
                    return found[0]
        return ""

    def add_to_watchlist(self, key: str) -> None:
        self._ask(_DISCOVER + "/actions/addToWatchlist", (("ratingKey", key),),
                  method="PUT")

    def tell(self, movie: Movie, told: Told) -> str:
        """Mark an item played - as of now: Plex takes no day for it, so none
        is passed on. It leaves no play in the history, so no day a later read
        would see. Nor does it take a number of plays: each mark adds one, so
        it is made once. The rating is Plex's five stars, halves included."""
        which = ("identifier", _LIBRARY), ("key", movie.key)
        if told.played:
            self._ask("/:/scrobble", which)
        if told.position:
            self._ask("/:/progress", (*which, ("time", str(told.position)),
                                      ("state", "stopped")))
        if told.rating:
            self._ask("/:/rate", (*which, ("rating", str(told.rating))),
                      method="PUT")
        return ""


def _ids(entry: ET.Element) -> dict[str, str]:
    """An item's ids by the catalogue each is of."""
    ids: dict[str, str] = {}
    for guid in entry.iter("Guid"):
        scheme, _, value = (guid.get("id") or "").partition("://")
        ids.setdefault(scheme, value)
    return ids


def _number(entry: ET.Element, name: str) -> int:
    value = entry.get(name, "")
    return int(value) if value.isdigit() else 0


def _on(movie: Movie, moments: Collection[int]) -> Movie:
    """An item with the ``moments`` it was played at added to what is known."""
    if not moments:
        return movie
    days = {mediaserver.day_of(str(moment)) for moment in moments}
    last = datetime.datetime.fromtimestamp(max(moments), datetime.UTC).isoformat()
    return movie._replace(last=max(movie.last, last), film=movie.film._replace(
        dates=tuple(sorted(days | set(movie.film.dates)))))


def _movie(video: ET.Element, section: str) -> Movie:
    ids = _ids(video)
    original = video.get("originalTitle", "")
    try:
        rating = round(float(video.get("userRating", "")))
    except ValueError:
        rating = 0
    film = Film(video.get("title", ""), video.get("year", ""),
                tmdb=ids.get("tmdb", ""), imdb=ids.get("imdb", ""),
                aliases=(original,) if original else (), rating=rating)
    times = _number(video, "viewCount")
    return Movie(video.get("ratingKey", ""), film, times > 0, section,
                 edition=video.get("editionTitle", ""), files=tuple(
                     part.get("file", "") for part in video.iter("Part")),
                 times=times, position=_number(video, "viewOffset"))


def _episode(video: ET.Element, section: str, shows: dict) -> Movie:
    show = video.get("grandparentRatingKey", "")
    ids, title, year = shows.get(show, ({}, video.get("grandparentTitle", ""), ""))
    found = _movie(video, section)
    season, number = video.get("parentIndex", ""), video.get("index", "")
    return found._replace(
        kind=mediaserver.EPISODE, show=show, show_ids=tuple(sorted(ids.items())),
        at=(int(season), int(number), int(number))
        if season.isdigit() and number.isdigit() else (),
        film=Film(title, year, tmdb=ids.get("tmdb", ""), imdb=ids.get("imdb", ""),
                  rating=found.film.rating))


# --- the reading a census counts with --------------------------------------------
# The facets below are child ELEMENTS (<Genre tag="Comedy"/>) except the
# studio, which is one attribute holding however many names are filed under
# it, separated by semicolons - which is how the server itself states them.

def _tags(entry: ET.Element, name: str) -> tuple[str, ...]:
    """The tags of one kind an item carries, in the order it lists them."""
    return tuple(tag.get("tag", "") for tag in entry.findall(name)
                 if tag.get("tag", ""))


def _studios(entry: ET.Element) -> tuple[str, ...]:
    return tuple(name.strip() for name in
                 (entry.get("studio", "") or "").split(";") if name.strip())


def _media_of(video: ET.Element) -> tuple[ItemMedia, ...]:
    """Every version of an item as the listing states it, each with the
    files it is kept in. A Part's own duration and size are preferred over
    the media's where it states them: a film split over several files has
    one length per file, not one for all of them."""
    found = []
    for media in video.iter("Media"):
        parts = tuple(
            ItemPart(part.get("file", ""), _number(part, "size"),
                     _number(part, "duration") or _number(media, "duration"),
                     part.get("container", "") or media.get("container", ""))
            for part in media.iter("Part"))
        found.append(ItemMedia(
            _number(media, "duration"), _number(media, "bitrate"),
            _number(media, "width"), _number(media, "height"),
            media.get("videoFrameRate", ""), media.get("videoCodec", ""),
            _number(media, "audioChannels"), media.get("audioCodec", ""),
            _number(media, "audioBitrate"), media.get("container", ""), parts))
    return tuple(found)


def _item(entry: ET.Element, kind: str) -> LibraryItem:
    """One listed film, show or episode as a census record. No field of it
    is a viewing statistic: what it was played and how it was rated are
    left unread here on purpose."""
    return LibraryItem(
        entry.get("ratingKey", ""), kind, entry.get("title", ""),
        entry.get("originalTitle", ""), entry.get("year", ""),
        entry.get("editionTitle", ""), entry.get("contentRating", ""),
        _studios(entry), _ids(entry), _tags(entry, "Genre"),
        _tags(entry, "Country"), _tags(entry, "Collection"),
        entry.get("parentIndex", ""), entry.get("index", ""),
        entry.get("grandparentRatingKey", ""),
        entry.get("grandparentTitle", ""), _media_of(entry))


def _extra(video: ET.Element) -> LibraryExtra:
    """One extra as a census record, typed by Plex's own word for it: the
    ``subtype`` where it states one, else the name of its ``extraType``
    number. The measurements are the first media's where there is one and
    the element's own where there is not - an online extra's being what
    Plex streams rather than what a disk holds, hence a file that may be
    empty while a size and a length are not."""
    subtype = video.get("subtype", "") \
        or _EXTRA_TYPES.get(video.get("extraType", ""), "")
    media = next(iter(video.iter("Media")), None)
    part = next(iter(media.iter("Part")), None) if media is not None else None
    source = media if media is not None else video
    return LibraryExtra(
        video.get("ratingKey", ""), video.get("title", ""), subtype,
        _number(source, "duration") or _number(video, "duration"),
        _number(source, "bitrate"), _number(source, "width"),
        _number(source, "height"), source.get("videoCodec", ""),
        source.get("container", ""),
        part.get("file", "") if part is not None else "",
        _number(part, "size") if part is not None else 0)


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
