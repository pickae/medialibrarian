"""A Jellyfin server's films and episodes, read, marked watched and rated over
its own HTTP API.

The same few calls :mod:`medialib.lib.plexserver` makes, with curl, as JSON:
the user's libraries, every item in one of them with its ids, versions and the
user's data for it, and the call that changes that data. The server, its API key
and the user come from ``jellyfinUrl``, ``jellyfinApiKey`` and ``jellyfinUser``;
the key goes to curl on stdin, in a header, so it is in neither the process table
nor a URL a log might keep.

Jellyfin differs from Plex in what it keeps, and the client says so through
its provider's capabilities rather than pretending otherwise:

* there is no play history - only whether a film was played, and when last.
  Each read adds that last day to the days the cache already remembers, so a
  play seen once is not lost when the film is played again;
* a film can be marked played as of a given moment and a number of times,
  which Plex cannot;
* the rating is the user's own, kept by the server out of the 10 Letterboxd
  rates by, though Jellyfin's own player does not show it;
* there is no watchlist, so the user's favourites stand in for one, and no
  catalogue of films the server does not hold.

The census readers - :meth:`Server.libraries`, :meth:`Server.library_items`
and :meth:`Server.item_extras`, behind ``content-census -p`` - are the
exception to all of the above being about watching: they read the views,
the items of a view with every version's streams and the collections each
item belongs to, and the special features and local trailers attached to an
item, asking for no user data anywhere. A census counts what a library
HOLDS.
"""

from __future__ import annotations

import datetime
import json
import os
import re
import time
import urllib.parse

from medialib.lib import mediaserver, webfetch
from medialib.lib.filmmatch import Film
from medialib.lib.mediaserver import (
    Copy,
    ItemMedia,
    ItemPart,
    Library,
    LibraryExtra,
    LibraryItem,
    Movie,
    Told,
    Wanted,
)

__all__ = ["JellyfinError", "Server", "from_environment", "local", "NAME",
           "LOCAL", "ItemPart", "ItemMedia", "LibraryItem", "LibraryExtra"]

# The provider this client is, in :data:`mediaserver.PROVIDERS`.
NAME = "jellyfin"

# Where a Jellyfin server answers on the machine it runs on.
LOCAL = "http://localhost:8096"

# What a film is read with: its ids, its file and versions, and the name it
# was released under where that is another.
_FIELDS = "ProviderIds,Path,MediaSources,OriginalTitle"

# What a census reads an item with: the same, plus the streams of every
# version, the chapter marks, and the facets Jellyfin keeps behind field
# groups rather than in every answer - genres, studios, production
# locations (its countries), and the pixels as the item states them. No
# user data is asked for: a census counts what a library holds.
_CENSUS_FIELDS = ("ProviderIds,Path,MediaSources,MediaStreams,Chapters,"
                  "Genres,Studios,OriginalTitle,ProductionLocations,"
                  "Width,Height")

# How many items one census request asks for. A library larger than this
# comes back page by page until its own total says there is no more.
_CENSUS_PAGE = 500

# The views a census counts, as Jellyfin types them: everything else on the
# server - music, home video, box sets of their own - passes through under
# its own word and is refused by name where it is named.
_VIEWS = {"movies": "movie", "tvshows": "show"}

# How many of the units Jellyfin counts a position in make a millisecond.
_TICKS = 10_000

# A user named by the id Jellyfin gives it rather than by its name.
_USER_ID = re.compile(r"^[0-9a-f]{32}$")


class JellyfinError(mediaserver.MediaServerError):
    """The server could not be asked, or gave an answer that is not one."""


class Server:
    def __init__(self, url: str, key: str, user: str = "") -> None:
        self.url = url.rstrip("/")
        self.key = key
        self.user = user
        self._user_id = user if _USER_ID.match(user) else ""


    def _ask(self, path: str, params=(), method: str = "GET", body=None):
        """``path`` on the server, with ``params`` in its query, as the JSON
        it answers - None where it answers nothing."""
        address = self.url + path
        if params:
            address += "?" + urllib.parse.urlencode(list(params))
        headers = ["Accept: application/json"]
        if self.key:
            headers.append('Authorization: MediaBrowser Token="%s"' % self.key)
        if body is not None:
            headers.append("Content-Type: application/json")
        reply = webfetch.fetch(
            address, method=method, headers=headers, own=True, seconds=120,
            data=None if body is None else json.dumps(body))
        if reply.body is None:
            raise JellyfinError("%s%s: %s" % (self.url, path, reply.error))
        if not reply.body.strip():
            return None
        try:
            return json.loads(reply.body)
        except ValueError as error:
            raise JellyfinError("%s%s: not an answer from Jellyfin (%s)"
                                % (self.url, path, error)) from error

    def version(self) -> str:
        """Which Jellyfin this is, "12.4.0"."""
        return str((self._ask("/System/Info/Public") or {}).get("Version", ""))

    def rescan(self, folder: str) -> None:
        """The server told that something in ``folder`` changed, which has it
        scan the nearest folder it knows."""
        self._ask("/Library/Media/Updated", method="POST", body={
            "Updates": [{"Path": folder, "UpdateType": "Modified"}]})

    def user_id(self) -> str:
        """The id of the user whose plays and ratings are read: ``user`` by
        name, or the server's one user where none is named."""
        if self._user_id:
            return self._user_id
        users = self._ask("/Users") or []
        if self.user:
            found = [user for user in users
                     if str(user.get("Name", "")).casefold() == self.user.casefold()]
        else:
            found = users if len(users) == 1 else []
        if len(found) != 1:
            raise JellyfinError(
                "%s: no user named \"%s\" - jellyfinUser is one of: %s"
                % (self.url, self.user, ", ".join(str(user.get("Name", ""))
                                                   for user in users))
                if self.user else
                "%s: the server has %d users - set jellyfinUser to the one "
                "whose films these are" % (self.url, len(users)))
        self._user_id = str(found[0].get("Id", ""))
        return self._user_id

    def _sections(self, *types: str) -> list[tuple[str, str]]:
        """Every library of these types the user sees, as (id, name)."""
        answer = self._ask("/UserViews", (("userId", self.user_id()),)) or {}
        return [(str(view.get("Id", "")), str(view.get("Name", "")))
                for view in answer.get("Items", ())
                if view.get("CollectionType") in types]

    def movie_sections(self) -> list[tuple[str, str]]:
        """Every movie library the user sees, as (id, name)."""
        return self._sections("movies")

    def _items(self, section: str = "", kinds: str = "Movie",
               only: tuple = ()) -> list:
        """The items of these kinds in one library, or in all of them."""
        answer = self._ask("/Items", (
            ("userId", self.user_id()), *((("ParentId", section),) if section else ()),
            ("Recursive", "true"), ("IncludeItemTypes", kinds),
            ("Fields", _FIELDS), ("EnableUserData", "true"), *only)) or {}
        return list(answer.get("Items", ()))

    def movies(self, sections=()) -> list[Movie]:
        """Every film in the movie libraries - only the ones named in
        ``sections``, where it names any - each with the last day it was
        played."""
        return [_movie(item, title) for key, title in self.movie_sections()
                if not sections or title in sections
                for item in self._items(key)]

    def episodes(self) -> list[Movie]:
        """Every episode in the show libraries, each with the last day it was
        played."""
        found: list[Movie] = []
        for key, title in self.show_sections():
            shows = {str(item.get("Id", "")): item
                     for item in self._items(key, "Series")}
            found.extend(_episode(item, title, shows.get(
                str(item.get("SeriesId", "")), {}))
                for item in self._items(key, "Episode"))
        return found

    def library(self, cache: dict | None, whole: bool = False) -> Library:
        """Every film and episode in the libraries, read whole every time - a
        few requests, and the only read that sees every change - with the days
        played the cache remembers added to the last one the server says. A day
        the cache says a run stamped itself, by marking the film played, is no
        day the film was watched, and is left out."""
        now = int(time.time())
        sections = self._sections("movies", "tvshows")
        # Whatever libraries it had: a day stamped on a film stays a stamp when
        # a library is added.
        kept = cache if cache and mediaserver.cache_is_for(
            cache, NAME, self.url, cache.get("sections", [])) else None
        known = {entry["key"]: entry for entry in (kept or {}).get("movies", ())}
        movies = []
        for movie in [*self.movies(), *self.episodes()]:
            entry = known.get(movie.key, {})
            stamped = set(entry.get("marked", ()))
            days = (set(entry.get("dates", ())) | set(movie.film.dates)) - stamped
            movies.append(movie._replace(
                last="" if _day(movie.last) in stamped else movie.last,
                film=movie.film._replace(dates=tuple(sorted(days)))))
        wanted = self.watchlist()
        fresh = mediaserver.cache(NAME, self.url, sections, now, now, movies, wanted)
        for entry in fresh["movies"]:
            stamped = known.get(entry["key"], {}).get("marked")
            if stamped:
                entry["marked"] = list(stamped)
        return Library(movies, fresh, True, wanted)

    def copies(self) -> list[Copy]:
        """Every version of every film in the movie libraries, with the file
        or files it is kept in. The first version is the film itself; the
        others carry the label their file name gives them."""
        found: list[Copy] = []
        for key, title in self.movie_sections():
            for item in self._items(key):
                movie = _movie(item, title)
                for at, source in enumerate(item.get("MediaSources") or ()):
                    path = str(source.get("Path", ""))
                    files = [path]
                    if at == 0 and int(item.get("PartCount") or 0) > 1:
                        files += self._parts(movie.key)
                    found.append(Copy(movie.key, movie.film, title,
                                      _edition(source, path), tuple(files)))
        return found

    def show_sections(self) -> list[tuple[str, str]]:
        """Every show library the user sees, as (id, name)."""
        return self._sections("tvshows")

    def episode_copies(self) -> list[mediaserver.EpisodeCopy]:
        """Every version of every episode in the show libraries: the series
        read once for their provider ids, then the episodes with their
        season, number and files."""
        found: list[mediaserver.EpisodeCopy] = []
        for key, title in self.show_sections():
            shows: dict = {}
            answer = self._ask("/Items", (
                ("userId", self.user_id()), ("ParentId", key),
                ("Recursive", "true"), ("IncludeItemTypes", "Series"),
                ("Fields", "ProviderIds"))) or {}
            for item in answer.get("Items", ()):
                ids = {str(name).lower(): str(value) for name, value
                       in (item.get("ProviderIds") or {}).items() if value}
                shows[str(item.get("Id", ""))] = (ids, str(item.get("Name", "")))
            answer = self._ask("/Items", (
                ("userId", self.user_id()), ("ParentId", key),
                ("Recursive", "true"), ("IncludeItemTypes", "Episode"),
                ("Fields", "Path,MediaSources"))) or {}
            for item in answer.get("Items", ()):
                season, episode = item.get("ParentIndexNumber"), \
                    item.get("IndexNumber")
                if not isinstance(season, int) or not isinstance(episode, int):
                    continue
                ids, show_title = shows.get(str(item.get("SeriesId", "")),
                                            ({}, str(item.get("SeriesName", ""))))
                for source in item.get("MediaSources") or ():
                    found.append(mediaserver.EpisodeCopy(
                        str(item.get("Id", "")), ids, show_title, season,
                        episode, title, (str(source.get("Path", "")),)))
        return found

    def _parts(self, key: str) -> list[str]:
        """The files after the first of a film split into parts."""
        return [str(item.get("Path", ""))
                for item in self._additional_parts(key)]

    def _additional_parts(self, key: str) -> list[dict]:
        """The files after the first of an item split into parts, each as
        the server states it: a path, and a size and a length where it has
        one."""
        answer = self._ask("/Videos/%s/AdditionalParts" % key,
                           (("userId", self.user_id()),)) or {}
        return [item for item in answer.get("Items", ())
                if isinstance(item, dict)]

    # --- what a census of a library counts ------------------------------------
    # The views, the items of a view and the extras of an item, as the shared
    # census records (:mod:`medialib.lib.mediaserver`). Jellyfin answers JSON
    # where Plex answers XML, and keeps a good deal more per item - the
    # streams of every version, the chapter marks, the collections - which
    # the readers below take. None of them asks for user data: a census
    # counts what a library HOLDS, and EnableUserData is not asked anywhere
    # here, so no play statistic reaches a record even by accident.

    def libraries(self) -> list[tuple[str, str, str]]:
        """Every library on the server as (id, name, kind): the census's
        word for a movie or a show view, and Jellyfin's own type where it
        is neither."""
        answer = self._ask("/UserViews", (("userId", self.user_id()),)) or {}
        return [(str(view.get("Id", "")), str(view.get("Name", "")),
                 _VIEWS.get(str(view.get("CollectionType", "")),
                            str(view.get("CollectionType", ""))))
                for view in answer.get("Items", ())
                if isinstance(view, dict)]

    def library_items(self, key: str, kind: str) -> list[LibraryItem]:
        """Every item a view lists: the films of a movie view, or its
        series AND its episodes of a show view. Each carries the
        collections it belongs to, which Jellyfin keeps in box sets rather
        than on the item, and the files after the first of whatever is
        split into parts."""
        try:
            collections = self._collections_of(key)
        except mediaserver.MediaServerError:
            # A facet is never worth losing a library over.
            collections = {}
        if kind == "movie":
            return [self._movie_item(item, collections)
                    for item in self._listed(key, "Movie")
                    # An extra the listing carries anyway (however old a
                    # server files them) belongs to the extras shelf.
                    if not item.get("ExtraType")]
        shows = [self._show_item(item, collections)
                 for item in self._listed(key, "Series")]
        episodes = [self._episode_item(item, collections)
                    for item in self._listed(key, "Episode")]
        return shows + episodes

    def item_extras(self, rating_key: str) -> list[LibraryExtra]:
        """The extras attached to one item: its special features and its
        local trailers, each typed by Jellyfin's own word for it. Theme
        songs, theme videos and intros are not counted - the census counts
        the footage a library holds, and those live apart from it. An item
        offered an extra twice has it listed once."""
        found: list[LibraryExtra] = []
        seen: set = set()
        for route in ("/SpecialFeatures", "/LocalTrailers"):
            answer = self._ask("/Items/%s%s" % (rating_key, route))
            for dto in answer if isinstance(answer, list) else ():
                key = str(dto.get("Id", ""))
                if not key or key in seen:
                    continue
                seen.add(key)
                found.append(_extra_item(dto))
        return found

    def _listed(self, view: str, kinds: str) -> list[dict]:
        """The items of these kinds in one view, page by page until the
        server's own total says there is no more: a large library is one
        walk however long it answers."""
        found: list = []
        start = 0
        while True:
            answer = self._ask("/Items", (
                ("userId", self.user_id()), ("ParentId", view),
                ("Recursive", "true"), ("IncludeItemTypes", kinds),
                ("Fields", _CENSUS_FIELDS),
                ("StartIndex", str(start)), ("Limit", str(_CENSUS_PAGE)),
            )) or {}
            page = [item for item in answer.get("Items", ())
                    if isinstance(item, dict)]
            found.extend(page)
            total = answer.get("TotalRecordCount")
            if not page or not isinstance(total, int) \
                    or start + len(page) >= total:
                return found
            start += len(page)

    def _collections_of(self, view: str) -> dict:
        """Which items of a view belong to which collections, by member id:
        every box set of the view, then the members of each. Asking per
        item instead would be one request apiece over the whole library;
        asking per box set is one apiece over the collections, which are
        the far fewer of the two."""
        members: dict = {}
        for box in self._listed(view, "BoxSet"):
            name = str(box.get("Name", ""))
            box_id = str(box.get("Id", ""))
            if not name or not box_id:
                continue
            for member in self._bare(box_id):
                members.setdefault(str(member.get("Id", "")), []).append(name)
        return {item_id: tuple(names) for item_id, names in members.items()}

    def _bare(self, view: str) -> list[dict]:
        """The direct contents of one folder, ids and names only - what
        reading a box set's membership needs and nothing more."""
        found: list = []
        start = 0
        while True:
            answer = self._ask("/Items", (
                ("userId", self.user_id()), ("ParentId", view),
                ("StartIndex", str(start)), ("Limit", str(_CENSUS_PAGE)),
            )) or {}
            page = [item for item in answer.get("Items", ())
                    if isinstance(item, dict)]
            found.extend(page)
            total = answer.get("TotalRecordCount")
            if not page or not isinstance(total, int) \
                    or start + len(page) >= total:
                return found
            start += len(page)

    def _movie_item(self, dto: dict, collections: dict) -> LibraryItem:
        return _item(dto, "movie", collections, self._split_files(dto))

    def _episode_item(self, dto: dict, collections: dict) -> LibraryItem:
        return _item(dto, "episode", collections, self._split_files(dto))

    def _show_item(self, dto: dict, collections: dict) -> LibraryItem:
        return _item(dto, "show", collections, [])

    def _split_files(self, dto: dict) -> list[dict]:
        """The files after the first of an item split into parts, where the
        server says it is split."""
        if not _whole_number(dto.get("PartCount")) > 1:
            return []
        return self._additional_parts(str(dto.get("Id", "")))

    def tell(self, movie: Movie, told: Told) -> str:
        """Everything in one call, so that a run that is stopped leaves no item
        half told. Told that an item was played and not when, the server may
        date it itself, and that day is answered.

        The user's data has a ``Likes`` too, which is never sent: setting it
        replaces the rating."""
        data: dict = {}
        if told.played:
            data.update(Played=True, PlayCount=max(told.times, movie.times, 1))
            if movie.position:
                data["PlaybackPositionTicks"] = 0
        elif told.times:
            data["PlayCount"] = told.times
        if told.last:
            data["LastPlayedDate"] = _moment(told.last)
        if told.position:
            data["PlaybackPositionTicks"] = told.position * _TICKS
        if told.rating:
            data["Rating"] = told.rating
        answer = self._ask("/UserItems/%s/UserData" % movie.key,
                           (("userId", self.user_id()),), method="POST", body=data)
        if not told.played or told.last:
            return ""
        if not isinstance(answer, dict):
            return datetime.date.today().isoformat()
        return _day(str(answer.get("LastPlayedDate") or ""))

    def watchlist(self, known: list | None = None) -> list[Wanted]:
        """The user's favourites that are still to be watched, films and shows:
        Jellyfin has no other list. A favourite that was watched is just that."""
        return [_wanted(item) for item in self._items(
            kinds="Movie,Series", only=(("isFavorite", "true"),))
            if not (item.get("UserData") or {}).get("Played")]

    def catalogue_key(self, film: Film, kind: str = "movie",
                      show_ids: tuple = ()) -> str:
        """Jellyfin has no catalogue of what it does not hold."""
        return ""

    def add_to_watchlist(self, key: str) -> None:
        self._ask("/UserFavoriteItems/%s" % key, (("userId", self.user_id()),),
                  method="POST")


def _moment(last: str) -> str:
    """A day or an ISO time as the moment Jellyfin is told a film was played: of
    a day its noon, in UTC - the same calendar day read back anywhere from
    UTC-11 to UTC+11."""
    when = _when(last) if "T" in last else None
    return when.strftime("%Y-%m-%dT%H:%M:%S.000Z") if when \
        else last[:10] + "T12:00:00.000Z"


def _when(moment: str) -> datetime.datetime | None:
    """A moment Jellyfin writes - "2024-05-01T20:00:00.0000000Z" - in UTC, or
    None where it is not one."""
    text = re.sub(r"(\.\d{6})\d+", r"\1", moment.strip()).replace("Z", "+00:00")
    try:
        when = datetime.datetime.fromisoformat(text)
    except ValueError:
        return None
    return when.replace(tzinfo=datetime.UTC) if when.tzinfo is None \
        else when.astimezone(datetime.UTC)


def _day(moment: str) -> str:
    """The local day of a moment Jellyfin writes, or "" where it is not one."""
    when = _when(moment)
    return when.astimezone().date().isoformat() if when else ""


def _edition(source: dict, path: str) -> str:
    """The label a version was given - "" for the film itself, whose version
    Jellyfin names after its whole file."""
    name = str(source.get("Name", ""))
    stem = os.path.splitext(re.split(r"[\\/]", path)[-1])[0]
    return "" if not name or name == stem else name


def _ids(item: dict) -> dict[str, str]:
    """An item's ids by the catalogue each is of."""
    return {str(key).lower(): str(value)
            for key, value in (item.get("ProviderIds") or {}).items() if value}


def _whole_number(value) -> int:
    return value if isinstance(value, int) and value > 0 else 0


def _movie(item: dict, section: str) -> Movie:
    ids = _ids(item)
    original = str(item.get("OriginalTitle") or "")
    title = str(item.get("Name", ""))
    data = item.get("UserData") or {}
    try:
        rating = round(float(data.get("Rating") or 0))
    except (TypeError, ValueError):
        rating = 0
    played = bool(data.get("Played"))
    # Of an item only begun, this is the moment it was put down.
    when = _when(str(data.get("LastPlayedDate") or "")) if played else None
    day = when.astimezone().date().isoformat() if when else ""
    film = Film(title, str(item.get("ProductionYear") or ""),
                tmdb=ids.get("tmdb", ""), imdb=ids.get("imdb", ""),
                aliases=(original,) if original and original != title else (),
                rating=rating, dates=(day,) if day else ())
    return Movie(str(item.get("Id", "")), film, played, section,
                 files=tuple(str(source.get("Path", ""))
                             for source in item.get("MediaSources") or ()),
                 last=when.isoformat() if when else "",
                 times=_whole_number(data.get("PlayCount")),
                 position=_whole_number(data.get("PlaybackPositionTicks")) // _TICKS)


def _episode(item: dict, section: str, show: dict) -> Movie:
    ids, found = _ids(show), _movie(item, section)
    season, number = item.get("ParentIndexNumber"), item.get("IndexNumber")
    at: tuple = ()
    if isinstance(season, int) and isinstance(number, int):
        # A file of several episodes is one item here, numbered by its first and
        # last.
        at = season, number, max(number, _whole_number(item.get("IndexNumberEnd")))
    return found._replace(
        kind=mediaserver.EPISODE, show=str(item.get("SeriesId", "")),
        show_ids=tuple(sorted(ids.items())),
        at=at,
        film=Film(str(show.get("Name") or item.get("SeriesName", "")),
                  str(show.get("ProductionYear") or ""), tmdb=ids.get("tmdb", ""),
                  imdb=ids.get("imdb", ""), rating=found.film.rating,
                  dates=found.film.dates))


def _wanted(item: dict) -> Wanted:
    show = item.get("Type") == "Series"
    return Wanted(str(item.get("Id", "")), _movie(item, "").film._replace(
        dates=(), rating=0), "show" if show else "movie",
        tuple(sorted(_ids(item).items())) if show else ())


def local() -> Server:
    """The server ``jellyfinUrl`` names, or else the one on this machine."""
    return Server(os.environ.get("jellyfinUrl", "") or LOCAL,
                  os.environ.get("jellyfinApiKey", ""),
                  os.environ.get("jellyfinUser", ""))


def from_environment(account: str = "") -> Server | None:
    """The server ``jellyfinUrl`` and ``jellyfinApiKey`` name, read for
    ``account`` - a user's name - or ``jellyfinUser`` where that is "";
    None while the key is unset."""
    key = os.environ.get("jellyfinApiKey", "")
    if not key:
        return None
    return Server(os.environ.get("jellyfinUrl", "") or LOCAL, key,
                  account or os.environ.get("jellyfinUser", ""))


# --- the reading a census counts with --------------------------------------------

def _year(dto: dict) -> str:
    """The release year as the census keeps it: the production year where
    there is one, else the year of the premiere date."""
    year = str(dto.get("ProductionYear") or "").strip()
    if year.isdigit():
        return year
    premiere = str(dto.get("PremiereDate") or "").strip()
    if len(premiere) >= 4 and premiere[:4].isdigit():
        return premiere[:4]
    return ""


def _text_list(values) -> tuple[str, ...]:
    """A list of names as the server sends it, empties dropped and blanks
    trimmed - genres and production locations among them."""
    found = []
    for value in values or ():
        if isinstance(value, str) and value.strip():
            found.append(value.strip())
    return tuple(found)


def _names(pairs) -> tuple[str, ...]:
    """The names of a list of {Name: ..., Id: ...} pairs - studios are
    kept that way, ids and all."""
    found = []
    for pair in pairs or ():
        if isinstance(pair, dict):
            name = str(pair.get("Name") or "").strip()
            if name:
                found.append(name)
    return tuple(found)


def _number_text(value) -> str:
    """An episode number as the census's text columns keep it: the digits
    as stated - season 0 among them, the specials' - and "" where none is."""
    return str(value) if isinstance(value, int) and value >= 0 else ""


def _ticks_ms(value) -> int:
    """A length as Jellyfin counts it, in milliseconds: nothing stated is
    no length, and no length is zero here, never a guess."""
    try:
        ticks = int(value)
    except (TypeError, ValueError):
        return 0
    return ticks // _TICKS if ticks > 0 else 0


def _chapter_count(dto: dict):
    """How many chapter marks an item holds, or None where the server
    states none - which is not the same as zero: a file of no chapters is
    counted as one chapter everywhere else in this repo, and only a count
    that was stated may become that one."""
    chapters = dto.get("Chapters")
    if isinstance(chapters, list):
        return len(chapters)
    return None


def _frame_rate(stream: dict) -> str:
    """The frame rate as the census's column keeps it, by Jellyfin's own
    reading: its average unless the average reads as nonsense - over 1000
    fps is a probe artifact, never a picture - and the real rate then."""
    rate = stream.get("AverageFrameRate")
    if not isinstance(rate, (int, float)) or isinstance(rate, bool) \
            or not 0 < rate < 1000:
        rate = stream.get("RealFrameRate")
    if not isinstance(rate, (int, float)) or isinstance(rate, bool) \
            or rate <= 0:
        return ""
    return str(rate)


# Jellyfin's video range types as the census's dynamic range enum spells
# them. The Dolby Vision readings that pair it with HDR10+ collapse onto
# DolbyVision: the census has no word for the pairing, and saying less than
# the file holds is kinder to an axis than inventing a bucket no other
# report has. A DOVIInvalid stream is no longer a claim of Dolby Vision at
# all, and stays unstated.
_RANGE_TYPES = {
    "SDR": "SDR",
    "HDR10": "HDR10",
    "HDR10Plus": "HDR10+",
    "HLG": "HLG",
    "DOVI": "DolbyVision",
    "DOVIWithHDR10": "DolbyVision+HDR10",
    "DOVIWithHLG": "DolbyVision+HLG",
    "DOVIWithSDR": "DolbyVision",
    "DOVIWithEL": "DolbyVision",
    "DOVIWithHDR10Plus": "DolbyVision",
    "DOVIWithELHDR10Plus": "DolbyVision",
}


def _media(dto: dict, extra_parts: list) -> tuple[ItemMedia, ...]:
    """Every version of an item as a census record. The streams of a
    version are its own where the server gives them per version, the
    item's where there is exactly one version for them to mean, and none
    where several versions share streams nobody spelled per-version -
    which would label one version's tracks onto another's. The files after
    the first of a split belong to the first version, as everywhere else
    in this client."""
    sources = [source for source in dto.get("MediaSources") or ()
               if isinstance(source, dict)]
    if not sources:
        # An item with no version of its own - a series above its episodes,
        # most of them - holds no files.
        return ()
    item_streams = dto.get("MediaStreams")
    sole = len(sources) == 1
    chapters = _chapter_count(dto) if sole else None
    runtime = _ticks_ms(dto.get("RunTimeTicks"))
    found = []
    for index, source in enumerate(sources):
        streams = source.get("MediaStreams")
        if not isinstance(streams, list) or not streams:
            streams = item_streams if sole and isinstance(item_streams, list) \
                else []
        video = next((stream for stream in streams
                      if isinstance(stream, dict)
                      and stream.get("Type") == "Video"), {})
        audio = [stream for stream in streams
                 if isinstance(stream, dict) and stream.get("Type") == "Audio"]
        subtitles = sum(1 for stream in streams
                        if isinstance(stream, dict)
                        and stream.get("Type") == "Subtitle")
        first_audio = audio[0] if audio else {}
        duration = _ticks_ms(source.get("RunTimeTicks")) or runtime
        container = str(source.get("Container") or dto.get("Container") or "")
        parts = [ItemPart(str(source.get("Path") or ""),
                          _whole_number(source.get("Size")), duration,
                          container)]
        if index == 0:
            parts += [ItemPart(str(extra.get("Path") or ""), 0,
                               _ticks_ms(extra.get("RunTimeTicks")) or runtime,
                               str(extra.get("Container") or container))
                      for extra in extra_parts if isinstance(extra, dict)]
        rate = _whole_number(video.get("BitRate"))
        found.append(ItemMedia(
            duration=duration,
            bitrate=rate // 1000 if rate else 0,
            width=_whole_number(video.get("Width"))
                  or _whole_number(dto.get("Width")),
            height=_whole_number(video.get("Height"))
                   or _whole_number(dto.get("Height")),
            frame_rate=_frame_rate(video),
            video_codec=str(video.get("Codec") or ""),
            audio_channels=_whole_number(first_audio.get("Channels")),
            audio_codec=str(first_audio.get("Codec") or ""),
            audio_bitrate=_whole_number(first_audio.get("BitRate")) // 1000,
            container=container,
            parts=tuple(parts),
            audio_tracks=len(audio) if streams else None,
            subtitles=subtitles if streams else None,
            chapters=chapters,
            dynamic_range=_RANGE_TYPES.get(
                str(video.get("VideoRangeType") or ""), "") if video else "",
        ))
    return tuple(found)


def _extra_item(dto: dict) -> LibraryExtra:
    """One extra as a census record, typed by Jellyfin's own word for it.
    The measurements are its first version's: an extra scanned from a disk
    has a file and a size, and one offered online may have neither."""
    sources = [source for source in dto.get("MediaSources") or ()
               if isinstance(source, dict)]
    source = sources[0] if sources else {}
    streams = source.get("MediaStreams")
    if not isinstance(streams, list):
        item_streams = dto.get("MediaStreams")
        streams = item_streams if isinstance(item_streams, list) else []
    video = next((stream for stream in streams
                  if isinstance(stream, dict)
                  and stream.get("Type") == "Video"), {})
    rate = _whole_number(video.get("BitRate"))
    return LibraryExtra(
        rating_key=str(dto.get("Id", "")),
        title=str(dto.get("Name") or ""),
        extra_type=str(dto.get("ExtraType") or ""),
        duration=_ticks_ms(source.get("RunTimeTicks"))
                 or _ticks_ms(dto.get("RunTimeTicks")),
        bitrate=rate // 1000 if rate else 0,
        width=_whole_number(video.get("Width"))
              or _whole_number(dto.get("Width")),
        height=_whole_number(video.get("Height"))
               or _whole_number(dto.get("Height")),
        video_codec=str(video.get("Codec") or ""),
        container=str(source.get("Container") or dto.get("Container") or ""),
        file=str(source.get("Path") or dto.get("Path") or ""),
        size=_whole_number(source.get("Size")),
    )


def _item(dto: dict, kind: str, collections: dict,
          extra_parts: list) -> LibraryItem:
    """One listed film, episode or series as a census record. No field of
    it is a viewing statistic: nothing here asks for user data, so there
    is none to leave out. The edition stays empty on purpose - Jellyfin
    keeps a film's versions inside one entry as media sources, and the
    census counts every file of every version; an edition title is a Plex
    notion, and inventing one here would say what the server did not."""
    key = str(dto.get("Id", ""))
    episode = kind == "episode"
    return LibraryItem(
        rating_key=key,
        kind=kind,
        title=str(dto.get("Name") or ""),
        original_title=str(dto.get("OriginalTitle") or ""),
        year=_year(dto),
        edition="",
        content_rating=str(dto.get("OfficialRating") or ""),
        studios=_names(dto.get("Studios")),
        ids=_ids(dto),
        genres=_text_list(dto.get("Genres")),
        countries=_text_list(dto.get("ProductionLocations")),
        collections=collections.get(key, ()),
        season=_number_text(dto.get("ParentIndexNumber")) if episode else "",
        episode=_number_text(dto.get("IndexNumber")) if episode else "",
        parent=str(dto.get("SeriesId") or "") if episode else "",
        parent_title=str(dto.get("SeriesName") or "") if episode else "",
        media=_media(dto, extra_parts),
        episode_end=_number_text(dto.get("IndexNumberEnd")) if episode else "",
    )
