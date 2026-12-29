"""The media servers a library is kept for, and what every one of them is
asked the same way.

A server is one entry in :data:`PROVIDERS`: how it names films on disk, what
it can and cannot do, the settings it is reached with, and the module its
client lives in. The ``mediaServer`` setting picks one; nothing else in the
commands says which server it is talking to. A third server is a module
answering :class:`MediaServer` and one more entry here.

The films a server holds are read into the same shapes whichever server it
is - :class:`Movie`, :class:`Copy`, :class:`Wanted` - and a library read is
kept between runs in the same cache, so the sync reads only what changed.
"""

from __future__ import annotations

import datetime
import importlib
import os
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol

from medialib.lib import clioptions
from medialib.lib.enums import shell_lower

if TYPE_CHECKING:
    from medialib.lib.filmmatch import Film

__all__ = ["MediaServerError", "Movie", "Told", "Copy", "EpisodeCopy", "Wanted",
           "Library", "ItemPart", "ItemMedia", "LibraryItem", "LibraryExtra",
           "Capabilities", "Naming", "SeriesNaming", "Provider", "MediaServer",
           "PROVIDERS", "DEFAULT", "naming", "provider", "updated"]


class MediaServerError(Exception):
    """The server could not be asked, or gave an answer that is not one."""


# What a :class:`Movie` that is no film says it is.
EPISODE = "episode"


class Movie(NamedTuple):
    """One film or episode in a server's library: the server's key for it, and
    the film - with its rating, and the days it was played once the library has
    been read. An episode's film is its show, with the show's ids and the
    episode's own rating and days."""

    key: str
    film: Film
    played: bool
    section: str
    kind: str = "movie"         # or "episode"
    at: tuple = ()              # season, first and last episode; () where unnumbered
    show: str = ""              # the server's key for the episode's show
    show_ids: tuple = ()        # (scheme, id) pairs, TheTVDB's among them
    edition: str = ""
    files: tuple = ()
    last: str = ""              # the last play that is no stamp, ISO time in UTC
    times: int = 0              # how often it was played
    position: int = 0           # milliseconds


class Told(NamedTuple):
    """What a server is told of one film or episode. What is empty stays as it
    is there."""

    played: bool = False
    last: str = ""              # when it was last played, a day or an ISO time
    times: int = 0
    position: int = 0           # milliseconds
    rating: int = 0             # out of 10


class Copy(NamedTuple):
    """One version of a film in a library - a server merges several into one
    film - with its edition and the file or files it is kept in (several for
    a film split into parts)."""

    key: str
    film: Film
    section: str
    edition: str
    files: tuple


class EpisodeCopy(NamedTuple):
    """One version of one episode in a show library: the server's key for
    it, the show's catalogue ids ({"imdb": ..., "tmdb": ..., "tvdb": ...}),
    the season and episode, the library, and the files it is kept in."""

    key: str
    show_ids: dict
    show_title: str
    season: int
    episode: int
    section: str
    files: tuple


class Wanted(NamedTuple):
    """A film or a show on the account's watchlist: the server's id for it, and
    what it is."""

    key: str
    film: Film
    kind: str = "movie"         # or "show"
    show_ids: tuple = ()


class Library(NamedTuple):
    """A library read: its films and episodes, what to keep for the next read, and
    whether it was read whole."""

    movies: list
    cache: dict
    whole: bool
    watchlist: Sequence = ()


# --- what a census of a library counts -------------------------------------------
# The shapes ``content-census -p`` reads a server's holdings into, whichever
# server it is: every item a library lists, every version and file of it, and
# every extra attached to an item with the type the server gives it. A field a
# server does not state stays at its default - None where zero would be a lie
# ("no chapters" and "nobody said" are different facts) and "" for a text.
# Nothing here carries a viewing statistic: there is no field for one to land
# in, and the readers that fill these ask for none.

class ItemPart(NamedTuple):
    """One file of one version - what the video report of a census is a row
    per of. ``duration`` and ``size`` are 0 where the server states neither,
    which is not the same as zero of either."""

    file: str
    size: int
    duration: int      # milliseconds
    container: str


class ItemMedia(NamedTuple):
    """One version of an item as the server states it: the pixels, the codecs,
    the rates and the files. ``bitrate`` is the version's overall rate in
    kbit/s where the server states one as such; ``audio_bitrate`` is 0 where
    it states none. The three counts a disk census gets from a probe are
    None - nobody stated them - unless the server does state them: a
    Jellyfin library does, a Plex section listing does not."""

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
    audio_tracks: int | None = None    # how many audio streams there are
    subtitles: int | None = None       # how many subtitle streams there are
    chapters: int | None = None        # how many chapter marks the file holds
    dynamic_range: str = ""            # the census's own enum, where stated


class LibraryItem(NamedTuple):
    """One thing a library lists: a film of a movie library, or a show or an
    episode of a show library. ``kind`` is the census's word for it. An
    episode's ``parent``/``parent_title`` are its show's key and title as the
    server filed them under; ``season``/``episode``/``episode_end`` are the
    numbers an episode is filed under, as the server states them. A film's
    are empty."""

    rating_key: str
    kind: str               # "movie", "show" or "episode"
    title: str
    original_title: str
    year: str
    edition: str
    content_rating: str
    studios: tuple          # of names
    ids: dict               # catalogue scheme -> id
    genres: tuple
    countries: tuple
    collections: tuple
    season: str
    episode: str
    parent: str
    parent_title: str
    media: tuple             # of ItemMedia
    episode_end: str = ""    # a file of several episodes ends at this number


class LibraryExtra(NamedTuple):
    """One extra attached to an item - a trailer, a featurette, a deleted
    scene - with the type the server gives it in its own word. ``file`` is ""
    for an extra kept only online rather than on a scanned disk."""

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


class Capabilities(NamedTuple):
    """What a server can be asked, where servers differ.

    ``play_history``: every day a film was played, rather than only the last.
    ``dated_marks``: a film marked played can be given the day it was watched.
    ``watchlist``: the account keeps a watchlist, with a catalogue to name a
    film it does not hold by. ``rating_in_ui``: the rating a run gives a film
    is one its own player shows.
    """

    play_history: bool
    dated_marks: bool
    watchlist: bool
    rating_in_ui: bool


class Naming(NamedTuple):
    """How a server's scanner wants a film named on disk.

    ``imdb`` and ``tmdb`` are the id tag, with ``%s`` for the number.
    ``edition`` is ``"tag"`` - ``{edition-Name}`` - or ``"label"``, a
    `` - Name`` after the whole name, or ``"both"``, the tag held off with that
    dash. ``tvdb`` is the tag a series named from TheTVDB carries; films never do.
    """

    imdb: str
    tmdb: str
    edition: str
    tvdb: str = "{tvdb-%s}"


class SeriesNaming(NamedTuple):
    """How a server's scanner wants a show's episodes named on disk.

    ``token`` is the case the season-and-episode token is written in:
    ``"plex"`` - ``s01e02`` - or ``"jellyfin"`` - ``S01E02``. ``before`` is
    what stands between the series and the token, ``after`` between the
    token and the episode's title. ``version`` is how a second copy of one
    episode - the converted one - is told apart: ``"bracket"`` writes
    `` [AV1]``, which Plex ignores and merges as a version; ``"label"``
    writes `` - AV1``, Jellyfin's version label.

    Jellyfin reads anything after a `` - `` as a version label, so its
    episode title is set off by a space alone: with a hyphen, two copies of
    one episode would read as two versions labelled with its title.
    """

    token: str = "plex"
    before: str = " - "
    after: str = " - "
    version: str = "bracket"


class Provider(NamedTuple):
    """One server medialib can keep a library for."""

    name: str
    display: str
    module: str
    naming: Naming
    capabilities: Capabilities
    # The settings it is reached with, the secret among them last - said
    # where a run cannot reach it.
    settings: tuple
    series: SeriesNaming = SeriesNaming()

    def client(self):
        return importlib.import_module(self.module)

    def from_settings(self, account: str = "") -> MediaServer | None:
        """The server its settings name, read for ``account`` - the server's
        own account where it is "" - or None while they are incomplete."""
        return self.client().from_environment(account)

    def local(self) -> MediaServer:
        """The server its settings name, or else the one on this machine."""
        return self.client().local()

    def hint(self) -> str:
        """What to set where the server cannot be reached."""
        return "set %s" % " and ".join(self.settings)


class MediaServer(Protocol):
    """What every server's client answers."""

    url: str

    def movie_sections(self) -> list[tuple[str, str]]: ...

    def library(self, cache: dict | None, whole: bool = False) -> Library: ...

    def movies(self, sections=()) -> list[Movie]: ...

    def copies(self) -> list[Copy]: ...

    # Every episode version in the show libraries (ingest-series' plex phase).
    def episode_copies(self) -> list[EpisodeCopy]: ...

    # What a census of a library counts (content-census -p): every library on
    # the server as (key, title, kind), every item one of them lists, and the
    # extras attached to one item by its type. None of the three asks for, or
    # reads, a viewing statistic.
    def libraries(self) -> list[tuple[str, str, str]]: ...

    def library_items(self, key: str, kind: str) -> list[LibraryItem]: ...

    def item_extras(self, rating_key: str) -> list[LibraryExtra]: ...

    # Says the day the server now has the film played on, where being told
    # leaves one the next read would take for a day it was watched - "" where
    # it leaves none.
    def tell(self, movie: Movie, told: Told) -> str: ...

    def watchlist(self, known: list | None = None) -> list[Wanted]: ...

    # The id of a film or show ("movie", "show") the server need not hold.
    def catalogue_key(self, film: Film, kind: str = "movie",
                      show_ids: tuple = ()) -> str: ...

    def add_to_watchlist(self, key: str) -> None: ...

    # Has it scan a folder again.
    def rescan(self, folder: str) -> None: ...


PROVIDERS: dict[str, Provider] = {
    "plex": Provider(
        "plex", "Plex", "medialib.lib.plexserver",
        Naming("{imdb-%s}", "{tmdb-%s}", "tag"),
        Capabilities(play_history=True, dated_marks=False, watchlist=True,
                     rating_in_ui=True),
        ("plexUrl", "plexToken")),
    "jellyfin": Provider(
        "jellyfin", "Jellyfin", "medialib.lib.jellyfinserver",
        Naming("[imdbid-%s]", "[tmdbid-%s]", "label", "[tvdbid-%s]"),
        Capabilities(play_history=False, dated_marks=True, watchlist=False,
                     rating_in_ui=False),
        ("jellyfinUrl", "jellyfinUser", "jellyfinApiKey"),
        SeriesNaming("jellyfin", " ", " ", "label")),
}

DEFAULT = "plex"

# The names that every server above reads: Plex's own, which Jellyfin 12 reads as
# well, but for the dash it needs ahead of an edition to take it for a version of
# the same film. A way of writing names, and no server to talk to.
BOTH = PROVIDERS["plex"]._replace(
    name="both", display="Plex and Jellyfin",
    naming=PROVIDERS["plex"].naming._replace(edition="both"))


def _named(variable: str, value: str, known: Mapping[str, Provider]) -> Provider:
    name = shell_lower(value.strip())
    if name not in known:
        raise clioptions.UsageError(
            'The %s setting names "%s". It is one of %s.'
            % (variable, value.strip(), ", ".join(known)))
    return known[name]


def provider() -> Provider:
    """The server the ``mediaServer`` setting names - refused, like a bad
    option, where it names none medialib knows."""
    return _named("mediaServer", os.environ.get("mediaServer", "") or DEFAULT,
                  PROVIDERS)


def naming() -> Provider:
    """The server the names are written for: ``mediaServerNaming`` where it
    is set - which may name :data:`BOTH` - and the server the commands talk to
    where it is not."""
    value = os.environ.get("mediaServerNaming", "")
    if not value.strip():
        return provider()
    return _named("mediaServerNaming", value, {**PROVIDERS, BOTH.name: BOTH})


# --- the cache a library read is kept in --------------------------------------

def cache(provider_name: str, url: str, sections: list, full: int, read: int,
          movies: list, wanted: list) -> dict:
    return {"provider": provider_name, "server": url,
            "sections": [list(pair) for pair in sections],
            "full": full, "read": read, "movies": [packed(movie) for movie in movies],
            "watchlist": [packed_wanted(entry) for entry in wanted]}


def cache_is_for(kept: dict | None, provider_name: str, url: str,
                 sections: list) -> bool:
    """Whether a kept cache is this server's, of these libraries. A cache
    from before servers were named in it is Plex's."""
    if not kept:
        return False
    return kept.get("provider", "plex") == provider_name \
        and kept.get("server") == url \
        and [list(pair) for pair in sections] == kept.get("sections")


def packed_film(film: Film) -> dict:
    return {"title": film.title, "year": film.year, "tmdb": film.tmdb,
            "imdb": film.imdb, "aliases": list(film.aliases),
            "rating": film.rating, "dates": list(film.dates)}


def unpacked_film(entry: dict) -> Film:
    from medialib.lib.filmmatch import Film

    return Film(entry["title"], entry["year"], entry["tmdb"], entry["imdb"],
                tuple(entry["aliases"]), rating=entry["rating"],
                dates=tuple(entry["dates"]))


def packed_wanted(entry: Wanted) -> dict:
    return dict(packed_film(entry.film), key=entry.key, kind=entry.kind,
                show_ids=[list(pair) for pair in entry.show_ids])


def unpacked_wanted(entry: dict) -> Wanted:
    return Wanted(entry["key"], unpacked_film(entry), entry.get("kind", "movie"),
                  _pairs(entry))


def _pairs(entry: dict) -> tuple:
    return tuple(tuple(pair) for pair in entry.get("show_ids", ()))


def packed(movie: Movie) -> dict:
    return dict({name: value for name, value in movie._asdict().items()
                 if name != "film"}, **packed_film(movie.film))


def unpacked(entry: dict) -> Movie:
    """What an entry does not say is as it is for a film that was never
    played."""
    said: dict[str, Any] = {name: entry[name] for name in Movie._fields
                            if name in entry}
    said.update(film=unpacked_film(entry), at=tuple(entry.get("at", ())),
                show_ids=_pairs(entry), files=tuple(entry.get("files", ())))
    return Movie(**said)


def updated(kept: dict, movie: Movie, stamped: str = "",
            places: dict | None = None) -> None:
    """Keep in ``kept`` what this run changed about a film on the server -
    and ``stamped``, the day telling it left on the server, which a later read
    is not to take for a day it was watched. ``places`` is where each key
    stands in it, for a caller with many to change."""
    if places is None:
        places = placed(kept)
    if movie.key not in places:
        return
    at = places[movie.key]
    marked = set(kept["movies"][at].get("marked", ()))
    if stamped:
        marked.add(stamped)
    else:
        # An earlier stamp on what is now a day it was watched is none.
        marked -= set(movie.film.dates)
    kept["movies"][at] = packed(movie)
    if marked:
        kept["movies"][at]["marked"] = sorted(marked)


def placed(kept: dict) -> dict:
    """Where each film and episode stands in what is kept, by its key."""
    return {entry["key"]: at for at, entry in enumerate(kept["movies"])}


def day_of(epoch: str) -> str:
    return datetime.datetime.fromtimestamp(int(epoch)).date().isoformat()
