"""What a Plex library holds, counted the way Plex recognises it.

``content-census -p`` is the command around it. The reading of the server
lives in :mod:`medialib.lib.plexserver`; this is the part that decides what
counts as ONE film and what counts as another copy of one, and renders the
rows of the three reports a Plex census writes beside the video report the
disk census also writes: the unique films or shows, and every extra attached
to anything in the library, by its type.

Nothing here touches a disk or a network. A film whose drive is not mounted
is counted exactly like one that is, because the server - not the folders
lying on the disks - is what is being counted, and a library spread over
five drives is one library to the server however many paths it would take
to walk it.

Two rules run through all of it. A work is grouped by a catalogue id where
its items carry one and by its title and year where they carry none, so two
items Plex matched to the same film are one film however they are spelled.
And nothing here is a viewing statistic: what a thing was played, how often
and how it was rated is deliberately nowhere in the shapes above, in the
records they are built from, or in the rows.

The rows are built by COLUMN NAME, looked up in :data:`medialib.lib.census.
COLUMNS` rather than laid out positionally: a column added there without a
value here is a loud KeyError, not a report silently shifted along by one.
"""

from __future__ import annotations

from typing import NamedTuple

from medialib.lib import census, runcontext, videobitrate
from medialib.lib.enums import shell_lower

__all__ = [
    "FilmTally",
    "ShowTally",
    "ExtraParent",
    "dedupe_extras",
    "group_films",
    "group_shows",
    "film_row",
    "show_row",
    "extra_row",
    "extra_rows",
    "video_row",
    "video_bitrate_of",
    "frame_rate_of",
    "ms_to_seconds",
    "decade_of",
]


# --- the readings a row is built out of ------------------------------------------

def ms_to_seconds(milliseconds: int) -> str:
    """A length as Plex states it - whole milliseconds - as seconds with
    millisecond precision, the shape the video report's column keeps. Zero
    or nothing stated is no length, and no length is empty, never 0.000."""
    if not milliseconds or milliseconds < 0:
        return ""
    return "%d.%03d" % (milliseconds // 1000, milliseconds % 1000)


def decade_of(year: str) -> str:
    """The decade a release year falls in, as the year it starts on - the
    bucket Plex's own decade filter offers. A year that is not a four-digit
    year is no decade."""
    year = (year or "").strip()
    if len(year) != 4 or not year.isdigit():
        return ""
    return str(int(year) // 10 * 10)


def frame_rate_of(stated: str) -> str:
    """The frame rate as the video report's column keeps it. Plex states it
    with a ``p`` or ``i`` behind the number - progressive or interlaced -
    which is not part of the rate; the number alone goes through the same
    rounding the probe's rates go through."""
    text = (stated or "").strip().lower()
    if text.endswith(("p", "i")):
        text = text[:-1]
    return census.to_frame_rate(text)


def video_bitrate_of(media, part) -> str:
    """The video bitrate as the video report's column keeps it, in bits per
    second. What the server states for the media is its first choice - the
    container's overall rate as Plex scanned it, audio included, where a
    disk census subtracts the audio's share because it can read the streams.
    Where no rate is stated, the one worked out from the file's own size and
    length stands in, the same figure a disk census falls back to."""
    if media.bitrate > 0:
        return str(media.bitrate * 1000)
    length = part.duration or media.duration
    if part.size > 0 and length > 0:
        return str(part.size * 8000 // length)
    return ""


def _bitrate_adequacy(codec: str, width: int, height: int, fps: str,
                      bits: str) -> str:
    """What that video's bitrate IS for what it is - the same model, tables
    and boundaries the disk census's -a judges a file with, and empty unless
    the run asked for it. Grain is the one axis a Plex census cannot ask
    for, for it costs a decode per file; it is weighed as an ordinary
    picture, the model's most generous reading, which never calls a film
    starved that a grain-aware run would not."""
    if not runcontext.get("CENSUS_ADEQUACY", ""):
        return ""
    if not width or not height or not bits.isdigit():
        return "unknown"
    adequate = videobitrate.adequate_video_bitrate(codec, str(width),
                                                   str(height), fps or "0", "")
    if not adequate:
        return "unknown"
    return videobitrate.bitrate_verdict(str(int(bits) // 1000), adequate)


def video_row(part, media, separator) -> census.Joined:
    """One file of a library as a row of the video report - the same columns
    the disk census writes, filled from what the server states of that file
    and no further. A column the server does not state stays empty: a Plex
    section listing states none of the subtitle tracks, the chapter marks or
    the dynamic range, while a Jellyfin item does state all three - an empty
    cell is the honest spelling of "nobody said", whichever server was
    asked."""
    fields = {
        "path": part.file,
        "sizeBytes": str(part.size) if part.size > 0 else "",
        "durationSeconds": ms_to_seconds(part.duration or media.duration),
        "videoBitrateBitsPerSecond": video_bitrate_of(media, part),
        "resolution": ("%sx%s" % (media.width, media.height)
                       if media.width and media.height else ""),
        "frameRateFps": frame_rate_of(media.frame_rate),
        "videoCodec": media.video_codec,
        "container": media.container or part.container,
        "dynamicRange": media.dynamic_range,
        "audioTracks": "" if media.audio_tracks is None
                        else str(media.audio_tracks),
        "firstAudioChannels": str(media.audio_channels)
                              if media.audio_channels else "",
        "firstAudioCodec": media.audio_codec,
        "firstAudioBitrateBitsPerSecond": str(media.audio_bitrate * 1000)
                                          if media.audio_bitrate else "",
        "subtitleTracks": "" if media.subtitles is None
                          else str(media.subtitles),
        "chapters": "" if media.chapters is None
                    else census.to_chapters(str(media.chapters)),
    }
    fields["bitrateAdequacy"] = _bitrate_adequacy(
        media.video_codec, media.width, media.height,
        fields["frameRateFps"], fields["videoBitrateBitsPerSecond"])
    return census.join([fields[name] for name in census.COLUMNS["video"]],
                       separator)


# --- grouping the items into the works Plex recognises ----------------------------

class FilmTally(NamedTuple):
    """One unique film of a movie library: whatever Plex holds of it, under
    whichever of its items, plus the facets it is filed under."""

    rating_key: str
    title: str
    original_title: str
    year: str
    decade: str
    tmdb: str
    imdb: str
    tvdb: str
    genres: tuple
    countries: tuple
    content_rating: str
    collections: tuple
    studios: tuple
    items: int           # the Plex items this film is held in
    editions: int        # distinct edition titles among them
    duplicates: int      # copies beyond the first of each edition
    split_items: int     # items held in more than one file
    file_count: int
    size_bytes: int
    duration_ms: int
    extras: tuple        # of the extras attached to any of its items


class ShowTally(NamedTuple):
    """One unique show of a show library, with its episodes counted the way
    films are: an episode held in several items is that many copies of one
    episode, and the show's facets are the ones its directory carries."""

    rating_key: str
    title: str
    year: str
    decade: str
    tmdb: str
    imdb: str
    tvdb: str
    genres: tuple
    countries: tuple
    content_rating: str
    collections: tuple
    studios: tuple
    episodes: int
    seasons: int         # distinct season markers, specials (0) among them
    duplicates: int      # episode copies beyond the first of each slot
    split_items: int     # episodes held in more than one file
    file_count: int
    size_bytes: int
    duration_ms: int
    extras: tuple


class ExtraParent(NamedTuple):
    """What an extra is attached to, as the extras report names it: the work
    it hangs off - a film, or a show (an extra attached to an episode is
    counted under its show, which is what the facets are for)."""

    rating_key: str
    title: str
    year: str
    kind: str            # "movie" or "show"


def _work_key(item) -> tuple:
    """The identity a work is grouped by: a catalogue id where the item
    carries one - TMDb first, then IMDb, then TVDB - else its title and
    year. Two items sharing either are one work however they are spelled;
    two same-titled films with no id AND no year between them are as alike
    as anything here can tell, and are counted as one."""
    for scheme in ("tmdb", "imdb", "tvdb"):
        value = item.ids.get(scheme, "")
        if value:
            return ("id", scheme, value)
    return ("name", shell_lower(item.title.strip()), item.year.strip())


def _key_order(key: str) -> tuple:
    """Rating keys sorted as the numbers they are, so the item named first
    is the same on every run however the server happened to order them."""
    return (0, int(key), "") if key.isdigit() else (1, 0, key)


def _groups(items: list) -> list[tuple]:
    """Items gathered into (primary, members) per work, members in rating
    key order and the primary the first of them."""
    gathered: dict = {}
    for item in items:
        gathered.setdefault(_work_key(item), []).append(item)
    found = []
    for members in gathered.values():
        members.sort(key=lambda item: _key_order(item.rating_key))
        found.append((members[0], members))
    return found


def _union(members, attribute: str) -> tuple:
    """Every value of one facet across a work's items, in the order first
    seen: a duplicate copy adds nothing its siblings did not already say,
    and a differently-matched one adds what it has that they lack."""
    seen: list = []
    for item in members:
        for value in getattr(item, attribute):
            if value and value not in seen:
                seen.append(value)
    return tuple(seen)


def _first(members, attribute: str) -> str:
    for item in members:
        value = getattr(item, attribute)
        if value and value.strip():
            return value
    return ""


def _ids_of(members) -> dict:
    """The catalogue ids of a work, the primary's preferred and the others'
    filling whatever schemes it carries none of."""
    merged = dict(members[0].ids)
    for item in members[1:]:
        for scheme, value in item.ids.items():
            merged.setdefault(scheme, value)
    return merged


def _copies(members) -> tuple[int, int, int]:
    """(editions, duplicates, split items) of a group of items holding one
    work. An item naming an edition IS an edition; distinct edition titles
    are counted once however many copies of each there are; what is left
    over - a plain copy beyond the first, a second copy of a stated edition
    - is a duplicate. An item held in more than one file is split."""
    editions = len({shell_lower(item.edition.strip())
                    for item in members if item.edition.strip()})
    plain = sum(1 for item in members if not item.edition.strip())
    duplicates = max(0, len(members) - editions - (1 if plain else 0))
    split = sum(1 for item in members if _file_count_of(item) > 1)
    return editions, duplicates, split


def _media_files(item):
    """The files of an item's every media, each as (part, media). A part
    with no file of its own - a server listing something it cannot name a
    path for - is no file, and is counted as none."""
    for media in item.media:
        for part in media.parts:
            if part.file:
                yield part, media


def _file_count_of(item) -> int:
    return sum(1 for _part, _media in _media_files(item))


def _holdings(members) -> tuple[int, int, int]:
    """(files, bytes, milliseconds) a work's items are held in, summing
    what the files state and nothing else."""
    files = size = duration = 0
    for item in members:
        for part, _media in _media_files(item):
            files += 1
            size += part.size
            duration += part.duration
    return files, size, duration


def _held_extras(keys, extras_by_parent: dict) -> tuple:
    found = []
    seen = set()
    for key in keys:
        for extra in extras_by_parent.get(key, ()):
            if extra.rating_key not in seen:
                seen.add(extra.rating_key)
                found.append(extra)
    return tuple(found)


def group_films(items: list, extras_by_parent: dict | None = None) -> list[FilmTally]:
    """Every unique film of a movie library, sorted as a report lists them.
    ``extras_by_parent`` maps an item's rating key to the extras read for
    it - already through :func:`dedupe_extras` - and is counted under the
    work each extra hangs off."""
    extras_by_parent = extras_by_parent or {}
    found = []
    for primary, members in _groups(items):
        ids = _ids_of(members)
        editions, duplicates, split = _copies(members)
        files, size, duration = _holdings(members)
        title = _first(members, "title")
        year = _first(members, "year")
        found.append(FilmTally(
            primary.rating_key, title,
            primary.original_title or _first(members, "original_title"),
            year, decade_of(year),
            ids.get("tmdb", ""), ids.get("imdb", ""), ids.get("tvdb", ""),
            _union(members, "genres"), _union(members, "countries"),
            _first(members, "content_rating"),
            _union(members, "collections"), _union(members, "studios"),
            len(members), editions, duplicates, split, files, size, duration,
            _held_extras([item.rating_key for item in members],
                         extras_by_parent)))
    return sorted(found, key=_film_order)


def _film_order(tally: FilmTally) -> tuple:
    return (shell_lower(tally.title), tally.year or "9999",
            _key_order(tally.rating_key))


def group_shows(items: list, extras_by_parent: dict | None = None) -> list[ShowTally]:
    """Every unique show of a show library, its episodes counted per slot:
    the season and number an episode is filed under is one episode however
    many items hold it. An extra attached to an episode is counted under
    its show. Shows with no episodes are listed with none; episodes whose
    show directory the server did not list form a show of their own under
    the title it filed them under."""
    extras_by_parent = extras_by_parent or {}
    shows = [item for item in items if item.kind == "show"]
    episodes = [item for item in items if item.kind == "episode"]

    work_of_directory: dict = {}
    directed: dict = {}
    for primary, members in _groups(shows):
        key = _work_key(primary)
        for member in members:
            work_of_directory[member.rating_key] = key
        directed[key] = (primary, members)

    # An episode hangs off the directory that names its show; one whose
    # directory the server never listed - a listing that disagrees with
    # itself - forms a show of its own under the title the episode carries.
    loose: dict = {}
    for episode in episodes:
        if work_of_directory.get(episode.parent) is None:
            key = ("loose", episode.parent,
                   shell_lower(episode.parent_title.strip()))
            loose.setdefault(key, []).append(episode)

    found = []
    for key, (primary, members) in directed.items():
        eps = [episode for episode in episodes
               if work_of_directory.get(episode.parent) == key]
        found.append(_show_tally(primary, members, eps, extras_by_parent))
    for head_eps in loose.values():
        head = head_eps[0]
        duplicates, split, seasons = _slot_counts(head_eps)
        files, size, duration = _holdings(head_eps)
        found.append(ShowTally(
            head.parent, head.parent_title, "", "", "", "", "", (), (), "",
            (), (), len(head_eps), seasons, duplicates, split, files, size,
            duration,
            _held_extras([episode.rating_key for episode in head_eps],
                         extras_by_parent)))
    return sorted(found, key=_show_order)


def _slot_of(episode) -> tuple:
    """The episode slot an item is filed under: one season-and-number-range
    slot per episode, so a file covering two episodes never passes for a
    copy of one of them, and an unnumbered episode a slot of its own -
    nothing can be a copy of what has no number to be repeated under."""
    if episode.season.strip() or episode.episode.strip():
        return ("slot", episode.season.strip(), episode.episode.strip(),
                episode.episode_end.strip())
    return ("own", episode.rating_key)


def _slot_counts(episodes: list) -> tuple[int, int, int]:
    """(duplicates, split items, seasons) over a show's episodes: the same
    edition-and-copy arithmetic a film's items go through, applied per
    episode slot, and the distinct season markers - specials and their 0
    among them, as Plex states them."""
    slots: dict = {}
    for episode in episodes:
        slots.setdefault(_slot_of(episode), []).append(episode)
    duplicates = split = 0
    for members in slots.values():
        _editions, dupes, _split = _copies(members)
        duplicates += dupes
        split += sum(1 for item in members if _file_count_of(item) > 1)
    seasons = len({episode.season.strip() for episode in episodes
                   if episode.season.strip()})
    return duplicates, split, seasons


def _show_tally(directory, members: list, episodes: list,
                extras_by_parent: dict) -> ShowTally:
    """One show as a tally: its directory's facets - merged over however
    many times the server listed it - and its episodes' holdings."""
    ids = _ids_of(members)
    duplicates, split, seasons = _slot_counts(episodes)
    files, size, duration = _holdings(episodes)
    title = _first(members, "title")
    year = _first(members, "year")
    keys = [item.rating_key for item in members]
    keys += [episode.rating_key for episode in episodes]
    return ShowTally(
        directory.rating_key, title, year, decade_of(year),
        ids.get("tmdb", ""), ids.get("imdb", ""), ids.get("tvdb", ""),
        _union(members, "genres"), _union(members, "countries"),
        _first(members, "content_rating"),
        _union(members, "collections"), _union(members, "studios"),
        len(episodes), seasons, duplicates, split, files, size, duration,
        _held_extras(keys, extras_by_parent))


def _show_order(tally: ShowTally) -> tuple:
    return (shell_lower(tally.title), tally.year or "9999",
            _key_order(tally.rating_key))


def dedupe_extras(extras_by_parent: dict, listed_keys) -> dict:
    """An extra counted once, whatever a server offers it under. Dropped
    here are the extras the section lists as items of its own - however
    some servers offer a locally-matched extra both ways, and one counted
    twice under two reports would be a film that is also a bonus feature -
    and the ones offered under more than one parent, kept under the first
    parent that offered them in the order read."""
    listed = set(listed_keys)
    seen: set = set()
    kept: dict = {}
    for parent, extras in extras_by_parent.items():
        fresh = []
        for extra in extras:
            if not extra.rating_key or extra.rating_key in listed:
                continue
            if extra.rating_key in seen:
                continue
            seen.add(extra.rating_key)
            fresh.append(extra)
        if fresh:
            kept[parent] = fresh
    return kept


# --- the rows of the three reports ------------------------------------------------

def _join_fields(content: str, fields: dict, separator: str) -> census.Joined:
    return census.join([fields[name] for name in census.COLUMNS[content]],
                       separator)


def _tags_field(tags) -> str:
    """A facet holding several values as one cell: joined the way Plex
    itself lists them. A cube buckets the combination as written - the
    raw column is there for anyone who needs each value apart."""
    return ", ".join(tags)


def film_row(tally: FilmTally, separator: str) -> census.Joined:
    """One unique film as a row of the movies report."""
    return _join_fields("movies", {
        "ratingKey": tally.rating_key,
        "title": tally.title,
        "originalTitle": tally.original_title,
        "year": tally.year,
        "decade": tally.decade,
        "tmdb": tally.tmdb,
        "imdb": tally.imdb,
        "tvdb": tally.tvdb,
        "genres": _tags_field(tally.genres),
        "countries": _tags_field(tally.countries),
        "contentRating": tally.content_rating,
        "collections": _tags_field(tally.collections),
        "studios": _tags_field(tally.studios),
        "items": str(tally.items),
        "editions": str(tally.editions),
        "duplicates": str(tally.duplicates),
        "splitItems": str(tally.split_items),
        "fileCount": str(tally.file_count),
        "sizeBytes": str(tally.size_bytes) if tally.size_bytes else "",
        "durationSeconds": ms_to_seconds(tally.duration_ms),
        "extras": str(len(tally.extras)),
    }, separator)


def show_row(tally: ShowTally, separator: str) -> census.Joined:
    """One unique show as a row of the shows report."""
    return _join_fields("shows", {
        "ratingKey": tally.rating_key,
        "title": tally.title,
        "year": tally.year,
        "decade": tally.decade,
        "tmdb": tally.tmdb,
        "imdb": tally.imdb,
        "tvdb": tally.tvdb,
        "genres": _tags_field(tally.genres),
        "countries": _tags_field(tally.countries),
        "contentRating": tally.content_rating,
        "collections": _tags_field(tally.collections),
        "studios": _tags_field(tally.studios),
        "episodes": str(tally.episodes),
        "seasons": str(tally.seasons),
        "duplicates": str(tally.duplicates),
        "splitItems": str(tally.split_items),
        "fileCount": str(tally.file_count),
        "sizeBytes": str(tally.size_bytes) if tally.size_bytes else "",
        "durationSeconds": ms_to_seconds(tally.duration_ms),
        "extras": str(len(tally.extras)),
    }, separator)


def extra_rows(pairs: list, separator: str) -> list[census.Joined]:
    """Every extra of a library as a row of the extras report, ordered by
    the work it is attached to and then by its own name: a report diffs
    against the last one only if it comes out in the same order every run,
    however the server offered the extras."""
    def order(pair):
        parent, extra = pair
        return (shell_lower(parent.title), shell_lower(extra.extra_type),
                shell_lower(extra.title), _key_order(extra.rating_key))
    return [extra_row(extra, parent, separator)
            for parent, extra in sorted(pairs, key=order)]


def extra_row(extra, parent: ExtraParent, separator: str) -> census.Joined:
    """One extra as a row of the extras report, named after the work it is
    attached to. An extra streamed from Plex's own catalogue has no file
    and no size; what it does have - its type, its length, its codec - is
    reported as the server states it."""
    return _join_fields("extras", {
        "ratingKey": extra.rating_key,
        "title": extra.title,
        "extraType": extra.extra_type,
        "parentKind": parent.kind,
        "parentRatingKey": parent.rating_key,
        "parentTitle": parent.title,
        "parentYear": parent.year,
        "parentDecade": decade_of(parent.year),
        "file": extra.file,
        "sizeBytes": str(extra.size) if extra.size > 0 else "",
        "durationSeconds": ms_to_seconds(extra.duration),
        "videoCodec": extra.video_codec,
        "container": extra.container,
        "resolution": ("%sx%s" % (extra.width, extra.height)
                       if extra.width and extra.height else ""),
    }, separator)