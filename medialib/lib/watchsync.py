"""What one provider of a watch history lacks of another: which films and
episodes were watched, on which days, how often and how far, how they were rated
and which are still wanted.

Pure: two sides as they were read go in, and what the target is to be told
comes out. Nothing here knows which provider a side is from - only what the
target takes, which it says in a :class:`Can`.

Only gains are planned. Nothing is marked unwatched, no rating is changed and
nothing is taken off a watchlist; two ratings that disagree are returned to be
said.

A day counts as watched only where a play or a diary says so. A provider that
was TOLD of a film may date it to that moment, and keeps such a day out of
:attr:`State.dates` and :attr:`State.last`: passed on, it would be a false date
on every other provider.

Two sides that keep files are matched by them first: the same file is the same
film whatever either side takes it for, and two servers may number the episodes
of a show in different orders. Otherwise which film is which is
:mod:`medialib.lib.filmmatch`, and an episode is found by an id of its show with
its season and number. A film the target might hold as either of two is returned
as ambiguous and never written.
"""

from __future__ import annotations

import datetime
import re
from collections.abc import Iterable, Sequence
from typing import NamedTuple

from medialib.lib import titlematch
from medialib.lib.filmmatch import Film, FilmIndex, different_ids

__all__ = ["Can", "State", "Change", "Difference", "Group", "diff", "episodes",
           "file_names", "groups", "is_one_of", "listed", "local_day", "merged",
           "pairs", "plain", "seen", "wishes"]


# A show on a watchlist, as :attr:`State.kind` says it.
_SHOW = "show"


class Can(NamedTuple):
    """What a provider takes when it is the target, and how it holds a film."""

    kinds: frozenset = frozenset({"movie"})
    # An item can be marked watched on its own, without a play.
    marks: bool = True
    # The play dates it stores: "none", "last" or "all".
    plays: str = "none"
    # It takes items it does not list yet.
    creates: bool = False
    ratings: bool = True
    counts: bool = False
    progress: bool = False
    # What its watchlist takes: "none", "films" or "all", which is shows too.
    watchlist: str = "none"
    # Its watchlist takes only what it lists.
    listed_only: bool = False
    # It may list one film several times, once for each copy: two alike are one
    # film there, and two films where it does not.
    copies: bool = False


class State(NamedTuple):
    """One film or episode as one side has it - or, on a watchlist, one show."""

    item: object                # the provider's own handle
    film: Film                  # an episode's is its show's title, year and ids
    watched: bool = False
    dates: tuple = ()           # the days it was really watched, YYYY-MM-DD
    rating: int = 0             # out of 10
    kind: str = "movie"         # "movie", "episode" or "show"
    at: tuple = ()              # season, first episode, last episode
    show: str = ""              # the provider's own key for an episode's show
    show_ids: tuple = ()        # (scheme, id) pairs
    edition: str = ""
    library: str = ""           # the title of the library that holds it
    files: tuple = ()
    last: str = ""              # the latest real play, ISO time in UTC
    times: int = 0              # how often it was played
    position: int = 0           # milliseconds


class Change(NamedTuple):
    """What the target is to be told of one item: ``target`` is its own, None
    where it lists none and is to take a new one."""

    source: State
    target: State | None
    watched: bool = False       # mark it, whatever day it was
    dates: tuple = ()           # plays to add
    last: str = ""              # the latest play, a day or an ISO time
    rating: int = 0
    times: int = 0
    position: int = 0


class Difference(NamedTuple):
    changes: list
    disagree: list              # (source, target) rated differently
    refused: list               # sources of a kind the target does not take
    absent: list                # sources the target does not list or take


class Group(NamedTuple):
    """One film, with every copy of it either side lists, and what the target
    was sent of it and does not show yet. Where ``ambiguous`` holds films, the
    film is one of those and nobody knows which."""

    source: tuple
    target: tuple
    sent: tuple = ()
    ambiguous: tuple = ()
    how: str = ""


def plain(film: Film) -> Film:
    """A film as it is named to another provider: title, year and ids."""
    return Film(film.title, film.year, film.tmdb, film.imdb)


def local_day(moment: str) -> str:
    """The day a play was on here, of a day or an ISO time. Two sides may know
    one play by its time and by its day: by the day of a time in UTC, an
    evening's play could be two."""
    if "T" not in moment:
        return moment
    return datetime.datetime.fromisoformat(moment).astimezone().date().isoformat()


# --- files ------------------------------------------------------------------

def _names(state: State) -> list[tuple]:
    """The names a state's files are known by on another server, which may have
    them under another path: the file's own and its folder's, and for an
    episode its show's too. One with fewer folders says too little."""
    return [name for path in state.files
            if (name := _named(path, 3 if state.kind == "episode" else 2))]


def _named(path: str, depth: int) -> tuple:
    parts = tuple(re.split(r"[\\/]", path)[-depth:])
    return parts if len(parts) == depth and all(parts) else ()


def file_names(paths: Iterable[str]) -> set[tuple]:
    """Files as :func:`is_one_of` is to know them, wherever a server has them."""
    return {name for path in paths for depth in (2, 3)
            if (name := _named(path, depth))}


def is_one_of(state: State, names: set[tuple]) -> bool:
    return any(name in names for name in _names(state))


def renamed(state: State, names: dict[tuple, tuple]) -> State:
    """``state`` with its files where they are now, by ``names``: the names
    files had (:func:`file_names`) and the ones they have. A server's own path
    is kept as far as it goes beyond them."""
    return state._replace(files=tuple(_renamed(path, names) for path in state.files))


def _renamed(path: str, names: dict[tuple, tuple]) -> str:
    for depth in (3, 2):
        now = names.get(_named(path, depth))
        if now:
            mark = "\\" if "\\" in path and "/" not in path else "/"
            return mark.join([*re.split(r"[\\/]", path)[:-depth], *now])
    return path


def new_names(renames: Iterable[tuple[str, str]]) -> dict[tuple, tuple]:
    """Files that were renamed, given as (from, to), for :func:`renamed`."""
    return {_named(old, depth): _named(new, depth) for old, new in renames
            for depth in (2, 3) if _named(old, depth) and _named(new, depth)}


def standing_in(items: Sequence[State], moved: Sequence[State]) -> list[State]:
    """``items`` with what was known of the ones in ``moved`` before their files
    were renamed. A server may take a renamed file for a new item, which nobody
    has watched: then what it says of it is not so, and what it said before is.
    One it does not list under its new name yet is added."""
    found = list(items)
    for state in moved:
        names = set(_names(state))
        place = next((place for place, item in enumerate(found)
                      if item.kind == state.kind and is_one_of(item, names)
                      and (not state.at or item.at == state.at)), None)
        if place is None and state.kind == "episode":
            place = next((place for place, item in enumerate(found)
                          if item.kind == "episode" and item.at == state.at
                          and item.library == state.library
                          and item.film.title == state.film.title), None)
        if place is None:
            found.append(state)
            continue
        item = found[place]
        both = merged([item, state])
        found[place] = both._replace(
            item=item.item, film=item.film, files=item.files, show=item.show,
            show_ids=item.show_ids, edition=item.edition, library=item.library,
            rating=item.rating or state.rating,
            position=0 if both.watched else item.position or state.position)
    return found


def _by_name(states: Sequence[State]) -> dict[tuple, list[int]]:
    """Which states have each file, by its names: one, or the episodes that
    share it. A name several others have says nothing of which is meant."""
    found: dict[tuple, list[int]] = {}
    for place, state in enumerate(states):
        for name in set(_names(state)):
            found.setdefault(name, []).append(place)
    return {name: places for name, places in found.items() if len(places) == 1
            or _parts_of_one([states[place] for place in places])}


def _parts_of_one(states: Sequence[State]) -> bool:
    return all(state.at for state in states) \
        and len({(state.show, state.library) for state in states}) == 1 \
        and len({state.at for state in states}) == len(states)


def _sharing(source: Sequence[State], target: Sequence[State]) -> list[set]:
    """The places in ``source`` of the states each of ``target`` shares a file
    with."""
    held = _by_name(source)
    found: list[set] = [set() for _state in target]
    for name, places in _by_name(target).items():
        for place in places:
            found[place].update(held.get(name, ()))
    return found


# --- matching ---------------------------------------------------------------

def groups(source: Sequence[State], target: Sequence[State],
           source_copies: bool, target_copies: bool,
           sent: Sequence[State] = ()) -> list[Group]:
    """The films of both sides, each with its copies, and with what of ``sent``
    is about it.

    The ones that share a file are one film. A copy the source has beside such a
    one belongs to it as well; one the target has does not, being a cut of its
    own that nobody is known to have watched.
    """
    sharing = _sharing(source, target)
    found: list[Group] = []
    left_source, left_target = set(range(len(source))), []
    # What a film of the target shares files with, and what shares any of them.
    for place, shared in enumerate(sharing):
        if not shared:
            left_target.append(target[place])
            continue
        left_source -= shared
        found.append(Group(tuple(source[at] for at in sorted(shared)),
                           (target[place],), how="file"))
    rest = _by_film([source[at] for at in sorted(left_source)], left_target,
                    source_copies, target_copies)
    if found and source_copies:
        rest = _joined(found, rest)
    found += [_undecided(group) for group in rest]
    return _with_sent(found, source, sent) if sent else found


def _joined(found: list[Group], rest: list[Group]) -> list[Group]:
    """The source's copies in ``rest`` that the target does not list added to the
    films in ``found`` they are of, and what is left of ``rest``."""
    loose = [group for group in rest if group.source and not group.target
             and not group.ambiguous]
    films = [merged(group.source).film for group in found]
    index = FilmIndex(films)
    origin = FilmIndex(merged(group.source).film for group in loose)
    taken = set()
    for number, group in enumerate(loose):
        match = index.find_from(merged(group.source).film, origin).film
        if match is None:
            continue
        taken.add(id(group))
        for place, film in enumerate(films):
            if film is match:
                found[place] = found[place]._replace(
                    source=(*found[place].source, *loose[number].source))
    return [group for group in rest if id(group) not in taken]


def _undecided(group: Group) -> Group:
    """``group`` as ambiguous where the target lists several cuts of the film,
    and the source, which keeps files too, has none of theirs: which cut was
    watched is not known."""
    cuts = {state.edition for state in group.target}
    if len(cuts) < 2 or not group.source \
            or not all(state.files for state in group.source):
        return group
    return group._replace(target=(), how="edition", ambiguous=tuple(
        state.film._replace(title="%s {%s}" % (state.film.title, state.edition))
        if state.edition else state.film for state in group.target))


def _by_film(source: Sequence[State], target: Sequence[State],
             source_copies: bool, target_copies: bool) -> list[Group]:
    """The films of both sides by their ids and titles.

    The side that lists copies is the one whose films are looked up, one by one:
    two of them finding one film are its copies. Where both do, the copies on the
    other side are put together first, or every film held twice would be
    ambiguous.
    """
    flip = target_copies and not source_copies
    many, few = (target, source) if flip else (source, target)
    held = _copies(few) if source_copies and target_copies \
        else [(state,) for state in few]
    films = [merged(copies).film for copies in held]
    index, origin = FilmIndex(films), FilmIndex(state.film for state in many)
    at = {id(film): place for place, film in enumerate(films)}
    found: dict = {}
    for state in many:
        match = index.find_from(state.film, origin)
        if match.film is not None:
            place = at[id(match.film)]
            entry = found.setdefault(place, ([], held[place], (), match.how))
        else:
            entry = found.setdefault(
                (titlematch.normalize_title(state.film.title), state.film.year),
                ([], (), match.ambiguous, match.how))
        entry[0].append(state)
    result = [Group(few_, tuple(many_), (), ambiguous, how) if flip
              else Group(tuple(many_), few_, (), ambiguous, how)
              for many_, few_, ambiguous, how in found.values()]
    left = [copies for place, copies in enumerate(held) if place not in found]
    return result + [Group(copies, ()) if flip else Group((), copies)
                     for copies in left]


def _with_sent(found: list[Group], source: Sequence[State],
               sent: Sequence[State]) -> list[Group]:
    """Looked up apart from what the target lists: a film sent may be listed
    under another title by now, and it is the source's title it was sent by."""
    index = FilmIndex(state.film for state in sent)
    origin = FilmIndex(state.film for state in source)
    at = {id(film): state for film, state in zip(index.films, sent, strict=True)}
    result = []
    for group in found:
        matches = [index.find_from(state.film, origin).film
                   for state in group.source]
        waiting = {id(film): at[id(film)] for film in matches if film is not None}
        result.append(group._replace(sent=tuple(waiting.values())))
    return result


def _copies(states: Sequence[State]) -> list[tuple]:
    """The states of one side, the copies of one film together: the ones that
    share an id, or a title and a year and no id that differs."""
    found: list[list] = []
    by_key: dict = {}
    for state in states:
        film = state.film
        keys = [("tmdb", film.tmdb)] * bool(film.tmdb) \
            + [("imdb", film.imdb)] * bool(film.imdb) \
            + [(titlematch.normalize_title(film.title), film.year)]
        place = next((by_key[key] for key in keys if key in by_key and not any(
            different_ids(film, other.film) for other in found[by_key[key]])),
            None)
        if place is None:
            place = len(found)
            found.append([])
        found[place].append(state)
        for key in keys:
            by_key.setdefault(key, place)
    return [tuple(copies) for copies in found]


def merged(copies: Sequence[State]) -> State:
    """Every copy of one film as one: watched if any was, on every day any was,
    with the highest rating and number of plays; at a position only if they agree on it."""
    if len(copies) == 1:
        return copies[0]
    best = max(copies, key=lambda state: (bool(state.film.tmdb),
                                          bool(state.film.imdb)))
    positions = {state.position for state in copies}
    return best._replace(
        watched=any(state.watched for state in copies),
        dates=tuple(sorted({day for state in copies for day in state.dates})),
        rating=max(state.rating for state in copies),
        files=tuple(name for state in copies for name in state.files),
        last=max(state.last for state in copies),
        times=max(state.times for state in copies),
        position=positions.pop() if len(positions) == 1 else 0)


def episodes(source: Sequence[State], target: Sequence[State]) -> list[tuple]:
    """``(source, target)`` for :func:`diff`: one for every episode the target
    lists that the source has, and one with None for each of the source's the
    target does not list.

    An episode is the same file, or the same number of the same show. The number
    says nothing in a show that has one file under two numbers: the sides count
    its episodes in different orders.
    """
    sharing = _sharing(source, target)
    odd_source, odd_target = set(), set()
    for have, shared in zip(target, sharing, strict=True):
        for state in (source[at] for at in shared):
            if have.at and state.at and not _numbers(have) & _numbers(state):
                odd_source.add(_show(state))
                odd_target.add(_show(have))
    by_number: dict[tuple, list[int]] = {}
    for place, state in enumerate(source):
        if _show(state) not in odd_source:
            for key in _keys(state):
                by_number.setdefault(key, []).append(place)
    result: list[tuple] = []
    used: set[int] = set()
    for have, shared in zip(target, sharing, strict=True):
        found = set(shared)
        if _show(have) not in odd_target:
            for key in _keys(have):
                found.update(by_number.get(key, ()))
        states = [source[at] for at in sorted(found)]
        if not states or not shared and _numbers(have) - set().union(
                *map(_numbers, states)):
            continue
        used |= found
        # Where both sides list the episodes of one file apart, each is its own.
        same = [state for state in states if _numbers(state) == _numbers(have)]
        result.append((_as_one(same or states, have), have))
    return result + [(state, None) for place, state in enumerate(source)
                     if place not in used]


def _show(state: State) -> tuple:
    return state.library, state.show or state.film.title


def _ids(state: State) -> set:
    """The ids of a show, or of an episode's: TheTVDB names shows, and no
    films."""
    return {pair for pair in (*state.show_ids, ("tmdb", state.film.tmdb),
                              ("imdb", state.film.imdb)) if pair[1]}


def _numbers(state: State) -> set:
    if not state.at:
        return set()
    season, first, last = state.at
    return {(season, number) for number in range(first, max(first, last) + 1)}


def _keys(state: State) -> list[tuple]:
    return [(*pair, *number) for pair in _ids(state) for number in _numbers(state)]


def _as_one(states: Sequence[State], have: State) -> State:
    """What the source has of the episode, or the episodes, ``have`` is: watched
    where every one of them was. How far one of several was played is no place
    in the whole."""
    by_at: dict[tuple, list] = {}
    for state in states:
        by_at.setdefault(state.at, []).append(state)
    each = [merged(copies) for copies in by_at.values()]
    if len(each) == 1:
        return each[0] if len(_numbers(each[0])) == len(_numbers(have)) \
            else each[0]._replace(position=0)
    watched = all(state.watched for state in each)
    ratings = {state.rating for state in each}
    return each[0]._replace(
        watched=watched, at=have.at, position=0,
        dates=tuple(sorted({day for state in each for day in state.dates}))
        if watched else (),
        last=max(state.last for state in each) if watched else "",
        times=min(state.times for state in each),
        rating=ratings.pop() if len(ratings) == 1 else 0)


def pairs(found: Iterable[Group]) -> list[tuple]:
    """``(source, target)`` for :func:`diff`, one for every copy the target
    lists and one with None where it lists none. A rating any copy has is the
    film's, and what was sent counts as had."""
    result: list[tuple] = []
    for group in found:
        if group.ambiguous or not group.source:
            continue
        source = merged(group.source)
        rating = max((state.rating for state in group.target), default=0) \
            or max((state.rating for state in group.sent), default=0)
        days = {day for state in group.sent for day in state.dates}
        result.extend((source, state._replace(
            rating=rating, dates=tuple(sorted({*state.dates, *days}))))
            for state in group.target)
        if not group.target:
            result.append((source, merged(group.sent) if group.sent else None))
    return result


# --- what the target lacks ----------------------------------------------------

def diff(found: Iterable[tuple], can: Can) -> Difference:
    """What the target lacks of the source. ``found`` is ``(source, target or
    None)`` for each item, as :func:`pairs` gives them."""
    result = Difference([], [], [], [])
    said = set()
    for source, target in found:
        if source.kind not in can.kinds:
            if source.watched or source.rating or source.position:
                result.refused.append(source)
            continue
        # One that is only rated or begun is not new to the target: listing it
        # there would say that it was watched.
        if target is None and not (can.creates and source.watched):
            if source.watched:
                result.absent.append(source)
            continue
        have = target or State(None, source.film)
        change = Change(
            source, target,
            watched=can.marks and source.watched and not have.watched,
            dates=tuple(day for day in source.dates if day not in have.dates)
            if can.plays == "all" else (),
            last=_later(source, have)
            if can.plays == "last" and source.watched else "",
            rating=source.rating if can.ratings and not have.rating else 0,
            times=source.times if can.counts and source.watched
            and source.times > have.times else 0,
            position=source.position if can.progress and not (
                source.watched or have.watched or have.position) else 0)
        if can.ratings and source.rating and have.rating \
                and source.rating != have.rating and id(source) not in said:
            said.add(id(source))
            result.disagree.append((source, target))
        if any(change[2:]):
            result.changes.append(change)
    return result


def _latest(state: State) -> str:
    """The latest real play, as exactly as it is known."""
    day = max(state.dates, default="")
    return state.last if local_day(state.last) >= day else day


def _later(source: State, have: State) -> str:
    """The source's latest play where the target knows of none that late. By
    the day: one play may be known to one side by the day alone."""
    latest = _latest(source)
    return latest if local_day(latest) > local_day(_latest(have)) else ""


def seen(states: Sequence[State]) -> list[State]:
    """What one side has watched of the things a watchlist holds: its films, and
    the shows of which it lists no episode that was not."""
    shows: dict[tuple, State] = {}
    begun = set()
    for state in states:
        if state.kind == "episode":
            shows.setdefault(_show(state), state)
            if not state.watched:
                begun.add(_show(state))
    return [state for state in states if state.kind == "movie" and state.watched] \
        + [state._replace(kind=_SHOW, at=()) for key, state in shows.items()
           if key not in begun]


class _Listed:
    """The things of one kind in a list, to find another by its ids or title."""

    def __init__(self, states: Iterable[State], kind: str) -> None:
        self._states = [state for state in states if state.kind == kind]
        self._index = FilmIndex(state.film for state in self._states)
        self._ids = {pair: state for state in reversed(self._states)
                     for pair in _ids(state)} if kind == "show" else {}

    def find(self, state: State, origin: FilmIndex) -> tuple[State | None, bool]:
        """The one ``state`` is, and whether it may be there: as one of two, or
        by a likeness of titles that has two shows be one."""
        for pair in _ids(state):
            if pair in self._ids:
                return self._ids[pair], True
        found = self._index.find_from(state.film, origin)
        if found.film is None:
            return None, bool(found.ambiguous)
        if state.kind == "show":
            # Remade shows share a title, so without an id it is only perhaps.
            return None, True
        return next(one for one in self._states if one.film is found.film), True


def wishes(source: Sequence[State], target: Sequence[State],
           watched: Sequence[State], can: Can,
           sent: Sequence[State] = ()) -> list[State]:
    """The items on the source's watchlist to put on the target's: not on it
    already - or perhaps there, as one of two - nor ``sent`` to it, and not
    ``watched``, by either side."""
    result: list[State] = []
    for kind in {"none": (), "films": ("movie",)}.get(can.watchlist,
                                                      ("movie", "show")):
        asked = [state for state in source if state.kind == kind]
        origin = FilmIndex(state.film for state in asked)
        known = [_Listed(states, kind) for states in (target, sent, watched)]
        taken: set = set()
        for state in asked:
            key = plain(state.film), state.show_ids
            if key not in taken and not any(
                    held.find(state, origin)[1] for held in known):
                taken.add(key)
                result.append(state)
    return result


def listed(wanted: Sequence[State], items: Sequence[State]) \
        -> tuple[list[tuple], list[State]]:
    """``wanted`` as ``(wish, the item of a provider it is)``, and those of which
    ``items`` has none for certain."""
    shows = {_show(state): state for state in items if state.kind == "episode"}
    held = [*items, *(state._replace(kind=_SHOW) for state in shows.values())]
    found: list[tuple] = []
    missing: list[State] = []
    for kind in ("movie", "show"):
        asked = [state for state in wanted if state.kind == kind]
        origin = FilmIndex(state.film for state in asked)
        there = _Listed(held, kind)
        for state in asked:
            item = there.find(state, origin)[0]
            if item is None:
                missing.append(state)
            else:
                found.append((state, item))
    return found, missing
