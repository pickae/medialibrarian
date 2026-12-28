"""What one provider of a watch history lacks of another: which films were
watched, on which days, how they were rated and which are still wanted.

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

Which film is which is :mod:`medialib.lib.filmmatch`. A film the target might
hold as either of two is returned as ambiguous and never written.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import NamedTuple

from medialib.lib import titlematch
from medialib.lib.filmmatch import Film, FilmIndex, different_ids

__all__ = ["Can", "State", "Change", "Difference", "Group", "diff", "groups",
           "merged", "pairs", "plain", "wishes"]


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
    # What its watchlist takes: "none", "films" or "all".
    watchlist: str = "none"
    # It may list one film several times, once for each copy: two alike are one
    # film there, and two films where it does not.
    copies: bool = False


class State(NamedTuple):
    """One film or episode as one side has it."""

    item: object                # the provider's own handle
    film: Film                  # an episode's is its show's title, year and ids
    watched: bool = False
    dates: tuple = ()           # the days it was really watched, YYYY-MM-DD
    rating: int = 0             # out of 10
    kind: str = "movie"
    at: tuple = ()              # season, first episode, last episode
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


# --- matching ---------------------------------------------------------------

def groups(source: Sequence[State], target: Sequence[State],
           source_copies: bool, target_copies: bool,
           sent: Sequence[State] = ()) -> list[Group]:
    """The films of both sides, each with its copies, and with what of ``sent``
    is about it.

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
    result += [Group(copies, ()) if flip else Group((), copies)
               for copies in left]
    return _with_sent(result, source, sent) if sent else result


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
            times=source.times
            if can.counts and source.times > have.times else 0,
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
    return state.last if state.last[:10] >= day else day


def _later(source: State, have: State) -> str:
    """The source's latest play where the target knows of none that late. By
    the day: one play may be known to one side by the day alone."""
    latest = _latest(source)
    days = [_latest(have)[:10], max(have.dates, default="")]
    return latest if latest[:10] > max(days) else ""


def wishes(source: Sequence[State], target: Sequence[State],
           watched: Iterable[Film], can: Can,
           sent: Sequence[State] = ()) -> list[State]:
    """The items on the source's watchlist to put on the target's: not on it
    already - or perhaps there, as one of two - nor ``sent`` to it, and not
    ``watched``, by either side."""
    if can.watchlist == "none":
        return []
    origin = FilmIndex(state.film for state in source)
    known = [FilmIndex(films) for films in (
        [state.film for state in target], [state.film for state in sent], watched)]
    result: list[State] = []
    taken: set = set()
    for state in source:
        if can.watchlist == "films" and state.kind != "movie":
            continue
        key = state.kind, plain(state.film)
        if key in taken or any(_known(index, state.film, origin)
                               for index in known):
            continue
        taken.add(key)
        result.append(state)
    return result


def _known(index: FilmIndex, film: Film, origin: FilmIndex) -> bool:
    found = index.find_from(film, origin)
    return found.matched or bool(found.ambiguous)
