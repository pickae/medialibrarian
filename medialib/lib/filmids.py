"""TMDb's ids for films listed without one, asked for only where two lists
cannot be matched by their titles.

TMDb names a film only where it is certain, so an answer is an id both lists can
be matched by. It finds a film the other list has under another title, and rules
out a likeness of titles that would have found the wrong one.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Sequence

from medialib.lib import runlog, tmdbidentify, webqueue
from medialib.lib.filmmatch import Film, FilmIndex

__all__ = ["looked_up", "with_ids"]

# What settles a film without asking: an id, or the title in the same year.
# Anything weaker is a reading of the title, and an id says whether it is right.
_SETTLED = ("id", "title")


def with_ids(film: Film, ids: dict) -> Film:
    """``film`` with the ids it has in ``ids``, where it carries none."""
    if film.tmdb or film.imdb:
        return film
    tmdb, imdb = ids.get(str(film), ("", ""))
    return film._replace(tmdb=tmdb, imdb=imdb)


def looked_up(films: Iterable[Film], others: Sequence[Film], ids: dict,
              identify: Callable = tmdbidentify.identify) -> dict:
    """``ids`` with those of every film in ``films`` that has none and that
    ``others`` holds not at all, twice, or only by a likeness of titles.

    A film TMDb cannot name is remembered with empty ids, and is not asked about
    again. One TMDb did not answer about is.
    """
    index = FilmIndex(others)
    wanted = {str(film): film for film in films
              if not (film.tmdb or film.imdb) and str(film) not in ids
              and index.find(film).how not in _SETTLED}
    if not wanted:
        return ids
    if not os.environ.get("tmdbApiKey", ""):
        runlog.detail("tmdbApiKey is not set: %d film(s) without an id are "
                      "matched by their titles alone" % len(wanted))
        return ids
    runlog.log("TMDb: looking up %d film(s) their titles do not settle"
               % len(wanted))
    found, unanswered = dict(ids), 0
    for name, film in wanted.items():
        try:
            match = identify(film.title, film.year)
        except webqueue.NoAnswer:
            unanswered += 1
            continue
        found[name] = (match.tmdb, match.imdb)
        if match.tmdb or match.imdb:
            runlog.detail("%s - TMDb names it %s" % (film, match.tag))
    if unanswered:
        runlog.warn("TMDb did not answer about %d film(s): they are matched by "
                    "their titles alone, and asked about again next time"
                    % unanswered)
    return found
