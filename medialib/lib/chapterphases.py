"""-O add-chapters and -O improve-chapters: the chapter work of a command on its
own, under the same two words wherever it is offered.

- ``add-chapters`` gives chapters to what has none, and leaves the rest;
- ``improve-chapters`` makes the titles of what has some better
  (:mod:`medialib.lib.chapterimprove`), and leaves what has none.

Together they do both. Each asks a language model, so neither runs without -A -
but for the names of chapters that need none (:mod:`medialib.lib.audiblechapters`),
which a command that looks for them has ``alone`` as well.
What decides is what the work itself holds: one chapter for the whole of it is
none (:func:`has_chapters`).
"""

from __future__ import annotations

from medialib.lib import chapters, clioptions, keepparts, runcontext

__all__ = ["ADD", "IMPROVE", "PHASES", "has_chapters", "typed"]

ADD = "add-chapters"
IMPROVE = "improve-chapters"
PHASES = (ADD, IMPROVE)


def has_chapters(path: str) -> bool:
    """Whether a recording holds a chapter list."""
    return chapters.chapter_count(path) > 1


def typed(spec: clioptions.Spec, result: clioptions.Result,
          value: str, alone: bool = False) -> frozenset[str] | None:
    """The phases of a command line's -O, whose ``value`` it is; empty without
    one, and None for one that was refused, which has been said. With ``alone``,
    improve-chapters on its own needs no -A."""
    if "O" not in result.given:
        return frozenset()
    try:
        if not value:
            raise clioptions.UsageError(
                "Option -O needs the phases to run: " + ", ".join(PHASES))
        phases = keepparts.parse(value, PHASES, flag="-O", word="phase")
    except clioptions.UsageError as error:
        clioptions.refuse_usage(spec, error.message)
        return None
    if not runcontext.get(runcontext.AI_VARIABLE) \
            and not (alone and phases == {IMPROVE}):
        clioptions.refuse_usage(
            spec, "-O %s asks a language model, and one is asked only under -A."
            % value)
        return None
    return phases
