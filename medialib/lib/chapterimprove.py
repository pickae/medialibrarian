"""The one place where the chapters a work already has are made better.

Every command that writes chapters calls :func:`improved`, whatever they come
from - a cue sheet, file names, a disc, a transcript, the pages of a book - so
that what is asked of the model and what is taken from its answer is the same
for all of them. Three steps, each its own request:

1. :func:`repaired` puts right titles that differ from the rest of the list:
   misread, cut off, or in another form. The model proposes, and
   :func:`supported` takes only what the title and the list themselves bear out,
   so that nothing is made up;
2. with the user's own instructions (-P) that step may word every title anew
   instead, as they ask;
3. without them, :mod:`medialib.lib.aititles` cuts off what all titles announce.

Where a chapter starts never changes: a list of titles does not tell. Asked
under -A alone (:data:`llmroster.CHAPTER_TITLES`), and not at all when
:data:`aititles.SWITCH_VARIABLE` is off.
"""

from __future__ import annotations

import contextlib
import difflib
import re
from collections.abc import Callable, Iterator, Sequence

from medialib.lib import (
    aicontents,
    aititles,
    chapters,
    chaptertitles,
    instructions,
    llmclient,
    llmladder,
    llmroster,
    runlog,
)

__all__ = ["PURPOSE", "SYSTEM", "asking", "book_tasks", "improved", "improved_rows",
           "looked_over", "repaired", "request", "settled", "supported"]

# What the requests are counted under in modelmeter.
PURPOSE = "chapter-titles"

MAX_TITLE_CHARS = 200

SYSTEM = """You are given the numbered chapter titles of one work, in any \
language, as they were read from the work, its files or its sound. A few may \
have been read wrongly. Find those that the rest of the list shows to be wrong:

- a word is misspelt or cut off, such as "Kapitl" or "apitel" where the others \
have "Kapitel", or "Lighthou" where another title has "Lighthouse";
- the part every other title has is missing its mark or is written in another \
way, such as "Chapter 3 - The Ferry" among "Chapter 2: ..." and "Chapter 4: ...";
- a title is all in capitals, or all in small letters, where the others are not.

Give each of them as it should be, with as little changed as possible. Leave \
out every title that is right or that you are not sure of: most lists are right \
as they are. A title of another kind, such as a prologue or credits, is not \
wrong. Never translate, shorten, explain or reword a title, never add a name \
or a number that is not there, and keep names and unusual spellings.

Answer with JSON only: {"titles": [{"id": 3, "title": "<as it should be>"}, \
...]}, or {"titles": []} when nothing is wrong."""

# What takes the place of the guidance above under -P.
INSTRUCTED = """You are given the numbered chapter titles of one work, in any \
language. The user says below how they want them. Give every title that has to \
change for that, by its number, in the language it has unless they ask for \
another. You have not seen the work: use only what the titles and the user say, \
and leave out a title you could only guess.

Answer with JSON only: {"titles": [{"id": 3, "title": "<the new title>"}, \
...]}, or {"titles": []} when none has to change."""

# How much of two words is the same where one was misread, of 1.
_NEARLY = 0.7

_WORD = re.compile(r"[^\W_]+")


def _near(one: str, other: str) -> bool:
    """Whether two words can be one, misread or cut off."""
    short, long = sorted((one, other), key=len)
    return (len(short) >= 3 and (long.startswith(short) or long.endswith(short))
            or difflib.SequenceMatcher(None, one, other, False).ratio() >= _NEARLY)


def supported(titles: Sequence[str], index: int, new: str) -> bool:
    """Whether ``new`` can be what ``titles[index]`` should say: its figures are
    the same, no word is lost unless one like it takes its place, and each word
    that is new stands in another title too. A model takes names and rare words
    that are right for mistakes, so its own spelling is no evidence."""
    old_words = _WORD.findall(titles[index].casefold())
    new_words = _WORD.findall(new.casefold())
    if sorted(filter(str.isdigit, old_words)) != sorted(filter(str.isdigit, new_words)):
        return False
    elsewhere = {word for at, title in enumerate(titles) if at != index
                 for word in _WORD.findall(title.casefold())}
    return (bool(new_words)
            and all(word in new_words or any(_near(word, other) for other in new_words)
                    for word in old_words)
            and all(word in old_words or word in elsewhere for word in new_words))


def settled(titles: Sequence[str], answer: str, free: bool = False) -> list[str]:
    """``titles`` with what ``answer`` puts right: only what is
    :func:`supported`, and nothing at all where that is most of the list, which
    is no longer a few read wrongly. ``free`` is for the user's own instructions,
    which may ask for any title."""
    found = llmclient.longest_json(answer or "")
    if isinstance(found, dict):
        found = found.get("titles")
    names = list(titles)
    for entry in found if isinstance(found, list) else ():
        if not isinstance(entry, dict):
            continue
        number = re.fullmatch(r"\W*(\d+)\W*", str(entry.get("id")))
        index = int(number.group(1)) - 1 if number else -1
        new = chaptertitles.clean(entry.get("title"), MAX_TITLE_CHARS)
        if 0 <= index < len(titles) and new \
                and (free or supported(titles, index, new)):
            names[index] = new
    changed = sum(name != title for name, title in zip(names, titles, strict=True))
    return names if free or changed * 2 <= len(titles) else list(titles)


def request(titles: Sequence[str], about: str = "") -> str:
    """What the model is asked beside :data:`SYSTEM`; ``about`` names the work."""
    return ("The work: %s\n" % about if about else "") + aititles.request(titles)


def repaired(titles: Sequence[str], about: str = "", *,
             ask: Callable[[str, str], str],
             log: Callable[[str], None] = runlog.log) -> list[str]:
    """``titles`` as a model puts them right, or as the user's instructions want
    them. ``ask`` sends a system prompt and a request, and answers with "" where
    no model did."""
    free = bool(instructions.given())
    system = instructions.after(INSTRUCTED if free else SYSTEM,
                                llmroster.CHAPTER_TITLES)
    names = settled(titles, ask(system, request(titles, about)), free)
    for name, title in zip(names, titles, strict=True):
        if name != title:
            log("    Chapter title %r -> %r" % (title, name))
    return names


def looked_over(titles: Sequence[str], about: str = "", *,
                ask: Callable[[str, str], str],
                log: Callable[[str], None] = runlog.log) -> list[str]:
    """``titles`` made better as this module says, as many and in the same
    order, by whichever model ``ask`` sends to (:func:`repaired`)."""
    kept = [" ".join(title.split()) for title in titles]
    if len(kept) < (1 if instructions.given() else aititles.MIN_TITLES) \
            or not aititles.enabled():
        return list(titles)
    kept = repaired(kept, about, ask=ask, log=log)
    if not aititles.wanted(kept):
        return kept
    return aititles.applied(kept, ask(aititles.SYSTEM, aititles.request(kept)), log)


@contextlib.contextmanager
def asking(models: Sequence[llmclient.Llm] | None = None,
           meter_file: str = "") -> Iterator[Callable[[str, str], str] | None]:
    """What sends a system prompt and a request to the roster's ``models``, or those
    given, and answers "" where none did; None where there is no model. What they
    answer is counted in ``meter_file``."""
    if models is None:
        models, why = llmroster.optional(llmroster.CHAPTER_TITLES)
        if not models:
            runlog.detail("    Chapter titles not looked over: %s" % why)
            yield None
            return
    with llmladder.metered(PURPOSE, runlog.detail if meter_file else runlog.log,
                           meter_file, indent="    ") as used:
        def ask(system: str, question: str) -> str:
            return llmladder.ask(
                models, system, question, used, PURPOSE,
                lambda name, error: runlog.log(
                    "    No look over the chapter titles from %s: %s"
                    % (name, error))).text or ""
        yield ask


def improved(titles: Sequence[str], about: str = "", *,
             models: Sequence[llmclient.Llm] | None = None,
             meter_file: str = "") -> list[str]:
    """:func:`looked_over` by the roster's ``models``, or those given; as they
    were where there is none. ``about`` names the work, and what the models
    answer is counted in ``meter_file``."""
    if not titles or not aititles.enabled():
        return list(titles)
    with asking(models, meter_file) as ask:
        return list(titles) if ask is None else looked_over(titles, about, ask=ask)


def improved_rows(rows: Sequence[str], about: str = "", *,
                  models: Sequence[llmclient.Llm] | None = None,
                  meter_file: str = "") -> list[str]:
    """:func:`improved` for the rows of a chapter file."""
    titles = [title for _start, title in chapters._row_chapters(rows)]
    return aicontents.renamed(rows, improved(titles, about, models=models,
                                             meter_file=meter_file))


def book_tasks() -> list[llmroster.Task]:
    """The steps that title a joined book's chapters, as far as the settings
    leave them on."""
    return [task for task, step in ((llmroster.CONTENTS_SEARCH, aicontents),
                                    (llmroster.CHAPTER_TITLES, aititles))
            if step.enabled()]
