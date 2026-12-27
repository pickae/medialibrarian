"""Chapter titles without what they all announce.

A list whose titles each say that they are a chapter, and which one - "Chapter
Three: The Ferry", "Drittes Kapitel Die Fähre" - repeats what a player's own
list shows. Cleaning names by rule finds this only where the number is written
in figures. Here a model finds it, whatever the language.

The model only marks what each title announces and which kind of thing that
names, chapter or episode or book in whatever language. What becomes of it is
settled here (:func:`settled`):

* titles that announce more than one kind, such as series with their episodes,
  show what belongs to what, and all stay as they are. A kind only one title
  announces is no such level, and that title alone stays whole;
* of one kind, it is cut off where most of the titles say it and have a name of
  their own beside it. A title that is nothing else stays whole;
* only what stands at the front or the end of a title is cut, so none is
  reworded, translated or made up.

Asked under -A alone (:data:`llmroster.CHAPTER_TITLES`), and for the chapters of
a recording of the model that found them; :data:`SWITCH_VARIABLE`
turns it off.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence

from medialib.lib import (
    instructions,
    llmclient,
    llmladder,
    llmroster,
    runlog,
    settings,
)

__all__ = ["SWITCH_VARIABLE", "PURPOSE", "SYSTEM", "enabled", "shortened",
           "settled", "request", "wanted", "applied", "plain"]

SWITCH_VARIABLE = "chapterTitlesLlm"

# What the requests are counted under in modelmeter.
PURPOSE = "chapter-titles"

# Fewer titles than this show no pattern.
MIN_TITLES = 3

SYSTEM = """You are given the numbered chapter titles of one work, in any \
language. For each title, mark the words that only announce what the entry is \
and which one it is: the word for its kind (chapter, episode, book, part, \
series, issue, case, track, lesson, tale or any other word for a unit of a \
work) with its number, in words or in figures. The name of a series or a work \
that is repeated with a number, as in "Harbour Tales #3: The Ferry", is such an \
announcement too, name and number together.

- "announces": those words exactly as they stand in the title, the number with \
them, or "" when there are none. The name of the entry is not part of them, nor \
is an opening or closing such as a prologue or the credits, nor a year, a date \
or the name of a person.
- "kind": the word for the kind alone, as the title has it but without its \
number, in the singular and in small letters; the repeated name where it is \
that; "number" where there is only a number; "" when nothing is announced.

For example:
[3] Chapter Three: The Ferry - announces "Chapter Three", kind "chapter"
[4] Vierte Folge Die Fähre - announces "Vierte Folge", kind "folge"
[3] Harbour Tales #3: The Ferry - announces "Harbour Tales #3", kind "harbour tales"
[2] 7. The Ferry - announces "7", kind "number"
[5] Chapter Five - announces "Chapter Five", kind "chapter"
[6] Two Sisters - announces "", kind ""

Answer with JSON only, one entry for every title, in order: \
{"titles": [{"id": 1, "announces": "<words>", "kind": "<kind>"}, ...]}"""

# What a name may stand in beside its announcement.
_AROUND = ("()", '""', "“”", "„“", "«»", "»«", "「」")

# What stands between an announcement and a name.
_BETWEEN = " \t:;,.|·–—-~/"


def enabled() -> bool:
    """Whether a run asks the model at all: unless the setting says off."""
    return settings.switched_on(SWITCH_VARIABLE)


def shortened(title: str, announced: str) -> str:
    """``title`` without the ``announced`` words at its front or its end, "" when
    it is nothing else. As it is where they are not there."""
    whole, words = " ".join(title.split()), " ".join(announced.split())
    small = whole.lower()
    if not words or len(small) != len(whole):
        return title
    for front in (True, False):
        there = small.startswith(words.lower()) if front \
            else small.endswith(words.lower())
        if not there:
            continue
        rest = whole[len(words):] if front else whole[:-len(words)]
        # Not from the middle of a word.
        inner, outer = (words[-1:], rest[:1]) if front else (words[:1], rest[-1:])
        if inner.isalnum() and outer.isalnum() and outer.isascii():
            continue
        rest = rest.lstrip(_BETWEEN) if front else rest.rstrip(_BETWEEN)
        if len(rest) > 2 and rest[0] + rest[-1] in _AROUND \
                and not set(rest[1:-1]) & {rest[0], rest[-1]}:
            rest = rest[1:-1]
        return rest[:1].upper() + rest[1:]
    return title


def settled(titles: Sequence[str], answer: str) -> tuple[list[str] | None, str]:
    """``titles`` without what ``answer`` says they all announce, else None;
    and why not, "" where there is simply nothing to cut."""
    found = llmclient.longest_json(answer or "")
    if isinstance(found, dict):
        found = found.get("titles")
    if not isinstance(found, list) or len(found) != len(titles) \
            or not all(isinstance(entry, dict) for entry in found):
        return None, "the answer does not have an entry for each"
    marks = [(" ".join(str(entry.get("announces") or "").split()),
              str(entry.get("kind") or "number").strip().casefold())
             for entry in found]
    kinds = [kind for kind, times in
             Counter(kind for words, kind in marks if words).items() if times > 1]
    if len(kinds) > 1:
        return None, "they show what belongs to what (%s)" % ", ".join(sorted(kinds))
    names = [(shortened(title, words) if kind in kinds else title) or title
             for title, (words, kind) in zip(titles, marks, strict=True)]
    cut = sum(name != title for name, title in zip(names, titles, strict=True))
    if cut * 2 <= len(titles):
        return None, ""
    if len(set(names)) < len(set(titles)):
        return None, "two of them would be the same"
    return names, ""


def request(titles: Sequence[str]) -> str:
    """What the model is asked beside :data:`SYSTEM`."""
    return "The %d titles:\n%s\n" % (len(titles), "\n".join(
        "[%d] %s" % (number, " ".join(title.split()))
        for number, title in enumerate(titles, 1)))


def wanted(titles: Sequence[str]) -> bool:
    """Whether a model is to look at ``titles`` at all. The user's own words
    say how the chapters are titled, where they gave any."""
    return len(titles) >= MIN_TITLES and enabled() and not instructions.given()


def applied(titles: Sequence[str], answer: str,
            log: Callable[[str], None]) -> list[str]:
    """``titles`` as ``answer`` leaves them (:func:`settled`), and what became
    of them said to ``log``."""
    names, why = settled(titles, answer)
    if names is None:
        if why:
            log("    Chapter titles stay as they are: %s" % why)
        return list(titles)
    log("    Chapter titles without what they all announce, such as "
        '"%s"' % next(name for name, title in zip(names, titles, strict=True)
                      if name != title))
    return names


def plain(titles: Sequence[str], *,
          models: Sequence[llmclient.Llm] | None = None,
          meter_file: str = "") -> list[str]:
    """``titles`` without the announcement they share, as a model marked it; as
    they were where there is none, or no usable answer. ``models`` are the
    roster's unless given. The answer is counted in ``meter_file``."""
    kept = list(titles)
    if not wanted(kept):
        return kept
    if models is None:
        models, why = llmroster.optional(llmroster.CHAPTER_TITLES)
        if not models:
            runlog.detail("    Chapter titles not looked over: %s" % why)
            return kept
    with llmladder.metered(PURPOSE, runlog.log, meter_file, indent="    ") as used:
        answer = llmladder.ask(
            models, SYSTEM, request(kept), used, PURPOSE,
            lambda name, error: runlog.log("    No look over the chapter titles "
                                           "from %s: %s" % (name, error))).text
    return applied(kept, answer, runlog.log) if answer else kept
