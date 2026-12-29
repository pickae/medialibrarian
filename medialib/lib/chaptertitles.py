"""Chapter titles from elsewhere, as a chapter list shows them.

Every title that a model, a website or a store gives goes through :func:`clean`,
and a whole list of them through :func:`calmed`.
"""

import difflib
import html
import re
import unicodedata
from collections.abc import Sequence

from medialib.lib.visibletext import one_line

__all__ = ["calmed", "clean", "heard_until"]

_CHAPTER = re.compile(
    r"^(?:chapter|chapitre|kapitel|hoofdstuk|cap[ií]tulo)\s*\d*\s*[:.\-–]\s*",
    re.IGNORECASE)
_NUMBER = re.compile(r"^#?\d{1,2}[.):\-–]\s+")

# With its semicolon: "Q&A" and "R&not" are no entities.
_ENTITY = re.compile(r"&(?:#\d+|#x[0-9a-f]+|[a-z][a-z0-9]*);", re.IGNORECASE)

# Fewer titles in capitals than this may each be a name that is written so.
_MIN_SHOUTED = 3

_WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*")
_ROMAN = re.compile(r"(?=[IVX])X{0,3}(?:IX|IV|V?I{0,3})")
_SMALL = frozenset((
    "a", "an", "and", "as", "at", "but", "by", "for", "from", "in", "nor", "of", "on",
    "or", "the", "to", "with", "de", "des", "du", "et", "la", "le", "les", "das", "der",
    "und", "von", "een", "en", "het", "van"))


def clean(value, longest: int, *, unnumbered: bool = False,
          shorten: bool = False) -> str:
    """``value`` as one line of at most ``longest`` characters that can all be
    seen, "" for what is no title. A longer one is a paragraph, and dropped, unless
    ``shorten`` cuts it at a word. ``unnumbered`` also takes off surrounding quotes
    and a number or "Chapter n" in front."""
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return ""
    text = _ENTITY.sub(lambda found: html.unescape(found[0]), str(value))
    title = unicodedata.normalize("NFC", one_line(text))
    if unnumbered:
        title = title.strip("\"'“”‘’«» ")
        title = _NUMBER.sub("", _CHAPTER.sub("", title))
    if len(title) <= longest:
        return title
    if not shorten:
        return ""
    return title[:longest].rsplit(" ", 1)[0].rstrip(",;:-–") + "…"


def _lowered(title: str) -> str:
    """A title in capitals with only those a printed one has."""
    words = list(_WORD.finditer(title))
    made, end = [], 0
    for at, found in enumerate(words):
        between, word = title[end:found.start()], found[0]
        opens = at in (0, len(words) - 1) or any(mark in between for mark in ":.!?—–")
        if _ROMAN.fullmatch(word):
            pass
        elif word.lower() in _SMALL and not opens:
            word = word.lower()
        else:
            # "O'Brien" and "L'Ami", but "I'll" and "Tom's".
            front, mark, rest = word[:1], word[1:2], word[2:]
            word = front + mark + rest.capitalize() \
                if mark in ("'", "’") and len(rest) > 2 else word.capitalize()
        made += [between, word]
        end = found.end()
    return "".join(made) + title[end:]


def calmed(titles: Sequence[str]) -> list[str]:
    """``titles`` as they are, but where most of the list is in capitals, as some
    pages and stores set theirs, those written as others are."""
    cased = [title for title in titles if title.upper() != title.lower()]
    shouted = [title for title in cased if title.isupper()]
    if len(shouted) < _MIN_SHOUTED or len(shouted) * 2 <= len(cased):
        return list(titles)
    return [_lowered(title) if title.isupper() else title for title in titles]


# How much of a name and of what was heard is the same where they are one, of 1.
_ALIKE = 0.85

_LETTERS = re.compile(r"[^\W_]+")


def heard_until(name: str, said: str) -> int | None:
    """Where in what was ``said`` the ``name`` ends, None where it was not heard,
    all of it and in one go. The two are compared letter by letter, since whisper
    splits and spells names its own way."""
    wanted = "".join(_LETTERS.findall(name.casefold()))
    words = list(_LETTERS.finditer(said))
    best, end = 0.0, 0
    for start in range(len(words) if wanted else 0):
        run = ""
        for word in words[start:]:
            run += word.group().casefold()
            if len(run) > len(wanted) / _ALIKE:
                break
            alike = difflib.SequenceMatcher(None, wanted, run, False).ratio()
            if alike > best:
                best, end = alike, word.end()
    return end if best >= _ALIKE else None
