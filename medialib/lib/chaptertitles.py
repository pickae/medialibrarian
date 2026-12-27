"""A chapter title from a model's answer, as a chapter list shows it."""

import re

__all__ = ["clean"]

_CHAPTER = re.compile(
    r"^(?:chapter|chapitre|kapitel|hoofdstuk|cap[ií]tulo)\s*\d*\s*[:.\-–]\s*",
    re.IGNORECASE)
_NUMBER = re.compile(r"^#?\d{1,2}[.):\-–]\s+")


def clean(value, longest: int, *, unnumbered: bool = False,
          shorten: bool = False) -> str:
    """``value`` as one line of at most ``longest`` characters, "" for what is
    no title. A longer one is a paragraph, and dropped, unless ``shorten``
    cuts it at a word. ``unnumbered`` also takes off surrounding quotes and a
    number or "Chapter n" in front."""
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return ""
    title = " ".join(str(value).split())
    if unnumbered:
        title = title.strip("\"'“”‘’«» ")
        title = _NUMBER.sub("", _CHAPTER.sub("", title))
    if len(title) <= longest:
        return title
    if not shorten:
        return ""
    return title[:longest].rsplit(" ", 1)[0].rstrip(",;:-–") + "…"
