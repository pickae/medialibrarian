"""Text without the characters nobody sees.

Text off the web, from a model or from a stranger's file can carry control
characters, halves of characters and marks that turn the direction of what
follows. A player or a phone shows them as boxes, stops at them, or refuses the
file.
"""

from __future__ import annotations

import unicodedata

__all__ = ["one_line", "visible"]

# They join or part letters in some scripts and in emoji, or only say which way
# the letter beside them runs.
_NEEDED = frozenset("\u200c\u200d\u200e\u200f\u061c")


def visible(text: str) -> str:
    """``text`` without control characters, line breaks and tabs among them, lone
    surrogates and other characters that show nothing or have no meaning of their
    own."""
    return "".join(char for char in text if char in _NEEDED
                   or unicodedata.category(char) not in ("Cc", "Cf", "Cs", "Co"))


def one_line(text: str) -> str:
    """``text`` as one line of what is :func:`visible`, with one space where any white
    space stood."""
    return " ".join(visible(" ".join(text.split())).split())
