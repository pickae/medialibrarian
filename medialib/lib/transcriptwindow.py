"""Cutting a transcript to what a model can read at once."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TypeVar

__all__ = ["CHARS_PER_TOKEN", "WINDOW_SHARE", "budget", "tokens", "windows"]

# What a character costs in tokens, taken on the dear side: English runs near
# four characters a token, most other languages fewer.
CHARS_PER_TOKEN = 3

# The share of the model's window the transcript may fill. The rest is the
# instructions and the answer.
WINDOW_SHARE = 0.7

# What is told the model beside the transcript, in tokens.
_TOLD = 1500
_LEAST = 1000

Line = TypeVar("Line")


def tokens(text: str) -> int:
    return len(text) // CHARS_PER_TOKEN + 1


def budget(context_tokens: int, more: int = 0) -> int:
    """How many tokens of transcript one request may carry, to a model with a window
    of ``context_tokens``. ``more`` is what it is told beyond the usual."""
    return max(int(context_tokens * WINDOW_SHARE) - _TOLD - more, _LEAST)


def windows(lines: Sequence[Line], within: int,
            cost: Callable[[Line], int]) -> list[list[Line]]:
    """The lines cut into consecutive runs that each fit, a line that is longer than
    that by itself. One empty run for no lines."""
    done: list[list[Line]] = [[]]
    used = 0
    for line in lines:
        more = cost(line)
        if done[-1] and used + more > within:
            done.append([])
            used = 0
        done[-1].append(line)
        used += more
    return done
